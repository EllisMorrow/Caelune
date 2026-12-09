from __future__ import annotations

import argparse
import atexit
import ctypes
import ctypes.wintypes
import gc
import hashlib
import hmac
import json
import logging
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

from pypdf import PdfReader, apply_configuration, get_configuration
from pypdf.errors import LimitReachedError

from ...models import ChunkRecord, ParsedFile
from ..normalizers.pdf import normalize_pdf_pages
from ..runtimes.tika_runtime import read_available_memory_mb

LOGGER = logging.getLogger(__name__)
MAX_PDF_FILE_BYTES = 0
MAX_PDF_PAGES = 0
MAX_PDF_EXTRACTED_CHARS = 5_000_000
_PDF_COMPAT_PAGE_TREE_DEPTH = 512
DEFAULT_PDF_INSPECT_TIMEOUT_SECONDS = 15.0
DEFAULT_PDF_PARSE_TIMEOUT_SECONDS = 30.0
DEFAULT_PDF_WORKER_MEMORY_MB = 512
MIN_PDF_WORKER_MEMORY_MB = 384
MAX_PDF_WORKER_MEMORY_MB = 4096
PDF_SYSTEM_MEMORY_RESERVE_MB = 1024
_PDF_WORKER_MAX_REQUESTS = 32
_PDF_WORKER_AUTH_ENV = 'OMNICLIP_PDF_WORKER_TOKEN'

_read_available_memory_mb = read_available_memory_mb


def _compute_adaptive_pdf_worker_memory_mb(
    requested_mb: int | None = None,
    *,
    available_mb: int | None = None,
) -> int:
    """Choose a safe per-worker memory budget adapted to current system headroom."""

    if requested_mb is not None and int(requested_mb) > 0:
        return max(int(requested_mb), 64)
    avail = available_mb if available_mb is not None else read_available_memory_mb()
    if avail is None:
        return 1024
    safe_avail = int(avail)
    budget = min(
        int(safe_avail * 0.45),
        max(safe_avail - PDF_SYSTEM_MEMORY_RESERVE_MB, MIN_PDF_WORKER_MEMORY_MB),
    )
    clamped = max(MIN_PDF_WORKER_MEMORY_MB, min(MAX_PDF_WORKER_MEMORY_MB, budget))
    rounded = ((clamped + 64) // 128) * 128
    return max(MIN_PDF_WORKER_MEMORY_MB, min(MAX_PDF_WORKER_MEMORY_MB, rounded))


def _validate_pdf_file_size(pdf_path: Path, max_file_bytes: int) -> int:
    stat = pdf_path.stat()
    size = int(stat.st_size)
    if max_file_bytes > 0 and size > max_file_bytes:
        raise ValueError(f'PDF file exceeds max size limit ({size} > {max_file_bytes} bytes)')
    return size


def _sha1_file(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _read_pdf_page_tree(path: Path) -> tuple[PdfReader, int]:
    reader = PdfReader(str(path))
    try:
        return reader, len(reader.pages)
    except LimitReachedError as exc:
        if (
            not str(exc).startswith('Maximum page tree depth reached:')
            or get_configuration().page_tree_maximum_depth >= _PDF_COMPAT_PAGE_TREE_DEPTH
        ):
            raise

    # pypdf keeps its cycle and entry checks active during the bounded retry.
    with apply_configuration(page_tree_maximum_depth=_PDF_COMPAT_PAGE_TREE_DEPTH):
        return reader, len(reader.pages)


def _inspect_pdf_file_inprocess(
    absolute_path: Path,
    *,
    max_file_bytes: int = MAX_PDF_FILE_BYTES,
    max_pages: int = MAX_PDF_PAGES,
) -> dict[str, int]:
    size = _validate_pdf_file_size(absolute_path, max_file_bytes)
    _, page_count = _read_pdf_page_tree(absolute_path)
    if max_pages > 0 and page_count > max_pages:
        raise ValueError(f'PDF page count exceeds limit ({page_count} > {max_pages})')
    return {
        'size': size,
        'page_count': page_count,
    }


def _extract_pdf_pages_inprocess(
    absolute_path: Path,
    *,
    max_file_bytes: int = MAX_PDF_FILE_BYTES,
    max_pages: int = MAX_PDF_PAGES,
    max_chars: int = MAX_PDF_EXTRACTED_CHARS,
    on_page_progress: Callable[[int, int], None] | None = None,
) -> list[dict[str, object]]:
    _validate_pdf_file_size(absolute_path, max_file_bytes)
    reader, page_count = _read_pdf_page_tree(absolute_path)
    if max_pages > 0 and page_count > max_pages:
        raise ValueError(f'PDF page count exceeds limit ({page_count} > {max_pages})')
    pages: list[dict[str, object]] = []
    extracted_chars = 0
    last_emit_at = time.monotonic()
    last_emitted_page = 0
    if on_page_progress is not None and page_count > 0:
        on_page_progress(0, page_count)
    for index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ''
        if max_chars > 0 and extracted_chars + len(text) > max_chars:
            remaining = max(max_chars - extracted_chars, 0)
            if remaining > 0:
                pages.append({'page_no': index, 'text': text[:remaining]})
            if on_page_progress is not None:
                on_page_progress(index, page_count)
            break
        extracted_chars += len(text)
        pages.append({'page_no': index, 'text': text})
        if on_page_progress is not None:
            now = time.monotonic()
            if (
                index == 1
                or index == page_count
                or (index - last_emitted_page) >= 20
                or (now - last_emit_at) >= 1.5
            ):
                on_page_progress(index, page_count)
                last_emit_at = now
                last_emitted_page = index
    return pages


_PDF_JOB_KERNEL32 = None


def _pdf_job_kernel32():
    global _PDF_JOB_KERNEL32
    if _PDF_JOB_KERNEL32 is None:
        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel32.CreateJobObjectW.argtypes = [ctypes.wintypes.LPVOID, ctypes.wintypes.LPCWSTR]
        kernel32.CreateJobObjectW.restype = ctypes.wintypes.HANDLE
        kernel32.SetInformationJobObject.argtypes = [
            ctypes.wintypes.HANDLE,
            ctypes.c_int,
            ctypes.wintypes.LPVOID,
            ctypes.wintypes.DWORD,
        ]
        kernel32.SetInformationJobObject.restype = ctypes.wintypes.BOOL
        kernel32.OpenProcess.argtypes = [ctypes.wintypes.DWORD, ctypes.wintypes.BOOL, ctypes.wintypes.DWORD]
        kernel32.OpenProcess.restype = ctypes.wintypes.HANDLE
        kernel32.AssignProcessToJobObject.argtypes = [ctypes.wintypes.HANDLE, ctypes.wintypes.HANDLE]
        kernel32.AssignProcessToJobObject.restype = ctypes.wintypes.BOOL
        kernel32.CloseHandle.argtypes = [ctypes.wintypes.HANDLE]
        kernel32.CloseHandle.restype = ctypes.wintypes.BOOL
        _PDF_JOB_KERNEL32 = kernel32
    return _PDF_JOB_KERNEL32


def _assign_pdf_worker_job(pid: int, *, max_memory_mb: int) -> Any:
    if os.name != 'nt' or int(pid or 0) <= 0:
        return None
    kernel32 = _pdf_job_kernel32()
    job = kernel32.CreateJobObjectW(None, None)
    if not job:
        return None

    class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ('PerProcessUserTimeLimit', ctypes.c_longlong),
            ('PerJobUserTimeLimit', ctypes.c_longlong),
            ('LimitFlags', ctypes.wintypes.DWORD),
            ('MinimumWorkingSetSize', ctypes.c_size_t),
            ('MaximumWorkingSetSize', ctypes.c_size_t),
            ('ActiveProcessLimit', ctypes.wintypes.DWORD),
            ('Affinity', ctypes.c_size_t),
            ('PriorityClass', ctypes.wintypes.DWORD),
            ('SchedulingClass', ctypes.wintypes.DWORD),
        ]

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ('ReadOperationCount', ctypes.c_ulonglong),
            ('WriteOperationCount', ctypes.c_ulonglong),
            ('OtherOperationCount', ctypes.c_ulonglong),
            ('ReadTransferCount', ctypes.c_ulonglong),
            ('WriteTransferCount', ctypes.c_ulonglong),
            ('OtherTransferCount', ctypes.c_ulonglong),
        ]

    class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ('BasicLimitInformation', JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ('IoInfo', IO_COUNTERS),
            ('ProcessMemoryLimit', ctypes.c_size_t),
            ('JobMemoryLimit', ctypes.c_size_t),
            ('PeakProcessMemoryUsed', ctypes.c_size_t),
            ('PeakJobMemoryUsed', ctypes.c_size_t),
        ]

    JobObjectExtendedLimitInformation = 9
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
    PROCESS_SET_QUOTA = 0x0100
    PROCESS_TERMINATE = 0x0001

    limit_bytes = max(int(max_memory_mb or DEFAULT_PDF_WORKER_MEMORY_MB), 64) * 1024 * 1024
    info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_PROCESS_MEMORY
    info.ProcessMemoryLimit = limit_bytes
    if not kernel32.SetInformationJobObject(
        job,
        JobObjectExtendedLimitInformation,
        ctypes.byref(info),
        ctypes.sizeof(info),
    ):
        kernel32.CloseHandle(job)
        return None
    proc_handle = kernel32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, int(pid))
    if not proc_handle:
        kernel32.CloseHandle(job)
        return None
    try:
        assigned = kernel32.AssignProcessToJobObject(job, proc_handle)
    finally:
        kernel32.CloseHandle(proc_handle)
    if not assigned:
        kernel32.CloseHandle(job)
        return None
    return job


def _pdf_worker_command(worker_port: int) -> list[str]:
    args = ['--pdf-parse-worker', '--worker-port', str(int(worker_port))]
    if getattr(sys, 'frozen', False):
        return [sys.executable, *args]
    return [sys.executable, '-m', 'omniclip_rag.extensions.parsers.pdf', *args]


def _pdf_worker_env(auth_token: str) -> dict[str, str]:
    env = dict(os.environ)
    env['OMNICLIP_INTERNAL_WORKER'] = '1'
    env[_PDF_WORKER_AUTH_ENV] = str(auth_token)
    env['PYTHONNOUSERSITE'] = '1'
    env['PYTHONUTF8'] = '1'
    env['PYTHONIOENCODING'] = 'utf-8'
    if not getattr(sys, 'frozen', False):
        repo_root = str(Path(__file__).resolve().parents[3])
        existing_pythonpath = env.get('PYTHONPATH', '')
        env['PYTHONPATH'] = (
            f'{repo_root}{os.pathsep}{existing_pythonpath}'
            if existing_pythonpath
            else repo_root
        )
    return env


class _PdfWorkerClient:
    """Reusable authenticated loopback worker for PDF parsing with stall timeout and adaptive memory caps."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._process: subprocess.Popen[Any] | None = None
        self._job_handle = None
        self._conn: socket.socket | None = None
        self._conn_file = None
        self._memory_mb: int = 0
        self._request_count: int = 0

    def request(
        self,
        payload: dict[str, object],
        *,
        timeout: float,
        max_memory_mb: int | None = None,
        on_progress: Callable[[dict[str, object]], None] | None = None,
    ) -> object:
        effective_timeout = max(float(timeout or DEFAULT_PDF_PARSE_TIMEOUT_SECONDS), 0.1)
        explicit = max_memory_mb is not None and int(max_memory_mb) > 0
        target_memory_mb = _compute_adaptive_pdf_worker_memory_mb(max_memory_mb)
        with self._lock:
            for attempt in range(2):
                self._ensure_worker_locked(max_memory_mb=target_memory_mb, explicit=explicit)
                conn = self._conn
                conn_file = self._conn_file
                assert conn is not None and conn_file is not None
                wire = (json.dumps(payload, ensure_ascii=False) + '\n').encode('utf-8')
                try:
                    conn.settimeout(effective_timeout)
                    conn.sendall(wire)
                    response: dict[str, Any] | None = None
                    while True:
                        conn.settimeout(effective_timeout)
                        raw_line = conn_file.readline()
                        if not raw_line:
                            break
                        try:
                            parsed_line = json.loads(raw_line.decode('utf-8', errors='replace'))
                        except json.JSONDecodeError as exc:
                            self._terminate_locked()
                            raise RuntimeError(f'PDF parser worker returned invalid JSON: {exc}') from exc
                        if not isinstance(parsed_line, dict):
                            self._terminate_locked()
                            raise RuntimeError('PDF parser worker returned unexpected payload.')
                        if parsed_line.get('event') == 'progress':
                            if on_progress is not None:
                                try:
                                    on_progress(dict(parsed_line))
                                except Exception:
                                    pass
                            continue
                        response = parsed_line
                        break
                except (socket.timeout, TimeoutError) as exc:
                    self._terminate_locked()
                    raise TimeoutError(
                        f'PDF parsing stalled without progress for {effective_timeout:.1f}s'
                    ) from exc
                except OSError as exc:
                    self._terminate_locked()
                    raise RuntimeError(f'PDF parser worker connection failed: {exc}') from exc

                prev_memory_mb = self._memory_mb or target_memory_mb
                if response is None:
                    self._terminate_locked()
                    if attempt == 0 and not explicit:
                        target_memory_mb = self._next_retry_memory_mb(prev_memory_mb)
                        continue
                    raise RuntimeError(
                        'PDF parser worker exited unexpectedly (possible memory limit or malformed PDF).'
                    )

                self._request_count += 1
                if not bool(response.get('ok')):
                    error_class = str(response.get('error_class') or 'RuntimeError')
                    error_message = str(response.get('error_message') or 'PDF parsing failed.')
                    if error_class == 'MemoryError':
                        self._terminate_locked()
                        if attempt == 0 and not explicit:
                            target_memory_mb = self._next_retry_memory_mb(prev_memory_mb)
                            continue
                    if error_class == 'ValueError':
                        raise ValueError(error_message)
                    raise RuntimeError(f'{error_class}: {error_message}')
                return response.get('result')
        raise RuntimeError('PDF parser worker retry exhausted.')

    @staticmethod
    def _next_retry_memory_mb(previous_memory_mb: int) -> int:
        avail = read_available_memory_mb()
        fresh_adaptive = _compute_adaptive_pdf_worker_memory_mb(available_mb=avail)
        if avail is None:
            return fresh_adaptive
        else:
            safe_cap = max(
                MIN_PDF_WORKER_MEMORY_MB,
                min(MAX_PDF_WORKER_MEMORY_MB, max(int(avail) - 512, MIN_PDF_WORKER_MEMORY_MB)),
            )
        expanded = max(fresh_adaptive, int(previous_memory_mb) * 2)
        return max(MIN_PDF_WORKER_MEMORY_MB, min(safe_cap, expanded))

    def shutdown(self) -> None:
        with self._lock:
            process = self._process
            conn = self._conn
            if process is not None and process.poll() is None and conn is not None:
                try:
                    conn.settimeout(1.0)
                    conn.sendall((json.dumps({'op': 'shutdown'}) + '\n').encode('utf-8'))
                    process.wait(timeout=1.5)
                except Exception:
                    pass
            self._terminate_locked()

    def _ensure_worker_locked(self, *, max_memory_mb: int, explicit: bool = False) -> None:
        if (
            self._process is not None
            and self._process.poll() is None
            and self._conn is not None
            and self._request_count < _PDF_WORKER_MAX_REQUESTS
        ):
            if explicit:
                if self._memory_mb == max_memory_mb:
                    return
            else:
                # Shrink promptly if system RAM dropped; expand only when delta is meaningful (>=256 MB).
                if self._memory_mb <= max_memory_mb and abs(max_memory_mb - self._memory_mb) < 256:
                    return
        self._terminate_locked()

        # Why: PyInstaller windowed GUI EXEs (`console=False` on Windows) can have
        # `sys.stdin`/`sys.stdout` set to `None`. An authenticated loopback TCP socket
        # avoids reliance on inherited stdio handles while remaining isolated to localhost.
        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):
                try:
                    server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                except OSError:
                    pass
            server_sock.bind(('127.0.0.1', 0))
            server_sock.listen(1)
            server_sock.settimeout(15.0)
            listen_port = int(server_sock.getsockname()[1])

            auth_token = secrets.token_hex(32)
            command = _pdf_worker_command(listen_port)
            kwargs: dict[str, Any] = {
                'stdin': subprocess.DEVNULL,
                'stdout': subprocess.DEVNULL,
                'stderr': subprocess.DEVNULL,
                'env': _pdf_worker_env(auth_token),
            }
            if not getattr(sys, 'frozen', False):
                kwargs['cwd'] = str(Path(__file__).resolve().parents[3])
            if os.name == 'nt':
                kwargs['creationflags'] = getattr(subprocess, 'CREATE_NO_WINDOW', 0x08000000)

            process = subprocess.Popen(command, **kwargs)
            self._process = process
            job_handle = _assign_pdf_worker_job(int(process.pid or 0), max_memory_mb=max_memory_mb)
            self._job_handle = job_handle
            if os.name == 'nt' and job_handle is None:
                self._terminate_locked()
                raise RuntimeError('Failed to enforce Windows JobObject memory limit on PDF parser worker.')

            try:
                conn, _addr = server_sock.accept()
            except OSError as exc:
                self._terminate_locked()
                raise RuntimeError(f'PDF parser worker failed to connect before timeout: {exc}') from exc
        finally:
            try:
                server_sock.close()
            except OSError:
                pass

        conn.settimeout(5.0)
        conn_file = conn.makefile('rb')
        self._conn = conn
        self._conn_file = conn_file
        self._memory_mb = max_memory_mb

        try:
            auth_line = conn_file.readline()
            auth_payload = json.loads(auth_line.decode('utf-8', errors='replace')) if auth_line else {}
        except Exception as exc:
            self._terminate_locked()
            raise RuntimeError(f'PDF parser worker authentication handshake failed: {exc}') from exc

        provided_token = str(auth_payload.get('auth') or '') if isinstance(auth_payload, dict) else ''
        if not provided_token or not hmac.compare_digest(provided_token, auth_token):
            self._terminate_locked()
            raise RuntimeError('PDF parser worker authentication failed.')

    def _terminate_locked(self) -> None:
        conn_file = self._conn_file
        conn = self._conn
        self._conn_file = None
        self._conn = None
        for resource in (conn_file, conn):
            if resource is not None:
                try:
                    resource.close()
                except OSError:
                    pass

        process = self._process
        self._process = None
        if process is not None:
            if process.poll() is None:
                try:
                    process.kill()
                except OSError:
                    pass
            try:
                process.wait(timeout=3)
            except Exception:
                pass

        if self._job_handle is not None and os.name == 'nt':
            try:
                _pdf_job_kernel32().CloseHandle(self._job_handle)
            except Exception:
                pass
        self._job_handle = None
        self._memory_mb = 0
        self._request_count = 0


_PDF_WORKER_CLIENT = _PdfWorkerClient()
atexit.register(_PDF_WORKER_CLIENT.shutdown)


def shutdown_pdf_worker() -> None:
    """Terminate the reusable isolated PDF parser worker process if active."""

    _PDF_WORKER_CLIENT.shutdown()


def run_pdf_parse_worker(*, worker_port: int = 0) -> int:
    """Serve bounded PDF inspection/extraction requests over authenticated loopback TCP."""

    port = int(worker_port or 0)
    token = str(os.environ.get(_PDF_WORKER_AUTH_ENV) or '').strip()
    if port <= 0 or not token:
        return 2

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.settimeout(15.0)
        sock.connect(('127.0.0.1', port))
        sock.settimeout(None)
        sock.sendall((json.dumps({'auth': token}) + '\n').encode('utf-8'))
        reader = sock.makefile('rb')
        try:
            for raw_line in reader:
                line = raw_line.decode('utf-8', errors='replace').strip()
                if not line:
                    continue
                try:
                    req = json.loads(line)
                except json.JSONDecodeError as exc:
                    sock.sendall(
                        (json.dumps({'ok': False, 'error_class': 'ValueError', 'error_message': str(exc)}) + '\n').encode('utf-8')
                    )
                    continue

                op = str(req.get('op') or '').strip().lower()
                if op == 'shutdown':
                    return 0
                try:
                    pdf_path = Path(str(req.get('path') or '')).resolve()
                    max_file_bytes = int(req.get('max_file_bytes', MAX_PDF_FILE_BYTES))
                    max_pages = int(req.get('max_pages', MAX_PDF_PAGES))
                    if op == 'inspect':
                        result: object = _inspect_pdf_file_inprocess(
                            pdf_path,
                            max_file_bytes=max_file_bytes,
                            max_pages=max_pages,
                        )
                    elif op == 'extract':
                        max_chars = int(req.get('max_chars', MAX_PDF_EXTRACTED_CHARS))

                        def _emit_page_progress(page_no: int, total_pages: int) -> None:
                            sock.sendall(
                                (
                                    json.dumps(
                                        {
                                            'event': 'progress',
                                            'page_no': int(page_no),
                                            'total_pages': int(total_pages),
                                        }
                                    )
                                    + '\n'
                                ).encode('utf-8')
                            )

                        result = _extract_pdf_pages_inprocess(
                            pdf_path,
                            max_file_bytes=max_file_bytes,
                            max_pages=max_pages,
                            max_chars=max_chars,
                            on_page_progress=_emit_page_progress,
                        )
                    else:
                        raise ValueError(f'Unsupported PDF worker op: {op}')
                    sock.sendall((json.dumps({'ok': True, 'result': result}, ensure_ascii=False) + '\n').encode('utf-8'))
                    result = None
                    gc.collect()
                except Exception as exc:
                    sock.sendall(
                        (
                            json.dumps(
                                {
                                    'ok': False,
                                    'error_class': type(exc).__name__,
                                    'error_message': str(exc).strip() or type(exc).__name__,
                                },
                                ensure_ascii=False,
                            )
                            + '\n'
                        ).encode('utf-8')
                    )
                    gc.collect()
        finally:
            try:
                reader.close()
            except OSError:
                pass
    except OSError:
        return 1
    finally:
        try:
            sock.close()
        except OSError:
            pass
    return 0


def inspect_pdf_file(
    pdf_path: Path,
    *,
    max_file_bytes: int = MAX_PDF_FILE_BYTES,
    max_pages: int = MAX_PDF_PAGES,
    timeout: float = DEFAULT_PDF_INSPECT_TIMEOUT_SECONDS,
    max_memory_mb: int | None = None,
    isolated: bool = True,
) -> dict[str, int]:
    """Read lightweight PDF metadata for preflight without extracting page text."""

    absolute_path = Path(pdf_path).resolve()
    _validate_pdf_file_size(absolute_path, max_file_bytes)
    if not isolated:
        return _inspect_pdf_file_inprocess(
            absolute_path,
            max_file_bytes=max_file_bytes,
            max_pages=max_pages,
        )
    raw = _PDF_WORKER_CLIENT.request(
        {
            'op': 'inspect',
            'path': str(absolute_path),
            'max_file_bytes': int(max_file_bytes),
            'max_pages': int(max_pages),
        },
        timeout=timeout,
        max_memory_mb=max_memory_mb,
    )
    payload = dict(raw) if isinstance(raw, dict) else {}
    return {
        'size': int(payload.get('size', 0) or 0),
        'page_count': int(payload.get('page_count', 0) or 0),
    }


def extract_pdf_pages(
    pdf_path: Path,
    *,
    max_file_bytes: int = MAX_PDF_FILE_BYTES,
    max_pages: int = MAX_PDF_PAGES,
    max_chars: int = MAX_PDF_EXTRACTED_CHARS,
    timeout: float = DEFAULT_PDF_PARSE_TIMEOUT_SECONDS,
    max_memory_mb: int | None = None,
    isolated: bool = True,
    on_progress: Callable[[dict[str, object]], None] | None = None,
) -> list[dict[str, object]]:
    """Extract raw text per page from a PDF using pypdf."""

    absolute_path = Path(pdf_path).resolve()
    _validate_pdf_file_size(absolute_path, max_file_bytes)
    if not isolated:
        page_cb = (
            (lambda page_no, total_pages: on_progress({'event': 'progress', 'page_no': page_no, 'total_pages': total_pages}))
            if on_progress is not None
            else None
        )
        return _extract_pdf_pages_inprocess(
            absolute_path,
            max_file_bytes=max_file_bytes,
            max_pages=max_pages,
            max_chars=max_chars,
            on_page_progress=page_cb,
        )
    raw = _PDF_WORKER_CLIENT.request(
        {
            'op': 'extract',
            'path': str(absolute_path),
            'max_file_bytes': int(max_file_bytes),
            'max_pages': int(max_pages),
            'max_chars': int(max_chars),
        },
        timeout=timeout,
        max_memory_mb=max_memory_mb,
        on_progress=on_progress,
    )
    return [dict(item) for item in list(raw or ()) if isinstance(item, dict)]


def parse_pdf_file(
    source_root: Path,
    absolute_path: Path,
    *,
    max_file_bytes: int = MAX_PDF_FILE_BYTES,
    max_pages: int = MAX_PDF_PAGES,
    max_chars: int = MAX_PDF_EXTRACTED_CHARS,
    timeout: float = DEFAULT_PDF_PARSE_TIMEOUT_SECONDS,
    max_memory_mb: int | None = None,
    isolated: bool = True,
    on_progress: Callable[[dict[str, object]], None] | None = None,
) -> ParsedFile:
    """Parse one PDF into isolated paragraph-like chunks."""

    absolute_path = Path(absolute_path).resolve()
    stat = absolute_path.stat()
    _validate_pdf_file_size(absolute_path, max_file_bytes)
    content_hash = _sha1_file(absolute_path)
    normalized_pages = normalize_pdf_pages(
        extract_pdf_pages(
            absolute_path,
            max_file_bytes=max_file_bytes,
            max_pages=max_pages,
            max_chars=max_chars,
            timeout=timeout,
            max_memory_mb=max_memory_mb,
            isolated=isolated,
            on_progress=on_progress,
        )
    )
    title = absolute_path.name
    source_path = str(absolute_path)
    chunks: list[ChunkRecord] = []
    for position, item in enumerate(normalized_pages):
        page_no = int(item.get('page_no', 0) or 0)
        text = str(item.get('text') or '').strip()
        if not text:
            continue
        chunk_id = _pdf_chunk_id(source_path, page_no, position, text)
        chunks.append(
            ChunkRecord(
                chunk_id=chunk_id,
                source_path=source_path,
                kind='pdf_paragraph',
                block_id=None,
                parent_chunk_id=None,
                title=title,
                anchor=f'第 {page_no} 页',
                raw_text=text,
                properties={'page_no': str(page_no), 'source_root': str(source_root)},
                refs=[],
                position=position,
                depth=0,
                line_start=page_no,
                line_end=page_no,
            )
        )
    if not chunks:
        chunks.append(
            ChunkRecord(
                chunk_id=_pdf_chunk_id(source_path, 1, 0, title),
                source_path=source_path,
                kind='pdf_stub',
                block_id=None,
                parent_chunk_id=None,
                title=title,
                anchor='第 1 页',
                raw_text='',
                position=0,
                depth=0,
                line_start=1,
                line_end=1,
            )
        )
    return ParsedFile(
        vault_root=source_root,
        absolute_path=absolute_path,
        relative_path=source_path,
        title=title,
        kind='pdf',
        page_properties={
            'source_root': str(source_root),
            'page_count': str(len({int(item.get('page_no', 0) or 0) for item in normalized_pages})),
        },
        chunks=chunks,
        content_hash=content_hash,
        mtime=stat.st_mtime,
        size=stat.st_size,
    )


def _pdf_chunk_id(source_path: str, page_no: int, position: int, text: str) -> str:
    digest = hashlib.sha1(f'{source_path}|{page_no}|{position}|{text}'.encode('utf-8', errors='ignore')).hexdigest()[:20]
    return f'pdf:{page_no}:{position}:{digest}'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--pdf-parse-worker', action='store_true')
    parser.add_argument('--worker-port', type=int, default=0)
    parsed_args, _ = parser.parse_known_args(sys.argv[1:])
    if bool(parsed_args.pdf_parse_worker):
        raise SystemExit(run_pdf_parse_worker(worker_port=int(parsed_args.worker_port or 0)))
