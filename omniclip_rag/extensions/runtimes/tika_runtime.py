from __future__ import annotations

import atexit
import ctypes
import ctypes.wintypes
import hashlib
import hmac
import http.client
import json
import logging
import ntpath
import os
import re
import shutil
import socket
import struct
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from threading import Lock
from urllib.parse import quote

from ...config import DataPaths
from ..models import TikaRuntimeStatus


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ('dwLength', ctypes.wintypes.DWORD),
        ('dwMemoryLoad', ctypes.wintypes.DWORD),
        ('ullTotalPhys', ctypes.c_uint64),
        ('ullAvailPhys', ctypes.c_uint64),
        ('ullTotalPageFile', ctypes.c_uint64),
        ('ullAvailPageFile', ctypes.c_uint64),
        ('ullTotalVirtual', ctypes.c_uint64),
        ('ullAvailVirtual', ctypes.c_uint64),
        ('ullAvailExtendedVirtual', ctypes.c_uint64),
    ]


def read_available_memory_mb() -> int | None:
    """Read currently available physical RAM in MiB, or None if unavailable."""

    if os.name == 'nt':
        try:
            status = _MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return max(int(status.ullAvailPhys // (1024 * 1024)), 0)
        except Exception:
            return None
        return None
    try:
        meminfo = Path('/proc/meminfo')
        if meminfo.exists():
            for line in meminfo.read_text(encoding='utf-8', errors='ignore').splitlines():
                if line.startswith('MemAvailable:'):
                    parts = line.split()
                    if len(parts) >= 2:
                        return max(int(parts[1]) // 1024, 0)
    except Exception:
        return None
    return None


LOGGER = logging.getLogger(__name__)
TIKA_VERSION = '3.2.3'
DEFAULT_TIKA_PORT = 9998
TIKA_JAR_NAME = f'tika-server-standard-{TIKA_VERSION}.jar'
TIKA_DOWNLOAD_URL = f'https://archive.apache.org/dist/tika/{TIKA_VERSION}/{TIKA_JAR_NAME}'
TIKA_JAR_SHA512 = (
    '3099b58451a74e940f8a4f76933e0de86bd4dba70efd1b645df1926988b31dac'
    '7f1196efda43281aa8d88b1e29ef73adf11f069b7a27d6baf753a83bf95f5f86'
)
JRE_RELEASE_NAME = 'jdk-21.0.13.1+2'
JRE_DOWNLOAD_URL = (
    'https://github.com/adoptium/temurin21-binaries/releases/download/'
    'jdk-21.0.13.1%2B2/OpenJDK21U-jre_x64_windows_hotspot_21.0.13.1_2.zip'
)
JRE_ARCHIVE_SHA256 = 'e15ee1e54a5a3b38027a09cedfa87bc3348d7dd3ce50866dd3d9671d7fffc6c1'
HEALTHCHECK_PATH = '/tika'
_PARSE_PATH = '/tika'
_RMETA_PATH = '/rmeta'
_HEALTHY_HTTP_CODES = {200, 204, 405, 415}
MAX_TIKA_FILE_BYTES = 0
MAX_JRE_ARCHIVE_FILES = 20_000
MAX_JRE_ARCHIVE_BYTES = 1024 * 1024 * 1024
DEFAULT_TIKA_MAX_HEAP_MB = 1024
MIN_TIKA_HEAP_MB = 512
MAX_TIKA_HEAP_MB = 3072
_TIKA_UPLOAD_CHUNK_BYTES = 1024 * 1024


def _compute_adaptive_tika_heap_mb(*, available_mb: int | None = None) -> int:
    """Choose a Java heap limit (-Xmx) adapted to current free physical memory."""

    avail = available_mb if available_mb is not None else read_available_memory_mb()
    if avail is None:
        return DEFAULT_TIKA_MAX_HEAP_MB
    safe_avail = int(avail)
    budget = min(int(safe_avail * 0.35), max(safe_avail - 1024, MIN_TIKA_HEAP_MB))
    clamped = max(MIN_TIKA_HEAP_MB, min(MAX_TIKA_HEAP_MB, budget))
    rounded = ((clamped + 128) // 256) * 256
    return max(MIN_TIKA_HEAP_MB, min(MAX_TIKA_HEAP_MB, rounded))


def compute_tika_parse_timeout(file_size_bytes: int, base_timeout: float = 60.0) -> float:
    """Scale Tika HTTP request timeout cleanly with file size up to 600s."""

    safe_base = max(float(base_timeout or 60.0), 10.0)
    extra_bytes = max(int(file_size_bytes or 0) - (20 * 1024 * 1024), 0)
    extra_seconds = (extra_bytes / (50 * 1024 * 1024)) * 30.0
    return min(600.0, max(safe_base, safe_base + extra_seconds))


@dataclass(slots=True)
class TikaParsedContent:
    """Normalized raw content returned by the local Tika sidecar.

    Why: Tika 3.x does not guarantee that every format accepts the same output
    surface. Persisting the actual strategy/content-type lets downstream
    normalizers stay compatibility-first without hard-wiring the whole build
    pipeline to XHTML.
    """

    content: str
    content_type: str
    strategy: str
    metadata: object | None = None


class TikaParseError(RuntimeError):
    """Structured parse error used to separate transport failures from skips."""

    def __init__(
        self,
        message: str,
        *,
        code: str,
        status_code: int | None = None,
        response_body: str = '',
    ) -> None:
        super().__init__(message)
        self.code = str(code or 'tika_parse_failed')
        self.status_code = int(status_code) if status_code is not None else None
        self.response_body = str(response_body or '')


@dataclass(slots=True)
class TikaRuntimeLayout:
    """Filesystem layout for the isolated Tika runtime bundle."""

    root: Path
    jre_root: Path
    jar_path: Path
    download_dir: Path


def runtime_layout(paths: DataPaths) -> TikaRuntimeLayout:
    """Return the isolated Tika runtime layout under shared data."""

    root = paths.shared_root / 'extensions_runtime' / 'tika'
    return TikaRuntimeLayout(
        root=root,
        jre_root=root / 'jre',
        jar_path=root / TIKA_JAR_NAME,
        download_dir=root / 'downloads',
    )


def detect_tika_runtime(paths: DataPaths, *, port: int = DEFAULT_TIKA_PORT) -> TikaRuntimeStatus:
    """Inspect the isolated runtime directory and report readiness."""

    layout = runtime_layout(paths)
    java_path = _find_java_executable(layout.jre_root)
    jar_path = layout.jar_path if layout.jar_path.exists() else None
    status = TikaRuntimeStatus(
        installed=bool(java_path and jar_path),
        java_available=java_path is not None,
        jar_available=jar_path is not None,
        version=TIKA_VERSION if jar_path is not None else '',
        install_root=str(layout.root),
        java_path=str(java_path) if java_path else '',
        jar_path=str(jar_path) if jar_path else '',
        port=port,
    )
    if not status.java_available:
        status.last_error = 'java_missing'
    elif not status.jar_available:
        status.last_error = 'tika_jar_missing'
    return status


def _download_checked(url, dest, digest, algorithm, stage, source, progress):
    urls = []
    if source == 'mirror' and url == TIKA_DOWNLOAD_URL and digest == TIKA_JAR_SHA512:
        suffix = f'/org/apache/tika/tika-server-standard/{TIKA_VERSION}/{TIKA_JAR_NAME}'
        urls = [base + suffix for base in (
            'https://maven.aliyun.com/repository/public',
            'https://mirrors.cloud.tencent.com/nexus/repository/maven-public',
            'https://mirrors.huaweicloud.com/repository/maven')]
    if source == 'mirror' and url == JRE_DOWNLOAD_URL and digest == JRE_ARCHIVE_SHA256:
        urls = ['https://' + host + '/' + url for host in ('gh-proxy.com', 'ghfast.top', 'gh-proxy.org')]
    import http.client
    import logging
    urls.append(url)
    if url == TIKA_DOWNLOAD_URL and digest == TIKA_JAR_SHA512:
        urls.append(f'https://repo.maven.apache.org/maven2/org/apache/tika/tika-server-standard/{TIKA_VERSION}/{TIKA_JAR_NAME}')
    elif url == JRE_DOWNLOAD_URL and digest == JRE_ARCHIVE_SHA256:
        release = JRE_RELEASE_NAME.replace('+', '%2B')
        urls.append(f'https://api.adoptium.net/v3/binary/version/{release}/windows/x64/jre/hotspot/normal/eclipse')
    for candidate in urls:
        try:
            _download_file(candidate, dest, progress_callback=progress, stage=stage)
            _verify_file_digest(dest, digest, algorithm=algorithm, label=dest.name)
            return
        except (OSError, RuntimeError, ValueError, http.client.HTTPException) as exc:
            if candidate == urls[-1] or isinstance(exc, PermissionError) or getattr(exc, 'errno', None) == 28:
                raise
            logging.getLogger(__name__).warning('%s failed, trying next source: %s', candidate, exc)


def install_tika_runtime(
    paths: DataPaths,
    *,
    progress_callback=None,
    download_source: str = 'official',
    tika_url: str = TIKA_DOWNLOAD_URL,
    jre_url: str = JRE_DOWNLOAD_URL,
    tika_sha512: str = TIKA_JAR_SHA512,
    jre_sha256: str = JRE_ARCHIVE_SHA256,
    port: int = DEFAULT_TIKA_PORT,
) -> TikaRuntimeStatus:
    """Download, verify, and unpack the isolated Tika runtime bundle.

    This runs inside a background worker so it may perform blocking network and
    archive work without touching the main UI thread.
    """

    layout = runtime_layout(paths)
    layout.root.mkdir(parents=True, exist_ok=True)
    layout.download_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix='omniclip_tika_', dir=str(layout.download_dir)) as temp_dir_raw:
        temp_dir = Path(temp_dir_raw)
        jar_target = temp_dir / TIKA_JAR_NAME
        jre_archive = temp_dir / 'jre.zip'
        _emit_progress(progress_callback, stage='prepare', detail='Preparing isolated Tika runtime directories.')
        _download_checked(tika_url, jar_target, tika_sha512, 'sha512', 'download_jar', download_source, progress_callback)
        _download_checked(jre_url, jre_archive, jre_sha256, 'sha256', 'download_jre', download_source, progress_callback)
        _emit_progress(progress_callback, stage='extract_jre', detail='Extracting bundled Java runtime.')
        extracted_root = _extract_jre_archive(jre_archive, temp_dir / 'jre_extracted')
        _install_verified_tika_bundle(layout=layout, extracted_root=extracted_root, jar_target=jar_target)

    status = detect_tika_runtime(paths, port=port)
    if not status.installed:
        raise RuntimeError('Tika runtime install finished, but the bundle is still incomplete.')
    return status


def _install_verified_tika_bundle(*, layout: TikaRuntimeLayout, extracted_root: Path, jar_target: Path) -> None:
    backup_jre = layout.root / f'.jre_backup_{os.getpid()}'
    if backup_jre.exists():
        shutil.rmtree(backup_jre, ignore_errors=False)
    had_existing_jre = layout.jre_root.exists()
    if had_existing_jre:
        try:
            shutil.move(str(layout.jre_root), str(backup_jre))
        except OSError as exc:
            raise RuntimeError(
                'Unable to replace existing Tika JRE directory (ensure Tika is stopped first): '
                f'{exc}'
            ) from exc

    jar_staging = layout.root / f'.{TIKA_JAR_NAME}.{os.getpid()}.tmp'
    try:
        shutil.move(str(extracted_root), str(layout.jre_root))
        shutil.copy2(jar_target, jar_staging)
        os.replace(jar_staging, layout.jar_path)
    except Exception:
        jar_staging.unlink(missing_ok=True)
        if layout.jre_root.exists():
            shutil.rmtree(layout.jre_root, ignore_errors=True)
        if had_existing_jre and backup_jre.exists():
            try:
                shutil.move(str(backup_jre), str(layout.jre_root))
            except OSError:
                pass
        raise
    if backup_jre.exists():
        shutil.rmtree(backup_jre, ignore_errors=True)


def build_manual_install_context(paths: DataPaths) -> dict[str, str]:
    """Return user-facing manual install metadata for later UI guidance."""

    layout = runtime_layout(paths)
    return {
        'install_root': str(layout.root),
        'jre_root': str(layout.jre_root),
        'jar_path': str(layout.jar_path),
        'tika_url': TIKA_DOWNLOAD_URL,
        'tika_sha512': TIKA_JAR_SHA512,
        'jre_url': JRE_DOWNLOAD_URL,
        'jre_sha256': JRE_ARCHIVE_SHA256,
    }


def check_tika_health(port: int = DEFAULT_TIKA_PORT, timeout: float = 1.0) -> bool:
    """Return whether the local Tika sidecar responds on the expected port."""

    url = f'http://127.0.0.1:{port}{HEALTHCHECK_PATH}'
    request = urllib.request.Request(url=url, method='GET')
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return int(getattr(response, 'status', 200) or 200) in _HEALTHY_HTTP_CODES
    except urllib.error.HTTPError as exc:
        return int(getattr(exc, 'code', 0) or 0) in _HEALTHY_HTTP_CODES
    except OSError:
        return False


def _read_web_document(path: Path, file_size: int) -> str:
    from email import policy
    from email.parser import BytesParser

    available_mb = read_available_memory_mb()
    # The MIME decoder needs temporary copies. Large archives can still use
    # the isolated Java parser when the Python text path is over budget.
    budget_mb = min(256, max(16, (available_mb or 512) // 16))
    if file_size > budget_mb * 1024 * 1024:
        return ''
    try:
        if path.suffix.lower() in {'.html', '.htm'}:
            raw = path.read_bytes()
            match = re.search(br'<meta[^>]+charset\s*=\s*["\x27]?([\w.-]+)', raw[:8192], re.I)
            encoding = match.group(1).decode('ascii') if match else 'utf-8-sig'
            return raw.decode(encoding, errors='replace')
        with path.open('rb') as source:
            message = BytesParser(policy=policy.default).parse(source)
        start = str(message.get_param('start') or '').strip('<>')
        html = [
            part for part in message.walk()
            if part.get_content_type() == 'text/html' and part.get_content_disposition() != 'attachment'
        ]
        if not html:
            return ''
        root = next((part for part in html if start and str(part.get('Content-ID') or '').strip('<>') == start), html[0])
        result = root.get_content(errors='replace')
        return result if isinstance(result, str) else ''
    except (LookupError, OSError, ValueError, TypeError, MemoryError):
        return ''


def parse_file_with_tika(
    file_path: Path,
    *,
    port: int = DEFAULT_TIKA_PORT,
    timeout: float = 60.0,
    max_file_bytes: int = MAX_TIKA_FILE_BYTES,
    expected_pid: int | None = None,
    job_handle=None,
) -> TikaParsedContent:
    """Send one file to the local Tika sidecar using compatibility-first fallbacks."""

    path = Path(file_path).resolve()
    stat = path.stat()
    file_size = int(stat.st_size or 0)
    if max_file_bytes > 0 and file_size > max_file_bytes:
        raise TikaParseError(
            f'Tika input file exceeds max size limit ({file_size} > {max_file_bytes} bytes)',
            code='tika_file_too_large',
        )

    if path.suffix.lower() in {'.html', '.htm', '.mhtml', '.mht'}:
        from ..normalizers.tika_output import normalize_web_content

        web_source = _read_web_document(path, file_size)
        if web_source and normalize_web_content(web_source, content_type='text/html'):
            return TikaParsedContent(web_source, 'text/html', 'web_source_html', None)
        content_type = 'application/xhtml+xml'
        try:
            body = _tika_request(
                path, file_size, port=port, timeout=timeout,
                request_path=_PARSE_PATH, accept=content_type,
                expected_pid=expected_pid, job_handle=job_handle,
            )
            if normalize_web_content(body, content_type=content_type):
                return TikaParsedContent(body, content_type, 'web_xhtml', None)
        except TikaParseError as exc:
            if exc.code in {'tika_unverified_endpoint', 'tika_response_too_large'}:
                raise

    errors: list[str] = []
    try:
        text_body = _tika_request(
            path,
            file_size,
            port=port,
            timeout=timeout,
            request_path=_PARSE_PATH,
            accept='text/plain',
            expected_pid=expected_pid,
            job_handle=job_handle,
        )
        if text_body.strip():
            return TikaParsedContent(
                content=text_body,
                content_type='text/plain',
                strategy='text_plain',
                metadata=None,
            )
        errors.append('text/plain: empty_body')
    except TikaParseError as exc:
        if exc.code in {'tika_unverified_endpoint', 'tika_response_too_large'}:
            raise
        errors.append(f'text/plain: {exc}')

    try:
        raw_json = _tika_request(
            path,
            file_size,
            port=port,
            timeout=timeout,
            request_path=_RMETA_PATH,
            accept='application/json',
            expected_pid=expected_pid,
            job_handle=job_handle,
        )
        metadata = json.loads(raw_json)
        extracted = _extract_rmeta_text(metadata)
        if extracted.strip():
            return TikaParsedContent(
                content=raw_json,
                content_type='application/json',
                strategy='rmeta_json',
                metadata=metadata,
            )
        errors.append('rmeta/json: empty_content')
    except TikaParseError as exc:
        if exc.code in {'tika_unverified_endpoint', 'tika_response_too_large'}:
            raise
        errors.append(f'rmeta/json: {exc}')
    except json.JSONDecodeError as exc:
        errors.append(f'rmeta/json: invalid_json ({exc})')

    detail = '; '.join(errors) if errors else 'no_tika_strategy_succeeded'
    raise TikaParseError(
        f'Tika parse failed for {path.name}: {detail}',
        code='tika_parse_all_strategies_failed',
    )


class TikaSidecarManager:
    """Own the Tika subprocess and guarantee clean lifecycle boundaries."""

    def __init__(self, *, port: int = DEFAULT_TIKA_PORT, health_timeout: float = 15.0, poll_interval: float = 0.25) -> None:
        self._port = int(port)
        self._active_port = int(port)
        self._health_timeout = health_timeout
        self._poll_interval = poll_interval
        self._lock = Lock()
        self._process: subprocess.Popen[str] | None = None
        self._job_handle = None
        self._install_root = ''
        self._active_heap_mb: int = DEFAULT_TIKA_MAX_HEAP_MB
        atexit.register(self.shutdown)

    def status(self, paths: DataPaths) -> TikaRuntimeStatus:
        """Return filesystem readiness plus live owned process state."""

        with self._lock:
            status = detect_tika_runtime(paths, port=self._active_port)
            process = self._process
            if process is None:
                return status
            if process.poll() is not None:
                self._clear_process_locked()
                return detect_tika_runtime(paths, port=self._port)
            ownership = _inspect_listener_ownership(
                self._active_port,
                int(process.pid or 0),
                job_handle=self._job_handle,
            )
            healthy = bool(ownership == 'owned' and check_tika_health(self._active_port, timeout=0.5))
            return replace(status, running=True, healthy=healthy, pid=int(process.pid or 0), port=self._active_port)

    def verify_endpoint_ownership(self) -> bool:
        """Verify that the active Tika port is still owned by our managed subprocess."""

        with self._lock:
            process = self._process
            if process is None or process.poll() is not None:
                return False
            ownership = _inspect_listener_ownership(
                self._active_port,
                int(process.pid or 0),
                job_handle=self._job_handle,
            )
            return ownership == 'owned'

    def active_process_identity(self) -> tuple[int, object | None]:
        """Return (pid, job_handle) for the live managed Tika sidecar, or (0, None)."""

        with self._lock:
            process = self._process
            if process is None or process.poll() is not None:
                return 0, None
            return int(process.pid or 0), self._job_handle

    def ensure_started(self, paths: DataPaths) -> TikaRuntimeStatus:
        """Start an owned Tika sidecar and verify listener ownership before use."""

        with self._lock:
            status = detect_tika_runtime(paths, port=self._port)
            if not status.installed:
                return status
            if self._process is not None and self._process.poll() is None:
                ownership = _inspect_listener_ownership(
                    self._active_port,
                    int(self._process.pid or 0),
                    job_handle=self._job_handle,
                )
                if ownership == 'owned' and check_tika_health(self._active_port, timeout=0.5):
                    return replace(status, running=True, healthy=True, pid=int(self._process.pid or 0), port=self._active_port)
                self._terminate_process_locked(self._process)
            self._clear_process_locked()

            creation_flags = 0
            startupinfo = None
            if os.name == 'nt':
                creation_flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
                startupinfo = subprocess.STARTUPINFO()
                startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW

            last_failure = 'Tika sidecar port ownership could not be verified.'
            heap_mb = _compute_adaptive_tika_heap_mb()
            for attempt in range(3):
                active_port = _allocate_local_port(self._port if attempt == 0 else 0)
                self._active_port = active_port
                command = [
                    status.java_path,
                    f'-Xmx{heap_mb}m',
                    '-jar',
                    status.jar_path,
                    '--host',
                    '127.0.0.1',
                    '--port',
                    str(active_port),
                ]
                self._active_heap_mb = heap_mb
                LOGGER.info('Starting isolated Tika sidecar on 127.0.0.1:%s: %s', active_port, command)
                process = subprocess.Popen(
                    command,
                    cwd=status.install_root or None,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    startupinfo=startupinfo,
                    creationflags=creation_flags,
                )
                self._process = process
                self._install_root = status.install_root
                self._job_handle = _assign_process_kill_on_close_job(process.pid)
                deadline = time.monotonic() + self._health_timeout
                hijacked = False
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        self._clear_process_locked()
                        raise RuntimeError('Tika sidecar exited before the health check passed.')
                    ownership = _inspect_listener_ownership(
                        active_port,
                        int(process.pid or 0),
                        job_handle=self._job_handle,
                    )
                    if ownership == 'foreign':
                        LOGGER.warning(
                            'Detected foreign listener on Tika port %s instead of managed PID %s; aborting attempt and retrying.',
                            active_port,
                            process.pid,
                        )
                        last_failure = f'Foreign process captured Tika port {active_port} before sidecar initialization.'
                        hijacked = True
                        break
                    if ownership == 'owned' and check_tika_health(active_port, timeout=0.5):
                        LOGGER.info('Tika sidecar is healthy and ownership-verified on port %s (pid=%s).', active_port, process.pid)
                        return replace(status, running=True, healthy=True, pid=int(process.pid or 0), port=active_port)
                    time.sleep(self._poll_interval)
                self._terminate_process_locked(process)
                self._clear_process_locked()
                if not hijacked:
                    raise RuntimeError('Tika sidecar did not become healthy before the startup timeout elapsed.')
            raise RuntimeError(last_failure)

    def stop(self) -> TikaRuntimeStatus:
        """Stop the managed Tika sidecar process if it is running."""

        with self._lock:
            process = self._process
            install_root = self._install_root
            used_port = self._active_port
            if process is not None and process.poll() is None:
                self._terminate_process_locked(process)
            self._clear_process_locked()
            status = TikaRuntimeStatus(install_root=install_root, port=used_port)
            if install_root:
                status = replace(status, install_root=install_root)
            return status

    def shutdown(self) -> None:
        """Best-effort shutdown hook for app exit and crash paths."""

        try:
            self.stop()
        except Exception:
            LOGGER.exception('Failed to stop isolated Tika sidecar during shutdown.')

    def _terminate_process_locked(self, process: subprocess.Popen[str]) -> None:
        try:
            process.terminate()
            process.wait(timeout=4)
        except Exception:
            try:
                process.kill()
                process.wait(timeout=2)
            except Exception:
                LOGGER.exception('Unable to kill the Tika sidecar cleanly.')

    def _clear_process_locked(self) -> None:
        self._process = None
        self._install_root = ''
        self._active_port = self._port
        if self._job_handle is not None and os.name == 'nt':
            try:
                _kernel32_job_api().CloseHandle(self._job_handle)
            except Exception:
                LOGGER.exception('Failed to close the Tika job object handle.')
        self._job_handle = None


def _is_local_port_available(port: int) -> bool:
    if port <= 0 or port > 65535:
        return False
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            except OSError:
                pass
        sock.bind(('127.0.0.1', port))
        return True
    except OSError:
        return False
    finally:
        sock.close()


def _allocate_local_port(preferred_port: int) -> int:
    if preferred_port > 0 and _is_local_port_available(preferred_port):
        return preferred_port
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            except OSError:
                pass
        sock.bind(('127.0.0.1', 0))
        port = int(sock.getsockname()[1])
        if preferred_port > 0:
            LOGGER.warning(
                'Preferred Tika port %s is already in use; allocated isolated port %s instead.',
                preferred_port,
                port,
            )
        return port
    finally:
        sock.close()


_IPHLPAPI_TCP_TABLE = None


def _query_tcp_table_windows(table_class: int) -> list[tuple[str, int, str, int, int]]:
    if os.name != 'nt':
        return []
    global _IPHLPAPI_TCP_TABLE
    if _IPHLPAPI_TCP_TABLE is None:
        iphlpapi = ctypes.WinDLL('iphlpapi', use_last_error=True)
        iphlpapi.GetExtendedTcpTable.argtypes = [
            ctypes.wintypes.LPVOID,
            ctypes.POINTER(ctypes.wintypes.DWORD),
            ctypes.wintypes.BOOL,
            ctypes.wintypes.ULONG,
            ctypes.c_int,
            ctypes.wintypes.ULONG,
        ]
        iphlpapi.GetExtendedTcpTable.restype = ctypes.wintypes.DWORD
        _IPHLPAPI_TCP_TABLE = iphlpapi

    af_inet = 2

    class MIB_TCPROW_OWNER_PID(ctypes.Structure):
        _fields_ = [
            ('dwState', ctypes.wintypes.DWORD),
            ('dwLocalAddr', ctypes.wintypes.DWORD),
            ('dwLocalPort', ctypes.wintypes.DWORD),
            ('dwRemoteAddr', ctypes.wintypes.DWORD),
            ('dwRemotePort', ctypes.wintypes.DWORD),
            ('dwOwningPid', ctypes.wintypes.DWORD),
        ]

    size = ctypes.wintypes.DWORD(0)
    _IPHLPAPI_TCP_TABLE.GetExtendedTcpTable(None, ctypes.byref(size), False, af_inet, int(table_class), 0)
    if not size.value:
        return []
    for _ in range(3):
        buffer = ctypes.create_string_buffer(size.value)
        result = _IPHLPAPI_TCP_TABLE.GetExtendedTcpTable(
            buffer,
            ctypes.byref(size),
            False,
            af_inet,
            int(table_class),
            0,
        )
        if result == 0:
            break
    else:
        return []

    count = int(ctypes.wintypes.DWORD.from_buffer(buffer, 0).value)
    row_size = ctypes.sizeof(MIB_TCPROW_OWNER_PID)
    rows: list[tuple[str, int, str, int, int]] = []
    for idx in range(count):
        offset = 4 + idx * row_size
        if offset + row_size > len(buffer):
            break
        row = MIB_TCPROW_OWNER_PID.from_buffer(buffer, offset)
        local_ip = socket.inet_ntoa(struct.pack('<I', int(row.dwLocalAddr) & 0xFFFFFFFF))
        local_port = socket.ntohs(int(row.dwLocalPort) & 0xFFFF)
        remote_ip = socket.inet_ntoa(struct.pack('<I', int(row.dwRemoteAddr) & 0xFFFFFFFF))
        remote_port = socket.ntohs(int(row.dwRemotePort) & 0xFFFF)
        rows.append((local_ip, local_port, remote_ip, remote_port, int(row.dwOwningPid)))
    return rows


def _find_tcp_listener_pids_windows(port: int) -> set[int]:
    if os.name != 'nt' or int(port or 0) <= 0:
        return set()
    tcp_table_owner_pid_listener = 3
    pids: set[int] = set()
    for local_ip, local_port, _remote_ip, _remote_port, pid in _query_tcp_table_windows(tcp_table_owner_pid_listener):
        if local_port == int(port) and local_ip in ('127.0.0.1', '0.0.0.0'):
            pids.add(pid)
    return pids


def _find_tcp_peer_pids_windows(server_port: int, client_port: int) -> set[int]:
    if os.name != 'nt' or int(server_port or 0) <= 0 or int(client_port or 0) <= 0:
        return set()
    tcp_table_owner_pid_connections = 4
    pids: set[int] = set()
    for local_ip, local_port, remote_ip, remote_port, pid in _query_tcp_table_windows(tcp_table_owner_pid_connections):
        if (
            local_ip == '127.0.0.1'
            and remote_ip == '127.0.0.1'
            and local_port == int(server_port)
            and remote_port == int(client_port)
        ):
            pids.add(pid)
    return pids


def _verify_connected_peer_ownership(server_port: int, client_port: int, expected_pid: int, *, job_handle=None) -> bool:
    if int(expected_pid or 0) <= 0:
        return False
    if os.name != 'nt':
        return True
    peer_pids = _find_tcp_peer_pids_windows(server_port, client_port)
    return any(_pid_matches_sidecar(pid, int(expected_pid), job_handle=job_handle) for pid in peer_pids)


def _pid_matches_sidecar(listener_pid: int, expected_pid: int, *, job_handle=None) -> bool:
    if listener_pid <= 0 or expected_pid <= 0:
        return False
    if int(listener_pid) == int(expected_pid):
        return True
    if os.name == 'nt' and job_handle is not None:
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        kernel32 = _kernel32_job_api()
        proc_handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(listener_pid))
        if not proc_handle:
            return False
        try:
            in_job = ctypes.wintypes.BOOL(False)
            if kernel32.IsProcessInJob(proc_handle, job_handle, ctypes.byref(in_job)):
                return bool(in_job.value)
        finally:
            kernel32.CloseHandle(proc_handle)
    return False


def _inspect_listener_ownership(port: int, expected_pid: int, *, job_handle=None) -> str:
    if expected_pid <= 0:
        return 'foreign'
    if os.name != 'nt':
        return 'owned'
    listener_pids = _find_tcp_listener_pids_windows(port)
    if not listener_pids:
        return 'unbound'
    for listener_pid in listener_pids:
        if _pid_matches_sidecar(listener_pid, expected_pid, job_handle=job_handle):
            return 'owned'
    return 'foreign'


def _verify_file_digest(path: Path, expected_digest: str, *, algorithm: str, label: str) -> None:
    expected = str(expected_digest or '').strip().lower()
    if not expected:
        raise RuntimeError(f'Missing expected {algorithm} checksum for {label}.')
    hasher = hashlib.new(algorithm)
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            hasher.update(chunk)
    actual = hasher.hexdigest().lower()
    if not hmac.compare_digest(actual, expected):
        path.unlink(missing_ok=True)
        raise RuntimeError(f'Checksum mismatch for {label} ({algorithm}): expected {expected}, got {actual}.')


def _emit_progress(callback, **payload) -> None:
    if callback is None:
        return
    callback(dict(payload))


def _read_tika_response(response) -> bytes:
    # The source file is streamed, but the parser still needs the extracted
    # response in memory. Budget for the decoded text and downstream copies.
    available_mb = read_available_memory_mb()
    budget_mb = 64 if available_mb is None else min(128, max(16, available_mb // 16))
    limit = budget_mb * 1024 * 1024
    expected_bytes = getattr(response, 'length', None)
    payload = response.read(limit + 1)
    if len(payload) > limit:
        raise TikaParseError(
            f'Tika extracted response exceeds the available-memory budget ({budget_mb} MiB).',
            code='tika_response_too_large',
        )
    if isinstance(expected_bytes, int) and len(payload) != expected_bytes:
        raise TikaParseError('Tika returned an incomplete response.', code='tika_transport_error')
    return payload


def _tika_request(
    path: Path,
    file_size: int,
    *,
    port: int,
    timeout: float,
    request_path: str,
    accept: str,
    expected_pid: int | None = None,
    job_handle=None,
) -> str:
    content_length = max(int(file_size or 0), 0)
    headers = {
        'Accept': accept,
        'Content-Type': 'application/octet-stream',
        'Content-Disposition': f'attachment; filename="{quote(path.name)}"',
        'Content-Length': str(content_length),
    }
    if expected_pid is not None:
        conn = http.client.HTTPConnection('127.0.0.1', int(port), timeout=timeout)
        try:
            conn.connect()
            if conn.sock is None:
                raise TikaParseError('transport_error: missing socket', code='tika_transport_error')
            client_port = int(conn.sock.getsockname()[1])
            if not _verify_connected_peer_ownership(
                int(port),
                client_port,
                int(expected_pid),
                job_handle=job_handle,
            ):
                raise TikaParseError(
                    'Connected TCP peer on Tika port is not owned by the managed sidecar process.',
                    code='tika_unverified_endpoint',
                )
            conn.putrequest('PUT', request_path)
            for key, value in headers.items():
                conn.putheader(key, value)
            conn.endheaders()
            with path.open('rb') as handle:
                for chunk in iter(lambda: handle.read(_TIKA_UPLOAD_CHUNK_BYTES), b''):
                    conn.send(chunk)
            response = conn.getresponse()
            raw_body = _read_tika_response(response)
            charset = response.headers.get_content_charset('utf-8') or 'utf-8'
            decoded = raw_body.decode(charset, errors='replace')
            if int(response.status) >= 400:
                raise TikaParseError(
                    f'HTTP {response.status} {decoded.strip()}'.strip(),
                    code='tika_http_error',
                    status_code=int(response.status),
                    response_body=decoded,
                )
            return decoded
        except TikaParseError:
            raise
        except (OSError, http.client.HTTPException) as exc:
            raise TikaParseError(
                f'transport_error: {exc}',
                code='tika_transport_error',
            ) from exc
        finally:
            try:
                conn.close()
            except Exception:
                pass

    url = f'http://127.0.0.1:{port}{request_path}'
    try:
        with path.open('rb') as handle:
            request = urllib.request.Request(url=url, data=handle, headers=headers, method='PUT')
            with urllib.request.urlopen(request, timeout=timeout) as response:
                charset = response.headers.get_content_charset('utf-8')
                return _read_tika_response(response).decode(charset, errors='replace')
    except urllib.error.HTTPError as exc:
        body = ''
        try:
            body = exc.read(64 * 1024).decode('utf-8', errors='replace')
        except Exception:
            body = ''
        raise TikaParseError(
            f'HTTP {exc.code} {body.strip()}'.strip(),
            code='tika_http_error',
            status_code=int(getattr(exc, 'code', 0) or 0),
            response_body=body,
        ) from exc
    except OSError as exc:
        raise TikaParseError(
            f'transport_error: {exc}',
            code='tika_transport_error',
        ) from exc


def _extract_rmeta_text(metadata: object) -> str:
    if isinstance(metadata, dict):
        return _extract_rmeta_text_from_record(metadata)
    if isinstance(metadata, list):
        values = [
            _extract_rmeta_text_from_record(record)
            for record in metadata
            if isinstance(record, dict)
        ]
        return '\n\n'.join(item for item in values if item.strip())
    return ''


def _extract_rmeta_text_from_record(record: dict[str, object]) -> str:
    for key in ('X-TIKA:content', 'content'):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ''


def _download_file(url: str, destination: Path, *, progress_callback=None, stage: str = 'download') -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url=url, headers={'User-Agent': 'Caelune/1.0'})
    with urllib.request.urlopen(request, timeout=30) as response, destination.open('wb') as handle:
        total = int(response.headers.get('Content-Length', '0') or 0)
        downloaded = 0
        while True:
            chunk = response.read(1024 * 256)
            if not chunk:
                break
            handle.write(chunk)
            downloaded += len(chunk)
            _emit_progress(
                progress_callback,
                stage=stage,
                downloaded=downloaded,
                total=total,
                detail=f'Downloading {destination.name}',
            )


def _safe_extract_zip_entry_target(destination_root: Path, info: zipfile.ZipInfo) -> Path:
    raw_name = str(info.filename or '').replace('\\', '/')
    if not raw_name or raw_name.startswith('/'):
        raise RuntimeError(f'Unsafe archive entry path: {info.filename!r}')
    drive, _ = ntpath.splitdrive(raw_name)
    if drive:
        raise RuntimeError(f'Unsafe archive entry drive path: {info.filename!r}')
    parts = PurePosixPath(raw_name).parts
    if not parts or any(part in ('', '.', '..') for part in parts):
        raise RuntimeError(f'Unsafe archive entry traversal path: {info.filename!r}')
    mode = (int(info.external_attr or 0) >> 16) & 0o170000
    if mode == 0o120000:
        raise RuntimeError(f'Symlink entries are not allowed in runtime archive: {info.filename!r}')
    target = (destination_root / Path(*parts)).resolve()
    if target != destination_root and not target.is_relative_to(destination_root):
        raise RuntimeError(f'Archive entry escaped destination directory: {info.filename!r}')
    return target


def _extract_jre_archive(archive_path: Path, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    destination_root = destination.resolve()
    total_extracted_bytes = 0
    with zipfile.ZipFile(archive_path) as archive:
        infos = archive.infolist()
        if len(infos) > MAX_JRE_ARCHIVE_FILES:
            raise RuntimeError(f'JRE archive contains too many entries ({len(infos)} > {MAX_JRE_ARCHIVE_FILES}).')
        for info in infos:
            target = _safe_extract_zip_entry_target(destination_root, info)
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            declared_size = max(int(info.file_size or 0), 0)
            if total_extracted_bytes + declared_size > MAX_JRE_ARCHIVE_BYTES:
                raise RuntimeError('JRE archive exceeds maximum uncompressed size limit.')
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info, 'r') as src, target.open('wb') as dst:
                while True:
                    chunk = src.read(1024 * 256)
                    if not chunk:
                        break
                    total_extracted_bytes += len(chunk)
                    if total_extracted_bytes > MAX_JRE_ARCHIVE_BYTES:
                        raise RuntimeError('JRE archive exceeded maximum uncompressed size limit during extraction.')
                    dst.write(chunk)
    java_candidates = [path.parent.parent for path in destination.rglob('java.exe')]
    if not java_candidates:
        java_candidates = [path.parent.parent for path in destination.rglob('java')]
    if not java_candidates:
        raise RuntimeError('The downloaded JRE archive does not contain a Java executable.')
    return min(java_candidates, key=lambda item: len(item.parts))


def _find_java_executable(jre_root: Path) -> Path | None:
    candidates = [
        jre_root / 'bin' / 'java.exe',
        jre_root / 'bin' / 'java',
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    if not jre_root.exists():
        return None
    for pattern in ('java.exe', 'java'):
        for candidate in jre_root.rglob(pattern):
            if candidate.name.lower().startswith('java') and candidate.parent.name == 'bin':
                return candidate
    return None


_KERNEL32_JOB_API = None


def _kernel32_job_api():
    global _KERNEL32_JOB_API
    if _KERNEL32_JOB_API is None:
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
        kernel32.IsProcessInJob.argtypes = [
            ctypes.wintypes.HANDLE,
            ctypes.wintypes.HANDLE,
            ctypes.POINTER(ctypes.wintypes.BOOL),
        ]
        kernel32.IsProcessInJob.restype = ctypes.wintypes.BOOL
        kernel32.CloseHandle.argtypes = [ctypes.wintypes.HANDLE]
        kernel32.CloseHandle.restype = ctypes.wintypes.BOOL
        _KERNEL32_JOB_API = kernel32
    return _KERNEL32_JOB_API


def _assign_process_kill_on_close_job(pid: int):
    if os.name != 'nt' or pid <= 0:
        return None
    kernel32 = _kernel32_job_api()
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
    PROCESS_SET_QUOTA = 0x0100
    PROCESS_TERMINATE = 0x0001

    info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    result = kernel32.SetInformationJobObject(
        job,
        JobObjectExtendedLimitInformation,
        ctypes.byref(info),
        ctypes.sizeof(info),
    )
    if not result:
        kernel32.CloseHandle(job)
        return None
    process_handle = kernel32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, pid)
    if not process_handle:
        kernel32.CloseHandle(job)
        return None
    try:
        assigned = kernel32.AssignProcessToJobObject(job, process_handle)
    finally:
        kernel32.CloseHandle(process_handle)
    if not assigned:
        kernel32.CloseHandle(job)
        return None
    return job


__all__ = [
    'DEFAULT_TIKA_MAX_HEAP_MB',
    'DEFAULT_TIKA_PORT',
    'HEALTHCHECK_PATH',
    'JRE_ARCHIVE_SHA256',
    'JRE_DOWNLOAD_URL',
    'JRE_RELEASE_NAME',
    'MAX_JRE_ARCHIVE_BYTES',
    'MAX_JRE_ARCHIVE_FILES',
    'MAX_TIKA_FILE_BYTES',
    'TIKA_DOWNLOAD_URL',
    'TIKA_JAR_NAME',
    'TIKA_JAR_SHA512',
    'TikaParseError',
    'TikaParsedContent',
    'TIKA_VERSION',
    'TikaRuntimeLayout',
    'TikaSidecarManager',
    'build_manual_install_context',
    'check_tika_health',
    'compute_tika_parse_timeout',
    'detect_tika_runtime',
    'install_tika_runtime',
    'parse_file_with_tika',
    'runtime_layout',
]
