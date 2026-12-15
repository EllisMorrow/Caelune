from __future__ import annotations

import atexit
import ctypes
import json
import logging
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import asdict, fields, replace
from pathlib import Path
from typing import Callable

from .config import AppConfig, ensure_data_paths, normalize_vault_path
from .models import (
    QueryInsights,
    QueryLimitRecommendation,
    QueryResult,
    RerankOutcome,
    SearchHit,
)
from .service import OmniClipService, release_process_query_resources
from .vector_index import semantic_query_session, snapshot_session_index_versions

DEFAULT_QUERY_WORKER_IDLE_SECONDS = 300.0
_QUERY_WORKER_AUTH_ENV = 'OMNICLIP_QUERY_WORKER_TOKEN'
_QUERY_WORKER_STARTUP_TIMEOUT_SECONDS = 15.0
_QUERY_WORKER_PING_TIMEOUT_SECONDS = 2.0
_QUERY_WORKER_POLL_SECONDS = 0.1
LOGGER = logging.getLogger(__name__)


def query_worker_command(*, request_path: Path, output_path: Path, progress_path: Path) -> list[str]:
    args = [
        '--query-worker',
        '--request',
        str(request_path),
        '--output',
        str(output_path),
        '--progress',
        str(progress_path),
    ]
    if getattr(sys, 'frozen', False):
        return [sys.executable, *args]
    launcher = Path(__file__).resolve().parents[1] / 'launcher.py'
    return [sys.executable, str(launcher), *args]


def query_worker_environment() -> dict[str, str]:
    environment = dict(os.environ)
    environment['OMNICLIP_INTERNAL_WORKER'] = '1'
    environment['PYTHONUNBUFFERED'] = '1'
    return environment


def query_worker_creationflags() -> int:
    if os.name != 'nt':
        return 0
    subprocess_module = __import__('subprocess')
    return (
        getattr(subprocess_module, 'CREATE_NO_WINDOW', 0x08000000)
        | getattr(subprocess_module, 'BELOW_NORMAL_PRIORITY_CLASS', 0x00004000)
    )


def _json_default(value: object):
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f'Object of type {value.__class__.__name__} is not JSON serializable')


def write_json_atomic(target: Path, payload: dict[str, object]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f'{target.name}.{os.getpid()}.tmp')
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, default=_json_default),
        encoding='utf-8',
    )
    os.replace(temporary, target)


def config_to_payload(config: AppConfig) -> dict[str, object]:
    return dict(asdict(config))


def config_from_payload(payload: dict[str, object]) -> AppConfig:
    allowed = {item.name for item in fields(AppConfig)}
    values = {key: value for key, value in dict(payload or {}).items() if key in allowed}
    return AppConfig(**values)


def query_result_to_payload(result: QueryResult) -> dict[str, object]:
    return asdict(result)


def query_result_from_payload(payload: dict[str, object]) -> QueryResult:
    insights_payload = dict(payload.get('insights') or {})
    recommendation_payload = insights_payload.get('recommendation')
    reranker_payload = insights_payload.get('reranker')
    insights_payload['runtime_warnings'] = tuple(insights_payload.get('runtime_warnings') or ())
    insights_payload['runtime_requirements'] = tuple(
        dict(item)
        for item in (insights_payload.get('runtime_requirements') or ())
        if isinstance(item, dict)
    )
    insights_payload['scoped_warnings'] = tuple(tuple(item) for item in (insights_payload.get('scoped_warnings') or ()))
    insights_payload['trace_lines'] = tuple(insights_payload.get('trace_lines') or ())
    insights_payload['recommendation'] = (
        QueryLimitRecommendation(**dict(recommendation_payload))
        if isinstance(recommendation_payload, dict)
        else None
    )
    insights_payload['reranker'] = (
        RerankOutcome(**dict(reranker_payload))
        if isinstance(reranker_payload, dict)
        else None
    )
    allowed_insight_fields = {item.name for item in fields(QueryInsights)}
    insights = QueryInsights(
        **{key: value for key, value in insights_payload.items() if key in allowed_insight_fields}
    )
    hits = [SearchHit(**dict(item)) for item in list(payload.get('hits') or ())]
    return QueryResult(
        hits=hits,
        context_text=str(payload.get('context_text') or ''),
        insights=insights,
    )


def _selected_vaults(config: AppConfig) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    raw_values = list(getattr(config, 'md_selected_vault_paths', ()) or ())
    if not raw_values:
        raw_values = [getattr(config, 'vault_path', '')]
    for raw_value in raw_values:
        normalized = normalize_vault_path(raw_value)
        lowered = normalized.lower()
        if not normalized or lowered in seen:
            continue
        seen.add(lowered)
        ordered.append(normalized)
    return ordered


def _decorate_hits(hits: list[SearchHit], *, vault_path: str, multi_vault: bool) -> list[SearchHit]:
    if not multi_vault:
        return [replace(hit, source_vault_path=vault_path) for hit in hits]
    vault_name = Path(vault_path).name or vault_path
    decorated: list[SearchHit] = []
    for hit in hits:
        source_label = str(getattr(hit, 'source_label', '') or '').strip()
        source_label = f'{vault_name} · {source_label}' if source_label else vault_name
        decorated.append(replace(hit, source_label=source_label, source_vault_path=vault_path))
    return decorated


@semantic_query_session()
def execute_query_request(
    request: dict[str, object],
    *,
    on_progress: Callable[[dict[str, object]], None] | None = None,
    release_process_resources: bool = True,
) -> tuple[QueryResult, dict[str, object]]:
    request_started_at = time.perf_counter()
    config = config_from_payload(dict(request.get('config') or {}))
    query_text = str(request.get('query_text') or '').strip()
    if not query_text:
        raise ValueError('Query text is empty.')
    score_threshold = float(request.get('score_threshold') or 0.0)
    allowed_families = tuple(
        str(item).strip().lower()
        for item in list(request.get('allowed_families') or ())
        if str(item).strip()
    )
    copy_result = bool(request.get('copy_result'))
    query_mode = str(request.get('query_mode') or 'hybrid').strip() or 'hybrid'
    # MD selection controls only Markdown. The extensions page owns a
    # separate registry and indexes in the active workspace.
    md_vaults = _selected_vaults(config) if 'markdown' in allowed_families else []
    selected_vaults = list(md_vaults)
    owner = normalize_vault_path(config.vault_path)
    extensions = tuple(f for f in allowed_families if f in ('pdf', 'tika'))
    if extensions and owner and owner.lower() not in {v.lower() for v in selected_vaults}:
        selected_vaults.append(owner)
    if not selected_vaults:
        raise RuntimeError('No markdown vault is enabled for querying.')

    total = len(selected_vaults)
    # Pre-snapshot baseline LanceDB versions for all participating vaults before querying vault #1.
    try:
        table_dirs = [
            ensure_data_paths(getattr(config, 'data_root', None), vp).state_dir / 'lancedb' / 'chunks.lance'
            for vp in selected_vaults
        ]
        snapshot_session_index_versions(table_dirs)
    except Exception:
        pass
    merged_hits: list[SearchHit] = []
    runtime_warnings: list[str] = []
    scoped_warnings: list[tuple[str, str]] = []
    runtime_requirements: list[dict[str, object]] = []
    trace_lines: list[str] = []
    snapshots: dict[str, dict[str, object]] = {}
    shared_reranker = None
    single_result: QueryResult | None = None
    try:
        for index, vault_path in enumerate(selected_vaults, start=1):
            families = ('markdown',) if vault_path in md_vaults else ()
            if vault_path.lower() == owner.lower():
                families += extensions
            vault_config = replace(
                config,
                vault_path=vault_path,
                md_selected_vault_paths=list(md_vaults),
            )
            paths = ensure_data_paths(getattr(vault_config, 'data_root', None), vault_path)
            service = OmniClipService(vault_config, paths)
            if shared_reranker is None:
                shared_reranker = service.reranker
            else:
                service.reranker = shared_reranker
            try:
                snapshot = service.status_snapshot()
                snapshots[vault_path] = dict(snapshot)
                available = {
                    str(item).strip().lower()
                    for item in snapshot.get('query_available_families', ())
                    if str(item).strip()
                }
                # Let the broker explain disabled/missing extension indexes.
                if families == ('markdown',) and 'markdown' not in available:
                    if on_progress is not None:
                        on_progress({
                            'stage_status': 'skip_unavailable',
                            'overall_percent': index / max(total, 1) * 100.0,
                            'vault_path': vault_path,
                            'current_path': vault_path,
                        })
                    scoped_warnings.append((vault_path, 'vault_sources_unavailable'))
                    continue

                def emit_inner(payload: dict[str, object]) -> None:
                    if on_progress is None:
                        return
                    progress = dict(payload or {})
                    inner_percent = float(progress.get('overall_percent', 0.0) or 0.0)
                    progress['overall_percent'] = (
                        (index - 1) + max(0.0, min(inner_percent, 100.0)) / 100.0
                    ) / max(total, 1) * 100.0
                    progress.update(vault_index=index, vault_total=total)
                    progress['vault_path'] = vault_path
                    progress.setdefault('current_path', vault_path)
                    progress.setdefault('stage_status', 'query_vault')
                    on_progress(progress)

                result = service.query(
                    query_text,
                    copy_result=copy_result,
                    score_threshold=score_threshold,
                    allowed_families=families,
                    on_progress=emit_inner,
                    query_mode=query_mode,
                )
                single_result = result
                merged_hits.extend(
                    _decorate_hits(
                        list(getattr(result, 'hits', ()) or ()),
                        vault_path=vault_path,
                        multi_vault=total > 1,
                    )
                )
                insights = getattr(result, 'insights', None)
                if insights is not None:
                    warnings = tuple(getattr(insights, 'runtime_warnings', ()) or ())
                    runtime_warnings.extend(warnings)
                    scoped_warnings.extend((vault_path, warning) for warning in warnings
                                           if not warning.startswith(('pdf_', 'tika_')))
                    for requirement in tuple(getattr(insights, 'runtime_requirements', ()) or ()):
                        if not isinstance(requirement, dict):
                            continue
                        enriched = dict(requirement)
                        enriched.setdefault('vault_path', vault_path)
                        runtime_requirements.append(enriched)
                    trace_lines.extend(tuple(getattr(insights, 'trace_lines', ()) or ()))
            finally:
                service.close(release_process_resources=False)

        if total == 1 and single_result is not None:
            return single_result, dict(snapshots.get(selected_vaults[0]) or {})
        merged_hits.sort(key=lambda hit: float(getattr(hit, 'score', 0.0) or 0.0), reverse=True)
        final_limit = max(int(getattr(config, 'query_limit', 15) or 15), 1)
        final_hits = merged_hits[:final_limit]
        unique_requirements: list[dict[str, object]] = []
        seen_requirements: set[str] = set()
        for requirement in runtime_requirements:
            marker = json.dumps(requirement, ensure_ascii=False, sort_keys=True, default=_json_default)
            if marker in seen_requirements:
                continue
            seen_requirements.add(marker)
            unique_requirements.append(requirement)
        result = QueryResult(
            hits=final_hits,
            context_text='',
            insights=QueryInsights(
                elapsed_ms=max(int((time.perf_counter() - request_started_at) * 1000), 0),
                selected_hits=len(final_hits),
                runtime_warnings=tuple(dict.fromkeys(runtime_warnings)),
                runtime_requirements=tuple(unique_requirements),
                trace_lines=tuple(trace_lines),
                scoped_warnings=tuple(dict.fromkeys(scoped_warnings)),
                query_plan={
                    'mode': 'multi_vault_fanout' if total > 1 else query_mode,
                    'vaults': list(selected_vaults),
                },
            ),
        )
        return result, {
            'mode': 'multi_vault_fanout' if total > 1 else query_mode,
            'vaults': list(selected_vaults),
            'vault_snapshots': snapshots,
        }
    finally:
        if release_process_resources:
            release_process_query_resources()


def run_query_worker(*, request_path: str, output_path: str, progress_path: str) -> int:
    request_target = Path(request_path)
    output_target = Path(output_path)
    progress_target = Path(progress_path)

    def emit_progress(payload: dict[str, object]) -> None:
        write_json_atomic(progress_target, dict(payload))

    try:
        request = json.loads(request_target.read_text(encoding='utf-8'))
        # This worker exits immediately after writing its response. Explicitly
        # moving or destroying large CUDA models before that write can crash
        # inside PyTorch native code and discard an otherwise completed query.
        # Let Windows reclaim the process resources after the response is safe.
        result, status_snapshot = execute_query_request(
            request,
            on_progress=emit_progress,
            release_process_resources=False,
        )
        payload = {
            'status': 'ok',
            'query_text': str(request.get('query_text') or ''),
            'copied': bool(request.get('copy_result')),
            'score_threshold': float(request.get('score_threshold') or 0.0),
            'allowed_families': list(request.get('allowed_families') or ()),
            'result': query_result_to_payload(result),
            'status_snapshot': status_snapshot,
        }
        write_json_atomic(output_target, payload)
        return 0
    except BaseException as exc:
        try:
            write_json_atomic(output_target, {
                'status': 'error',
                'error_class': exc.__class__.__name__,
                'error_message': str(exc).strip() or exc.__class__.__name__,
                'traceback': traceback.format_exc(),
            })
        except OSError:
            pass
        return 1


def query_worker_daemon_command(
    *,
    worker_port: int,
    idle_timeout: float | None = DEFAULT_QUERY_WORKER_IDLE_SECONDS,
) -> list[str]:
    timeout_arg = '0' if (idle_timeout is None or float(idle_timeout) <= 0) else f'{max(float(idle_timeout), 0.1):.3f}'
    args = [
        '--query-worker',
        '--worker-port',
        str(int(worker_port)),
        '--idle-timeout',
        timeout_arg,
    ]
    if getattr(sys, 'frozen', False):
        return [sys.executable, *args]
    launcher = Path(__file__).resolve().parents[1] / 'launcher.py'
    return [sys.executable, str(launcher), *args]


def query_worker_daemon_environment(*, auth_token: str) -> dict[str, str]:
    environment = query_worker_environment()
    environment[_QUERY_WORKER_AUTH_ENV] = str(auth_token)
    return environment


def query_worker_runtime_signature(request: dict[str, object] | AppConfig) -> tuple[object, ...]:
    if isinstance(request, AppConfig):
        cfg = config_to_payload(request)
    else:
        cfg = dict((request or {}).get('config') or {})
    raw_data_root = str(cfg.get('data_root') or '').strip()
    norm_data_root = str(Path(raw_data_root).expanduser().resolve()).lower() if raw_data_root else ''
    return (
        norm_data_root,
        str(cfg.get('vector_backend') or 'disabled').strip().lower(),
        str(cfg.get('vector_model') or '').strip(),
        str(cfg.get('vector_runtime') or 'torch').strip().lower(),
        str(cfg.get('vector_device') or 'auto').strip().lower(),
        bool(cfg.get('require_gpu', False)),
        str(cfg.get('onnx_reranker_precision', 'auto')),
        bool(cfg.get('vector_local_files_only', False)),
        bool(cfg.get('reranker_enabled', False)),
        str(cfg.get('reranker_model') or '').strip(),
    )


def _recv_json_line(
    sock: socket.socket,
    recv_buffer: bytearray,
    *,
    timeout: float | None = None,
) -> tuple[str, dict[str, object] | None]:
    """Read one newline-delimited JSON object without touching BufferedReader state."""
    sock.settimeout(timeout)
    while True:
        newline_idx = recv_buffer.find(b'\n')
        if newline_idx >= 0:
            raw_line = bytes(recv_buffer[:newline_idx])
            del recv_buffer[: newline_idx + 1]
            text = raw_line.decode('utf-8', errors='replace').strip()
            if not text:
                continue
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                return ('corrupt', {'error_message': str(exc), 'raw': text})
            if not isinstance(parsed, dict):
                return ('corrupt', {'error_message': 'JSON message must be an object'})
            return ('msg', parsed)
        chunk = sock.recv(65536)
        if not chunk:
            return ('eof', None)
        recv_buffer.extend(chunk)


def run_query_worker_daemon(
    *,
    worker_port: int,
    idle_timeout: float | None = DEFAULT_QUERY_WORKER_IDLE_SECONDS,
) -> int:
    """Serve sequential queries over authenticated loopback TCP until idle or shutdown."""
    port = int(worker_port or 0)
    token = str(os.environ.get(_QUERY_WORKER_AUTH_ENV) or '').strip()
    if port <= 0 or not token:
        return 2

    if idle_timeout is None or float(idle_timeout) <= 0:
        bounded_idle: float | None = None
    else:
        bounded_idle = max(float(idle_timeout), 0.1)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    send_lock = threading.Lock()
    recv_buffer = bytearray()

    def _send_packet(packet: dict[str, object]) -> None:
        encoded = (json.dumps(packet, ensure_ascii=False, default=_json_default) + '\n').encode('utf-8')
        with send_lock:
            sock.sendall(encoded)

    try:
        sock.settimeout(_QUERY_WORKER_STARTUP_TIMEOUT_SECONDS)
        sock.connect(('127.0.0.1', port))
        _send_packet({'auth': token, 'pid': os.getpid()})
        while True:
            try:
                kind, message = _recv_json_line(sock, recv_buffer, timeout=bounded_idle)
            except (TimeoutError, socket.timeout, OSError):
                return 0
            if kind == 'eof':
                return 0
            if kind == 'corrupt' or message is None:
                continue

            op = str(message.get('op') or '').strip().lower()
            if op == 'ping':
                try:
                    _send_packet({'type': 'pong', 'pid': os.getpid()})
                except OSError:
                    return 0
                continue
            if op == 'set_idle_timeout':
                raw_timeout = message.get('idle_timeout')
                if raw_timeout is None or float(raw_timeout) <= 0:
                    bounded_idle = None
                else:
                    bounded_idle = max(float(raw_timeout), 0.1)
                try:
                    _send_packet({'type': 'ack', 'pid': os.getpid()})
                except OSError:
                    return 0
                continue
            if op == 'shutdown':
                try:
                    _send_packet({'type': 'bye', 'pid': os.getpid()})
                except OSError:
                    pass
                return 0
            if op != 'query':
                req_id = str(message.get('request_id') or '')
                try:
                    _send_packet({
                        'type': 'result',
                        'request_id': req_id,
                        'payload': {
                            'status': 'error',
                            'error_class': 'ValueError',
                            'error_message': f'Unsupported query worker op: {op}',
                            'traceback': '',
                        },
                    })
                except OSError:
                    return 0
                continue

            req_id = str(message.get('request_id') or '')
            request = dict(message.get('request') or {})
            sock.settimeout(None)

            def emit_progress(payload: dict[str, object]) -> None:
                try:
                    _send_packet({
                        'type': 'progress',
                        'request_id': req_id,
                        'payload': dict(payload or {}),
                    })
                except OSError:
                    pass

            try:
                result, status_snapshot = execute_query_request(
                    request,
                    on_progress=emit_progress,
                    release_process_resources=False,
                )
                result_payload: dict[str, object] = {
                    'status': 'ok',
                    'worker_pid': os.getpid(),
                    'query_text': str(request.get('query_text') or ''),
                    'copied': bool(request.get('copy_result')),
                    'score_threshold': float(request.get('score_threshold') or 0.0),
                    'allowed_families': list(request.get('allowed_families') or ()),
                    'result': query_result_to_payload(result),
                    'status_snapshot': status_snapshot,
                }
            except BaseException as exc:
                result_payload = {
                    'status': 'error',
                    'worker_pid': os.getpid(),
                    'error_class': exc.__class__.__name__,
                    'error_message': str(exc).strip() or exc.__class__.__name__,
                    'traceback': traceback.format_exc(),
                }
            try:
                _send_packet({
                    'type': 'result',
                    'request_id': req_id,
                    'payload': result_payload,
                })
            except OSError:
                return 0
    except OSError:
        return 1
    finally:
        try:
            sock.close()
        except OSError:
            pass


_QUERY_WORKER_KERNEL32 = None


class _QueryCancelledError(Exception):
    pass


def _query_worker_kernel32():
    global _QUERY_WORKER_KERNEL32
    if _QUERY_WORKER_KERNEL32 is None:
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            wintypes.LPVOID,
            wintypes.DWORD,
        ]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        kernel32.TerminateJobObject.restype = wintypes.BOOL
        kernel32.QueryInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            wintypes.LPVOID,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
        ]
        kernel32.QueryInformationJobObject.restype = wintypes.BOOL
        kernel32.ResumeThread.argtypes = [wintypes.HANDLE]
        kernel32.ResumeThread.restype = wintypes.DWORD
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        _QUERY_WORKER_KERNEL32 = kernel32
    return _QUERY_WORKER_KERNEL32


def _job_object_active_processes(job_handle: int | None) -> int | None:
    if os.name != 'nt' or not job_handle:
        return None
    from ctypes import wintypes

    class _JOBOBJECT_BASIC_ACCOUNTING_INFORMATION(ctypes.Structure):
        _fields_ = [
            ('TotalUserTime', ctypes.c_int64),
            ('TotalKernelTime', ctypes.c_int64),
            ('ThisPeriodTotalUserTime', ctypes.c_int64),
            ('ThisPeriodTotalKernelTime', ctypes.c_int64),
            ('TotalPageFaultCount', wintypes.DWORD),
            ('TotalProcesses', wintypes.DWORD),
            ('ActiveProcesses', wintypes.DWORD),
            ('TotalTerminatedProcesses', wintypes.DWORD),
        ]

    kernel32 = _query_worker_kernel32()
    info = _JOBOBJECT_BASIC_ACCOUNTING_INFORMATION()
    if not kernel32.QueryInformationJobObject(
        ctypes.c_void_p(int(job_handle)),
        1,
        ctypes.byref(info),
        ctypes.sizeof(info),
        None,
    ):
        return None
    return int(info.ActiveProcesses)


class _WindowsJobBoundQueryProcess:
    """Minimal Popen-compatible wrapper backed by a JobObject-bound Win32 process handle."""

    def __init__(self, handle: int, pid: int, job_handle: int) -> None:
        self._handle = int(handle)
        self.pid = int(pid)
        self.job_handle = int(job_handle)
        self.returncode: int | None = None

    def poll(self) -> int | None:
        if self.returncode is not None:
            return self.returncode
        if not self._handle:
            return self.returncode
        import _winapi

        result = _winapi.WaitForSingleObject(self._handle, 0)
        if result == _winapi.WAIT_OBJECT_0:
            self.returncode = _winapi.GetExitCodeProcess(self._handle)
            self._close_handle()
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is not None:
            return self.returncode
        if not self._handle:
            raise OSError('Query worker process handle is already closed.')
        import _winapi

        timeout_ms = _winapi.INFINITE if timeout is None else max(0, int(float(timeout) * 1000))
        result = _winapi.WaitForSingleObject(self._handle, timeout_ms)
        if result == _winapi.WAIT_TIMEOUT:
            raise subprocess.TimeoutExpired(cmd=f'pid:{self.pid}', timeout=timeout or 0)
        self.returncode = _winapi.GetExitCodeProcess(self._handle)
        self._close_handle()
        return self.returncode

    def terminate(self) -> None:
        if self.poll() is not None:
            return
        if self._handle:
            import _winapi

            try:
                _winapi.TerminateProcess(self._handle, 1)
            except OSError:
                pass

    def kill(self) -> None:
        self.terminate()

    def _close_handle(self) -> None:
        if self._handle:
            import _winapi

            try:
                _winapi.CloseHandle(self._handle)
            except OSError:
                pass
            self._handle = 0

    def __del__(self) -> None:
        self._close_handle()


def _spawn_query_process_in_job(
    command: list[str],
    *,
    env: dict[str, str] | None = None,
    cwd: str | None = None,
    creationflags: int = 0,
) -> _WindowsJobBoundQueryProcess:
    """Create a suspended Windows process, bind it to an unnamed JobObject, then resume."""
    import _winapi
    from ctypes import wintypes

    create_suspended = 0x00000004
    kernel32 = _query_worker_kernel32()
    invalid_handle = ctypes.c_void_p(-1).value
    job_handle = kernel32.CreateJobObjectW(None, None)
    if not job_handle or job_handle == invalid_handle:
        raise OSError('Failed to create Windows JobObject for query worker.')

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ('PerProcessUserTimeLimit', ctypes.c_longlong),
            ('PerJobUserTimeLimit', ctypes.c_longlong),
            ('LimitFlags', wintypes.DWORD),
            ('MinimumWorkingSetSize', ctypes.c_size_t),
            ('MaximumWorkingSetSize', ctypes.c_size_t),
            ('ActiveProcessLimit', wintypes.DWORD),
            ('Affinity', ctypes.c_size_t),
            ('PriorityClass', wintypes.DWORD),
            ('SchedulingClass', wintypes.DWORD),
        ]

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ('ReadOperationCount', ctypes.c_ulonglong),
            ('WriteOperationCount', ctypes.c_ulonglong),
            ('OtherOperationCount', ctypes.c_ulonglong),
            ('ReadTransferCount', ctypes.c_ulonglong),
            ('WriteTransferCount', ctypes.c_ulonglong),
            ('OtherTransferCount', ctypes.c_ulonglong),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ('BasicLimitInformation', _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ('IoInfo', _IO_COUNTERS),
            ('ProcessMemoryLimit', ctypes.c_size_t),
            ('JobMemoryLimit', ctypes.c_size_t),
            ('PeakProcessMemoryUsed', ctypes.c_size_t),
            ('PeakJobMemoryUsed', ctypes.c_size_t),
        ]

    hp = 0
    ht = 0
    try:
        # JobObjectExtendedLimitInformation = 9, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = 0x00002000
        if not kernel32.SetInformationJobObject(
            ctypes.c_void_p(int(job_handle)),
            9,
            ctypes.byref(info),
            ctypes.sizeof(info),
        ):
            raise OSError('Failed to configure Windows JobObject limits for query worker.')

        hp, ht, pid, _tid = _winapi.CreateProcess(
            None,
            subprocess.list2cmdline([str(part) for part in command]),
            None,
            None,
            0,
            int(creationflags) | create_suspended,
            env,
            cwd,
            subprocess.STARTUPINFO(),
        )
        assigned = bool(
            kernel32.AssignProcessToJobObject(
                ctypes.c_void_p(int(job_handle)),
                ctypes.c_void_p(int(hp)),
            )
        )
        if not assigned:
            raise OSError('Failed to bind suspended query worker process to Windows JobObject.')
        resumed = int(kernel32.ResumeThread(ctypes.c_void_p(int(ht))))
        if resumed == 0xFFFFFFFF:
            raise OSError('Failed to resume query worker primary thread after JobObject binding.')
        _winapi.CloseHandle(ht)
        ht = 0
        proc = _WindowsJobBoundQueryProcess(hp, pid, int(job_handle))
        hp = 0
        job_handle = 0
        return proc
    except Exception:
        if hp:
            try:
                _winapi.TerminateProcess(hp, 1)
            except OSError:
                pass
            try:
                _winapi.CloseHandle(hp)
            except OSError:
                pass
        if ht:
            try:
                _winapi.CloseHandle(ht)
            except OSError:
                pass
        if job_handle:
            try:
                kernel32.CloseHandle(ctypes.c_void_p(int(job_handle)))
            except Exception:
                pass
        raise


def _signal_query_worker_job_terminate(job_handle: int | None) -> bool:
    if os.name != 'nt' or not job_handle:
        return False
    try:
        kernel32 = _query_worker_kernel32()
        return bool(kernel32.TerminateJobObject(ctypes.c_void_p(int(job_handle)), 1))
    except Exception:
        return False


def _close_query_worker_job(job_handle: int | None) -> None:
    if os.name != 'nt' or not job_handle:
        return
    try:
        kernel32 = _query_worker_kernel32()
        kernel32.CloseHandle(ctypes.c_void_p(int(job_handle)))
    except Exception:
        pass


def _wait_and_close_query_worker_job(
    job_handle: int | None,
    *,
    terminate: bool,
    wait_timeout: float = 5.0,
) -> None:
    if os.name != 'nt' or not job_handle:
        return
    try:
        if terminate:
            _signal_query_worker_job_terminate(job_handle)
            deadline = time.monotonic() + max(0.1, float(wait_timeout))
            while True:
                active = _job_object_active_processes(int(job_handle))
                if active is None or active == 0 or time.monotonic() >= deadline:
                    break
                time.sleep(0.02)
    finally:
        _close_query_worker_job(job_handle)


class ResidentQueryWorkerManager:
    """Manage a persistent reusable query subprocess with idle exit and crash recovery."""

    def __init__(
        self,
        *,
        idle_timeout: float | None = DEFAULT_QUERY_WORKER_IDLE_SECONDS,
        startup_timeout: float = _QUERY_WORKER_STARTUP_TIMEOUT_SECONDS,
        command_builder: Callable[..., list[str]] | None = None,
        env_builder: Callable[..., dict[str, str]] | None = None,
        popen_factory: Callable[..., subprocess.Popen] | None = None,
    ) -> None:
        self._idle_timeout: float | None = (
            None if (idle_timeout is None or float(idle_timeout) <= 0) else max(float(idle_timeout), 0.1)
        )
        self._startup_timeout = max(float(startup_timeout), 0.5)
        self._command_builder = command_builder or query_worker_daemon_command
        self._env_builder = env_builder or query_worker_daemon_environment
        self._popen_factory = popen_factory or subprocess.Popen
        self._query_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._process: subprocess.Popen | None = None
        self._job_handle: int | None = None
        self._daemon_pid: int | None = None
        self._conn: socket.socket | None = None
        self._starting_server: socket.socket | None = None
        self._recv_buffer = bytearray()
        self._signature: tuple[object, ...] | None = None
        self._idle_timer: threading.Timer | None = None
        self._generation = 0
        self._request_seq = 0
        self._in_flight = False
        self._active_cancel_requested = False
        self._pending_idle_sync = False
        self._worker_query_count = 0
        self._last_query_finished_at = 0.0

    @property
    def worker_pid(self) -> int | None:
        with self._state_lock:
            process = self._process
            if process is not None and process.poll() is None:
                return int(self._daemon_pid or process.pid)
            return None

    @staticmethod
    def _reap_resources(
        process: subprocess.Popen | None,
        *,
        job_handle: int | None = None,
        terminate: bool,
    ) -> int | None:
        return_code: int | None = None
        if terminate:
            if job_handle:
                _wait_and_close_query_worker_job(job_handle, terminate=True)
            if process is not None:
                if process.poll() is None:
                    try:
                        process.kill()
                    except OSError:
                        pass
                try:
                    return_code = int(process.wait(timeout=5))
                except (OSError, subprocess.TimeoutExpired):
                    return_code = process.poll()
            return return_code

        if process is not None:
            try:
                return_code = int(process.wait(timeout=5))
            except subprocess.TimeoutExpired:
                if job_handle:
                    _wait_and_close_query_worker_job(job_handle, terminate=True)
                    job_handle = None
                if process.poll() is None:
                    try:
                        process.kill()
                    except OSError:
                        pass
                try:
                    return_code = int(process.wait(timeout=5))
                except (OSError, subprocess.TimeoutExpired):
                    LOGGER.warning('Resident query child process could not be reaped cleanly.')
                    return_code = process.poll()
            except OSError:
                return_code = process.poll()
        if job_handle:
            # Close handle cleanly after graceful child exit (KILL_ON_JOB_CLOSE ensures no stray descendants).
            _close_query_worker_job(job_handle)
        return return_code

    def _cancel_idle_timer_locked(self) -> None:
        timer = self._idle_timer
        self._idle_timer = None
        if timer is not None:
            try:
                timer.cancel()
            except Exception:
                pass

    def _sync_idle_timeout_locked(self, normalized: float | None) -> bool:
        conn = self._conn
        process = self._process
        if conn is None or process is None or process.poll() is not None:
            return False
        try:
            packet = (json.dumps({'op': 'set_idle_timeout', 'idle_timeout': normalized}) + '\n').encode('utf-8')
            conn.settimeout(_QUERY_WORKER_PING_TIMEOUT_SECONDS)
            conn.sendall(packet)
            kind, msg = _recv_json_line(conn, self._recv_buffer, timeout=_QUERY_WORKER_PING_TIMEOUT_SECONDS)
            if kind == 'msg' and isinstance(msg, dict) and msg.get('type') == 'ack':
                self._pending_idle_sync = False
                return True
            LOGGER.warning('Resident query worker returned unexpected ack for set_idle_timeout: %s %s', kind, msg)
            return False
        except Exception as exc:
            LOGGER.warning('Failed to sync idle_timeout=%s to resident query worker: %s', normalized, exc)
            return False

    def _flush_pending_idle_timeout_async(self) -> None:
        if not self._query_lock.acquire(blocking=False):
            return
        try:
            with self._state_lock:
                if (
                    self._pending_idle_sync
                    and self._process is not None
                    and self._process.poll() is None
                    and not self._in_flight
                ):
                    self._sync_idle_timeout_locked(self._idle_timeout)
        finally:
            self._query_lock.release()

    def set_idle_timeout(self, idle_timeout: float | None) -> None:
        normalized = None if (idle_timeout is None or float(idle_timeout) <= 0) else max(float(idle_timeout), 0.1)
        should_sync_async = False
        with self._state_lock:
            self._idle_timeout = normalized
            self._pending_idle_sync = True
            if self._process is not None and self._process.poll() is None and not self._in_flight:
                self._arm_idle_timer_locked()
                should_sync_async = True
        if should_sync_async:
            thread = threading.Thread(target=self._flush_pending_idle_timeout_async, daemon=True)
            thread.start()

    def _arm_idle_timer_locked(self) -> None:
        self._cancel_idle_timer_locked()
        if self._idle_timeout is None or self._idle_timeout <= 0:
            return
        generation = self._generation
        timer = threading.Timer(self._idle_timeout, self._on_idle_timeout, args=(generation,))
        timer.daemon = True
        self._idle_timer = timer
        timer.start()

    def _on_idle_timeout(self, generation: int) -> None:
        if not self._query_lock.acquire(blocking=False):
            return
        try:
            LOGGER.info('Releasing resident query worker due to idle_timeout (timeout_s=%s).', self._idle_timeout)
            self._teardown_and_reap(graceful=True, expected_generation=generation)
        finally:
            self._query_lock.release()

    @staticmethod
    def _append_anonymous_perf_summary(
        request: dict[str, object],
        insights: dict[str, object],
        worker_metrics: dict[str, object],
    ) -> None:
        """Persist a lightweight numeric-only performance summary without query text or vault paths."""
        try:
            cfg = request.get('config') if isinstance(request.get('config'), dict) else {}
            data_root = cfg.get('data_root')
            vault_path = cfg.get('vault_path')
            if not data_root:
                return
            paths = ensure_data_paths(str(data_root), str(vault_path or ''))
            target = paths.state_dir / 'query_perf_summary.jsonl'
            vault_stages: list[dict[str, object]] = []
            for line in (insights.get('trace_lines') or ()):
                text_line = str(line)
                if not text_line.startswith('QUERY_STAGE '):
                    continue
                try:
                    parsed = json.loads(text_line[len('QUERY_STAGE '):])
                except Exception:
                    continue
                if isinstance(parsed, dict):
                    vault_stages.append({
                        'stage_ms': parsed.get('stage_ms') if isinstance(parsed.get('stage_ms'), dict) else {},
                        'candidate_funnel': parsed.get('candidate_funnel') if isinstance(parsed.get('candidate_funnel'), dict) else {},
                        'total_ms': parsed.get('total_ms'),
                        'unaccounted_ms': parsed.get('unaccounted_ms'),
                        'vector_encode_ms': parsed.get('vector_encode_ms'),
                        'vector_model_load_ms': parsed.get('vector_model_load_ms'),
                        'vector_infer_ms': parsed.get('vector_infer_ms'),
                        'vector_model_cache_hit': parsed.get('vector_model_cache_hit'),
                        'encoder_release_reason': parsed.get('encoder_release_reason'),
                        'lancedb_search_ms': parsed.get('lancedb_search_ms'),
                        'query_vector_reused': parsed.get('query_vector_reused'),
                        'query_vector_cache': parsed.get('query_vector_cache'),
                        'rerank_model_load_ms': parsed.get('rerank_model_load_ms'),
                        'rerank_infer_ms': parsed.get('rerank_infer_ms'),
                        'rerank_model_cache_hit': parsed.get('rerank_model_cache_hit'),
                        'rerank_batch_size': parsed.get('rerank_batch_size'),
                    })
            record = {
                'ts': int(time.time()),
                'elapsed_ms': int(insights.get('elapsed_ms', 0) or 0),
                'vault_count': len(vault_stages) or 1,
                'query_model_idle_minutes': int(cfg.get('query_model_idle_minutes', 0) or 0),
                'worker': dict(worker_metrics),
                'vault_stages': vault_stages,
            }
            target.parent.mkdir(parents=True, exist_ok=True)
            existing_lines: list[str] = []
            if target.exists():
                existing_lines = target.read_text(encoding='utf-8', errors='replace').splitlines()[-199:]
            existing_lines.append(json.dumps(record, ensure_ascii=False, sort_keys=True))
            tmp_target = target.with_name(f'{target.name}.{os.getpid()}.tmp')
            tmp_target.write_text('\n'.join(existing_lines) + '\n', encoding='utf-8')
            os.replace(tmp_target, target)
        except Exception as exc:
            LOGGER.warning('Failed to persist anonymous query performance summary (%s).', type(exc).__name__)

    def _pop_state_locked(
        self,
        *,
        expected_generation: int | None = None,
    ) -> tuple[bool, socket.socket | None, socket.socket | None, subprocess.Popen | None, int | None]:
        self._cancel_idle_timer_locked()
        if expected_generation is not None and self._generation != expected_generation:
            return False, None, None, None, None
        starting_server = self._starting_server
        conn = self._conn
        process = self._process
        job_handle = self._job_handle
        if starting_server is None and conn is None and process is None and job_handle is None:
            return False, None, None, None, None
        self._starting_server = None
        self._conn = None
        self._process = None
        self._job_handle = None
        self._daemon_pid = None
        self._recv_buffer = bytearray()
        self._signature = None
        self._generation += 1
        return True, starting_server, conn, process, job_handle

    def _teardown_and_reap(
        self,
        *,
        graceful: bool,
        expected_generation: int | None = None,
    ) -> int | None:
        with self._state_lock:
            present, starting_server, conn, process, job_handle = self._pop_state_locked(
                expected_generation=expected_generation,
            )
        if not present:
            return None
        if starting_server is not None:
            try:
                starting_server.close()
            except OSError:
                pass
        if conn is not None and graceful and process is not None and process.poll() is None:
            try:
                conn.settimeout(1.5)
                conn.sendall((json.dumps({'op': 'shutdown'}) + '\n').encode('utf-8'))
                _recv_json_line(conn, bytearray(), timeout=1.5)
            except OSError:
                pass
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass
        return self._reap_resources(process, job_handle=job_handle, terminate=not graceful)

    def _is_live_and_responsive(self) -> bool:
        with self._state_lock:
            process = self._process
            conn = self._conn
            recv_buf = self._recv_buffer
            generation = self._generation
        if process is None or conn is None:
            return False
        if process.poll() is not None:
            self._teardown_and_reap(graceful=False, expected_generation=generation)
            return False
        try:
            conn.settimeout(_QUERY_WORKER_PING_TIMEOUT_SECONDS)
            conn.sendall((json.dumps({'op': 'ping'}) + '\n').encode('utf-8'))
            kind, msg = _recv_json_line(conn, recv_buf, timeout=_QUERY_WORKER_PING_TIMEOUT_SECONDS)
            if kind == 'msg' and msg is not None and str(msg.get('type') or '') == 'pong':
                return True
        except OSError:
            pass
        self._teardown_and_reap(graceful=False, expected_generation=generation)
        return False

    def _spawn(
        self,
        signature: tuple[object, ...],
        *,
        cancel_event: threading.Event | None = None,
    ) -> None:
        self._teardown_and_reap(graceful=False)
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        process: subprocess.Popen | None = None
        job_handle: int | None = None
        conn: socket.socket | None = None
        generation = 0
        registered = False

        def _is_cancelled() -> bool:
            if cancel_event is not None and cancel_event.is_set():
                return True
            with self._state_lock:
                return self._active_cancel_requested

        try:
            server.bind(('127.0.0.1', 0))
            server.listen(1)
            port = int(server.getsockname()[1])
            auth_token = secrets.token_hex(16)
            command = self._command_builder(worker_port=port, idle_timeout=self._idle_timeout)
            kwargs: dict[str, object] = {
                'env': self._env_builder(auth_token=auth_token),
                'stdin': subprocess.DEVNULL,
                'stdout': subprocess.DEVNULL,
                'stderr': subprocess.DEVNULL,
            }
            creationflags = query_worker_creationflags()
            if creationflags:
                kwargs['creationflags'] = creationflags

            if _is_cancelled():
                raise _QueryCancelledError()

            if os.name == 'nt' and self._popen_factory is subprocess.Popen:
                process = _spawn_query_process_in_job(
                    command,
                    env=dict(kwargs['env']),
                    creationflags=int(creationflags),
                )
                job_handle = process.job_handle
            else:
                process = self._popen_factory(command, **kwargs)
                job_handle = None

            with self._state_lock:
                self._process = process
                self._job_handle = job_handle
                self._starting_server = server
                self._signature = signature
                self._generation += 1
                generation = self._generation
                registered = True
                if self._active_cancel_requested or (cancel_event is not None and cancel_event.is_set()):
                    raise _QueryCancelledError()

            deadline = time.monotonic() + self._startup_timeout
            server.settimeout(_QUERY_WORKER_POLL_SECONDS)
            while True:
                if _is_cancelled():
                    raise _QueryCancelledError()
                if process.poll() is not None:
                    raise RuntimeError(f'Resident query worker exited during startup (code {process.poll()}).')
                if time.monotonic() >= deadline:
                    raise TimeoutError('Timed out waiting for resident query worker connection.')
                try:
                    conn, _addr = server.accept()
                    break
                except (TimeoutError, socket.timeout):
                    continue
                except OSError as exc:
                    if _is_cancelled():
                        raise _QueryCancelledError() from exc
                    raise

            with self._state_lock:
                if self._generation == generation:
                    self._conn = conn
                    self._starting_server = None
                    if self._active_cancel_requested or (cancel_event is not None and cancel_event.is_set()):
                        raise _QueryCancelledError()
            try:
                server.close()
            except OSError:
                pass

            recv_buf = bytearray()
            hello: dict[str, object] | None = None
            while True:
                if _is_cancelled():
                    raise _QueryCancelledError()
                if process.poll() is not None:
                    raise RuntimeError(f'Resident query worker exited before handshake (code {process.poll()}).')
                if time.monotonic() >= deadline:
                    raise TimeoutError('Timed out waiting for resident query worker handshake.')
                try:
                    kind, msg = _recv_json_line(conn, recv_buf, timeout=_QUERY_WORKER_POLL_SECONDS)
                except (TimeoutError, socket.timeout):
                    continue
                except OSError as exc:
                    if _is_cancelled():
                        raise _QueryCancelledError() from exc
                    raise
                if kind == 'msg' and msg is not None:
                    hello = msg
                    break
                raise RuntimeError('Resident query worker failed authentication handshake.')

            if str(hello.get('auth') or '') != auth_token:
                raise RuntimeError('Resident query worker failed authentication handshake.')

            with self._state_lock:
                if self._generation != generation or self._active_cancel_requested or (cancel_event is not None and cancel_event.is_set()):
                    raise _QueryCancelledError()
                self._daemon_pid = int(hello.get('pid') or process.pid)
                self._recv_buffer = recv_buf
        except BaseException:
            if registered:
                self._teardown_and_reap(graceful=False, expected_generation=generation)
            else:
                try:
                    server.close()
                except OSError:
                    pass
                if conn is not None:
                    try:
                        conn.close()
                    except OSError:
                        pass
                self._reap_resources(process, job_handle=job_handle, terminate=True)
            raise

    def run_query(
        self,
        request: dict[str, object],
        *,
        on_progress: Callable[[dict[str, object]], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> tuple[dict[str, object] | None, str]:
        signature = query_worker_runtime_signature(request)
        with self._query_lock:
            if cancel_event is not None and cancel_event.is_set():
                return None, '查询已取消'
            with self._state_lock:
                self._in_flight = True
                self._active_cancel_requested = False
                self._cancel_idle_timer_locked()
                sig_changed = self._process is not None and self._signature != signature
            request_outer_started_at = time.perf_counter()
            worker_spawned = False
            worker_startup_ms = 0.0
            worker_idle_ms = 0.0
            try:
                if sig_changed:
                    self._teardown_and_reap(graceful=True)
                if not self._is_live_and_responsive():
                    spawn_started = time.perf_counter()
                    try:
                        self._spawn(signature, cancel_event=cancel_event)
                    except _QueryCancelledError:
                        return None, '查询已取消'
                    except Exception as exc:
                        LOGGER.error('Failed to spawn resident query worker: %s', exc, exc_info=True)
                        return None, f'查询子进程启动失败：{exc}'
                    worker_spawned = True
                    worker_startup_ms = round((time.perf_counter() - spawn_started) * 1000.0, 2)
                    with self._state_lock:
                        self._worker_query_count = 0
                        self._pending_idle_sync = False
                else:
                    with self._state_lock:
                        if self._last_query_finished_at > 0:
                            worker_idle_ms = round(max(0.0, (time.monotonic() - self._last_query_finished_at) * 1000.0), 2)
                        if self._pending_idle_sync:
                            self._sync_idle_timeout_locked(self._idle_timeout)

                with self._state_lock:
                    conn = self._conn
                    process = self._process
                    recv_buf = self._recv_buffer
                    generation = self._generation
                    self._request_seq += 1
                    req_id = f'q-{self._request_seq}'

                if conn is None or process is None:
                    return None, '查询子进程未能建立连接'

                try:
                    packet = (
                        json.dumps(
                            {'op': 'query', 'request_id': req_id, 'request': request},
                            ensure_ascii=False,
                            default=_json_default,
                        )
                        + '\n'
                    ).encode('utf-8')
                    conn.settimeout(self._startup_timeout)
                    conn.sendall(packet)
                except OSError:
                    with self._state_lock:
                        cancelled = self._active_cancel_requested or (cancel_event is not None and cancel_event.is_set())
                    code = self._teardown_and_reap(graceful=False, expected_generation=generation)
                    if cancelled:
                        return None, '查询已取消'
                    return None, f'查询子进程异常退出（代码 {code if code is not None else -1}）'

                while True:
                    with self._state_lock:
                        cancel_flag = self._active_cancel_requested
                    if cancel_flag or (cancel_event is not None and cancel_event.is_set()):
                        self._teardown_and_reap(graceful=False, expected_generation=generation)
                        return None, '查询已取消'
                    try:
                        kind, msg = _recv_json_line(conn, recv_buf, timeout=_QUERY_WORKER_POLL_SECONDS)
                    except (TimeoutError, socket.timeout):
                        if process.poll() is not None:
                            with self._state_lock:
                                cancelled = self._active_cancel_requested or (cancel_event is not None and cancel_event.is_set())
                            code = self._teardown_and_reap(graceful=False, expected_generation=generation)
                            if cancelled:
                                return None, '查询已取消'
                            return None, f'查询子进程异常退出（代码 {code if code is not None else -1}）'
                        continue
                    except OSError as exc:
                        with self._state_lock:
                            cancelled = self._active_cancel_requested or (cancel_event is not None and cancel_event.is_set())
                        code = self._teardown_and_reap(graceful=False, expected_generation=generation)
                        if cancelled:
                            return None, '查询已取消'
                        return None, f'查询子进程通信中断（{exc}，代码 {code if code is not None else -1}）'

                    if kind == 'eof':
                        with self._state_lock:
                            cancelled = self._active_cancel_requested or (cancel_event is not None and cancel_event.is_set())
                        code = self._teardown_and_reap(graceful=False, expected_generation=generation)
                        if cancelled:
                            return None, '查询已取消'
                        return None, f'查询子进程异常退出（代码 {code if code is not None else -1}）'
                    if kind == 'corrupt' or msg is None:
                        err = str((msg or {}).get('error_message') or 'invalid JSON')
                        self._teardown_and_reap(graceful=False, expected_generation=generation)
                        return None, f'查询子进程返回了损坏的结果：{err}'
                    if str(msg.get('request_id') or '') != req_id:
                        continue

                    msg_type = str(msg.get('type') or '')
                    if msg_type == 'progress':
                        if on_progress is not None:
                            on_progress(dict(msg.get('payload') or {}))
                        continue
                    if msg_type == 'result':
                        with self._state_lock:
                            self._worker_query_count += 1
                            query_count = self._worker_query_count
                            self._last_query_finished_at = time.monotonic()
                            if self._generation == generation and self._process is process:
                                if self._pending_idle_sync:
                                    self._sync_idle_timeout_locked(self._idle_timeout)
                                self._arm_idle_timer_locked()
                        result_payload = dict(msg.get('payload') or {})
                        worker_metrics = {
                            'worker_spawned': worker_spawned,
                            'worker_startup_ms': worker_startup_ms,
                            'worker_query_count': query_count,
                            'worker_idle_ms': worker_idle_ms,
                        }
                        inner_result = result_payload.get('result')
                        insights = (
                            inner_result.get('insights')
                            if isinstance(inner_result, dict) and isinstance(inner_result.get('insights'), dict)
                            else result_payload.get('insights')
                        )
                        if isinstance(insights, dict):
                            outer_elapsed_ms = max(int((time.perf_counter() - request_outer_started_at) * 1000), 0)
                            insights['elapsed_ms'] = max(int(insights.get('elapsed_ms', 0) or 0), outer_elapsed_ms)
                            stage = insights.get('query_stage')
                            if not isinstance(stage, dict):
                                stage = {}
                                insights['query_stage'] = stage
                            stage['worker'] = dict(worker_metrics)
                            raw_trace = insights.get('trace_lines')
                            if isinstance(raw_trace, (list, tuple)):
                                worker_line = f'QUERY_WORKER {json.dumps(worker_metrics, ensure_ascii=False, sort_keys=True)}'
                                insights['trace_lines'] = [*raw_trace, worker_line]
                            self._append_anonymous_perf_summary(request, insights, worker_metrics)
                        return result_payload, ''
            finally:
                with self._state_lock:
                    self._in_flight = False
                    self._active_cancel_requested = False

    def cancel_active(self) -> None:
        with self._state_lock:
            if self._in_flight or self._starting_server is not None or self._conn is not None:
                self._active_cancel_requested = True
            self._cancel_idle_timer_locked()
            starting_server = self._starting_server
            conn = self._conn
            process = self._process
            job_handle = self._job_handle
        if job_handle:
            _signal_query_worker_job_terminate(job_handle)
        if starting_server is not None:
            try:
                starting_server.close()
            except OSError:
                pass
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass
        if process is not None and process.poll() is None:
            try:
                process.kill()
            except OSError:
                pass

    def invalidate_for_config(self, config: AppConfig) -> None:
        target_sig = query_worker_runtime_signature(config)
        with self._state_lock:
            if self._process is None or self._signature == target_sig:
                return
        self.shutdown(graceful=True)

    def shutdown(self, *, graceful: bool = True) -> None:
        if not graceful or not self._query_lock.acquire(blocking=False):
            self.cancel_active()
            with self._query_lock:
                self._teardown_and_reap(graceful=False)
                with self._state_lock:
                    self._active_cancel_requested = False
            return
        try:
            self._teardown_and_reap(graceful=True)
            with self._state_lock:
                self._active_cancel_requested = False
        finally:
            self._query_lock.release()


_RESIDENT_QUERY_WORKER_MANAGER: ResidentQueryWorkerManager | None = None
_RESIDENT_MANAGER_LOCK = threading.Lock()


def get_resident_query_worker_manager() -> ResidentQueryWorkerManager:
    global _RESIDENT_QUERY_WORKER_MANAGER
    with _RESIDENT_MANAGER_LOCK:
        if _RESIDENT_QUERY_WORKER_MANAGER is None:
            _RESIDENT_QUERY_WORKER_MANAGER = ResidentQueryWorkerManager()
        return _RESIDENT_QUERY_WORKER_MANAGER


def shutdown_resident_query_worker(*, graceful: bool = True) -> None:
    with _RESIDENT_MANAGER_LOCK:
        manager = _RESIDENT_QUERY_WORKER_MANAGER
    if manager is not None:
        manager.shutdown(graceful=graceful)


atexit.register(shutdown_resident_query_worker)
