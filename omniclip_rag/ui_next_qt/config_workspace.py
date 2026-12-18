from __future__ import annotations
import ctypes
import json
import os
import stat
import sys
import time
import threading
import logging
import gc
import shutil
import subprocess
import traceback
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from PySide6 import QtCore, QtGui, QtWidgets
from .. import runtime_layout as runtime_layout_mod
from ..app_logging import LOG_BACKUP_COUNT, configure_file_logging
from ..build_control import ResourceSample, format_resource_sample, normalize_build_resource_profile
from ..config import (
    DEFAULT_LOG_FILE_SIZE_MB,
    DEFAULT_QUERY_MODEL_IDLE_MINUTES,
    LOG_FILE_SIZE_MB_MAX,
    LOG_FILE_SIZE_MB_MIN,
    QUERY_MODEL_IDLE_MINUTES_OPTIONS,
    AppConfig,
    UI_SCALE_PERCENT_MAX,
    UI_SCALE_PERCENT_MIN,
    WATCH_RESOURCE_PEAK_OPTIONS,
    build_data_paths,
    default_data_root,
    ensure_data_paths,
    materialize_data_directories,
    load_config,
    normalize_query_model_idle_minutes,
    normalize_ui_scale_percent,
    normalize_ui_theme,
    normalize_ui_theme_mode,
    normalize_vault_path,
    normalize_watch_resource_peak_percent,
    normalize_log_file_size_mb,
    probe_data_root,
    save_config,
)
from ..data_root_bootstrap import known_data_roots as bootstrap_known_data_roots, resolve_and_validate_active_data_root, write_bootstrap_pointer
from ..formatting import format_bytes, format_duration, format_space_report, summarize_preflight
from ..preflight import estimate_model_cache_bytes
from ..service import WATCHDOG_AVAILABLE, OmniClipService
from ..ui_i18n import data_root_probe_summary_text, data_root_reason_text, text, tooltip
from ..ui_shared import merge_page_filter_defaults
from ..vector_index import build_runtime_install_command, cached_acceleration_snapshot, detect_acceleration, get_local_model_dir, hf_repo_cache_dir, inspect_runtime_environment, is_local_model_ready, model_download_guidance_context, release_process_vector_resources, resolve_vector_device, resolve_vector_device_cached, runtime_component_catalog, runtime_component_status, runtime_component_usage, runtime_dependency_issue, runtime_guidance_context, runtime_install_sources
from ..startup_prewarm import STARTUP_IDLE_DELAY_MS, decision_log_payload, evaluate_startup_prewarm, evaluate_startup_status_refresh, read_memory_status
from ..reranker import rank_runtime, get_local_reranker_dir, get_local_reranker_repo_cache_dir, is_local_reranker_ready, release_process_reranker_resources, reranker_download_guidance_context
from ..extensions.models import (
    ExtensionDirectoryState,
    ExtensionIndexState,
    ExtensionSourceDirectory,
    TikaFormatSupportTier,
    TikaRuntimeStatus,
)
from ..extensions.build_state import (
    clear_extension_build_state,
    diagnostics_dir as extension_diagnostics_dir,
    is_process_alive,
    read_extension_build_lease,
    read_extension_build_state,
    release_extension_build_lease,
)
from ..extensions.paths import build_extension_data_paths
from ..extensions.registry import ExtensionRegistry, ExtensionRegistryState
from ..extensions.service import ExtensionService
from ..extensions.runtimes import TikaSidecarManager, build_manual_install_context, detect_tika_runtime, install_tika_runtime, runtime_layout
from ..extensions.tika_catalog import build_tika_format_catalog, merge_tika_format_selections
from .filter_dialogs import PageBlocklistDialog, SensitiveFilterDialog
from .theme import THEME_FAMILY_ORDER, ThemeState, build_theme_preview_icon, scaled
from .runtime_guidance_dialog import RuntimeGuidanceDialog
from .runtime_install_dialog import RuntimeInstallDialog
from .model_download_dialog import ModelDownloadDialog
from .tika_format_dialog import TikaFormatDialog
from .workers import FunctionWorker, ProgressFunctionWorker, RuntimeProbeWorker, ServiceTaskWorker, WatchWorker
REPO_URL = 'https://github.com/EllisMorrow/Caelune'
LOGGER = logging.getLogger(__name__)
_REAL_SUBPROCESS_POPEN = subprocess.Popen


def _build_extension_source_summaries_payload(
    config: AppConfig,
    paths,
    *,
    pdf_paths: list[str],
    tika_paths: list[str],
) -> dict[tuple[str, str], dict[str, object]]:
    summaries: dict[tuple[str, str], dict[str, object]] = {}
    try:
        service = ExtensionService(config, paths)
        for path, summary in service.run_pdf_source_summaries(source_paths=pdf_paths).items():
            summaries[('pdf', normalize_vault_path(path))] = {
                'source_path': str(getattr(summary, 'source_path', '') or path),
                'indexed_files': int(getattr(summary, 'indexed_files', 0) or 0),
                'indexed_chunks': int(getattr(summary, 'indexed_chunks', 0) or 0),
                'vector_documents': int(getattr(summary, 'vector_documents', 0) or 0),
                'last_indexed_mtime': float(getattr(summary, 'last_indexed_mtime', 0.0) or 0.0),
                'has_indexed_data': bool(getattr(summary, 'has_indexed_data', False)),
            }
        for path, summary in service.run_tika_source_summaries(source_paths=tika_paths).items():
            summaries[('tika', normalize_vault_path(path))] = {
                'source_path': str(getattr(summary, 'source_path', '') or path),
                'indexed_files': int(getattr(summary, 'indexed_files', 0) or 0),
                'indexed_chunks': int(getattr(summary, 'indexed_chunks', 0) or 0),
                'vector_documents': int(getattr(summary, 'vector_documents', 0) or 0),
                'last_indexed_mtime': float(getattr(summary, 'last_indexed_mtime', 0.0) or 0.0),
                'has_indexed_data': bool(getattr(summary, 'has_indexed_data', False)),
            }
    except Exception as exc:
        LOGGER.warning('Failed to refresh extension source summaries: %s', exc)
    return summaries


@dataclass(slots=True)
class _DownloadTaskState:
    label_key: str
    kind: str
    repo_id: str
    config: AppConfig
    paths: Any
    target_dir: Path
    hf_home_dir: Path
    repo_cache_dir: Path
    requested_source: str
    active_source: str
    log_path: Path
    pid_path: Path
    result_path: Path
    terminal_title: str
    start_message: str
    local_files_only: bool
    on_success: Any
    on_failure: Any
    success_payload_builder: Any
    launcher_process: subprocess.Popen | None = None
    worker_pid: int | None = None
    worker_job_handle: int | None = None
    log_offset: int = 0
    last_log_size: int = 0
    last_target_bytes: int = 0
    last_cache_bytes: int = 0
    last_material_progress_at: float = 0.0
    last_progress_at: float = 0.0
    last_sample_at: float = 0.0
    started_at: float = 0.0
    source_switched: bool = False


def _download_worker_kernel32():
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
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
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
    kernel32.IsProcessInJob.restype = wintypes.BOOL
    kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    kernel32.ResumeThread.argtypes = [wintypes.HANDLE]
    kernel32.ResumeThread.restype = wintypes.DWORD
    return kernel32


class _WindowsJobBoundProcess:
    """Minimal Popen-compatible process wrapper spawned suspended into a JobObject."""

    def __init__(self, proc_handle: int, pid: int, job_handle: int) -> None:
        self._handle = int(proc_handle)
        self.pid = int(pid)
        self.job_handle = int(job_handle)
        self.returncode: int | None = None

    def poll(self) -> int | None:
        if self.returncode is not None:
            return self.returncode
        if not self._handle:
            return self.returncode
        import _winapi

        if _winapi.WaitForSingleObject(self._handle, 0) == _winapi.WAIT_OBJECT_0:
            self.returncode = _winapi.GetExitCodeProcess(self._handle)
            self._close_handle()
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is not None:
            return self.returncode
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


def _spawn_download_process_in_job(
    command: list[str],
    *,
    cwd: str | None = None,
    creationflags: int = 0,
) -> _WindowsJobBoundProcess:
    """Spawn a Windows process suspended, bind it to an unnamed JobObject, then resume.

    Binding before ResumeThread eliminates any race where a shell or venv shim
    spawns child workers before JobObject assignment completes.
    """
    import _winapi

    create_suspended = 0x00000004
    kernel32 = _download_worker_kernel32()
    invalid_handle = ctypes.c_void_p(-1).value
    job_handle = kernel32.CreateJobObjectW(None, None)
    if not job_handle or job_handle == invalid_handle:
        raise OSError('Failed to create Windows JobObject for download worker.')

    hp = 0
    ht = 0
    try:
        hp, ht, pid, _tid = _winapi.CreateProcess(
            None,
            subprocess.list2cmdline([str(part) for part in command]),
            None,
            None,
            0,
            int(creationflags) | create_suspended,
            None,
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
            raise OSError('Failed to bind suspended download worker process to Windows JobObject.')
        resumed = int(kernel32.ResumeThread(ctypes.c_void_p(int(ht))))
        if resumed == 0xFFFFFFFF:
            raise OSError('Failed to resume download worker primary thread after JobObject binding.')
        _winapi.CloseHandle(ht)
        ht = 0
        proc = _WindowsJobBoundProcess(hp, pid, int(job_handle))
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


def _job_object_active_processes(job_handle: int) -> int | None:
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

    kernel32 = _download_worker_kernel32()
    info = _JOBOBJECT_BASIC_ACCOUNTING_INFORMATION()
    # JobObjectBasicAccountingInformation = 1
    if not kernel32.QueryInformationJobObject(
        ctypes.c_void_p(int(job_handle)),
        1,
        ctypes.byref(info),
        ctypes.sizeof(info),
        None,
    ):
        return None
    return int(info.ActiveProcesses)


def _assign_download_worker_job(proc: subprocess.Popen) -> int | None:
    """Bind the launched terminal/worker tree to an unnamed JobObject on Windows.

    Intentionally avoids JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE so closing the handle
    on completion preserves the `-NoExit` PowerShell progress window.
    """
    if os.name != 'nt' or proc is None:
        return None
    try:
        kernel32 = _download_worker_kernel32()
        invalid_handle = ctypes.c_void_p(-1).value
        job_handle = kernel32.CreateJobObjectW(None, None)
        if not job_handle or job_handle == invalid_handle:
            return None
        raw_handle = int(getattr(proc, '_handle', 0) or 0)
        opened_proc_handle = None
        target_proc_handle = raw_handle
        if not target_proc_handle:
            pid = int(getattr(proc, 'pid', 0) or 0)
            if pid > 0:
                opened_proc_handle = kernel32.OpenProcess(0x0101, False, pid)
                if opened_proc_handle and opened_proc_handle != invalid_handle:
                    target_proc_handle = int(opened_proc_handle)
        try:
            if not target_proc_handle or not kernel32.AssignProcessToJobObject(
                ctypes.c_void_p(job_handle),
                ctypes.c_void_p(target_proc_handle),
            ):
                kernel32.CloseHandle(ctypes.c_void_p(job_handle))
                return None
            return int(job_handle)
        finally:
            if opened_proc_handle and opened_proc_handle != invalid_handle:
                kernel32.CloseHandle(ctypes.c_void_p(opened_proc_handle))
    except Exception:
        return None


def _close_download_worker_job(job_handle: int | None) -> None:
    if os.name != 'nt' or not job_handle:
        return
    try:
        kernel32 = _download_worker_kernel32()
        kernel32.CloseHandle(ctypes.c_void_p(int(job_handle)))
    except Exception:
        return


def _terminate_download_worker_job(job_handle: int | None, *, wait_timeout: float = 5.0) -> bool:
    if os.name != 'nt' or not job_handle:
        return False
    kernel32 = _download_worker_kernel32()
    try:
        terminated = bool(kernel32.TerminateJobObject(ctypes.c_void_p(int(job_handle)), 1))
        if not terminated:
            return False
        deadline = time.monotonic() + max(0.1, float(wait_timeout))
        while True:
            active = _job_object_active_processes(int(job_handle))
            if active == 0:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.02)
    except Exception:
        return False
    finally:
        try:
            kernel32.CloseHandle(ctypes.c_void_p(int(job_handle)))
        except Exception:
            pass


def _is_windows_pid_alive(pid: int, *, job_handle: int | None = None) -> bool:
    if os.name != 'nt' or int(pid or 0) <= 0:
        return False
    from ctypes import wintypes

    kernel32 = _download_worker_kernel32()
    invalid_handle = ctypes.c_void_p(-1).value
    # PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    h_proc = kernel32.OpenProcess(0x1000, False, int(pid))
    if not h_proc or h_proc == invalid_handle:
        return False
    try:
        if job_handle:
            in_job = wintypes.BOOL(False)
            if not kernel32.IsProcessInJob(
                ctypes.c_void_p(h_proc),
                ctypes.c_void_p(int(job_handle)),
                ctypes.byref(in_job),
            ) or not in_job.value:
                return False
        exit_code = wintypes.DWORD(0)
        if not kernel32.GetExitCodeProcess(ctypes.c_void_p(h_proc), ctypes.byref(exit_code)):
            return False
        return int(exit_code.value) == 259
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(h_proc))


class _StartupActivityFilter(QtCore.QObject):
    activity = QtCore.Signal()

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        if event.type() in {
            QtCore.QEvent.Type.KeyPress,
            QtCore.QEvent.Type.MouseButtonPress,
            QtCore.QEvent.Type.Wheel,
            QtCore.QEvent.Type.TouchBegin,
        }:
            self.activity.emit()
        return super().eventFilter(watched, event)


def _read_json_file_shared(path: Path) -> dict[str, object] | None:
    """Read a JSON file without blocking Windows atomic os.replace() writers.

    Python's built-in open() on Windows omits FILE_SHARE_DELETE, which can cause
    os.replace() in a concurrent installer process to fail with WinError 5.
    """
    if not path.exists():
        return None
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        GENERIC_READ = 0x80000000
        FILE_SHARE_ALL = 0x00000001 | 0x00000002 | 0x00000004
        OPEN_EXISTING = 3
        FILE_ATTRIBUTE_NORMAL = 0x00000080
        INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

        kernel32.CreateFileW.argtypes = [
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.LPVOID,
            wintypes.DWORD,
            wintypes.DWORD,
            wintypes.HANDLE,
        ]
        kernel32.CreateFileW.restype = wintypes.HANDLE
        kernel32.ReadFile.argtypes = [
            wintypes.HANDLE,
            wintypes.LPVOID,
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
            wintypes.LPVOID,
        ]
        kernel32.ReadFile.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        handle = kernel32.CreateFileW(
            str(path),
            GENERIC_READ,
            FILE_SHARE_ALL,
            None,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            None,
        )
        if handle == INVALID_HANDLE_VALUE:
            return None
        chunks: list[bytes] = []
        buf = ctypes.create_string_buffer(65536)
        read_count = wintypes.DWORD(0)
        try:
            while True:
                ok = kernel32.ReadFile(handle, buf, len(buf), ctypes.byref(read_count), None)
                if not ok or read_count.value == 0:
                    break
                chunks.append(buf.raw[:read_count.value])
        finally:
            kernel32.CloseHandle(handle)
        raw_text = b''.join(chunks).decode('utf-8', errors='replace')
    else:
        raw_text = path.read_text(encoding='utf-8')
    try:
        payload = json.loads(raw_text)
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


class ConfigWorkspace(QtWidgets.QWidget):
    onnxChecked = QtCore.Signal(str, str)
    statusMessageChanged = QtCore.Signal(str)
    resultSummaryChanged = QtCore.Signal(str)
    runtimeConfigChanged = QtCore.Signal(object, object)
    queryBlockStateChanged = QtCore.Signal(bool, str, str)
    queryReplayRequested = QtCore.Signal()
    logMessageAdded = QtCore.Signal(str)
    showQueryLogRequested = QtCore.Signal()
    uiPreferencesChanged = QtCore.Signal(str, int, str, str, bool)
    tooltipPreferencesChanged = QtCore.Signal(bool)
    def __init__(
        self,
        *,
        config,
        paths,
        language_code: str,
        theme: ThemeState,
        parent: QtWidgets.QWidget | None = None,
        recovery_mode: bool = False,
        recovery_path: str = '',
        recovery_reason_code: str = '',
        recovery_reason_text: str = '',
    ) -> None:
        super().__init__(parent)
        self._initial_preferences_base = replace(config)
        self._config = config
        self._paths = paths
        self._language_code = language_code
        self._theme = theme
        self._recovery_mode = bool(recovery_mode)
        self._recovery_path = str(recovery_path or '').strip()
        self._recovery_reason_code = str(recovery_reason_code or '').strip()
        self._recovery_reason_text = str(recovery_reason_text or '').strip()
        self._saved_vaults = list(getattr(config, 'vault_paths', []))
        self._md_selected_vaults = list(getattr(config, 'md_selected_vault_paths', []) or ([getattr(config, 'vault_path', '')] if getattr(config, 'vault_path', '') else []))
        self._md_vault_table_sync = False
        self._md_vault_snapshots: dict[str, dict[str, object] | None] = {}
        self._md_status_worker: FunctionWorker | None = None
        self._md_watch_workers: dict[str, WatchWorker] = {}
        self._md_watch_modes: dict[str, str] = {}
        self._md_watch_stopping: set[str] = set()
        self._md_batch_queue: list[dict[str, object]] = []
        self._md_batch_results: list[dict[str, object]] = []
        self._md_batch_snapshot: tuple[str, ...] = ()
        self._md_batch_label_key: str | None = None
        self._md_batch_current_vault: str = ''
        self._known_data_roots = bootstrap_known_data_roots()
        if str(getattr(paths, 'global_root', '') or '').strip():
            self._known_data_roots = [str(paths.global_root), *self._known_data_roots]
        self._data_root_ui_sync = False
        self._data_root_switch_prompt_active = False
        self._suppress_next_implicit_data_root_prompt = False
        self._last_data_root_prompt_root = ''
        self._last_data_root_prompt_at = 0.0
        self._busy = False
        self._watch_active = False
        self._watch_stopping = False
        self._watch_mode = 'watchdog'
        self._status_snapshot: dict[str, object] | None = None
        self._extension_registry = ExtensionRegistry()
        self._suppress_extension_vault_refresh = False
        self._extension_state = ExtensionRegistryState()
        self._extension_state_loaded = False
        self._extension_ui_sync = False
        self._tika_runtime_manager = TikaSidecarManager()
        self._tika_runtime_worker: QtCore.QObject | None = None
        self._tika_runtime_worker_mode: str | None = None
        self._tika_runtime_install_progress: dict[str, object] | None = None
        self._extension_task_worker: QtCore.QObject | None = None
        self._extension_task_key: str | None = None
        self._extension_active_source_key: tuple[str, str] | None = None
        self._extension_cancel_event: threading.Event | None = None
        self._extension_summary_worker: FunctionWorker | None = None
        self._extension_summary_active_reload_state = False
        self._extension_summary_refresh_pending = False
        self._extension_summary_pending_context: tuple[AppConfig, Any, bool] | None = None
        self._extension_summary_request_id = 0
        self._extension_resume_prompted: set[str] = set()
        self._extension_global_progress: dict[str, object] | None = None
        self._extension_source_progress: dict[tuple[str, str], str] = {}
        self._extension_source_summaries: dict[tuple[str, str], dict[str, object]] = {}
        self._extension_source_buttons: dict[tuple[str, str], list[QtWidgets.QAbstractButton]] = {}
        self._extension_progress_activity_key = ''
        self._extension_progress_activity_started_at = 0.0
        self._extension_progress_timer = QtCore.QTimer(self)
        self._extension_progress_timer.setInterval(1000)
        self._extension_progress_timer.timeout.connect(self._on_extension_progress_timer_tick)
        self._current_report = None
        self._latest_preflight_snapshot: dict[str, object] | None = None
        self._task_worker: ServiceTaskWorker | None = None
        self._task_success_handler = None
        self._task_outcome_kind: str | None = None
        self._task_outcome_payload: object = None
        self._task_outcome_message = ''
        self._task_outcome_traceback = ''
        self._task_started_at = 0.0
        self._task_paused_started_at = 0.0
        self._task_paused_total_seconds = 0.0
        self._task_last_eta_text = self._tr('task_eta_idle')
        self._latest_task_progress: dict[str, object] | None = None
        self._active_task_key: str | None = None
        self._download_task_state: _DownloadTaskState | None = None
        self._download_log_path: Path | None = None
        self._download_monitor_timer = QtCore.QTimer(self)
        self._download_monitor_timer.setInterval(1000)
        self._download_monitor_timer.timeout.connect(self._poll_download_task)
        self._watch_worker: WatchWorker | None = None
        self._acceleration_payload: dict[str, object] | None = cached_acceleration_snapshot()
        self._device_probe_worker: FunctionWorker | None = None
        self._runtime_refresh_worker: RuntimeProbeWorker | None = None
        self._runtime_verify_worker: RuntimeProbeWorker | None = None
        self._runtime_repair_prepare_worker: RuntimeProbeWorker | None = None
        self._runtime_repair_prepare_token: int = 0
        self._runtime_repair_pending_component: str = ''
        self._runtime_install_process: subprocess.Popen | None = None
        self._closing = False
        self._runtime_install_monitor_timer = QtCore.QTimer(self)
        self._runtime_install_monitor_timer.setInterval(1000)
        self._runtime_install_monitor_timer.timeout.connect(self._poll_runtime_install_progress)
        self._runtime_install_diagnostics_path: Path | None = None
        self._runtime_install_result_path: Path | None = None
        self._runtime_install_started_at = 0.0
        self._runtime_install_component_label = ''
        self._device_probe_scheduled = False
        self._device_runtime_prompt_suppressed = False
        self._live_runtime_sync_suppressed = False
        self._initial_status_worker: ServiceTaskWorker | RuntimeProbeWorker | None = None
        self._initial_status_scheduled = False
        self._startup_status_after_probe = False
        self._startup_status_delay_ms = 0
        self._startup_runtime_refresh_pending = False
        self._startup_runtime_detection_active = False
        self._startup_initial_status_pending = False
        self._startup_auxiliary_tasks_scheduled = False
        self._startup_prewarm_worker: RuntimeProbeWorker | None = None
        self._startup_prewarm_done = False
        self._startup_prewarm_safe_mode = False
        self._startup_prewarm_timer = QtCore.QTimer(self)
        self._startup_prewarm_timer.setSingleShot(True)
        self._startup_prewarm_timer.timeout.connect(self._start_startup_prewarm)
        self._startup_activity_filter = _StartupActivityFilter(self)
        self._startup_activity_filter.activity.connect(self._on_startup_activity)
        self._startup_activity_filter_installed = False
        self._resume_prompt_workspace_id: str | None = None
        self._rebuild_pause_event = __import__('threading').Event()
        self._rebuild_cancel_event = __import__('threading').Event()
        self._task_timer = QtCore.QTimer(self)
        self._task_timer.setInterval(500)
        self._task_timer.timeout.connect(self._tick_task_feedback)
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)
        header_card = QtWidgets.QFrame(self)
        header_card.setObjectName('ConfigHeaderCard')
        header_card.setProperty('card', True)
        header_layout = QtWidgets.QHBoxLayout(header_card)
        header_layout.setContentsMargins(12, 12, 12, 12)
        header_layout.setSpacing(10)
        root.addWidget(header_card)
        title_layout = QtWidgets.QVBoxLayout()
        title_layout.setContentsMargins(0, 0, 0, 0)
        title_layout.setSpacing(6)
        header_layout.addLayout(title_layout, 1)
        workspace_title = QtWidgets.QLabel(self._tr('workspace_title'), header_card)
        workspace_title.setProperty('role', 'cardTitle')
        title_layout.addWidget(workspace_title)
        workspace_subtitle = QtWidgets.QLabel(self._tr('workspace_subtitle'), header_card)
        workspace_subtitle.setProperty('role', 'subtitle')
        workspace_subtitle.setWordWrap(True)
        title_layout.addWidget(workspace_subtitle)
        help_button = QtWidgets.QPushButton(self._tr('help_updates'), header_card)
        help_button.setProperty('variant', 'secondary')
        help_button.setToolTip(self._tip('help_updates'))
        help_button.clicked.connect(self._open_help_and_updates)
        if not self._recovery_mode:
            from .update_check import UpdateCheck
            self.release_check = UpdateCheck(self._language_code.startswith('en'), self)
            header_layout.addWidget(self.release_check.badge, 0, QtCore.Qt.AlignmentFlag.AlignTop)
        header_layout.addWidget(help_button, 0, QtCore.Qt.AlignmentFlag.AlignTop)
        self.sub_tabs = QtWidgets.QTabWidget(self)
        self.sub_tabs.setObjectName('ConfigTabs')
        self.sub_tabs.tabBar().setObjectName('SecondaryTabBar')
        root.addWidget(self.sub_tabs, 1)
        self.start_page, self.start_body = self._make_scroll_tab()
        self.settings_page, self.settings_body = self._make_scroll_tab()
        self.ui_page, self.ui_body = self._make_scroll_tab()
        self.retrieval_page, self.retrieval_body = self._make_scroll_tab()
        self.data_page, self.data_body = self._make_scroll_tab()
        self.extensions_page, self.extensions_body = self._make_scroll_tab()
        self.runtime_page, self.runtime_body = self._make_scroll_tab()
        self.sub_tabs.addTab(self.start_page, self._tr('left_tab_start'))
        self.sub_tabs.addTab(self.settings_page, self._tr('left_tab_settings'))
        self.sub_tabs.addTab(self.runtime_page, self._tr('left_tab_runtime'))
        self.sub_tabs.addTab(self.extensions_page, self._tr('left_tab_extensions'))
        self.sub_tabs.addTab(self.retrieval_page, self._tr('left_tab_retrieval'))
        self.sub_tabs.addTab(self.ui_page, self._tr('left_tab_ui'))
        self.sub_tabs.addTab(self.data_page, self._tr('left_tab_data'))
        self._build_start_page(self.start_body)
        self._build_settings_page(self.settings_body)
        self._build_runtime_page(self.runtime_body)
        self._build_extensions_page(self.extensions_body)
        self._build_retrieval_page(self.retrieval_body)
        self._build_ui_page(self.ui_body)
        self._build_data_page(self.data_body)
        self.device_combo.currentTextChanged.connect(self._on_device_selection_changed)
        self.device_combo.activated.connect(self._commit_device_policy)
        self.backend_combo.currentTextChanged.connect(self._on_runtime_sensitive_setting_changed)
        self.runtime_combo.currentTextChanged.connect(self._on_runtime_sensitive_setting_changed)
        self.model_edit.textChanged.connect(self._on_model_text_changed)
        self.reranker_enabled_check.toggled.connect(self._on_live_runtime_preferences_changed)
        self.reranker_enabled_check.toggled.connect(lambda: self.device_summary_label.setText(self._device_summary()))
        self.export_ai_check.toggled.connect(self._on_live_runtime_preferences_changed)
        self.reranker_model_edit.textChanged.connect(self._on_reranker_model_text_changed)
        self.reranker_model_edit.textChanged.connect(self._on_live_runtime_preferences_changed)
        self.reranker_batch_cpu_edit.textChanged.connect(self._on_live_runtime_preferences_changed)
        self.reranker_batch_cuda_edit.textChanged.connect(self._on_live_runtime_preferences_changed)
        self.rank_precision.currentIndexChanged.connect(self._on_live_runtime_preferences_changed)
        self.rank_precision.currentIndexChanged.connect(lambda: self._refresh_reranker_state() if not self._live_runtime_sync_suppressed else None)
        if self._recovery_mode:
            self._apply_recovery_state_to_controls()
        else:
            self._apply_config_to_controls(self._config, self._paths)
            self._refresh_status_summary(snapshot=None)
    def _tr(self, key: str, **kwargs) -> str:
        return text(self._language_code, key, **kwargs)
    def _tip(self, key: str, **kwargs) -> str:
        return tooltip(self._language_code, key, **kwargs)

    def _recovery_root_display(self) -> str:
        return self._recovery_path or self._active_data_root()

    def _recovery_reason_display(self) -> str:
        if self._recovery_reason_text:
            return self._recovery_reason_text
        return self._format_data_root_reason(self._recovery_reason_code)

    def _recovery_status_text(self) -> str:
        return self._tr(
            'data_root_recovery_status',
            path=self._recovery_root_display(),
            reason=self._recovery_reason_display(),
        )

    def _current_active_data_root(self) -> str:
        return self._recovery_root_display() if self._recovery_mode else self._active_data_root()

    def _format_data_root_reason(self, reason: str = '', detail: str = '') -> str:
        return data_root_reason_text(self._language_code, reason, detail)

    def _selected_data_root_preview_summary(self) -> str:
        selected_root = self._selected_data_root()
        if self._recovery_mode and selected_root == self._recovery_root_display():
            return self._tr(
                'data_root_probe_unavailable',
                path=selected_root,
                reason=self._recovery_reason_display(),
            )
        try:
            probe = self._selected_data_root_probe()
        except Exception as exc:
            return self._tr('data_root_probe_unavailable', path=selected_root, reason=str(exc))
        detected_vault = ''
        if probe.state == 'existing':
            try:
                preview_paths = build_data_paths(Path(selected_root), self.vault_edit.text().strip() or None)
                preview_config = load_config(preview_paths)
            except Exception:
                preview_config = None
            if preview_config is not None and str(preview_config.vault_path or '').strip():
                detected_vault = Path(preview_config.vault_path).name or preview_config.vault_path
        return data_root_probe_summary_text(
            self._language_code,
            probe.state,
            path=selected_root,
            reason=probe.reason,
            detail=probe.detail,
            legacy_environment=probe.legacy_environment,
            detected_vault=detected_vault,
        )

    def _apply_recovery_state_to_controls(self) -> None:
        self._set_known_data_roots(self._known_data_roots, active_root=self._recovery_root_display())
        self.data_root_combo.setCurrentText(self._recovery_root_display())
        self.data_dir_edit.setText(self._recovery_root_display())
        self._refresh_workspace_summary()
        self._update_recovery_notice()
        self.sub_tabs.setCurrentWidget(self.start_page)
        while self.sub_tabs.count() > 1:
            self.sub_tabs.removeTab(self.sub_tabs.count() - 1)
        for button in (
            self.preflight_button,
            self.bootstrap_button,
            self.rebuild_button,
            self.watch_button,
        ):
            button.setEnabled(False)
            button.setToolTip(self._tr('data_root_recovery_action_disabled_tip'))
        self.statusMessageChanged.emit(self._recovery_status_text())
        self._emit_query_block_state()

    def _update_recovery_notice(self) -> None:
        if not self._recovery_mode:
            return
        body = self._tr(
            'data_root_recovery_banner_body',
            path=self._recovery_root_display(),
            reason=self._recovery_reason_display(),
        )
        selected_root = self._selected_data_root()
        if selected_root != self._recovery_root_display():
            body = f"{body}\n\n{self._tr('data_root_recovery_target_prefix', summary=self._selected_data_root_preview_summary())}"
        if hasattr(self, 'recovery_notice_title'):
            self.recovery_notice_title.setText(self._tr('data_root_recovery_banner_title'))
        if hasattr(self, 'recovery_notice_body'):
            self.recovery_notice_body.setText(body)

    def _retry_recovery_data_root(self) -> None:
        if not self._recovery_mode:
            return
        target = self._normalized_data_root(self._recovery_root_display())
        try:
            probe = probe_data_root(target, allow_create=False)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self,
                self._tr('data_root_unavailable_title'),
                self._tr('data_root_switch_probe_invalid_body', path=target, reason=str(exc)),
            )
            return
        if probe.state not in {'existing', 'new'}:
            self._recovery_reason_code = str(probe.reason or self._recovery_reason_code)
            self._recovery_reason_text = self._format_data_root_reason(probe.reason, probe.detail)
            self._update_recovery_notice()
            self.statusMessageChanged.emit(self._recovery_status_text())
            QtWidgets.QMessageBox.information(
                self,
                self._tr('data_root_unavailable_title'),
                self._tr('data_root_switch_probe_invalid_body', path=target, reason=self._recovery_reason_display()),
            )
            return
        try:
            resolved = resolve_and_validate_active_data_root(target)
            if probe.state == 'new':
                materialize_data_directories(build_data_paths(resolved.path))
            write_bootstrap_pointer(
                resolved.path,
                known_data_roots=[*self._known_data_roots, self._recovery_root_display(), str(resolved.path)],
            )
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, self._tr('data_root_unavailable_title'), str(exc))
            return
        self._remember_data_root(str(resolved.path), active_root=str(resolved.path))
        self.statusMessageChanged.emit(self._tr('status_data_root_switch_saved', path=resolved.path))
        self._append_log(self._tr('log_data_root_switch_saved', path=resolved.path))
        self._restart_for_data_root_switch()

    def _exit_application(self) -> None:
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.quit()

    def current_runtime_snapshot(self) -> tuple[AppConfig, Any]:
        """Return the latest live workspace/runtime snapshot from the current controls."""
        return self._collect_config(False, use_data_root_input=False)
    def _normalized_data_root(self, value: str | None) -> str:
        raw = str(value or '').strip()
        if not raw:
            raw = str(default_data_root())
        try:
            return str(Path(raw).expanduser().resolve(strict=False))
        except OSError:
            return str(Path(raw).expanduser())
    def _active_data_root(self) -> str:
        return self._normalized_data_root(getattr(self._paths, 'global_root', default_data_root()))
    def _selected_data_root(self) -> str:
        return self._normalized_data_root(self.data_dir_edit.text())
    def _active_runtime_target_dir(self) -> Path:
        data_root = Path(self._active_data_root())
        return build_data_paths(data_root).shared_root / 'runtime'
    def _set_known_data_roots(self, roots: list[str] | tuple[str, ...], *, active_root: str | None = None) -> None:
        normalized_active = self._normalized_data_root(active_root or self._active_data_root())
        ordered: list[str] = []
        seen: set[str] = set()
        for raw in [normalized_active, *list(roots or [])]:
            normalized = self._normalized_data_root(raw)
            if normalized in seen:
                continue
            seen.add(normalized)
            ordered.append(normalized)
        self._known_data_roots = ordered
        self._data_root_ui_sync = True
        try:
            self.data_root_combo.blockSignals(True)
            self.data_root_combo.clear()
            self.data_root_combo.addItems(self._known_data_roots)
            self.data_root_combo.setCurrentText(normalized_active)
        finally:
            self.data_root_combo.blockSignals(False)
            self._data_root_ui_sync = False
    def _remember_data_root(self, root: str | Path, *, active_root: str | None = None) -> None:
        normalized = self._normalized_data_root(root)
        self._set_known_data_roots([normalized, *self._known_data_roots], active_root=active_root or normalized)
    def _selected_data_root_probe(self, *, allow_create: bool = True):
        return probe_data_root(self._selected_data_root(), allow_create=allow_create)
    def _has_pending_data_root_switch(self) -> bool:
        return self._selected_data_root() != self._current_active_data_root()
    def _pending_data_root_switch_message(self) -> str:
        return self._tr('pending_data_root_switch_body')
    def _guard_pending_data_root_switch(self, *, title_key: str) -> bool:
        if not self._has_pending_data_root_switch():
            return True
        message = self._pending_data_root_switch_message()
        self.statusMessageChanged.emit(message)
        QtWidgets.QMessageBox.information(self, self._tr(title_key), message)
        return False
    def _restart_for_data_root_switch(self) -> bool:
        app = QtWidgets.QApplication.instance()
        if app is None:
            return False
        program = sys.executable
        args = list(sys.argv[1:])
        started = QtCore.QProcess.startDetached(program, args, str(Path.cwd()))
        if started:
            app.quit()
            return True
        QtWidgets.QMessageBox.information(
            self,
            self._tr('data_root_switch_restart_title'),
            self._tr('data_root_switch_restart_body'),
        )
        return False

    def _request_pending_data_root_switch(self) -> None:
        self._prompt_pending_data_root_switch(explicit=False)

    def _can_remove_saved_data_root(self, root: str) -> bool:
        normalized = self._normalized_data_root(root)
        normalized_known = {self._normalized_data_root(item) for item in self._known_data_roots}
        return bool(normalized) and normalized in normalized_known and normalized != self._current_active_data_root()

    def _forget_saved_data_root(self, root: str) -> bool:
        normalized = self._normalized_data_root(root)
        if not self._can_remove_saved_data_root(normalized):
            return False
        active_root = self._current_active_data_root()
        remaining = [item for item in self._known_data_roots if self._normalized_data_root(item) != normalized]
        write_bootstrap_pointer(active_root, known_data_roots=remaining)
        self._set_known_data_roots(remaining, active_root=active_root)
        self.data_root_combo.setCurrentText(active_root)
        self.statusMessageChanged.emit(self._tr('status_ready'))
        self._append_log(self._tr('log_data_root_removed', path=normalized))
        self._refresh_workspace_summary()
        if self._recovery_mode:
            self._update_recovery_notice()
            self._emit_query_block_state()
        return True

    def _known_data_roots_for_switch(self, next_root: str) -> list[str]:
        ordered: list[str] = []
        seen: set[str] = set()
        for candidate in [*self._known_data_roots, self._current_active_data_root(), next_root]:
            normalized = self._normalized_data_root(candidate)
            if not normalized:
                continue
            if normalized in seen:
                continue
            ordered.append(normalized)
            seen.add(normalized)
        return ordered

    def _confirm_pending_data_root_switch(self, selected_root: str, *, probe_state: str) -> str:
        message = (
            self._tr('data_root_switch_confirm_existing_body', path=selected_root)
            if probe_state == 'existing'
            else self._tr('data_root_switch_confirm_new_body', path=selected_root)
        )
        dialog = QtWidgets.QMessageBox(self)
        dialog.setIcon(QtWidgets.QMessageBox.Icon.Question)
        dialog.setWindowTitle(self._tr('data_root_switch_confirm_title'))
        dialog.setText(message)
        remove_button = None
        selected_is_known = self._normalized_data_root(selected_root) in {
            self._normalized_data_root(item) for item in self._known_data_roots
        }
        selected_is_active = self._normalized_data_root(selected_root) == self._current_active_data_root()
        if selected_is_known:
            remove_button = dialog.addButton(self._tr('data_root_switch_confirm_remove'), QtWidgets.QMessageBox.ButtonRole.ActionRole)
            if selected_is_active:
                remove_button.setEnabled(False)
                remove_button.setToolTip(self._tr('saved_data_root_active_forbidden'))
        continue_button = dialog.addButton(self._tr('data_root_switch_confirm_continue'), QtWidgets.QMessageBox.ButtonRole.AcceptRole)
        dialog.addButton(self._tr('data_root_switch_confirm_cancel'), QtWidgets.QMessageBox.ButtonRole.RejectRole)
        dialog.setDefaultButton(continue_button)
        dialog.exec()
        clicked = dialog.clickedButton()
        if clicked is continue_button:
            return 'continue'
        if remove_button is not None and clicked is remove_button and remove_button.isEnabled():
            return 'remove'
        return 'cancel'

    def _prompt_invalid_data_root_action(self, selected_root: str, reason_text: str) -> str:
        dialog = QtWidgets.QMessageBox(self)
        dialog.setIcon(QtWidgets.QMessageBox.Icon.Warning)
        dialog.setWindowTitle(self._tr('data_root_switch_confirm_title'))
        dialog.setText(self._tr('data_root_switch_probe_invalid_body', path=selected_root, reason=reason_text))
        retry_button = dialog.addButton(self._tr('data_root_invalid_choice_retry'), QtWidgets.QMessageBox.ButtonRole.AcceptRole)
        remove_button = None
        if self._can_remove_saved_data_root(selected_root):
            remove_button = dialog.addButton(self._tr('data_root_invalid_choice_remove'), QtWidgets.QMessageBox.ButtonRole.DestructiveRole)
        cancel_button = dialog.addButton(self._tr('data_root_invalid_choice_cancel'), QtWidgets.QMessageBox.ButtonRole.RejectRole)
        dialog.setDefaultButton(retry_button)
        dialog.exec()
        clicked = dialog.clickedButton()
        if clicked is retry_button:
            return 'retry'
        if remove_button is not None and clicked is remove_button:
            return 'remove'
        if clicked is cancel_button:
            return 'cancel'
        return 'cancel'

    def _prompt_pending_data_root_switch(self, *, explicit: bool = False) -> None:
        if self._data_root_ui_sync or not self._has_pending_data_root_switch():
            return
        if not explicit and self._suppress_next_implicit_data_root_prompt:
            self._suppress_next_implicit_data_root_prompt = False
            return
        if self._data_root_switch_prompt_active:
            return
        selected_root = self._selected_data_root()
        now = time.monotonic()
        if (
            selected_root
            and selected_root == self._last_data_root_prompt_root
            and (now - self._last_data_root_prompt_at) < 0.8
        ):
            return
        self._last_data_root_prompt_root = selected_root
        self._last_data_root_prompt_at = now
        if explicit:
            self._suppress_next_implicit_data_root_prompt = True
        try:
            self._data_root_switch_prompt_active = True
            while self._has_pending_data_root_switch():
                selected_root = self._selected_data_root()
                try:
                    probe = self._selected_data_root_probe()
                except Exception as exc:
                    action = self._prompt_invalid_data_root_action(selected_root, str(exc))
                    if action == 'retry':
                        continue
                    if action == 'remove':
                        try:
                            self._forget_saved_data_root(selected_root)
                        except Exception as remove_exc:
                            QtWidgets.QMessageBox.critical(self, self._tr('data_root_switch_confirm_title'), str(remove_exc))
                        return
                    self.data_root_combo.setCurrentText(self._current_active_data_root())
                    self._refresh_workspace_summary()
                    self._emit_query_block_state()
                    return
                if probe.state not in {'existing', 'new'}:
                    reason_text = self._format_data_root_reason(probe.reason, probe.detail)
                    action = self._prompt_invalid_data_root_action(selected_root, reason_text)
                    if action == 'retry':
                        continue
                    if action == 'remove':
                        try:
                            self._forget_saved_data_root(selected_root)
                        except Exception as remove_exc:
                            QtWidgets.QMessageBox.critical(self, self._tr('data_root_switch_confirm_title'), str(remove_exc))
                        return
                    self.data_root_combo.setCurrentText(self._current_active_data_root())
                    self._refresh_workspace_summary()
                    self._emit_query_block_state()
                    return
                action = self._confirm_pending_data_root_switch(selected_root, probe_state=probe.state)
                if action == 'remove':
                    try:
                        self._forget_saved_data_root(selected_root)
                    except Exception as remove_exc:
                        QtWidgets.QMessageBox.critical(self, self._tr('data_root_switch_confirm_title'), str(remove_exc))
                    self.data_root_combo.setCurrentText(self._current_active_data_root())
                    self._refresh_workspace_summary()
                    self._emit_query_block_state()
                    return
                if action != 'continue':
                    self.data_root_combo.setCurrentText(self._current_active_data_root())
                    self._refresh_workspace_summary()
                    self._emit_query_block_state()
                    return
                try:
                    resolved = resolve_and_validate_active_data_root(selected_root)
                    if probe.state == 'new':
                        materialize_data_directories(build_data_paths(resolved.path))
                    write_bootstrap_pointer(
                        resolved.path,
                        known_data_roots=self._known_data_roots_for_switch(str(resolved.path)),
                    )
                except Exception as exc:
                    QtWidgets.QMessageBox.critical(self, self._tr('data_root_switch_confirm_title'), str(exc))
                    self.data_root_combo.setCurrentText(self._current_active_data_root())
                    self._refresh_workspace_summary()
                    self._emit_query_block_state()
                    return
                self._remember_data_root(str(resolved.path), active_root=str(resolved.path))
                self.statusMessageChanged.emit(self._tr('status_data_root_switch_saved', path=resolved.path))
                self._append_log(self._tr('log_data_root_switch_saved', path=resolved.path))
                self._restart_for_data_root_switch()
                return
        finally:
            self._data_root_switch_prompt_active = False
    def _set_button_variant(self, button: QtWidgets.QPushButton, variant: str) -> None:
        button.setProperty('variant', variant)
        style = button.style()
        style.unpolish(button)
        style.polish(button)
        button.update()
    def _make_card(self, title_key: str | None = None) -> tuple[QtWidgets.QFrame, QtWidgets.QVBoxLayout]:
        card = QtWidgets.QFrame(self)
        card.setProperty('card', True)
        layout = QtWidgets.QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)
        if title_key:
            title = QtWidgets.QLabel(self._tr(title_key), card)
            title.setProperty('role', 'cardTitle')
            layout.addWidget(title)
        return card, layout
    def _make_scroll_tab(self) -> tuple[QtWidgets.QWidget, QtWidgets.QWidget]:
        page = QtWidgets.QWidget(self.sub_tabs)
        page_layout = QtWidgets.QVBoxLayout(page)
        page_layout.setContentsMargins(0, 0, 0, 0)
        scroll = QtWidgets.QScrollArea(page)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        page_layout.addWidget(scroll)
        body = QtWidgets.QWidget(scroll)
        body_layout = QtWidgets.QVBoxLayout(body)
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(10)
        body_layout.addStretch(1)
        scroll.setWidget(body)
        return page, body
    def _insert_card(self, parent: QtWidgets.QWidget, index: int, card: QtWidgets.QFrame) -> None:
        parent.layout().insertWidget(index, card)
    def _current_task_elapsed_seconds(self) -> float:
        if not self._task_started_at:
            return 0.0
        paused_extra = max(time.time() - self._task_paused_started_at, 0.0) if self._task_paused_started_at else 0.0
        return max(time.time() - self._task_started_at - self._task_paused_total_seconds - paused_extra, 0.0)
    def _format_elapsed(self, elapsed_seconds: float) -> str:
        total_seconds = max(0, int(elapsed_seconds))
        minutes, seconds = divmod(total_seconds, 60)
        hours, minutes = divmod(minutes, 60)
        if hours:
            return f'{hours:02d}:{minutes:02d}:{seconds:02d}'
        return f'{minutes:02d}:{seconds:02d}'
    def _build_start_page(self, parent: QtWidgets.QWidget) -> None:
        quick_card, quick_layout = self._make_card('quick_start_title')
        self._insert_card(parent, 0, quick_card)
        top_row = QtWidgets.QHBoxLayout()
        quick_layout.addLayout(top_row)
        subtitle = QtWidgets.QLabel(self._tr('quick_start_subtitle'), quick_card)
        subtitle.setProperty('role', 'subtitle')
        subtitle.setWordWrap(True)
        top_row.addWidget(subtitle, 1)
        self.quick_start_button = QtWidgets.QPushButton(quick_card)
        self._set_button_variant(self.quick_start_button, 'secondary')
        self.quick_start_button.setToolTip(self._tip('quick_start_toggle'))
        self.quick_start_button.clicked.connect(self._toggle_quick_start)
        top_row.addWidget(self.quick_start_button)
        self.quick_steps_widget = QtWidgets.QWidget(quick_card)
        steps_layout = QtWidgets.QVBoxLayout(self.quick_steps_widget)
        steps_layout.setContentsMargins(0, 0, 0, 0)
        steps_layout.setSpacing(8)
        for index, key in enumerate(('step_1', 'step_2', 'step_3', 'step_4'), start=1):
            step = QtWidgets.QLabel(self._tr(key), self.quick_steps_widget)
            step.setWordWrap(True)
            step.setProperty('role', 'guide')
            steps_layout.addWidget(step)
        links = QtWidgets.QHBoxLayout()
        for page, key in ((self.settings_page, 'left_tab_settings'), (self.runtime_page, 'left_tab_runtime'),
                          (self.retrieval_page, 'left_tab_retrieval'), (self.extensions_page, 'left_tab_extensions')):
            link = QtWidgets.QPushButton(self._tr(key) + ' ↗', self.quick_steps_widget)
            link.clicked.connect(lambda checked=False, target=page: self.sub_tabs.setCurrentWidget(target))
            links.addWidget(link)
        links.addStretch()
        steps_layout.addLayout(links)
        quick_layout.addWidget(self.quick_steps_widget)
        chips = QtWidgets.QHBoxLayout()
        chips.setSpacing(8)
        quick_layout.addLayout(chips)
        self.vault_chip = QtWidgets.QLabel(quick_card)
        self.model_chip = QtWidgets.QLabel(quick_card)
        self.index_chip = QtWidgets.QLabel(quick_card)
        self.runtime_chip = QtWidgets.QLabel(quick_card)
        for chip in (self.vault_chip, self.model_chip, self.index_chip, self.runtime_chip):
            chip.setMargin(8)
            chips.addWidget(chip)
        chips.addStretch(1)
        if self._recovery_mode:
            recovery_card, recovery_layout = self._make_card()
            self._insert_card(parent, 0, recovery_card)
            self.recovery_notice_title = QtWidgets.QLabel(self._tr('data_root_recovery_banner_title'), recovery_card)
            self.recovery_notice_title.setProperty('role', 'warningTitle')
            recovery_layout.addWidget(self.recovery_notice_title)
            self.recovery_notice_body = QtWidgets.QLabel(recovery_card)
            self.recovery_notice_body.setProperty('role', 'warning')
            self.recovery_notice_body.setWordWrap(True)
            recovery_layout.addWidget(self.recovery_notice_body)
            recovery_actions = QtWidgets.QHBoxLayout()
            recovery_actions.setContentsMargins(0, 0, 0, 0)
            recovery_actions.setSpacing(8)
            recovery_layout.addLayout(recovery_actions)
            self.recovery_retry_button = QtWidgets.QPushButton(self._tr('data_root_unavailable_retry'), recovery_card)
            self._set_button_variant(self.recovery_retry_button, 'primary')
            self.recovery_retry_button.clicked.connect(self._retry_recovery_data_root)
            recovery_actions.addWidget(self.recovery_retry_button)
            self.recovery_choose_button = QtWidgets.QPushButton(self._tr('data_root_unavailable_choose'), recovery_card)
            self._set_button_variant(self.recovery_choose_button, 'secondary')
            self.recovery_choose_button.clicked.connect(self._browse_data_root)
            recovery_actions.addWidget(self.recovery_choose_button)
            self.recovery_exit_button = QtWidgets.QPushButton(self._tr('data_root_unavailable_exit'), recovery_card)
            self._set_button_variant(self.recovery_exit_button, 'ghost')
            self.recovery_exit_button.clicked.connect(self._exit_application)
            recovery_actions.addWidget(self.recovery_exit_button)
            recovery_actions.addStretch(1)
        workspace_card_index = 2 if self._recovery_mode else 1
        actions_card_index = 3 if self._recovery_mode else 2
        status_card_index = 4 if self._recovery_mode else 3
        task_card_index = 5 if self._recovery_mode else 4
        workspace_card, workspace_layout = self._make_card()
        self._insert_card(parent, workspace_card_index, workspace_card)
        form = QtWidgets.QGridLayout()
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(10)
        workspace_layout.addLayout(form)
        self.saved_vault_combo = QtWidgets.QComboBox(workspace_card)
        self.saved_vault_combo.currentTextChanged.connect(self._on_saved_vault_selected)
        self.saved_vault_combo.hide()
        self.vault_edit = QtWidgets.QLineEdit(workspace_card)
        self.vault_edit.hide()
        data_label = QtWidgets.QLabel(self._tr('data_dir_label'), workspace_card)
        data_label.setProperty('role', 'muted')
        form.addWidget(data_label, 0, 0)
        self.data_root_combo = QtWidgets.QComboBox(workspace_card)
        self.data_root_combo.setEditable(True)
        self.data_root_combo.setInsertPolicy(QtWidgets.QComboBox.InsertPolicy.NoInsert)
        self.data_root_combo.setToolTip(self._tip('data_dir'))
        self.data_root_combo.currentTextChanged.connect(self._on_data_root_text_changed)
        self.data_root_combo.activated.connect(lambda _index: self._request_pending_data_root_switch())
        self.data_dir_edit = self.data_root_combo.lineEdit()
        self.data_dir_edit.editingFinished.connect(self._request_pending_data_root_switch)
        form.addWidget(self.data_root_combo, 0, 1)
        browse_data = QtWidgets.QPushButton('...', workspace_card)
        browse_data.setToolTip(self._tip('browse_data'))
        self._set_button_variant(browse_data, 'secondary')
        browse_data.clicked.connect(self._browse_data_root)
        form.addWidget(browse_data, 0, 2)
        self.remove_data_root_button = QtWidgets.QPushButton(self._tr('remove_saved_data_root'), workspace_card)
        self.remove_data_root_button.setToolTip(self._tip('remove_saved_data_root'))
        self._set_button_variant(self.remove_data_root_button, 'secondary')
        self.remove_data_root_button.clicked.connect(self._remove_selected_data_root)
        form.addWidget(self.remove_data_root_button, 0, 3)
        md_label = QtWidgets.QLabel(self._tr('md_vault_table_title'), workspace_card)
        md_label.setProperty('role', 'muted')
        form.addWidget(md_label, 1, 0)
        md_toolbar = QtWidgets.QHBoxLayout()
        md_toolbar.setSpacing(8)
        form.addLayout(md_toolbar, 1, 1, 1, 3)
        self.add_md_vault_button = QtWidgets.QPushButton(self._tr('add_md_vault_button'), workspace_card)
        self.add_md_vault_button.setToolTip(self._tip('browse_vault'))
        self._set_button_variant(self.add_md_vault_button, 'secondary')
        self.add_md_vault_button.clicked.connect(self._browse_vault)
        md_toolbar.addWidget(self.add_md_vault_button)
        md_toolbar.addStretch(1)
        self.md_vault_table = QtWidgets.QTableWidget(workspace_card)
        self.md_vault_table.setColumnCount(6)
        self.md_vault_table.setHorizontalHeaderLabels(
            [
                self._tr('md_vault_col_current'),
                self._tr('md_vault_col_enabled'),
                self._tr('md_vault_col_directory'),
                self._tr('md_vault_col_status'),
                self._tr('md_vault_col_stats'),
                self._tr('md_vault_col_actions'),
            ]
        )
        header_tooltips = {
            0: self._tip('md_primary_vault'),
            1: self._tip('md_selected_scope'),
            2: self._tip('vault'),
            3: self._tr('md_vault_col_status'),
            4: self._tr('md_vault_col_stats'),
            5: self._tr('md_vault_col_actions'),
        }
        for column, tip in header_tooltips.items():
            header_item = self.md_vault_table.horizontalHeaderItem(column)
            if header_item is not None:
                header_item.setToolTip(tip)
        self.md_vault_table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        self.md_vault_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.md_vault_table.setAlternatingRowColors(True)
        self.md_vault_table.setWordWrap(True)
        self.md_vault_table.verticalHeader().setVisible(False)
        self.md_vault_table.verticalHeader().setDefaultSectionSize(scaled(self._theme, 60, minimum=52))
        md_header = self.md_vault_table.horizontalHeader()
        md_header.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        md_header.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        md_header.setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeMode.Stretch)
        md_header.setSectionResizeMode(3, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        md_header.setSectionResizeMode(4, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        md_header.setSectionResizeMode(5, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.md_vault_table.itemChanged.connect(self._handle_md_vault_table_item_changed)
        form.addWidget(self.md_vault_table, 2, 0, 1, 4)
        self.workspace_summary_label = QtWidgets.QLabel(workspace_card)
        self.workspace_summary_label.setWordWrap(True)
        self.workspace_summary_label.setProperty('role', 'guide')
        workspace_layout.addWidget(self.workspace_summary_label)
        actions_card, actions_layout = self._make_card()
        self._insert_card(parent, actions_card_index, actions_card)
        action_row = QtWidgets.QGridLayout()
        action_row.setHorizontalSpacing(8)
        action_row.setVerticalSpacing(8)
        actions_layout.addLayout(action_row)
        self.preflight_button = QtWidgets.QPushButton(self._tr('preflight_button'), actions_card)
        self.preflight_button.setToolTip(self._tip('preflight'))
        self._set_button_variant(self.preflight_button, 'secondary')
        self.preflight_button.clicked.connect(self._run_preflight)
        action_row.addWidget(self.preflight_button, 0, 0)
        self.bootstrap_button = QtWidgets.QPushButton(self._tr('bootstrap_button'), actions_card)
        self.bootstrap_button.setToolTip(self._tip('bootstrap'))
        self._set_button_variant(self.bootstrap_button, 'secondary')
        self.bootstrap_button.clicked.connect(self._run_bootstrap_model)
        action_row.addWidget(self.bootstrap_button, 0, 1)
        self.delete_model_button = QtWidgets.QPushButton(actions_card)
        self._set_button_variant(self.delete_model_button, 'secondary')
        self.delete_model_button.clicked.connect(self._delete_local_model)
        action_row.addWidget(self.delete_model_button, 0, 2)
        self.rebuild_button = QtWidgets.QPushButton(self._tr('rebuild_button'), actions_card)
        self.rebuild_button.setToolTip(self._tip('rebuild'))
        self._set_button_variant(self.rebuild_button, 'primary')
        self.rebuild_button.clicked.connect(self._run_rebuild)
        action_row.addWidget(self.rebuild_button, 1, 0)
        self.watch_button = QtWidgets.QPushButton(actions_card)
        self.watch_button.setToolTip(self._tip('watch'))
        self.watch_button.clicked.connect(self._toggle_watch)
        action_row.addWidget(self.watch_button, 1, 1)
        status_card, status_layout = self._make_card()
        self._insert_card(parent, status_card_index, status_card)
        stat_row = QtWidgets.QHBoxLayout()
        stat_row.setSpacing(10)
        status_layout.addLayout(stat_row)
        self.files_value = self._make_stat_card(stat_row, 'stat_files')
        self.chunks_value = self._make_stat_card(stat_row, 'stat_chunks')
        self.refs_value = self._make_stat_card(stat_row, 'stat_refs')
        self.preflight_label = QtWidgets.QLabel(status_card)
        self.preflight_label.setWordWrap(True)
        self.preflight_label.setProperty('role', 'muted')
        status_layout.addWidget(self.preflight_label)
        self.preflight_notice_label = QtWidgets.QLabel(status_card)
        self.preflight_notice_label.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.preflight_notice_label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextBrowserInteraction)
        self.preflight_notice_label.setOpenExternalLinks(False)
        self.preflight_notice_label.linkActivated.connect(self._on_preflight_notice_link)
        self.preflight_notice_label.setWordWrap(True)
        self.preflight_notice_label.setProperty('role', 'guide')
        self.preflight_notice_label.setVisible(False)
        status_layout.addWidget(self.preflight_notice_label)
        self.watch_summary_label = QtWidgets.QLabel(status_card)
        self.watch_summary_label.setWordWrap(True)
        self.watch_summary_label.setProperty('role', 'muted')
        status_layout.addWidget(self.watch_summary_label)
        task_card, task_layout = self._make_card()
        self._insert_card(parent, task_card_index, task_card)
        self.task_progress = QtWidgets.QProgressBar(task_card)
        self.task_progress.setRange(0, 100)
        self.task_progress.setValue(0)
        self.task_progress.setTextVisible(False)
        task_layout.addWidget(self.task_progress)
        task_actions = QtWidgets.QHBoxLayout()
        task_layout.addLayout(task_actions)
        task_actions.addStretch(1)
        self.rebuild_pause_button = QtWidgets.QPushButton(self._tr('pause_rebuild'), task_card)
        self.rebuild_pause_button.setToolTip(self._tip('pause_rebuild'))
        self._set_button_variant(self.rebuild_pause_button, 'secondary')
        self.rebuild_pause_button.clicked.connect(self._toggle_rebuild_pause)
        task_actions.addWidget(self.rebuild_pause_button)
        self.rebuild_cancel_button = QtWidgets.QPushButton(self._tr('cancel_rebuild_confirm_title'), task_card)
        self.rebuild_cancel_button.setToolTip(self._tip('cancel_rebuild'))
        self._set_button_variant(self.rebuild_cancel_button, 'danger')
        self.rebuild_cancel_button.clicked.connect(self._cancel_rebuild)
        task_actions.addWidget(self.rebuild_cancel_button)
        self.task_state_label = QtWidgets.QLabel(task_card)
        self.task_percent_label = QtWidgets.QLabel(task_card)
        self.task_elapsed_label = QtWidgets.QLabel(task_card)
        self.task_eta_label = QtWidgets.QLabel(task_card)
        self.task_detail_label = QtWidgets.QLabel(task_card)
        self.task_detail_label.setWordWrap(True)
        self.task_detail_label.setProperty('role', 'muted')
        for widget in (self.task_state_label, self.task_percent_label, self.task_elapsed_label, self.task_eta_label):
            task_layout.addWidget(widget)
        task_layout.addWidget(self.task_detail_label)
        self.task_state_label.setText(self._tr('task_idle'))
        self.task_percent_label.setText(self._tr('task_percent_idle'))
        self.task_elapsed_label.setText(self._tr('task_elapsed', value='00:00'))
        self.task_eta_label.setText(self._tr('task_eta_idle'))
        self.task_detail_label.setText(self._tr('task_idle_detail'))
    def _build_settings_page(self, parent: QtWidgets.QWidget) -> None:
        card, layout = self._make_card()
        self._insert_card(parent, 0, card)
        subtitle = QtWidgets.QLabel(self._tr('settings_subtitle'), card)
        subtitle.setProperty('role', 'subtitle')
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)
        self.device_summary_label = QtWidgets.QLabel(card)
        self.device_summary_label.setProperty('role', 'guide')
        self.device_summary_label.setWordWrap(True)
        layout.addWidget(self.device_summary_label)
        form = QtWidgets.QGridLayout()
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(10)
        layout.addLayout(form)
        self.backend_combo = QtWidgets.QComboBox(card)
        self.backend_combo.setToolTip(self._tip('backend'))
        self.backend_combo.addItems(['lancedb', 'disabled'])
        self.model_edit = QtWidgets.QLineEdit(card)
        self.model_edit.setToolTip(self._tip('model'))
        self.runtime_combo = QtWidgets.QComboBox(card)
        self.runtime_combo.setToolTip(self._tip('runtime'))
        self.runtime_combo.addItems(['torch', 'onnx'])
        self.device_combo = QtWidgets.QComboBox(card)
        self.device_combo.setToolTip(self._tip('device'))
        for code in ('auto', 'cpu'):
            self.device_combo.addItem(self._device_option_label(code), code)
        self.interval_edit = QtWidgets.QLineEdit(card)
        self.interval_edit.setToolTip(self._tip('interval'))
        self.build_profile_combo = QtWidgets.QComboBox(card)
        self.build_profile_combo.setToolTip(self._tip('build_resource_profile'))
        self.build_profile_combo.addItems(self._build_profile_choices())
        self.watch_peak_combo = QtWidgets.QComboBox(card)
        self.watch_peak_combo.setToolTip(self._tip('watch_resource_peak'))
        self.watch_peak_combo.addItems(self._watch_peak_choices())
        self.query_model_idle_combo = QtWidgets.QComboBox(card)
        self.query_model_idle_combo.setToolTip(self._tip('query_model_idle_minutes'))
        for minutes in QUERY_MODEL_IDLE_MINUTES_OPTIONS:
            self.query_model_idle_combo.addItem(self._query_model_idle_label(minutes), minutes)
        self.query_model_idle_combo.currentIndexChanged.connect(self._on_query_model_idle_changed)
        rows = [
            (0, 'backend_label', self.backend_combo),
            (1, 'model_label', self.model_edit),
            (2, 'runtime_label', self.runtime_combo),
            (3, 'device_label', self.device_combo),
            (6, 'interval_label', self.interval_edit),
            (7, 'build_resource_profile_label', self.build_profile_combo),
            (8, 'watch_resource_peak_label', self.watch_peak_combo),
            (9, 'query_model_idle_label', self.query_model_idle_combo),
        ]
        for row_index, label_key, widget in rows:
            label = QtWidgets.QLabel(self._tr(label_key), card)
            label.setProperty('role', 'muted')
            form.addWidget(label, row_index, 0)
            form.addWidget(widget, row_index, 1)
        self.device_runtime_status_label = QtWidgets.QLabel(card)
        self.device_runtime_status_label.setWordWrap(True)
        self.device_runtime_status_label.setProperty('role', 'guide')
        self.device_runtime_status_label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addWidget(self.device_runtime_status_label, 4, 1)
        from ..onnx_encoder import display_adapters
        self._display_adapters = display_adapters()
        self.onnx_button = QtWidgets.QPushButton(
            'Install / verify DirectML' if self._language_code.startswith('en') else '安装 / 验证显卡加速（DirectML）', card)
        self.onnx_button.clicked.connect(lambda: self._verify_onnx())
        self.onnx_cpu_button = QtWidgets.QPushButton(
            'Prepare ONNX CPU' if self._language_code.startswith('en') else '准备 ONNX 基础组件（CPU）', card)
        self.onnx_cpu_button.clicked.connect(lambda: self._verify_onnx(cpu_only=True))
        en = self._language_code.startswith('en')
        self.onnx_cpu_button.setToolTip(
            'Adds missing tokenizer files and tests the model on the CPU. Skip this step for GPU setup.'
            if en else '只用处理器运行模型时点这里。程序会补齐将文字转换为模型输入所需的组件，并在 CPU 上试运行。想用显卡可直接点下方按钮。')
        self.onnx_button.setToolTip(
            'DirectML lets Windows use compatible AMD, Intel and NVIDIA GPUs. Adds missing components and compares GPU and CPU results. Choose Auto after verification.'
            if en else 'DirectML 是微软为 Windows 提供的显卡加速技术，支持兼容的 AMD、Intel 和 NVIDIA 显卡。点击后会补齐缺少的组件，并对比显卡和 CPU 的计算结果。验证通过后，设备选 Auto 可优先使用显卡。')
        self.onnxChecked.connect(self._onnx_checked)
        onnx_actions = QtWidgets.QVBoxLayout()
        onnx_actions.addWidget(self.onnx_cpu_button)
        onnx_actions.addWidget(self.onnx_button)
        form.addLayout(onnx_actions, 5, 0)
        self.onnx_hint = QtWidgets.QLabel(card)
        self.onnx_hint.setWordWrap(True)
        form.addWidget(self.onnx_hint, 5, 1)
        self.model_edit.editingFinished.connect(self._refresh_device_options)
        actions = QtWidgets.QHBoxLayout()
        layout.addLayout(actions)
        recommended_button = QtWidgets.QPushButton(self._tr('apply_recommended'), card)
        recommended_button.setToolTip(self._tip('recommended'))
        self._set_button_variant(recommended_button, 'secondary')
        recommended_button.clicked.connect(self._apply_recommended)
        actions.addWidget(recommended_button)
        load_button = QtWidgets.QPushButton(self._tr('load_config'), card)
        load_button.setToolTip(self._tip('load_config'))
        self._set_button_variant(load_button, 'secondary')
        load_button.clicked.connect(self._load_config_from_current_dir)
        actions.addWidget(load_button)
        save_button = QtWidgets.QPushButton(self._tr('save_config'), card)
        save_button.setToolTip(self._tip('save_config'))
        self._set_button_variant(save_button, 'primary')
        save_button.clicked.connect(self._save_only)
        actions.addWidget(save_button)
        actions.addStretch(1)
        self.advanced_toggle_button = QtWidgets.QPushButton(card)
        self._set_button_variant(self.advanced_toggle_button, 'secondary')
        self.advanced_toggle_button.clicked.connect(self._toggle_advanced)
        layout.addWidget(self.advanced_toggle_button)
        self.advanced_widget = QtWidgets.QWidget(card)
        advanced_layout = QtWidgets.QVBoxLayout(self.advanced_widget)
        advanced_layout.setContentsMargins(0, 0, 0, 0)
        advanced_layout.setSpacing(8)
        self.local_only_check = QtWidgets.QCheckBox(self._tr('local_only_label'), self.advanced_widget)
        self.local_only_check.setToolTip(self._tip('local_only'))
        self.force_check = QtWidgets.QCheckBox(self._tr('force_label'), self.advanced_widget)
        self.force_check.setToolTip(self._tip('force'))
        self.polling_check = QtWidgets.QCheckBox(self._tr('polling_label'), self.advanced_widget)
        self.polling_check.setToolTip(self._tip('polling'))
        advanced_layout.addWidget(self.local_only_check)
        advanced_layout.addWidget(self.force_check)
        advanced_layout.addWidget(self.polling_check)
        layout.addWidget(self.advanced_widget)
        self.save_state = QtWidgets.QLabel(card)
        self.save_state.setProperty('role', 'muted')
        layout.addWidget(self.save_state)
        for control in (self.model_edit, self.interval_edit):
            control.textEdited.connect(self._mark_settings_changed)
        for control in (self.backend_combo, self.runtime_combo, self.device_combo, self.build_profile_combo, self.watch_peak_combo):
            control.activated.connect(self._mark_settings_changed)
        for control in (self.local_only_check, self.force_check, self.polling_check):
            control.clicked.connect(self._mark_settings_changed)
        refresh_button = QtWidgets.QPushButton(self._tr('refresh_button'), card)
        self._set_button_variant(refresh_button, 'secondary')
        refresh_button.clicked.connect(self._run_refresh)
        layout.addWidget(refresh_button, 0, QtCore.Qt.AlignmentFlag.AlignLeft)
    def _build_ui_page(self, parent: QtWidgets.QWidget) -> None:
        card, layout = self._make_card()
        self._insert_card(parent, 0, card)
        subtitle = QtWidgets.QLabel(self._tr('ui_subtitle'), card)
        subtitle.setProperty('role', 'subtitle')
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)
        form = QtWidgets.QGridLayout()
        form.setHorizontalSpacing(scaled(self._theme, 16, minimum=12))
        form.setVerticalSpacing(scaled(self._theme, 10, minimum=8))
        form.setColumnStretch(0, 0)
        form.setColumnStretch(1, 0)
        form.setColumnStretch(2, 1)
        form.setColumnMinimumWidth(0, scaled(self._theme, 180, minimum=140))
        form.setColumnMinimumWidth(1, scaled(self._theme, 360, minimum=260))
        layout.addLayout(form)
        field_max_w = scaled(self._theme, 420, minimum=300)
        scale_label = QtWidgets.QLabel(self._tr('ui_scale_label'), card)
        scale_label.setProperty('role', 'muted')
        form.addWidget(scale_label, 0, 0)
        self.ui_scale_spin = QtWidgets.QSpinBox(card)
        self.ui_scale_spin.setToolTip(self._tip('ui_scale'))
        self.ui_scale_spin.setRange(UI_SCALE_PERCENT_MIN, UI_SCALE_PERCENT_MAX)
        self.ui_scale_spin.setSuffix('%')
        self.ui_scale_spin.setMaximumWidth(scaled(self._theme, 160, minimum=120))
        form.addWidget(self.ui_scale_spin, 0, 1)
        theme_label = QtWidgets.QLabel(self._tr('ui_theme_label'), card)
        theme_label.setProperty('role', 'muted')
        form.addWidget(theme_label, 1, 0)
        self.ui_theme_combo = QtWidgets.QComboBox(card)
        self.ui_theme_combo.setToolTip(self._tip('ui_theme'))
        self.ui_theme_combo.setMaximumWidth(field_max_w)
        self._apply_ui_theme_combo_icon_size()
        self._populate_ui_theme_combo()
        form.addWidget(self.ui_theme_combo, 1, 1)
        follow_label = QtWidgets.QLabel(self._tr('ui_follow_system_theme_label'), card)
        follow_label.setProperty('role', 'muted')
        form.addWidget(follow_label, 2, 0)
        self.ui_follow_system_theme_check = QtWidgets.QCheckBox(card)
        self.ui_follow_system_theme_check.setToolTip(self._tip('ui_follow_system_theme'))
        form.addWidget(self.ui_follow_system_theme_check, 2, 1)
        tooltips_label = QtWidgets.QLabel(self._tr('ui_tooltips_label'), card)
        tooltips_label.setProperty('role', 'muted')
        form.addWidget(tooltips_label, 3, 0)
        self.ui_tooltips_check = QtWidgets.QCheckBox(card)
        self.ui_tooltips_check.setToolTip(self._tip('ui_tooltips_enabled'))
        form.addWidget(self.ui_tooltips_check, 3, 1)
        self.ui_font_combo = QtWidgets.QComboBox(card)
        self.ui_font_combo.setEditable(True)
        self.ui_font_combo.setInsertPolicy(QtWidgets.QComboBox.InsertPolicy.NoInsert)
        self.ui_font_combo.addItem(self._tr('ui_font_auto'), '')
        for family in QtGui.QFontDatabase.families():
            self.ui_font_combo.addItem(family, family)
        font_completer = QtWidgets.QCompleter(self.ui_font_combo.model(), self.ui_font_combo)
        font_completer.setCaseSensitivity(QtCore.Qt.CaseSensitivity.CaseInsensitive)
        font_completer.setFilterMode(QtCore.Qt.MatchFlag.MatchContains)
        font_completer.setCompletionMode(QtWidgets.QCompleter.CompletionMode.PopupCompletion)
        self.ui_font_combo.setCompleter(font_completer)
        if self.ui_font_combo.lineEdit() is not None:
            self.ui_font_combo.lineEdit().setPlaceholderText(self._tr('ui_font_search_placeholder'))
            self.ui_font_combo.lineEdit().editingFinished.connect(self._normalize_ui_font_combo_text)
        self.ui_font_combo.setMaximumWidth(field_max_w)
        font_label = QtWidgets.QLabel(self._tr('ui_font_label'), card)
        font_label.setProperty('role', 'muted')
        form.addWidget(font_label, 4, 0)
        form.addWidget(self.ui_font_combo, 4, 1)
        hint = QtWidgets.QLabel(self._tr('ui_scale_hint'), card)
        hint.setProperty('role', 'muted')
        hint.setWordWrap(True)
        layout.addWidget(hint)
        action_row = QtWidgets.QHBoxLayout()
        action_row.setContentsMargins(0, scaled(self._theme, 4, minimum=2), 0, 0)
        action_row.setSpacing(scaled(self._theme, 8, minimum=6))
        apply_button = QtWidgets.QPushButton(self._tr('apply_ui_button'), card)
        apply_button.setToolTip(self._tip('apply_ui'))
        self._set_button_variant(apply_button, 'primary')
        apply_button.clicked.connect(self._apply_ui_preferences)
        action_row.addWidget(apply_button)
        self.reset_layout = QtWidgets.QPushButton('Reset layout' if self._language_code.startswith('en') else '重置界面布局', card)
        self._set_button_variant(self.reset_layout, 'secondary')
        action_row.addWidget(self.reset_layout)
        action_row.addStretch(1)
        layout.addLayout(action_row)
        if not self._recovery_mode:
            layout.addWidget(self.release_check)
    def _build_retrieval_page(self, parent: QtWidgets.QWidget) -> None:
        card, layout = self._make_card()
        self._insert_card(parent, 0, card)
        subtitle = QtWidgets.QLabel(self._tr('retrieval_subtitle'), card)
        subtitle.setProperty('role', 'subtitle')
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)
        self.reranker_state_label = QtWidgets.QLabel(card)
        self.reranker_state_label.setWordWrap(True)
        layout.addWidget(self.reranker_state_label)
        self.reranker_enabled_check = QtWidgets.QCheckBox(self._tr('reranker_enable_label'), card)
        self.reranker_enabled_check.setToolTip(self._tip('reranker_enable'))
        self.export_ai_check = QtWidgets.QCheckBox(self._tr('export_ai_collab_label'), card)
        self.export_ai_check.setToolTip(self._tip('export_ai_collab'))
        layout.addWidget(self.reranker_enabled_check)
        layout.addWidget(self.export_ai_check)
        form = QtWidgets.QGridLayout()
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(10)
        layout.addLayout(form)
        self.reranker_model_edit = QtWidgets.QLineEdit(card)
        self.reranker_model_edit.setToolTip(self._tip('reranker_model'))
        self.reranker_batch_cpu_edit = QtWidgets.QLineEdit(card)
        self.reranker_batch_cpu_edit.setToolTip(self._tip('reranker_batch_cpu'))
        self.reranker_batch_cuda_edit = QtWidgets.QLineEdit(card)
        self.reranker_batch_cuda_edit.setToolTip(self._tip('reranker_batch_cuda'))
        retrieval_rows = [
            ('reranker_model_label', self.reranker_model_edit),
            ('reranker_batch_cpu_label', self.reranker_batch_cpu_edit),
            ('reranker_batch_cuda_label', self.reranker_batch_cuda_edit),
        ]
        self.rank_precision = QtWidgets.QComboBox(card)
        en = self._language_code.startswith('en')
        for value, text in [('auto', 'Auto · reuse installed weights' if en else '自动推荐 · 优先复用已下载权重'),
                            ('fp32', 'FP32 · Full precision' if en else 'FP32 · 原始精度'),
                            ('fp16', 'FP16 · Lower memory' if en else 'FP16 · 节省内存和显存')]:
            self.rank_precision.addItem(text, value)
        self.precision_label = QtWidgets.QLabel('Reranker precision' if en else '重排模型精度', card)
        self.precision_note = QtWidgets.QLabel(card)
        self.precision_note.setProperty('role', 'muted')
        self.precision_note.setWordWrap(True)
        self.rank_precision.setToolTip(
            'Auto reuses available weights. FP16 saves memory and may change close rankings. No index rebuild is needed.'
            if en else '自动推荐优先复用已有权重。FP32 精度更高，FP16 更省内存和显存，分数接近的结果顺序可能变化。切换重排精度无需重建索引。')
        form.addWidget(self.precision_label, len(retrieval_rows), 0)
        form.addWidget(self.rank_precision, len(retrieval_rows), 1)
        form.addWidget(self.precision_note, len(retrieval_rows), 1)
        batches = QtWidgets.QCheckBox('Advanced · batch sizes' if en else '高级选项 · 每批处理数量', card)
        layout.addWidget(batches)
        for row_index, (label_key, widget) in enumerate(retrieval_rows):
            label = QtWidgets.QLabel(self._tr(label_key), card)
            label.setProperty('role', 'muted')
            form.addWidget(label, row_index, 0)
            form.addWidget(widget, row_index, 1)
            if row_index:
                widget.setMaximumWidth(140)
                for control in (label, widget):
                    control.hide()
                    batches.toggled.connect(control.setVisible)
        actions = QtWidgets.QHBoxLayout()
        layout.addLayout(actions)
        self.bootstrap_reranker_button = QtWidgets.QPushButton(self._tr('bootstrap_reranker_button'), card)
        self.bootstrap_reranker_button.setToolTip(self._tip('bootstrap_reranker'))
        self._set_button_variant(self.bootstrap_reranker_button, 'primary')
        self.bootstrap_reranker_button.clicked.connect(self._run_bootstrap_reranker)
        actions.addWidget(self.bootstrap_reranker_button)
        self.delete_reranker_button = QtWidgets.QPushButton(card)
        self._set_button_variant(self.delete_reranker_button, 'secondary')
        self.delete_reranker_button.clicked.connect(self._delete_local_reranker)
        actions.addWidget(self.delete_reranker_button)
        refresh_button = QtWidgets.QPushButton(self._tr('refresh_button'), card)
        self._set_button_variant(refresh_button, 'secondary')
        refresh_button.clicked.connect(self._run_refresh)
        actions.addWidget(refresh_button)
        actions.addStretch(1)
    def _build_data_page(self, parent: QtWidgets.QWidget) -> None:
        card, layout = self._make_card()
        self._insert_card(parent, 0, card)
        subtitle = QtWidgets.QLabel(self._tr('data_subtitle'), card)
        subtitle.setProperty('role', 'subtitle')
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)
        self.data_workspace_label = QtWidgets.QLabel(card)
        self.data_workspace_label.setProperty('role', 'guide')
        self.data_workspace_label.setWordWrap(True)
        layout.addWidget(self.data_workspace_label)
        buttons = QtWidgets.QGridLayout()
        buttons.setHorizontalSpacing(8)
        buttons.setVerticalSpacing(8)
        layout.addLayout(buttons)
        open_vault = QtWidgets.QPushButton(self._tr('open_vault'), card)
        open_vault.setToolTip(self._tip('open_vault'))
        self._set_button_variant(open_vault, 'secondary')
        open_vault.clicked.connect(self._open_vault_dir)
        buttons.addWidget(open_vault, 0, 0)
        open_data = QtWidgets.QPushButton(self._tr('open_data'), card)
        open_data.setToolTip(self._tip('open_data'))
        self._set_button_variant(open_data, 'secondary')
        open_data.clicked.connect(self._open_data_dir)
        buttons.addWidget(open_data, 0, 1)
        open_exports = QtWidgets.QPushButton(self._tr('open_exports'), card)
        open_exports.setToolTip(self._tip('open_exports'))
        self._set_button_variant(open_exports, 'secondary')
        open_exports.clicked.connect(self._open_exports_dir)
        buttons.addWidget(open_exports, 1, 0)
        open_logs = QtWidgets.QPushButton(self._tr('open_logs'), card)
        open_logs.setToolTip(self._tip('open_logs'))
        self._set_button_variant(open_logs, 'secondary')
        open_logs.clicked.connect(self._open_logs_dir)
        buttons.addWidget(open_logs, 1, 1)
        log_title = QtWidgets.QLabel(self._tr('log_settings_title'), card)
        log_title.setProperty('role', 'cardTitle')
        layout.addWidget(log_title)
        log_hint = QtWidgets.QLabel(self._tr('log_settings_hint', default=DEFAULT_LOG_FILE_SIZE_MB, backups=LOG_BACKUP_COUNT + 1), card)
        log_hint.setProperty('role', 'muted')
        log_hint.setWordWrap(True)
        layout.addWidget(log_hint)
        log_form = QtWidgets.QGridLayout()
        log_form.setHorizontalSpacing(10)
        log_form.setVerticalSpacing(8)
        layout.addLayout(log_form)
        log_limit_label = QtWidgets.QLabel(self._tr('log_size_limit_label'), card)
        log_limit_label.setProperty('role', 'muted')
        log_form.addWidget(log_limit_label, 0, 0)
        self.log_size_spin = QtWidgets.QSpinBox(card)
        self.log_size_spin.setRange(LOG_FILE_SIZE_MB_MIN, LOG_FILE_SIZE_MB_MAX)
        self.log_size_spin.setSuffix(' MB')
        self.log_size_spin.setToolTip(self._tip('log_size_limit'))
        log_form.addWidget(self.log_size_spin, 0, 1)
        save_log_button = QtWidgets.QPushButton(self._tr('apply_log_settings'), card)
        save_log_button.setToolTip(self._tip('apply_log_settings'))
        self._set_button_variant(save_log_button, 'secondary')
        save_log_button.clicked.connect(self._save_log_preferences)
        log_form.addWidget(save_log_button, 0, 2)
        self.query_trace_logging_check = QtWidgets.QCheckBox(self._tr('query_trace_logging_label'), card)
        self.query_trace_logging_check.setToolTip(self._tr('query_trace_logging_hint'))
        log_form.addWidget(self.query_trace_logging_check, 1, 0, 1, 3)
        self.log_storage_summary_label = QtWidgets.QLabel(card)
        self.log_storage_summary_label.setProperty('role', 'guide')
        self.log_storage_summary_label.setWordWrap(True)
        layout.addWidget(self.log_storage_summary_label)
        self.clear_index_check = QtWidgets.QCheckBox(self._tr('clear_index_label'), card)
        self.clear_index_check.setToolTip(self._tip('clear'))
        self.clear_logs_check = QtWidgets.QCheckBox(self._tr('clear_logs_label'), card)
        self.clear_logs_check.setToolTip(self._tip('clear'))
        self.clear_cache_check = QtWidgets.QCheckBox(self._tr('clear_cache_label'), card)
        self.clear_cache_check.setToolTip(self._tip('clear'))
        self.clear_exports_check = QtWidgets.QCheckBox(self._tr('clear_exports_label'), card)
        self.clear_exports_check.setToolTip(self._tip('clear'))
        layout.addWidget(self.clear_index_check)
        layout.addWidget(self.clear_logs_check)
        layout.addWidget(self.clear_cache_check)
        layout.addWidget(self.clear_exports_check)
        clear_button = QtWidgets.QPushButton(self._tr('clear_button'), card)
        clear_button.setToolTip(self._tip('clear'))
        self._set_button_variant(clear_button, 'danger')
        clear_button.clicked.connect(self._run_clear)
        layout.addWidget(clear_button, 0, QtCore.Qt.AlignmentFlag.AlignLeft)
    def _make_stat_card(self, parent_layout: QtWidgets.QHBoxLayout, label_key: str) -> QtWidgets.QLabel:
        card = QtWidgets.QFrame(self)
        card.setProperty('card', True)
        layout = QtWidgets.QVBoxLayout(card)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(4)
        label = QtWidgets.QLabel(self._tr(label_key), card)
        label.setProperty('role', 'muted')
        layout.addWidget(label)
        value = QtWidgets.QLabel('0', card)
        value.setProperty('role', 'title')
        layout.addWidget(value)
        parent_layout.addWidget(card, 1)
        return value
    def _ui_theme_label(self, code: str) -> str:
        theme_key = normalize_ui_theme(code).replace('-', '_')
        return self._tr(f'ui_theme_{theme_key}')
    def _ui_theme_code(self, label: str) -> str:
        if hasattr(self, 'ui_theme_combo'):
            current_data = self.ui_theme_combo.currentData()
            if isinstance(current_data, str) and current_data and self.ui_theme_combo.currentText() == label:
                return normalize_ui_theme(current_data)
        normalized = str(label or '').strip()
        for code in THEME_FAMILY_ORDER:
            if normalized in {code, self._ui_theme_label(code)}:
                return code
        return normalize_ui_theme(normalized or getattr(self._config, 'ui_theme', 'classic'))
    def _ui_theme_choices(self) -> list[str]:
        return [self._ui_theme_label(code) for code in THEME_FAMILY_ORDER]
    def _ui_theme_preview_metrics(self) -> tuple[int, int]:
        diameter = max(20, min(scaled(self._theme, 24, minimum=20), 34))
        gap = max(3, int(round(diameter * 0.16)))
        return diameter, gap
    def _apply_ui_theme_combo_icon_size(self) -> None:
        if not hasattr(self, 'ui_theme_combo'):
            return
        diameter, gap = self._ui_theme_preview_metrics()
        self.ui_theme_combo.setIconSize(QtCore.QSize(diameter * 2 + gap, diameter))
    def _populate_ui_theme_combo(self) -> None:
        effective_mode = getattr(self._theme, 'effective_mode', 'light')
        diameter, gap = self._ui_theme_preview_metrics()
        self.ui_theme_combo.clear()
        for code in THEME_FAMILY_ORDER:
            icon = build_theme_preview_icon(code, effective_mode, diameter=diameter, gap=gap)
            self.ui_theme_combo.addItem(icon, self._ui_theme_label(code), code)
    def _refresh_ui_theme_preview_icons(self) -> None:
        if not hasattr(self, 'ui_theme_combo'):
            return
        self._apply_ui_theme_combo_icon_size()
        effective_mode = getattr(self._theme, 'effective_mode', 'light')
        diameter, gap = self._ui_theme_preview_metrics()
        for index in range(self.ui_theme_combo.count()):
            code = self.ui_theme_combo.itemData(index)
            if isinstance(code, str) and code:
                self.ui_theme_combo.setItemIcon(index, build_theme_preview_icon(code, effective_mode, diameter=diameter, gap=gap))
    def _set_ui_theme_combo_code(self, code: str) -> None:
        normalized = normalize_ui_theme(code)
        index = self.ui_theme_combo.findData(normalized)
        if index >= 0:
            self.ui_theme_combo.setCurrentIndex(index)
    def _resolved_ui_theme_mode_for_save(self, follow_system: bool) -> str:
        effective_mode = normalize_ui_theme_mode(getattr(self._theme, 'effective_mode', getattr(self._config, 'ui_theme_mode', 'light')))
        was_following = bool(getattr(self._theme, 'follow_system', getattr(self._config, 'ui_follow_system_theme', True)))
        if not follow_system and was_following:
            return effective_mode
        return normalize_ui_theme_mode(getattr(self._config, 'ui_theme_mode', effective_mode))
    def _selected_ui_font_family(self) -> str:
        text_value = self.ui_font_combo.currentText().strip()
        if not text_value or text_value == self._tr('ui_font_auto'):
            return ''
        match_index = self.ui_font_combo.findText(text_value, QtCore.Qt.MatchFlag.MatchFixedString)
        if match_index >= 0:
            return str(self.ui_font_combo.itemData(match_index) or '')
        return str(self.ui_font_combo.currentData() or '')
    def _normalize_ui_font_combo_text(self) -> None:
        text_value = self.ui_font_combo.currentText().strip()
        if not text_value or text_value == self._tr('ui_font_auto'):
            self.ui_font_combo.setCurrentIndex(0)
            return
        match_index = self.ui_font_combo.findText(text_value, QtCore.Qt.MatchFlag.MatchFixedString)
        if match_index >= 0:
            self.ui_font_combo.setCurrentIndex(match_index)
        else:
            current_index = max(0, self.ui_font_combo.currentIndex())
            self.ui_font_combo.setCurrentIndex(current_index)
            if self.ui_font_combo.lineEdit() is not None:
                self.ui_font_combo.lineEdit().setText(self.ui_font_combo.itemText(current_index))
    def _build_profile_label(self, profile: str) -> str:
        return self._tr(f'build_profile_{normalize_build_resource_profile(profile)}')
    def _build_profile_code(self, label: str) -> str:
        mapping = {
            self._tr('build_profile_quiet'): 'quiet',
            self._tr('build_profile_balanced'): 'balanced',
            self._tr('build_profile_peak'): 'peak',
            'quiet': 'quiet',
            'balanced': 'balanced',
            'peak': 'peak',
        }
        return mapping.get(str(label or '').strip(), 'balanced')
    def _build_profile_choices(self) -> list[str]:
        return [self._build_profile_label('quiet'), self._build_profile_label('balanced'), self._build_profile_label('peak')]
    def _query_model_idle_label(self, minutes: object) -> str:
        normalized = normalize_query_model_idle_minutes(minutes, DEFAULT_QUERY_MODEL_IDLE_MINUTES)
        if normalized <= 0:
            return self._tr('query_model_idle_always')
        if normalized == 30:
            return self._tr('query_model_idle_30_recommended')
        return self._tr('query_model_idle_minutes_option', minutes=normalized)
    def _query_model_idle_value(self) -> int:
        if hasattr(self, 'query_model_idle_combo'):
            data = self.query_model_idle_combo.currentData()
            if data is not None:
                return normalize_query_model_idle_minutes(data, DEFAULT_QUERY_MODEL_IDLE_MINUTES)
        return DEFAULT_QUERY_MODEL_IDLE_MINUTES
    def _set_query_model_idle_value(self, minutes: object) -> None:
        normalized = normalize_query_model_idle_minutes(minutes, DEFAULT_QUERY_MODEL_IDLE_MINUTES)
        idx = self.query_model_idle_combo.findData(normalized)
        if idx >= 0:
            self.query_model_idle_combo.setCurrentIndex(idx)
    def _on_query_model_idle_changed(self, *_args) -> None:
        if self._live_runtime_sync_suppressed:
            return
        minutes = self._query_model_idle_value()
        try:
            from ..query_subprocess import get_resident_query_worker_manager
            get_resident_query_worker_manager().set_idle_timeout(None if minutes <= 0 else float(minutes) * 60.0)
        except Exception:
            pass
        self._on_live_runtime_preferences_changed()
    def _watch_peak_label(self, value: object) -> str:
        normalized = normalize_watch_resource_peak_percent(value, 15)
        return self._tr('watch_peak_option', value=normalized)
    def _watch_peak_choices(self) -> list[str]:
        return [self._watch_peak_label(value) for value in WATCH_RESOURCE_PEAK_OPTIONS]
    def _watch_peak_value(self, label: str) -> int:
        normalized = str(label or '').strip()
        for value in WATCH_RESOURCE_PEAK_OPTIONS:
            localized = self._watch_peak_label(value)
            if normalized == localized or normalized == str(value):
                return int(value)
        return normalize_watch_resource_peak_percent(normalized, 15)
    def _normalize_device_code(self, value: str | None) -> str:
        normalized = str(value or '').strip().lower()
        if normalized in {'auto', 'cpu', 'cuda', 'directml'}:
            return normalized
        return 'auto'
    def _device_option_label(self, code: str) -> str:
        return self._tr(f"device_option_{self._normalize_device_code(code)}")
    def _device_option_code(self, value: str | None) -> str:
        normalized = str(value or '').strip()
        mapping = {
            self._tr('device_option_auto'): 'auto',
            self._tr('device_option_cpu'): 'cpu',
            self._tr('device_option_cuda'): 'cuda',
            'auto': 'auto',
            'cpu': 'cpu',
            'cuda': 'cuda',
        }
        return mapping.get(normalized, self._normalize_device_code(normalized))
    def _device_choices(self, codes: list[str]) -> list[str]:
        return [self._device_option_label(code) for code in codes]
    def _current_device_value(self) -> str:
        if not hasattr(self, 'device_combo') or self.device_combo.count() == 0:
            return self._normalize_device_code(getattr(self._config, 'vector_device', 'auto'))
        data = self.device_combo.currentData()
        if isinstance(data, str) and data.strip():
            return self._device_option_code(data)
        return self._device_option_code(self.device_combo.currentText())
    def _set_device_value(self, value: str | None) -> None:
        code = self._device_option_code(value)
        index = self.device_combo.findData(code)
        if index >= 0:
            self.device_combo.setCurrentIndex(index)
            return
        fallback = self.device_combo.findData('auto')
        if fallback >= 0:
            self.device_combo.setCurrentIndex(fallback)
        elif self.device_combo.count() > 0:
            self.device_combo.setCurrentIndex(0)
    def _current_index_state(self, snapshot: dict[str, object] | None = None) -> str:
        source = snapshot if isinstance(snapshot, dict) else (self._status_snapshot if isinstance(self._status_snapshot, dict) else {})
        has_markdown_status = bool(source) and any(key in source for key in ('index_state', 'index_ready', 'pending_rebuild'))
        if not has_markdown_status:
            return self._fallback_markdown_index_state()
        raw = str(source.get('index_state') or '').strip().lower()
        if raw in {'ready', 'missing', 'pending'}:
            return raw
        if raw == 'checking':
            return self._fallback_markdown_index_state()
        if isinstance(source.get('pending_rebuild'), dict):
            return 'pending'
        if bool(source.get('index_ready')):
            return 'ready'
        stats = source.get('stats') or {}
        return 'ready' if int(stats.get('chunks', 0) or 0) > 0 else self._fallback_markdown_index_state()

    def _fallback_markdown_index_state(self) -> str:
        vault_text = self.vault_edit.text().strip() if hasattr(self, 'vault_edit') else ''
        if not vault_text:
            return 'missing'
        try:
            normalized_vault = normalize_vault_path(vault_text)
            vault_path = Path(normalized_vault)
        except OSError:
            return 'missing'
        try:
            paths = ensure_data_paths(self._active_data_root(), normalized_vault)
        except OSError:
            return 'missing'
        rebuild_state_file = paths.state_dir / 'rebuild_state.json'
        if rebuild_state_file.exists():
            try:
                rebuild_state = json.loads(rebuild_state_file.read_text(encoding='utf-8'))
                if normalize_vault_path(str(rebuild_state.get('vault_path') or '')) == normalized_vault:
                    return 'pending'
            except Exception:
                pass
        index_state_file = paths.state_dir / 'index_state.json'
        if index_state_file.exists():
            try:
                index_state = json.loads(index_state_file.read_text(encoding='utf-8'))
                if int(index_state.get('version', 0) or 0) == 1 and normalize_vault_path(str(index_state.get('vault_path') or '')) == normalized_vault:
                    return 'ready'
            except Exception:
                pass
        return 'missing'
    def _index_ready(self, snapshot: dict[str, object] | None = None) -> bool:
        return self._current_index_state(snapshot) == 'ready'

    def _selected_markdown_index_ready(self) -> bool:
        selected = self._selected_markdown_vaults()
        if not selected:
            return False
        for vault in selected:
            snapshot = self._md_vault_snapshots.get(vault)
            if isinstance(snapshot, dict) and self._index_ready(snapshot):
                return True
            if vault == normalize_vault_path(self.vault_edit.text().strip()) and self._index_ready(self._status_snapshot):
                return True
        return False

    def _selected_markdown_ready_vaults(self) -> list[str]:
        ready: list[str] = []
        for vault in self._selected_markdown_vaults():
            snapshot = self._md_vault_snapshots.get(vault)
            if isinstance(snapshot, dict) and self._index_ready(snapshot):
                ready.append(vault)
                continue
            if vault == normalize_vault_path(self.vault_edit.text().strip()) and self._index_ready(self._status_snapshot):
                ready.append(vault)
        return ready

    def _watch_allowed(self, snapshot: dict[str, object] | None = None) -> bool:
        source = snapshot if isinstance(snapshot, dict) else self._status_snapshot
        if isinstance(source, dict) and 'watch_allowed' in source:
            return bool(source.get('watch_allowed'))
        return self._index_ready(snapshot)
    def _default_watch_summary(self) -> str:
        watch_text = self._tr('watch_ready') if WATCHDOG_AVAILABLE else self._tr('watch_fallback')
        backend = (self.backend_combo.currentText().strip() if hasattr(self, 'backend_combo') else getattr(self._config, 'vector_backend', 'disabled')) or 'disabled'
        return self._tr('vector_watch_summary', backend=backend, watch_text=watch_text)
    def _watch_mode_label(self, mode: str | bool) -> str:
        use_polling = mode if isinstance(mode, bool) else str(mode).strip().lower() == 'polling'
        return self._tr('watch_mode_polling') if use_polling else self._tr('watch_mode_watchdog')
    def _onnx_selection(self):
        from ..vector_index import get_local_model_dir
        config = replace(self._config, vector_model=self.model_edit.text().strip() or 'BAAI/bge-m3')
        return get_local_model_dir(config, self._paths)

    def _dml_ready(self):
        from ..onnx_encoder import verified
        return (self.runtime_combo.currentText() == 'onnx'
                and self.model_edit.text().strip().lower() in ('', 'baai/bge-m3')
                and verified(self._paths, self._onnx_selection()))

    def _update_onnx_hint(self):
        from ..onnx_encoder import verified
        if not hasattr(self, 'onnx_hint'):
            return
        active = self.runtime_combo.currentText() == 'onnx'
        for widget in (self.onnx_cpu_button, self.onnx_button, self.onnx_hint):
            widget.setVisible(active)
        if not active or not self.onnx_button.isEnabled():
            return
        from ..onnx_encoder import complete
        en = self._language_code.startswith('en')
        model = self._onnx_selection()
        self.onnx_button.setText(('Verify GPU again (DirectML)' if en else '重新验证显卡加速（DirectML）')
                                 if self._dml_ready() else ('Install / verify GPU (DirectML)' if en else '安装 / 验证显卡加速（DirectML）'))
        if (self.model_edit.text().strip() or 'BAAI/bge-m3').lower() != 'baai/bge-m3':
            message = 'These tools require BAAI/bge-m3.' if en else '这两个按钮仅用于默认向量模型 BAAI/bge-m3。'
        elif verified(self._paths, model):
            message = 'GPU verified. Select Auto to use DirectML.' if en else '显卡加速已验证。设备选 Auto 时优先使用 DirectML，无需重复安装。'
        elif not complete(model):
            message = ('Check Index and storage support under Settings → Runtime. Download BAAI/bge-m3 under Settings → Libraries, then return here to set up CPU or GPU.'
                       if en else '先到「配置 → 运行组件」确认「索引与存储支撑」已就绪，再到「配置 → 知识库」下载 ONNX 向量模型。返回本页，按需选择 CPU 或显卡加速，任选其一即可。')
        else:
            message = ('Choose GPU setup to test DirectML, or prepare CPU only.' if en else '想用显卡请点「安装 / 验证显卡加速」，程序会测试本机能否使用 DirectML。只用 CPU 时点「准备 ONNX 基础组件」即可。')
        self.onnx_hint.setText(message)

    def _verify_onnx(self, *, cpu_only=False):
        from ..onnx_encoder import complete, verify
        en = self._language_code.startswith('en')
        paths, model = self._paths, self._onnx_selection()
        if self._busy or self._recovery_mode or self._has_pending_data_root_switch():
            self.onnx_hint.setText('Finish pending tasks first.' if en else '请先完成当前任务或数据目录切换。')
            return
        if (self.model_edit.text().strip() or 'BAAI/bge-m3').lower() != 'baai/bge-m3' or not complete(model):
            self.onnx_hint.setText('Download BAAI/bge-m3 (ONNX) in Settings → Libraries first.' if en else '请使用默认模型，并到「配置 → 知识库」下载 BAAI/bge-m3 的 ONNX 版。')
            return
        from ..onnx_encoder import package, tokenizer_root, prepare_tokenizer, OnnxEncoder
        runtime = self._active_runtime_target_dir()
        if not runtime_component_status('vector-store').get('ready'):
            self.onnx_hint.setText('Install Index & Storage first.' if en else '请先在「配置 → 运行组件」安装「索引与存储支撑」，重启后再验证。')
            return
        source = 'official'
        tools = tokenizer_root(runtime) is None
        provider = not cpu_only and not package(paths).is_dir()
        if tools or provider:
            size = 3 * tools + 25 * provider
            source = self._component_source(f'ONNX · ~{size} MB ↓ · ~{size * 4} MB 💾')
            if not source:
                return
        self.onnx_button.setEnabled(False)
        self.onnx_cpu_button.setEnabled(False)
        self.onnx_hint.setText('Verifying…' if en else '正在验证，首次加载模型可能需要几分钟…')

        def run():
            try:
                prepare_tokenizer(runtime, source)
                if cpu_only:
                    encoder = OnnxEncoder(paths, model, 'cpu', probe_dir='cpu')
                    try:
                        encoder.encode(['ONNX'])
                    finally:
                        encoder.close()
                else:
                    verify(paths, model, source)
                error = ''
            except Exception as exc:
                error = str(exc) or type(exc).__name__
            try:
                self.onnxChecked.emit(('cpu:' if cpu_only else '') + str(model), error)
            except RuntimeError:
                pass  # Window closed.

        threading.Thread(target=run, daemon=True).start()

    def _onnx_checked(self, model, error):
        self.onnx_button.setEnabled(True)
        self.onnx_cpu_button.setEnabled(True)
        cpu_only = model.startswith('cpu:')
        model = model.removeprefix('cpu:')
        if self.runtime_combo.currentText() != 'onnx' or model != str(self._onnx_selection()):
            self._update_onnx_hint()
            return
        en = self._language_code.startswith('en')
        self._refresh_device_options()
        self._refresh_runtime_management_ui()
        if cpu_only:
            message = error or ('ONNX CPU verified.' if en else 'ONNX CPU 验证通过。')
        elif error:
            message = ('DirectML verification failed. ' if en else 'DirectML 未通过验证，建议保留原设置。') + error
        else:
            message = ('DirectML verified. Choose onnx + Auto, save and restart. Rebuild the index after switching runtimes.'
                       if en else 'DirectML 验证通过。可选 onnx + Auto，保存后重启。切换运行时后请重建索引。')
        if not cpu_only and not error:
            from ..onnx_encoder import verified_adapter
            name, _ = verified_adapter(self._paths.shared_root)
            message = f'{name} · {message}' if name else message
            self._refresh_reranker_state()
        self.onnx_hint.setText(message)
        self.logMessageAdded.emit(message)
        self.device_runtime_status_label.setText(self._device_runtime_status_text())

    def _device_summary(self) -> str:
        en = self._language_code.startswith('en')
        info = self._acceleration_payload or {}
        adapters = ' / '.join(self._display_adapters) or info.get('gpu_name') or info.get('cuda_name') or ''
        cuda = info.get('cuda_available')
        nvidia = cuda or info.get('gpu_present') or 'nvidia' in adapters.lower()
        onnx = self.runtime_combo.currentText() == 'onnx'
        if nvidia:
            advice = ('Prefer torch + Auto. ONNX is optional.' if en else '优先选 torch + Auto，也可选 ONNX。')
            if not cuda and not onnx:
                advice += (' Check CUDA under Settings → Runtime.' if en else '尚未确认显卡加速可用，请到「配置 → 运行组件」检查「N 卡 / CUDA 加速」。')
        elif self._dml_ready():
            advice = 'DirectML verified. Keep onnx + Auto.' if en else '显卡加速已验证，推荐 onnx + Auto。'
        elif adapters:
            advice = ('Try onnx + Auto for a DirectX 12 GPU.' if en else '支持 DirectX 12 的显卡可试用 onnx + Auto，在本页验证显卡加速。')
        else:
            advice = ('Keep Auto. No GPU confirmed yet.' if en else '建议保留 Auto，目前尚未确认可用显卡。')
        lines = [('Runtime and device · ' if en else '运行时与设备推荐 · ') + (adapters + ' · ' if adapters else '') + advice]
        if not self._vector_backend_enabled():
            lines.append('Semantic search is off. Select lancedb to enable it.' if en else '当前已关闭语义检索。如需按意思搜索，请将下方「向量后端」改为 lancedb。')
        elif not onnx and info and not (info.get('torch_available') and info.get('runtime_complete')):
            lines.append('Settings → Runtime · Check Local semantic core and Index and storage support.' if en else '配置 → 运行组件 · 请检查「本地语义核心」和「索引与存储支撑」是否已就绪。')
        rank = 'ONNX' if onnx and self.reranker_model_edit.text().strip() == 'BAAI/bge-reranker-v2-m3' else 'Torch'
        lines.append(f'Settings → Retrieval · Optional {rank} reranker for better ordering.' if en else
                     f'配置 → 检索增强推荐 · 如需优化结果顺序，可按需下载并启用 {rank} 重排模型。')
        if self.reranker_enabled_check.isChecked():
            lines[-1] = ('Settings → Retrieval · Reranking enabled.' if en else
                         '配置 → 检索增强 · 已开启重排，可在该页查看模型是否就绪。')
        return '\n'.join(lines)

    def _runtime_available_for_device(self, device_name: str) -> bool:
        if not self._backend_enabled_value(getattr(self._config, 'vector_backend', 'disabled')):
            return True
        acceleration = dict(self._acceleration_payload or {})
        if not bool(acceleration.get('runtime_complete')):
            return False
        if not bool(acceleration.get('torch_available')) or not bool(acceleration.get('sentence_transformers_available')):
            return False
        requested = self._normalize_device_code(device_name)
        return requested != 'cuda' or bool(acceleration.get('cuda_available'))

    def _actual_mode_text(self) -> str:
        requested = self._current_device_value() if hasattr(self, 'device_combo') else self._normalize_device_code(getattr(self._config, 'vector_device', 'auto'))
        resolved = resolve_vector_device_cached(requested)
        if resolved == 'cuda' and self._runtime_available_for_device(requested):
            return self._tr('device_status_mode_gpu')
        return self._tr('device_status_mode_cpu')

    def _device_runtime_status_text(self) -> str:
        if self.runtime_combo.currentText() == 'onnx':
            from ..onnx_encoder import verified
            en = self._language_code.startswith('en')
            if (self.model_edit.text().strip() or 'BAAI/bge-m3').lower() != 'baai/bge-m3':
                return 'Custom ONNX model · DirectML unavailable' if en else '自定义 ONNX 模型不使用 DirectML。'
            if self._current_device_value() == 'cuda':
                return 'Select Auto or CPU.' if en else '请选择 Auto 或 CPU，CUDA 需使用 torch。'
            if self._current_device_value() == 'directml':
                if not self._dml_ready():
                    return 'Verify DirectML or select Auto.' if en else '显卡验证已失效，请重新验证或改选 Auto。'
                return 'ONNX · GPU (DirectML) · ' + ('Fixed. No CPU retry.' if en else '已固定显卡，失败时不自动切换到 CPU。')
            gpu = self._current_device_value() == 'auto' and verified(self._paths, self._onnx_selection())
            return ('ONNX · DirectML (Auto)' if gpu else 'ONNX · CPU') + (
                ' · Planned device. See Activity for actual usage.' if en else ' · 预计使用的设备，查询实际使用情况见「活动日志」。')
        acceleration = dict(self._acceleration_payload or {})
        if not acceleration:
            return self._tr('device_summary_detecting')
        gpu_name = str(acceleration.get('gpu_name') or acceleration.get('cuda_name') or '').strip()
        nvcc_version = str(acceleration.get('nvcc_version') or '').strip()
        runtime_exists = bool(acceleration.get('runtime_exists'))
        runtime_complete = bool(acceleration.get('runtime_complete'))
        missing_items = [str(item) for item in (acceleration.get('runtime_missing_items') or []) if str(item).strip()]
        gpu_value = gpu_name or next((name for name in self._display_adapters if 'nvidia' in name.lower()), self._tr('device_status_value_not_detected'))
        if acceleration.get('cuda_available'):
            cuda_value = self._tr('device_status_value_cuda_ready', version=nvcc_version or str(acceleration.get('torch_version') or '').strip() or self._tr('none_value'))
        elif acceleration.get('nvcc_available'):
            cuda_value = self._tr('device_status_value_cuda_toolkit_only', version=nvcc_version or self._tr('none_value'))
        else:
            cuda_value = self._tr('device_status_value_not_detected')
        runtime_dir_value = self._tr('device_status_value_yes') if runtime_exists else self._tr('device_status_value_no')
        runtime_integrity_value = self._tr('device_status_value_complete') if runtime_complete else self._tr('device_status_value_incomplete')
        cpu_ready = runtime_complete and acceleration.get('torch_available') and acceleration.get('sentence_transformers_available')
        cpu_value = self._tr('device_status_value_yes') if cpu_ready else self._tr('device_status_value_cpu_unavailable')
        lines = [
            self._tr('device_runtime_status_title'),
            self._tr('device_runtime_status_gpu', value=gpu_value),
            self._tr('device_runtime_status_cuda', value=cuda_value),
            self._tr('device_runtime_status_runtime', value=runtime_dir_value),
            self._tr('device_runtime_status_integrity', value=runtime_integrity_value),
            self._tr('device_runtime_status_cpu', value=cpu_value),
            self._tr('device_runtime_status_mode', value=self._actual_mode_text()),
        ]
        if not cpu_ready and not acceleration.get('cuda_available'):
            lines[-1] = self._tr('device_runtime_status_mode', value='Pending verification' if self._language_code.startswith('en') else '运行组件待确认')
        if missing_items:
            lines.append(self._tr('device_runtime_status_runtime_missing_items', items=', '.join(missing_items)))
        return '\n'.join(lines)

    def _collect_vault_paths(self, active_vault: str = '') -> list[str]:
        ordered: list[str] = []
        seen: set[str] = set()
        for raw_value in [active_vault, *self._saved_vaults]:
            normalized = normalize_vault_path(raw_value)
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            ordered.append(normalized)
        return ordered

    def _normalize_md_selected_vaults(self, selected_vaults: list[str] | tuple[str, ...] | None = None, *, active_vault: str = '') -> list[str]:
        ordered: list[str] = []
        seen: set[str] = set()
        allowed = {item.lower() for item in self._collect_vault_paths(active_vault)}
        for raw_value in list(selected_vaults or []):
            normalized = normalize_vault_path(raw_value)
            lowered = normalized.lower()
            if not normalized or lowered in seen or lowered not in allowed:
                continue
            seen.add(lowered)
            ordered.append(normalized)
        if not ordered and active_vault:
            normalized_active = normalize_vault_path(active_vault)
            if normalized_active:
                ordered.append(normalized_active)
        return ordered

    def _selected_markdown_vaults(self) -> list[str]:
        return list(self._normalize_md_selected_vaults(self._md_selected_vaults, active_vault=self.vault_edit.text().strip()))

    @staticmethod
    def _source_directory_exists(path: str) -> bool:
        normalized = normalize_vault_path(path)
        if not normalized:
            return False
        try:
            return Path(normalized).is_dir()
        except OSError:
            return False

    def _is_md_vault_selected(self, vault: str) -> bool:
        normalized = normalize_vault_path(vault).lower()
        return any(normalize_vault_path(item).lower() == normalized for item in self._selected_markdown_vaults())

    def _ready_md_vault_snapshots(self) -> list[dict[str, object]]:
        ready: list[dict[str, object]] = []
        for vault in self._selected_markdown_vaults():
            snapshot = self._md_vault_snapshots.get(vault)
            if isinstance(snapshot, dict) and snapshot.get('index_ready'):
                ready.append(snapshot)
        return ready

    def _md_vault_index_status_text(self, vault: str, snapshot: dict[str, object] | None, *, path_ready: bool) -> str:
        if normalize_vault_path(vault) in self._md_watch_stopping:
            return self._tr('md_vault_state_watch_stopping')
        if normalize_vault_path(vault) in self._md_watch_workers:
            return self._tr('md_vault_state_watching')
        if not isinstance(snapshot, dict):
            return self._tr('md_vault_state_unknown')
        if snapshot.get('pending_rebuild'):
            return self._tr('md_vault_state_pending')
        if snapshot.get('index_ready'):
            return self._tr('md_vault_state_ready_offline' if not path_ready else 'md_vault_state_ready')
        if snapshot.get('index_state') == 'checking':
            return self._tr('md_vault_state_checking')
        return self._tr('md_vault_state_missing')

    def _md_vault_status_text(self, vault: str, snapshot: dict[str, object] | None) -> str:
        path_ready = self._source_directory_exists(vault)
        path_text = self._tr('source_path_ready' if path_ready else 'source_path_missing')
        index_text = self._md_vault_index_status_text(vault, snapshot, path_ready=path_ready)
        return self._tr('source_and_index_status', path=path_text, index=index_text)

    def _md_vault_stats_text(self, snapshot: dict[str, object] | None) -> str:
        if not isinstance(snapshot, dict):
            return self._tr('md_vault_stats_empty')
        stats = snapshot.get('stats') if isinstance(snapshot.get('stats'), dict) else {}
        return self._tr(
            'md_vault_stats_summary',
            files=int(stats.get('files', 0) or 0),
            chunks=int(stats.get('chunks', 0) or 0),
            refs=int(stats.get('refs', 0) or 0),
        )

    @staticmethod
    def _size_row_actions(container: QtWidgets.QWidget) -> None:
        for button in container.findChildren(QtWidgets.QPushButton):
            button.ensurePolished()
            button.setMinimumWidth(button.sizeHint().width() + button.fontMetrics().horizontalAdvance('M'))
        container.setMinimumSize(container.layout().sizeHint())

    def _build_md_vault_actions_widget(self, vault: str, parent: QtWidgets.QWidget) -> QtWidgets.QWidget:
        container = QtWidgets.QWidget(parent)
        layout = QtWidgets.QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        normalized = normalize_vault_path(vault)
        source_ready = self._source_directory_exists(normalized)

        def _add_button(
            text_key: str,
            variant: str,
            handler,
            *,
            enabled: bool = True,
            tooltip_key: str = '',
        ) -> None:
            button = QtWidgets.QPushButton(self._tr(text_key), container)
            if tooltip_key:
                button.setToolTip(self._tip(tooltip_key))
            self._set_button_variant(button, variant)
            button.setMinimumHeight(scaled(self._theme, 28, minimum=26))
            button.clicked.connect(handler)
            button.setEnabled(not self._busy and enabled)
            layout.addWidget(button)

        _add_button('md_vault_row_preflight', 'secondary', lambda _checked=False, v=normalized: self._run_markdown_preflight_for_vault(v), enabled=source_ready)
        _add_button('md_vault_row_rebuild', 'primary', lambda _checked=False, v=normalized: self._run_markdown_rebuild_for_vault(v), enabled=source_ready)
        watch_stopping = normalized in self._md_watch_stopping
        if watch_stopping:
            watch_key = 'md_vault_row_watch_stopping'
        else:
            watch_key = 'md_vault_row_watch_stop' if normalized in self._md_watch_workers else 'md_vault_row_watch_start'
        _add_button(
            watch_key,
            'secondary',
            lambda _checked=False, v=normalized: self._toggle_watch_for_vault(v),
            enabled=not watch_stopping and (source_ready or normalized in self._md_watch_workers),
        )
        _add_button(
            'remove_saved_vault',
            'danger',
            lambda _checked=False, v=normalized: self._remove_vault_path(v),
            tooltip_key='remove_saved_vault',
        )
        layout.addStretch(1)
        self._size_row_actions(container)
        return container

    def _refresh_md_vault_table(self) -> None:
        if not hasattr(self, 'md_vault_table'):
            return
        active_vault = normalize_vault_path(self.vault_edit.text().strip())
        selected = self._selected_markdown_vaults()
        selected_set = {item.lower() for item in selected}
        self._md_vault_table_sync = True
        try:
            table = self.md_vault_table
            table.blockSignals(True)
            table.setRowCount(len(self._saved_vaults))
            for row, vault in enumerate(self._saved_vaults):
                normalized = normalize_vault_path(vault)
                snapshot = self._md_vault_snapshots.get(normalized)
                current_item = QtWidgets.QTableWidgetItem()
                current_item.setFlags(QtCore.Qt.ItemFlag.ItemIsUserCheckable | QtCore.Qt.ItemFlag.ItemIsEnabled)
                current_item.setCheckState(QtCore.Qt.CheckState.Checked if normalized == active_vault else QtCore.Qt.CheckState.Unchecked)
                current_item.setData(QtCore.Qt.ItemDataRole.UserRole, normalized)
                current_item.setToolTip(self._tip('md_primary_vault'))
                table.setItem(row, 0, current_item)
                enabled_item = QtWidgets.QTableWidgetItem()
                enabled_item.setFlags(QtCore.Qt.ItemFlag.ItemIsUserCheckable | QtCore.Qt.ItemFlag.ItemIsEnabled)
                enabled_item.setCheckState(QtCore.Qt.CheckState.Checked if normalized.lower() in selected_set else QtCore.Qt.CheckState.Unchecked)
                enabled_item.setData(QtCore.Qt.ItemDataRole.UserRole, normalized)
                enabled_item.setToolTip(self._tip('md_selected_scope'))
                table.setItem(row, 1, enabled_item)
                directory_item = QtWidgets.QTableWidgetItem(normalized)
                directory_item.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled)
                directory_item.setToolTip(normalized)
                if not self._source_directory_exists(normalized):
                    directory_item.setForeground(QtGui.QBrush(QtGui.QColor(self._theme.colors['chip_warn_fg'])))
                table.setItem(row, 2, directory_item)
                status_item = QtWidgets.QTableWidgetItem(self._md_vault_status_text(normalized, snapshot))
                status_item.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled)
                table.setItem(row, 3, status_item)
                stats_item = QtWidgets.QTableWidgetItem(self._md_vault_stats_text(snapshot))
                stats_item.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled)
                table.setItem(row, 4, stats_item)
                table.setCellWidget(row, 5, self._build_md_vault_actions_widget(normalized, table))
        finally:
            self.md_vault_table.blockSignals(False)
            self._md_vault_table_sync = False

    def _handle_md_vault_table_item_changed(self, item: QtWidgets.QTableWidgetItem) -> None:
        if self._md_vault_table_sync:
            return
        vault = normalize_vault_path(str(item.data(QtCore.Qt.ItemDataRole.UserRole) or ''))
        if not vault:
            return
        if item.column() == 0 and item.checkState() == QtCore.Qt.CheckState.Checked:
            self._activate_vault(vault, refresh_status=True)
            return
        if item.column() == 0 and item.checkState() != QtCore.Qt.CheckState.Checked:
            self._md_vault_table_sync = True
            try:
                item.setCheckState(QtCore.Qt.CheckState.Checked if vault == normalize_vault_path(self.vault_edit.text().strip()) else QtCore.Qt.CheckState.Unchecked)
            finally:
                self._md_vault_table_sync = False
            return
        if item.column() == 1:
            selected = self._selected_markdown_vaults()
            lowered = vault.lower()
            selected = [entry for entry in selected if normalize_vault_path(entry).lower() != lowered]
            if item.checkState() == QtCore.Qt.CheckState.Checked:
                selected.append(vault)
            self._md_selected_vaults = self._normalize_md_selected_vaults(selected, active_vault=self.vault_edit.text().strip())
            self._refresh_md_vault_table()
            self._refresh_status_summary(self._status_snapshot)

    def _remove_vault_path(self, vault: str) -> None:
        normalized = normalize_vault_path(vault)
        if not normalized:
            return
        current_active = normalize_vault_path(self.vault_edit.text().strip())
        removed_current = normalized.lower() == current_active.lower()
        if normalized in self._md_watch_workers:
            self._stop_watch_for_vault(normalized)
        remaining = [item for item in self._saved_vaults if normalize_vault_path(item).lower() != normalized.lower()]
        next_active = current_active
        if removed_current:
            next_active = remaining[0] if remaining else ''
        self._md_selected_vaults = [item for item in self._selected_markdown_vaults() if normalize_vault_path(item).lower() != normalized.lower()]
        self._md_vault_snapshots.pop(normalized, None)
        if removed_current:
            self._current_report = None
            self._status_snapshot = None
            self._latest_preflight_snapshot = None
        self._set_saved_vaults(remaining, active_vault=next_active)
        self.vault_edit.setText(next_active)
        self._refresh_workspace_summary()
        if removed_current and next_active and not self._busy and not self._watch_active:
            self._load_initial_status()
        elif removed_current:
            self.statusMessageChanged.emit(self._tr('status_ready'))
            self._refresh_status_summary(snapshot=None)
        else:
            self._refresh_status_summary(self._status_snapshot)
        self._append_log(self._tr('log_vault_removed', vault=Path(normalized).name or normalized))
    def _set_saved_vaults(self, vaults: list[str], active_vault: str = '') -> None:
        ordered: list[str] = []
        seen: set[str] = set()
        for raw_value in ([active_vault] if active_vault else []) + list(vaults):
            normalized = normalize_vault_path(raw_value)
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            ordered.append(normalized)
        self._saved_vaults = ordered
        self._md_selected_vaults = self._normalize_md_selected_vaults(self._md_selected_vaults, active_vault=active_vault or self.vault_edit.text().strip())
        self.saved_vault_combo.blockSignals(True)
        self.saved_vault_combo.clear()
        self.saved_vault_combo.addItems(self._saved_vaults)
        if active_vault:
            self.saved_vault_combo.setCurrentText(normalize_vault_path(active_vault))
        elif self._saved_vaults:
            self.saved_vault_combo.setCurrentIndex(0)
        self.saved_vault_combo.blockSignals(False)
        self._refresh_md_vault_table()
        if self._extension_state_loaded:
            self._refresh_extension_saved_vault_sources()

    def _refresh_extension_saved_vault_sources(self) -> None:
        if self._suppress_extension_vault_refresh:
            return
        if not hasattr(self, 'ext_pdf_enabled_check') or not self._extension_state_loaded:
            return
        try:
            self._extension_state = self._normalize_extension_registry_state(
                self._extension_state,
                self._paths,
                self.vault_edit.text().strip(),
            )
            self._extension_registry.save(self._paths, self._extension_state)
        except OSError as exc:
            LOGGER.warning('Failed to refresh extension source directories after vault changes: %s', exc)
            return
        self._apply_extension_state_to_controls()

    def _refresh_workspace_summary(self) -> None:
        vault = normalize_vault_path(self.vault_edit.text().strip())
        data_root = self._selected_data_root()
        show_probe_summary = self._recovery_mode or self._has_pending_data_root_switch()
        if not vault:
            summary = self._tr('workspace_empty')
        else:
            try:
                paths = build_data_paths(Path(data_root), vault)
                summary = self._tr(
                    'workspace_current',
                    vault=Path(vault).name or vault,
                    workspace=paths.root,
                    shared=paths.shared_root,
                )
            except OSError:
                summary = self._tr('workspace_pending', vault=Path(vault).name or vault)
        selected_count = len(self._selected_markdown_vaults())
        if selected_count > 1:
            summary = f"{summary}\n\n{self._tr('md_vault_scope_summary', current=Path(vault).name or vault or self._tr('none_value'), count=selected_count)}"
        if show_probe_summary:
            summary = f"{self._selected_data_root_preview_summary()}\n\n{summary}"
        self.workspace_summary_label.setText(summary)
        self.data_workspace_label.setText(summary)
        self._refresh_log_storage_summary()

    def _gather_markdown_status_snapshots(self, vaults: list[str], data_root: str) -> dict[str, dict[str, object] | None]:
        snapshots: dict[str, dict[str, object] | None] = {}
        for vault in vaults:
            normalized = normalize_vault_path(vault)
            if not normalized:
                continue
            config = replace(
                self._config,
                vault_path=normalized,
                md_selected_vault_paths=self._normalize_md_selected_vaults(self._md_selected_vaults, active_vault=normalized),
            )
            paths = ensure_data_paths(data_root, normalized)
            service = OmniClipService(config, paths)
            try:
                snapshots[normalized] = service.status_snapshot()
            finally:
                service.close()
        return snapshots

    def _schedule_markdown_status_refresh(self) -> None:
        if self._md_status_worker is not None or self._busy or self._recovery_mode:
            return
        vaults = self._collect_vault_paths(self.vault_edit.text().strip())
        if not vaults:
            self._md_vault_snapshots = {}
            self._refresh_md_vault_table()
            return
        data_root = self._active_data_root()
        worker = FunctionWorker(fn=lambda vaults=list(vaults), root=data_root: self._gather_markdown_status_snapshots(vaults, root))
        worker.succeeded.connect(self._on_markdown_status_refresh_success)
        worker.failed.connect(self._on_markdown_status_refresh_failed)
        worker.finished.connect(self._on_markdown_status_refresh_finished)
        self._md_status_worker = worker
        worker.start()

    def _on_markdown_status_refresh_success(self, payload: object) -> None:
        if isinstance(payload, dict):
            self._md_vault_snapshots.update({normalize_vault_path(key): value for key, value in payload.items() if normalize_vault_path(key)})
            self._refresh_md_vault_table()
            self._refresh_status_summary(self._status_snapshot)

    def _on_markdown_status_refresh_failed(self, message: str, traceback_text: str) -> None:
        LOGGER.warning('Markdown multi-vault status refresh failed: %s', message)

    def _on_markdown_status_refresh_finished(self) -> None:
        self._md_status_worker = None
    def _on_data_root_text_changed(self) -> None:
        self._refresh_workspace_summary()
        if self._recovery_mode:
            self._update_recovery_notice()
        self._emit_query_block_state()
    def _set_chip_style(self, widget: QtWidgets.QLabel, *, ok: bool = False, warn: bool = False) -> None:
        widget.setProperty('ready', ok)
        if not getattr(self, '_guide_manually_toggled', False) and hasattr(self, 'runtime_chip'):
            ready = all(chip.property('ready') for chip in (self.vault_chip, self.model_chip, self.index_chip, self.runtime_chip))
            if ready and not self.quick_steps_widget.isHidden():
                self.quick_steps_widget.hide()
                self.quick_start_button.setText(self._tr('quick_start_show'))
        colors = self._theme.colors
        if ok:
            bg = colors['chip_ok_bg']
            fg = colors['chip_ok_fg']
        elif warn:
            bg = colors['chip_warn_bg']
            fg = colors['chip_warn_fg']
        else:
            bg = colors['chip_neutral_bg']
            fg = colors['chip_neutral_fg']
        widget.setStyleSheet(f'background:{bg}; color:{fg}; border-radius:8px; padding:6px 10px;')
    def _current_model_name(self) -> str:
        if hasattr(self, 'model_edit'):
            value = self.model_edit.text().strip()
            if value:
                return value
        return str(getattr(self._config, 'vector_model', 'BAAI/bge-m3') or 'BAAI/bge-m3').strip() or 'BAAI/bge-m3'

    def _current_reranker_model_name(self) -> str:
        if hasattr(self, 'reranker_model_edit'):
            value = self.reranker_model_edit.text().strip()
            if value:
                return value
        return str(getattr(self._config, 'reranker_model', 'BAAI/bge-reranker-v2-m3') or 'BAAI/bge-reranker-v2-m3').strip() or 'BAAI/bge-reranker-v2-m3'

    def _bootstrap_button_text(self) -> str:
        return self._tr('bootstrap_button_named', model=self._current_model_name())

    def _delete_model_button_text(self) -> str:
        return self._tr('delete_model_button_named', model=self._current_model_name())

    def _delete_reranker_button_text(self) -> str:
        return self._tr('delete_reranker_button_named', model=self._current_reranker_model_name())

    def _refresh_model_download_text(self) -> None:
        if hasattr(self, 'bootstrap_button'):
            self.bootstrap_button.setText(self._bootstrap_button_text())
            self.bootstrap_button.setEnabled(not self._busy)
        if hasattr(self, 'delete_model_button'):
            self.delete_model_button.setText(self._delete_model_button_text())
            self.delete_model_button.setEnabled(not self._busy)

    def _refresh_reranker_download_text(self) -> None:
        if hasattr(self, 'delete_reranker_button'):
            self.delete_reranker_button.setText(self._delete_reranker_button_text())
            self.delete_reranker_button.setEnabled(not self._busy)
        if hasattr(self, 'bootstrap_reranker_button'):
            self.bootstrap_reranker_button.setEnabled(not self._busy)

    def _refresh_overview_chips(self) -> None:
        configured_vault = normalize_vault_path(self.vault_edit.text().strip())
        vault_ready = self._source_directory_exists(configured_vault)
        if vault_ready:
            self.vault_chip.setText(self._tr('vault_ready'))
        elif configured_vault:
            self.vault_chip.setText(self._tr('vault_source_missing'))
        else:
            self.vault_chip.setText(self._tr('vault_missing'))
        self._set_chip_style(self.vault_chip, ok=vault_ready, warn=bool(configured_vault) and not vault_ready)
        model_ready = self._is_model_ready()
        model_name = self._current_model_name()
        en = self._language_code.startswith('en')
        self.bootstrap_button.setText(('Check model' if en else '检查向量模型') if model_ready else self._bootstrap_button_text())
        self.model_chip.setText(self._tr('model_ready_named', model=model_name) if model_ready else self._tr('model_missing_named', model=model_name))
        if not model_ready and not self._vector_backend_enabled():
            self.model_chip.setText('Keyword search · no model needed' if en else '关键词检索 · 无需向量模型')
        self._set_chip_style(self.model_chip, ok=model_ready, warn=not model_ready and self._vector_backend_enabled())
        label_text, ok_flag, warn_flag, tooltip_text = self._summarize_knowledge_base_index_status()
        self.index_chip.setText(label_text)
        self.index_chip.setToolTip(tooltip_text)
        self._set_chip_style(self.index_chip, ok=ok_flag, warn=warn_flag)

    def _summarize_knowledge_base_index_status(self) -> tuple[str, bool, bool, str]:
        en = self._language_code.startswith('en')
        vector_enabled = self._vector_backend_enabled()
        md_state = self._current_index_state()
        snapshot = self._status_snapshot if isinstance(self._status_snapshot, dict) else {}
        raw_snapshot_state = str(snapshot.get('index_state') or '').strip().lower()
        stats = snapshot.get('stats') if isinstance(snapshot.get('stats'), dict) else {}
        has_md_stats = (
            raw_snapshot_state != 'checking'
            and bool(stats)
            and ('files' in stats or 'chunks' in stats)
        )
        md_files = int(stats.get('files', 0) or 0) if has_md_stats else 0
        md_chunks = int(stats.get('chunks', 0) or 0) if has_md_stats else 0
        md_has_data = (md_files > 0 or md_chunks > 0) if has_md_stats else (md_state == 'ready')
        md_is_empty = md_state == 'ready' and has_md_stats and md_files == 0 and md_chunks == 0
        vector_table_ready = self._semantic_vector_table_ready()
        md_semantic_missing = md_state == 'ready' and md_has_data and vector_enabled and vector_table_ready is False

        ext_state = getattr(self, '_extension_state', None)
        pdf_cfg = getattr(ext_state, 'pdf_config', None)
        tika_cfg = getattr(ext_state, 'tika_config', None)
        ext_snapshot = getattr(ext_state, 'snapshot', None)
        pdf_status = getattr(ext_snapshot, 'pdf', None)
        tika_status = getattr(ext_snapshot, 'tika', None)

        def _ext_info(cfg, status) -> dict[str, object]:
            if cfg is None or status is None or not bool(getattr(cfg, 'enabled', False)):
                return {
                    'enabled': False,
                    'configured': False,
                    'building': False,
                    'ready': False,
                    'has_data': False,
                    'docs': 0,
                    'error': False,
                    'unbuilt': False,
                    'vector_ready': False,
                }
            selected_sources = [item for item in (getattr(cfg, 'source_directories', None) or []) if getattr(item, 'selected', False)]
            configured = bool(selected_sources)
            idx_state = getattr(status, 'index_state', ExtensionIndexState.NOT_BUILT)
            docs = int(getattr(status, 'indexed_document_count', 0) or 0)
            building = bool(getattr(status, 'build_in_progress', False)) or idx_state in {
                ExtensionIndexState.BUILDING,
                ExtensionIndexState.CANCELLING,
            }
            has_error = bool(getattr(status, 'last_error', '')) or idx_state in {
                ExtensionIndexState.ERROR,
                ExtensionIndexState.INTERRUPTED,
                ExtensionIndexState.RESUMABLE,
                ExtensionIndexState.PAUSED,
                ExtensionIndexState.STALE,
            }
            ready = (not has_error) and idx_state in {ExtensionIndexState.READY, ExtensionIndexState.WATCHING}
            has_data = ready and (docs > 0 or bool(getattr(status, 'query_ready', False)))
            unbuilt = configured and (not building) and (not has_error) and (not has_data)
            return {
                'enabled': True,
                'configured': configured,
                'building': building,
                'ready': ready,
                'has_data': has_data,
                'docs': docs,
                'error': has_error,
                'unbuilt': unbuilt,
                'vector_ready': bool(getattr(status, 'vector_ready', False)),
            }

        pdf = _ext_info(pdf_cfg, pdf_status)
        tika = _ext_info(tika_cfg, tika_status)

        tooltip_lines: list[str] = []
        if md_state == 'ready' and md_has_data:
            if has_md_stats:
                tooltip_lines.append(
                    f"Markdown: {md_files} files / {md_chunks} chunks" if en else f"Markdown：{md_files} 个文件 / {md_chunks} 个片段"
                )
            else:
                tooltip_lines.append('Markdown: ready' if en else 'Markdown：已就绪')
        elif md_is_empty:
            tooltip_lines.append('Markdown: 0 files / 0 chunks' if en else 'Markdown：0 个文件 / 0 个片段（空）')
        elif md_state == 'pending':
            tooltip_lines.append('Markdown: pending rebuild' if en else 'Markdown：待完成建库')
        elif md_state == 'checking':
            tooltip_lines.append('Markdown: checking' if en else 'Markdown：检测中')
        else:
            tooltip_lines.append('Markdown: not built' if en else 'Markdown：尚未建库')

        if pdf['enabled']:
            pdf_label, _, _ = self._extension_pipeline_status('pdf', pdf_cfg, pdf_status)
            pdf_count = int(pdf['docs'])
            tooltip_lines.append(
                f"PDF: {pdf_label} ({pdf_count} docs)" if (en and pdf_count > 0) else (
                    f"PDF：{pdf_label}（{pdf_count} 个文档）" if (not en and pdf_count > 0) else f"PDF：{pdf_label}"
                )
            )
        if tika['enabled']:
            tika_label, _, _ = self._extension_pipeline_status('tika', tika_cfg, tika_status)
            tika_count = int(tika['docs'])
            tooltip_lines.append(
                f"Tika: {tika_label} ({tika_count} docs)" if (en and tika_count > 0) else (
                    f"Tika：{tika_label}（{tika_count} 个文档）" if (not en and tika_count > 0) else f"Tika：{tika_label}"
                )
            )
        tooltip = '\n'.join(tooltip_lines)

        any_building = bool(pdf['building']) or bool(tika['building'])
        any_ext_error = bool(pdf['error']) or bool(tika['error'])
        any_ext_unbuilt = bool(pdf['unbuilt']) or bool(tika['unbuilt'])
        pdf_ready = bool(pdf['has_data'])
        tika_ready = bool(tika['has_data'])
        pdf_semantic_missing = pdf_ready and vector_enabled and not bool(pdf['vector_ready'])
        tika_semantic_missing = tika_ready and vector_enabled and not bool(tika['vector_ready'])
        md_ready = md_state == 'ready' and md_has_data

        if any_building:
            return self._tr('index_building'), False, True, tooltip
        if md_state == 'pending':
            return self._tr('index_pending'), False, True, tooltip
        if md_state == 'checking' and not pdf_ready and not tika_ready:
            return self._tr('index_checking'), False, False, tooltip

        # Extension-only ready cases (no Markdown indexed data, so do not show Markdown semantic-missing warnings).
        if not md_ready and pdf_ready and not tika_ready:
            if any_ext_error or any_ext_unbuilt:
                return self._tr('index_partial_unready'), False, True, tooltip
            if pdf_semantic_missing:
                return self._tr('index_pdf_ready_semantic_missing'), False, True, tooltip
            pdf_docs = int(pdf['docs'])
            label = self._tr('index_pdf_ready_count', count=pdf_docs) if pdf_docs > 0 else self._tr('index_pdf_ready')
            return label, True, False, tooltip
        if not md_ready and tika_ready and not pdf_ready:
            if any_ext_error or any_ext_unbuilt:
                return self._tr('index_partial_unready'), False, True, tooltip
            if tika_semantic_missing:
                return self._tr('index_tika_ready_semantic_missing'), False, True, tooltip
            tika_docs = int(tika['docs'])
            label = self._tr('index_tika_ready_count', count=tika_docs) if tika_docs > 0 else self._tr('index_tika_ready')
            return label, True, False, tooltip
        if not md_ready and pdf_ready and tika_ready:
            if any_ext_error or any_ext_unbuilt:
                return self._tr('index_partial_unready'), False, True, tooltip
            if pdf_semantic_missing or tika_semantic_missing:
                return self._tr('index_ready_semantic_missing'), False, True, tooltip
            return self._tr('index_ready'), True, False, tooltip

        if md_ready:
            if any_ext_error or any_ext_unbuilt:
                return self._tr('index_partial_unready'), False, True, tooltip
            if not vector_enabled:
                return self._tr('index_ready_lexical_only'), False, True, tooltip
            if md_semantic_missing or pdf_semantic_missing or tika_semantic_missing:
                return self._tr('index_ready_semantic_missing'), False, True, tooltip
            return self._tr('index_ready'), True, False, tooltip

        if any_ext_error:
            return self._tr('index_partial_unready'), False, True, tooltip
        if md_is_empty:
            return self._tr('index_empty'), False, True, tooltip
        return self._tr('index_missing'), False, False, tooltip
    def _refresh_device_options(self, payload: dict[str, object] | None = None) -> None:
        if isinstance(payload, dict):
            self._acceleration_payload = dict(payload)
        from ..onnx_encoder import verified_adapter
        info = self._acceleration_payload or {}
        en = self._language_code.startswith('en')
        onnx = self.runtime_combo.currentText() == 'onnx'
        gpu = 'directml' if onnx else 'cuda'
        ready = self._dml_ready() if onnx else bool(info.get('cuda_available'))
        name = verified_adapter(self._paths.shared_root)[0] if onnx else info.get('cuda_name')
        label = 'GPU · DirectML' if onnx else self._device_option_label('cuda')
        if ready and name:
            label += ' · ' + str(name)
        reason = ('Verify GPU below' if en else '请在下方验证显卡加速') if onnx else (
            'Check Settings → Runtime → CUDA' if en else '请检查「配置 → 运行组件 → N 卡 / CUDA 加速」')
        if onnx and self.model_edit.text().strip().lower() not in ('', 'baai/bge-m3'):
            reason = 'Requires BAAI/bge-m3' if en else '仅支持 BAAI/bge-m3'
        current = self._current_device_value()
        self.device_combo.blockSignals(True)
        self.device_combo.clear()
        self.device_combo.addItem(self._device_option_label('auto'), 'auto')
        self.device_combo.addItem(label + (' · ' + reason if onnx and not ready else ''), gpu)
        item = self.device_combo.model().item(1)
        item.setEnabled(ready)
        item.setToolTip(('GPU only. Choose Auto for CPU recovery.' if en else
                         '固定显卡。选择 Auto 可在失败时切回 CPU。') if ready else reason)
        self.device_combo.addItem(self._device_option_label('cpu'), 'cpu')
        self._set_device_value(current if current in ('cpu', gpu) else 'auto')
        self.device_combo.blockSignals(False)
        self._update_onnx_hint()
        self.device_summary_label.setText(self._device_summary())
        self.device_runtime_status_label.setText(self._device_runtime_status_text())
    @staticmethod
    def _backend_enabled_value(backend: str | None) -> bool:
        return (str(backend or 'disabled').strip().lower() or 'disabled') not in {'', 'disabled', 'none', 'off'}

    def _vector_backend_enabled(self) -> bool:
        backend = self.backend_combo.currentText().strip() if hasattr(self, 'backend_combo') else getattr(self._config, 'vector_backend', 'disabled')
        return self._backend_enabled_value(backend)

    def _semantic_vector_table_ready(self, snapshot: dict[str, object] | None = None) -> bool | None:
        source = snapshot if isinstance(snapshot, dict) else (self._status_snapshot if isinstance(self._status_snapshot, dict) else None)
        if not isinstance(source, dict) or 'vector_table_ready' not in source:
            return None
        value = source.get('vector_table_ready')
        if value is None:
            return None
        return bool(value)

    def _semantic_vector_rebuild_needed(self, config: AppConfig, snapshot: dict[str, object] | None = None) -> bool:
        if not self._backend_enabled_value(getattr(config, 'vector_backend', 'disabled')):
            return False
        if self._current_index_state(snapshot) != 'ready':
            return False
        source = snapshot if isinstance(snapshot, dict) else (self._status_snapshot if isinstance(self._status_snapshot, dict) else {})
        stats = source.get('stats') if isinstance(source.get('stats'), dict) else {}
        if stats and ('files' in stats or 'chunks' in stats) and int(stats.get('files', 0) or 0) == 0 and int(stats.get('chunks', 0) or 0) == 0:
            return False
        return self._semantic_vector_table_ready(snapshot) is False

    def _maybe_auto_enable_semantic_backend(
        self,
        config: AppConfig,
        paths,
        snapshot: dict[str, object] | None = None,
    ) -> tuple[AppConfig, dict[str, object] | None, bool]:
        if self._recovery_mode or self._has_pending_data_root_switch():
            return config, snapshot, False
        if self._backend_enabled_value(getattr(config, 'vector_backend', 'disabled')):
            return config, snapshot, False
        if not is_local_model_ready(config, paths):
            return config, snapshot, False
        candidate = replace(config, vector_backend='lancedb')
        acceleration = dict(self._acceleration_payload or {})
        if not (
            bool(acceleration.get('runtime_complete'))
            and bool(acceleration.get('torch_available'))
            and bool(acceleration.get('sentence_transformers_available'))
        ):
            return config, snapshot, False
        try:
            save_config(candidate, paths)
        except Exception:
            LOGGER.exception('Qt semantic backend auto-enable failed while saving config.')
            return config, snapshot, False
        updated_snapshot = dict(snapshot) if isinstance(snapshot, dict) else None
        if updated_snapshot is not None:
            updated_snapshot['vector_backend'] = 'lancedb'
        self._apply_config_to_controls(candidate, paths)
        needs_rebuild = self._semantic_vector_rebuild_needed(candidate, updated_snapshot)
        status_key = 'status_semantic_backend_auto_enabled_rebuild' if needs_rebuild else 'status_semantic_backend_auto_enabled'
        log_key = 'log_semantic_backend_auto_enabled_rebuild' if needs_rebuild else 'log_semantic_backend_auto_enabled'
        self.statusMessageChanged.emit(self._tr(status_key, model=candidate.vector_model))
        self._append_log(self._tr(log_key, model=candidate.vector_model))
        return candidate, updated_snapshot, True
    def _runtime_missing_for_cuda(self) -> bool:
        payload = runtime_guidance_context(self.runtime_combo.currentText().strip() or 'torch', 'cuda', force_refresh=True)
        if not payload.get('gpu_present'):
            return False
        if not payload.get('cuda_available'):
            return True
        try:
            config, _paths = self._collect_config(False)
        except Exception:
            config = replace(self._config)
        config = replace(config, vector_device='cuda')
        return runtime_dependency_issue(config) is not None
    def _runtime_guidance_auto_popup_allowed(self) -> bool:
        return not self._device_runtime_prompt_suppressed and not self._busy and not self._watch_active
    def _build_extensions_page(self, parent: QtWidgets.QWidget) -> None:
        card, layout = self._make_card('left_tab_extensions')
        self._insert_card(parent, 0, card)
        subtitle = QtWidgets.QLabel(self._tr('extensions_subtitle'), card)
        subtitle.setProperty('role', 'subtitle')
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        summary_title = QtWidgets.QLabel(self._tr('extensions_status_summary_title'), card)
        summary_title.setProperty('role', 'cardTitle')
        layout.addWidget(summary_title)
        chips = QtWidgets.QHBoxLayout()
        chips.setSpacing(8)
        layout.addLayout(chips)
        self.ext_pdf_chip = QtWidgets.QLabel(card)
        self.ext_tika_chip = QtWidgets.QLabel(card)
        self.ext_tika_formats_chip = QtWidgets.QLabel(card)
        for chip in (self.ext_pdf_chip, self.ext_tika_chip, self.ext_tika_formats_chip):
            chip.setMargin(8)
            chips.addWidget(chip)
        chips.addStretch(1)

        actions_title = QtWidgets.QLabel(self._tr('extensions_global_actions_title'), card)
        actions_title.setProperty('role', 'cardTitle')
        layout.addWidget(actions_title)
        actions = QtWidgets.QHBoxLayout()
        actions.setSpacing(8)
        layout.addLayout(actions)
        self.ext_preflight_button = QtWidgets.QPushButton(self._tr('extensions_global_preflight'), card)
        self._set_button_variant(self.ext_preflight_button, 'secondary')
        self.ext_preflight_button.clicked.connect(self._run_extension_preflight)
        actions.addWidget(self.ext_preflight_button)
        self.ext_rebuild_button = QtWidgets.QPushButton(self._tr('extensions_global_rebuild'), card)
        self._set_button_variant(self.ext_rebuild_button, 'primary')
        self.ext_rebuild_button.clicked.connect(self._run_extension_rebuild)
        actions.addWidget(self.ext_rebuild_button)
        self.ext_stop_button = QtWidgets.QPushButton(self._tr('extensions_global_stop'), card)
        self._set_button_variant(self.ext_stop_button, 'danger')
        self.ext_stop_button.clicked.connect(self._handle_extension_stop_action)
        actions.addWidget(self.ext_stop_button)
        actions.addStretch(1)

        self.ext_global_progress_label = QtWidgets.QLabel(self._tr('extensions_progress_idle'), card)
        self.ext_global_progress_label.setProperty('role', 'guide')
        self.ext_global_progress_label.setWordWrap(True)
        layout.addWidget(self.ext_global_progress_label)
        self.ext_global_progress_bar = QtWidgets.QProgressBar(card)
        self.ext_global_progress_bar.setRange(0, 100)
        self.ext_global_progress_bar.setValue(0)
        layout.addWidget(self.ext_global_progress_bar)
        self.ext_global_progress_detail_label = QtWidgets.QLabel(card)
        self.ext_global_progress_detail_label.setProperty('role', 'muted')
        self.ext_global_progress_detail_label.setWordWrap(True)
        layout.addWidget(self.ext_global_progress_detail_label)

        support_actions = QtWidgets.QHBoxLayout()
        support_actions.setSpacing(8)
        layout.addLayout(support_actions)
        self.ext_open_logs_button = QtWidgets.QPushButton(self._tr('extensions_open_logs_dir'), card)
        self._set_button_variant(self.ext_open_logs_button, 'secondary')
        self.ext_open_logs_button.clicked.connect(self._open_extension_logs_dir)
        support_actions.addWidget(self.ext_open_logs_button)
        self.ext_open_diagnostics_button = QtWidgets.QPushButton(self._tr('extensions_open_diagnostics_dir'), card)
        self._set_button_variant(self.ext_open_diagnostics_button, 'secondary')
        self.ext_open_diagnostics_button.clicked.connect(self._open_extension_diagnostics_dir)
        support_actions.addWidget(self.ext_open_diagnostics_button)
        self.ext_clear_resume_button = QtWidgets.QPushButton(self._tr('extensions_clear_build_state'), card)
        self._set_button_variant(self.ext_clear_resume_button, 'secondary')
        self.ext_clear_resume_button.setToolTip(self._tip('extensions_clear_build_state'))
        self.ext_clear_resume_button.clicked.connect(self._clear_extension_build_state_for_current_pipeline)
        support_actions.addWidget(self.ext_clear_resume_button)
        support_actions.addStretch(1)

        self.ext_tabs = QtWidgets.QTabWidget(card)
        layout.addWidget(self.ext_tabs)
        self.ext_pdf_page = QtWidgets.QWidget(self.ext_tabs)
        self.ext_tika_page = QtWidgets.QWidget(self.ext_tabs)
        self.ext_tabs.addTab(self.ext_pdf_page, self._tr('extensions_pdf_tab'))
        self.ext_tabs.addTab(self.ext_tika_page, self._tr('extensions_tika_tab'))
        self._build_pdf_extension_tab(self.ext_pdf_page)
        self._build_tika_extension_tab(self.ext_tika_page)
        self._refresh_extension_overview()

    def _build_pdf_extension_tab(self, parent: QtWidgets.QWidget) -> None:
        layout = QtWidgets.QVBoxLayout(parent)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(10)
        config_card, config_layout = self._make_card()
        layout.addWidget(config_card)
        self.ext_pdf_enabled_check = QtWidgets.QCheckBox(self._tr('extensions_enable_pdf'), config_card)
        self.ext_pdf_enabled_check.toggled.connect(self._on_pdf_enabled_toggled)
        config_layout.addWidget(self.ext_pdf_enabled_check)
        hint = QtWidgets.QLabel(self._tr('extensions_pdf_sources_hint'), config_card)
        hint.setProperty('role', 'muted')
        hint.setWordWrap(True)
        config_layout.addWidget(hint)

        source_card, source_layout = self._make_card('extensions_source_dirs_title')
        layout.addWidget(source_card)
        self.ext_pdf_source_table = self._create_extension_source_table(source_card, 'pdf')
        source_layout.addWidget(self.ext_pdf_source_table)
        source_actions = QtWidgets.QHBoxLayout()
        source_layout.addLayout(source_actions)
        self.ext_pdf_add_dir_button = QtWidgets.QPushButton(self._tr('extensions_add_dir'), source_card)
        self._set_button_variant(self.ext_pdf_add_dir_button, 'secondary')
        self.ext_pdf_add_dir_button.clicked.connect(lambda: self._add_extension_source_directory('pdf'))
        source_actions.addWidget(self.ext_pdf_add_dir_button)
        source_actions.addStretch(1)
        layout.addStretch(1)

    def _build_tika_extension_tab(self, parent: QtWidgets.QWidget) -> None:
        layout = QtWidgets.QVBoxLayout(parent)
        layout.setContentsMargins(0, 10, 0, 0)
        layout.setSpacing(10)
        config_card, config_layout = self._make_card()
        layout.addWidget(config_card)
        self.ext_tika_enabled_check = QtWidgets.QCheckBox(self._tr('extensions_enable_tika'), config_card)
        self.ext_tika_enabled_check.toggled.connect(self._on_tika_enabled_toggled)
        config_layout.addWidget(self.ext_tika_enabled_check)
        hint = QtWidgets.QLabel(self._tr('extensions_tika_sources_hint'), config_card)
        hint.setProperty('role', 'muted')
        hint.setWordWrap(True)
        config_layout.addWidget(hint)

        runtime_card, runtime_layout = self._make_card('extensions_runtime_title')
        layout.addWidget(runtime_card)
        self.ext_tika_runtime_status_label = QtWidgets.QLabel(runtime_card)
        self.ext_tika_runtime_status_label.setProperty('role', 'guide')
        runtime_layout.addWidget(self.ext_tika_runtime_status_label)
        self.ext_tika_runtime_version_label = QtWidgets.QLabel(runtime_card)
        self.ext_tika_runtime_version_label.setProperty('role', 'muted')
        runtime_layout.addWidget(self.ext_tika_runtime_version_label)
        self.ext_tika_runtime_root_label = QtWidgets.QLabel(runtime_card)
        self.ext_tika_runtime_root_label.setProperty('role', 'muted')
        self.ext_tika_runtime_root_label.setWordWrap(True)
        runtime_layout.addWidget(self.ext_tika_runtime_root_label)
        self.ext_tika_runtime_progress_label = QtWidgets.QLabel(runtime_card)
        self.ext_tika_runtime_progress_label.setProperty('role', 'guide')
        self.ext_tika_runtime_progress_label.setWordWrap(True)
        runtime_layout.addWidget(self.ext_tika_runtime_progress_label)
        self.ext_tika_runtime_progress_bar = QtWidgets.QProgressBar(runtime_card)
        self.ext_tika_runtime_progress_bar.setTextVisible(True)
        self.ext_tika_runtime_progress_bar.setMinimum(0)
        self.ext_tika_runtime_progress_bar.setMaximum(100)
        runtime_layout.addWidget(self.ext_tika_runtime_progress_bar)
        self.ext_tika_runtime_progress_detail_label = QtWidgets.QLabel(runtime_card)
        self.ext_tika_runtime_progress_detail_label.setProperty('role', 'muted')
        self.ext_tika_runtime_progress_detail_label.setWordWrap(True)
        runtime_layout.addWidget(self.ext_tika_runtime_progress_detail_label)
        runtime_actions = QtWidgets.QHBoxLayout()
        runtime_layout.addLayout(runtime_actions)
        self.ext_tika_auto_button = QtWidgets.QPushButton(self._tr('extensions_tika_auto_install'), runtime_card)
        self._set_button_variant(self.ext_tika_auto_button, 'secondary')
        self.ext_tika_auto_button.clicked.connect(self._install_tika_runtime_requested)
        runtime_actions.addWidget(self.ext_tika_auto_button)
        self.ext_tika_manual_button = QtWidgets.QPushButton(self._tr('extensions_tika_manual_install'), runtime_card)
        self._set_button_variant(self.ext_tika_manual_button, 'secondary')
        self.ext_tika_manual_button.clicked.connect(self._show_tika_manual_install_dialog)
        runtime_actions.addWidget(self.ext_tika_manual_button)
        self.ext_tika_redetect_button = QtWidgets.QPushButton(self._tr('extensions_tika_redetect'), runtime_card)
        self._set_button_variant(self.ext_tika_redetect_button, 'secondary')
        self.ext_tika_redetect_button.clicked.connect(self._schedule_tika_runtime_refresh)
        runtime_actions.addWidget(self.ext_tika_redetect_button)
        runtime_actions.addStretch(1)

        format_card, format_layout = self._make_card('extensions_tika_formats_title')
        layout.addWidget(format_card)
        self.ext_tika_formats_summary_label = QtWidgets.QLabel(format_card)
        self.ext_tika_formats_summary_label.setProperty('role', 'guide')
        self.ext_tika_formats_summary_label.setWordWrap(True)
        format_layout.addWidget(self.ext_tika_formats_summary_label)
        self.ext_tika_select_formats_button = QtWidgets.QPushButton(self._tr('extensions_tika_formats_button'), format_card)
        self._set_button_variant(self.ext_tika_select_formats_button, 'secondary')
        self.ext_tika_select_formats_button.clicked.connect(self._open_tika_format_dialog)
        format_layout.addWidget(self.ext_tika_select_formats_button, 0, QtCore.Qt.AlignmentFlag.AlignLeft)

        source_card, source_layout = self._make_card('extensions_source_dirs_title')
        layout.addWidget(source_card)
        self.ext_tika_source_table = self._create_extension_source_table(source_card, 'tika')
        source_layout.addWidget(self.ext_tika_source_table)
        source_actions = QtWidgets.QHBoxLayout()
        source_layout.addLayout(source_actions)
        self.ext_tika_add_dir_button = QtWidgets.QPushButton(self._tr('extensions_add_dir'), source_card)
        self._set_button_variant(self.ext_tika_add_dir_button, 'secondary')
        self.ext_tika_add_dir_button.clicked.connect(lambda: self._add_extension_source_directory('tika'))
        source_actions.addWidget(self.ext_tika_add_dir_button)
        source_actions.addStretch(1)
        layout.addStretch(1)


    def _build_runtime_page(self, parent: QtWidgets.QWidget) -> None:
        card, layout = self._make_card('left_tab_runtime')
        self._insert_card(parent, 0, card)
        subtitle = QtWidgets.QLabel(self._tr('runtime_page_subtitle'), card)
        subtitle.setProperty('role', 'subtitle')
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        self.runtime_status_summary_label = QtWidgets.QLabel(card)
        self.runtime_status_summary_label.setProperty('role', 'guide')
        self.runtime_status_summary_label.setWordWrap(True)
        layout.addWidget(self.runtime_status_summary_label)
        self.runtime_install_progress_label = QtWidgets.QLabel(card)
        self.runtime_install_progress_label.setProperty('role', 'guide')
        self.runtime_install_progress_label.setWordWrap(True)
        self.runtime_install_progress_label.hide()
        layout.addWidget(self.runtime_install_progress_label)
        self.runtime_install_progress_detail_label = QtWidgets.QLabel(card)
        self.runtime_install_progress_detail_label.setProperty('role', 'muted')
        self.runtime_install_progress_detail_label.setWordWrap(True)
        self.runtime_install_progress_detail_label.hide()
        layout.addWidget(self.runtime_install_progress_detail_label)

        self.runtime_root_label = QtWidgets.QLabel(card)
        self.runtime_root_label.setProperty('role', 'muted')
        self.runtime_root_label.setWordWrap(True)
        layout.addWidget(self.runtime_root_label)
        self.runtime_install_target_label = QtWidgets.QLabel(card)
        self.runtime_install_target_label.setProperty('role', 'muted')
        self.runtime_install_target_label.setWordWrap(True)
        layout.addWidget(self.runtime_install_target_label)

        actions = QtWidgets.QHBoxLayout()
        actions.setSpacing(8)
        layout.addLayout(actions)
        self.runtime_refresh_button = QtWidgets.QPushButton(self._tr('runtime_refresh'), card)
        self._set_button_variant(self.runtime_refresh_button, 'secondary')
        self.runtime_refresh_button.clicked.connect(self._request_runtime_management_refresh)
        actions.addWidget(self.runtime_refresh_button)
        self.runtime_open_dir_button = QtWidgets.QPushButton(self._tr('runtime_open_dir'), card)
        self._set_button_variant(self.runtime_open_dir_button, 'secondary')
        self.runtime_open_dir_button.clicked.connect(self._open_runtime_directory)
        actions.addWidget(self.runtime_open_dir_button)
        actions.addStretch(1)

        table_card, table_layout = self._make_card('runtime_components_title')
        layout.addWidget(table_card)
        table_hint = QtWidgets.QLabel(self._tr('runtime_components_hint'), table_card)
        table_hint.setProperty('role', 'muted')
        table_hint.setWordWrap(True)
        table_layout.addWidget(table_hint)
        runtime_warning = QtWidgets.QLabel(self._tr('runtime_components_warning'), table_card)
        runtime_warning.setProperty('role', 'muted')
        runtime_warning.setWordWrap(True)
        warning_font = runtime_warning.font()
        warning_font.setBold(True)
        runtime_warning.setFont(warning_font)
        table_layout.addWidget(runtime_warning)

        self.runtime_components_table = QtWidgets.QTableWidget(table_card)
        self.runtime_components_table.setColumnCount(5)
        self.runtime_components_table.setHorizontalHeaderLabels([
            self._tr('runtime_col_name'),
            self._tr('runtime_col_role'),
            self._tr('runtime_col_status'),
            self._tr('runtime_col_missing'),
            self._tr('runtime_col_actions'),
        ])
        self.runtime_components_table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        self.runtime_components_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.runtime_components_table.setAlternatingRowColors(True)
        self.runtime_components_table.setWordWrap(True)
        self.runtime_components_table.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.runtime_components_table.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.runtime_components_table.setSizeAdjustPolicy(QtWidgets.QAbstractScrollArea.SizeAdjustPolicy.AdjustToContents)
        self.runtime_components_table.verticalHeader().setVisible(False)
        self.runtime_components_table.verticalHeader().setDefaultSectionSize(scaled(self._theme, 92, minimum=84))
        runtime_header = self.runtime_components_table.horizontalHeader()
        runtime_header.setMinimumHeight(scaled(self._theme, 36, minimum=34))
        runtime_header.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        runtime_header.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.Stretch)
        runtime_header.setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        runtime_header.setSectionResizeMode(3, QtWidgets.QHeaderView.ResizeMode.Stretch)
        runtime_header.setSectionResizeMode(4, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        table_layout.addWidget(self.runtime_components_table)
        self._populate_runtime_management_placeholders()

    def _runtime_install_log_dir(self) -> Path:
        return Path(self._paths.shared_root) / 'logs' / 'runtime'

    def _set_runtime_install_progress(self, summary: str = '', detail: str = '') -> None:
        if not hasattr(self, 'runtime_install_progress_label'):
            return
        summary_text = str(summary or '').strip()
        detail_text = str(detail or '').strip()
        self.runtime_install_progress_label.setVisible(bool(summary_text))
        self.runtime_install_progress_detail_label.setVisible(bool(detail_text))
        self.runtime_install_progress_label.setText(summary_text)
        self.runtime_install_progress_detail_label.setText(detail_text)

    def _stop_runtime_install_progress_monitor(self, *, clear_ui: bool = False) -> None:
        self._runtime_install_monitor_timer.stop()
        self._runtime_install_diagnostics_path = None
        self._runtime_install_result_path = None
        self._runtime_install_started_at = 0.0
        self._runtime_install_component_label = ''
        self._runtime_install_process = None
        if clear_ui:
            self._set_runtime_install_progress('', '')

    def _runtime_install_stage_text(self, stage: str) -> str:
        normalized = (stage or '').strip().lower().replace('-', '_') or 'download'
        key = f'runtime_install_stage_{normalized}'
        try:
            return self._tr(key)
        except Exception:
            return normalized

    def _render_runtime_install_progress(self, payload: dict[str, object]) -> tuple[str, str]:
        stage = self._runtime_install_stage_text(str(payload.get('current_stage') or payload.get('stage') or 'download'))
        artifact = str(payload.get('current_artifact') or '').strip()
        total = int(payload.get('artifacts_total') or 0)
        downloaded = int(payload.get('artifacts_downloaded') or 0)
        verified = int(payload.get('artifacts_verified') or 0)
        component = self._runtime_install_component_label or self._tr('runtime_component_all')
        summary = self._tr(
            'runtime_install_progress_summary',
            component=component,
            stage=stage,
            downloaded=downloaded,
            total=total,
            verified=verified,
        )
        detail_parts: list[str] = []
        if artifact:
            detail_parts.append(self._tr('runtime_install_progress_current_artifact', name=artifact))
        if self._runtime_install_started_at > 0:
            elapsed = max(time.time() - self._runtime_install_started_at, 0.0)
            detail_parts.append(self._tr('runtime_install_progress_elapsed', elapsed=format_duration(elapsed)))
        return summary, '\n'.join(detail_parts)

    def _verify_runtime_registration_on_disk(
        self,
        result_payload: dict[str, object] | None,
    ) -> bool | None:
        """Verify whether _runtime_components.json on disk reflects the installed payload.

        Returns:
            True  - Confirmed registered on disk matching component, profile, and payload_target.
            False - Registry is readable and confirmed NOT to contain this validated payload.
            None  - Unable to reliably confirm (missing metadata or unreadable registry).
        """
        if not isinstance(result_payload, dict):
            return None
        runtime_root_raw = str(result_payload.get('runtime_root') or '').strip()
        payload_target_raw = str(result_payload.get('payload_target') or '').strip()
        profile_expected = str(result_payload.get('profile') or '').strip().lower()
        component_raw = str(result_payload.get('component') or '').strip().lower()
        if not runtime_root_raw or not payload_target_raw or not component_raw:
            return None
        runtime_root = Path(runtime_root_raw)
        registry_path = runtime_root / '_runtime_components.json'
        if not registry_path.exists():
            return False
        registry = _read_json_file_shared(registry_path)
        if not isinstance(registry, dict):
            return None
        aliases = {'compute-core': 'semantic-core', 'model-stack': 'semantic-core'}
        normalized = aliases.get(component_raw, component_raw)
        expected_components = ['semantic-core', 'vector-store'] if normalized == 'all' else [normalized]
        try:
            expected_target_resolved = Path(payload_target_raw).resolve()
        except OSError:
            return None
        for comp in expected_components:
            entry = registry.get(comp)
            if not isinstance(entry, dict):
                return False
            if entry.get('validated') is not True:
                return False
            if profile_expected and str(entry.get('profile') or '').strip().lower() != profile_expected:
                return False
            raw_path = str(entry.get('path') or '').strip()
            if not raw_path:
                return False
            candidate = Path(raw_path)
            if not candidate.is_absolute():
                candidate = runtime_root / candidate
            try:
                if candidate.resolve() != expected_target_resolved:
                    return False
            except OSError:
                return None
        return True

    def _poll_runtime_install_progress(self) -> None:
        diagnostics_path = self._runtime_install_diagnostics_path
        result_path = self._runtime_install_result_path
        diagnostics: dict[str, object] | None = None
        if diagnostics_path is not None and diagnostics_path.exists():
            try:
                diagnostics = _read_json_file_shared(diagnostics_path)
            except Exception:
                diagnostics = None
        if isinstance(diagnostics, dict):
            summary, detail = self._render_runtime_install_progress(diagnostics)
            self._set_runtime_install_progress(summary, detail)

        result_payload: dict[str, object] | None = None
        if result_path is not None and result_path.exists():
            try:
                result_payload = _read_json_file_shared(result_path)
            except Exception:
                result_payload = None

        status = str((result_payload or {}).get('status') or '').strip().lower()
        if status == 'ok':
            registration_completed = (result_payload or {}).get('registration_completed')
            if registration_completed is not True:
                # Only an explicit boolean registration_completed=True confirms that
                # both driver validation and PowerShell _runtime_components.json
                # registration completed. Missing, False, or non-bool values remain
                # pending until the installer finishes or exits.
                component_label = self._runtime_install_component_label or self._tr('runtime_component_all')
                self._set_runtime_install_progress(
                    self._tr('runtime_install_progress_registering', component=component_label),
                    self._tr('runtime_install_progress_result_path', path=str(result_path)),
                )
                proc = self._runtime_install_process
                if proc is not None:
                    exit_code = proc.poll()
                    if exit_code is not None:
                        verified_on_disk = self._verify_runtime_registration_on_disk(result_payload)
                        diagnostics_hint = str(diagnostics_path or '').strip()
                        if verified_on_disk is True:
                            notice = self._tr('runtime_install_registered_notify_failed', component=component_label)
                            detail = self._tr('runtime_install_progress_result_path', path=str(result_path))
                            self._set_runtime_install_progress(notice, detail)
                            self.statusMessageChanged.emit(notice)
                            self._append_log(notice)
                        elif verified_on_disk is None or exit_code == 2:
                            notice = self._tr('runtime_install_status_unconfirmed', code=exit_code)
                            detail = (
                                f"{notice}\n{self._tr('runtime_install_progress_result_path', path=diagnostics_hint)}"
                                if diagnostics_hint
                                else notice
                            )
                            self._set_runtime_install_progress(notice, detail)
                            self.statusMessageChanged.emit(notice)
                            self._append_log(notice)
                        else:
                            error_message = self._tr('runtime_install_registration_incomplete', code=exit_code)
                            detail = self._tr('runtime_install_progress_failed', error=error_message)
                            if diagnostics_hint:
                                detail = f"{detail}\n{self._tr('runtime_install_progress_result_path', path=diagnostics_hint)}"
                            self._set_runtime_install_progress(
                                self._tr('runtime_install_progress_failed_title', component=component_label),
                                detail,
                            )
                            failure_msg = self._tr('runtime_install_failed_detail', error=error_message)
                            self.statusMessageChanged.emit(failure_msg)
                            self._append_log(failure_msg)
                        self._stop_runtime_install_progress_monitor(clear_ui=False)
                        self._request_runtime_management_refresh()
                return
            self._set_runtime_install_progress(
                self._tr('runtime_install_progress_done', component=self._runtime_install_component_label or self._tr('runtime_component_all')),
                self._tr('runtime_install_progress_result_path', path=str(result_path)),
            )
            self.statusMessageChanged.emit(self._tr('runtime_refresh_done'))
            self._stop_runtime_install_progress_monitor(clear_ui=False)
            self._request_runtime_management_refresh()
            return
        if status == 'error':
            error_message = str((result_payload or {}).get('error_message') or '').strip() or self._tr('runtime_missing_unknown')
            diagnostics_hint = str((result_payload or {}).get('diagnostics_path') or diagnostics_path or '').strip()
            detail = self._tr('runtime_install_progress_failed', error=error_message)
            if diagnostics_hint:
                detail = f"{detail}\n{self._tr('runtime_install_progress_result_path', path=diagnostics_hint)}"
            self._set_runtime_install_progress(
                self._tr('runtime_install_progress_failed_title', component=self._runtime_install_component_label or self._tr('runtime_component_all')),
                detail,
            )
            failure_msg = self._tr('runtime_install_failed_detail', error=error_message)
            self.statusMessageChanged.emit(failure_msg)
            self._append_log(failure_msg)
            self._stop_runtime_install_progress_monitor(clear_ui=False)
            self._request_runtime_management_refresh()
            return

        proc = self._runtime_install_process
        if proc is not None:
            exit_code = proc.poll()
            if exit_code is not None:
                # Installer process exited without writing a valid ok/error result file.
                error_message = self._tr('runtime_install_process_exited_no_result', code=exit_code)
                diagnostics_hint = str(diagnostics_path or '').strip()
                detail = self._tr('runtime_install_progress_failed', error=error_message)
                if diagnostics_hint:
                    detail = f"{detail}\n{self._tr('runtime_install_progress_result_path', path=diagnostics_hint)}"
                self._set_runtime_install_progress(
                    self._tr('runtime_install_progress_failed_title', component=self._runtime_install_component_label or self._tr('runtime_component_all')),
                    detail,
                )
                failure_msg = self._tr('runtime_install_failed_detail', error=error_message)
                self.statusMessageChanged.emit(failure_msg)
                self._append_log(failure_msg)
                self._stop_runtime_install_progress_monitor(clear_ui=False)
                self._request_runtime_management_refresh()
                return

    def _runtime_component_descriptors(self) -> list[dict[str, str]]:
        return [
            {
                'component_id': 'semantic-core',
                'name': self._tr('runtime_component_semantic_core'),
                'description': self._tr('runtime_component_semantic_core_desc'),
            },
            {
                'component_id': 'vector-store',
                'name': self._tr('runtime_component_vector_store'),
                'description': self._tr('runtime_component_vector_store_desc'),
            },
            {
                'component_id': 'gpu-acceleration',
                'name': self._tr('runtime_component_gpu_acceleration'),
                'description': self._tr('runtime_component_gpu_acceleration_desc'),
            },
        ]

    def _runtime_component_state(self, component_id: str, *, force_refresh: bool = False, context: dict[str, object] | None = None) -> dict[str, object]:
        context = dict(context or self._current_runtime_repair_context(force_refresh=force_refresh))
        normalized_component = (component_id or '').strip().lower()
        runtime_probe_deferred = (
            bool(context.get('runtime_complete'))
            and str(context.get('runtime_status') or '').strip().lower() == 'deferred'
        )
        if normalized_component == 'gpu-acceleration':
            gpu_present = bool(context.get('gpu_present'))
            base_state = dict(runtime_component_status('semantic-core'))
            semantic_profile = str(base_state.get('profile') or '').strip().lower()
            actual_profile = str(base_state.get('actual_profile') or '').strip().lower()
            actual_torch_version = str(base_state.get('actual_torch_version') or '').strip()
            actual_torch_cuda_build = str(base_state.get('actual_torch_cuda_build') or '').strip()
            torch_available = bool(context.get('torch_available'))
            cuda_available = bool(context.get('cuda_available'))
            torch_version = str(context.get('torch_version') or actual_torch_version).strip()
            torch_cuda_build = str(context.get('torch_cuda_build') or actual_torch_cuda_build).strip()
            torch_error = str(context.get('torch_error') or '').strip()

            confirmed_cuda_build = bool(torch_cuda_build) or actual_profile == 'cuda' or '+cu' in torch_version.lower()
            confirmed_cpu_build = (
                not confirmed_cuda_build
                and (
                    actual_profile == 'cpu'
                    or '+cpu' in torch_version.lower()
                    or (torch_available and not cuda_available and not runtime_probe_deferred)
                )
            )
            if not gpu_present:
                usage = runtime_component_usage('semantic-core', 'cuda')
                has_cuda_payload = (
                    bool(base_state.get('installed_count'))
                    and (confirmed_cuda_build or (not confirmed_cpu_build and semantic_profile == 'cuda'))
                )
                missing_items = [
                    self._tr('runtime_missing_gpu_no_hardware_installed' if has_cuda_payload else 'runtime_missing_not_needed_gpu')
                ]
                return {
                    'component_id': component_id,
                    'status': 'installed-unverified' if has_cuda_payload else 'not-needed',
                    'ready': False,
                    'missing_items': missing_items,
                    'installed_count': int(base_state.get('installed_count', 0) or 0) if has_cuda_payload else 0,
                    'total_count': int(base_state.get('total_count', 0) or 0) if has_cuda_payload else 0,
                    'cleanup_patterns': tuple(base_state.get('cleanup_patterns') or ()),
                    'disk_usage': usage.get('disk_usage') or '',
                    'download_usage': usage.get('download_usage') or '',
                    'install_state': 'installed' if has_cuda_payload else 'not-needed',
                    'probe_state': 'not-needed',
                    'execution_state': 'not-needed',
                    'execution_verified': False,
                    'profile': actual_profile or semantic_profile,
                }
            install_state = str(base_state.get('status') or 'missing').strip().lower() or 'missing'
            # Never trust a stale "cuda" registry profile when actual on-disk or live probe
            # evidence confirms a CPU-only PyTorch build. When probe is deferred and the
            # actual build is not yet known, allow the pending-verification state instead of
            # misclassifying it as CPU.
            if confirmed_cuda_build:
                build_matches_cuda = True
            elif confirmed_cpu_build:
                build_matches_cuda = False
            else:
                build_matches_cuda = semantic_profile == 'cuda' and (cuda_available or runtime_probe_deferred or not torch_available)
            install_ok = bool(base_state.get('ready')) and build_matches_cuda
            missing_items = [str(item).strip() for item in list(base_state.get('missing_items') or []) if str(item).strip()]
            if bool(base_state.get('ready')) and not install_ok:
                if confirmed_cpu_build and semantic_profile == 'cuda':
                    missing_items.append(
                        self._tr('runtime_missing_gpu_registry_mismatch_cpu', version=torch_version or 'CPU')
                    )
                else:
                    missing_items.append(self._tr('runtime_missing_gpu_semantic_profile_cpu'))
            probe_state_raw = str(context.get('gpu_probe_state') or 'not-run').strip().lower() or 'not-run'
            probe_verified = bool(context.get('gpu_probe_verified'))
            probe_state = 'ready' if probe_verified else probe_state_raw
            probe_reason = str(context.get('gpu_probe_reason') or '').strip()
            probe_error = str(context.get('gpu_probe_error_message') or '').strip()
            if install_ok and not probe_verified:
                if probe_state_raw in {'failed', 'blocked'}:
                    detail = probe_error or probe_reason or torch_error or self._tr('runtime_missing_unknown')
                    missing_items.append(self._tr('runtime_missing_gpu_probe_failed', detail=detail))
                elif confirmed_cuda_build and torch_available and not cuda_available:
                    detail = probe_error or torch_error or probe_reason or 'torch.cuda.is_available() == False'
                    missing_items.append(
                        self._tr(
                            'runtime_missing_gpu_cuda_device_unavailable',
                            version=torch_version or f'CUDA {torch_cuda_build}',
                            detail=detail,
                        )
                    )
                elif probe_state_raw in {'not-run', 'stale'}:
                    missing_items.append(self._tr('runtime_missing_gpu_probe_unverified'))
            execution_state_raw = str(context.get('gpu_execution_state') or 'not-run').strip().lower() or 'not-run'
            execution_verified = bool(context.get('gpu_execution_verified'))
            # Keep the raw execution_state (e.g. 'verified') for diagnostics/tests.
            # Overall readiness is derived from execution_verified + install/probe gates.
            execution_state = execution_state_raw
            execution_reason = str(context.get('gpu_execution_reason') or '').strip()
            execution_error = str(context.get('gpu_execution_error_message') or '').strip()
            if install_ok and probe_verified and not execution_verified:
                if execution_state_raw in {'not-run', 'stale'}:
                    missing_items.append(self._tr('runtime_missing_gpu_execution_unverified'))
                elif execution_state_raw in {'failed', 'blocked'}:
                    reason = execution_error or execution_reason or self._tr('runtime_missing_unknown')
                    missing_items.append(self._tr('runtime_missing_gpu_execution_failed', detail=reason))
            state = dict(base_state)
            state['component_id'] = component_id
            state['missing_items'] = list(dict.fromkeys(item for item in missing_items if item))
            state['install_state'] = install_state
            state['probe_state'] = probe_state
            state['probe_verified'] = probe_verified
            state['probe_reason'] = probe_reason
            state['probe_error'] = probe_error
            state['execution_state'] = execution_state
            state['execution_verified'] = execution_verified
            state['execution_reason'] = execution_reason
            state['execution_error'] = execution_error
            state['profile'] = actual_profile or semantic_profile
            state['ready'] = install_ok and probe_verified and execution_verified
            if install_state == 'pending':
                state['status'] = 'pending'
            elif state['ready']:
                state['status'] = 'ready'
            elif install_ok and runtime_probe_deferred:
                state['status'] = 'installed-unverified'
            else:
                state['status'] = 'missing' if int(base_state.get('installed_count', 0) or 0) <= 0 else 'incomplete'
            usage = runtime_component_usage('semantic-core', 'cuda')
            state['disk_usage'] = usage.get('disk_usage', '')
            state['download_usage'] = usage.get('download_usage', '')
            return state

        state = dict(runtime_component_status(component_id))
        pending_status = str(state.get('status') or '').strip().lower() == 'pending'
        extra_failures: list[str] = []
        base_ready = bool(state.get('ready'))
        compatibility_issues = [
            str(item).strip()
            for item in list(state.get('compatibility_issues') or [])
            if str(item).strip()
        ]
        extra_failures.extend(compatibility_issues)
        deferred_semantic_probe = (
            normalized_component == 'semantic-core'
            and runtime_probe_deferred
            and base_ready
            and not compatibility_issues
        )
        if normalized_component == 'semantic-core' and not pending_status and not deferred_semantic_probe:
            if 'torch_available' in context and not bool(context.get('torch_available')):
                detail = str(context.get('torch_error') or self._tr('runtime_missing_unknown')).strip()
                extra_failures.append(f"torch（{detail}）")
            if 'sentence_transformers_available' in context and not bool(context.get('sentence_transformers_available')):
                detail = str(context.get('sentence_transformers_error') or self._tr('runtime_missing_unknown')).strip()
                extra_failures.append(f"sentence-transformers（{detail}）")
        missing_items = [str(item).strip() for item in list(state.get('missing_items') or []) if str(item).strip()]
        for item in extra_failures:
            if item not in missing_items:
                missing_items.append(item)
        state['missing_items'] = missing_items
        state['ready'] = bool(state.get('ready')) and not extra_failures
        if pending_status:
            state['ready'] = False
            state['status'] = 'pending'
        elif deferred_semantic_probe:
            state['ready'] = False
            state['status'] = 'installed-unverified'
            state['missing_items'] = [self._tr('runtime_missing_probe_deferred')]
        elif state['ready']:
            state['status'] = 'ready'
        elif missing_items:
            state['status'] = 'missing' if int(state.get('installed_count', 0) or 0) <= 0 else 'incomplete'
        usage = runtime_component_usage(component_id, str(context.get('recommended_profile') or 'cpu'))
        state['disk_usage'] = usage.get('disk_usage', '')
        state['download_usage'] = '约 12 MB' if compatibility_issues and base_ready else usage.get('download_usage', '')
        return state

    def _runtime_component_install_target(self, component_id: str, *, context: dict[str, object] | None = None) -> tuple[str, str]:
        context = dict(context or self._current_runtime_repair_context(force_refresh=False))
        normalized = (component_id or 'all').strip().lower() or 'all'
        recommended = str(context.get('recommended_profile') or 'cpu').strip().lower() or 'cpu'
        if normalized == 'gpu-acceleration':
            return 'semantic-core', 'cuda'
        if normalized == 'semantic-core':
            return 'semantic-core', 'cpu'
        if normalized == 'vector-store':
            return 'vector-store', 'cpu'
        if normalized == 'all':
            return 'all', recommended
        return 'semantic-core', 'cpu'

    def _runtime_status_text(self, status: str) -> str:
        normalized = ((status or 'missing').strip().lower() or 'missing').replace('-', '_')
        return self._tr(f'runtime_status_{normalized}')

    def _runtime_missing_text(self, state: dict[str, object]) -> str:
        normalized_status = str(state.get('status') or '').strip().lower()
        if normalized_status == 'not-needed':
            return self._tr('runtime_missing_not_needed_gpu')
        if normalized_status == 'pending':
            return self._tr('runtime_missing_pending')
        if normalized_status == 'installed-unverified':
            return self._tr('runtime_missing_probe_deferred')
        items = [str(item).strip() for item in list(state.get('missing_items') or []) if str(item).strip()]
        if not items:
            return self._tr('runtime_missing_none')
        return ', '.join(items)

    def _build_runtime_component_actions_widget(self, descriptor: dict[str, str], state: dict[str, object], parent: QtWidgets.QWidget) -> QtWidgets.QWidget:
        container = QtWidgets.QWidget(parent)
        container.setMinimumHeight(scaled(self._theme, 74, minimum=68))
        action_layout = QtWidgets.QGridLayout(container)
        action_layout.setContentsMargins(0, 2, 0, 2)
        action_layout.setHorizontalSpacing(8)
        action_layout.setVerticalSpacing(8)
        component_id = descriptor['component_id']
        busy = self._runtime_refresh_worker is not None or self._runtime_verify_worker is not None

        repair_button = QtWidgets.QPushButton(self._tr('runtime_row_repair'), container)
        self._set_button_variant(repair_button, 'secondary')
        repair_button.setMinimumHeight(scaled(self._theme, 30, minimum=28))
        repair_button.clicked.connect(lambda _checked=False, c=component_id: self._open_runtime_component_repair(c))
        repair_button.setEnabled(not busy)
        action_layout.addWidget(repair_button, 0, 0)

        clear_button = QtWidgets.QPushButton(self._tr('runtime_row_clear'), container)
        self._set_button_variant(clear_button, 'danger')
        clear_button.setMinimumHeight(scaled(self._theme, 30, minimum=28))
        clear_button.clicked.connect(lambda _checked=False, c=component_id: self._clear_runtime_component(c))
        clear_button.setEnabled(not busy)
        action_layout.addWidget(clear_button, 0, 1)
        if component_id == 'gpu-acceleration':
            clear_button.setEnabled((not busy) and int(state.get('installed_count', 0) or 0) > 0)
            verify_button = QtWidgets.QPushButton(self._tr('runtime_row_verify'), container)
            self._set_button_variant(verify_button, 'secondary')
            verify_button.setMinimumHeight(scaled(self._theme, 30, minimum=28))
            verify_button.clicked.connect(self._request_runtime_gpu_verification)
            verify_button.setEnabled(not busy)
            action_layout.addWidget(verify_button, 1, 0, 1, 2)
        else:
            refresh_button = QtWidgets.QPushButton(self._tr('runtime_row_refresh'), container)
            self._set_button_variant(refresh_button, 'secondary')
            refresh_button.setMinimumHeight(scaled(self._theme, 30, minimum=28))
            refresh_button.clicked.connect(self._request_runtime_management_refresh)
            refresh_button.setEnabled(not busy)
            action_layout.addWidget(refresh_button, 1, 0, 1, 2)
        self._size_row_actions(container)
        return container

    def _fit_table_to_contents(self, table: QtWidgets.QTableWidget, *, minimum_height: int = 180, extra_padding: int = 8) -> None:
        header_height = table.horizontalHeader().height() if table.horizontalHeader() is not None else 0
        body_height = sum(table.rowHeight(row) for row in range(table.rowCount()))
        frame_height = table.frameWidth() * 2
        scroll_height = table.horizontalScrollBar().sizeHint().height() if table.horizontalScrollBar().isVisible() else 0
        target_height = max(minimum_height, header_height + body_height + frame_height + scroll_height + extra_padding)
        table.setFixedHeight(target_height)


    def _request_runtime_management_refresh(self, _checked: bool = False) -> None:
        if self._runtime_refresh_worker is not None or self._runtime_verify_worker is not None:
            return
        runtime_state = inspect_runtime_environment()
        pending_components = list(runtime_state.get('runtime_pending_components') or [])
        if pending_components:
            self._refresh_runtime_management_ui(force_refresh=False)
            self.statusMessageChanged.emit(self._tr('runtime_refresh_pending', components=', '.join(pending_components)))
            return
        if hasattr(self, 'runtime_refresh_button'):
            self.runtime_refresh_button.setEnabled(False)
        if hasattr(self, 'runtime_status_summary_label'):
            self.runtime_status_summary_label.setText(self._tr('runtime_refresh_running'))
        self.statusMessageChanged.emit(self._tr('runtime_refresh_running'))
        worker = RuntimeProbeWorker(
            probe_kind='refresh',
            data_root=str(self._paths.global_root),
        )
        self._runtime_refresh_worker = worker
        worker.succeeded.connect(self._handle_runtime_management_refresh_success)
        worker.failed.connect(self._handle_runtime_management_refresh_failure)
        worker.finished.connect(self._on_runtime_management_refresh_finished)
        worker.start()

    def _handle_runtime_management_refresh_success(self, payload: object) -> None:
        payload_dict = dict(payload or {}) if isinstance(payload, dict) else {}
        self._acceleration_payload = payload_dict or None
        context = self._current_runtime_repair_context(force_refresh=False)
        self._refresh_runtime_management_ui(force_refresh=False, context=context)
        if payload_dict:
            self._refresh_device_options(payload_dict)
        self.statusMessageChanged.emit(self._tr('runtime_refresh_done'))

    def _handle_runtime_management_refresh_failure(self, message: str, _traceback_text: str) -> None:
        text_value = str(message or '').strip() or self._tr('runtime_missing_unknown')
        self.statusMessageChanged.emit(self._tr('runtime_refresh_failed', error=text_value))
        self._append_log(self._tr('runtime_refresh_failed', error=text_value))

    def _on_runtime_management_refresh_finished(self) -> None:
        self._runtime_refresh_worker = None
        if hasattr(self, 'runtime_refresh_button'):
            self.runtime_refresh_button.setEnabled(True)
        self._refresh_runtime_management_ui(force_refresh=False)

    def _request_runtime_gpu_verification(self, _checked: bool = False) -> None:
        if self._runtime_refresh_worker is not None or self._runtime_verify_worker is not None:
            return
        context = self._current_runtime_repair_context(force_refresh=False)
        if not bool(context.get('gpu_present')):
            message = self._tr('runtime_verify_not_available_no_gpu')
            QtWidgets.QMessageBox.information(self, self._tr('runtime_component_gpu_acceleration'), message)
            self.statusMessageChanged.emit(message)
            return
        runtime_state = inspect_runtime_environment()
        pending_components = list(runtime_state.get('runtime_pending_components') or [])
        if pending_components:
            self._refresh_runtime_management_ui(force_refresh=False)
            self.statusMessageChanged.emit(self._tr('runtime_refresh_pending', components=', '.join(pending_components)))
            return
        if hasattr(self, 'runtime_refresh_button'):
            self.runtime_refresh_button.setEnabled(False)
        if hasattr(self, 'runtime_status_summary_label'):
            self.runtime_status_summary_label.setText(self._tr('runtime_verify_running'))
        self.statusMessageChanged.emit(self._tr('runtime_verify_running'))
        worker = RuntimeProbeWorker(
            probe_kind='verify',
            data_root=str(self._paths.global_root),
        )
        self._runtime_verify_worker = worker
        worker.succeeded.connect(self._handle_runtime_gpu_verification_success)
        worker.failed.connect(self._handle_runtime_gpu_verification_failure)
        worker.finished.connect(self._on_runtime_gpu_verification_finished)
        worker.start()

    def _handle_runtime_gpu_verification_success(self, payload: object) -> None:
        payload_dict = dict(payload or {}) if isinstance(payload, dict) else {}
        self._acceleration_payload = payload_dict or None
        context = self._current_runtime_repair_context(force_refresh=False)
        self._refresh_runtime_management_ui(force_refresh=False, context=context)
        if payload_dict:
            self._refresh_device_options(payload_dict)
        if bool(payload_dict.get('gpu_execution_verified')):
            self.statusMessageChanged.emit(self._tr('runtime_verify_done'))
        else:
            detail = str(payload_dict.get('gpu_execution_error_message') or payload_dict.get('gpu_execution_reason') or self._tr('runtime_missing_unknown')).strip()
            self.statusMessageChanged.emit(self._tr('runtime_verify_failed', error=detail))

    def _handle_runtime_gpu_verification_failure(self, message: str, _traceback_text: str) -> None:
        text_value = str(message or '').strip() or self._tr('runtime_missing_unknown')
        self.statusMessageChanged.emit(self._tr('runtime_verify_failed', error=text_value))
        self._append_log(self._tr('runtime_verify_failed', error=text_value))

    def _on_runtime_gpu_verification_finished(self) -> None:
        self._runtime_verify_worker = None
        if hasattr(self, 'runtime_refresh_button'):
            self.runtime_refresh_button.setEnabled(True)
        self._refresh_runtime_management_ui(force_refresh=False)

    def _populate_runtime_component_table(self, *, force_refresh: bool = False, context: dict[str, object] | None = None) -> None:
        if not hasattr(self, 'runtime_components_table'):
            return
        table = self.runtime_components_table
        table.setRowCount(0)
        for row, descriptor in enumerate(self._runtime_component_descriptors()):
            state = self._runtime_component_state(descriptor['component_id'], force_refresh=force_refresh, context=context)
            table.insertRow(row)
            name_item = QtWidgets.QTableWidgetItem(descriptor['name'])
            name_item.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsSelectable)
            table.setItem(row, 0, name_item)
            role_item = QtWidgets.QTableWidgetItem(descriptor['description'])
            role_item.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsSelectable)
            table.setItem(row, 1, role_item)
            status_item = QtWidgets.QTableWidgetItem(self._runtime_status_text(str(state.get('status', 'missing'))))
            status_item.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsSelectable)
            table.setItem(row, 2, status_item)
            missing_item = QtWidgets.QTableWidgetItem(self._runtime_missing_text(state))
            missing_item.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsSelectable)
            table.setItem(row, 3, missing_item)
            table.setCellWidget(row, 4, self._build_runtime_component_actions_widget(descriptor, state, table))
        table.resizeRowsToContents()
        minimum_height = scaled(self._theme, 220, minimum=200)
        extra_padding = scaled(self._theme, 12, minimum=10)
        self._fit_table_to_contents(table, minimum_height=minimum_height, extra_padding=extra_padding)
        QtCore.QTimer.singleShot(0, lambda table=table, minimum_height=minimum_height, extra_padding=extra_padding: self._fit_table_to_contents(table, minimum_height=minimum_height, extra_padding=extra_padding))

    def _populate_runtime_management_placeholders(self) -> None:
        if hasattr(self, 'runtime_chip'):
            self.runtime_chip.setText(self._tr('runtime_chip_missing'))
            self._set_chip_style(self.runtime_chip, warn=True)
        if hasattr(self, 'runtime_status_summary_label'):
            self.runtime_status_summary_label.setText(self._tr('runtime_page_summary_missing'))
        if hasattr(self, 'runtime_install_target_label'):
            self.runtime_install_target_label.setText(
                self._tr('runtime_install_target_label', path=str(self._active_runtime_target_dir()))
            )
        if not hasattr(self, 'runtime_components_table'):
            return
        table = self.runtime_components_table
        table.setRowCount(0)
        for row, descriptor in enumerate(self._runtime_component_descriptors()):
            placeholder_state = {
                'component_id': descriptor['component_id'],
                'status': 'missing',
                'ready': False,
                'missing_items': [self._tr('runtime_missing_unknown')],
                'installed_count': 0,
                'total_count': 0,
            }
            table.insertRow(row)
            name_item = QtWidgets.QTableWidgetItem(descriptor['name'])
            name_item.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsSelectable)
            table.setItem(row, 0, name_item)
            role_item = QtWidgets.QTableWidgetItem(descriptor['description'])
            role_item.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsSelectable)
            table.setItem(row, 1, role_item)
            status_item = QtWidgets.QTableWidgetItem(self._runtime_status_text('missing'))
            status_item.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsSelectable)
            table.setItem(row, 2, status_item)
            missing_item = QtWidgets.QTableWidgetItem(self._tr('runtime_missing_unknown'))
            missing_item.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsSelectable)
            table.setItem(row, 3, missing_item)
            table.setCellWidget(row, 4, self._build_runtime_component_actions_widget(descriptor, placeholder_state, table))
        table.resizeRowsToContents()
        minimum_height = scaled(self._theme, 220, minimum=200)
        extra_padding = scaled(self._theme, 12, minimum=10)
        self._fit_table_to_contents(table, minimum_height=minimum_height, extra_padding=extra_padding)

    def _refresh_runtime_management_ui(self, *, force_refresh: bool = False, context: dict[str, object] | None = None) -> None:
        context = dict(context or self._current_runtime_repair_context(force_refresh=force_refresh))
        semantic_state = self._runtime_component_state('semantic-core', force_refresh=force_refresh, context=context)
        vector_state = self._runtime_component_state('vector-store', force_refresh=force_refresh, context=context)
        gpu_state = self._runtime_component_state('gpu-acceleration', force_refresh=force_refresh, context=context)
        overall_ready = bool(semantic_state.get('ready')) and bool(vector_state.get('ready'))
        core_installation_complete = all(
            str(state.get('status') or '').strip().lower() in {'ready', 'installed-unverified'}
            for state in (semantic_state, vector_state)
        )
        verification_deferred = core_installation_complete and any(
            str(state.get('status') or '').strip().lower() == 'installed-unverified'
            for state in (semantic_state, vector_state)
        )
        gpu_present = bool(context.get('gpu_present'))
        full_ready = overall_ready and gpu_present and bool(gpu_state.get('ready'))
        runtime_dir = str(context.get('runtime_dir') or '')
        missing_summary = ', '.join(list(dict.fromkeys([
            *[str(item).strip() for item in list(semantic_state.get('missing_items') or []) if str(item).strip()],
            *[str(item).strip() for item in list(vector_state.get('missing_items') or []) if str(item).strip()],
        ]))[:6])
        if hasattr(self, 'runtime_chip'):
            if overall_ready and not gpu_present:
                self.runtime_chip.setText(self._tr('runtime_chip_cpu_ready'))
                self._set_chip_style(self.runtime_chip, ok=True)
            elif full_ready:
                self.runtime_chip.setText(self._tr('runtime_chip_ready'))
                self._set_chip_style(self.runtime_chip, ok=True)
            elif overall_ready:
                self.runtime_chip.setText(self._tr('runtime_chip_cpu_ready'))
                self._set_chip_style(self.runtime_chip, ok=True)
            elif verification_deferred:
                self.runtime_chip.setText(self._tr('runtime_chip_installed_unverified'))
                self._set_chip_style(self.runtime_chip, warn=True)
            elif context.get('runtime_exists'):
                self.runtime_chip.setText(self._tr('runtime_chip_incomplete'))
                self._set_chip_style(self.runtime_chip, warn=True)
            else:
                self.runtime_chip.setText(self._tr('runtime_chip_missing'))
                self._set_chip_style(self.runtime_chip, warn=True)
        if hasattr(self, 'runtime_status_summary_label'):
            if overall_ready and not gpu_present:
                summary = self._tr('runtime_page_summary_ready_cpu')
            elif full_ready:
                summary = self._tr('runtime_page_summary_ready')
            elif overall_ready:
                summary = f"{self._tr('runtime_page_summary_ready_cpu')}\n{self._tr('runtime_page_summary_gpu_pending', detail=self._runtime_missing_text(gpu_state))}"
            elif verification_deferred:
                summary = self._tr('runtime_page_summary_installed_unverified')
            elif context.get('runtime_exists'):
                summary = self._tr('runtime_page_summary_incomplete', items=missing_summary or self._tr('runtime_missing_unknown'))
            else:
                summary = self._tr('runtime_page_summary_missing')
            pending_components = list(context.get('runtime_pending_components') or [])
            if pending_components and not overall_ready:
                summary = self._tr('runtime_page_summary_pending_only', components=', '.join(pending_components))
            elif pending_components:
                summary = f"{summary}\n{self._tr('runtime_page_summary_pending', components=', '.join(pending_components))}"
            if (
                (not pending_components)
                and not verification_deferred
                and context.get('sentence_transformers_error')
                and not bool(semantic_state.get('ready'))
            ):
                summary = f"{summary}\n{self._tr('runtime_page_summary_extra_failure', detail=str(context.get('sentence_transformers_error') or ''))}"
            if self.runtime_combo.currentText() == 'onnx' and self.model_edit.text().strip().lower() in ('', 'baai/bge-m3'):
                from ..onnx_encoder import tokenizer_root, complete
                en = self._language_code.startswith('en')
                checks = [('Index' if en else '索引与存储', vector_state.get('ready')),
                          ('Tokenizer' if en else '分词组件', tokenizer_root(self._active_runtime_target_dir())),
                          ('Model' if en else '向量模型', complete(self._onnx_selection()))]
                ok = all(value for _, value in checks)
                gpu = self._dml_ready()
                summary = 'ONNX · ' + '   '.join(('✓ ' if value else '○ ') + name for name, value in checks)
                summary += '   DirectML ' + ('✓' if gpu else ('(optional)' if en else '（可选，尚未验证）'))
                summary += ('\nSettings → Index & Performance for CPU or GPU setup. Torch and CUDA are optional.' if en else
                            '\n在「配置 → 索引与性能」准备 CPU 或验证显卡加速。默认 ONNX 模型无需安装 Torch 和 CUDA。')
                self.runtime_chip.setText(('ONNX ✓' if ok else 'ONNX …') + (' · GPU ✓' if gpu else ''))
                self._set_chip_style(self.runtime_chip, ok=ok, warn=not ok)
            self.runtime_chip.setToolTip(summary)
            self.runtime_status_summary_label.setText(summary)
        if hasattr(self, 'runtime_root_label'):
            self.runtime_root_label.setText(self._tr('runtime_active_root_label', path=runtime_dir or self._tr('none_value')))
        if hasattr(self, 'runtime_install_target_label'):
            install_target = str(context.get('preferred_runtime_dir') or context.get('install_target_dir') or runtime_dir or '')
            self.runtime_install_target_label.setText(self._tr('runtime_install_target_label', path=install_target or self._tr('none_value')))
        self._populate_runtime_component_table(force_refresh=force_refresh, context=context)

    def focus_runtime_management(self) -> None:
        if self._recovery_mode:
            return
        if hasattr(self, 'sub_tabs') and hasattr(self, 'runtime_page'):
            self.sub_tabs.setCurrentWidget(self.runtime_page)
            if hasattr(self, 'runtime_components_table'):
                self.runtime_components_table.setFocus()

    def _open_runtime_directory(self) -> None:
        context = self._current_runtime_repair_context(force_refresh=False)
        runtime_dir = Path(str(context.get('runtime_dir') or '')).expanduser()
        runtime_dir.mkdir(parents=True, exist_ok=True)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(runtime_dir)))

    def _ask_runtime_repair_mode(self, component_name: str, download_usage: str) -> str | None:
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle(self._tr('runtime_repair_choice_title'))
        box.setText(self._tr('runtime_repair_choice_body', component=component_name, size=download_usage or self._tr('runtime_missing_unknown')))
        box.setIcon(QtWidgets.QMessageBox.Icon.Question)
        auto_button = box.addButton(self._tr('runtime_repair_choice_auto'), QtWidgets.QMessageBox.ButtonRole.AcceptRole)
        manual_button = box.addButton(self._tr('runtime_repair_choice_manual'), QtWidgets.QMessageBox.ButtonRole.ActionRole)
        box.addButton(self._tr('cancel'), QtWidgets.QMessageBox.ButtonRole.RejectRole)
        box.exec()
        clicked = box.clickedButton()
        if clicked is auto_button:
            return 'auto'
        if clicked is manual_button:
            return 'manual'
        return None

    def _ask_runtime_source(self) -> str | None:
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle(self._tr('runtime_source_choice_title'))
        box.setText(self._tr('runtime_source_choice_body'))
        box.setIcon(QtWidgets.QMessageBox.Icon.Question)
        official_button = box.addButton(self._tr('runtime_source_official'), QtWidgets.QMessageBox.ButtonRole.AcceptRole)
        mirror_button = box.addButton(self._tr('runtime_source_mirror'), QtWidgets.QMessageBox.ButtonRole.ActionRole)
        box.addButton(self._tr('cancel'), QtWidgets.QMessageBox.ButtonRole.RejectRole)
        box.exec()
        clicked = box.clickedButton()
        if clicked is official_button:
            return 'official'
        if clicked is mirror_button:
            return 'mirror'
        return None

    def _runtime_component_display(self, component_id: str) -> tuple[str, str]:
        if component_id == 'semantic-core':
            return self._tr('runtime_component_semantic_core'), self._tr('runtime_component_semantic_core_desc')
        if component_id == 'vector-store':
            return self._tr('runtime_component_vector_store'), self._tr('runtime_component_vector_store_desc')
        if component_id == 'gpu-acceleration':
            return self._tr('runtime_component_gpu_acceleration'), self._tr('runtime_component_gpu_acceleration_desc')
        if component_id == 'all':
            return self._tr('runtime_component_all'), self._tr('runtime_component_all_desc')
        return self._tr('runtime_component_semantic_core'), self._tr('runtime_component_semantic_core_desc')

    def _runtime_manual_context(self, component_id: str) -> dict[str, object]:
        context = self._current_runtime_repair_context(force_refresh=True)
        component_name, component_description = self._runtime_component_display(component_id)
        install_component, profile = self._runtime_component_install_target(component_id, context=context)
        usage = {
            'disk_usage': str(context.get('disk_usage') or ''),
            'download_usage': str(context.get('download_usage') or ''),
        } if component_id == 'all' else runtime_component_usage(install_component, profile)
        sources = runtime_install_sources()
        runtime_dir = Path(str(context.get('preferred_runtime_dir') or context.get('install_target_dir') or context.get('runtime_dir') or '')).expanduser()
        runtime_dir.mkdir(parents=True, exist_ok=True)
        official_command = build_runtime_install_command(
            profile,
            source='official',
            component=install_component if component_id != 'all' else 'all',
            runtime_root=runtime_dir,
        )
        mirror_command = build_runtime_install_command(
            profile,
            source='mirror',
            component=install_component if component_id != 'all' else 'all',
            runtime_root=runtime_dir,
        )
        plain_text = self._tr(
            'runtime_manual_plain_text',
            component=component_name,
            description=component_description,
            runtime_dir=str(runtime_dir),
            official_url=sources['official'],
            official_command=official_command,
            mirror_url=sources['mirror'],
            mirror_command=mirror_command,
            disk_usage=usage.get('disk_usage') or self._tr('runtime_missing_unknown'),
            download_usage=usage.get('download_usage') or self._tr('runtime_missing_unknown'),
        )
        return {
            'component_name': component_name,
            'component_description': component_description,
            'runtime_dir': str(runtime_dir),
            'official_url': sources['official'],
            'official_install_command': official_command,
            'mirror_url': sources['mirror'],
            'mirror_install_command': mirror_command,
            'disk_usage': usage.get('disk_usage') or self._tr('runtime_missing_unknown'),
            'download_usage': usage.get('download_usage') or self._tr('runtime_missing_unknown'),
            'plain_text': plain_text,
        }

    def _runtime_repair_in_progress(self) -> bool:
        return (
            self._runtime_repair_prepare_worker is not None
            or self._runtime_install_monitor_timer.isActive()
        )

    def _open_runtime_component_repair(self, component_id: str) -> None:
        if self._runtime_repair_in_progress():
            return
        component_name, _component_description = self._runtime_component_display(component_id)
        preparing_text = self._tr('runtime_repair_preparing', component=component_name)
        self.statusMessageChanged.emit(preparing_text)
        self._set_runtime_install_progress(preparing_text, '')

        # Reuse an in-memory acceleration snapshot only if it is a completed probe
        # (not a deferred safe_mode startup placeholder).
        has_fresh_probe = (
            isinstance(self._acceleration_payload, dict)
            and bool(self._acceleration_payload)
            and not bool(self._acceleration_payload.get('safe_mode'))
            and str(self._acceleration_payload.get('runtime_status') or '').strip().lower() != 'deferred'
        )
        if has_fresh_probe:
            context = self._current_runtime_repair_context(force_refresh=False)
            self._continue_runtime_component_repair(component_id, context=context)
            return

        # Otherwise run the probe asynchronously in an isolated subprocess worker.
        self._runtime_repair_prepare_token += 1
        token = self._runtime_repair_prepare_token
        self._runtime_repair_pending_component = component_id
        if hasattr(self, 'runtime_refresh_button'):
            self.runtime_refresh_button.setEnabled(False)
        worker = RuntimeProbeWorker(
            probe_kind='refresh',
            data_root=str(self._paths.global_root),
        )
        self._runtime_repair_prepare_worker = worker
        worker.succeeded.connect(lambda payload, tok=token, cid=component_id: self._handle_runtime_repair_prepare_success(tok, cid, payload))
        worker.failed.connect(lambda message, tb, tok=token: self._handle_runtime_repair_prepare_failure(tok, message, tb))
        worker.cancelled.connect(lambda tok=token: self._handle_runtime_repair_prepare_cancelled(tok))
        worker.finished.connect(lambda tok=token: self._on_runtime_repair_prepare_finished(tok))
        worker.start()

    def _handle_runtime_repair_prepare_success(self, token: int, component_id: str, payload: object) -> None:
        if getattr(self, '_closing', False) or token != self._runtime_repair_prepare_token:
            return
        self._runtime_repair_prepare_worker = None
        self._runtime_repair_pending_component = ''
        if hasattr(self, 'runtime_refresh_button'):
            self.runtime_refresh_button.setEnabled(True)
        payload_dict = dict(payload or {}) if isinstance(payload, dict) else {}
        if payload_dict:
            self._acceleration_payload = payload_dict
            self._refresh_device_options(payload_dict)
        context = self._current_runtime_repair_context(force_refresh=False)
        self._refresh_runtime_management_ui(force_refresh=False, context=context)
        self._continue_runtime_component_repair(component_id, context=context)

    def _handle_runtime_repair_prepare_failure(self, token: int, message: str, _traceback_text: str) -> None:
        if getattr(self, '_closing', False) or token != self._runtime_repair_prepare_token:
            return
        self._runtime_repair_prepare_worker = None
        self._runtime_repair_pending_component = ''
        if hasattr(self, 'runtime_refresh_button'):
            self.runtime_refresh_button.setEnabled(True)
        text_value = str(message or '').strip() or self._tr('runtime_missing_unknown')
        self._set_runtime_install_progress('', '')
        self.statusMessageChanged.emit(self._tr('runtime_refresh_failed', error=text_value))
        self._append_log(self._tr('runtime_refresh_failed', error=text_value))

    def _handle_runtime_repair_prepare_cancelled(self, token: int) -> None:
        if getattr(self, '_closing', False) or token != self._runtime_repair_prepare_token:
            return
        self._runtime_repair_prepare_worker = None
        self._runtime_repair_pending_component = ''
        if hasattr(self, 'runtime_refresh_button'):
            self.runtime_refresh_button.setEnabled(True)
        self._set_runtime_install_progress('', '')

    def _on_runtime_repair_prepare_finished(self, token: int) -> None:
        if getattr(self, '_closing', False) or token != self._runtime_repair_prepare_token:
            return
        self._runtime_repair_prepare_worker = None
        self._runtime_repair_pending_component = ''
        if hasattr(self, 'runtime_refresh_button'):
            self.runtime_refresh_button.setEnabled(True)

    def _continue_runtime_component_repair(self, component_id: str, *, context: dict[str, object]) -> None:
        component_name, _component_description = self._runtime_component_display(component_id)
        if component_id == 'all':
            semantic_state = self._runtime_component_state('semantic-core', force_refresh=False, context=context)
            vector_state = self._runtime_component_state('vector-store', force_refresh=False, context=context)
            needs_repair = not (bool(semantic_state.get('ready')) and bool(vector_state.get('ready')))
            download_usage = str(context.get('download_usage') or self._tr('runtime_missing_unknown'))
            disk = context.get('disk_usage') or self._tr('runtime_missing_unknown')
        else:
            state = self._runtime_component_state(component_id, force_refresh=False, context=context)
            needs_repair = not bool(state.get('ready'))
            download_usage = str(state.get('download_usage') or self._tr('runtime_missing_unknown'))
            disk = state.get('disk_usage') or self._tr('runtime_missing_unknown')
        if not needs_repair:
            self._set_runtime_install_progress('', '')
            QtWidgets.QMessageBox.information(self, self._tr('runtime_repair_not_needed_title'), self._tr('runtime_repair_not_needed_body', component=component_name))
            return
        label = 'Disk' if self._language_code.startswith('en') else '预计磁盘占用'
        mode = self._ask_runtime_repair_mode(component_name, f'{download_usage}\n{label} · {disk}')
        if mode == 'manual':
            self._set_runtime_install_progress('', '')
            self._show_runtime_repair_manual(component=component_id, context=context)
            return
        if mode != 'auto':
            self._set_runtime_install_progress('', '')
            return
        source = self._ask_runtime_source()
        if not source:
            self._set_runtime_install_progress('', '')
            return
        self._run_runtime_auto_repair(source=source, component=component_id, context=context)

    def _clear_runtime_component(self, component_id: str) -> None:
        component_name, _component_description = self._runtime_component_display(component_id)
        context = self._current_runtime_repair_context(force_refresh=True)
        runtime_dir = Path(str(context.get('runtime_dir') or '')).expanduser()
        lookup_state = self._runtime_component_state(component_id, force_refresh=False, context=context)
        if component_id == 'gpu-acceleration' and not bool(context.get('gpu_present')) and int(lookup_state.get('installed_count', 0) or 0) <= 0:
            QtWidgets.QMessageBox.information(self, self._tr('runtime_clear_title'), self._tr('runtime_clear_gpu_hint'))
            return
        if not runtime_dir.exists():
            QtWidgets.QMessageBox.information(self, self._tr('runtime_clear_title'), self._tr('runtime_clear_nothing'))
            return
        answer = self._ask_yes_no_cancel(self._tr('runtime_clear_title'), self._tr('runtime_clear_body', component=component_name))
        if answer != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        patterns: list[str] = []
        lookup_component_id = 'semantic-core' if component_id == 'gpu-acceleration' else component_id
        if component_id == 'all':
            for payload in runtime_component_catalog():
                patterns.extend(list(payload.get('cleanup_patterns') or ()))
            patterns.append('_runtime_bootstrap.json')
        else:
            try:
                patterns.extend(list(runtime_component_status(lookup_component_id).get('cleanup_patterns') or ()))
            except KeyError:
                for payload in runtime_component_catalog():
                    if payload.get('component_id') == lookup_component_id:
                        patterns.extend(list(payload.get('cleanup_patterns') or ()))
                        break
            if lookup_component_id == 'semantic-core':
                patterns.append('_runtime_bootstrap.json')
        patterns = list(dict.fromkeys(patterns))
        components_root = runtime_dir / 'components'
        try:
            with runtime_layout_mod.runtime_update_lock(runtime_dir, timeout=15.0):
                component_targets: list[Path] = []
                if component_id == 'all':
                    if components_root.exists():
                        component_targets.append(components_root)
                    registry_path = runtime_layout_mod.runtime_component_registry_path(runtime_dir)
                    if registry_path.exists():
                        component_targets.append(registry_path)
                else:
                    aliases = {lookup_component_id}
                    if lookup_component_id == 'semantic-core':
                        aliases.update({'compute-core', 'model-stack', 'gpu-acceleration'})
                    for alias in aliases:
                        for registered_root in runtime_layout_mod.clear_runtime_component_registry(runtime_dir, alias):
                            if registered_root.exists():
                                component_targets.append(registered_root)
                        if components_root.exists():
                            for candidate in components_root.glob(f'{runtime_layout_mod.normalize_runtime_component_id(alias)}*'):
                                component_targets.append(candidate)
                runtime_root_resolved = runtime_dir.resolve()
                seen_component_targets: list[Path] = []
                for target_dir in component_targets:
                    resolved = target_dir.resolve() if target_dir.exists() else target_dir.resolve(strict=False)
                    if resolved == runtime_root_resolved or not resolved.is_relative_to(runtime_root_resolved):
                        LOGGER.warning('Blocked clearing out-of-root runtime component target: %s', target_dir)
                        continue
                    if resolved in seen_component_targets:
                        continue
                    seen_component_targets.append(resolved)
                    try:
                        if target_dir.is_dir():
                            shutil.rmtree(target_dir, ignore_errors=False)
                        else:
                            target_dir.unlink(missing_ok=True)
                    except OSError as exc:
                        LOGGER.warning('Failed to clear runtime component %s: %s', target_dir, exc)
                for pattern in patterns:
                    if '..' in str(pattern) or '/' in str(pattern) or '\\' in str(pattern):
                        continue
                    for entry in runtime_dir.glob(pattern):
                        if entry.name in runtime_layout_mod._RUNTIME_RESERVED_NAMES:
                            continue
                        resolved_entry = entry.resolve()
                        if resolved_entry == runtime_root_resolved or not resolved_entry.is_relative_to(runtime_root_resolved):
                            LOGGER.warning('Blocked clearing out-of-root runtime artifact: %s', entry)
                            continue
                        try:
                            if entry.is_dir():
                                shutil.rmtree(entry, ignore_errors=False)
                            else:
                                entry.unlink(missing_ok=True)
                        except OSError as exc:
                            LOGGER.warning('Failed to clear runtime artifact %s: %s', entry, exc)
                pending_root = runtime_dir / '.pending'
                if component_id == 'all':
                    if pending_root.exists():
                        shutil.rmtree(pending_root, ignore_errors=True)
                    if components_root.exists():
                        shutil.rmtree(components_root, ignore_errors=True)
                else:
                    aliases = {lookup_component_id}
                    if lookup_component_id == 'semantic-core':
                        aliases.update({'compute-core', 'model-stack', 'gpu-acceleration'})
                    for alias in aliases:
                        pending_dir = pending_root / alias
                        if pending_dir.exists():
                            shutil.rmtree(pending_dir, ignore_errors=True)
        except TimeoutError as exc:
            LOGGER.warning('Timed out waiting for runtime update lock while clearing %s: %s', component_id, exc)
            QtWidgets.QMessageBox.warning(self, self._tr('runtime_clear_title'), str(exc))
            return
        self._refresh_runtime_management_ui(force_refresh=True)
        self._refresh_device_options(detect_acceleration(force_refresh=True))
        self.statusMessageChanged.emit(self._tr('runtime_clear_done', component=component_name))
        self._append_log(self._tr('runtime_clear_done', component=component_name))

    def _create_extension_source_table(self, parent: QtWidgets.QWidget, pipeline: str) -> QtWidgets.QTableWidget:
        table = QtWidgets.QTableWidget(parent)
        table.setColumnCount(5)
        table.setHorizontalHeaderLabels(
            [
                self._tr('extensions_source_col_enabled'),
                self._tr('extensions_source_col_directory'),
                self._tr('extensions_source_col_status'),
                self._tr('extensions_source_col_progress'),
                self._tr('extensions_source_col_actions'),
            ]
        )
        table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setAlternatingRowColors(True)
        table.setWordWrap(True)
        table.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        table.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        table.setSizeAdjustPolicy(QtWidgets.QAbstractScrollArea.SizeAdjustPolicy.AdjustToContents)
        table.setMinimumHeight(scaled(self._theme, 320, minimum=280))
        table.verticalHeader().setVisible(False)
        table.verticalHeader().setDefaultSectionSize(scaled(self._theme, 108, minimum=96))
        header = table.horizontalHeader()
        header.setMinimumHeight(scaled(self._theme, 36, minimum=34))
        header.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(4, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        table.itemChanged.connect(lambda item, p=pipeline: self._handle_extension_source_table_item_changed(p, item))
        return table

    def _build_extension_source_actions_widget(self, pipeline: str, source: ExtensionSourceDirectory, parent: QtWidgets.QWidget) -> QtWidgets.QWidget:
        container = QtWidgets.QWidget(parent)
        container.setMinimumHeight(scaled(self._theme, 84, minimum=76))
        layout = QtWidgets.QGridLayout(container)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setHorizontalSpacing(8)
        layout.setVerticalSpacing(8)
        buttons: list[QtWidgets.QPushButton] = []

        def _add_button(row: int, column: int, text_key: str, variant: str, handler, *, enabled: bool = True) -> None:
            button = QtWidgets.QPushButton(self._tr(text_key), container)
            self._set_button_variant(button, variant)
            button.setMinimumHeight(scaled(self._theme, 30, minimum=28))
            button.setProperty('row_enabled', enabled)
            button.clicked.connect(handler)
            button.setEnabled(enabled and self._extension_task_worker is None)
            layout.addWidget(button, row, column)
            buttons.append(button)

        source_ready = self._extension_source_path_exists(source)
        source_path = source.path
        _add_button(0, 0, 'extensions_row_preflight', 'secondary', lambda _checked=False, p=pipeline, s=source_path: self._run_extension_source_preflight(p, s), enabled=source_ready)
        _add_button(0, 1, 'extensions_row_scan_once', 'secondary', lambda _checked=False, p=pipeline, s=source_path: self._run_extension_source_scan_once(p, s), enabled=source_ready)
        _add_button(1, 0, 'extensions_row_rebuild', 'primary', lambda _checked=False, p=pipeline, s=source_path: self._run_extension_source_rebuild(p, s), enabled=source_ready)
        _add_button(1, 1, 'extensions_row_delete', 'danger', lambda _checked=False, p=pipeline, s=source_path: self._run_extension_source_delete(p, s), enabled=True)
        self._extension_source_buttons[(pipeline, source_path)] = buttons
        self._size_row_actions(container)
        return container

    def _populate_extension_source_table(self, table: QtWidgets.QTableWidget, pipeline: str, sources: list[ExtensionSourceDirectory]) -> None:
        table.blockSignals(True)
        try:
            table.setRowCount(0)
            for key in [item for item in self._extension_source_buttons if item[0] == pipeline]:
                self._extension_source_buttons.pop(key, None)
            for row, source in enumerate(sources):
                table.insertRow(row)

                enabled_item = QtWidgets.QTableWidgetItem('')
                enabled_item.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
                enabled_item.setData(QtCore.Qt.ItemDataRole.UserRole, source.path)
                enabled_item.setCheckState(QtCore.Qt.CheckState.Checked if source.selected else QtCore.Qt.CheckState.Unchecked)
                table.setItem(row, 0, enabled_item)

                label = source.source_label or (Path(source.path).name or source.path)
                directory_item = QtWidgets.QTableWidgetItem(f'{label}\n{source.path}')
                directory_item.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled)
                directory_item.setData(QtCore.Qt.ItemDataRole.UserRole, source.path)
                if source.managed_by_workspace:
                    font = directory_item.font()
                    font.setBold(True)
                    directory_item.setFont(font)
                table.setItem(row, 1, directory_item)

                status_item = QtWidgets.QTableWidgetItem(self._extension_source_status_text(pipeline, source))
                status_item.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled)
                status_item.setData(QtCore.Qt.ItemDataRole.UserRole, source.path)
                if not self._extension_source_path_exists(source):
                    status_item.setForeground(QtGui.QBrush(QtGui.QColor(self._theme.colors['chip_warn_fg'])))
                table.setItem(row, 2, status_item)

                progress_item = QtWidgets.QTableWidgetItem(self._extension_source_progress_text(pipeline, source))
                progress_item.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled)
                progress_item.setData(QtCore.Qt.ItemDataRole.UserRole, source.path)
                table.setItem(row, 3, progress_item)

                table.setCellWidget(row, 4, self._build_extension_source_actions_widget(pipeline, source, table))
            table.resizeRowsToContents()
            self._fit_table_to_contents(table, minimum_height=scaled(self._theme, 260, minimum=240), extra_padding=scaled(self._theme, 14, minimum=12))
        finally:
            table.blockSignals(False)

    def _extension_source_path_exists(self, source: ExtensionSourceDirectory) -> bool:
        if source.state == ExtensionDirectoryState.REMOVED_CONFIRMED:
            return False
        return self._source_directory_exists(source.path)

    def _extension_source_index_status_key(self, pipeline: str, source: ExtensionSourceDirectory) -> str:
        if source.last_error:
            return 'extensions_status_error'
        if source.state == ExtensionDirectoryState.ERROR:
            return 'extensions_status_error'
        if source.state == ExtensionDirectoryState.STALE:
            return 'extensions_status_stale'
        pipeline_status = self._extension_status_for_pipeline(pipeline)
        index_state = getattr(pipeline_status, 'index_state', ExtensionIndexState.NOT_BUILT)
        status_keys = {
            ExtensionIndexState.BUILDING: 'extensions_status_building',
            ExtensionIndexState.PAUSED: 'extensions_status_paused',
            ExtensionIndexState.CANCELLING: 'extensions_status_cancelling',
            ExtensionIndexState.INTERRUPTED: 'extensions_status_interrupted',
            ExtensionIndexState.RESUMABLE: 'extensions_status_resumable',
            ExtensionIndexState.STALE: 'extensions_status_stale',
            ExtensionIndexState.ERROR: 'extensions_status_error',
        }
        if bool(getattr(pipeline_status, 'build_in_progress', False)):
            return 'extensions_status_building'
        if index_state in status_keys:
            return status_keys[index_state]
        summary = self._extension_source_summaries.get((pipeline, normalize_vault_path(source.path)))
        if summary is not None:
            return 'extensions_source_index_ready' if bool(summary.get('has_indexed_data')) else 'extensions_source_index_not_built'
        if index_state in {ExtensionIndexState.READY, ExtensionIndexState.WATCHING}:
            return 'extensions_source_index_checking'
        return 'extensions_source_index_not_built'

    def _extension_source_status_text(self, pipeline: str, source: ExtensionSourceDirectory) -> str:
        if source.state == ExtensionDirectoryState.REMOVED_CONFIRMED:
            return self._tr(
                'source_and_index_status',
                path=self._tr('extensions_source_path_removed'),
                index=self._tr('extensions_progress_pending_cleanup'),
            )
        path_ready = self._extension_source_path_exists(source)
        path_text = self._tr('source_path_ready' if path_ready else 'source_path_missing')
        index_key = self._extension_source_index_status_key(pipeline, source)
        if not path_ready and index_key == 'extensions_source_index_ready':
            index_key = 'extensions_source_index_ready_offline'
        index_text = self._tr(index_key)
        if not source.selected:
            return self._tr(
                'extensions_source_status_with_scope',
                path=path_text,
                index=index_text,
                scope=self._tr('extensions_source_state_unselected_kept'),
            )
        return self._tr('source_and_index_status', path=path_text, index=index_text)

    def _extension_source_progress_text(self, pipeline: str, source: ExtensionSourceDirectory) -> str:
        key = (pipeline, source.path)
        cached = self._extension_source_progress.get(key, '').strip()
        if cached:
            return cached
        if source.state == ExtensionDirectoryState.REMOVED_CONFIRMED:
            return self._tr('extensions_progress_pending_cleanup')
        if not self._extension_source_path_exists(source):
            return self._tr('extensions_progress_missing')
        summary = self._extension_source_summaries.get((pipeline, normalize_vault_path(source.path)))
        if summary and bool(summary.get('has_indexed_data')):
            return self._tr(
                'extensions_progress_indexed_summary',
                files=int(summary.get('indexed_files', 0) or 0),
                chunks=int(summary.get('indexed_chunks', 0) or 0),
            )
        return self._tr('extensions_progress_idle')

    def _refresh_extension_source_summaries(self, config: AppConfig | None = None, paths=None) -> None:
        config_value = config or self._config
        paths_value = paths or self._paths
        pdf_paths = [
            normalize_vault_path(source.path)
            for source in self._extension_state.pdf_config.source_directories
            if normalize_vault_path(source.path)
        ]
        tika_paths = [
            normalize_vault_path(source.path)
            for source in self._extension_state.tika_config.source_directories
            if normalize_vault_path(source.path)
        ]
        self._extension_source_summaries = _build_extension_source_summaries_payload(
            config_value,
            paths_value,
            pdf_paths=pdf_paths,
            tika_paths=tika_paths,
        )

    def _request_extension_source_summaries_refresh(
        self,
        config: AppConfig | None = None,
        paths=None,
        *,
        reload_state: bool = False,
    ) -> None:
        config_value = config or self._config
        paths_value = paths or self._paths
        self._extension_summary_request_id += 1
        request_id = self._extension_summary_request_id
        if self._extension_summary_worker is not None:
            self._extension_summary_refresh_pending = True
            pending_reload_state = bool(
                reload_state
                or self._extension_summary_active_reload_state
                or (
                    self._extension_summary_pending_context is not None
                    and self._extension_summary_pending_context[2]
                )
            )
            self._extension_summary_pending_context = (config_value, paths_value, pending_reload_state)
            return
        pdf_paths = [
            normalize_vault_path(source.path)
            for source in self._extension_state.pdf_config.source_directories
            if normalize_vault_path(source.path)
        ]
        tika_paths = [
            normalize_vault_path(source.path)
            for source in self._extension_state.tika_config.source_directories
            if normalize_vault_path(source.path)
        ]

        def build_payload() -> dict[str, object]:
            state = None
            if reload_state:
                registry = ExtensionRegistry()
                state = registry.load(paths_value)
                state = self._normalize_extension_registry_state(
                    state,
                    paths_value,
                    getattr(config_value, 'vault_path', ''),
                )
                registry.save(paths_value, state)
                active_pdf_paths = [
                    normalize_vault_path(source.path)
                    for source in state.pdf_config.source_directories
                    if normalize_vault_path(source.path)
                ]
                active_tika_paths = [
                    normalize_vault_path(source.path)
                    for source in state.tika_config.source_directories
                    if normalize_vault_path(source.path)
                ]
            else:
                active_pdf_paths = pdf_paths
                active_tika_paths = tika_paths
            return {
                'request_id': request_id,
                'state': state,
                'summaries': _build_extension_source_summaries_payload(
                    config_value,
                    paths_value,
                    pdf_paths=active_pdf_paths,
                    tika_paths=active_tika_paths,
                ),
            }

        worker = FunctionWorker(
            fn=build_payload
        )
        self._extension_summary_worker = worker
        self._extension_summary_active_reload_state = reload_state
        worker.succeeded.connect(self._handle_extension_source_summaries_success)
        worker.failed.connect(
            lambda message, traceback_text, active_request_id=request_id:
                self._handle_extension_source_summaries_failure(active_request_id, message, traceback_text)
        )
        worker.finished.connect(
            lambda active_request_id=request_id:
                self._on_extension_source_summaries_finished(active_request_id)
        )
        worker.start()

    def _handle_extension_source_summaries_success(self, payload: object) -> None:
        if not isinstance(payload, dict):
            return
        request_id = int(payload.get('request_id') or 0)
        if request_id and request_id != self._extension_summary_request_id:
            return
        state = payload.get('state')
        if isinstance(state, ExtensionRegistryState):
            self._extension_state = state
            self._extension_state_loaded = True
        summaries = payload.get('summaries') if 'summaries' in payload else payload
        self._extension_source_summaries = dict(summaries or {}) if isinstance(summaries, dict) else {}
        if self._extension_controls_alive() and self._extension_state_loaded:
            self._apply_extension_state_to_controls()
            if isinstance(state, ExtensionRegistryState):
                self._schedule_tika_runtime_refresh()

    def _handle_extension_source_summaries_failure(
        self,
        request_id: int,
        message: str,
        _traceback_text: str,
    ) -> None:
        if request_id != self._extension_summary_request_id:
            return
        LOGGER.warning('Background extension source summary refresh failed: %s', message)

    def _on_extension_source_summaries_finished(self, _request_id: int = 0) -> None:
        self._extension_summary_worker = None
        self._extension_summary_active_reload_state = False
        if not self._extension_summary_refresh_pending:
            return
        context = self._extension_summary_pending_context
        self._extension_summary_refresh_pending = False
        self._extension_summary_pending_context = None
        if context is None:
            return
        config, paths, reload_state = context
        self._request_extension_source_summaries_refresh(
            config,
            paths,
            reload_state=reload_state,
        )

    def _request_extension_state_reload(self) -> None:
        self._request_extension_source_summaries_refresh(
            self._config,
            self._paths,
            reload_state=True,
        )

    def _extension_source_stage_text(self, pipeline: str, stage_status: str) -> str:
        normalized = str(stage_status or '').strip().lower()
        if normalized == 'prepare_runtime':
            return self._tr('extensions_progress_stage_prepare_runtime')
        if normalized == 'scan_sources':
            return self._tr('extensions_progress_stage_scanning')
        if normalized == 'inspect_pdf':
            return self._tr('extensions_progress_stage_inspecting_pdf')
        if normalized == 'inspect_tika':
            return self._tr('extensions_progress_stage_inspecting_tika')
        if normalized == 'parse_files':
            return self._tr('extensions_progress_stage_parsing_tika' if pipeline == 'tika' else 'extensions_progress_stage_parsing_pdf')
        if normalized == 'parse_tika':
            return self._tr('extensions_progress_stage_parsing_tika')
        if normalized == 'parse_pdf':
            return self._tr('extensions_progress_stage_parsing_pdf')
        if normalized == 'write_store':
            return self._tr('extensions_progress_stage_writing_store')
        if normalized == 'write_vector':
            return self._tr('extensions_progress_stage_writing_vector')
        if normalized == 'finalizing':
            return self._tr('extensions_progress_stage_finalizing')
        if normalized == 'cleanup_existing':
            return self._tr('extensions_progress_stage_cleanup')
        if normalized == 'cancelling':
            return self._tr('extensions_status_cancelling')
        if normalized == 'cancelled':
            return self._tr('extensions_progress_stopped')
        return self._extension_pipeline_label(pipeline)

    def _reset_extension_progress_activity(self) -> None:
        self._extension_progress_activity_key = ''
        self._extension_progress_activity_started_at = 0.0

    def _extension_progress_activity_identity(self, payload: dict[str, object]) -> str:
        stage_status = str(payload.get('stage_status') or '').strip().lower()
        current_path = str(payload.get('current_path') or payload.get('current_file') or '').strip()
        current = int(payload.get('current') or 0)
        total = int(payload.get('total') or 0)
        return f'{stage_status}|{current_path}|{current}|{total}'

    def _update_extension_progress_activity(self, payload: dict[str, object] | None) -> None:
        if not isinstance(payload, dict) or not payload:
            self._reset_extension_progress_activity()
            return
        identity = self._extension_progress_activity_identity(payload)
        if identity != self._extension_progress_activity_key:
            self._extension_progress_activity_key = identity
            self._extension_progress_activity_started_at = time.monotonic()

    def _extension_progress_elapsed_seconds(self) -> float:
        if self._extension_progress_activity_started_at <= 0.0:
            return 0.0
        return max(time.monotonic() - self._extension_progress_activity_started_at, 0.0)

    def _extension_progress_should_use_busy_bar(self, payload: dict[str, object]) -> bool:
        if not isinstance(payload, dict):
            return False
        stage_status = str(payload.get('stage_status') or '').strip().lower()
        if stage_status not in {'inspect_pdf', 'inspect_tika', 'parse_pdf', 'parse_tika'}:
            return False
        if stage_status in {'failed', 'finalizing', 'cancelling', 'cancelled'}:
            return False
        total = max(int(payload.get('total') or 0), 0)
        return total <= 1

    def _on_extension_progress_timer_tick(self) -> None:
        if self._extension_task_worker is None:
            self._extension_progress_timer.stop()
            return
        self._refresh_extension_global_progress_ui()

    def _choose_extension_source_build_mode(self, pipeline: str, source_path: str) -> str | None:
        summary = self._extension_source_summaries.get((pipeline, normalize_vault_path(source_path)))
        if not summary or not bool(summary.get('has_indexed_data')):
            return 'rebuild'
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle(self._tr('extensions_source_existing_index_title'))
        box.setText(
            self._tr(
                'extensions_source_existing_index_body',
                files=int(summary.get('indexed_files', 0) or 0),
                chunks=int(summary.get('indexed_chunks', 0) or 0),
            )
        )
        box.setIcon(QtWidgets.QMessageBox.Icon.Question)
        update_button = box.addButton(self._tr('extensions_source_existing_index_update'), QtWidgets.QMessageBox.ButtonRole.AcceptRole)
        rebuild_button = box.addButton(self._tr('extensions_source_existing_index_rebuild'), QtWidgets.QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(self._tr('cancel'), QtWidgets.QMessageBox.ButtonRole.RejectRole)
        box.exec()
        clicked = box.clickedButton()
        if clicked is update_button:
            return 'scan_once'
        if clicked is rebuild_button:
            return 'rebuild'
        return None

    def _extension_source_table_for_pipeline(self, pipeline: str) -> QtWidgets.QTableWidget:
        return self.ext_tika_source_table if pipeline == 'tika' else self.ext_pdf_source_table

    def _find_extension_source_row(self, pipeline: str, source_path: str) -> int | None:
        table = self._extension_source_table_for_pipeline(pipeline)
        normalized = normalize_vault_path(source_path)
        for row in range(table.rowCount()):
            item = table.item(row, 0)
            if item is None:
                continue
            row_path = normalize_vault_path(str(item.data(QtCore.Qt.ItemDataRole.UserRole) or ''))
            if row_path.lower() == normalized.lower():
                return row
        return None

    def _set_extension_source_progress(self, pipeline: str, source_path: str, message: str) -> None:
        normalized = normalize_vault_path(source_path)
        key = (pipeline, normalized)
        self._extension_source_progress[key] = message
        row = self._find_extension_source_row(pipeline, normalized)
        if row is None:
            return
        table = self._extension_source_table_for_pipeline(pipeline)
        item = table.item(row, 3)
        if item is None:
            item = QtWidgets.QTableWidgetItem(message)
            item.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled)
            item.setData(QtCore.Qt.ItemDataRole.UserRole, normalized)
            table.setItem(row, 3, item)
        else:
            item.setText(message)

    def _refresh_extension_source_tables(self) -> None:
        self._populate_extension_source_table(self.ext_pdf_source_table, 'pdf', self._extension_state.pdf_config.source_directories)
        self._populate_extension_source_table(self.ext_tika_source_table, 'tika', self._extension_state.tika_config.source_directories)

    def _current_extension_pipeline(self) -> str:
        if self.ext_tabs.currentWidget() is self.ext_tika_page:
            return 'tika'
        return 'pdf'

    def _extension_pipeline_label(self, pipeline: str) -> str:
        return self._tr('extensions_tika_tab') if pipeline == 'tika' else self._tr('extensions_pdf_tab')

    def _extension_paths_for_pipeline(self, pipeline: str, *, paths=None):
        return build_extension_data_paths(paths or self._paths, pipeline)

    def _extension_status_for_pipeline(self, pipeline: str):
        return self._extension_state.snapshot.tika if pipeline == 'tika' else self._extension_state.snapshot.pdf

    def _refresh_extension_action_buttons(self) -> None:
        busy = self._extension_task_worker is not None
        remote_busy = bool(self._extension_state.snapshot.pdf.build_in_progress or self._extension_state.snapshot.tika.build_in_progress)
        runtime = self._extension_state.snapshot.tika.runtime
        current_pipeline = self._current_extension_pipeline()
        current_status = self._extension_status_for_pipeline(current_pipeline)
        self.ext_preflight_button.setEnabled(not busy and not remote_busy)
        self.ext_rebuild_button.setEnabled(not busy and not remote_busy)
        cancelling = busy and self._extension_stop_pending()
        runtime_only = not busy and not remote_busy and (runtime.running or runtime.starting)
        self.ext_stop_button.setEnabled((busy and not cancelling) or runtime_only)
        self.ext_stop_button.setText(self._tr(
            'extensions_global_stopping' if cancelling
            else 'extensions_global_stop_tika' if runtime_only
            else 'extensions_global_stop'
        ))
        self.ext_open_logs_button.setEnabled(True)
        self.ext_open_diagnostics_button.setEnabled(True)
        self.ext_clear_resume_button.setEnabled(not busy and bool(getattr(current_status, 'resume_available', False)))
        for buttons in self._extension_source_buttons.values():
            for button in buttons:
                button.setEnabled(not busy and not remote_busy and bool(button.property('row_enabled')))

    def _refresh_extension_global_progress_ui(self) -> None:
        if not hasattr(self, 'ext_global_progress_label'):
            return
        payload = self._extension_global_progress if isinstance(self._extension_global_progress, dict) else {}
        if not payload:
            self.ext_global_progress_label.setText(self._tr('extensions_progress_idle'))
            self.ext_global_progress_bar.setRange(0, 100)
            self.ext_global_progress_bar.setValue(0)
            self.ext_global_progress_detail_label.setText('')
            return
        pipeline = str(payload.get('pipeline') or self._current_extension_pipeline()).strip().lower() or 'pdf'
        stage_status = str(payload.get('stage_status') or '').strip().lower()
        stage_label = self._extension_source_stage_text(pipeline, stage_status)
        percent = max(0.0, min(float(payload.get('overall_percent') or 0.0), 100.0))
        current = max(int(payload.get('current') or 0), 0)
        total = max(int(payload.get('total') or 0), 0)
        processed = max(int(payload.get('processed_files') or 0), 0)
        skipped = max(int(payload.get('skipped_files') or 0), 0)
        errors = max(int(payload.get('error_count') or payload.get('failed_files') or 0), 0)
        use_busy_bar = self._extension_progress_should_use_busy_bar(payload)
        if stage_status == 'cancelling':
            headline = self._tr('extensions_task_cancel_requested')
        elif stage_status == 'cancelled':
            headline = self._tr('extensions_progress_stopped')
        elif stage_status == 'failed':
            headline = self._tr('extensions_progress_failed')
        elif use_busy_bar:
            headline = self._tr('extensions_progress_stage_active', stage=stage_label)
        elif total > 0:
            headline = self._tr(
                'extensions_progress_stage_counts',
                stage=stage_label,
                percent=percent,
                current=current,
                total=total,
                processed=processed,
                skipped=skipped,
                errors=errors,
            )
        else:
            headline = self._tr('extensions_progress_stage_percent', stage=stage_label, percent=percent)
        detail_lines: list[str] = []
        build_id = str(payload.get('build_id') or '').strip()
        if build_id:
            detail_lines.append(self._tr('extensions_progress_build_id', build_id=build_id))
        current_file = str(payload.get('current_file') or '').strip()
        current_path = str(payload.get('current_path') or '').strip()
        if not current_file and current_path:
            current_file = Path(current_path).name
        if current_file:
            detail_lines.append(self._tr('extensions_progress_current_file', name=current_file))
        elapsed_seconds = self._extension_progress_elapsed_seconds()
        if self._extension_task_worker is not None and elapsed_seconds > 0:
            elapsed_text = format_duration(int(round(elapsed_seconds)))
            if current_file:
                detail_lines.append(
                    self._tr('extensions_progress_current_file_elapsed', name=current_file, elapsed=elapsed_text)
                )
            else:
                detail_lines.append(
                    self._tr('extensions_progress_stage_elapsed', stage=stage_label, elapsed=elapsed_text)
                )
        eta_seconds = float(payload.get('eta_seconds') or 0.0)
        if eta_seconds > 0:
            detail_lines.append(self._tr('extensions_progress_eta', eta=format_duration(int(round(eta_seconds)))))
        if bool(payload.get('heartbeat_only')) and not current_file:
            detail_lines.append(self._tr('extensions_progress_heartbeat_waiting'))
        recent_issue = str(payload.get('recent_issue') or '').strip()
        if recent_issue:
            detail_lines.append(self._tr('extensions_progress_recent_issue', reason=recent_issue))
        if bool(payload.get('watchdog_stalled')):
            report_path = str(payload.get('watchdog_report_path') or '').strip()
            detail_lines.append(self._tr('extensions_progress_watchdog_stalled', path=report_path or '--'))
        detail_lines.append(self._tr('extensions_progress_close_safe' if bool(payload.get('close_safe')) else 'extensions_progress_close_busy'))
        self.ext_global_progress_label.setText(headline)
        self.ext_global_progress_bar.setRange(0, 0 if use_busy_bar else 100)
        self.ext_global_progress_bar.setValue(int(round(percent)))
        self.ext_global_progress_detail_label.setText('\n'.join(detail_lines))

    def _open_extension_logs_dir(self) -> None:
        self._open_local_dir(self._extension_paths_for_pipeline(self._current_extension_pipeline()).logs_dir)
        self.statusMessageChanged.emit(self._tr('extensions_logs_opened'))

    def _open_extension_diagnostics_dir(self) -> None:
        self._open_local_dir(extension_diagnostics_dir(self._extension_paths_for_pipeline(self._current_extension_pipeline())))
        self.statusMessageChanged.emit(self._tr('extensions_diagnostics_opened'))

    def _clear_extension_build_state_for_current_pipeline(self) -> None:
        pipeline = self._current_extension_pipeline()
        build_paths = self._extension_paths_for_pipeline(pipeline)
        build_state = read_extension_build_state(build_paths)
        if not isinstance(build_state, dict):
            self.statusMessageChanged.emit(self._tr('extensions_build_state_missing'))
            return
        answer = QtWidgets.QMessageBox.question(
            self,
            self._tr('extensions_build_state_clear_confirm_title'),
            self._tr('extensions_build_state_clear_confirm_body', pipeline=self._extension_pipeline_label(pipeline)),
        )
        if answer != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        build_id = str(build_state.get('build_id') or '').strip()
        clear_extension_build_state(build_paths)
        release_extension_build_lease(build_paths, build_id=build_id)
        self._extension_resume_prompted = {
            key for key in self._extension_resume_prompted
            if f':{pipeline}:' not in key
        }
        self._request_extension_state_reload()
        self.statusMessageChanged.emit(self._tr('extensions_build_state_cleared', pipeline=self._extension_pipeline_label(pipeline)))
        self._append_log(self._tr('extensions_build_state_cleared', pipeline=self._extension_pipeline_label(pipeline)))

    def _start_extension_task(self, *, task_key: str, fn, on_success) -> bool:
        if self._extension_task_worker is not None:
            self.statusMessageChanged.emit(self._tr('extensions_task_busy'))
            return False
        worker = ProgressFunctionWorker(fn=fn)
        self._extension_task_worker = worker
        self._extension_task_key = task_key
        self._extension_cancel_event = threading.Event()
        self._extension_global_progress = None
        self._reset_extension_progress_activity()
        self._extension_progress_timer.start()
        self._refresh_extension_action_buttons()
        worker.progress.connect(self._handle_extension_task_progress)
        worker.succeeded.connect(on_success)
        worker.failed.connect(lambda message, tb, key=task_key: self._handle_extension_task_failure(key, message, tb))
        worker.finished.connect(self._on_extension_task_finished)
        worker.start()
        return True

    def _on_extension_task_finished(self) -> None:
        self._extension_task_worker = None
        self._extension_task_key = None
        self._extension_active_source_key = None
        self._extension_cancel_event = None
        self._extension_progress_timer.stop()
        self._reset_extension_progress_activity()
        self._refresh_extension_source_tables()
        self._refresh_extension_global_progress_ui()
        self._refresh_extension_action_buttons()

    def _handle_extension_task_failure(self, task_key: str, message: str, traceback_text: str) -> None:
        LOGGER.error('Extension task %s failed: %s\n%s', task_key, message, traceback_text)
        if self._extension_active_source_key is not None:
            pipeline, source_path = self._extension_active_source_key
            self._set_extension_source_progress(pipeline, source_path, self._tr('extensions_progress_failed'))
        self._extension_global_progress = {
            'stage_status': 'failed',
            'recent_issue': message,
            'overall_percent': float((self._extension_global_progress or {}).get('overall_percent') or 0.0),
            'close_safe': True,
        }
        self._refresh_extension_global_progress_ui()
        self._request_extension_state_reload()
        self.statusMessageChanged.emit(message or self._tr('extensions_task_failed_generic'))
        self._append_log(traceback_text.strip() or message, focus_log=True)

    def _extension_stop_pending(self) -> bool:
        return self._extension_cancel_event is not None and self._extension_cancel_event.is_set()

    def _show_extension_task_stopped(self, pipeline: str, report, *, retry_update: bool = False) -> str:
        resumable = bool(getattr(report, 'resume_available', False))
        status = self._extension_status_for_pipeline(pipeline)
        status.build_in_progress = False
        status.resume_available = resumable
        status.index_state = ExtensionIndexState.RESUMABLE if resumable else ExtensionIndexState.INTERRUPTED
        if resumable:
            key = 'extensions_task_cancelled_resume_available'
        elif retry_update:
            key = 'extensions_task_cancelled_retry_update'
        else:
            key = 'extensions_task_cancelled'
        message = self._tr(key)
        self._extension_global_progress = {
            'pipeline': pipeline,
            'stage_status': 'cancelled',
            'overall_percent': float((self._extension_global_progress or {}).get('overall_percent') or 0.0),
            'close_safe': True,
            'recent_issue': message,
        }
        self._refresh_extension_global_progress_ui()
        self._request_extension_state_reload()
        self.statusMessageChanged.emit(message)
        self._append_log(message)
        return message

    def _handle_extension_task_progress(self, payload: object) -> None:
        if self._extension_stop_pending() or not isinstance(payload, dict):
            return
        self._extension_global_progress = dict(payload)
        self._update_extension_progress_activity(self._extension_global_progress)
        self._refresh_extension_global_progress_ui()

    def _run_extension_preflight(self, _checked: bool = False) -> None:
        try:
            config, paths = self._collect_config(False)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, self._tr('cannot_start_title'), str(exc))
            return
        pipeline = self._current_extension_pipeline()

        def runner(emit_progress):
            service = ExtensionService(config, paths, runtime_manager=self._tika_runtime_manager)
            if pipeline == 'tika':
                report = service.run_tika_preflight(on_progress=emit_progress)
            else:
                report = service.run_pdf_preflight(on_progress=emit_progress)
            return {'pipeline': pipeline, 'report': report}

        if self._start_extension_task(task_key=f'preflight:{pipeline}', fn=runner, on_success=self._after_extension_preflight):
            self.statusMessageChanged.emit(self._tr('extensions_task_started', action=self._tr('extensions_global_preflight'), pipeline=self._extension_pipeline_label(pipeline)))

    def _after_extension_preflight(self, payload: object) -> None:
        if not isinstance(payload, dict):
            return
        pipeline = str(payload.get('pipeline') or 'pdf')
        report = payload.get('report')
        self._extension_global_progress = {
            'pipeline': pipeline,
            'stage_status': 'finalizing',
            'overall_percent': 100.0,
            'close_safe': True,
        }
        self._refresh_extension_global_progress_ui()
        self._request_extension_state_reload()
        if pipeline == 'tika':
            message = self._tr(
                'extensions_tika_preflight_done',
                files=int(getattr(report, 'total_files', 0) or 0),
                size=format_bytes(int(getattr(report, 'total_bytes', 0) or 0)),
                formats=len(tuple(getattr(report, 'enabled_formats', ()) or ())),
                skipped=int(getattr(report, 'skipped_files', 0) or 0),
            )
            missing_dirs = tuple(str(item) for item in (getattr(report, 'missing_directories', ()) or ()))
        else:
            message = self._tr(
                'extensions_pdf_preflight_done',
                files=int(getattr(report, 'total_files', 0) or 0),
                pages=int(getattr(report, 'total_pages', 0) or 0),
                size=format_bytes(int(getattr(report, 'total_bytes', 0) or 0)),
                skipped=int(getattr(report, 'skipped_files', 0) or 0),
            )
            missing_dirs = tuple(str(item) for item in (getattr(report, 'missing_directories', ()) or ()))
        message = self._append_extension_recent_issues(message, report)
        message = self._append_extension_issue_summary(message, report)
        self.statusMessageChanged.emit(message)
        self._append_log(message)
        if missing_dirs:
            self._append_log(self._tr('extensions_missing_dirs_detail', paths='; '.join(missing_dirs)), focus_log=True)

    def _run_extension_rebuild(self, _checked: bool = False, *, resume: bool = False, pipeline: str | None = None) -> None:
        try:
            config, paths = self._collect_config(False)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, self._tr('cannot_start_title'), str(exc))
            return
        pipeline = pipeline or self._current_extension_pipeline()
        if not resume:
            build_state = read_extension_build_state(self._extension_paths_for_pipeline(pipeline, paths=paths))
            if isinstance(build_state, dict) and bool(build_state.get('resume_available')):
                self._offer_extension_resume_rebuild(pipeline, build_state)
                return

        def runner(emit_progress):
            service = ExtensionService(config, paths, runtime_manager=self._tika_runtime_manager)
            if pipeline == 'tika':
                return {
                    'pipeline': pipeline,
                    'report': service.run_tika_full_rebuild(
                        on_progress=emit_progress,
                        resume=resume,
                        cancel_event=self._extension_cancel_event,
                    ),
                }
            return {
                'pipeline': pipeline,
                'report': service.run_pdf_full_rebuild(
                    on_progress=emit_progress,
                    resume=resume,
                    cancel_event=self._extension_cancel_event,
                ),
            }

        if self._start_extension_task(task_key=f'rebuild:{pipeline}', fn=runner, on_success=self._after_extension_rebuild):
            self.statusMessageChanged.emit(self._tr('extensions_task_started', action=self._tr('extensions_global_rebuild_resume' if resume else 'extensions_global_rebuild'), pipeline=self._extension_pipeline_label(pipeline)))

    def _after_extension_rebuild(self, payload: object) -> None:
        if not isinstance(payload, dict):
            return
        pipeline = str(payload.get('pipeline') or 'pdf')
        report = payload.get('report')
        if bool(getattr(report, 'cancelled', False)):
            self._show_extension_task_stopped(pipeline, report)
            return
        self._request_extension_state_reload()
        if pipeline == 'tika':
            indexed_files = int(getattr(report, 'indexed_files', 0) or 0)
            skipped_files = int(getattr(report, 'skipped_files', 0) or 0)
            failed_files = int(getattr(report, 'failed_files', 0) or 0)
            if indexed_files == 0 and skipped_files > 0:
                message = self._tr(
                    'extensions_row_rebuild_all_failed' if failed_files > 0 else 'extensions_row_rebuild_all_skipped',
                    skipped=skipped_files,
                )
            else:
                message = self._tr(
                    'extensions_tika_rebuild_done',
                    files=indexed_files,
                    chunks=int(getattr(report, 'indexed_chunks', 0) or 0),
                    deleted=int(getattr(report, 'deleted_files', 0) or 0),
                    skipped=skipped_files,
                )
            missing_dirs = tuple(str(item) for item in (getattr(report, 'missing_directories', ()) or ()))
        else:
            message = self._tr(
                'extensions_pdf_rebuild_done',
                files=int(getattr(report, 'indexed_files', 0) or 0),
                chunks=int(getattr(report, 'indexed_chunks', 0) or 0),
                deleted=int(getattr(report, 'deleted_files', 0) or 0),
                skipped=int(getattr(report, 'skipped_files', 0) or 0),
            )
            missing_dirs = tuple(str(item) for item in (getattr(report, 'missing_directories', ()) or ()))
        message = self._append_extension_recent_issues(message, report)
        self.statusMessageChanged.emit(message)
        self._append_log(message)
        if missing_dirs:
            self._append_log(self._tr('extensions_missing_dirs_detail', paths='; '.join(missing_dirs)), focus_log=True)

    def _start_extension_source_task(self, *, task_key: str, pipeline: str, source_path: str, fn, on_success) -> bool:
        normalized = normalize_vault_path(source_path)
        if self._extension_task_worker is not None:
            self.statusMessageChanged.emit(self._tr('extensions_task_busy'))
            return False
        worker = ProgressFunctionWorker(fn=fn)
        self._extension_task_worker = worker
        self._extension_task_key = task_key
        self._extension_active_source_key = (pipeline, normalized)
        self._extension_cancel_event = threading.Event()
        self._extension_global_progress = None
        self._reset_extension_progress_activity()
        self._extension_progress_timer.start()
        self._set_extension_source_progress(pipeline, normalized, self._tr('extensions_progress_running'))
        self._refresh_extension_action_buttons()
        worker.progress.connect(self._handle_extension_task_progress)
        worker.progress.connect(lambda payload, p=pipeline, s=normalized: self._handle_extension_source_progress(p, s, payload))
        worker.succeeded.connect(on_success)
        worker.failed.connect(lambda message, tb, key=task_key: self._handle_extension_task_failure(key, message, tb))
        worker.finished.connect(self._on_extension_task_finished)
        worker.start()
        return True

    def _handle_extension_source_progress(self, pipeline: str, source_path: str, payload: object) -> None:
        if self._extension_stop_pending() or not isinstance(payload, dict):
            return
        stage_label = self._extension_source_stage_text(pipeline, str(payload.get('stage_status') or ''))
        percent = float(payload.get('overall_percent') or 0.0)
        current = int(payload.get('current') or 0)
        total = int(payload.get('total') or 0)
        processed_files = int(payload.get('processed_files') or 0)
        skipped_files = int(payload.get('skipped_files') or 0)
        error_count = int(payload.get('error_count') or 0)
        deleted_files = int(payload.get('deleted_files') or 0)
        current_path = str(payload.get('current_path') or '').strip()
        current_name = str(payload.get('current_file') or '').strip()
        if not current_name and current_path:
            current_name = Path(current_path).name
        recent_issue = str(payload.get('recent_issue') or '').strip()
        use_busy_bar = self._extension_progress_should_use_busy_bar(payload)
        if use_busy_bar:
            message = self._tr('extensions_progress_stage_active', stage=stage_label)
        elif total > 0:
            message = self._tr(
                'extensions_progress_stage_counts',
                stage=stage_label,
                percent=percent,
                current=current,
                total=total,
                processed=processed_files,
                skipped=skipped_files,
                errors=error_count,
            )
        else:
            message = self._tr('extensions_progress_stage_percent', stage=stage_label, percent=percent)
        detail_lines: list[str] = []
        if current_name:
            detail_lines.append(self._tr('extensions_progress_current_file', name=current_name))
        if deleted_files:
            detail_lines.append(self._tr('extensions_progress_deleted_count', count=deleted_files))
        if recent_issue:
            detail_lines.append(self._tr('extensions_progress_recent_issue', reason=recent_issue))
        detail_lines.append(
            self._tr('extensions_progress_close_safe' if bool(payload.get('close_safe')) else 'extensions_progress_close_busy')
        )
        if detail_lines:
            message = '\n'.join([message, *detail_lines])
        self._set_extension_source_progress(pipeline, source_path, message)

    def _run_extension_source_preflight(self, pipeline: str, source_path: str) -> None:
        try:
            config, paths = self._collect_config(False)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, self._tr('cannot_start_title'), str(exc))
            return

        def runner(_emit_progress):
            service = ExtensionService(config, paths, runtime_manager=self._tika_runtime_manager)
            if pipeline == 'tika':
                return {
                    'pipeline': pipeline,
                    'source_path': source_path,
                    'action': 'preflight',
                    'report': service.run_tika_preflight(source_paths=[source_path], on_progress=_emit_progress),
                }
            return {
                'pipeline': pipeline,
                'source_path': source_path,
                'action': 'preflight',
                'report': service.run_pdf_preflight(source_paths=[source_path], on_progress=_emit_progress),
            }

        if self._start_extension_source_task(task_key=f'row-preflight:{pipeline}', pipeline=pipeline, source_path=source_path, fn=runner, on_success=self._after_extension_source_task):
            self.statusMessageChanged.emit(self._tr('extensions_task_started', action=self._tr('extensions_row_preflight'), pipeline=self._extension_pipeline_label(pipeline)))

    def _run_extension_source_scan_once(self, pipeline: str, source_path: str) -> None:
        try:
            config, paths = self._collect_config(False)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, self._tr('cannot_start_title'), str(exc))
            return

        def runner(emit_progress):
            service = ExtensionService(config, paths, runtime_manager=self._tika_runtime_manager)
            if pipeline == 'tika':
                return {
                    'pipeline': pipeline,
                    'source_path': source_path,
                    'action': 'scan_once',
                    'report': service.run_tika_scan_once(
                        source_paths=[source_path],
                        on_progress=emit_progress,
                        cancel_event=self._extension_cancel_event,
                    ),
                }
            return {
                'pipeline': pipeline,
                'source_path': source_path,
                'action': 'scan_once',
                'report': service.run_pdf_scan_once(
                    source_paths=[source_path],
                    on_progress=emit_progress,
                    cancel_event=self._extension_cancel_event,
                ),
            }

        if self._start_extension_source_task(task_key=f'row-scan:{pipeline}', pipeline=pipeline, source_path=source_path, fn=runner, on_success=self._after_extension_source_task):
            self.statusMessageChanged.emit(self._tr('extensions_task_started', action=self._tr('extensions_row_scan_once'), pipeline=self._extension_pipeline_label(pipeline)))

    def _run_extension_source_rebuild(self, pipeline: str, source_path: str) -> None:
        build_mode = self._choose_extension_source_build_mode(pipeline, source_path)
        if build_mode == 'scan_once':
            self._run_extension_source_scan_once(pipeline, source_path)
            return
        if build_mode is None:
            return
        try:
            config, paths = self._collect_config(False)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, self._tr('cannot_start_title'), str(exc))
            return

        def runner(emit_progress):
            service = ExtensionService(config, paths, runtime_manager=self._tika_runtime_manager)
            if pipeline == 'tika':
                return {
                    'pipeline': pipeline,
                    'source_path': source_path,
                    'action': 'rebuild',
                    'report': service.run_tika_full_rebuild(
                        source_paths=[source_path],
                        on_progress=emit_progress,
                        cancel_event=self._extension_cancel_event,
                    ),
                }
            return {
                'pipeline': pipeline,
                'source_path': source_path,
                'action': 'rebuild',
                'report': service.run_pdf_full_rebuild(
                    source_paths=[source_path],
                    on_progress=emit_progress,
                    cancel_event=self._extension_cancel_event,
                ),
            }

        if self._start_extension_source_task(task_key=f'row-rebuild:{pipeline}', pipeline=pipeline, source_path=source_path, fn=runner, on_success=self._after_extension_source_task):
            self.statusMessageChanged.emit(self._tr('extensions_task_started', action=self._tr('extensions_row_rebuild'), pipeline=self._extension_pipeline_label(pipeline)))

    def _run_extension_source_delete(self, pipeline: str, source_path: str) -> None:
        answer = QtWidgets.QMessageBox.question(self, self._tr('extensions_source_delete_confirm_title'), f"{pipeline.upper()} · {source_path}\n{self._tr('extensions_source_delete_confirm_body')}",
                                                defaultButton=QtWidgets.QMessageBox.StandardButton.No)
        if answer != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        try:
            config, paths = self._collect_config(False)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, self._tr('cannot_start_title'), str(exc))
            return

        def runner(_emit_progress):
            service = ExtensionService(config, paths, runtime_manager=self._tika_runtime_manager)
            if pipeline == 'tika':
                return {'pipeline': pipeline, 'source_path': source_path, 'action': 'delete', 'report': service.run_tika_delete_index(source_paths=[source_path])}
            return {'pipeline': pipeline, 'source_path': source_path, 'action': 'delete', 'report': service.run_pdf_delete_index(source_paths=[source_path])}

        if self._start_extension_source_task(task_key=f'row-delete:{pipeline}', pipeline=pipeline, source_path=source_path, fn=runner, on_success=self._after_extension_source_task):
            self.statusMessageChanged.emit(self._tr('extensions_task_started', action=self._tr('extensions_row_delete'), pipeline=self._extension_pipeline_label(pipeline)))

    def _discard_extension_source_runtime_state(self, pipeline: str, source_path: str) -> None:
        normalized = normalize_vault_path(source_path)
        if not normalized:
            return
        for key in ((pipeline, normalized), (pipeline, source_path)):
            self._extension_source_progress.pop(key, None)
            self._extension_source_summaries.pop(key, None)
            self._extension_source_buttons.pop(key, None)

    def _remove_extension_source_directory(self, pipeline: str, source_path: str) -> bool:
        normalized = normalize_vault_path(source_path)
        if not normalized:
            return False
        config = self._extension_config_for_pipeline(pipeline)
        remaining: list[ExtensionSourceDirectory] = []
        removed = False
        for source in config.source_directories:
            if normalize_vault_path(source.path).lower() == normalized.lower():
                removed = True
                continue
            remaining.append(source)
        if not removed:
            return False
        config.source_directories = remaining
        self._discard_extension_source_runtime_state(pipeline, normalized)
        return True

    def _after_extension_source_task(self, payload: object) -> None:
        if not isinstance(payload, dict):
            return
        pipeline = str(payload.get('pipeline') or 'pdf')
        source_path = normalize_vault_path(str(payload.get('source_path') or ''))
        action = str(payload.get('action') or 'rebuild')
        report = payload.get('report')
        if bool(getattr(report, 'cancelled', False)):
            message = self._show_extension_task_stopped(pipeline, report, retry_update=action == 'scan_once')
            self._set_extension_source_progress(pipeline, source_path, message)
            return
        if action == 'delete' and source_path:
            removed = self._remove_extension_source_directory(pipeline, source_path)
            if removed:
                self._persist_extension_state()
        if action == 'preflight':
            if pipeline == 'tika':
                message = self._tr('extensions_row_preflight_done_tika', files=int(getattr(report, 'total_files', 0) or 0), formats=len(tuple(getattr(report, 'enabled_formats', ()) or ())))
            else:
                message = self._tr('extensions_row_preflight_done_pdf', files=int(getattr(report, 'total_files', 0) or 0), pages=int(getattr(report, 'total_pages', 0) or 0))
        elif action == 'scan_once':
            message = self._tr('extensions_row_scan_done', files=int(getattr(report, 'indexed_files', 0) or 0), deleted=int(getattr(report, 'deleted_files', 0) or 0), skipped=int(getattr(report, 'skipped_files', 0) or 0))
        elif action == 'delete':
            message = self._tr('extensions_row_delete_done', deleted=int(getattr(report, 'deleted_files', 0) or 0), files=int(getattr(report, 'indexed_files', 0) or 0))
        else:
            indexed_files = int(getattr(report, 'indexed_files', 0) or 0)
            skipped_files = int(getattr(report, 'skipped_files', 0) or 0)
            failed_files = int(getattr(report, 'failed_files', 0) or 0)
            if indexed_files == 0 and skipped_files > 0:
                message = self._tr(
                    'extensions_row_rebuild_all_failed' if failed_files > 0 else 'extensions_row_rebuild_all_skipped',
                    skipped=skipped_files,
                )
            else:
                message = self._tr(
                    'extensions_row_rebuild_done',
                    files=indexed_files,
                    chunks=int(getattr(report, 'indexed_chunks', 0) or 0),
                    skipped=skipped_files,
                )
        message = self._append_extension_recent_issues(message, report)
        message = self._append_extension_issue_summary(message, report)
        if action != 'delete':
            self._set_extension_source_progress(pipeline, source_path, message)
        else:
            self._discard_extension_source_runtime_state(pipeline, source_path)
        self.statusMessageChanged.emit(message)
        self._append_log(message)
        # Reload only after any row-level removal has been persisted. Starting
        # the reload before the mutation can race and write the deleted source
        # back from a stale registry snapshot.
        self._request_extension_state_reload()

    def _load_extension_state(self, paths, vault_path: str, *, defer_source_summaries: bool = False) -> None:
        try:
            state = self._extension_registry.load(paths)
            self._extension_state = self._normalize_extension_registry_state(state, paths, vault_path)
            self._extension_registry.save(paths, self._extension_state)
            self._extension_state_loaded = True
        except OSError as exc:
            LOGGER.warning('Failed to load extension registry: %s', exc)
            self._extension_state_loaded = False
            self._extension_state = ExtensionRegistryState()
        if defer_source_summaries:
            # PDF/Tika source summaries may scan multiple roots. Keep startup
            # first-paint cheap and fill them in asynchronously afterwards.
            self._extension_source_summaries = {}
        else:
            self._refresh_extension_source_summaries(self._config, paths)
        if hasattr(self, 'ext_pdf_enabled_check'):
            self._apply_extension_state_to_controls()
            if not defer_source_summaries:
                self._schedule_tika_runtime_refresh()
        if defer_source_summaries:
            if self.isVisible():
                QtCore.QTimer.singleShot(
                    500,
                    lambda config=self._config, active_paths=paths: self._request_extension_source_summaries_refresh(config, active_paths),
                )
        if self._extension_task_worker is None:
            self._maybe_offer_extension_resume(paths)

    def _normalize_extension_registry_state(self, state: ExtensionRegistryState, paths, vault_path: str) -> ExtensionRegistryState:
        state.tika_config.selected_formats = self._merge_tika_format_catalog(state.tika_config.selected_formats)
        managed_sources = self._managed_extension_sources(vault_path)
        state.pdf_config.source_directories = self._normalize_extension_sources(state.pdf_config.source_directories, managed_sources)
        state.tika_config.source_directories = self._normalize_extension_sources(state.tika_config.source_directories, managed_sources)
        layout = runtime_layout(paths)
        state.snapshot.tika.runtime = replace(
            state.snapshot.tika.runtime,
            install_root=str(layout.root),
            installing=False,
            starting=False,
            running=False,
            healthy=False,
            pid=0,
        )
        state.snapshot.pdf = self._normalize_extension_pipeline_snapshot(
            pipeline='pdf',
            config_enabled=state.pdf_config.enabled,
            status=state.snapshot.pdf,
            paths=paths,
        )
        state.snapshot.tika = self._normalize_extension_pipeline_snapshot(
            pipeline='tika',
            config_enabled=state.tika_config.enabled,
            status=state.snapshot.tika,
            paths=paths,
        )
        return state

    def _normalize_extension_pipeline_snapshot(self, *, pipeline: str, config_enabled: bool, status, paths):
        build_paths = self._extension_paths_for_pipeline(pipeline, paths=paths)
        build_state = read_extension_build_state(build_paths) or {}
        lease = read_extension_build_lease(build_paths) or {}
        active_pid = int(lease.get('pid') or 0)
        active_build = bool(active_pid and is_process_alive(active_pid))
        index_state = getattr(status, 'index_state', ExtensionIndexState.NOT_BUILT)
        indexed_document_count = int(getattr(status, 'indexed_document_count', 0) or 0)
        vector_ready = bool(getattr(status, 'vector_ready', False))
        query_ready = bool(getattr(status, 'query_ready', False))
        build_in_progress = False
        build_id = str(getattr(status, 'build_id', '') or '')
        resume_available = False
        last_error = str(getattr(status, 'last_error', '') or '')
        if not config_enabled:
            return replace(
                status,
                index_state=ExtensionIndexState.DISABLED,
                build_in_progress=False,
                build_id='',
                vector_ready=False,
                query_ready=False,
                resume_available=False,
            )
        if build_state:
            build_id = str(build_state.get('build_id') or build_id)
            resume_available = bool(build_state.get('resume_available'))
            last_error = str(build_state.get('last_error') or last_error)
            build_status = str(build_state.get('status') or '').strip().lower()
            if active_build:
                build_in_progress = True
                if build_status == 'cancelling':
                    index_state = ExtensionIndexState.CANCELLING
                elif build_status == 'paused':
                    index_state = ExtensionIndexState.PAUSED
                else:
                    index_state = ExtensionIndexState.BUILDING
            else:
                build_in_progress = False
                if build_status == 'paused':
                    index_state = ExtensionIndexState.PAUSED
                elif build_status == 'resumable' or resume_available:
                    index_state = ExtensionIndexState.RESUMABLE
                else:
                    index_state = ExtensionIndexState.INTERRUPTED
            return replace(
                status,
                index_state=index_state,
                build_in_progress=build_in_progress,
                build_id=build_id,
                vector_ready=False,
                query_ready=False,
                resume_available=resume_available,
                last_error=last_error,
            )
        if index_state in {
            ExtensionIndexState.BUILDING,
            ExtensionIndexState.PAUSED,
            ExtensionIndexState.CANCELLING,
            ExtensionIndexState.INTERRUPTED,
            ExtensionIndexState.RESUMABLE,
        } or bool(getattr(status, 'build_in_progress', False)):
            index_state = ExtensionIndexState.STALE if indexed_document_count > 0 else ExtensionIndexState.NOT_BUILT
            build_id = ''
            resume_available = False
            query_ready = False
            vector_ready = False
        elif index_state == ExtensionIndexState.DISABLED:
            index_state = ExtensionIndexState.NOT_BUILT
        elif index_state == ExtensionIndexState.READY and indexed_document_count > 0 and not query_ready:
            query_ready = True
        return replace(
            status,
            index_state=index_state,
            build_in_progress=False,
            build_id=build_id,
            vector_ready=vector_ready,
            query_ready=query_ready,
            resume_available=resume_available,
            last_error=last_error,
        )

    def _maybe_offer_extension_resume(self, paths) -> None:
        if self._extension_task_worker is not None:
            return
        for pipeline in ('pdf', 'tika'):
            status = self._extension_status_for_pipeline(pipeline)
            if getattr(status, 'index_state', ExtensionIndexState.NOT_BUILT) != ExtensionIndexState.RESUMABLE:
                continue
            if not bool(getattr(status, 'resume_available', False)):
                continue
            build_paths = self._extension_paths_for_pipeline(pipeline, paths=paths)
            build_state = read_extension_build_state(build_paths)
            if not isinstance(build_state, dict):
                continue
            prompt_key = f'{paths.root}:{pipeline}:{str(build_state.get("build_id") or "")}'
            if prompt_key in self._extension_resume_prompted:
                continue
            self._extension_resume_prompted.add(prompt_key)
            QtCore.QTimer.singleShot(0, lambda p=pipeline, s=dict(build_state): self._offer_extension_resume_rebuild(p, s))
            break

    def _offer_extension_resume_rebuild(self, pipeline: str, build_state: dict[str, object]) -> None:
        if self._extension_task_worker is not None:
            return
        build_id = str(build_state.get('build_id') or '').strip()
        current_state = read_extension_build_state(self._extension_paths_for_pipeline(pipeline))
        if not isinstance(current_state, dict):
            return
        if build_id and str(current_state.get('build_id') or '').strip() != build_id:
            return
        completed_files = build_state.get('completed_files')
        completed = len(completed_files) if isinstance(completed_files, dict) else 0
        total = int(build_state.get('total') or 0)
        phase_label = self._extension_resume_phase_label(pipeline, str(build_state.get('phase') or 'parse_files'))
        answer = QtWidgets.QMessageBox.question(
            self,
            self._tr('extensions_resume_prompt_title', pipeline=self._extension_pipeline_label(pipeline)),
            self._tr(
                'extensions_resume_prompt_body',
                pipeline=self._extension_pipeline_label(pipeline),
                phase=phase_label,
                completed=completed,
                total=total,
            ),
        )
        if answer == QtWidgets.QMessageBox.StandardButton.Yes:
            self._append_log(self._tr('extensions_resume_continue', pipeline=self._extension_pipeline_label(pipeline)))
            if pipeline == 'tika':
                self.ext_tabs.setCurrentWidget(self.ext_tika_page)
            else:
                self.ext_tabs.setCurrentWidget(self.ext_pdf_page)
            self._run_extension_rebuild(resume=True, pipeline=pipeline)
            return
        build_paths = self._extension_paths_for_pipeline(pipeline)
        clear_extension_build_state(build_paths)
        release_extension_build_lease(build_paths, build_id=build_id)
        self.statusMessageChanged.emit(self._tr('extensions_resume_discarded', pipeline=self._extension_pipeline_label(pipeline)))
        self._append_log(self._tr('extensions_resume_discarded', pipeline=self._extension_pipeline_label(pipeline)))
        self._request_extension_state_reload()

    def _extension_resume_phase_label(self, pipeline: str, phase: str) -> str:
        normalized = str(phase or '').strip().lower()
        if normalized in {'prepare_runtime', 'scan_sources', 'write_store', 'write_vector', 'finalizing'}:
            return self._extension_source_stage_text(pipeline, normalized)
        if normalized == 'parse_files':
            return self._tr('extensions_progress_stage_parsing_tika' if pipeline == 'tika' else 'extensions_progress_stage_parsing_pdf')
        return self._extension_pipeline_label(pipeline)

    def _merge_tika_format_catalog(self, current_formats: list, *, full_catalog: bool = False) -> list:
        # Parsing tika-mimetypes.xml from the installed JAR costs about a second
        # on Windows. Use the bundled catalog during startup and parse the JAR
        # only when the user actually opens the format picker.
        catalog = build_tika_format_catalog(self._paths if full_catalog else None)
        return merge_tika_format_selections(current_formats, catalog)

    def _managed_extension_sources(self, active_vault: str) -> list[tuple[str, str]]:
        active_normalized = normalize_vault_path(active_vault)
        managed: list[tuple[str, str]] = []
        for path in self._collect_vault_paths(active_normalized):
            label = self._tr('extensions_current_workspace_dir') if path == active_normalized else self._tr('extensions_saved_vault_dir', name=Path(path).name or path)
            managed.append((path, label))
        return managed

    def _normalize_extension_sources(self, sources: list[ExtensionSourceDirectory], managed_sources: list[tuple[str, str]]) -> list[ExtensionSourceDirectory]:
        managed_map = {path: label for path, label in managed_sources}
        existing_managed: dict[str, ExtensionSourceDirectory] = {}
        manual_sources: list[ExtensionSourceDirectory] = []
        for source in sources:
            normalized_path = normalize_vault_path(source.path)
            if not normalized_path:
                continue
            updated = replace(source, path=normalized_path)
            if updated.managed_by_workspace:
                if normalized_path in managed_map:
                    existing_managed[normalized_path] = updated
                continue
            manual_sources.append(updated)
        normalized_sources: list[ExtensionSourceDirectory] = []
        for managed_path, managed_label in managed_sources:
            existing = existing_managed.get(managed_path)
            normalized_sources.append(
                ExtensionSourceDirectory(
                    path=managed_path,
                    state=existing.state if existing else ExtensionDirectoryState.DISABLED,
                    selected=existing.selected if existing else False,
                    source_label=managed_label,
                    last_error=existing.last_error if existing else '',
                    managed_by_workspace=True,
                )
            )
        normalized_sources.extend(manual_sources)
        return self._apply_live_source_states(normalized_sources)

    def _extension_controls_alive(self) -> bool:
        widget = getattr(self, 'ext_pdf_enabled_check', None)
        if widget is None:
            return False
        try:
            widget.objectName()
        except RuntimeError:
            return False
        return True

    def _apply_live_source_states(self, sources: list[ExtensionSourceDirectory]) -> list[ExtensionSourceDirectory]:
        normalized: list[ExtensionSourceDirectory] = []
        seen: set[str] = set()
        for source in sources:
            normalized_path = normalize_vault_path(source.path)
            if not normalized_path:
                continue
            key = normalized_path.lower()
            if key in seen:
                continue
            seen.add(key)
            candidate = replace(source, path=normalized_path)
            if not candidate.source_label:
                candidate.source_label = self._tr('extensions_current_workspace_dir') if candidate.managed_by_workspace else (Path(normalized_path).name or normalized_path)
            if not candidate.selected and candidate.state == ExtensionDirectoryState.REMOVED_CONFIRMED:
                candidate.state = ExtensionDirectoryState.REMOVED_CONFIRMED
            else:
                try:
                    exists = Path(normalized_path).exists() and Path(normalized_path).is_dir()
                except OSError:
                    exists = False
                if not exists:
                    candidate.state = ExtensionDirectoryState.MISSING_TEMPORARILY
                elif candidate.selected:
                    candidate.state = ExtensionDirectoryState.ENABLED
                else:
                    candidate.state = ExtensionDirectoryState.DISABLED
            normalized.append(candidate)
        return normalized

    def _apply_extension_state_to_controls(self) -> None:
        if not self._extension_controls_alive() or not self._extension_state_loaded:
            return
        self._extension_ui_sync = True
        try:
            self.ext_pdf_enabled_check.setChecked(self._extension_state.pdf_config.enabled)
            self.ext_tika_enabled_check.setChecked(self._extension_state.tika_config.enabled)
            self._refresh_extension_source_tables()
        finally:
            self._extension_ui_sync = False
        self._refresh_extension_overview()
        self._refresh_tika_runtime_status()
        self._refresh_tika_format_summary()
        self._refresh_extension_action_buttons()

    def _populate_extension_source_list(self, widget: QtWidgets.QListWidget, sources: list[ExtensionSourceDirectory]) -> None:
        widget.clear()
        for source in sources:
            item = QtWidgets.QListWidgetItem(self._extension_source_text(source), widget)
            item.setData(QtCore.Qt.ItemDataRole.UserRole, source.path)
            item.setData(QtCore.Qt.ItemDataRole.UserRole + 1, source.managed_by_workspace)
            item.setFlags(
                QtCore.Qt.ItemFlag.ItemIsEnabled
                | QtCore.Qt.ItemFlag.ItemIsSelectable
                | QtCore.Qt.ItemFlag.ItemIsUserCheckable
            )
            item.setCheckState(QtCore.Qt.CheckState.Checked if source.selected else QtCore.Qt.CheckState.Unchecked)
            if source.managed_by_workspace:
                font = item.font()
                font.setBold(True)
                item.setFont(font)
            if source.state in {ExtensionDirectoryState.MISSING_TEMPORARILY, ExtensionDirectoryState.REMOVED_CONFIRMED}:
                item.setForeground(QtGui.QBrush(QtGui.QColor(self._theme.colors['chip_warn_fg'])))

    def _extension_source_text(self, source: ExtensionSourceDirectory) -> str:
        label = source.source_label or (Path(source.path).name or source.path)
        suffix = ''
        if source.state == ExtensionDirectoryState.REMOVED_CONFIRMED:
            suffix = self._tr('extensions_source_state_removed')
        elif not self._extension_source_path_exists(source):
            suffix = self._tr('extensions_source_state_missing')
        elif not source.selected:
            suffix = self._tr('extensions_source_state_disabled')
        return f'{label}{(" · " + suffix) if suffix else ""}\n{source.path}'

    def _refresh_extension_overview(self) -> None:
        pdf_status, pdf_ok, pdf_warn = self._extension_pipeline_status('pdf', self._extension_state.pdf_config, self._extension_state.snapshot.pdf)
        tika_status, tika_ok, tika_warn = self._extension_pipeline_status('tika', self._extension_state.tika_config, self._extension_state.snapshot.tika)
        self.ext_pdf_chip.setText(self._tr('extensions_pdf_chip', status=pdf_status))
        self._set_chip_style(self.ext_pdf_chip, ok=pdf_ok, warn=pdf_warn)
        self.ext_tika_chip.setText(self._tr('extensions_tika_chip', status=tika_status))
        self._set_chip_style(self.ext_tika_chip, ok=tika_ok, warn=tika_warn)
        tika_count = sum(1 for item in self._extension_state.tika_config.selected_formats if item.enabled)
        self.ext_tika_formats_chip.setText(self._tr('extensions_tika_formats_chip', count=tika_count))
        self._set_chip_style(self.ext_tika_formats_chip, ok=tika_count > 0, warn=self._extension_state.tika_config.enabled and tika_count == 0)
        if hasattr(self, 'index_chip'):
            self._refresh_overview_chips()

    def _extension_pipeline_status(self, pipeline: str, config, status) -> tuple[str, bool, bool]:
        selected_sources = [item for item in config.source_directories if item.selected]
        if not config.enabled:
            return self._tr('extensions_status_not_enabled'), False, False
        if not selected_sources:
            return self._tr('extensions_status_not_configured'), False, True
        missing_sources = [item for item in selected_sources if not self._extension_source_path_exists(item)]
        if missing_sources:
            summaries = [
                self._extension_source_summaries.get((pipeline, normalize_vault_path(item.path)))
                for item in missing_sources
            ]
            known = [item for item in summaries if isinstance(item, dict)]
            if known and any(bool(item.get('has_indexed_data')) for item in known):
                return self._tr('extensions_status_missing_index_ready'), False, True
            if len(known) == len(missing_sources):
                return self._tr('extensions_status_missing_index_unready'), False, True
            return self._tr('extensions_status_missing'), False, True
        index_state = getattr(status, 'index_state', ExtensionIndexState.NOT_BUILT)
        if index_state == ExtensionIndexState.CANCELLING:
            return self._tr('extensions_status_cancelling'), False, True
        if index_state == ExtensionIndexState.PAUSED:
            return self._tr('extensions_status_paused'), False, True
        if getattr(status, 'build_in_progress', False) or index_state == ExtensionIndexState.BUILDING:
            return self._tr('extensions_status_building'), False, True
        if index_state == ExtensionIndexState.RESUMABLE:
            return self._tr('extensions_status_resumable'), False, True
        if index_state == ExtensionIndexState.INTERRUPTED:
            return self._tr('extensions_status_interrupted'), False, True
        if index_state == ExtensionIndexState.WATCHING:
            return self._tr('extensions_status_watching'), True, False
        if getattr(status, 'last_error', ''):
            return self._tr('extensions_status_error'), False, True
        if index_state == ExtensionIndexState.READY:
            if not bool(getattr(status, 'vector_ready', False)):
                return self._tr('extensions_status_ready_lexical'), False, True
            return self._tr('extensions_status_ready'), True, False
        if index_state == ExtensionIndexState.STALE:
            return self._tr('extensions_status_stale'), False, True
        return self._tr('extensions_status_not_built'), False, True

    def _refresh_tika_runtime_status(self) -> None:
        runtime = self._extension_state.snapshot.tika.runtime
        busy = self._tika_runtime_worker is not None
        if runtime.installing:
            status_text = self._tr('extensions_tika_runtime_installing')
        elif runtime.starting:
            status_text = self._tr('extensions_tika_runtime_starting')
        elif runtime.running and runtime.healthy:
            status_text = self._tr('extensions_tika_runtime_running')
        elif runtime.installed:
            status_text = self._tr('extensions_tika_runtime_ready')
        elif runtime.java_available and not runtime.jar_available:
            status_text = self._tr('extensions_tika_runtime_missing_jar')
        elif runtime.jar_available and not runtime.java_available:
            status_text = self._tr('extensions_tika_runtime_missing_java')
        else:
            status_text = self._tr('extensions_tika_runtime_uninstalled')
        self.ext_tika_runtime_status_label.setText(self._tr('extensions_tika_runtime_status_value', status=status_text))
        version_bits = [self._tr('extensions_tika_runtime_version_value', version=runtime.version or '--')]
        if runtime.pid:
            version_bits.append(self._tr('extensions_tika_runtime_process_value', pid=runtime.pid, port=runtime.port))
        self.ext_tika_runtime_version_label.setText(' · '.join(version_bits))
        root_text = self._tr('extensions_tika_runtime_root_value', path=runtime.install_root or '--')
        if runtime.last_error:
            root_text = f"{root_text}\n{self._tr('extensions_tika_runtime_error_value', error=runtime.last_error)}"
        self.ext_tika_runtime_root_label.setText(root_text)
        self.ext_tika_auto_button.setEnabled(not busy)
        self.ext_tika_redetect_button.setEnabled(not busy and not runtime.installing)
        self.ext_tika_manual_button.setToolTip(self._tr('extensions_tika_runtime_busy') if runtime.installing else '')
        self._refresh_tika_runtime_progress_ui(runtime)

    def _refresh_tika_format_summary(self) -> None:
        count = sum(1 for item in self._extension_state.tika_config.selected_formats if item.enabled)
        if count:
            self.ext_tika_formats_summary_label.setText(self._tr('extensions_tika_formats_summary_count', count=count))
        else:
            self.ext_tika_formats_summary_label.setText(self._tr('extensions_tika_formats_summary_none'))

    def _enabled_tika_format_count(self) -> int:
        return sum(1 for item in self._extension_state.tika_config.selected_formats if item.enabled)

    def _tika_runtime_desired(self) -> bool:
        return self._extension_state.tika_config.enabled and self._enabled_tika_format_count() > 0

    def _update_tika_runtime_snapshot(
        self,
        runtime: TikaRuntimeStatus,
        *,
        persist: bool = False,
        announce_key: str | None = None,
        sync_tika_sidecar: bool = False,
    ) -> None:
        self._extension_state.snapshot.tika.runtime = runtime
        if persist:
            self._persist_extension_state(announce_key=announce_key, sync_tika_sidecar=sync_tika_sidecar)
            return
        self._refresh_extension_overview()
        self._refresh_tika_runtime_status()

    def _append_extension_recent_issues(self, message: str, report: object) -> str:
        recent_issues = tuple(str(item) for item in (getattr(report, 'recent_issues', ()) or ()) if str(item).strip())
        if not recent_issues:
            return message
        summary = ' / '.join(recent_issues[:3])
        return f"{message}\n{self._tr('extensions_progress_recent_issue', reason=summary)}"

    def _append_extension_issue_summary(self, message: str, report: object) -> str:
        regrouped_files = int(getattr(report, 'regrouped_files', 0) or 0)
        oversized_skipped_files = int(getattr(report, 'oversized_skipped_files', 0) or 0)
        issue_log_path = str(getattr(report, 'issue_log_path', '') or '').strip()
        detail_lines: list[str] = []
        if regrouped_files > 0:
            detail_lines.append(self._tr('extensions_issue_summary_regrouped', count=regrouped_files))
        if oversized_skipped_files > 0:
            detail_lines.append(self._tr('extensions_issue_summary_skipped', count=oversized_skipped_files))
        if issue_log_path:
            detail_lines.append(self._tr('extensions_issue_summary_log_path', path=issue_log_path))
        if not detail_lines:
            return message
        return '\n'.join([message, *detail_lines])

    def _refresh_tika_runtime_progress_ui(self, runtime: TikaRuntimeStatus) -> None:
        payload = self._tika_runtime_install_progress
        visible = bool(runtime.installing or payload)
        self.ext_tika_runtime_progress_label.setVisible(visible)
        self.ext_tika_runtime_progress_bar.setVisible(visible)
        self.ext_tika_runtime_progress_detail_label.setVisible(visible)
        if not visible:
            self.ext_tika_runtime_progress_label.clear()
            self.ext_tika_runtime_progress_detail_label.clear()
            self.ext_tika_runtime_progress_bar.setRange(0, 100)
            self.ext_tika_runtime_progress_bar.setValue(0)
            return
        self.ext_tika_runtime_progress_label.setText(self._tika_runtime_progress_summary(payload, runtime))
        self.ext_tika_runtime_progress_detail_label.setText(self._tika_runtime_progress_detail(payload, runtime))
        self._apply_tika_runtime_progress_bar(payload)

    def _tika_runtime_progress_summary(self, payload: dict[str, object] | None, runtime: TikaRuntimeStatus) -> str:
        stage_key = self._tika_runtime_progress_stage_key(str((payload or {}).get('stage') or ''))
        stage_text = self._tr(stage_key)
        if runtime.installing:
            return self._tr('extensions_tika_runtime_progress_stage_value', stage=stage_text)
        if payload and str(payload.get('stage') or '') == 'done':
            return self._tr('extensions_tika_runtime_progress_stage_value', stage=self._tr('extensions_tika_runtime_progress_complete'))
        if payload and str(payload.get('stage') or '') == 'failed':
            return self._tr('extensions_tika_runtime_progress_stage_value', stage=self._tr('extensions_tika_runtime_progress_failed'))
        return self._tr('extensions_tika_runtime_progress_stage_value', stage=stage_text)

    def _tika_runtime_progress_detail(self, payload: dict[str, object] | None, runtime: TikaRuntimeStatus) -> str:
        payload = payload or {}
        detail_lines: list[str] = []
        item_name = self._tika_runtime_progress_item_name(str(payload.get('stage') or ''))
        if item_name:
            detail_lines.append(self._tr('extensions_tika_runtime_progress_item_value', name=item_name))
        downloaded = int(payload.get('downloaded') or 0)
        total = int(payload.get('total') or 0)
        if total > 0:
            detail_lines.append(
                self._tr(
                    'extensions_tika_runtime_progress_bytes_value',
                    downloaded=format_bytes(downloaded),
                    total=format_bytes(total),
                )
            )
        detail = str(payload.get('detail') or '').strip()
        if detail:
            detail_lines.append(detail)
        install_target = runtime.install_root or str(runtime_layout(self._paths).root)
        detail_lines.append(self._tr('extensions_tika_runtime_progress_target_value', path=install_target))
        return '\n'.join(detail_lines)

    def _apply_tika_runtime_progress_bar(self, payload: dict[str, object] | None) -> None:
        payload = payload or {}
        total = int(payload.get('total') or 0)
        downloaded = int(payload.get('downloaded') or 0)
        stage = str(payload.get('stage') or '')
        if stage in {'done'}:
            self.ext_tika_runtime_progress_bar.setRange(0, 100)
            self.ext_tika_runtime_progress_bar.setValue(100)
            return
        if stage in {'failed'}:
            self.ext_tika_runtime_progress_bar.setRange(0, 100)
            self.ext_tika_runtime_progress_bar.setValue(0)
            return
        if total > 0:
            percent = max(0, min(int(round((downloaded / total) * 100.0)), 100))
            self.ext_tika_runtime_progress_bar.setRange(0, 100)
            self.ext_tika_runtime_progress_bar.setValue(percent)
            return
        self.ext_tika_runtime_progress_bar.setRange(0, 0)

    def _tika_runtime_progress_stage_key(self, stage: str) -> str:
        normalized = str(stage or '').strip().lower()
        mapping = {
            'prepare': 'extensions_tika_runtime_progress_prepare',
            'download_jar': 'extensions_tika_runtime_progress_download_jar',
            'download_jre': 'extensions_tika_runtime_progress_download_jre',
            'extract_jre': 'extensions_tika_runtime_progress_extract_jre',
            'done': 'extensions_tika_runtime_progress_complete',
            'failed': 'extensions_tika_runtime_progress_failed',
        }
        return mapping.get(normalized, 'extensions_tika_runtime_progress_prepare')

    def _tika_runtime_progress_item_name(self, stage: str) -> str:
        normalized = str(stage or '').strip().lower()
        if normalized == 'download_jar':
            return 'tika-server-standard-3.2.3.jar'
        if normalized == 'download_jre':
            return 'jre.zip'
        return ''

    def _start_tika_runtime_worker(self, *, fn, on_success, on_failure_message_key: str) -> bool:
        if self._tika_runtime_worker is not None:
            self.statusMessageChanged.emit(self._tr('extensions_tika_runtime_busy'))
            return False
        worker = FunctionWorker(fn=fn)
        self._tika_runtime_worker = worker
        self._tika_runtime_worker_mode = 'task'
        worker.succeeded.connect(on_success)
        worker.failed.connect(lambda message, tb, key=on_failure_message_key: self._handle_tika_runtime_worker_failure(key, message, tb))
        worker.finished.connect(self._on_tika_runtime_worker_finished)
        worker.start()
        return True

    def _start_tika_runtime_progress_worker(self, *, fn, on_success, on_failure_message_key: str) -> bool:
        if self._tika_runtime_worker is not None:
            self.statusMessageChanged.emit(self._tr('extensions_tika_runtime_busy'))
            return False
        worker = ProgressFunctionWorker(fn=fn)
        self._tika_runtime_worker = worker
        self._tika_runtime_worker_mode = 'install'
        worker.progress.connect(self._handle_tika_runtime_install_progress)
        worker.succeeded.connect(on_success)
        worker.failed.connect(lambda message, tb, key=on_failure_message_key: self._handle_tika_runtime_worker_failure(key, message, tb))
        worker.finished.connect(self._on_tika_runtime_worker_finished)
        worker.start()
        return True

    def _on_tika_runtime_worker_finished(self) -> None:
        self._tika_runtime_worker = None
        self._tika_runtime_worker_mode = None
        self._refresh_tika_runtime_status()

    def _handle_tika_runtime_worker_failure(self, message_key: str, message: str, traceback_text: str) -> None:
        LOGGER.error('Tika runtime worker failed: %s\n%s', message, traceback_text)
        detected = detect_tika_runtime(self._paths)
        runtime = replace(detected, last_error=message)
        if self._tika_runtime_worker_mode == 'install':
            self._tika_runtime_install_progress = {'stage': 'failed', 'detail': message}
        self._update_tika_runtime_snapshot(runtime, persist=True, sync_tika_sidecar=False)
        self.statusMessageChanged.emit(self._tr(message_key, error=message))
        self._append_log(self._tr(message_key, error=message))

    def _handle_tika_runtime_install_progress(self, payload: object) -> None:
        if not isinstance(payload, dict):
            return
        self._tika_runtime_install_progress = dict(payload)
        self._refresh_tika_runtime_status()

    def _schedule_tika_runtime_refresh(self, _checked: bool = False, *, start_if_desired: bool = True) -> None:
        if self._tika_runtime_worker is not None:
            return
        if not self._start_tika_runtime_worker(
            fn=lambda: self._tika_runtime_manager.status(self._paths),
            on_success=lambda runtime, start=start_if_desired: self._handle_tika_runtime_refresh_success(runtime, start_if_desired=start),
            on_failure_message_key='extensions_tika_runtime_detect_failed',
        ):
            return

    def _handle_tika_runtime_refresh_success(self, runtime: TikaRuntimeStatus, *, start_if_desired: bool) -> None:
        if not self._extension_controls_alive():
            return
        runtime = replace(runtime, installing=False, starting=False)
        self._update_tika_runtime_snapshot(runtime, persist=True, sync_tika_sidecar=False)
        if start_if_desired:
            self._sync_tika_sidecar_desired_state()

    def _component_source(self, title):
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle(title)
        box.setText('Download and disk estimates · Mirrors retry automatically, then use the original source.'
                    if self._language_code.startswith('en') else '标题为预计下载量和磁盘占用。镜像失败会自动换源，最后尝试官方源。')
        mirror = box.addButton(self._tr('runtime_source_mirror'), QtWidgets.QMessageBox.ButtonRole.AcceptRole)
        official = box.addButton(self._tr('runtime_source_official'), QtWidgets.QMessageBox.ButtonRole.ActionRole)
        box.addButton(self._tr('cancel'), QtWidgets.QMessageBox.ButtonRole.RejectRole)
        box.exec()
        return 'mirror' if box.clickedButton() is mirror else 'official' if box.clickedButton() is official else None

    def _install_tika_runtime_requested(self, _checked: bool = False) -> None:
        source = self._component_source('Tika + Java · ~120 MB ↓ · ~300 MB 💾')
        if not source:
            return
        runtime = replace(self._extension_state.snapshot.tika.runtime, installing=True, starting=False, running=False, healthy=False, last_error='')
        self._tika_runtime_install_progress = {'stage': 'prepare', 'detail': self._tr('extensions_tika_runtime_install_started')}
        self._update_tika_runtime_snapshot(runtime, persist=True, sync_tika_sidecar=False)
        started = self._start_tika_runtime_progress_worker(
            fn=lambda emit_progress: install_tika_runtime(self._paths, progress_callback=emit_progress, download_source=source),
            on_success=self._handle_tika_runtime_install_success,
            on_failure_message_key='extensions_tika_runtime_install_failed',
        )
        if started:
            self.statusMessageChanged.emit(self._tr('extensions_tika_runtime_install_started'))
        else:
            refreshed = replace(runtime, installing=False)
            self._update_tika_runtime_snapshot(refreshed, persist=True, sync_tika_sidecar=False)

    def _handle_tika_runtime_install_success(self, runtime: TikaRuntimeStatus) -> None:
        self._tika_runtime_install_progress = {'stage': 'done', 'detail': self._tr('extensions_tika_runtime_install_ready')}
        runtime = replace(runtime, installing=False, last_error='')
        self._update_tika_runtime_snapshot(runtime, persist=True, announce_key='extensions_tika_runtime_install_ready', sync_tika_sidecar=False)
        self._sync_tika_sidecar_desired_state()

    def _show_tika_manual_install_dialog(self, _checked: bool = False) -> None:
        context = build_manual_install_context(self._paths)
        message = self._tr(
            'extensions_tika_manual_install_body',
            install_root=context['install_root'],
            jre_url=context['jre_url'],
            tika_url=context['tika_url'],
        )
        QtWidgets.QApplication.clipboard().setText(message)
        QtWidgets.QMessageBox.information(self, self._tr('extensions_tika_manual_install_title'), message)
        self.statusMessageChanged.emit(self._tr('extensions_tika_manual_install_copied'))

    def _sync_tika_sidecar_desired_state(self) -> None:
        runtime = self._extension_state.snapshot.tika.runtime
        desired = self._tika_runtime_desired()
        if not desired:
            if runtime.running or runtime.starting:
                self._stop_tika_sidecar(announce_key='extensions_tika_runtime_stopped')
            return
        if runtime.installing or runtime.starting or runtime.running:
            return
        if not runtime.installed:
            return
        self._request_tika_sidecar_start()

    def _request_tika_sidecar_start(self) -> None:
        runtime = replace(self._extension_state.snapshot.tika.runtime, starting=True, last_error='')
        self._update_tika_runtime_snapshot(runtime, persist=True, sync_tika_sidecar=False)
        started = self._start_tika_runtime_worker(
            fn=lambda: self._tika_runtime_manager.ensure_started(self._paths),
            on_success=self._handle_tika_sidecar_start_success,
            on_failure_message_key='extensions_tika_runtime_start_failed',
        )
        if started:
            self.statusMessageChanged.emit(self._tr('extensions_tika_runtime_starting_notice'))
        else:
            refreshed = replace(runtime, starting=False)
            self._update_tika_runtime_snapshot(refreshed, persist=True, sync_tika_sidecar=False)

    def _handle_tika_sidecar_start_success(self, runtime: TikaRuntimeStatus) -> None:
        runtime = replace(runtime, starting=False, installing=False, last_error='')
        self._update_tika_runtime_snapshot(runtime, persist=True, announce_key='extensions_tika_runtime_running_notice', sync_tika_sidecar=False)

    def _stop_tika_sidecar(self, *, announce_key: str | None = None) -> None:
        self._tika_runtime_manager.stop()
        runtime = replace(detect_tika_runtime(self._paths), last_error='')
        self._update_tika_runtime_snapshot(runtime, persist=True, announce_key=announce_key, sync_tika_sidecar=False)

    def _handle_extension_stop_action(self, _checked: bool = False) -> None:
        runtime = self._extension_state.snapshot.tika.runtime
        if self._extension_task_worker is not None:
            if self._extension_stop_pending():
                return
            if self._extension_cancel_event is not None:
                self._extension_cancel_event.set()
            pipeline = 'tika' if isinstance(self._extension_task_key, str) and ':tika' in self._extension_task_key else 'pdf'
            status = self._extension_status_for_pipeline(pipeline)
            status.index_state = ExtensionIndexState.CANCELLING
            status.build_in_progress = True
            self._extension_global_progress = {
                **(self._extension_global_progress or {}),
                'pipeline': pipeline,
                'stage_status': 'cancelling',
                'recent_issue': '',
                'heartbeat_only': False,
                'watchdog_stalled': False,
                'close_safe': False,
            }
            if self._extension_active_source_key is not None:
                self._set_extension_source_progress(
                    *self._extension_active_source_key, self._tr('extensions_status_cancelling')
                )
            self._refresh_extension_overview()
            self._refresh_extension_action_buttons()
            self._refresh_extension_global_progress_ui()
            self.statusMessageChanged.emit(self._tr('extensions_task_cancel_requested'))
            self._append_log(self._tr('extensions_task_cancel_requested'))
            return
        if runtime.running or runtime.starting:
            self._stop_tika_sidecar(announce_key='extensions_tika_runtime_stopped')
            return
        self.statusMessageChanged.emit(self._tr('extensions_stop_noop'))

    def _cancel_runtime_probe_workers(self) -> None:
        self._runtime_repair_prepare_token += 1
        for attr in ('_runtime_repair_prepare_worker', '_runtime_refresh_worker', '_runtime_verify_worker'):
            worker = getattr(self, attr, None)
            if worker is not None:
                try:
                    worker.cancel()
                except Exception:
                    pass
                setattr(self, attr, None)
        self._runtime_repair_pending_component = ''

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self._closing = True
        self._cancel_runtime_probe_workers()
        self._stop_runtime_install_progress_monitor(clear_ui=False)
        super().closeEvent(event)

    def shutdown_extension_runtimes(self) -> None:
        self._closing = True
        self._cancel_runtime_probe_workers()
        self._stop_runtime_install_progress_monitor(clear_ui=False)
        workers = list(self._md_watch_workers.values())
        for worker in workers:
            try:
                worker.stop()
            except Exception:
                pass
        deadline = time.monotonic() + 8.0
        for worker in workers:
            try:
                remaining = max(deadline - time.monotonic(), 0.0)
                if not worker.wait(timeout=remaining):
                    LOGGER.warning('Live-watch worker did not exit during application shutdown.')
            except Exception:
                LOGGER.debug('Unable to wait for live-watch worker during shutdown.', exc_info=True)
        self._md_watch_workers.clear()
        self._md_watch_modes.clear()
        self._md_watch_stopping.clear()
        self._refresh_markdown_watch_state()
        try:
            self._tika_runtime_manager.shutdown()
        finally:
            runtime = replace(detect_tika_runtime(self._paths), last_error='')
            self._update_tika_runtime_snapshot(runtime, persist=True, sync_tika_sidecar=False)

    def _on_pdf_enabled_toggled(self, checked: bool) -> None:
        if self._extension_ui_sync:
            return
        self._extension_state.pdf_config.enabled = bool(checked)
        self._persist_extension_state(announce_key='extensions_config_saved')

    def _on_tika_enabled_toggled(self, checked: bool) -> None:
        if self._extension_ui_sync:
            return
        self._extension_state.tika_config.enabled = bool(checked)
        self._persist_extension_state(announce_key='extensions_config_saved')
        self._schedule_tika_runtime_refresh()

    def _add_extension_source_directory(self, pipeline: str) -> None:
        directory = QtWidgets.QFileDialog.getExistingDirectory(self, self._tr('extensions_add_dir'), str(Path.home()))
        if not directory:
            return
        normalized = normalize_vault_path(directory)
        if not normalized:
            return
        config = self._extension_config_for_pipeline(pipeline)
        for index, source in enumerate(config.source_directories):
            if normalize_vault_path(source.path).lower() == normalized.lower():
                config.source_directories[index] = replace(source, selected=True, state=ExtensionDirectoryState.ENABLED, last_error='')
                break
        else:
            config.source_directories.append(
                ExtensionSourceDirectory(
                    path=normalized,
                    state=ExtensionDirectoryState.ENABLED,
                    selected=True,
                    source_label=Path(normalized).name or normalized,
                )
            )
        self._persist_extension_state(announce_key='extensions_config_saved')

    def _extension_config_for_pipeline(self, pipeline: str):
        if pipeline == 'pdf':
            return self._extension_state.pdf_config
        if pipeline == 'tika':
            return self._extension_state.tika_config
        raise ValueError(f'Unsupported extension pipeline: {pipeline}')

    def _handle_extension_source_table_item_changed(self, pipeline: str, item: QtWidgets.QTableWidgetItem) -> None:
        if self._extension_ui_sync or item.column() != 0:
            return
        raw_path = str(item.data(QtCore.Qt.ItemDataRole.UserRole) or '').strip()
        normalized = normalize_vault_path(raw_path)
        if not normalized:
            return
        config = self._extension_config_for_pipeline(pipeline)
        target_index = None
        for index, source in enumerate(config.source_directories):
            if normalize_vault_path(source.path).lower() == normalized.lower():
                target_index = index
                break
        if target_index is None:
            return
        source = config.source_directories[target_index]
        new_selected = item.checkState() == QtCore.Qt.CheckState.Checked
        if new_selected == source.selected:
            return
        if not new_selected:
            box = QtWidgets.QMessageBox(self)
            box.setIcon(QtWidgets.QMessageBox.Icon.Question)
            box.setWindowTitle(self._tr('extensions_source_remove_confirm_title'))
            box.setText(self._tr('extensions_source_remove_confirm_body'))
            keep_button = box.addButton(self._tr('extensions_source_unselect_keep'), QtWidgets.QMessageBox.ButtonRole.AcceptRole)
            clear_button = box.addButton(self._tr('extensions_source_unselect_delete'), QtWidgets.QMessageBox.ButtonRole.DestructiveRole)
            cancel_button = box.addButton(self._tr('extensions_source_unselect_cancel'), QtWidgets.QMessageBox.ButtonRole.RejectRole)
            box.exec()
            clicked = box.clickedButton()
            if clicked == cancel_button or clicked is None:
                self._extension_ui_sync = True
                try:
                    item.setCheckState(QtCore.Qt.CheckState.Checked)
                finally:
                    self._extension_ui_sync = False
                return
            if clicked == clear_button:
                config.source_directories[target_index] = replace(source, selected=False, state=ExtensionDirectoryState.REMOVED_CONFIRMED)
                self._set_extension_source_progress(pipeline, normalized, self._tr('extensions_progress_pending_cleanup'))
            else:
                config.source_directories[target_index] = replace(source, selected=False, last_error='')
                self._set_extension_source_progress(pipeline, normalized, self._tr('extensions_source_state_unselected_kept'))
        else:
            config.source_directories[target_index] = replace(source, selected=True, state=ExtensionDirectoryState.ENABLED, last_error='')
            self._set_extension_source_progress(pipeline, normalized, self._tr('extensions_progress_idle'))
        self._persist_extension_state(announce_key='extensions_config_saved')

    def _open_tika_format_dialog(self) -> None:
        self._extension_state.tika_config.selected_formats = self._merge_tika_format_catalog(
            self._extension_state.tika_config.selected_formats,
            full_catalog=True,
        )
        dialog = TikaFormatDialog(
            selections=self._extension_state.tika_config.selected_formats,
            language_code=self._language_code,
            parent=self,
        )
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        self._extension_state.tika_config.selected_formats = dialog.selected_formats()
        self._persist_extension_state(announce_key='extensions_tika_formats_saved')
        self._schedule_tika_runtime_refresh()

    def _persist_extension_state(self, *, announce_key: str | None = None, sync_tika_sidecar: bool = True) -> None:
        try:
            self._extension_registry.save(self._paths, self._extension_state)
        except OSError as exc:
            QtWidgets.QMessageBox.critical(self, self._tr('save_failed_title'), str(exc))
            return
        self._apply_extension_state_to_controls()
        self._request_extension_source_summaries_refresh(self._config, self._paths)
        if announce_key:
            self.statusMessageChanged.emit(self._tr(announce_key))
            self._append_log(self._tr(announce_key))
        if sync_tika_sidecar:
            self._sync_tika_sidecar_desired_state()

    def _ensure_vector_runtime_ready(self, config: AppConfig) -> bool:
        message = runtime_dependency_issue(config)
        if not message:
            return True
        self._append_log(message, focus_log=True)
        if not self._show_runtime_guidance_from_error(message):
            self._show_runtime_install_guidance(self._normalize_device_code(getattr(config, 'vector_device', 'auto')), extra_detail=message)
        return False
    def _show_runtime_install_guidance(self, requested_device: str, *, extra_detail: str = '') -> None:
        context = runtime_guidance_context(
            self.runtime_combo.currentText().strip() or 'torch',
            requested_device,
            force_refresh=True,
            extra_detail=extra_detail,
            runtime_root=self._active_runtime_target_dir(),
        )
        LOGGER.info('Opening runtime guidance dialog: requested_device=%s busy=%s watch_active=%s runtime_complete=%s.', requested_device, self._busy, self._watch_active, context.get('runtime_complete'))
        self.statusMessageChanged.emit(self._tr('status_runtime_guidance_opened'))
        dialog = RuntimeGuidanceDialog(language_code=self._language_code, theme=self._theme, context=context, parent=self)
        dialog.exec()
    def _show_runtime_guidance_from_error(self, message: str) -> bool:
        text_value = str(message or '').strip()
        if not text_value:
            return False
        if '当前还不能开始本地语义建库或向量查询。' not in text_value and 'Local semantic' not in text_value:
            return False
        requested = self._current_device_value() if hasattr(self, 'device_combo') else self._normalize_device_code(getattr(self._config, 'vector_device', 'auto'))
        if requested not in {'auto', 'gpu', 'cuda'}:
            requested = 'auto'
        baseline = runtime_guidance_context(
            self.runtime_combo.currentText().strip() or 'torch',
            requested,
            force_refresh=True,
            runtime_root=self._active_runtime_target_dir(),
        )
        baseline_text = str(baseline.get('plain_text') or '').strip()
        extra_detail = ''
        if baseline_text and text_value.startswith(baseline_text):
            extra_detail = text_value[len(baseline_text):].strip()
        elif text_value != baseline_text:
            extra_detail = text_value
        self._show_runtime_install_guidance(requested, extra_detail=extra_detail)
        return True

    def _current_runtime_repair_context(self, *, force_refresh: bool = False, extra_detail: str = '') -> dict[str, object]:
        requested = self._current_device_value() if hasattr(self, 'device_combo') else self._normalize_device_code(getattr(self._config, 'vector_device', 'auto'))
        acceleration_payload = None if force_refresh else (dict(self._acceleration_payload or {}) or None)
        return runtime_guidance_context(
            self.runtime_combo.currentText().strip() or 'torch',
            requested,
            force_refresh=force_refresh,
            extra_detail=extra_detail,
            acceleration_payload=acceleration_payload,
            runtime_root=self._active_runtime_target_dir(),
        )

    def _powershell_executable(self) -> str | None:
        for candidate in ('pwsh.exe', 'powershell.exe'):
            resolved = shutil.which(candidate)
            if resolved:
                return resolved
        return None

    def _powershell_literal(self, value: str | Path) -> str:
        return "'" + str(value).replace("'", "''") + "'"

    def _download_logs_dir(self, paths) -> Path:
        target = Path(paths.logs_dir) / 'downloads'
        target.mkdir(parents=True, exist_ok=True)
        return target

    def _append_download_log_entries(
        self,
        messages: list[str] | tuple[str, ...],
        *,
        focus_log: bool = False,
        mirror_to_ui: bool = True,
    ) -> None:
        if not messages:
            return
        log_path = self._download_log_path
        timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
        lines: list[str] = []
        ui_lines: list[str] = []
        for raw_message in messages:
            for chunk in str(raw_message or '').splitlines():
                text_value = chunk.strip()
                if not text_value:
                    continue
                lines.append(f'[{timestamp}] {text_value}')
                ui_lines.append(text_value)
        if not lines:
            return
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open('a', encoding='utf-8') as handle:
                handle.write('\n'.join(lines) + '\n')
        if mirror_to_ui:
            for index, text_value in enumerate(ui_lines):
                self._append_log(text_value, focus_log=focus_log and index == len(ui_lines) - 1)

    def _create_download_log_file(
        self,
        *,
        paths,
        label_key: str,
        model_name: str,
        target_dir: Path,
        download_source: str,
        kind: str,
    ) -> Path:
        timestamp = time.strftime('%Y%m%d-%H%M%S')
        safe_name = target_dir.name or kind
        log_path = self._download_logs_dir(paths) / f'{kind}-{safe_name}-{timestamp}.log'
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text('', encoding='utf-8')
        self._download_log_path = log_path
        self._append_download_log_entries(
            [
                self._tr('download_log_task', task=self._tr(label_key)),
                self._tr('download_log_model', model=model_name),
                self._tr('download_log_data_root', path=str(paths.global_root)),
                self._tr('download_log_target', path=str(target_dir)),
                self._tr('download_log_source', source=self._tr(f'model_source_{download_source}')),
                self._tr('download_log_terminal_hint'),
            ],
        )
        return log_path

    def _download_worker_start_timeout_seconds(self) -> float:
        return 15.0

    def _download_worker_sample_interval_seconds(self) -> float:
        return 5.0

    def _download_worker_stall_timeout_seconds(self) -> float:
        return 90.0

    def _download_sidecar_paths(self, log_path: Path) -> tuple[Path, Path]:
        return log_path.with_suffix('.pid'), log_path.with_suffix('.result.json')

    def _build_download_worker_command(
        self,
        *,
        kind: str,
        runtime: str = 'torch',
        repo_id: str,
        target_dir: Path,
        hf_home_dir: Path,
        download_source: str,
        log_path: Path,
        pid_path: Path,
        result_path: Path,
        local_files_only: bool,
    ) -> list[str]:
        command = [
            '--download-worker',
            '--download-kind', str(kind),
            '--download-runtime', runtime,
            '--repo-id', str(repo_id),
            '--target-dir', str(target_dir),
            '--hf-home', str(hf_home_dir),
            '--source', str(download_source),
            '--log-path', str(log_path),
            '--pid-path', str(pid_path),
            '--result-path', str(result_path),
        ]
        if local_files_only:
            command.append('--local-files-only')
        executable = str(Path(sys.executable).resolve())
        if getattr(sys, 'frozen', False):
            return [executable, *command]
        return [executable, '-m', 'omniclip_rag.app_entry.desktop', *command]

    def _launch_download_log_terminal(self, *, log_path: Path, title: str, worker_command: list[str] | None = None) -> subprocess.Popen | None:
        powershell = self._powershell_executable()
        script = (
            "$OutputEncoding = [System.Text.Encoding]::UTF8; "
            "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
            f"$Host.UI.RawUI.WindowTitle = {self._powershell_literal(title)}; "
        )
        if worker_command:
            worker_line = ' '.join(self._powershell_literal(part) for part in worker_command)
            script += (
                "Write-Host 'Caelune download worker'; "
                "Write-Host 'Closing this window will stop the current download.'; "
                f"& {worker_line}; "
                "$exitCode = $LASTEXITCODE; "
                "Write-Host ''; "
                "Write-Host ('Download worker exited with code {0}. You can close this window.' -f $exitCode)"
            )
        else:
            script += (
                f"$logPath = {self._powershell_literal(log_path)}; "
                "if (-not (Test-Path -LiteralPath $logPath)) { New-Item -ItemType File -Force -Path $logPath | Out-Null }; "
                "Write-Host 'Caelune download log'; "
                "Write-Host 'Press Ctrl+C to stop following; the download itself keeps running in the app.'; "
                "Get-Content -LiteralPath $logPath -Encoding UTF8 -Tail 20 -Wait"
            )
        creationflags = getattr(subprocess, 'CREATE_NEW_CONSOLE', 0)
        use_windows_job_spawn = os.name == 'nt' and subprocess.Popen is _REAL_SUBPROCESS_POPEN
        if not powershell:
            if not worker_command:
                self._append_log(self._tr('download_terminal_unavailable', path=str(log_path)))
                return None
            self._append_log(self._tr('download_terminal_unavailable', path=str(log_path)))
            try:
                if use_windows_job_spawn:
                    return _spawn_download_process_in_job(
                        worker_command,
                        cwd=str(Path.cwd()),
                        creationflags=creationflags,
                    )
                return subprocess.Popen(
                    worker_command,
                    cwd=str(Path.cwd()),
                    creationflags=creationflags,
                )
            except Exception as exc:
                self._append_log(self._tr('download_terminal_launch_failed', error=str(exc), path=str(log_path)), focus_log=False)
                return None
        try:
            command = [powershell, '-NoExit', '-Command', script]
            if worker_command and use_windows_job_spawn:
                return _spawn_download_process_in_job(
                    command,
                    cwd=str(Path.cwd()),
                    creationflags=creationflags,
                )
            return subprocess.Popen(
                command,
                cwd=str(Path.cwd()),
                creationflags=creationflags,
            )
        except Exception as exc:
            self._append_log(self._tr('download_terminal_launch_failed', error=str(exc), path=str(log_path)), focus_log=False)
            return None

    def _clear_download_sidecar_files(self, *paths: Path) -> None:
        for path in paths:
            try:
                if path.exists():
                    path.unlink()
            except Exception:
                continue

    def _directory_bytes(self, path: Path) -> int:
        if not path.exists():
            return 0
        if path.is_file():
            try:
                return int(path.stat().st_size)
            except OSError:
                return 0
        total = 0
        for child in path.rglob('*'):
            try:
                if child.is_file():
                    total += int(child.stat().st_size)
            except OSError:
                continue
        return total

    def _strip_download_log_prefix(self, line: str) -> str:
        text_value = str(line or '').strip()
        if text_value.startswith('['):
            closing = text_value.find('] ')
            if closing > 0:
                return text_value[closing + 2:].strip()
        return text_value

    def _is_download_heartbeat_line(self, line: str) -> bool:
        return str(line or '').strip().startswith('下载心跳：')

    def _is_download_status_line(self, line: str) -> bool:
        text_value = str(line or '').strip()
        if not text_value:
            return False
        if text_value.startswith('Traceback'):
            return False
        if text_value.startswith('File "'):
            return False
        return True

    def _tail_download_log_updates(self, state: _DownloadTaskState) -> bool:
        if not state.log_path.exists():
            return False
        try:
            with state.log_path.open('r', encoding='utf-8') as handle:
                handle.seek(state.log_offset)
                chunk = handle.read()
                state.log_offset = handle.tell()
        except Exception:
            return False
        lines = [self._strip_download_log_prefix(line) for line in chunk.splitlines() if self._strip_download_log_prefix(line)]
        has_material_progress = False
        for line in lines:
            if not self._is_download_heartbeat_line(line):
                has_material_progress = True
            self._append_log(line, focus_log=False)
        if lines:
            last_status_line = next((line for line in reversed(lines) if self._is_download_status_line(line)), '')
            if last_status_line:
                self.statusMessageChanged.emit(last_status_line)
        return has_material_progress

    def _read_download_worker_pid(self, state: _DownloadTaskState) -> int | None:
        if state.worker_pid:
            return state.worker_pid
        try:
            if not state.pid_path.exists():
                return None
            state.worker_pid = int(state.pid_path.read_text(encoding='utf-8').strip())
        except Exception:
            return None
        return state.worker_pid

    def _read_download_worker_result(self, state: _DownloadTaskState) -> dict[str, object] | None:
        if not state.result_path.exists():
            return None
        try:
            payload = json.loads(state.result_path.read_text(encoding='utf-8'))
        except Exception:
            return None
        if not isinstance(payload, dict):
            return None
        pid = payload.get('pid')
        if state.worker_pid is None and isinstance(pid, int) and pid > 0:
            state.worker_pid = pid
        return payload

    def _is_download_worker_alive(self, pid: int) -> bool:
        if int(pid or 0) <= 0:
            return False
        state = getattr(self, '_download_task_state', None)
        if (
            state is not None
            and state.launcher_process is not None
            and getattr(state.launcher_process, 'pid', None) == int(pid)
        ):
            return state.launcher_process.poll() is None
        if os.name != 'nt':
            try:
                os.kill(int(pid), 0)
            except OSError:
                return False
            return True
        job_handle = state.worker_job_handle if state is not None else None
        return _is_windows_pid_alive(int(pid), job_handle=job_handle)

    def _terminate_download_worker(self, state: _DownloadTaskState) -> bool:
        if os.name == 'nt':
            job_handle = getattr(state, 'worker_job_handle', None)
            if job_handle:
                stopped = _terminate_download_worker_job(job_handle)
                state.worker_job_handle = None
                launcher = getattr(state, 'launcher_process', None)
                if launcher is not None and launcher.poll() is None:
                    try:
                        launcher.wait(timeout=1.0)
                    except Exception:
                        stopped = False
                if not stopped:
                    LOGGER.warning('Failed to confirm termination of download worker JobObject.')
                return stopped

            worker_pid = self._read_download_worker_pid(state)
            launcher = getattr(state, 'launcher_process', None)
            launcher_stopped = True
            if launcher is not None:
                try:
                    if launcher.poll() is None:
                        launcher.terminate()
                        try:
                            launcher.wait(timeout=3.0)
                        except subprocess.TimeoutExpired:
                            launcher.kill()
                            launcher.wait(timeout=2.0)
                    launcher_stopped = launcher.poll() is not None
                except Exception:
                    LOGGER.warning('Failed to terminate download launcher process via handle.')
                    launcher_stopped = False

            launcher_pid = getattr(launcher, 'pid', None) if launcher is not None else None
            if worker_pid and int(worker_pid) != launcher_pid and _is_windows_pid_alive(int(worker_pid)):
                LOGGER.warning(
                    'Skipped terminating unverified download worker PID %s without an owned JobObject or process handle.',
                    worker_pid,
                )
                return False
            return launcher_stopped

        worker_pid = self._read_download_worker_pid(state)
        launcher = getattr(state, 'launcher_process', None)
        launcher_stopped = True
        if launcher is not None:
            try:
                if launcher.poll() is None:
                    launcher.terminate()
                    try:
                        launcher.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        launcher.kill()
                        launcher.wait(timeout=2.0)
                launcher_stopped = launcher.poll() is not None
            except Exception:
                launcher_stopped = False
        launcher_pid = getattr(launcher, 'pid', None) if launcher is not None else None
        if worker_pid and int(worker_pid) != launcher_pid:
            try:
                os.kill(int(worker_pid), 0)
            except OSError:
                pass
            else:
                return False
        return launcher_stopped

    def _launch_download_worker_for_state(self, state: _DownloadTaskState) -> bool:
        if state.worker_job_handle:
            _close_download_worker_job(state.worker_job_handle)
            state.worker_job_handle = None
        self._clear_download_sidecar_files(state.pid_path, state.result_path)
        worker_command = self._build_download_worker_command(
            kind=state.kind,
            runtime=rank_runtime(state.config, state.target_dir) if state.kind == 'reranker' else state.config.vector_runtime,
            repo_id=state.repo_id,
            target_dir=state.target_dir,
            hf_home_dir=state.hf_home_dir,
            download_source=state.active_source,
            log_path=state.log_path,
            pid_path=state.pid_path,
            result_path=state.result_path,
            local_files_only=state.local_files_only,
        )
        launcher = self._launch_download_log_terminal(
            log_path=state.log_path,
            title=state.terminal_title,
            worker_command=worker_command,
        )
        if launcher is None:
            return False
        now = time.monotonic()
        state.launcher_process = launcher
        state.worker_pid = None
        bound_job = getattr(launcher, 'job_handle', None)
        state.worker_job_handle = int(bound_job) if bound_job else _assign_download_worker_job(launcher)
        state.log_offset = state.log_path.stat().st_size if state.log_path.exists() else 0
        state.last_log_size = state.log_offset
        state.last_target_bytes = self._directory_bytes(state.target_dir)
        state.last_cache_bytes = self._directory_bytes(state.repo_cache_dir)
        state.last_material_progress_at = now
        state.last_progress_at = now
        state.last_sample_at = now
        state.started_at = now
        return True

    def _build_model_download_success_payload(self, config: AppConfig, paths) -> dict[str, object]:
        model_dir = get_local_model_dir(config, paths)
        if not is_local_model_ready(config, paths):
            raise RuntimeError(self._tr('download_verify_failed', model=config.vector_model, path=str(model_dir)))
        service = OmniClipService(config, paths)
        try:
            return {
                'result': {
                    'model_ready': True,
                    'model': config.vector_model,
                    'cache_bytes': self._directory_bytes(paths.cache_dir / 'models'),
                },
                'status': service.status_snapshot(),
            }
        finally:
            service.close()

    def _build_reranker_download_success_payload(self, config: AppConfig, paths) -> dict[str, object]:
        model_dir = get_local_reranker_dir(config, paths)
        if not is_local_reranker_ready(config, paths):
            raise RuntimeError(self._tr('download_verify_failed', model=config.reranker_model, path=str(model_dir)))
        service = OmniClipService(config, paths)
        try:
            return {
                'result': {
                    'model_ready': True,
                    'model': config.reranker_model,
                    'cache_bytes': self._directory_bytes(paths.cache_dir / 'models'),
                },
                'status': service.status_snapshot(),
            }
        finally:
            service.close()

    def _reset_download_task_state(self) -> _DownloadTaskState | None:
        state = self._download_task_state
        if state is not None and state.worker_job_handle:
            _close_download_worker_job(state.worker_job_handle)
            state.worker_job_handle = None
        self._busy = False
        self._download_monitor_timer.stop()
        self._download_task_state = None
        self._download_log_path = None
        self._stop_task_feedback()
        self._refresh_model_download_text()
        self._refresh_reranker_download_text()
        return state

    def _complete_download_task_success(self, state: _DownloadTaskState) -> None:
        try:
            payload = state.success_payload_builder()
        except Exception as exc:
            self._fail_download_task(
                state,
                str(exc).strip() or exc.__class__.__name__,
                traceback.format_exc(),
            )
            return
        self._clear_download_sidecar_files(state.pid_path, state.result_path)
        self._reset_download_task_state()
        handler = state.on_success
        if callable(handler):
            handler(payload)

    def _fail_download_task(self, state: _DownloadTaskState, message: str, traceback_text: str = '') -> None:
        self._clear_download_sidecar_files(state.pid_path, state.result_path)
        self._reset_download_task_state()
        failure_handler = state.on_failure
        if callable(failure_handler):
            failure_handler(message, traceback_text, state.log_path)
            return
        self.statusMessageChanged.emit(self._tr('status_failed', label=self._tr(state.label_key or 'refresh_button')))
        self._append_download_log_entries(
            [traceback_text.strip() or message or self._tr('none_value')],
            focus_log=False,
        )
        QtWidgets.QMessageBox.critical(self, self._tr(state.label_key or 'refresh_button'), message or traceback_text)

    def _restart_download_via_official(self, state: _DownloadTaskState) -> None:
        self._append_download_log_entries(
            [
                self._tr('download_log_switch_official'),
                self._tr('download_log_source', source=self._tr('model_source_official')),
            ],
            focus_log=False,
        )
        self.statusMessageChanged.emit(self._tr('status_download_switch_official'))
        stopped = self._terminate_download_worker(state)
        if stopped is False:
            self._fail_download_task(
                state,
                f"{self._tr('download_log_switch_official')} (previous download worker could not be confirmed stopped)",
            )
            return
        state.active_source = 'official'
        state.source_switched = True
        if not self._launch_download_worker_for_state(state):
            self._fail_download_task(state, self._tr('download_worker_not_started'))

    def _poll_download_task(self) -> None:
        state = self._download_task_state
        if state is None:
            self._download_monitor_timer.stop()
            return
        has_material_log_progress = self._tail_download_log_updates(state)
        result_payload = self._read_download_worker_result(state)
        if result_payload is not None and isinstance(result_payload.get('ok'), bool):
            if bool(result_payload.get('ok')):
                self._complete_download_task_success(state)
            else:
                self._fail_download_task(
                    state,
                    str(result_payload.get('error') or self._tr('none_value')).strip(),
                    str(result_payload.get('traceback') or '').strip(),
                )
            return
        now = time.monotonic()
        worker_pid = self._read_download_worker_pid(state)
        if worker_pid is not None and not self._is_download_worker_alive(worker_pid):
            self._fail_download_task(state, self._tr('download_worker_exited'))
            return
        if worker_pid is None and now - state.started_at >= self._download_worker_start_timeout_seconds():
            self._fail_download_task(state, self._tr('download_worker_not_started'))
            return
        if now - state.last_sample_at < self._download_worker_sample_interval_seconds():
            return
        state.last_sample_at = now
        log_size = state.log_path.stat().st_size if state.log_path.exists() else 0
        target_bytes = self._directory_bytes(state.target_dir)
        cache_bytes = self._directory_bytes(state.repo_cache_dir)
        if log_size > state.last_log_size:
            state.last_progress_at = now
        if (
            has_material_log_progress
            or target_bytes != state.last_target_bytes
            or cache_bytes != state.last_cache_bytes
        ):
            state.last_material_progress_at = now
        state.last_log_size = log_size
        state.last_target_bytes = target_bytes
        state.last_cache_bytes = cache_bytes
        if (
            state.active_source == 'mirror'
            and not state.source_switched
            and worker_pid is not None
            and now - state.last_material_progress_at >= self._download_worker_stall_timeout_seconds()
        ):
            self._restart_download_via_official(state)

    def _start_download_task(
        self,
        *,
        label_key: str,
        config: AppConfig,
        paths,
        download_kind: str,
        repo_id: str,
        target_dir: Path,
        hf_home_dir: Path,
        download_source: str,
        on_success,
        on_failure,
        log_path: Path,
        terminal_title: str,
        start_message: str,
        success_payload_builder,
        local_files_only: bool = False,
    ) -> None:
        if self._busy:
            QtWidgets.QMessageBox.information(self, self._tr('busy_title'), self._tr('busy_body'))
            return
        if self._watch_active:
            QtWidgets.QMessageBox.information(self, self._tr('stop_watch_first_title'), self._tr('stop_watch_first_body'))
            return
        from ..app_entry.desktop import is_download_target_locked
        if is_download_target_locked(Path(target_dir)):
            QtWidgets.QMessageBox.information(self, self._tr('busy_title'), self._tr('busy_body'))
            return
        try:
            save_config(config, paths)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, self._tr('cannot_start_title'), str(exc))
            return
        self._apply_config_to_controls(config, paths)
        pid_path, result_path = self._download_sidecar_paths(log_path)
        self._clear_download_sidecar_files(pid_path, result_path)
        repo_cache_dir = hf_repo_cache_dir(hf_home_dir, repo_id)
        state = _DownloadTaskState(
            label_key=label_key,
            kind=str(download_kind or 'vector'),
            repo_id=str(repo_id),
            config=config,
            paths=paths,
            target_dir=Path(target_dir),
            hf_home_dir=Path(hf_home_dir),
            repo_cache_dir=repo_cache_dir,
            requested_source=str(download_source or 'official').strip().lower() or 'official',
            active_source=str(download_source or 'official').strip().lower() or 'official',
            log_path=log_path,
            pid_path=pid_path,
            result_path=result_path,
            terminal_title=terminal_title,
            start_message=start_message,
            local_files_only=bool(local_files_only),
            on_success=on_success,
            on_failure=on_failure,
            success_payload_builder=success_payload_builder,
        )
        self._busy = True
        self._active_task_key = label_key
        self._download_task_state = state
        self._download_log_path = log_path
        self.statusMessageChanged.emit(start_message)
        self._append_log(start_message)
        if not self._launch_download_worker_for_state(state):
            self._fail_download_task(state, self._tr('download_worker_not_started'))
            return
        self._append_log(self._tr('download_terminal_opened', path=str(log_path)))
        self._emit_query_block_state()
        self._refresh_task_controls()
        self._refresh_model_download_text()
        self._refresh_reranker_download_text()
        self._download_monitor_timer.start()

    def _run_runtime_auto_repair(
        self,
        _checked: bool = False,
        *,
        source: str = 'official',
        component: str = 'all',
        context: dict[str, object] | None = None,
    ) -> None:
        self._stop_runtime_install_progress_monitor(clear_ui=True)
        context = dict(context or self._current_runtime_repair_context(force_refresh=False))
        install_script = Path(str(context.get('install_script') or '')).resolve()
        if not install_script.exists():
            error = f'InstallRuntime.ps1 not found: {install_script}'
            self.statusMessageChanged.emit(self._tr('runtime_repair_auto_failed', error=error))
            return
        powershell = self._powershell_executable()
        if not powershell:
            QtWidgets.QMessageBox.warning(self, self._tr('cannot_start_title'), self._tr('runtime_repair_powershell_missing'))
            self.statusMessageChanged.emit(self._tr('runtime_repair_powershell_missing'))
            return
        normalized_source = (source or 'official').strip().lower() or 'official'
        normalized_component = (component or 'all').strip().lower() or 'all'
        install_component, profile = self._runtime_component_install_target(normalized_component, context=context)
        app_dir = Path(str(context.get('app_dir') or install_script.parent)).resolve()
        runtime_root = Path(str(context.get('preferred_runtime_dir') or context.get('install_target_dir') or self._active_runtime_target_dir())).expanduser()
        runtime_log_dir = self._runtime_install_log_dir()
        runtime_log_dir.mkdir(parents=True, exist_ok=True)
        request_stamp = time.strftime('%Y%m%d-%H%M%S') + f"{int((time.time() % 1) * 1000):03d}"
        diagnostics_path = runtime_log_dir / f'runtime-install-{request_stamp}.json'
        result_path = runtime_log_dir / f'runtime-install-{request_stamp}.result.json'
        command = [
            powershell,
            '-ExecutionPolicy', 'Bypass',
            '-NoProfile',
            '-File', str(install_script),
            '-Profile', profile,
            '-Source', normalized_source,
            '-WaitForProcessName', 'Caelune',
            '-DiagnosticsPath', str(diagnostics_path),
            '-ResultPath', str(result_path),
        ]
        if normalized_component != 'all':
            command.extend(['-Component', install_component])
        creationflags = getattr(subprocess, 'CREATE_NEW_CONSOLE', 0)
        child_env = os.environ.copy()
        child_env['CAELUNE_RUNTIME_ROOT'] = str(runtime_root)
        try:
            proc = subprocess.Popen(command, cwd=str(app_dir), creationflags=creationflags, env=child_env)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, self._tr('cannot_start_title'), self._tr('runtime_repair_auto_failed', error=str(exc)))
            self.statusMessageChanged.emit(self._tr('runtime_repair_auto_failed', error=str(exc)))
            return
        component_name, _component_description = self._runtime_component_display(normalized_component)
        message = self._tr('runtime_repair_auto_started', component=component_name, source=self._tr(f'runtime_source_{normalized_source}'))
        self.statusMessageChanged.emit(message)
        self._append_log(message)
        self._runtime_install_process = proc
        self._runtime_install_diagnostics_path = diagnostics_path
        self._runtime_install_result_path = result_path
        self._runtime_install_started_at = time.time()
        self._runtime_install_component_label = component_name
        self._set_runtime_install_progress(
            self._tr('runtime_install_progress_waiting', component=component_name),
            self._tr('runtime_install_progress_result_path', path=str(diagnostics_path)),
        )
        self._runtime_install_monitor_timer.start()

    def _show_runtime_repair_manual(
        self,
        _checked: bool = False,
        *,
        component: str = 'all',
        context: dict[str, object] | None = None,
    ) -> None:
        component_name, _component_description = self._runtime_component_display(component)
        resolved_context = dict(context or self._current_runtime_repair_context(force_refresh=False))
        if component != 'all' and self._runtime_component_state(component, force_refresh=False, context=resolved_context).get('ready'):
            QtWidgets.QMessageBox.information(self, self._tr('runtime_repair_not_needed_title'), self._tr('runtime_repair_not_needed_body', component=component_name))
            return
        if component == 'all':
            semantic_state = self._runtime_component_state('semantic-core', force_refresh=False, context=resolved_context)
            vector_state = self._runtime_component_state('vector-store', force_refresh=False, context=resolved_context)
            if bool(semantic_state.get('ready')) and bool(vector_state.get('ready')):
                QtWidgets.QMessageBox.information(self, self._tr('runtime_repair_not_needed_title'), self._tr('runtime_repair_not_needed_body', component=component_name))
                return
        dialog = RuntimeInstallDialog(language_code=self._language_code, theme=self._theme, context=self._runtime_manual_context(component), parent=self)
        dialog.exec()
    def _on_model_text_changed(self, _value: str) -> None:
        self._refresh_model_download_text()
        # Why: startup fills persisted model names programmatically. Avoid
        # letting those temporary text-changed signals synchronously trigger
        # heavy runtime-management refresh before the first window paint.
        if self._live_runtime_sync_suppressed:
            return
        self._refresh_overview_chips()
        self._on_live_runtime_preferences_changed()

    def _on_reranker_model_text_changed(self, _value: str) -> None:
        self._refresh_reranker_download_text()
        self.device_summary_label.setText(self._device_summary())
        if self._live_runtime_sync_suppressed:
            return
        self._refresh_reranker_state()

    def _on_live_runtime_preferences_changed(self, *_args) -> None:
        if self._live_runtime_sync_suppressed:
            return
        try:
            config, paths = self._collect_config(False)
        except Exception:
            return
        # Preserve applied appearance preferences so live runtime updates never leak unsaved UI drafts.
        for field in (
            'ui_theme',
            'ui_theme_mode',
            'ui_follow_system_theme',
            'ui_scale_percent',
            'ui_font_family',
            'ui_tooltips_enabled',
        ):
            setattr(config, field, getattr(self._config, field))
        self._config = config
        self._paths = paths
        self.runtimeConfigChanged.emit(self._config, self._paths)

    def _commit_device_policy(self, *_args):
        self._require_gpu = self._current_device_value() in ('cuda', 'directml')
        self._on_live_runtime_preferences_changed()

    def _on_device_selection_changed(self, _value: str) -> None:
        self._refresh_device_options()
        self._on_live_runtime_preferences_changed()
        if not self._live_runtime_sync_suppressed and self.sender() is self.runtime_combo:
            self._refresh_runtime_management_ui()
        if not self._live_runtime_sync_suppressed and hasattr(self, 'reranker_state_label'):
            self._refresh_reranker_state()
        if not self._runtime_guidance_auto_popup_allowed():
            return
        requested = self._current_device_value()
        if requested != 'cuda':
            return
        if not self._vector_backend_enabled() or not self._runtime_missing_for_cuda():
            return
        self._show_runtime_install_guidance(requested)

    def _on_runtime_sensitive_setting_changed(self, _value: str) -> None:
        if (not self._live_runtime_sync_suppressed and self.runtime_combo.currentText() == 'onnx'
                and self._current_device_value() == 'cuda'
                and (self.model_edit.text().strip() or 'BAAI/bge-m3').lower() == 'baai/bge-m3'):
            self._set_device_value('auto')
        self._refresh_device_options()
        self._on_live_runtime_preferences_changed()
        if not self._live_runtime_sync_suppressed and self.sender() is self.runtime_combo:
            self._refresh_runtime_management_ui()
        if not self._live_runtime_sync_suppressed and hasattr(self, 'reranker_state_label'):
            self._refresh_reranker_state()
        if not self._runtime_guidance_auto_popup_allowed():
            return
        requested = self._current_device_value() if hasattr(self, 'device_combo') else 'auto'
        if requested != 'cuda':
            return
        if not self._vector_backend_enabled() or not self._runtime_missing_for_cuda():
            return
        self._show_runtime_install_guidance(requested)
    def _refresh_reranker_state(self, payload: dict[str, object] | None = None) -> None:
        ready = None
        model_name = self.reranker_model_edit.text().strip() or 'BAAI/bge-reranker-v2-m3'
        if isinstance(payload, dict):
            if 'reranker_ready' in payload:
                ready = bool(payload.get('reranker_ready'))
            if payload.get('reranker_model'):
                model_name = str(payload.get('reranker_model'))
        if ready is None:
            try:
                config, paths = self._collect_config(False)
                ready = is_local_reranker_ready(config, paths)
            except Exception:
                ready = False
        onnx = self.runtime_combo.currentText() == 'onnx' and self.reranker_model_edit.text().strip() == 'BAAI/bge-reranker-v2-m3'
        self.rank_precision.setEnabled(onnx)
        self.rank_precision.setVisible(onnx)
        self.precision_label.setEnabled(onnx)
        self.precision_note.setVisible(not onnx)
        en = self._language_code.startswith('en')
        if self.reranker_model_edit.text().strip() == 'BAAI/bge-reranker-v2-m3':
            self.precision_note.setText('FP32 · Default Torch precision. No selection needed.' if en else 'FP32 · Torch 默认精度，无需选择。')
        else:
            self.precision_note.setText('Precision selection requires the default ONNX reranker.' if en else '仅默认 ONNX 重排模型支持选择精度。')
        suffix = ''
        if onnx:
            cfg = replace(self._config, vector_runtime='onnx', vector_device=self._current_device_value(),
                          reranker_model='BAAI/bge-reranker-v2-m3', onnx_reranker_precision=self.rank_precision.currentData())
            ready = is_local_reranker_ready(cfg, self._paths)
            suffix = ' · ' + rank_runtime(cfg, get_local_reranker_dir(cfg, self._paths)).upper()
        self.bootstrap_reranker_button.setText(('Check downloaded model' if en else '检查已下载的重排模型') if ready else self._tr('bootstrap_reranker_button'))
        self.delete_reranker_button.setToolTip('Removes the local model folder including all precision variants.' if en else '删除该重排模型目录中的所有版本，包括已下载的不同精度。')
        self.reranker_state_label.setText(self._tr('reranker_ready' if ready else 'reranker_missing') + suffix)
        self.reranker_state_label.setProperty('role', 'guide' if ready else 'muted')
    def _merge_status_snapshot(self, snapshot: dict[str, object] | None, *, stats: dict[str, object] | None = None) -> dict[str, object] | None:
        merged = dict(snapshot) if isinstance(snapshot, dict) else {}
        if stats is not None:
            merged_stats = dict(merged.get('stats') or {})
            for key in ('files', 'chunks', 'refs'):
                merged_stats[key] = int(stats.get(key, merged_stats.get(key, 0)) or 0)
            merged['stats'] = merged_stats
            # Why: rebuild completion can return fresh stats before a follow-up status
            # snapshot fully reflects the ready marker. When chunks are already > 0,
            # the UI should present the rebuilt Markdown index as ready instead of
            # briefly falling back to a stale "missing" chip.
            if int(merged_stats.get('chunks', 0) or 0) > 0:
                merged['index_ready'] = True
                if not isinstance(merged.get('pending_rebuild'), dict):
                    merged['index_state'] = 'ready'
        return merged or None
    def _refresh_preflight_notice(self) -> None:
        show_notice = self._current_report is not None or self._latest_preflight_snapshot is not None
        self.preflight_notice_label.setText(self._tr('preflight_success_notice') if show_notice else '')
        self.preflight_notice_label.setVisible(show_notice)
    def _refresh_status_summary(self, snapshot: dict[str, object] | None) -> None:
        if self._recovery_mode:
            self._status_snapshot = None
            self.files_value.setText('0')
            self.chunks_value.setText('0')
            self.refs_value.setText('0')
            self.preflight_label.setText(self._tr('data_root_recovery_status', path=self._recovery_root_display(), reason=self._recovery_reason_display()))
            self.watch_summary_label.setText(self._tr('data_root_recovery_banner_title'))
            self._emit_query_block_state()
            self._emit_result_summary()
            return
        if isinstance(snapshot, dict):
            self._status_snapshot = snapshot
            current_vault = normalize_vault_path(str(snapshot.get('vault_path') or self.vault_edit.text().strip()))
            if current_vault:
                self._md_vault_snapshots[current_vault] = snapshot
            stats = snapshot.get('stats') or {}
            latest = snapshot.get('latest_preflight')
            self._latest_preflight_snapshot = dict(latest) if isinstance(latest, dict) else None
        else:
            self._status_snapshot = None
            self._latest_preflight_snapshot = None
        ready_snapshots = self._ready_md_vault_snapshots()
        files_total = sum(int((item.get('stats') or {}).get('files', 0) or 0) for item in ready_snapshots)
        chunks_total = sum(int((item.get('stats') or {}).get('chunks', 0) or 0) for item in ready_snapshots)
        refs_total = sum(int((item.get('stats') or {}).get('refs', 0) or 0) for item in ready_snapshots)
        self.files_value.setText(str(files_total))
        self.chunks_value.setText(str(chunks_total))
        self.refs_value.setText(str(refs_total))
        if self._current_report is not None:
            self.preflight_label.setText(summarize_preflight(self._current_report, self._language_code))
        elif self._latest_preflight_snapshot is not None:
            latest = self._latest_preflight_snapshot
            from ..formatting import risk_label
            self.preflight_label.setText(self._tr('recent_preflight', risk=risk_label(latest.get('risk_level'), self._language_code), required=format_bytes(int(latest.get('required_free_bytes', 0))), available=format_bytes(int(latest.get('available_free_bytes', 0)))))
        else:
            self.preflight_label.setText(self._tr('preflight_empty'))
        self._refresh_preflight_notice()
        if self._watch_active:
            try:
                seconds = float(self.interval_edit.text().strip() or '10.0')
            except ValueError:
                seconds = 10.0
            active_watchers = max(len(self._md_watch_workers), 1)
            if self._md_watch_stopping:
                self.watch_summary_label.setText(self._tr('md_watch_stopping_multi', count=len(self._md_watch_stopping)))
            elif active_watchers > 1:
                self.watch_summary_label.setText(self._tr('md_watch_running_multi', count=active_watchers, seconds=seconds))
            else:
                self.watch_summary_label.setText(self._tr('watch_running', mode=self._watch_mode_label(self._watch_mode), seconds=seconds))
        else:
            self.watch_summary_label.setText(self._default_watch_summary())
        self._refresh_md_vault_table()
        self._refresh_workspace_summary()
        self._refresh_overview_chips()
        self._refresh_reranker_state(snapshot)
        self._refresh_model_download_text()
        self._refresh_reranker_download_text()
        self._refresh_watch_button()
        self._refresh_task_controls()
        self._emit_query_block_state()
        self._emit_result_summary()
    def _emit_result_summary(self) -> None:
        self.resultSummaryChanged.emit(
            f"{self._tr('stat_files')} {self.files_value.text()} · {self._tr('stat_chunks')} {self.chunks_value.text()} · {self._tr('stat_refs')} {self.refs_value.text()}"
        )
    def _emit_query_block_state(self) -> None:
        if self._recovery_mode:
            self.queryBlockStateChanged.emit(
                True,
                self._tr('data_root_recovery_banner_title'),
                self._recovery_status_text(),
            )
            return
        if self._has_pending_data_root_switch():
            self.queryBlockStateChanged.emit(
                True,
                self._tr('query_status_blocked_title'),
                self._tr('query_status_blocked_detail_data_root_switch'),
            )
            return
        if self._startup_runtime_detection_active:
            self.queryBlockStateChanged.emit(
                True,
                self._tr('query_status_blocked_title'),
                self._tr('query_status_blocked_detail_runtime_detecting'),
            )
            return
        if self._busy and self._active_task_key:
            self.queryBlockStateChanged.emit(True, self._tr('query_status_blocked_title'), self._tr('query_status_blocked_detail_task', task=self._tr(self._active_task_key)))
            return
        if self._watch_active:
            self.queryBlockStateChanged.emit(True, self._tr('query_status_blocked_title'), self._tr('query_status_blocked_detail_watch'))
            return
        if not self._selected_markdown_vaults():
            self.queryBlockStateChanged.emit(True, self._tr('query_status_blocked_title'), self._tr('md_vault_query_empty'))
            return
        if not self._selected_markdown_index_ready():
            detail_key = 'query_status_blocked_detail_index_checking' if self._current_index_state() == 'checking' else 'query_status_blocked_detail_index'
            self.queryBlockStateChanged.emit(True, self._tr('query_status_blocked_title'), self._tr(detail_key))
            return
        self.queryBlockStateChanged.emit(False, '', '')
    def _append_log(self, message: str, *, focus_log: bool = False) -> None:
        text_value = str(message or '').strip()
        if not text_value:
            return
        LOGGER.info('%s', text_value)
        self.logMessageAdded.emit(text_value)
        if focus_log:
            self.showQueryLogRequested.emit()
    def _on_preflight_notice_link(self, _target: str) -> None:
        self.showQueryLogRequested.emit()
    def _refresh_watch_button(self) -> None:
        if self._watch_stopping:
            self.watch_button.setText(self._tr('status_watch_stopping'))
        else:
            self.watch_button.setText(self._tr('watch_stop') if self._watch_active else self._tr('watch_start'))
        self._set_button_variant(self.watch_button, 'danger' if self._watch_active else 'primary')
        ready_vaults = self._selected_markdown_ready_vaults()
        index_state = self._current_index_state()
        if self._watch_active:
            self.watch_button.setEnabled(not self._watch_stopping)
            self.watch_button.setToolTip(self._tip('watch'))
            return
        self.watch_button.setEnabled(not self._busy and bool(self._selected_markdown_vaults()))
        if ready_vaults:
            self.watch_button.setToolTip(self._tip('watch'))
        elif index_state == 'pending':
            self.watch_button.setToolTip(self._tr('watch_start_blocked_pending_body'))
        elif index_state == 'checking':
            self.watch_button.setToolTip(self._tr('watch_start_blocked_checking_body'))
        else:
            self.watch_button.setToolTip(self._tr('watch_start_blocked_missing_body'))
    def _apply_config_to_controls(self, config: AppConfig, paths, *, activate: bool = True) -> None:
        self.save_state.clear()
        if activate:
            self._initial_preferences_base = replace(config)
            self._config = config
            self._paths = paths
        self._device_runtime_prompt_suppressed = True
        self._live_runtime_sync_suppressed = True
        self._suppress_extension_vault_refresh = True
        self._data_root_ui_sync = True
        try:
            self.vault_edit.setText(config.vault_path)
            self._set_known_data_roots([config.data_root, *bootstrap_known_data_roots(), *self._known_data_roots], active_root=config.data_root)
            self._set_saved_vaults(config.vault_paths, active_vault=config.vault_path)
            self._md_selected_vaults = self._normalize_md_selected_vaults(
                list(getattr(config, 'md_selected_vault_paths', ()) or []),
                active_vault=config.vault_path,
            )
            self._refresh_md_vault_table()
            self.backend_combo.setCurrentText(config.vector_backend or 'disabled')
            self._saved_model = (config.vector_runtime, config.vector_model)
            self.model_edit.setText(config.vector_model)
            self.runtime_combo.setCurrentText(config.vector_runtime)
            self._refresh_device_options(self._acceleration_payload)
            self._require_gpu = config.fixed_gpu
            self._set_device_value(config.vector_device or 'auto')
            self.interval_edit.setText(str(getattr(config, 'watch_debounce_seconds', 10.0)))
            self.build_profile_combo.setCurrentText(self._build_profile_label(getattr(config, 'build_resource_profile', 'balanced')))
            self.watch_peak_combo.setCurrentText(self._watch_peak_label(getattr(config, 'watch_resource_peak_percent', 15)))
            self._set_query_model_idle_value(getattr(config, 'query_model_idle_minutes', DEFAULT_QUERY_MODEL_IDLE_MINUTES))
            self.log_size_spin.setValue(normalize_log_file_size_mb(getattr(config, 'log_file_size_mb', DEFAULT_LOG_FILE_SIZE_MB), DEFAULT_LOG_FILE_SIZE_MB))
            self.query_trace_logging_check.setChecked(bool(getattr(config, 'query_trace_logging_enabled', False)))
            self.local_only_check.setChecked(config.vector_local_files_only)
            self.force_check.setChecked(False)
            self.polling_check.setChecked(False)
            self.ui_scale_spin.setValue(normalize_ui_scale_percent(getattr(config, 'ui_scale_percent', 100), 100))
            self._set_ui_theme_combo_code(getattr(config, 'ui_theme', 'classic'))
            self.ui_follow_system_theme_check.setChecked(bool(getattr(config, 'ui_follow_system_theme', True)))
            self.ui_font_combo.setCurrentIndex(max(0, self.ui_font_combo.findData(config.ui_font_family)))
            self.ui_tooltips_check.setChecked(bool(getattr(config, 'ui_tooltips_enabled', True)))
            self.rank_precision.setCurrentIndex(max(0, self.rank_precision.findData(config.onnx_reranker_precision)))
            self.reranker_enabled_check.setChecked(getattr(config, 'reranker_enabled', False))
            self.export_ai_check.setChecked(getattr(config, 'context_export_mode', 'standard') == 'ai-collab')
            self.reranker_model_edit.setText(getattr(config, 'reranker_model', 'BAAI/bge-reranker-v2-m3'))
            self.reranker_batch_cpu_edit.setText(str(getattr(config, 'reranker_batch_size_cpu', 4)))
            self.reranker_batch_cuda_edit.setText(str(getattr(config, 'reranker_batch_size_cuda', 8)))
            self._refresh_model_download_text()
            self._refresh_quick_start_visibility()
            self._refresh_advanced_visibility()
            self._refresh_workspace_summary()
        finally:
            self._data_root_ui_sync = False
            self._device_runtime_prompt_suppressed = False
            self._live_runtime_sync_suppressed = False
            self._suppress_extension_vault_refresh = False
        self._update_onnx_hint()
        self.device_summary_label.setText(self._device_summary())
        self.device_runtime_status_label.setText(self._device_runtime_status_text())
        self._load_extension_state(
            paths,
            getattr(config, 'vault_path', ''),
            defer_source_summaries=True,
        )
        self._refresh_overview_chips()
        self._refresh_reranker_state(self._status_snapshot)
        if self.isVisible():
            QtCore.QTimer.singleShot(250, self._schedule_markdown_status_refresh)
        if activate:
            self.runtimeConfigChanged.emit(self._config, self._paths)
    def _collect_config(self, require_vault: bool, *, use_data_root_input: bool = False, vault_override: str | None = None) -> tuple[AppConfig, Any]:
        vault = normalize_vault_path(vault_override or self.vault_edit.text().strip())
        if require_vault:
            if not vault:
                raise ValueError(self._tr('choose_vault_first'))
            vault_path = Path(vault).expanduser().resolve()
            if not vault_path.exists() or not vault_path.is_dir():
                raise ValueError(self._tr('vault_invalid'))
            vault = str(vault_path)
        data_root = self._selected_data_root() if use_data_root_input else self._active_data_root()
        paths = build_data_paths(Path(data_root), vault or None)
        if not use_data_root_input or data_root == self._active_data_root():
            paths = materialize_data_directories(paths)
        if (self.runtime_combo.currentText() == 'onnx' and self._current_device_value() == 'cuda'
                and (self.model_edit.text().strip() or 'BAAI/bge-m3').lower() == 'baai/bge-m3'):
            raise ValueError('ONNX requires Auto or CPU.' if self._language_code.startswith('en')
                             else 'ONNX 请选择 Auto 或 CPU，CUDA 请选择 torch。')
        interval = float(self.interval_edit.text().strip() or '10.0')
        reranker_batch_cpu = int(self.reranker_batch_cpu_edit.text().strip() or '4')
        reranker_batch_cuda = int(self.reranker_batch_cuda_edit.text().strip() or '8')
        if interval <= 0 or reranker_batch_cpu <= 0 or reranker_batch_cuda <= 0:
            raise ValueError(self._tr('number_invalid'))
        config = AppConfig(
            vault_path=vault,
            vault_paths=self._collect_vault_paths(vault),
            md_selected_vault_paths=self._normalize_md_selected_vaults(self._md_selected_vaults, active_vault=vault),
            data_root=str(paths.global_root),
            query_limit=int(getattr(self._config, 'query_limit', 15) or 15),
            query_score_threshold=float(getattr(self._config, 'query_score_threshold', 35.0) or 35.0),
            poll_interval_seconds=float(getattr(self._config, 'poll_interval_seconds', 2.0) or 2.0),
            watch_debounce_seconds=interval,
            build_resource_profile=self._build_profile_code(self.build_profile_combo.currentText()),
            watch_resource_peak_percent=self._watch_peak_value(self.watch_peak_combo.currentText()),
            query_model_idle_minutes=self._query_model_idle_value(),
            log_file_size_mb=normalize_log_file_size_mb(self.log_size_spin.value(), DEFAULT_LOG_FILE_SIZE_MB),
            query_trace_logging_enabled=self.query_trace_logging_check.isChecked(),
            vector_backend=self.backend_combo.currentText().strip() or 'disabled',
            vector_model=self.model_edit.text().strip() or 'BAAI/bge-m3',
            vector_runtime=self.runtime_combo.currentText().strip() or 'torch',
            vector_device=self._current_device_value(),
            require_gpu=(self._current_device_value() == 'directml' or
                         (self._current_device_value() == 'cuda' and getattr(self, '_require_gpu', False))),
            vector_local_files_only=self.local_only_check.isChecked(),
            reranker_enabled=self.reranker_enabled_check.isChecked(),
            onnx_reranker_precision=self.rank_precision.currentData(),
            reranker_model=self.reranker_model_edit.text().strip() or 'BAAI/bge-reranker-v2-m3',
            reranker_batch_size_cpu=reranker_batch_cpu,
            reranker_batch_size_cuda=reranker_batch_cuda,
            context_export_mode='ai-collab' if self.export_ai_check.isChecked() else 'standard',
            rag_filter_core_enabled=getattr(self._config, 'rag_filter_core_enabled', True),
            rag_filter_extended_enabled=getattr(self._config, 'rag_filter_extended_enabled', False),
            rag_filter_custom_rules=getattr(self._config, 'rag_filter_custom_rules', ''),
            page_blocklist_rules=getattr(self._config, 'page_blocklist_rules', ''),
            ui_language=getattr(self._config, 'ui_language', self._language_code),
            ui_theme=self._ui_theme_code(self.ui_theme_combo.currentText()),
            ui_theme_mode=self._resolved_ui_theme_mode_for_save(self.ui_follow_system_theme_check.isChecked()),
            ui_follow_system_theme=self.ui_follow_system_theme_check.isChecked(),
            ui_scale_percent=self.ui_scale_spin.value(),
            ui_font_family=self._selected_ui_font_family(),
            ui_tooltips_enabled=self.ui_tooltips_check.isChecked(),
            ui_quick_start_expanded=getattr(self._config, 'ui_quick_start_expanded', True),
            ui_window_geometry=getattr(self._config, 'ui_window_geometry', ''),
            ui_main_sash=getattr(self._config, 'ui_main_sash', 900),
            ui_right_sash=getattr(self._config, 'ui_right_sash', 280),
            ui_results_sash=getattr(self._config, 'ui_results_sash', 300),
            qt_window_geometry=getattr(self._config, 'qt_window_geometry', ''),
            qt_query_splitter_state=getattr(self._config, 'qt_query_splitter_state', ''),
            qt_results_splitter_state=getattr(self._config, 'qt_results_splitter_state', ''),
        )
        return config, paths
    def _refresh_quick_start_visibility(self) -> None:
        expanded = bool(getattr(self._config, 'ui_quick_start_expanded', True))
        self.quick_steps_widget.setVisible(expanded)
        self.quick_start_button.setText(self._tr('quick_start_hide') if expanded else self._tr('quick_start_show'))
    def _toggle_quick_start(self) -> None:
        self._guide_manually_toggled = True
        self._config.ui_quick_start_expanded = self.quick_steps_widget.isHidden()
        self._refresh_quick_start_visibility()
    def _refresh_advanced_visibility(self) -> None:
        expanded = bool(getattr(self, '_show_advanced', True))
        self.advanced_widget.setVisible(expanded)
        self.advanced_toggle_button.setText(self._tr('advanced_hide') if expanded else self._tr('advanced_show'))
    def _toggle_advanced(self) -> None:
        self._show_advanced = not bool(getattr(self, '_show_advanced', True))
        self._refresh_advanced_visibility()
    def schedule_startup_background_tasks(
        self,
        *,
        safe_mode: bool = False,
        device_probe_delay_ms: int = 0,
        initial_status_delay_ms: int = 0,
    ) -> None:
        """Start one isolated Runtime probe, then stagger the remaining startup work."""
        if self._recovery_mode:
            return
        if self._startup_prewarm_done or self._startup_prewarm_worker is not None:
            return
        self._startup_prewarm_safe_mode = bool(safe_mode)
        self._startup_status_delay_ms = max(int(initial_status_delay_ms), 0)
        self._startup_runtime_detection_active = True
        if hasattr(self, 'runtime_chip'):
            self.runtime_chip.setText(self._tr('runtime_chip_detecting'))
            self._set_chip_style(self.runtime_chip)
        if hasattr(self, 'runtime_status_summary_label'):
            self.runtime_status_summary_label.setText(self._tr('runtime_refresh_running'))
        self._emit_query_block_state()
        QtCore.QTimer.singleShot(max(int(device_probe_delay_ms), 0), self._start_startup_runtime_refresh)

    def _start_startup_runtime_refresh(self) -> None:
        if self._startup_prewarm_done or self._startup_prewarm_worker is not None:
            return
        runtime_state = inspect_runtime_environment(runtime_dir=self._active_runtime_target_dir())
        memory = read_memory_status()
        decision = evaluate_startup_status_refresh(
            runtime_complete=bool(runtime_state.get('runtime_complete')),
            safe_mode=self._startup_prewarm_safe_mode,
            memory=memory,
        )
        LOGGER.info('Startup runtime status refresh decision: %s', json.dumps(decision_log_payload(decision), ensure_ascii=False))
        if not decision.allowed:
            self._startup_prewarm_done = True
            self._startup_runtime_detection_active = False
            self._refresh_runtime_management_ui(force_refresh=False)
            self._append_log(self._tr('startup_runtime_refresh_skipped', reason=decision.reason))
            self._emit_query_block_state()
            self._schedule_startup_initial_status()
            return
        self._startup_runtime_refresh_pending = True
        self._append_log(self._tr('runtime_refresh_running'))
        worker = RuntimeProbeWorker(
            probe_kind='refresh',
            data_root=str(self._paths.global_root),
        )
        self._startup_prewarm_worker = worker
        worker.succeeded.connect(self._on_startup_prewarm_success)
        worker.failed.connect(self._on_startup_prewarm_failure)
        worker.finished.connect(self._on_startup_prewarm_finished)
        worker.start()

    def _schedule_startup_initial_status(self) -> None:
        if self._recovery_mode or self._startup_initial_status_pending:
            return
        if self._initial_status_scheduled or self._initial_status_worker is not None:
            return
        self._startup_initial_status_pending = True
        self._initial_status_scheduled = True
        delay_ms = max(self._startup_status_delay_ms, 250)
        QtCore.QTimer.singleShot(delay_ms, lambda: self._load_initial_status(isolated=True))

    def _schedule_startup_auxiliary_tasks(self) -> None:
        if self._recovery_mode or self._startup_auxiliary_tasks_scheduled:
            return
        self._startup_auxiliary_tasks_scheduled = True
        QtCore.QTimer.singleShot(500, self._schedule_markdown_status_refresh)
        QtCore.QTimer.singleShot(
            1_500,
            lambda config=self._config, paths=self._paths: self._request_extension_source_summaries_refresh(config, paths),
        )
        QtCore.QTimer.singleShot(3_000, self._schedule_tika_runtime_refresh)

    def _on_startup_activity(self) -> None:
        if self._startup_prewarm_done:
            return
        if self._startup_prewarm_worker is not None:
            if self._startup_runtime_refresh_pending:
                # The status-only probe is already isolated and low priority.
                # Let it finish so the Start page does not require a manual refresh.
                return
            self._startup_prewarm_done = True
            self._startup_prewarm_worker.cancel()
            self._append_log(self._tr('startup_prewarm_cancelled'))
            return
        if self._startup_prewarm_timer.isActive():
            self._startup_prewarm_timer.start(STARTUP_IDLE_DELAY_MS)

    def _start_startup_prewarm(self) -> None:
        if self._startup_prewarm_done or self._startup_prewarm_worker is not None:
            return
        runtime_state = inspect_runtime_environment()
        memory = read_memory_status()
        decision = evaluate_startup_prewarm(
            vector_backend=getattr(self._config, 'vector_backend', 'disabled'),
            runtime_complete=bool(runtime_state.get('runtime_complete')),
            safe_mode=self._startup_prewarm_safe_mode,
            memory=memory,
        )
        LOGGER.info('Startup runtime prewarm decision: %s', json.dumps(decision_log_payload(decision), ensure_ascii=False))
        if not decision.allowed:
            status_decision = evaluate_startup_status_refresh(
                runtime_complete=bool(runtime_state.get('runtime_complete')),
                safe_mode=self._startup_prewarm_safe_mode,
                memory=memory,
            )
            LOGGER.info('Startup runtime status refresh decision: %s', json.dumps(decision_log_payload(status_decision), ensure_ascii=False))
            if status_decision.allowed:
                self._startup_runtime_refresh_pending = True
                self._append_log(self._tr('runtime_refresh_running'))
                worker = RuntimeProbeWorker(
                    probe_kind='refresh',
                    data_root=str(self._paths.global_root),
                )
                self._startup_prewarm_worker = worker
                worker.succeeded.connect(self._on_startup_prewarm_success)
                worker.failed.connect(self._on_startup_prewarm_failure)
                worker.finished.connect(self._on_startup_prewarm_finished)
                worker.start()
                return
            self._startup_prewarm_done = True
            self._append_log(self._tr('startup_prewarm_skipped', reason=decision.reason))
            self._remove_startup_activity_filter()
            return
        self._append_log(self._tr('startup_prewarm_running'))
        worker = RuntimeProbeWorker(
            probe_kind='startup-prewarm',
            data_root=str(self._paths.global_root),
        )
        self._startup_prewarm_worker = worker
        worker.succeeded.connect(self._on_startup_prewarm_success)
        worker.failed.connect(self._on_startup_prewarm_failure)
        worker.finished.connect(self._on_startup_prewarm_finished)
        worker.start()

    def _on_startup_prewarm_success(self, payload: object) -> None:
        status_only = self._startup_runtime_refresh_pending
        if isinstance(payload, dict):
            self._acceleration_payload = dict(payload)
            self._refresh_device_options(self._acceleration_payload)
            self._refresh_runtime_management_ui(
                force_refresh=False,
                context=self._acceleration_payload,
            )
        self._append_log(self._tr('runtime_refresh_done' if status_only else 'startup_prewarm_ready'))

    def _on_startup_prewarm_failure(self, message: str, traceback_text: str) -> None:
        status_only = self._startup_runtime_refresh_pending
        LOGGER.warning('Startup runtime %s failed: %s\n%s', 'status refresh' if status_only else 'prewarm', message, traceback_text)
        self._append_log(
            self._tr(
                'runtime_refresh_failed' if status_only else 'startup_prewarm_failed',
                error=str(message or '').strip(),
            )
        )

    def _on_startup_prewarm_finished(self) -> None:
        status_only = self._startup_runtime_refresh_pending
        self._startup_prewarm_worker = None
        self._startup_runtime_refresh_pending = False
        self._startup_runtime_detection_active = False
        self._startup_prewarm_done = True
        self._remove_startup_activity_filter()
        self._emit_query_block_state()
        if status_only:
            self._schedule_startup_initial_status()

    def _remove_startup_activity_filter(self) -> None:
        self._startup_prewarm_timer.stop()
        if not self._startup_activity_filter_installed:
            return
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.removeEventFilter(self._startup_activity_filter)
        self._startup_activity_filter_installed = False

    def cancel_startup_prewarm(self) -> None:
        self._startup_prewarm_done = True
        self._startup_runtime_detection_active = False
        self._startup_prewarm_timer.stop()
        if self._startup_prewarm_worker is not None:
            self._startup_prewarm_worker.cancel()
        self._remove_startup_activity_filter()
        self._emit_query_block_state()

    def schedule_device_probe(self, delay_ms: int = 0, *, safe_mode: bool = False) -> None:
        if self._recovery_mode:
            return
        if self._device_probe_scheduled or self._device_probe_worker is not None:
            return
        self._device_probe_scheduled = True
        if delay_ms > 0:
            QtCore.QTimer.singleShot(delay_ms, lambda safe=safe_mode: self._start_device_probe(safe_mode=safe))
            return
        self._start_device_probe(safe_mode=safe_mode)
    def _start_device_probe(self, *, safe_mode: bool = False) -> None:
        self._device_probe_scheduled = False
        if self._device_probe_worker is not None:
            return
        worker = FunctionWorker(fn=lambda: detect_acceleration(safe_mode=safe_mode))
        worker.succeeded.connect(self._on_device_probe_success)
        worker.failed.connect(self._on_device_probe_failed)
        worker.finished.connect(self._on_device_probe_finished)
        self._device_probe_worker = worker
        worker.start()
    def _on_device_probe_success(self, payload: object) -> None:
        if not isinstance(payload, dict):
            return
        self._refresh_device_options(payload)
    def _on_device_probe_failed(self, message: str, traceback_text: str) -> None:
        print(f'Qt device probe failed: {message}', file=sys.stderr, flush=True)
        if traceback_text.strip():
            print(traceback_text.strip(), file=sys.stderr, flush=True)
        self.device_summary_label.setText(self._tr('device_summary_detecting'))
    def _on_device_probe_finished(self) -> None:
        self._device_probe_worker = None
        if self._startup_status_after_probe:
            delay_ms = self._startup_status_delay_ms
            self._startup_status_after_probe = False
            self._startup_status_delay_ms = 0
            self.schedule_initial_status_load(delay_ms=delay_ms)
    def schedule_initial_status_load(self, delay_ms: int = 0) -> None:
        if self._recovery_mode:
            return
        if self._initial_status_scheduled or self._initial_status_worker is not None:
            return
        self._initial_status_scheduled = True
        if delay_ms > 0:
            QtCore.QTimer.singleShot(delay_ms, self._load_initial_status)
            return
        self._load_initial_status()
    def _load_initial_status(self, *, isolated: bool = False) -> None:
        self._initial_status_scheduled = False
        if self._initial_status_worker is not None or self._busy or self._watch_active:
            if isolated:
                self._startup_initial_status_pending = False
                self._schedule_startup_auxiliary_tasks()
            return
        if isolated:
            worker = RuntimeProbeWorker(
                probe_kind='workspace-status',
                data_root=str(self._paths.global_root),
            )
            worker.succeeded.connect(self._on_isolated_initial_status_success)
            worker.failed.connect(self._on_initial_status_failed)
            worker.finished.connect(self._on_initial_status_finished)
            self._initial_status_worker = worker
            worker.start()
            return
        try:
            config, paths = self._collect_config(False)
        except Exception:
            self.statusMessageChanged.emit(self._tr('status_ready'))
            self._refresh_status_summary(snapshot=None)
            self._emit_query_block_state()
            return
        def runner(service, emit, pause, cancel):
            return {
                'status': service.status_snapshot(),
                'config': config,
                'paths': paths,
            }
        worker = ServiceTaskWorker(config=config, paths=paths, runner=runner)
        worker.succeeded.connect(self._on_initial_status_success)
        worker.runtimeError.connect(self._on_initial_status_runtime_error)
        worker.failed.connect(self._on_initial_status_failed)
        worker.finished.connect(self._on_initial_status_finished)
        self._initial_status_worker = worker
        worker.start()

    def _on_isolated_initial_status_success(self, snapshot: object) -> None:
        self._on_initial_status_success(
            {
                'status': snapshot,
                'config': self._config,
                'paths': self._paths,
            }
        )
    def _on_initial_status_success(self, payload: object) -> None:
        if not isinstance(payload, dict):
            return
        config = payload.get('config')
        paths = payload.get('paths')
        snapshot = payload.get('status')
        auto_enabled = False
        if config is not None and paths is not None and isinstance(snapshot, dict):
            config, snapshot, auto_enabled = self._maybe_auto_enable_semantic_backend(config, paths, snapshot)
        if isinstance(snapshot, dict):
            self._refresh_status_summary(snapshot)
            if not auto_enabled:
                self.statusMessageChanged.emit(self._tr('status_refresh_done'))
                self._append_log(self._tr('log_status_done'))
            if config is not None and paths is not None:
                self._offer_resume_rebuild(config, paths, snapshot)
        else:
            self._refresh_status_summary(snapshot=None)
        self._emit_query_block_state()
    def _on_initial_status_runtime_error(self, message: str) -> None:
        print(f'Qt initial status load failed: {message}', file=sys.stderr, flush=True)
        self.statusMessageChanged.emit(self._tr('status_ready'))
        self._append_log(message, focus_log=True)
        self._emit_query_block_state()
    def _on_initial_status_failed(self, message: str, traceback_text: str) -> None:
        print(f'Qt initial status load failed: {message}', file=sys.stderr, flush=True)
        if traceback_text.strip():
            print(traceback_text.strip(), file=sys.stderr, flush=True)
        self.statusMessageChanged.emit(self._tr('status_ready'))
        self._append_log(traceback_text.strip() or message, focus_log=True)
        self._emit_query_block_state()
    def _on_initial_status_finished(self) -> None:
        self._initial_status_worker = None
        if self._startup_initial_status_pending:
            self._startup_initial_status_pending = False
            self._schedule_startup_auxiliary_tasks()
    def _open_help_and_updates(self) -> None:
        answer = QtWidgets.QMessageBox.question(self, self._tr('help_updates_confirm_title'), self._tr('help_updates_confirm_body'))
        if answer != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        self._open_url(REPO_URL)
    def _open_url(self, url: str) -> None:
        if not QtGui.QDesktopServices.openUrl(QtCore.QUrl(url)):
            QtWidgets.QMessageBox.warning(self, self._tr('help_updates'), self._tr('help_failed'))
    def _browse_vault(self) -> None:
        selected = QtWidgets.QFileDialog.getExistingDirectory(self, self._tr('vault_label'), self.vault_edit.text().strip() or str(Path.home()))
        if not selected:
            return
        self._activate_vault(selected, refresh_status=True)
        self._append_log(self._tr('log_vault_selected', vault=Path(selected).name or selected))
    def _browse_data_root(self) -> None:
        selected = QtWidgets.QFileDialog.getExistingDirectory(self, self._tr('data_dir_label'), self.data_dir_edit.text().strip() or str(default_data_root()))
        if not selected:
            return
        try:
            normalized = str(Path(selected).expanduser().resolve(strict=False))
        except OSError:
            normalized = str(Path(selected).expanduser())
        self._suppress_next_implicit_data_root_prompt = True
        self.data_root_combo.setCurrentText(normalized)
        self._load_config_from_current_dir()
        self._prompt_pending_data_root_switch(explicit=True)
    def _on_saved_vault_selected(self, value: str) -> None:
        selected = normalize_vault_path(value)
        if selected:
            self._activate_vault(selected, refresh_status=True)
    def _activate_vault(self, vault: str, *, refresh_status: bool) -> None:
        normalized = normalize_vault_path(vault)
        if not normalized:
            return
        self.vault_edit.setText(normalized)
        self._current_report = None
        self._status_snapshot = None
        self._latest_preflight_snapshot = None
        self._md_selected_vaults = self._normalize_md_selected_vaults(self._md_selected_vaults + [normalized], active_vault=normalized)
        self._set_saved_vaults(self._saved_vaults + [normalized], active_vault=normalized)
        self._refresh_workspace_summary()
        self._refresh_status_summary(snapshot=None)
        if refresh_status and not self._busy and not self._watch_active:
            self._load_initial_status()
    def _remove_selected_vault(self) -> None:
        selected = normalize_vault_path(self.saved_vault_combo.currentText().strip() or self.vault_edit.text().strip())
        if not selected:
            QtWidgets.QMessageBox.information(self, self._tr('not_ready_title'), self._tr('saved_vault_missing'))
            return
        self._remove_vault_path(selected)

    def _remove_selected_data_root(self) -> None:
        selected = self._selected_data_root()
        normalized_known = [self._normalized_data_root(root) for root in self._known_data_roots]
        if not selected or selected not in normalized_known:
            QtWidgets.QMessageBox.information(self, self._tr('not_ready_title'), self._tr('saved_data_root_missing'))
            return
        active_root = self._current_active_data_root()
        if selected == active_root:
            QtWidgets.QMessageBox.information(
                self,
                self._tr('data_root_switch_confirm_title'),
                self._tr('saved_data_root_active_forbidden'),
            )
            return
        try:
            self._forget_saved_data_root(selected)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, self._tr('data_root_switch_confirm_title'), str(exc))
            return
    def _mark_settings_changed(self):
        en = self._language_code.startswith('en')
        changed = (self.runtime_combo.currentText(), self.model_edit.text().strip()) != getattr(self, '_saved_model', None)
        message = 'Unsaved changes' if en else '配置尚未保存'
        if changed:
            message += ' · Check the index after saving' if en else ' · 运行时或向量模型已更改，保存后请检查索引状态'
        self.save_state.setText(message)

    def _save_only(self) -> None:
        try:
            pending_switch = self._has_pending_data_root_switch()
            config, paths = self._collect_config(False, use_data_root_input=False)
            save_config(config, paths)
            self._saved_model = (config.vector_runtime, config.vector_model)
        except Exception as exc:
            self._append_log(f"{self._tr('save_failed_title')} · {exc}")
            QtWidgets.QMessageBox.critical(self, self._tr('save_failed_title'), str(exc))
            return
        if pending_switch:
            self._prompt_pending_data_root_switch()
            return
        self._apply_config_to_controls(config, paths)
        self.statusMessageChanged.emit(self._tr('status_saved', path=paths.config_file))
        self._append_log(self._tr('log_saved_config', path=paths.config_file))
        self._refresh_status_summary(self._status_snapshot)
    def _load_config_from_current_dir(self) -> None:
        if self.save_state.text() and QtWidgets.QMessageBox.question(
            self, self._tr('load_config'), 'Discard unsaved edits?' if self._language_code.startswith('en') else '载入将覆盖未保存的设置，继续吗？',
            defaultButton=QtWidgets.QMessageBox.StandardButton.No,
        ) != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        active_vault = self.vault_edit.text().strip() or None
        selected_root = self._selected_data_root()
        try:
            probe = probe_data_root(selected_root, allow_create=True)
            paths = build_data_paths(Path(selected_root), active_vault)
        except Exception:
            self._refresh_workspace_summary()
            self._emit_query_block_state()
            return
        if self._recovery_mode and selected_root == self._recovery_root_display():
            self._refresh_workspace_summary()
            self._update_recovery_notice()
            self._emit_query_block_state()
            return
        if selected_root == self._active_data_root():
            config = load_config(materialize_data_directories(paths))
            if config is not None:
                self._apply_config_to_controls(config, build_data_paths(Path(selected_root), active_vault), activate=True)
                self._append_log(self._tr('log_loaded_config', path=paths.config_file))
                self._load_initial_status()
        elif probe.state == 'existing':
            config = load_config(paths)
            if config is not None:
                self._append_log(self._tr('log_loaded_config', path=paths.config_file))
        self._refresh_workspace_summary()
        self._emit_query_block_state()
    def _apply_recommended(self) -> None:
        self.backend_combo.setCurrentText('lancedb')
        self.model_edit.setText('BAAI/bge-m3')
        self.runtime_combo.setCurrentText('torch')
        self._refresh_device_options(self._acceleration_payload)
        self._set_device_value('auto')
        self.interval_edit.setText('10.0')
        self.build_profile_combo.setCurrentText(self._build_profile_label('balanced'))
        self.watch_peak_combo.setCurrentText(self._watch_peak_label(15))
        self._set_query_model_idle_value(DEFAULT_QUERY_MODEL_IDLE_MINUTES)
        self.log_size_spin.setValue(DEFAULT_LOG_FILE_SIZE_MB)
        self.query_trace_logging_check.setChecked(False)
        self.local_only_check.setChecked(False)
        self.force_check.setChecked(False)
        self.polling_check.setChecked(False)
        self.reranker_enabled_check.setChecked(False)
        self.export_ai_check.setChecked(False)
        self.reranker_model_edit.setText('BAAI/bge-reranker-v2-m3')
        self.reranker_batch_cpu_edit.setText('4')
        self.reranker_batch_cuda_edit.setText('8')
        self._config.rag_filter_core_enabled = True
        self._config.rag_filter_extended_enabled = False
        self._config.rag_filter_custom_rules = ''
        self._config.page_blocklist_rules = merge_page_filter_defaults('')
        self._refresh_status_summary(self._status_snapshot)
        self.statusMessageChanged.emit(self._tr('status_recommended'))
    def update_theme(self, theme: ThemeState, *, sync_follow_checkbox: bool = True) -> None:
        self._theme = theme
        self._refresh_ui_theme_preview_icons()
        if sync_follow_checkbox and hasattr(self, 'ui_follow_system_theme_check'):
            self.ui_follow_system_theme_check.blockSignals(True)
            self.ui_follow_system_theme_check.setChecked(bool(getattr(theme, 'follow_system', getattr(self._config, 'ui_follow_system_theme', True))))
            self.ui_follow_system_theme_check.blockSignals(False)
    def snapshot_view_state(self) -> dict[str, object]:
        return {
            'sub_tab_index': self.sub_tabs.currentIndex(),
            'vault_text': self.vault_edit.text(),
            'data_dir_text': self.data_dir_edit.text(),
            'saved_vaults': list(self._saved_vaults),
            'md_selected_vaults': list(self._md_selected_vaults),
            'backend': self.backend_combo.currentText(),
            'model_text': self.model_edit.text(),
            'runtime': self.runtime_combo.currentText(),
            'device': self._current_device_value(),
            'require_gpu': getattr(self, '_require_gpu', False),
            'interval_text': self.interval_edit.text(),
            'build_profile': self._build_profile_code(self.build_profile_combo.currentText()),
            'watch_peak': self._watch_peak_value(self.watch_peak_combo.currentText()),
            'log_size_mb': normalize_log_file_size_mb(self.log_size_spin.value(), DEFAULT_LOG_FILE_SIZE_MB),
            'query_trace_logging_enabled': self.query_trace_logging_check.isChecked(),
            'local_only': self.local_only_check.isChecked(),
            'force': self.force_check.isChecked(),
            'polling': self.polling_check.isChecked(),
            'ui_scale': self.ui_scale_spin.value(),
            'ui_font_family': self._selected_ui_font_family(),
            'ui_theme': self._ui_theme_code(self.ui_theme_combo.currentText()),
            'ui_theme_mode': self._resolved_ui_theme_mode_for_save(self.ui_follow_system_theme_check.isChecked()),
            'ui_follow_system_theme': self.ui_follow_system_theme_check.isChecked(),
            'ui_tooltips_enabled': self.ui_tooltips_check.isChecked(),
            'reranker_enabled': self.reranker_enabled_check.isChecked(),
            'export_ai': self.export_ai_check.isChecked(),
            'reranker_model_text': self.reranker_model_edit.text(),
            'reranker_batch_cpu_text': self.reranker_batch_cpu_edit.text(),
            'reranker_batch_cuda_text': self.reranker_batch_cuda_edit.text(),
            'current_report': self._current_report,
            'status_snapshot': self._status_snapshot,
        }
    def restore_view_state(self, state: dict[str, object] | None) -> None:
        payload = dict(state or {})
        self._device_runtime_prompt_suppressed = True
        try:
            self.vault_edit.setText(str(payload.get('vault_text') or self.vault_edit.text()))
            self.data_dir_edit.setText(str(payload.get('data_dir_text') or self.data_dir_edit.text()))
            self._set_saved_vaults(list(payload.get('saved_vaults') or self._saved_vaults), active_vault=self.vault_edit.text().strip())
            self._md_selected_vaults = self._normalize_md_selected_vaults(
                list(payload.get('md_selected_vaults') or self._md_selected_vaults),
                active_vault=self.vault_edit.text().strip(),
            )
            self._refresh_md_vault_table()
            self.backend_combo.setCurrentText(str(payload.get('backend') or self.backend_combo.currentText()))
            self.model_edit.setText(str(payload.get('model_text') or self.model_edit.text()))
            self.runtime_combo.setCurrentText(str(payload.get('runtime') or self.runtime_combo.currentText()))
            self._refresh_device_options(self._acceleration_payload)
            self._require_gpu = bool(payload.get('require_gpu', getattr(self, '_require_gpu', False)))
            self._set_device_value(payload.get('device') or self._current_device_value())
            self.interval_edit.setText(str(payload.get('interval_text') or self.interval_edit.text()))
            self.build_profile_combo.setCurrentText(self._build_profile_label(payload.get('build_profile') or self._build_profile_code(self.build_profile_combo.currentText())))
            self.watch_peak_combo.setCurrentText(self._watch_peak_label(payload.get('watch_peak') or self._watch_peak_value(self.watch_peak_combo.currentText())))
            self.log_size_spin.setValue(normalize_log_file_size_mb(payload.get('log_size_mb', self.log_size_spin.value()), DEFAULT_LOG_FILE_SIZE_MB))
            self.query_trace_logging_check.setChecked(bool(payload.get('query_trace_logging_enabled', self.query_trace_logging_check.isChecked())))
            self.local_only_check.setChecked(bool(payload.get('local_only', self.local_only_check.isChecked())))
            self.force_check.setChecked(bool(payload.get('force', self.force_check.isChecked())))
            self.polling_check.setChecked(bool(payload.get('polling', self.polling_check.isChecked())))
            self.ui_scale_spin.setValue(int(payload.get('ui_scale', self.ui_scale_spin.value()) or self.ui_scale_spin.value()))
            self._set_ui_theme_combo_code(str(payload.get('ui_theme') or self._ui_theme_code(self.ui_theme_combo.currentText())))
            self.ui_follow_system_theme_check.setChecked(bool(payload.get('ui_follow_system_theme', self.ui_follow_system_theme_check.isChecked())))
            self.ui_font_combo.setCurrentIndex(max(0, self.ui_font_combo.findData(payload.get('ui_font_family', self._selected_ui_font_family()))))
            self.ui_tooltips_check.setChecked(bool(payload.get('ui_tooltips_enabled', self.ui_tooltips_check.isChecked())))
            self.reranker_enabled_check.setChecked(bool(payload.get('reranker_enabled', self.reranker_enabled_check.isChecked())))
            self.export_ai_check.setChecked(bool(payload.get('export_ai', self.export_ai_check.isChecked())))
            self.reranker_model_edit.setText(str(payload.get('reranker_model_text') or self.reranker_model_edit.text()))
            self.reranker_batch_cpu_edit.setText(str(payload.get('reranker_batch_cpu_text') or self.reranker_batch_cpu_edit.text()))
            self.reranker_batch_cuda_edit.setText(str(payload.get('reranker_batch_cuda_text') or self.reranker_batch_cuda_edit.text()))
            self._current_report = payload.get('current_report')
            status_snapshot = payload.get('status_snapshot') if isinstance(payload.get('status_snapshot'), dict) else self._status_snapshot
            self._refresh_status_summary(status_snapshot)
            sub_tab_index = int(payload.get('sub_tab_index', 0) or 0)
            if 0 <= sub_tab_index < self.sub_tabs.count():
                self.sub_tabs.setCurrentIndex(sub_tab_index)
        finally:
            self._device_runtime_prompt_suppressed = False
    def _apply_ui_preferences(self) -> None:
        if not self._guard_pending_data_root_switch(title_key='save_failed_title'):
            return
        try:
            # Applying appearance must not commit unrelated form drafts.
            paths = self._paths
            config = load_config(paths) if paths.config_file.exists() else replace(self._initial_preferences_base)
            if config is None or Path(config.data_root).resolve() != paths.global_root.resolve():
                raise ValueError(self._tr('save_failed_title'))
            follow_system = self.ui_follow_system_theme_check.isChecked()
            config.ui_font_family = self._selected_ui_font_family()
            config.ui_theme = self._ui_theme_code(self.ui_theme_combo.currentText())
            config.ui_theme_mode = self._resolved_ui_theme_mode_for_save(follow_system)
            config.ui_follow_system_theme = follow_system
            config.ui_scale_percent = self.ui_scale_spin.value()
            config.ui_tooltips_enabled = self.ui_tooltips_check.isChecked()
            save_config(config, paths)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, self._tr('save_failed_title'), str(exc))
            return
        for field in ('ui_font_family', 'ui_theme', 'ui_theme_mode', 'ui_follow_system_theme', 'ui_scale_percent', 'ui_tooltips_enabled'):
            setattr(self._config, field, getattr(config, field))
        self.uiPreferencesChanged.emit(
            config.ui_theme,
            config.ui_scale_percent,
            config.ui_font_family,
            config.ui_theme_mode,
            config.ui_follow_system_theme,
        )
        self.tooltipPreferencesChanged.emit(bool(getattr(config, 'ui_tooltips_enabled', True)))
        self.statusMessageChanged.emit(self._tr('status_saved', path=paths.config_file))
        self._append_log(self._tr('log_saved_config', path=paths.config_file))

    def _is_model_ready(self) -> bool:
        try:
            config, paths = self._collect_config(False)
        except Exception:
            return False
        return is_local_model_ready(config, paths)
    def _open_local_dir(self, path: Path) -> None:
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(path)))
    def _open_vault_dir(self) -> None:
        try:
            config, _paths = self._collect_config(True)
        except Exception as exc:
            QtWidgets.QMessageBox.information(self, self._tr('not_ready_title'), str(exc))
            return
        self._open_local_dir(config.vault_dir)
    def _open_data_dir(self) -> None:
        try:
            _config, paths = self._collect_config(True)
        except Exception as exc:
            QtWidgets.QMessageBox.information(self, self._tr('not_ready_title'), str(exc))
            return
        self._open_local_dir(paths.root)
    def _open_exports_dir(self) -> None:
        try:
            _config, paths = self._collect_config(True)
        except Exception as exc:
            QtWidgets.QMessageBox.information(self, self._tr('not_ready_title'), str(exc))
            return
        self._open_local_dir(paths.exports_dir)
    def _open_logs_dir(self) -> None:
        try:
            _config, paths = self._collect_config(False)
        except Exception as exc:
            QtWidgets.QMessageBox.information(self, self._tr('not_ready_title'), str(exc))
            return
        self._open_local_dir(paths.logs_dir)
    def _log_directory_bytes(self, directory: Path) -> int:
        if not directory.exists():
            return 0
        total = 0
        for child in directory.rglob('*'):
            if not child.is_file():
                continue
            try:
                total += child.stat().st_size
            except OSError:
                continue
        return total
    def _refresh_log_storage_summary(self) -> None:
        if not hasattr(self, 'log_storage_summary_label'):
            return
        try:
            paths = build_data_paths(Path(self._selected_data_root()), normalize_vault_path(self.vault_edit.text().strip()) or None)
        except Exception:
            self.log_storage_summary_label.setText(self._tr('log_storage_summary_unavailable', limit=normalize_log_file_size_mb(getattr(self._config, 'log_file_size_mb', DEFAULT_LOG_FILE_SIZE_MB), DEFAULT_LOG_FILE_SIZE_MB), backups=LOG_BACKUP_COUNT + 1))
            return
        limit_mb = normalize_log_file_size_mb(self.log_size_spin.value() if hasattr(self, 'log_size_spin') else getattr(self._config, 'log_file_size_mb', DEFAULT_LOG_FILE_SIZE_MB), DEFAULT_LOG_FILE_SIZE_MB)
        total_bytes = self._log_directory_bytes(paths.logs_dir)
        self.log_storage_summary_label.setText(self._tr('log_storage_summary', path=paths.logs_dir, size=format_bytes(total_bytes), limit=limit_mb, backups=LOG_BACKUP_COUNT + 1))
    def _save_log_preferences(self) -> None:
        if not self._guard_pending_data_root_switch(title_key='save_failed_title'):
            return
        try:
            config, paths = self._collect_config(False)
            config.log_file_size_mb = normalize_log_file_size_mb(self.log_size_spin.value(), DEFAULT_LOG_FILE_SIZE_MB)
            config.query_trace_logging_enabled = self.query_trace_logging_check.isChecked()
            save_config(config, paths)
            configure_file_logging(paths, config)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, self._tr('save_failed_title'), str(exc))
            return
        self._apply_config_to_controls(config, paths)
        self._refresh_log_storage_summary()
        self.statusMessageChanged.emit(self._tr('status_log_settings_saved', limit=config.log_file_size_mb))
        self._append_log(self._tr('log_log_settings_saved', limit=config.log_file_size_mb, path=paths.logs_dir))
    def open_page_blocklist_dialog(self) -> None:
        dialog = PageBlocklistDialog(raw_rules=getattr(self._config, 'page_blocklist_rules', ''), language_code=self._language_code, theme=self._theme, parent=self)
        dialog.rulesSaved.connect(self._on_page_blocklist_saved)
        dialog.exec()
    def _on_page_blocklist_saved(self, serialized_rules: str) -> None:
        if not self._guard_pending_data_root_switch(title_key='save_failed_title'):
            return
        self._config.page_blocklist_rules = serialized_rules
        try:
            config, paths = self._collect_config(False)
            config.page_blocklist_rules = serialized_rules
            save_config(config, paths)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, self._tr('save_failed_title'), str(exc))
            return
        self._apply_config_to_controls(config, paths)
        self.statusMessageChanged.emit(self._tr('status_page_blocklist_saved'))
        self._append_log(self._tr('log_page_blocklist_saved', enabled=sum(1 for line in serialized_rules.splitlines() if line.startswith('1\t')), total=len([line for line in serialized_rules.splitlines() if line.strip()])))
        self.queryReplayRequested.emit()
    def open_sensitive_filter_dialog(self) -> None:
        dialog = SensitiveFilterDialog(
            core_enabled=getattr(self._config, 'rag_filter_core_enabled', True),
            extended_enabled=getattr(self._config, 'rag_filter_extended_enabled', False),
            custom_rules=getattr(self._config, 'rag_filter_custom_rules', ''),
            language_code=self._language_code,
            theme=self._theme,
            parent=self,
        )
        dialog.rulesSaved.connect(self._on_sensitive_filters_saved)
        dialog.exec()
    def _on_sensitive_filters_saved(self, core_enabled: bool, extended_enabled: bool, custom_rules: str) -> None:
        if not self._guard_pending_data_root_switch(title_key='save_failed_title'):
            return
        self._config.rag_filter_core_enabled = core_enabled
        self._config.rag_filter_extended_enabled = extended_enabled
        self._config.rag_filter_custom_rules = custom_rules
        try:
            config, paths = self._collect_config(False)
            config.rag_filter_core_enabled = core_enabled
            config.rag_filter_extended_enabled = extended_enabled
            config.rag_filter_custom_rules = custom_rules
            save_config(config, paths)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, self._tr('save_failed_title'), str(exc))
            return
        self._apply_config_to_controls(config, paths)
        self.statusMessageChanged.emit(self._tr('status_sensitive_filters_saved'))
        self._append_log(self._tr('log_sensitive_filters_saved'))
        self.queryReplayRequested.emit()
    def _ask_yes_no_cancel(self, title: str, body: str) -> QtWidgets.QMessageBox.StandardButton:
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle(title)
        box.setText(body)
        box.setIcon(QtWidgets.QMessageBox.Icon.Question)
        box.setStandardButtons(QtWidgets.QMessageBox.StandardButton.Yes | QtWidgets.QMessageBox.StandardButton.No | QtWidgets.QMessageBox.StandardButton.Cancel)
        return QtWidgets.QMessageBox.StandardButton(box.exec())
    def _manual_model_context(self, config: AppConfig, paths) -> dict[str, str]:
        context = model_download_guidance_context(config, paths)
        context['size'] = self._model_cost(config.vector_model, config.vector_runtime, Path(context['model_dir']))
        context['plain_text'] = self._tr(
            'manual_model_hint',
            size=context['size'],
            model=context['model'],
            model_dir=context['model_dir'],
            official_url=context['official_url'],
            mirror_url=context['mirror_url'],
            install_cli_command=context['install_cli_command'],
            official_download_command=context['official_download_command'],
            mirror_download_command=context['mirror_download_command'],
        )
        return context

    def _manual_model_hint(self, config: AppConfig, paths) -> str:
        return self._manual_model_context(config, paths)['plain_text']

    def _manual_reranker_context(self, config: AppConfig, paths) -> dict[str, str]:
        context = reranker_download_guidance_context(config, paths)
        context['size'] = self._model_cost(config.reranker_model, rank_runtime(config, Path(context['model_dir'])), Path(context['model_dir']))
        context['plain_text'] = self._tr(
            'manual_model_hint',
            size=context['size'],
            model=context['model'],
            model_dir=context['model_dir'],
            official_url=context['official_url'],
            mirror_url=context['mirror_url'],
            install_cli_command=context['install_cli_command'],
            official_download_command=context['official_download_command'],
            mirror_download_command=context['mirror_download_command'],
        )
        return context

    def _manual_reranker_hint(self, config: AppConfig, paths) -> str:
        context = self._manual_reranker_context(config, paths)
        return self._tr(
            'manual_reranker_hint',
            size=context['size'],
            model=context['model'],
            model_dir=context['model_dir'],
            official_url=context['official_url'],
            mirror_url=context['mirror_url'],
            install_cli_command=context['install_cli_command'],
            official_download_command=context['official_download_command'],
            mirror_download_command=context['mirror_download_command'],
        )
    def _ask_model_download_source(self) -> str | None:
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle(self._tr('model_source_choice_title'))
        box.setText(self._tr('model_source_choice_body'))
        box.setIcon(QtWidgets.QMessageBox.Icon.Question)
        mirror_button = box.addButton(self._tr('model_source_mirror'), QtWidgets.QMessageBox.ButtonRole.AcceptRole)
        official_button = box.addButton(self._tr('model_source_official'), QtWidgets.QMessageBox.ButtonRole.ActionRole)
        cancel_button = box.addButton(self._tr('cancel'), QtWidgets.QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(mirror_button)
        box.exec()
        clicked = box.clickedButton()
        if clicked is mirror_button:
            return 'mirror'
        if clicked is official_button:
            return 'official'
        if clicked is cancel_button:
            return None
        return None

    def _ask_reranker_download_source(self) -> str | None:
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle(self._tr('reranker_source_choice_title'))
        box.setText(self._tr('reranker_source_choice_body'))
        box.setIcon(QtWidgets.QMessageBox.Icon.Question)
        mirror_button = box.addButton(self._tr('model_source_mirror'), QtWidgets.QMessageBox.ButtonRole.AcceptRole)
        official_button = box.addButton(self._tr('model_source_official'), QtWidgets.QMessageBox.ButtonRole.ActionRole)
        cancel_button = box.addButton(self._tr('cancel'), QtWidgets.QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(mirror_button)
        box.exec()
        clicked = box.clickedButton()
        if clicked is mirror_button:
            return 'mirror'
        if clicked is official_button:
            return 'official'
        if clicked is cancel_button:
            return None
        return None
    def _model_cost(self, repo, runtime, folder):
        from ..downloads import RANK, ORT_RANK, REPOS, missing
        if repo == RANK and runtime.startswith('onnx'):
            repo = ORT_RANK
        if repo not in REPOS:
            return format_bytes(estimate_model_cache_bytes(repo, runtime))
        size = sum(n for _, n, _ in missing(repo, runtime, folder))
        label = runtime.upper() + ' · onnx-community' if repo == ORT_RANK else runtime
        return f'{format_bytes(size)} · {label}'

    def _choose_model_download_mode(self, task_label: str, config: AppConfig, paths) -> tuple[str, str | None] | None:
        model_dir = get_local_model_dir(config, paths)
        model_dir.mkdir(parents=True, exist_ok=True)
        choice = self._ask_yes_no_cancel(self._tr('model_prompt_title'), self._tr('model_download_choice_body', task=task_label, model=config.vector_model, size=self._model_cost(config.vector_model, config.vector_runtime, model_dir), model_dir=model_dir))
        if choice == QtWidgets.QMessageBox.StandardButton.Yes:
            self._append_log(self._tr('log_model_download_prompt'))
            source = self._ask_model_download_source()
            if not source:
                self.statusMessageChanged.emit(self._tr('model_prompt_declined'))
                self._append_log(self._tr('log_model_download_declined'))
                return None
            return 'auto', source
        if choice == QtWidgets.QMessageBox.StandardButton.No:
            context = self._manual_model_context(config, paths)
            dialog = ModelDownloadDialog(language_code=self._language_code, theme=self._theme, context=context, parent=self)
            dialog.exec()
            self.statusMessageChanged.emit(self._tr('status_manual_download_waiting'))
            self._append_log(self._tr('log_manual_download_hint', model=config.vector_model))
            return 'manual', None
        self.statusMessageChanged.emit(self._tr('model_prompt_declined'))
        self._append_log(self._tr('log_model_download_declined'))
        return None
    def _choose_reranker_download_mode(self, task_label: str, config: AppConfig, paths) -> tuple[str, str | None] | None:
        model_dir = get_local_reranker_dir(config, paths)
        model_dir.mkdir(parents=True, exist_ok=True)
        choice = self._ask_yes_no_cancel(self._tr('model_prompt_title'), self._tr('reranker_download_choice_body', task=task_label, model=config.reranker_model, size=self._model_cost(config.reranker_model, rank_runtime(config, model_dir), model_dir), model_dir=model_dir))
        if choice == QtWidgets.QMessageBox.StandardButton.Yes:
            self._append_log(self._tr('log_reranker_download_prompt'))
            source = self._ask_reranker_download_source()
            if not source:
                self.statusMessageChanged.emit(self._tr('status_reranker_download_declined'))
                self._append_log(self._tr('log_reranker_download_declined'))
                return None
            return 'auto', source
        if choice == QtWidgets.QMessageBox.StandardButton.No:
            context = self._manual_reranker_context(config, paths)
            dialog = ModelDownloadDialog(language_code=self._language_code, theme=self._theme, context=context, parent=self)
            dialog.exec()
            self.statusMessageChanged.emit(self._tr('status_manual_download_waiting'))
            self._append_log(self._tr('log_manual_reranker_hint', model=config.reranker_model))
            return 'manual', None
        self.statusMessageChanged.emit(self._tr('status_reranker_download_declined'))
        self._append_log(self._tr('log_reranker_download_declined'))
        return None
    def _prepare_model_for_followup(self, label_key: str, require_vault: bool, followup) -> bool:
        try:
            config, paths = self._collect_config(require_vault)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, self._tr('cannot_start_title'), str(exc))
            return False
        choice = self._choose_model_download_mode(self._tr(label_key), config, paths)
        if choice is None or choice[0] != 'auto':
            return False
        download_source = choice[1] or 'official'
        if config.vector_local_files_only and not is_local_model_ready(config, paths):
            allow_remote = QtWidgets.QMessageBox.question(self, self._tr('model_prompt_title'), self._tr('model_prompt_local_only', manual_hint=self._manual_model_hint(config, paths)))
            if allow_remote != QtWidgets.QMessageBox.StandardButton.Yes:
                self.statusMessageChanged.emit(self._tr('model_prompt_declined'))
                self._append_log(self._tr('log_model_download_declined'))
                return False
            self.local_only_check.setChecked(False)
        self._run_bootstrap_model(followup=followup, download_source=download_source)
        return True
    def _task_profile(self, label_key: str, config: AppConfig, paths) -> tuple[str, str]:
        if label_key == 'preflight_button':
            return self._tr('task_eta_preflight'), self._tr('task_detail_preflight')
        if label_key == 'bootstrap_button':
            if is_local_model_ready(config, paths):
                return self._tr('task_eta_bootstrap_cached'), self._tr('task_detail_bootstrap_cached')
            return self._tr('task_eta_bootstrap_download'), self._tr('task_detail_bootstrap_download', model=config.vector_model)
        if label_key == 'bootstrap_reranker_button':
            if is_local_reranker_ready(config, paths):
                return self._tr('task_eta_bootstrap_cached'), self._tr('task_detail_reranker_cached')
            return self._tr('task_eta_bootstrap_download'), self._tr('task_detail_reranker_download', model=config.reranker_model)
        if label_key in {'rebuild_button', 'resume_rebuild_task'}:
            return self._tr('task_eta_rebuild'), self._tr('task_detail_rebuild')
        if label_key == 'refresh_button':
            return self._tr('task_eta_refresh'), self._tr('task_detail_refresh')
        if label_key == 'clear_button':
            return self._tr('task_eta_refresh'), self._tr('task_detail_refresh')
        return self._tr('task_eta_unknown'), self._tr('task_detail_unknown')
    def _is_rebuild_task(self, label_key: str | None) -> bool:
        return label_key in {'rebuild_button', 'resume_rebuild_task'}
    def _refresh_task_controls(self) -> None:
        visible = self._busy and self._is_rebuild_task(self._active_task_key)
        self.rebuild_pause_button.setVisible(visible)
        self.rebuild_cancel_button.setVisible(visible)
        if not visible:
            return
        paused = self._rebuild_pause_event.is_set()
        self.rebuild_pause_button.setText(self._tr('resume_rebuild_button') if paused else self._tr('pause_rebuild'))
        self._set_button_variant(self.rebuild_pause_button, 'primary' if paused else 'secondary')
    def _set_task_progress_busy(self) -> None:
        self.task_progress.setRange(0, 0)
        self.task_progress.setValue(0)
        self.task_progress.setFormat('')
        self.task_progress.setTextVisible(False)
    def _set_task_progress_counts(self, current: int, total: int, percent: float) -> None:
        safe_total = max(int(total), 1)
        safe_current = max(0, min(int(current), safe_total))
        safe_percent = max(0.0, min(float(percent), 100.0))
        self.task_progress.setRange(0, 100)
        self.task_progress.setValue(int(round(safe_percent)))
        self.task_progress.setFormat(f'{safe_current}/{safe_total} · {safe_percent:.0f}%')
        self.task_progress.setTextVisible(True)
    def _set_task_progress_percent(self, percent: float, *, format_text: str = '') -> None:
        safe_percent = max(0.0, min(float(percent), 100.0))
        self.task_progress.setRange(0, 100)
        self.task_progress.setValue(int(round(safe_percent)))
        self.task_progress.setFormat(format_text or f'{safe_percent:.0f}%')
        self.task_progress.setTextVisible(True)
    def _start_task_feedback(self, label_key: str, config: AppConfig, paths) -> None:
        eta_text, detail_text = self._task_profile(label_key, config, paths)
        self._active_task_key = label_key
        self._latest_task_progress = None
        self._rebuild_pause_event.clear()
        self._rebuild_cancel_event.clear()
        self._task_started_at = time.time()
        self._task_paused_started_at = 0.0
        self._task_paused_total_seconds = 0.0
        self._task_last_eta_text = self._tr('task_eta_label', value=eta_text)
        self.task_state_label.setText(self._tr('task_running', task=self._tr(label_key)))
        if self._md_batch_current_vault and self._md_batch_snapshot:
            detail_text = f"{detail_text}\n{self._tr('md_batch_detail', current=Path(self._md_batch_current_vault).name or self._md_batch_current_vault, index=len(self._md_batch_results) + 1, total=len(self._md_batch_snapshot))}"
        self.task_detail_label.setText(detail_text)
        self.task_percent_label.setText(self._tr('task_percent_idle'))
        self.task_elapsed_label.setText(self._tr('task_elapsed', value='00:00'))
        self.task_eta_label.setText(self._task_last_eta_text)
        self._set_task_progress_busy()
        self._task_timer.start()
        self._refresh_task_controls()
        self._emit_query_block_state()
    def _freeze_task_progress_visual(self) -> None:
        payload = dict(self._latest_task_progress or {})
        stage = str(payload.get('stage') or '').strip().lower()
        current = int(payload.get('current', 0) or 0)
        total = int(payload.get('total', 0) or 0)
        percent = float(payload.get('overall_percent', 0.0) or 0.0)
        if total > 0:
            if 'overall_percent' not in payload and current > 0:
                percent = (current / max(total, 1)) * 100.0
            if stage == 'vectorizing':
                encoded = max(0, min(int(payload.get('encoded_count', current) or current), total))
                written = max(0, min(int(payload.get('written_count', current) or current), total))
                self._set_task_progress_counts(written, total, percent)
                self.task_percent_label.setText(self._tr('task_percent_vector_label', percent=percent, written=written, total=total))
            else:
                self._set_task_progress_counts(current, total, percent)
                self.task_percent_label.setText(self._tr('task_percent_label', percent=percent, current=current, total=total))
            return
        self._set_task_progress_percent(percent)
        if payload:
            stage_map = {
                'preflight_scan': 'task_stage_preflight_scan',
                'preflight_finalize': 'task_stage_preflight_finalize',
                'rendering': 'resume_phase_rendering',
                'vectorizing': 'resume_phase_vectorizing',
            }
            stage_key = stage_map.get(stage)
            if stage_key is not None:
                self.task_percent_label.setText(self._tr('task_percent_stage', stage=self._tr(stage_key)))
            else:
                self.task_percent_label.setText(self._tr('task_percent_idle'))
        else:
            self.task_percent_label.setText(self._tr('task_percent_idle'))
    def _stop_task_feedback(self) -> None:
        self._task_timer.stop()
        self._rebuild_pause_event.clear()
        self._rebuild_cancel_event.clear()
        self._latest_task_progress = None
        self._active_task_key = None
        self._task_started_at = 0.0
        self._task_paused_started_at = 0.0
        self._task_paused_total_seconds = 0.0
        self.task_state_label.setText(self._tr('task_idle'))
        self.task_detail_label.setText(self._tr('task_idle_detail'))
        self.task_percent_label.setText(self._tr('task_percent_idle'))
        self.task_elapsed_label.setText(self._tr('task_elapsed', value='00:00'))
        self.task_eta_label.setText(self._tr('task_eta_idle'))
        self.task_progress.setRange(0, 100)
        self.task_progress.setValue(0)
        self.task_progress.setFormat('')
        self.task_progress.setTextVisible(False)
        self._refresh_task_controls()
        self._emit_query_block_state()
    def _tick_task_feedback(self) -> None:
        if not self._busy:
            return
        if not (self._rebuild_pause_event.is_set() and self._is_rebuild_task(self._active_task_key)):
            self.task_elapsed_label.setText(self._tr('task_elapsed', value=self._format_elapsed(self._current_task_elapsed_seconds())))
    def _render_vector_tuning(self, payload: dict[str, object]) -> str:
        encode_batch = int(payload.get('encode_batch_size', 0) or 0)
        write_batch = int(payload.get('write_batch_size', 0) or 0)
        if encode_batch <= 0 and write_batch <= 0:
            return ''
        sample_payload = payload.get('resource_sample')
        metrics = self._tr('none_value')
        if isinstance(sample_payload, dict):
            try:
                metrics = format_resource_sample(ResourceSample(**sample_payload)) or self._tr('none_value')
            except Exception:
                metrics = self._tr('none_value')
        return self._tr('task_detail_rebuild_vector_tuning', profile=self._build_profile_label(str(payload.get('build_profile', 'balanced'))), encode_batch=encode_batch, write_batch=write_batch, metrics=metrics, action=self._tr(f"vector_tuning_action_{str(payload.get('tuning_action', 'steady')).strip().lower() or 'steady'}"), reason=self._tr(f"vector_tuning_reason_{str(payload.get('tuning_reason', 'stable')).strip().lower() or 'stable'}"), encoded_count=int(payload.get('encoded_count', 0) or 0), written_count=int(payload.get('written_count', 0) or 0), queue_depth=int(payload.get('write_queue_depth', 0) or 0), queue_capacity=int(payload.get('write_queue_capacity', 0) or 0), flush_count=int(payload.get('write_flush_count', 0) or 0), prepare_seconds=f"{float(payload.get('prepare_elapsed_total_ms', 0.0) or 0.0) / 1000.0:.1f}", write_seconds=f"{float(payload.get('write_elapsed_total_ms', 0.0) or 0.0) / 1000.0:.1f}")
    def _update_task_progress(self, payload: dict[str, object]) -> None:
        previous = self._latest_task_progress or {}
        if payload.get('resource_state') and previous.get('resource_state') != payload['resource_state']:
            from ..resource_pacing import notice_text
            self._append_log(notice_text(payload, self._language_code.startswith('en')))
        self._latest_task_progress = payload
        stage = str(payload.get('stage') or '').strip().lower()
        current = int(payload.get('current', 0) or 0)
        total = int(payload.get('total', 0) or 0)
        percent = float(payload.get('overall_percent', 0.0) or 0.0)
        encoded = max(0, min(int(payload.get('encoded_count', current) or current), total)) if total > 0 else max(0, int(payload.get('encoded_count', current) or current))
        written = max(0, min(int(payload.get('written_count', current) or current), total)) if total > 0 else max(0, int(payload.get('written_count', current) or current))
        if total > 0:
            if 'overall_percent' not in payload and current > 0:
                percent = (current / max(total, 1)) * 100.0
            if stage == 'vectorizing':
                self._set_task_progress_counts(written, total, percent)
                self.task_percent_label.setText(self._tr('task_percent_vector_label', percent=percent, written=written, total=total))
            else:
                self._set_task_progress_counts(current, total, percent)
                self.task_percent_label.setText(self._tr('task_percent_label', percent=percent, current=current, total=total))
        else:
            self._set_task_progress_busy()
            if stage in {'rendering', 'vectorizing'}:
                self.task_percent_label.setText(self._tr('task_percent_stage', stage=self._tr(f'resume_phase_{stage}' if stage != 'vectorizing' else 'resume_phase_vectorizing')))
            elif stage == 'preflight_scan':
                self.task_percent_label.setText(self._tr('task_percent_stage', stage=self._tr('task_stage_preflight_scan')))
            elif stage == 'preflight_finalize':
                percent = percent or 98.0
                self._set_task_progress_percent(percent)
                self.task_percent_label.setText(self._tr('task_percent_stage', stage=self._tr('task_stage_preflight_finalize')))
            else:
                self.task_percent_label.setText(self._tr('task_percent_idle'))
        eta_seconds = payload.get('eta_seconds')
        if (stage == 'vectorizing' and previous.get('stage') == stage
                and previous.get('written_count') == payload.get('written_count')
                and previous.get('eta_seconds') is not None):
            eta_seconds = previous['eta_seconds']
            self._latest_task_progress = dict(payload, eta_seconds=eta_seconds)
        if eta_seconds is not None and not (self._rebuild_pause_event.is_set() and self._is_rebuild_task(self._active_task_key)):
            self._task_last_eta_text = self._tr('task_eta_label', value=format_duration(int(max(float(eta_seconds), 0.0))))
            self.task_eta_label.setText(self._task_last_eta_text)
        if self._rebuild_pause_event.is_set() and self._is_rebuild_task(self._active_task_key):
            self._refresh_task_controls()
            return
        if stage == 'preflight_scan':
            self.task_detail_label.setText(self._tr('task_detail_preflight_scan', current=max(current, 0), path=str(payload.get('current_path') or self._tr('none_value'))))
        elif stage == 'preflight' and total > 0:
            self.task_detail_label.setText(self._tr('task_detail_preflight_progress', current=current, total=total, path=str(payload.get('current_path') or self._tr('none_value'))))
        elif stage == 'preflight_finalize':
            self.task_detail_label.setText(self._tr('task_detail_preflight_finalize', path=str(payload.get('current_path') or self._tr('none_value'))))
        elif stage == 'indexing' and total > 0:
            self.task_detail_label.setText(self._tr('task_detail_rebuild_progress', current=current, total=total, path=str(payload.get('current_path') or self._tr('none_value'))))
        elif stage == 'rendering':
            self.task_detail_label.setText(self._tr('task_detail_rebuild_rendering_progress', current=current, total=total) if total > 0 else self._tr('task_detail_rebuild_rendering'))
        elif stage == 'vectorizing':
            stage_status = str(payload.get('stage_status') or '').strip().lower()
            if payload.get('resource_state'):
                from ..resource_pacing import notice_text
                detail = self._tr('task_detail_rebuild_vectorizing_counts', encoded=encoded, written=written, total=total)
                self.task_detail_label.setText(detail + '\n' + notice_text(payload, self._language_code.startswith('en')))
            elif stage_status == 'loading_model' and current <= 0:
                self.task_detail_label.setText(self._tr('task_detail_rebuild_vector_loading'))
            else:
                if stage_status == 'recovering':
                    detail = self._tr('task_detail_rebuild_vector_recovering', encoded=encoded, written=written, total=total)
                elif stage_status == 'backpressure':
                    detail = self._tr('task_detail_rebuild_vector_backpressure', encoded=encoded, written=written, total=total)
                elif stage_status == 'flushing':
                    detail = self._tr('task_detail_rebuild_vector_flushing', encoded=encoded, written=written, total=total)
                else:
                    detail = self._tr('task_detail_rebuild_vectorizing_counts', encoded=encoded, written=written, total=total)
                tuning = self._render_vector_tuning(payload)
                detail_text = f'{detail}\n{tuning}' if tuning else detail
                if payload.get('watchdog_stalled'):
                    detail_text = f"{detail_text}\n{self._tr('task_detail_rebuild_watchdog', seconds=float(payload.get('watchdog_wait_seconds', 0.0) or 0.0), report=str(payload.get('watchdog_report_path') or self._tr('none_value')))}"
                self.task_detail_label.setText(detail_text)
        elif payload.get('watchdog_stalled'):
            self.task_detail_label.setText(self._tr('task_detail_rebuild_watchdog', seconds=float(payload.get('watchdog_wait_seconds', 0.0) or 0.0), report=str(payload.get('watchdog_report_path') or self._tr('none_value'))))
        self._refresh_task_controls()
    def _start_service_task(
        self,
        label_key: str,
        runner,
        on_success,
        *,
        require_vault: bool,
        vault_override: str | None = None,
        persist_config: bool = True,
        activate_runtime: bool = True,
    ) -> None:
        if not self._guard_pending_data_root_switch(title_key='cannot_start_title'):
            return
        if self._busy:
            QtWidgets.QMessageBox.information(self, self._tr('busy_title'), self._tr('busy_body'))
            return
        if self._watch_active:
            QtWidgets.QMessageBox.information(self, self._tr('stop_watch_first_title'), self._tr('stop_watch_first_body'))
            return
        try:
            config, paths = self._collect_config(require_vault, vault_override=vault_override)
            if persist_config:
                save_config(config, paths)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, self._tr('cannot_start_title'), str(exc))
            return
        if activate_runtime:
            self._apply_config_to_controls(config, paths)
        self._busy = True
        self.statusMessageChanged.emit(f"{self._tr(label_key)}…")
        self._task_success_handler = on_success
        self._task_outcome_kind = None
        self._task_outcome_payload = None
        self._task_outcome_message = ''
        self._task_outcome_traceback = ''
        self._start_task_feedback(label_key, config, paths)
        worker = ServiceTaskWorker(config=config, paths=paths, runner=runner, pause_event=self._rebuild_pause_event if self._is_rebuild_task(label_key) else None, cancel_event=self._rebuild_cancel_event if self._is_rebuild_task(label_key) else None)
        worker.progress.connect(self._on_task_progress)
        worker.succeeded.connect(self._on_task_success)
        worker.cancelled.connect(self._on_task_cancelled)
        worker.runtimeError.connect(self._on_task_runtime_error)
        worker.failed.connect(self._on_task_failed)
        worker.finished.connect(self._on_task_finished)
        self._task_worker = worker
        worker.start()
    def _on_task_progress(self, payload: object) -> None:
        if isinstance(payload, dict):
            self._update_task_progress(payload)
    def _on_task_success(self, payload: object) -> None:
        self._task_outcome_kind = 'success'
        self._task_outcome_payload = payload
    def _on_task_cancelled(self, snapshot: object) -> None:
        self._task_outcome_kind = 'cancelled'
        self._task_outcome_payload = snapshot
    def _on_task_runtime_error(self, message: str) -> None:
        self._task_outcome_kind = 'runtime-error'
        self._task_outcome_message = message
    def _on_task_failed(self, message: str, traceback_text: str) -> None:
        self._task_outcome_kind = 'failed'
        self._task_outcome_message = message
        self._task_outcome_traceback = traceback_text
    def _on_task_finished(self) -> None:
        label_key = self._active_task_key
        handler = self._task_success_handler
        outcome_kind = self._task_outcome_kind
        outcome_payload = self._task_outcome_payload
        outcome_message = self._task_outcome_message
        outcome_traceback = self._task_outcome_traceback
        self._busy = False
        self._task_worker = None
        self._task_success_handler = None
        self._task_outcome_kind = None
        self._task_outcome_payload = None
        self._task_outcome_message = ''
        self._task_outcome_traceback = ''
        self._stop_task_feedback()
        if outcome_kind == 'success':
            if self._is_rebuild_task(label_key):
                self._set_task_progress_percent(100)
                self.task_state_label.setText('Index built' if self._language_code.startswith('en') else '建库完成')
                self.task_detail_label.clear()
                self.task_percent_label.clear()
                self.task_eta_label.clear()
                self.task_elapsed_label.clear()
            if handler is not None:
                handler(outcome_payload)
            self._handle_markdown_batch_outcome('success')
            self._schedule_markdown_status_refresh()
            return
        if outcome_kind == 'cancelled':
            if isinstance(outcome_payload, dict):
                self._refresh_status_summary(outcome_payload)
            if self._is_rebuild_task(label_key):
                self.statusMessageChanged.emit(self._tr('status_rebuild_cancelled'))
                self._append_log(self._tr('log_rebuild_cancelled'))
            else:
                self.statusMessageChanged.emit(self._tr('status_failed', label=self._tr(label_key or 'refresh_button')))
            self._handle_markdown_batch_outcome('cancelled')
            self._schedule_markdown_status_refresh()
            return
        if outcome_kind == 'runtime-error':
            self.statusMessageChanged.emit(self._tr('status_failed', label=self._tr(label_key or 'refresh_button')))
            self._append_log(outcome_message, focus_log=True)
            if not self._show_runtime_guidance_from_error(outcome_message):
                QtWidgets.QMessageBox.critical(self, self._tr(label_key or 'refresh_button'), outcome_message)
            self._handle_markdown_batch_outcome('failed', message=outcome_message)
            self._schedule_markdown_status_refresh()
            return
        if outcome_kind == 'failed':
            self.statusMessageChanged.emit(self._tr('status_failed', label=self._tr(label_key or 'refresh_button')))
            self._append_log(outcome_traceback.strip() or outcome_message, focus_log=True)
            QtWidgets.QMessageBox.critical(self, self._tr(label_key or 'refresh_button'), outcome_message or outcome_traceback)
            self._handle_markdown_batch_outcome('failed', message=outcome_message or outcome_traceback)
            self._schedule_markdown_status_refresh()
    def _toggle_rebuild_pause(self) -> None:
        if not self._busy or not self._is_rebuild_task(self._active_task_key):
            return
        if self._rebuild_pause_event.is_set():
            if self._task_paused_started_at:
                self._task_paused_total_seconds += max(time.time() - self._task_paused_started_at, 0.0)
            self._task_paused_started_at = 0.0
            self._rebuild_pause_event.clear()
            self.statusMessageChanged.emit(self._tr('status_rebuild_resumed'))
            self._append_log(self._tr('log_rebuild_resumed'))
            self.task_state_label.setText(self._tr('task_running', task=self._tr(self._active_task_key or 'rebuild_button')))
            if self._latest_task_progress is not None:
                self._update_task_progress(dict(self._latest_task_progress))
        else:
            self._rebuild_pause_event.set()
            self._task_paused_started_at = time.time()
            self._freeze_task_progress_visual()
            self.statusMessageChanged.emit(self._tr('status_rebuild_paused'))
            self._append_log(self._tr('log_rebuild_paused'))
            self.task_state_label.setText(self._tr('task_paused', task=self._tr(self._active_task_key or 'rebuild_button')))
            self.task_detail_label.setText(self._tr('task_detail_rebuild_paused'))
            self.task_eta_label.setText(self._tr('task_eta_paused', value=self._task_last_eta_text))
        self._refresh_task_controls()
    def _cancel_rebuild(self) -> None:
        if not self._busy or not self._is_rebuild_task(self._active_task_key):
            return
        answer = QtWidgets.QMessageBox.question(self, self._tr('cancel_rebuild_confirm_title'), self._tr('cancel_rebuild_confirm_body'))
        if answer != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        if self._task_paused_started_at:
            self._task_paused_total_seconds += max(time.time() - self._task_paused_started_at, 0.0)
            self._task_paused_started_at = 0.0
        self._rebuild_pause_event.clear()
        self._rebuild_cancel_event.set()
        self._freeze_task_progress_visual()
        self.task_state_label.setText(self._tr('task_state_cancelling'))
        self.task_detail_label.setText(self._tr('task_detail_rebuild_cancelling'))
        self.statusMessageChanged.emit(self._tr('status_rebuild_cancel_requested'))
        self._append_log(self._tr('log_rebuild_cancel_requested'))
        self._refresh_task_controls()
    def _offer_resume_rebuild(self, config: AppConfig, paths, payload) -> None:
        pending = payload.get('pending_rebuild') if isinstance(payload, dict) else None
        if not isinstance(pending, dict):
            return
        workspace_id = str(payload.get('workspace_id') or paths.root.name)
        if self._resume_prompt_workspace_id == workspace_id:
            return
        self._resume_prompt_workspace_id = workspace_id
        phase_label = self._tr(f"resume_phase_{str(pending.get('phase') or 'indexing').strip().lower()}")
        self._append_log(self._tr('log_resume_found', completed=int(pending.get('completed', 0) or 0), total=int(pending.get('total', 0) or 0), phase=phase_label))
        answer = QtWidgets.QMessageBox.question(self, self._tr('resume_rebuild_title'), self._tr('resume_rebuild_body', phase=phase_label, completed=int(pending.get('completed', 0) or 0), total=int(pending.get('total', 0) or 0)))
        if answer == QtWidgets.QMessageBox.StandardButton.Yes:
            self._append_log(self._tr('log_resume_continue'))
            self._run_rebuild(resume=True)
            return
        service = OmniClipService(config, paths)
        try:
            service.discard_pending_rebuild()
            snapshot = service.status_snapshot()
        finally:
            service.close()
        self._refresh_status_summary(snapshot)
        self.statusMessageChanged.emit(self._tr('status_resume_discarded'))
        self._append_log(self._tr('log_resume_discarded'))

    def _markdown_batch_vaults(self) -> list[str]:
        return self._selected_markdown_vaults()

    def _start_markdown_batch_task(self, label_key: str, runner, on_success) -> bool:
        if not self._guard_pending_data_root_switch(title_key='cannot_start_title'):
            return False
        if self._busy:
            QtWidgets.QMessageBox.information(self, self._tr('busy_title'), self._tr('busy_body'))
            return False
        if self._watch_active:
            QtWidgets.QMessageBox.information(self, self._tr('stop_watch_first_title'), self._tr('stop_watch_first_body'))
            return False
        vaults = self._markdown_batch_vaults()
        if not vaults:
            QtWidgets.QMessageBox.information(self, self._tr('not_ready_title'), self._tr('md_vault_query_empty'))
            return False
        self._md_batch_snapshot = tuple(vaults)
        self._md_batch_queue = [{'vault': vault, 'label_key': label_key, 'runner': runner, 'on_success': on_success} for vault in vaults]
        self._md_batch_results = []
        self._md_batch_label_key = label_key
        self._continue_markdown_batch_task()
        return True

    def _continue_markdown_batch_task(self) -> None:
        if not self._md_batch_queue:
            return
        task = self._md_batch_queue.pop(0)
        self._md_batch_current_vault = str(task.get('vault') or '')
        self._start_service_task(
            str(task.get('label_key') or 'refresh_button'),
            task.get('runner'),
            task.get('on_success'),
            require_vault=True,
            vault_override=self._md_batch_current_vault,
            persist_config=False,
            activate_runtime=False,
        )

    def _finalize_markdown_batch(self) -> None:
        success_count = sum(1 for item in self._md_batch_results if item.get('outcome') == 'success')
        failed_count = sum(1 for item in self._md_batch_results if item.get('outcome') == 'failed')
        cancelled_count = sum(1 for item in self._md_batch_results if item.get('outcome') == 'cancelled')
        self._append_log(
            self._tr(
                'md_batch_finished',
                total=len(self._md_batch_snapshot),
                success=success_count,
                failed=failed_count,
                cancelled=cancelled_count,
            )
        )
        self._md_batch_queue = []
        self._md_batch_snapshot = ()
        self._md_batch_label_key = None
        self._md_batch_current_vault = ''
        self._schedule_markdown_status_refresh()

    def _handle_markdown_batch_outcome(self, outcome_kind: str, *, message: str = '') -> bool:
        if not self._md_batch_snapshot or not self._md_batch_current_vault:
            return False
        self._md_batch_results.append(
            {
                'vault': self._md_batch_current_vault,
                'outcome': outcome_kind,
                'message': message,
            }
        )
        if outcome_kind == 'cancelled':
            self._md_batch_queue = []
        if self._md_batch_queue:
            QtCore.QTimer.singleShot(0, self._continue_markdown_batch_task)
        else:
            self._finalize_markdown_batch()
        return True

    def _run_markdown_preflight_for_vault(self, vault: str) -> None:
        self._start_service_task(
            'preflight_button',
            lambda service, emit, pause, cancel: {'report': service.estimate_space(on_progress=emit, pause_event=pause, cancel_event=cancel), 'status': service.status_snapshot()},
            self._after_preflight,
            require_vault=True,
            vault_override=vault,
            persist_config=False,
            activate_runtime=False,
        )

    def _run_markdown_rebuild_for_vault(self, vault: str) -> None:
        def runner(service, emit, pause, cancel):
            report = service.estimate_space(on_progress=emit, pause_event=pause, cancel_event=cancel)
            if not report.can_proceed and not self.force_check.isChecked():
                return {'blocked': True, 'report': report}
            stats = service.rebuild_index(resume=False, on_progress=emit, pause_event=pause, cancel_event=cancel)
            return {'blocked': False, 'report': report, 'stats': stats, 'status': service.status_snapshot(), 'resumed': False}
        self._start_service_task(
            'rebuild_button',
            runner,
            self._after_rebuild,
            require_vault=True,
            vault_override=vault,
            persist_config=False,
            activate_runtime=False,
        )
    def _run_preflight(self) -> None:
        if len(self._selected_markdown_vaults()) > 1:
            self._start_markdown_batch_task(
                'preflight_button',
                lambda service, emit, pause, cancel: {'report': service.estimate_space(on_progress=emit, pause_event=pause, cancel_event=cancel), 'status': service.status_snapshot()},
                self._after_preflight,
            )
            return
        self._start_service_task('preflight_button', lambda service, emit, pause, cancel: {'report': service.estimate_space(on_progress=emit, pause_event=pause, cancel_event=cancel), 'status': service.status_snapshot()}, self._after_preflight, require_vault=True)
    def _run_bootstrap_model(self, *, followup=None, download_source: str | None = None) -> None:
        if not self._guard_pending_data_root_switch(title_key='cannot_start_title'):
            return
        try:
            config, paths = self._collect_config(True)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, self._tr('cannot_start_title'), str(exc))
            return
        if is_local_model_ready(config, paths):
            self.statusMessageChanged.emit(self._tr('status_model_already_ready'))
            self._append_log(self._tr('log_model_already_ready', model=config.vector_model))
            QtWidgets.QMessageBox.information(self, self._tr('model_ready_title'), self._tr('model_ready_body', model=config.vector_model))
            return
        normalized_download_source = (download_source or '').strip().lower()
        if not normalized_download_source:
            choice = self._choose_model_download_mode(self._bootstrap_button_text(), config, paths)
            if choice is None or choice[0] != 'auto':
                return
            normalized_download_source = str(choice[1] or 'official').strip().lower() or 'official'
        if config.vector_local_files_only and not is_local_model_ready(config, paths):
            allow_remote = QtWidgets.QMessageBox.question(
                self,
                self._tr('model_prompt_title'),
                self._tr('model_prompt_local_only', manual_hint=self._manual_model_hint(config, paths)),
            )
            if allow_remote != QtWidgets.QMessageBox.StandardButton.Yes:
                self.statusMessageChanged.emit(self._tr('model_prompt_declined'))
                self._append_log(self._tr('log_model_download_declined'))
                return
            self.local_only_check.setChecked(False)
            config, paths = self._collect_config(True)
        target_dir = get_local_model_dir(config, paths)
        log_path = self._create_download_log_file(
            paths=paths,
            label_key='bootstrap_button',
            model_name=config.vector_model,
            target_dir=target_dir,
            download_source=normalized_download_source,
            kind='vector-model',
        )
        start_message = self._tr(
            'status_model_download_started',
            model=config.vector_model,
            source=self._tr(f'model_source_{normalized_download_source}'),
        )
        self._start_download_task(
            label_key='bootstrap_button',
            config=config,
            paths=paths,
            download_kind='vector',
            repo_id=config.vector_model,
            target_dir=target_dir,
            hf_home_dir=paths.cache_dir / 'models' / '_hf_home',
            download_source=normalized_download_source,
            on_success=lambda payload: self._after_model_download(payload, followup=followup),
            on_failure=lambda message, traceback_text, active_log_path: self._handle_model_download_failure(
                config,
                paths,
                message,
                traceback_text,
                active_log_path,
            ),
            log_path=log_path,
            terminal_title=f'Caelune - {config.vector_model}',
            start_message=start_message,
            success_payload_builder=lambda: self._build_model_download_success_payload(config, paths),
            local_files_only=bool(getattr(config, 'vector_local_files_only', False)),
        )
    def _run_bootstrap_reranker(self) -> None:
        if not self._guard_pending_data_root_switch(title_key='cannot_start_title'):
            return
        try:
            config, paths = self._collect_config(False)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, self._tr('cannot_start_title'), str(exc))
            return
        if is_local_reranker_ready(config, paths):
            self.statusMessageChanged.emit(self._tr('status_reranker_already_ready'))
            self._append_log(self._tr('log_reranker_already_ready', model=config.reranker_model))
            QtWidgets.QMessageBox.information(self, self._tr('reranker_ready_title'), self._tr('reranker_ready_body', model=config.reranker_model))
            return
        choice = self._choose_reranker_download_mode(self._tr('bootstrap_reranker_button'), config, paths)
        if choice is None or choice[0] != 'auto':
            return
        normalized_download_source = str(choice[1] or 'official').strip().lower() or 'official'
        target_dir = get_local_reranker_dir(config, paths)
        log_path = self._create_download_log_file(
            paths=paths,
            label_key='bootstrap_reranker_button',
            model_name=config.reranker_model,
            target_dir=target_dir,
            download_source=normalized_download_source,
            kind='reranker-model',
        )
        start_message = self._tr(
            'status_reranker_download_started',
            model=config.reranker_model,
            source=self._tr(f'model_source_{normalized_download_source}'),
        )
        from ..reranker import reranker_repository
        self._start_download_task(
            label_key='bootstrap_reranker_button',
            config=config,
            paths=paths,
            download_kind='reranker',
            repo_id=reranker_repository(config),
            target_dir=target_dir,
            hf_home_dir=paths.cache_dir / 'models' / '_hf_home',
            download_source=normalized_download_source,
            on_success=self._after_bootstrap_reranker,
            on_failure=lambda message, traceback_text, active_log_path: self._handle_reranker_download_failure(
                config,
                paths,
                message,
                traceback_text,
                active_log_path,
            ),
            log_path=log_path,
            terminal_title=f'Caelune - {config.reranker_model}',
            start_message=start_message,
            success_payload_builder=lambda: self._build_reranker_download_success_payload(config, paths),
        )

    def _after_model_download(self, payload, *, followup=None) -> None:
        result = payload['result']
        snapshot = payload.get('status')
        self._refresh_status_summary(snapshot)
        self.statusMessageChanged.emit(self._tr('status_bootstrap_done'))
        self._append_log(
            self._tr(
                'log_bootstrap_done',
                model=result.get('model'),
                dimension=result.get('dimension'),
                cache=format_bytes(int(result.get('cache_bytes', 0))),
            )
        )
        if followup is not None:
            followup()

    def _handle_model_download_failure(self, config: AppConfig, paths, message: str, traceback_text: str, log_path: Path | None) -> None:
        detail = traceback_text.strip() or message or self._tr('none_value')
        self.statusMessageChanged.emit(self._tr('status_model_download_failed_terminal'))
        self._append_download_log_entries([detail], focus_log=False)
        QtWidgets.QMessageBox.warning(
            self,
            self._bootstrap_button_text(),
            self._tr(
                'model_failed_body',
                error=message or detail,
                manual_hint=self._manual_model_hint(config, paths),
                log_path=str(log_path or self._tr('none_value')),
            ),
        )

    def _handle_reranker_download_failure(self, config: AppConfig, paths, message: str, traceback_text: str, log_path: Path | None) -> None:
        detail = traceback_text.strip() or message or self._tr('none_value')
        self.statusMessageChanged.emit(self._tr('status_reranker_download_failed_terminal'))
        self._append_download_log_entries([detail], focus_log=False)
        QtWidgets.QMessageBox.warning(
            self,
            self._tr('bootstrap_reranker_button'),
            self._tr(
                'reranker_failed_body',
                error=(message or detail) + f'\n\n{self._tr("download_log_path_line", path=str(log_path or self._tr("none_value")))}',
                manual_hint=self._manual_reranker_hint(config, paths),
            ),
        )

    def _existing_delete_targets(self, *paths: Path) -> list[Path]:
        return [path for path in paths if path.exists() or path.is_symlink()]

    def _delete_target_summary(self, targets: list[Path]) -> str:
        return '\n'.join(str(path) for path in targets) if targets else self._tr('none_value')

    def _remove_path_tree(self, path: Path) -> None:
        target = Path(path)
        if not target.exists() and not target.is_symlink():
            return
        if target.is_symlink():
            target.unlink()
            return
        if target.is_file():
            os.chmod(target, stat.S_IWRITE)
            target.unlink()
            return

        def _retry_remove(func, raw_path, _exc_info):
            try:
                os.chmod(raw_path, stat.S_IWRITE)
            except OSError:
                pass
            func(raw_path)

        try:
            shutil.rmtree(target, onerror=_retry_remove)
        except Exception as exc:
            raise RuntimeError(self._tr('delete_path_failed', path=str(target), error=str(exc))) from exc

    def _delete_model_cache_targets(self, targets: list[Path], *, models_root: Path | None = None) -> None:
        root_resolved = models_root.resolve() if models_root is not None else None
        for target in targets:
            if root_resolved is not None:
                resolved = target.resolve()
                if resolved == root_resolved or not resolved.is_relative_to(root_resolved):
                    raise RuntimeError(f'Refused to delete path outside models cache root: {target}')
            self._remove_path_tree(target)

    def _delete_local_model(self) -> None:
        if not self._guard_pending_data_root_switch(title_key='cannot_start_title'):
            return
        if self._busy:
            QtWidgets.QMessageBox.information(self, self._tr('busy_title'), self._tr('busy_body'))
            return
        try:
            config, paths = self._collect_config(True)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, self._tr('cannot_start_title'), str(exc))
            return
        model_dir = get_local_model_dir(config, paths)
        repo_cache_dir = hf_repo_cache_dir(paths.cache_dir / 'models' / '_hf_home', config.vector_model)
        targets = self._existing_delete_targets(model_dir, repo_cache_dir)
        if not targets:
            QtWidgets.QMessageBox.information(
                self,
                self._tr('delete_model_missing_title'),
                self._tr('delete_model_missing_body', model=config.vector_model, path=self._delete_target_summary([model_dir, repo_cache_dir])),
            )
            self.statusMessageChanged.emit(self._tr('status_model_delete_missing'))
            return
        answer = QtWidgets.QMessageBox.question(
            self,
            self._tr('delete_model_confirm_title'),
            self._tr('delete_model_confirm_body', model=config.vector_model, path=self._delete_target_summary(targets)),
        )
        if answer != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        try:
            release_process_vector_resources()
            release_process_reranker_resources()
            gc.collect()
            self._delete_model_cache_targets(targets, models_root=paths.cache_dir / 'models')
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, self._tr('delete_model_confirm_title'), str(exc))
            self.statusMessageChanged.emit(self._tr('status_failed', label=self._delete_model_button_text()))
            self._append_log(str(exc), focus_log=True)
            return
        self._refresh_status_summary(self._status_snapshot)
        self.statusMessageChanged.emit(self._tr('status_model_deleted', model=config.vector_model))
        self._append_log(self._tr('log_model_deleted', model=config.vector_model, path=self._delete_target_summary(targets)))

    def _delete_local_reranker(self) -> None:
        if not self._guard_pending_data_root_switch(title_key='cannot_start_title'):
            return
        if self._busy:
            QtWidgets.QMessageBox.information(self, self._tr('busy_title'), self._tr('busy_body'))
            return
        try:
            config, paths = self._collect_config(False)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, self._tr('cannot_start_title'), str(exc))
            return
        model_dir = get_local_reranker_dir(config, paths)
        repo_cache_dir = get_local_reranker_repo_cache_dir(config, paths)
        targets = self._existing_delete_targets(model_dir, repo_cache_dir)
        if not targets:
            QtWidgets.QMessageBox.information(
                self,
                self._tr('delete_reranker_missing_title'),
                self._tr('delete_reranker_missing_body', model=config.reranker_model, path=self._delete_target_summary([model_dir, repo_cache_dir])),
            )
            self.statusMessageChanged.emit(self._tr('status_reranker_delete_missing'))
            return
        answer = QtWidgets.QMessageBox.question(
            self,
            self._tr('delete_reranker_confirm_title'),
            self._tr('delete_reranker_confirm_body', model=config.reranker_model, path=self._delete_target_summary(targets)),
        )
        if answer != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        try:
            release_process_reranker_resources()
            gc.collect()
            self._delete_model_cache_targets(targets, models_root=paths.cache_dir / 'models')
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, self._tr('delete_reranker_confirm_title'), str(exc))
            self.statusMessageChanged.emit(self._tr('status_failed', label=self._delete_reranker_button_text()))
            self._append_log(str(exc), focus_log=True)
            return
        self._refresh_status_summary(self._status_snapshot)
        self.statusMessageChanged.emit(self._tr('status_reranker_deleted', model=config.reranker_model))
        self._append_log(self._tr('log_reranker_deleted', model=config.reranker_model, path=self._delete_target_summary(targets)))
    def _run_rebuild(self, *, resume: bool = False) -> None:
        if not resume and len(self._selected_markdown_vaults()) > 1:
            def batch_runner(service, emit, pause, cancel):
                report = service.estimate_space(on_progress=emit, pause_event=pause, cancel_event=cancel)
                if not report.can_proceed and not self.force_check.isChecked():
                    return {'blocked': True, 'report': report}
                stats = service.rebuild_index(resume=False, on_progress=emit, pause_event=pause, cancel_event=cancel)
                return {'blocked': False, 'report': report, 'stats': stats, 'status': service.status_snapshot(), 'resumed': False}
            self._start_markdown_batch_task('rebuild_button', batch_runner, self._after_rebuild)
            return
        if not self._guard_pending_data_root_switch(title_key='cannot_start_title'):
            return
        try:
            config, paths = self._collect_config(True)
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, self._tr('cannot_start_title'), str(exc))
            return
        backend_enabled = (config.vector_backend or 'disabled').strip().lower() not in {'', 'disabled', 'none', 'off'}
        from ..vector_index import planned_vector_device
        resolved_device = planned_vector_device(config, paths)
        if backend_enabled and config.fixed_gpu and resolved_device == 'unavailable':
            self._append_log('GPU unavailable. Verify GPU or choose Auto.' if self._language_code.startswith('en')
                             else '所选显卡加速不可用，请在「配置 → 索引与性能」重新验证显卡或选择 Auto。', focus_log=True)
            return
        if backend_enabled and str(config.vector_device or '').strip().lower() == 'cuda' and resolved_device != 'cuda':
            self._append_log(self._tr('log_rebuild_cuda_fell_back_to_cpu'))
        if backend_enabled and not self._ensure_vector_runtime_ready(config):
            return
        if backend_enabled and not is_local_model_ready(config, paths):
            if self._prepare_model_for_followup('resume_rebuild_task' if resume else 'rebuild_button', True, lambda: self._run_rebuild(resume=resume)):
                return
            return
        if not resume:
            service = OmniClipService(config, paths)
            try:
                pending = service.pending_rebuild()
            finally:
                service.close()
            if isinstance(pending, dict):
                phase_label = self._tr(f"resume_phase_{str(pending.get('phase') or 'indexing').strip().lower()}")
                answer = QtWidgets.QMessageBox.question(self, self._tr('resume_rebuild_title'), self._tr('resume_rebuild_body', phase=phase_label, completed=int(pending.get('completed', 0) or 0), total=int(pending.get('total', 0) or 0)))
                if answer == QtWidgets.QMessageBox.StandardButton.Yes:
                    self._append_log(self._tr('log_resume_continue'))
                    self._run_rebuild(resume=True)
                    return
                service = OmniClipService(config, paths)
                try:
                    service.discard_pending_rebuild()
                finally:
                    service.close()
            if self._index_ready(self._status_snapshot):
                answer = QtWidgets.QMessageBox.question(self, self._tr('rebuild_confirm_existing_title'), self._tr('rebuild_confirm_existing_body'))
                if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                    return
        force = self.force_check.isChecked()
        label_key = 'resume_rebuild_task' if resume else 'rebuild_button'
        def runner(service, emit, pause, cancel):
            report = None
            if not resume:
                report = service.estimate_space(on_progress=emit, pause_event=pause, cancel_event=cancel)
                if not report.can_proceed and not force:
                    return {'blocked': True, 'report': report}
            stats = service.rebuild_index(resume=resume, on_progress=emit, pause_event=pause, cancel_event=cancel)
            return {'blocked': False, 'report': report, 'stats': stats, 'status': service.status_snapshot(), 'resumed': resume}
        self._start_service_task(label_key, runner, self._after_rebuild, require_vault=True)
    def _run_refresh(self) -> None:
        self._start_service_task('refresh_button', lambda service, emit, pause, cancel: service.status_snapshot(), self._after_status, require_vault=False)
    def _run_clear(self) -> None:
        controls = {'clear_index': self.clear_index_check, 'clear_logs': self.clear_logs_check,
                    'clear_cache': self.clear_cache_check, 'clear_exports': self.clear_exports_check}
        selected = {name: widget.isChecked() for name, widget in controls.items()}
        if not any(selected.values()):
            QtWidgets.QMessageBox.information(self, self._tr('clear_pick_title'), self._tr('clear_pick_body'))
            return
        scope = self._paths.root
        lines = [str(scope)] + ['• ' + controls[name].text() for name, enabled in selected.items() if enabled]
        en = self._language_code.startswith('en')
        if selected['clear_index']:
            lines.append('Index rebuild required.' if en else '清理索引后需要重新建库。')
        if selected['clear_cache']:
            lines.append('Models may need downloading again.' if en else '清理缓存后可能需要重新下载模型。')
        lines.append(self._tr('clear_confirm_body'))
        answer = QtWidgets.QMessageBox.question(self, self._tr('clear_confirm_title'), '\n'.join(lines),
                                               defaultButton=QtWidgets.QMessageBox.StandardButton.No)
        if answer != QtWidgets.QMessageBox.StandardButton.Yes:
            return

        def runner(service, emit, pause, cancel):
            if service.paths.root != scope:
                raise RuntimeError('Workspace changed' if en else '工作区已变化，已中止清理')
            service.clear_data(**selected)
            return service.status_snapshot()
        self._start_service_task('clear_button', runner, self._after_clear, require_vault=True)
    def _refresh_markdown_watch_state(self) -> None:
        self._md_watch_stopping.intersection_update(self._md_watch_workers)
        self._watch_active = bool(self._md_watch_workers)
        self._watch_worker = next(iter(self._md_watch_workers.values()), None)
        self._watch_stopping = bool(self._md_watch_stopping)
        self._refresh_watch_button()
        self._emit_query_block_state()

    def _start_watch_for_vault(self, vault: str) -> bool:
        normalized = normalize_vault_path(vault)
        if not normalized or normalized in self._md_watch_workers:
            return False
        config, paths = self._collect_config(True, vault_override=normalized)
        service = OmniClipService(config, paths)
        try:
            snapshot = service.status_snapshot()
        finally:
            service.close()
        self._md_vault_snapshots[normalized] = snapshot
        index_state = self._current_index_state(snapshot)
        if index_state != 'ready':
            self._append_log(self._tr('md_watch_skip_not_ready', vault=Path(normalized).name or normalized))
            return False
        backend_enabled = (config.vector_backend or 'disabled').strip().lower() not in {'', 'disabled', 'none', 'off'}
        if backend_enabled and not is_local_model_ready(config, paths):
            self._append_log(self._tr('md_watch_skip_model_missing', vault=Path(normalized).name or normalized), focus_log=True)
            return False
        worker = WatchWorker(
            config=config,
            paths=paths,
            interval=float(getattr(config, 'watch_debounce_seconds', 10.0) or 10.0),
            force_polling=self.polling_check.isChecked(),
        )
        worker.updated.connect(lambda payload, v=normalized: self._on_watch_updated_for_vault(v, payload))
        worker.failed.connect(lambda message, traceback_text, v=normalized: self._on_watch_failed_for_vault(v, message, traceback_text))
        worker.stopped.connect(lambda raw_mode, v=normalized: self._on_watch_stopped_for_vault(v, raw_mode))
        worker.finished.connect(lambda v=normalized: self._on_watch_finished_for_vault(v))
        self._md_watch_modes[normalized] = 'polling' if self.polling_check.isChecked() or not WATCHDOG_AVAILABLE else 'watchdog'
        self._md_watch_stopping.discard(normalized)
        self._md_watch_workers[normalized] = worker
        worker.start()
        self._refresh_markdown_watch_state()
        self._refresh_md_vault_table()
        self._append_log(self._tr('md_watch_started_for_vault', vault=Path(normalized).name or normalized, mode=self._watch_mode_label(self._md_watch_modes.get(normalized, 'watchdog'))))
        return True

    def _stop_watch_for_vault(self, vault: str) -> bool:
        normalized = normalize_vault_path(vault)
        worker = self._md_watch_workers.get(normalized)
        if worker is None or normalized in self._md_watch_stopping:
            return False
        self._md_watch_stopping.add(normalized)
        worker.stop()
        self._append_log(self._tr('md_watch_stop_requested_for_vault', vault=Path(normalized).name or normalized))
        self._refresh_markdown_watch_state()
        self._refresh_md_vault_table()
        return True

    def _toggle_watch_for_vault(self, vault: str) -> None:
        normalized = normalize_vault_path(vault)
        if normalized in self._md_watch_stopping:
            return
        if normalized in self._md_watch_workers:
            self._stop_watch_for_vault(vault)
            return
        if self._busy:
            QtWidgets.QMessageBox.information(self, self._tr('busy_title'), self._tr('busy_body'))
            return
        self._start_watch_for_vault(vault)

    def _toggle_watch(self) -> None:
        # The global button represents all actual listeners, regardless of any
        # selection changes made after those listeners were started.
        if self._md_watch_workers:
            stopped_any = False
            for vault in list(self._md_watch_workers):
                stopped_any = self._stop_watch_for_vault(vault) or stopped_any
            if stopped_any:
                self.statusMessageChanged.emit(self._tr('status_watch_stopping'))
            return
        selected_vaults = self._selected_markdown_vaults()
        if not selected_vaults:
            QtWidgets.QMessageBox.information(self, self._tr('not_ready_title'), self._tr('md_vault_query_empty'))
            return
        if not self._guard_pending_data_root_switch(title_key='watch_start_failed_title'):
            return
        if self._busy:
            QtWidgets.QMessageBox.information(self, self._tr('busy_title'), self._tr('busy_body'))
            return
        started_any = False
        for vault in selected_vaults:
            if vault in self._md_watch_workers:
                continue
            started_any = self._start_watch_for_vault(vault) or started_any
        if started_any:
            self.statusMessageChanged.emit(self._tr('status_watch_running'))
        self._refresh_status_summary(self._status_snapshot)

    def _on_watch_updated_for_vault(self, vault: str, payload: object) -> None:
        if not isinstance(payload, dict):
            return
        normalized = normalize_vault_path(vault)
        # Queued Qt signals can arrive after the user requested a stop. The
        # underlying batch is either cancelled or journaled for later repair,
        # so do not present that stale signal as continued live watching.
        if normalized in self._md_watch_stopping:
            return
        stats = payload.get('stats', {})
        source_snapshot = dict(self._md_vault_snapshots.get(normalized) or {})
        source_snapshot['stats'] = stats
        self._md_vault_snapshots[normalized] = source_snapshot
        if normalized == normalize_vault_path(self.vault_edit.text().strip()):
            if self._status_snapshot is None:
                self._status_snapshot = {}
            self._status_snapshot = dict(self._status_snapshot)
            self._status_snapshot['stats'] = stats
            self._refresh_status_summary(self._status_snapshot)
        else:
            self._refresh_md_vault_table()
        events = payload.get('events', []) or []
        for event in events:
            if not isinstance(event, dict):
                continue
            kind = str(event.get('kind') or '').strip().lower()
            if kind == 'vault_offline':
                self._append_log(self._tr('log_watch_vault_offline', reason=str(event.get('reason') or self._tr('none_value'))), focus_log=True)
            elif kind == 'vault_recovered':
                self._append_log(self._tr('log_watch_vault_recovered'))
            elif kind == 'repair':
                self._append_log(self._tr('log_watch_repaired', paths=int(event.get('paths', 0) or 0), vector_paths=int(event.get('vector_paths', 0) or 0), vector_chunk_ids=int(event.get('vector_chunk_ids', 0) or 0)))
            elif kind == 'repair_progress':
                self.statusMessageChanged.emit(self._tr('status_watch_processing'))
                self._append_log(self._tr(
                    'log_watch_repair_progress',
                    vault=Path(normalized).name or normalized,
                    paths=int(event.get('paths', 0) or 0),
                    vector_paths=int(event.get('vector_paths', 0) or 0),
                    vector_chunk_ids=int(event.get('vector_chunk_ids', 0) or 0),
                    pending_paths=int(event.get('pending_paths', 0) or 0),
                    pending_vector_paths=int(event.get('pending_vector_paths', 0) or 0),
                    pending_vector_chunk_ids=int(event.get('pending_vector_chunk_ids', 0) or 0),
                ))
            elif kind == 'repair_retry':
                self.statusMessageChanged.emit(self._tr('status_watch_processing'))
                self._append_log(self._tr(
                    'log_watch_repair_retry',
                    vault=Path(normalized).name or normalized,
                    error=str(event.get('error') or self._tr('none_value')),
                ), focus_log=True)
            elif kind == 'reconcile_queued':
                total = int(event.get('total', 0) or 0)
                self.statusMessageChanged.emit(self._tr('status_watch_processing'))
                if total > 0:
                    self._append_log(self._tr(
                        'log_watch_reconcile_queued',
                        vault=Path(normalized).name or normalized,
                        changed=int(event.get('changed', 0) or 0),
                        deleted=int(event.get('deleted', 0) or 0),
                    ))
            elif kind == 'batch_started':
                self.statusMessageChanged.emit(self._tr('status_watch_processing'))
                source_key = f"watch_batch_source_{str(event.get('source') or 'repair').strip().lower()}"
                self._append_log(self._tr(
                    'log_watch_batch_started',
                    vault=Path(normalized).name or normalized,
                    source=self._tr(source_key),
                    changed=int(event.get('changed', 0) or 0),
                    deleted=int(event.get('deleted', 0) or 0),
                    pending=int(event.get('total_pending', 0) or 0),
                ))
            elif kind == 'backlog_progress':
                live_pending = int(event.get('live_pending', 0) or 0)
                reconcile_pending = int(event.get('reconcile_pending', 0) or 0)
                repair_pending = bool(event.get('repair_pending'))
                eta_tracked = bool(event.get('eta_tracked')) and int(event.get('eta_total', 0) or 0) > 3
                eta_remaining = int(event.get('eta_remaining', 0) or 0)
                if eta_tracked and eta_remaining <= 0:
                    self._append_log(self._tr(
                        'log_watch_backlog_complete',
                        vault=Path(normalized).name or normalized,
                        completed=int(event.get('eta_completed', 0) or 0),
                        elapsed=format_duration(int(event.get('eta_elapsed_seconds', 0) or 0)),
                    ))
                    self.statusMessageChanged.emit(
                        self._tr('status_watch_processing') if repair_pending else self._tr('status_watch_running')
                    )
                elif eta_tracked and int(event.get('eta_seconds', 0) or 0) > 0:
                    self.statusMessageChanged.emit(self._tr('status_watch_processing'))
                    self._append_log(self._tr(
                        'log_watch_backlog_progress_eta',
                        vault=Path(normalized).name or normalized,
                        completed=int(event.get('eta_completed', 0) or 0),
                        total=int(event.get('eta_total', 0) or 0),
                        remaining=eta_remaining,
                        eta=format_duration(int(event.get('eta_seconds', 0) or 0)),
                        samples=int(event.get('eta_samples', 0) or 0),
                    ))
                elif live_pending or reconcile_pending or repair_pending:
                    self.statusMessageChanged.emit(self._tr('status_watch_processing'))
                    self._append_log(self._tr(
                        'log_watch_backlog_progress',
                        vault=Path(normalized).name or normalized,
                        live_pending=live_pending,
                        reconcile_pending=reconcile_pending,
                    ))
                else:
                    self.statusMessageChanged.emit(self._tr('status_watch_running'))
            elif kind == 'batch_retry':
                self._append_log(self._tr('log_watch_batch_retry', changed=', '.join(event.get('changed', [])[:3]) or self._tr('none_value'), deleted=', '.join(event.get('deleted', [])[:3]) or self._tr('none_value'), error=str(event.get('error') or self._tr('none_value'))), focus_log=True)
        if not payload.get('note_only'):
            self.statusMessageChanged.emit(self._tr('status_watch_update'))
            self._append_log(self._tr('md_watch_update_for_vault', vault=Path(normalized).name or normalized, changed=', '.join(payload.get('changed', [])[:3]) or self._tr('none_value'), deleted=', '.join(payload.get('deleted', [])[:3]) or self._tr('none_value')))
    def _on_watch_failed_for_vault(self, vault: str, message: str, traceback_text: str) -> None:
        self.statusMessageChanged.emit(self._tr('status_watch_error'))
        self._append_log(self._tr('md_watch_failed_for_vault', vault=Path(vault).name or vault), focus_log=True)
        self._append_log(traceback_text.strip() or message, focus_log=True)
        QtWidgets.QMessageBox.critical(self, self._tr('watch_start_failed_title'), message or traceback_text)
    def _on_watch_stopped_for_vault(self, vault: str, raw_mode: str) -> None:
        normalized = normalize_vault_path(vault)
        self._md_watch_workers.pop(normalized, None)
        self._md_watch_modes.pop(normalized, None)
        self._md_watch_stopping.discard(normalized)
        self._refresh_markdown_watch_state()
        self._append_log(self._tr('md_watch_stopped_for_vault', vault=Path(normalized).name or normalized))
        self._refresh_status_summary(self._status_snapshot)
        if self._watch_active:
            self.statusMessageChanged.emit(self._tr('status_watch_stopping') if self._watch_stopping else self._tr('status_watch_running'))
        else:
            self.watch_summary_label.setText(self._tr('watch_stopped', mode=self._watch_mode_label(raw_mode)))
            self.statusMessageChanged.emit(self._tr('status_watch_stopped'))

    def _on_watch_finished_for_vault(self, vault: str) -> None:
        normalized = normalize_vault_path(vault)
        self._md_watch_workers.pop(normalized, None)
        self._md_watch_modes.pop(normalized, None)
        self._md_watch_stopping.discard(normalized)
        self._refresh_markdown_watch_state()
        self._refresh_status_summary(self._status_snapshot)
    def _after_preflight(self, payload) -> None:
        report = payload['report']
        self._current_report = report
        self._refresh_status_summary(self._merge_status_snapshot(payload.get('status')))
        self.statusMessageChanged.emit(self._tr('status_preflight_done'))
        self._append_log(self._tr('log_preflight_done'))
        self._append_log(format_space_report(report, self._language_code))
    def _after_bootstrap(self, payload) -> None:
        report = payload.get('report')
        if report is not None:
            self._current_report = report
        stats = payload['stats']
        snapshot = self._merge_status_snapshot(payload.get('status'), stats=stats)
        self._refresh_status_summary(snapshot)
        if payload.get('blocked'):
            self.statusMessageChanged.emit(self._tr('bootstrap_blocked_title'))
            self._append_log(self._tr('log_bootstrap_blocked'))
            QtWidgets.QMessageBox.warning(self, self._tr('bootstrap_blocked_title'), self._tr('bootstrap_blocked_body'))
            return
        result = payload['result']
        self._append_log(self._tr('log_bootstrap_done', model=result.get('model'), dimension=result.get('dimension'), cache=format_bytes(int(result.get('cache_bytes', 0)))))
        auto_enabled = False
        try:
            config, paths = self._collect_config(False)
        except Exception:
            config = None
            paths = None
        if config is not None and paths is not None:
            config, snapshot, auto_enabled = self._maybe_auto_enable_semantic_backend(config, paths, snapshot)
        if not auto_enabled:
            self.statusMessageChanged.emit(self._tr('status_bootstrap_done'))
        self._refresh_status_summary(snapshot)
        self.runtimeConfigChanged.emit(self._config, self._paths)
    def _after_bootstrap_reranker(self, payload) -> None:
        result = payload['result']
        self._refresh_status_summary(payload.get('status'))
        self.statusMessageChanged.emit(self._tr('status_reranker_ready'))
        self._append_log(self._tr('log_reranker_ready', model=result.get('model')))
        self.runtimeConfigChanged.emit(self._config, self._paths)
    def _after_rebuild(self, payload) -> None:
        report = payload.get('report')
        if report is not None:
            self._current_report = report
        stats = payload['stats']
        snapshot = self._merge_status_snapshot(payload.get('status'), stats=stats)
        self._refresh_status_summary(snapshot)
        if payload.get('blocked'):
            self.statusMessageChanged.emit(self._tr('rebuild_blocked_title'))
            self._append_log(self._tr('log_rebuild_blocked'))
            QtWidgets.QMessageBox.warning(self, self._tr('rebuild_blocked_title'), self._tr('rebuild_blocked_body'))
            return
        duplicate_count = int(stats.get('duplicate_block_ids', 0) or 0)
        if duplicate_count:
            self.statusMessageChanged.emit(self._tr('status_rebuild_done_duplicates', count=duplicate_count))
            self._append_log(self._tr('log_duplicate_block_ids', count=duplicate_count), focus_log=True)
        else:
            self.statusMessageChanged.emit(self._tr('status_rebuild_done'))
        self._append_log(self._tr('log_rebuild_done', files=stats['files'], chunks=stats['chunks'], refs=stats['refs']))
        self.runtimeConfigChanged.emit(self._config, self._paths)
    def _after_status(self, payload) -> None:
        try:
            config, paths = self._collect_config(False)
        except Exception:
            self._refresh_status_summary(payload)
            self.statusMessageChanged.emit(self._tr('status_refresh_done'))
            self._append_log(self._tr('log_status_done'))
            return
        snapshot = payload if isinstance(payload, dict) else None
        config, snapshot, auto_enabled = self._maybe_auto_enable_semantic_backend(config, paths, snapshot)
        self._refresh_status_summary(snapshot if snapshot is not None else payload)
        if not auto_enabled:
            self.statusMessageChanged.emit(self._tr('status_refresh_done'))
            self._append_log(self._tr('log_status_done'))
        self._offer_resume_rebuild(config, paths, snapshot if snapshot is not None else payload)
    def _after_clear(self, payload) -> None:
        self.clear_index_check.setChecked(False)
        self.clear_logs_check.setChecked(False)
        self.clear_cache_check.setChecked(False)
        self.clear_exports_check.setChecked(False)
        self._refresh_status_summary(payload)
        self.statusMessageChanged.emit(self._tr('status_clear_done'))
        self._append_log(self._tr('log_clear_done'))
        self.runtimeConfigChanged.emit(self._config, self._paths)
