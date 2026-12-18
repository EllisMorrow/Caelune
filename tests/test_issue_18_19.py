from __future__ import annotations

import ctypes
from ctypes import wintypes
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6 import QtCore, QtWidgets

from omniclip_rag.config import AppConfig, ensure_data_paths
from omniclip_rag.ui_i18n import text
from omniclip_rag.ui_next_qt.config_workspace import ConfigWorkspace, _read_json_file_shared
from omniclip_rag.ui_next_qt.theme import build_theme
from runtime_support import install_runtime_driver as drv


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_ROOT = ROOT / '笔记样本'
TEST_ROOT = ROOT / '.tmp' / 'test_issue_18_19'


def get_app() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _open_windows_handle_without_share_delete(path: Path) -> int:
    """Open a real Windows file handle with FILE_SHARE_READ|WRITE (omitting FILE_SHARE_DELETE)."""
    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    GENERIC_READ = 0x80000000
    FILE_SHARE_READ_WRITE = 0x00000001 | 0x00000002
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
    handle = kernel32.CreateFileW(
        str(path),
        GENERIC_READ,
        FILE_SHARE_READ_WRITE,
        None,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        None,
    )
    if handle == INVALID_HANDLE_VALUE:
        raise OSError(f'CreateFileW failed with error {ctypes.get_last_error()}')
    return int(handle)


def _close_windows_handle(handle: int) -> None:
    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.CloseHandle(wintypes.HANDLE(handle))


class _FakeSlowProbeWorker(QtCore.QObject):
    succeeded = QtCore.Signal(object)
    failed = QtCore.Signal(str, str)
    cancelled = QtCore.Signal()
    finished = QtCore.Signal()

    def __init__(self, *, delay_ms: int = 5000, payload: dict[str, object] | None = None, fail_error: str = '') -> None:
        super().__init__()
        self._delay_ms = delay_ms
        self._payload = payload or {'gpu_present': True, 'torch_available': False, 'cuda_available': False}
        self._fail_error = fail_error
        self.started = False
        self.cancel_called = False

    def start(self) -> None:
        self.started = True
        QtCore.QTimer.singleShot(self._delay_ms, self._complete)

    def cancel(self) -> None:
        self.cancel_called = True

    def _complete(self) -> None:
        if self.cancel_called:
            self.cancelled.emit()
            self.finished.emit()
            return
        if self._fail_error:
            self.failed.emit(self._fail_error, '')
        else:
            self.succeeded.emit(dict(self._payload))
        self.finished.emit()


class Issue18And19Tests(unittest.TestCase):
    def setUp(self) -> None:
        if TEST_ROOT.exists():
            shutil.rmtree(TEST_ROOT, ignore_errors=True)
        TEST_ROOT.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        if TEST_ROOT.exists():
            shutil.rmtree(TEST_ROOT, ignore_errors=True)

    # ------------------------------------------------------------------
    # 5.1 Deterministic Windows file conflict test (real CreateFileW)
    # ------------------------------------------------------------------
    @unittest.skipUnless(os.name == 'nt', 'Windows CreateFileW sharing semantics test')
    def test_windows_file_conflict_progress_degrades_gracefully_while_critical_raises(self) -> None:
        diag_path = TEST_ROOT / 'conflict' / 'runtime-install-test.json'
        tracker = drv.DiagnosticsTracker(diag_path, {'status': 'running', 'artifacts_downloaded': 0})
        self.assertTrue(diag_path.exists())

        # Hold a real Windows handle WITHOUT FILE_SHARE_DELETE.
        handle = _open_windows_handle_without_share_delete(diag_path)
        try:
            # Confirm raw os.replace fails with PermissionError (reproduces WinError 5).
            raw_tmp = diag_path.with_name('raw_check.tmp')
            raw_tmp.write_text('{"test": true}', encoding='utf-8')
            try:
                with self.assertRaises(PermissionError):
                    os.replace(raw_tmp, diag_path)
            finally:
                raw_tmp.unlink(missing_ok=True)

            # Non-critical progress update must NOT raise and must clean up its .tmp file.
            tracker.update_counts(downloaded=1)
            self.assertEqual(tracker.flush_failures, 1)
            self.assertEqual(list(diag_path.parent.glob('*.tmp')), [])

            # Critical metadata write MUST still propagate PermissionError when persistently locked.
            with self.assertRaises(PermissionError):
                drv._write_json(diag_path, {'status': 'ok'})
            self.assertEqual(list(diag_path.parent.glob('*.tmp')), [])
        finally:
            _close_windows_handle(handle)

        # Once handle is released, subsequent progress updates recover cleanly.
        tracker.update_counts(downloaded=2)
        self.assertEqual(tracker.consecutive_flush_failures, 0)
        reloaded = _read_json_file_shared(diag_path)
        self.assertIsNotNone(reloaded)
        self.assertEqual(reloaded['artifacts_downloaded'], 2)

    # ------------------------------------------------------------------
    # 5.2 Windows concurrent read/write stress test (thousands of ops)
    # ------------------------------------------------------------------
    @unittest.skipUnless(os.name == 'nt', 'Windows concurrent file sharing stress test')
    def test_windows_concurrent_progress_read_write_stress(self) -> None:
        diag_path = TEST_ROOT / 'stress' / 'runtime-install-stress.json'
        tracker = drv.DiagnosticsTracker(diag_path, {'status': 'running', 'artifacts_downloaded': 0})
        stop_event = threading.Event()
        read_count = 0
        read_errors: list[Exception] = []
        blocker_locks = 0

        def _reader_loop() -> None:
            nonlocal read_count
            while not stop_event.is_set():
                try:
                    _read_json_file_shared(diag_path)
                    read_count += 1
                except Exception as exc:
                    read_errors.append(exc)

        def _intermittent_blocker() -> None:
            nonlocal blocker_locks
            while not stop_event.is_set():
                try:
                    h = _open_windows_handle_without_share_delete(diag_path)
                    blocker_locks += 1
                    time.sleep(0.003)
                    _close_windows_handle(h)
                except OSError:
                    pass
                time.sleep(0.015)

        reader = threading.Thread(target=_reader_loop, daemon=True)
        blocker = threading.Thread(target=_intermittent_blocker, daemon=True)
        reader.start()
        blocker.start()
        try:
            total_writes = 1000
            for i in range(1, total_writes + 1):
                tracker.update_counts(downloaded=i)
        finally:
            stop_event.set()
            reader.join(timeout=5.0)
            blocker.join(timeout=5.0)

        tracker.finish_ok()
        self.assertEqual(read_errors, [])
        self.assertGreater(read_count, 500)
        self.assertEqual(list(diag_path.parent.glob('*.tmp')), [])
        final_data = _read_json_file_shared(diag_path)
        self.assertIsNotNone(final_data)
        self.assertEqual(final_data['status'], 'ok')
        self.assertEqual(final_data['artifacts_downloaded'], 1000)

    # ------------------------------------------------------------------
    # 5.3 Full install flow with diagnostics file locked during install
    # ------------------------------------------------------------------
    @unittest.skipUnless(os.name == 'nt', 'Windows full install lock injection test')
    def test_full_install_succeeds_even_when_diagnostics_file_is_locked(self) -> None:
        from tests.test_runtime_install_driver import _build_pure_python_wheel, _sha256

        local_repo = TEST_ROOT / 'locked_install' / 'repo'
        wheel = _build_pure_python_wheel(local_repo, package_name='demo-pkg', import_name='demo_pkg', version='1.0.0')
        manifest_path = TEST_ROOT / 'locked_install' / 'manifest.json'
        manifest_path.write_text(
            json.dumps(
                {
                    'schema_version': 2,
                    'profile': 'cpu',
                    'component': 'semantic-core',
                    'requirements': [{'name': 'demo-pkg', 'version': '1.0.0', 'requirement': 'demo-pkg==1.0.0', 'source_key': 'local'}],
                    'artifacts': [{
                        'name': 'demo-pkg',
                        'version': '1.0.0',
                        'requirement': 'demo-pkg==1.0.0',
                        'filename': wheel.name,
                        'sha256': _sha256(wheel),
                        'source_key': 'local',
                    }],
                    'source_profiles': {
                        'official': {'local': {'find_links': [str(local_repo)]}},
                        'mirror': {'local': {'find_links': [str(local_repo)]}},
                    },
                    'cleanup_patterns': ['demo_pkg'],
                    'required_modules': ['demo_pkg'],
                    'validation_probes': ['demo_pkg'],
                }
            ),
            encoding='utf-8',
        )
        runtime_root = TEST_ROOT / 'locked_install' / 'runtime'
        payload_target = runtime_root / 'components' / 'semantic-core-locked'
        wheelhouse = runtime_root / '_downloads' / 'cpu' / 'semantic-core'
        diag_path = TEST_ROOT / 'locked_install' / 'logs' / 'diag.json'
        result_path = TEST_ROOT / 'locked_install' / 'logs' / 'result.json'
        diag_path.parent.mkdir(parents=True, exist_ok=True)
        diag_path.write_text('{"status": "initializing"}', encoding='utf-8')

        # Lock diag_path for the ENTIRE install run!
        handle = _open_windows_handle_without_share_delete(diag_path)
        try:
            rc = drv.main([
                '--manifest', str(manifest_path),
                '--profile', 'cpu',
                '--component', 'semantic-core',
                '--source', 'official',
                '--runtime-root', str(runtime_root),
                '--payload-target', str(payload_target),
                '--wheelhouse', str(wheelhouse),
                '--diagnostics-path', str(diag_path),
                '--result-path', str(result_path),
            ])
        finally:
            _close_windows_handle(handle)

        self.assertEqual(rc, 0)
        result = json.loads(result_path.read_text(encoding='utf-8'))
        self.assertEqual(result['status'], 'ok')
        self.assertTrue((payload_target / '_runtime_validation.json').exists())
        self.assertEqual(list(diag_path.parent.glob('*.tmp')), [])

    # ------------------------------------------------------------------
    # 5.4 Qt UI: #18 slow 5s async probe responsiveness + #19 Bug B error branch
    # ------------------------------------------------------------------
    def test_issue18_repair_click_stays_responsive_during_5s_probe_and_deduplicates_clicks(self) -> None:
        app = get_app()
        theme = build_theme('classic', 100, theme_mode='light')
        paths = ensure_data_paths(str(TEST_ROOT / 'data18'), str(SAMPLE_ROOT))
        config = AppConfig(vault_path=str(SAMPLE_ROOT), data_root=str(paths.global_root))
        workspace = ConfigWorkspace(config=config, paths=paths, language_code='zh-CN', theme=theme)
        try:
            # Simulate deferred startup probe (no cached acceleration payload yet).
            workspace._acceleration_payload = None
            created_workers: list[_FakeSlowProbeWorker] = []

            def _make_worker(*_args, **_kwargs):
                w = _FakeSlowProbeWorker(delay_ms=5000, payload={
                    'gpu_present': True,
                    'torch_available': True,
                    'torch_version': '2.10.0+cpu',
                    'torch_cuda_build': '',
                    'cuda_available': False,
                })
                created_workers.append(w)
                return w

            heartbeat_ticks = 0
            heartbeat = QtCore.QTimer()
            heartbeat.setInterval(50)
            def _on_tick() -> None:
                nonlocal heartbeat_ticks
                heartbeat_ticks += 1
            heartbeat.timeout.connect(_on_tick)

            auto_repair_calls: list[tuple[str, str]] = []
            with patch('omniclip_rag.ui_next_qt.config_workspace.RuntimeProbeWorker', side_effect=_make_worker), \
                 patch.object(workspace, '_ask_runtime_repair_mode', return_value='auto'), \
                 patch.object(workspace, '_ask_runtime_source', return_value='official'), \
                 patch.object(workspace, '_run_runtime_auto_repair', side_effect=lambda **kw: auto_repair_calls.append((kw.get('source', ''), kw.get('component', '')))):
                heartbeat.start()
                workspace._open_runtime_component_repair('gpu-acceleration')
                # Rapid duplicate click while preparing must be ignored.
                workspace._open_runtime_component_repair('gpu-acceleration')
                self.assertEqual(len(created_workers), 1)
                self.assertFalse(workspace.runtime_install_progress_label.isHidden())
                self.assertIn('正在准备修复', workspace.runtime_install_progress_label.text())

                loop = QtCore.QEventLoop()
                QtCore.QTimer.singleShot(5250, loop.quit)
                loop.exec()
                heartbeat.stop()

            # Event loop stayed alive throughout the 5s probe (expect ~80-100 ticks at 50ms interval).
            self.assertGreaterEqual(heartbeat_ticks, 60)
            self.assertEqual(auto_repair_calls, [('official', 'gpu-acceleration')])
        finally:
            workspace.deleteLater()
            app.processEvents()

    def test_issue19_poll_runtime_install_progress_handles_error_corrupt_json_and_abnormal_exit(self) -> None:
        app = get_app()
        theme = build_theme('classic', 100, theme_mode='light')
        paths = ensure_data_paths(str(TEST_ROOT / 'data19'), str(SAMPLE_ROOT))
        config = AppConfig(vault_path=str(SAMPLE_ROOT), data_root=str(paths.global_root))
        workspace = ConfigWorkspace(config=config, paths=paths, language_code='zh-CN', theme=theme)
        try:
            status_msgs: list[str] = []
            workspace.statusMessageChanged.connect(status_msgs.append)
            diag_path = TEST_ROOT / 'data19_diag.json'
            result_path = TEST_ROOT / 'data19_result.json'

            # 1) Temporarily corrupt diagnostics JSON must NOT crash or stop monitor.
            diag_path.write_text('{truncated', encoding='utf-8')
            workspace._runtime_install_diagnostics_path = diag_path
            workspace._runtime_install_result_path = result_path
            workspace._runtime_install_component_label = 'N卡 / CUDA 加速'
            workspace._runtime_install_monitor_timer.start()
            workspace._poll_runtime_install_progress()
            self.assertTrue(workspace._runtime_install_monitor_timer.isActive())

            # 2) Error result.json must NOT raise NameError, must stop monitor, and show install failure (not "cannot start").
            result_path.write_text(
                json.dumps({'status': 'error', 'error_message': 'Simulated wheel checksum failure', 'diagnostics_path': str(diag_path)}),
                encoding='utf-8',
            )
            with patch.object(workspace, '_request_runtime_management_refresh') as mock_refresh:
                workspace._poll_runtime_install_progress()
                mock_refresh.assert_called_once()
            self.assertFalse(workspace._runtime_install_monitor_timer.isActive())
            self.assertIn('Simulated wheel checksum failure', status_msgs[-1])
            self.assertNotIn('无法启动', status_msgs[-1])

            # 3) Installer process exits abnormally without writing result.json -> cleanly detected and recovered.
            result_path.unlink(missing_ok=True)
            class _ExitedProc:
                def poll(self):
                    return 1
            workspace._runtime_install_diagnostics_path = diag_path
            workspace._runtime_install_result_path = result_path
            workspace._runtime_install_process = _ExitedProc()
            workspace._runtime_install_monitor_timer.start()
            with patch.object(workspace, '_request_runtime_management_refresh') as mock_refresh:
                workspace._poll_runtime_install_progress()
                mock_refresh.assert_called_once()
            self.assertFalse(workspace._runtime_install_monitor_timer.isActive())
            self.assertIn(text('zh-CN', 'runtime_install_process_exited_no_result', code=1), status_msgs[-1])
        finally:
            workspace.deleteLater()
            app.processEvents()

    # ------------------------------------------------------------------
    # Round 2: Real PowerShell process lifecycle & registration gating
    # ------------------------------------------------------------------
    @unittest.skipUnless(os.name == 'nt', 'Real Windows PowerShell process lifecycle test')
    def test_real_powershell_process_exit_and_registration_gating(self) -> None:
        ps_exe = shutil.which('powershell.exe')
        if not ps_exe:
            self.skipTest('powershell.exe not available')
        app = get_app()
        theme = build_theme('classic', 100, theme_mode='light')
        paths = ensure_data_paths(str(TEST_ROOT / 'data_ps'), str(SAMPLE_ROOT))
        config = AppConfig(vault_path=str(SAMPLE_ROOT), data_root=str(paths.global_root))
        workspace = ConfigWorkspace(config=config, paths=paths, language_code='zh-CN', theme=theme)
        try:
            status_msgs: list[str] = []
            workspace.statusMessageChanged.connect(status_msgs.append)
            ps_dir = TEST_ROOT / 'real_ps'
            ps_dir.mkdir(parents=True, exist_ok=True)

            # Case A: Real PowerShell script exits abnormally (exit 2) without writing result.json.
            bad_script = ps_dir / 'exit_no_result.ps1'
            bad_script.write_text('exit 2\n', encoding='utf-8-sig')
            diag_a = ps_dir / 'diag_a.json'
            result_a = ps_dir / 'result_a.json'
            proc_a = subprocess.Popen(
                [ps_exe, '-ExecutionPolicy', 'Bypass', '-NoProfile', '-File', str(bad_script)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            proc_a.wait(timeout=15)
            workspace._runtime_install_process = proc_a
            workspace._runtime_install_diagnostics_path = diag_a
            workspace._runtime_install_result_path = result_a
            workspace._runtime_install_component_label = 'N卡 / CUDA 加速'
            workspace._runtime_install_monitor_timer.start()
            with patch.object(workspace, '_request_runtime_management_refresh') as mock_refresh:
                workspace._poll_runtime_install_progress()
                mock_refresh.assert_called_once()
            self.assertFalse(workspace._runtime_install_monitor_timer.isActive())
            self.assertIn(text('zh-CN', 'runtime_install_process_exited_no_result', code=2), status_msgs[-1])

            # Case B: Driver wrote ok + registration_completed=False while PS is still running -> NOT done yet!
            wait_script = ps_dir / 'wait_register.ps1'
            wait_script.write_text('Start-Sleep -Milliseconds 300\nexit 0\n', encoding='utf-8-sig')
            unreg_runtime = ps_dir / 'unreg_runtime'
            unreg_runtime.mkdir(parents=True, exist_ok=True)
            unreg_payload = unreg_runtime / 'components' / 'semantic-core-new'
            unreg_payload.mkdir(parents=True, exist_ok=True)
            result_b = ps_dir / 'result_b.json'
            result_b.write_text(
                json.dumps({
                    'status': 'ok',
                    'driver_validated': True,
                    'registration_completed': False,
                    'profile': 'cuda',
                    'component': 'semantic-core',
                    'runtime_root': str(unreg_runtime),
                    'payload_target': str(unreg_payload),
                }),
                encoding='utf-8',
            )
            proc_b = subprocess.Popen(
                [ps_exe, '-ExecutionPolicy', 'Bypass', '-NoProfile', '-File', str(wait_script)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                workspace._runtime_install_process = proc_b
                workspace._runtime_install_diagnostics_path = diag_a
                workspace._runtime_install_result_path = result_b
                workspace._runtime_install_monitor_timer.start()
                with patch.object(workspace, '_request_runtime_management_refresh') as mock_refresh:
                    workspace._poll_runtime_install_progress()
                    mock_refresh.assert_not_called()
                # Must still be active (waiting for registration_completed=True).
                self.assertTrue(workspace._runtime_install_monitor_timer.isActive())
                self.assertIn('正在登记', workspace.runtime_install_progress_label.text())

                # Case C: PS exits WITHOUT flipping registration_completed to True -> reports registration incomplete!
                proc_b.wait(timeout=15)
                with patch.object(workspace, '_request_runtime_management_refresh') as mock_refresh:
                    workspace._poll_runtime_install_progress()
                    mock_refresh.assert_called_once()
                self.assertFalse(workspace._runtime_install_monitor_timer.isActive())
                self.assertIn(text('zh-CN', 'runtime_install_registration_incomplete', code=0), status_msgs[-1])
            finally:
                if proc_b.poll() is None:
                    proc_b.kill()
                    proc_b.wait(timeout=5)

            # Case D: registration_completed=True -> GUI declares final success!
            result_b.write_text(json.dumps({'status': 'ok', 'driver_validated': True, 'registration_completed': True}), encoding='utf-8')
            workspace._runtime_install_process = None
            workspace._runtime_install_result_path = result_b
            workspace._runtime_install_monitor_timer.start()
            with patch.object(workspace, '_request_runtime_management_refresh') as mock_refresh:
                workspace._poll_runtime_install_progress()
                mock_refresh.assert_called_once()
            self.assertFalse(workspace._runtime_install_monitor_timer.isActive())
            self.assertEqual(status_msgs[-1], text('zh-CN', 'runtime_refresh_done'))
        finally:
            workspace.deleteLater()
            app.processEvents()

    @unittest.skipUnless(os.name == 'nt', 'Real Windows PowerShell atomic registry protection test')
    def test_powershell_atomic_registry_update_protects_existing_registry_when_locked(self) -> None:
        ps_exe = shutil.which('powershell.exe')
        if not ps_exe:
            self.skipTest('powershell.exe not available')
        script_text = (ROOT / 'scripts' / 'install_runtime.ps1').read_text(encoding='utf-8')
        start_marker = '$registryTempPath = Join-Path $payloadTarget \'_registry_tmp.json\''
        end_marker = 'if ($regExitCode -ne 0) { throw "Runtime registry update failed." }'
        snippet = script_text[script_text.index(start_marker):script_text.index(end_marker) + len(end_marker)]

        reg_dir = TEST_ROOT / 'ps_atomic_reg' / 'runtime'
        payload_target = reg_dir / 'components' / 'semantic-core-new'
        payload_target.mkdir(parents=True, exist_ok=True)
        registry_path = reg_dir / '_runtime_components.json'
        original_registry = '{"semantic-core": {"path": "components\\\\semantic-core-old", "profile": "cpu", "validated": true}}\n'
        registry_path.write_text(original_registry, encoding='utf-8')
        result_path = TEST_ROOT / 'ps_atomic_reg' / 'result.json'
        result_path.write_text(
            json.dumps({
                'status': 'ok',
                'driver_validated': True,
                'registration_completed': False,
                'profile': 'cuda',
                'component': 'semantic-core',
                'payload_target': str(payload_target),
                'torch_version': '2.10.0+cu128',
                'torch_cuda_build': '12.8',
                'manifest_sha256': 'abcd1234',
            }),
            encoding='utf-8',
        )
        harness = (
            f"$pythonExe = '{sys.executable}'\n"
            "$pythonPrefix = @()\n"
            f"$componentRegistryPath = '{registry_path}'\n"
            "$normalizedRequestedComponent = 'semantic-core'\n"
            f"$target = '{reg_dir}'\n"
            f"$payloadTarget = '{payload_target}'\n"
            "$effectiveProfile = 'cuda'\n"
            "$effectiveSource = 'official'\n"
            f"$resultPath = '{result_path}'\n"
            + snippet
        )
        harness_path = TEST_ROOT / 'ps_atomic_reg' / 'run_reg.ps1'
        harness_path.write_text(harness, encoding='utf-8-sig')

        # 1) Lock _runtime_components.json without FILE_SHARE_DELETE -> update MUST fail & original registry MUST remain intact!
        handle = _open_windows_handle_without_share_delete(registry_path)
        try:
            failed = subprocess.run([ps_exe, '-ExecutionPolicy', 'Bypass', '-NoProfile', '-File', str(harness_path)], capture_output=True, text=True, timeout=30)
            self.assertNotEqual(failed.returncode, 0)
            self.assertEqual(registry_path.read_text(encoding='utf-8'), original_registry)
            self.assertFalse(json.loads(result_path.read_text(encoding='utf-8'))['registration_completed'])
            self.assertEqual(list(reg_dir.glob('*.tmp')), [])
        finally:
            _close_windows_handle(handle)

        # 2) Once unlocked, update succeeds and sets registration_completed=True in result.json.
        succeeded = subprocess.run([ps_exe, '-ExecutionPolicy', 'Bypass', '-NoProfile', '-File', str(harness_path)], capture_output=True, text=True, timeout=30)
        self.assertEqual(succeeded.returncode, 0, msg=succeeded.stdout + '\n' + succeeded.stderr)
        updated_reg = json.loads(registry_path.read_text(encoding='utf-8'))
        self.assertEqual(updated_reg['semantic-core']['profile'], 'cuda')
        self.assertEqual(updated_reg['semantic-core']['torch_version'], '2.10.0+cu128')
        updated_result = json.loads(result_path.read_text(encoding='utf-8'))
        self.assertTrue(updated_result['registration_completed'])

    def test_wheelhouse_reuses_valid_cached_wheel_and_rejects_corrupted_cache(self) -> None:
        from tests.test_runtime_install_driver import _build_pure_python_wheel, _sha256

        repo_a = TEST_ROOT / 'cache_test' / 'repo_a'
        repo_b = TEST_ROOT / 'cache_test' / 'repo_b'
        w1 = _build_pure_python_wheel(repo_a, package_name='pkg-one', import_name='pkg_one', version='1.0.0')
        w2 = _build_pure_python_wheel(repo_b, package_name='pkg-two', import_name='pkg_two', version='1.0.0')
        w1_sha = _sha256(w1)
        w2_sha = _sha256(w2)

        wheelhouse = TEST_ROOT / 'cache_test' / 'wheelhouse'
        diag_path = TEST_ROOT / 'cache_test' / 'diag.json'
        manifest = {
            'schema_version': 2,
            'profile': 'cpu',
            'component': 'semantic-core',
            'artifacts': [
                {'name': 'pkg-one', 'version': '1.0.0', 'requirement': 'pkg-one==1.0.0', 'filename': w1.name, 'sha256': w1_sha, 'source_key': 'local'},
                {'name': 'pkg-two', 'version': '1.0.0', 'requirement': 'pkg-two==1.0.0', 'filename': w2.name, 'sha256': w2_sha, 'source_key': 'local'},
            ],
            'source_profiles': {
                'official': {'local': {'find_links': [str(repo_a)]}},
                'mirror': {'local': {'find_links': [str(repo_a)]}},
            },
        }
        tracker1 = drv.DiagnosticsTracker(diag_path, {'status': 'running'})
        # 1) First run downloads w1, then fails because w2 is not in repo_a yet.
        with self.assertRaises(RuntimeError):
            drv._prepare_exact_wheelhouse(manifest=manifest, requested_source='official', wheelhouse=wheelhouse, tracker=tracker1)
        self.assertTrue((wheelhouse / w1.name).exists())
        self.assertEqual(_sha256(wheelhouse / w1.name), w1_sha)

        # 2) Second run with both repos available reuses cached w1 (only 1 download attempt for w2!).
        manifest['source_profiles']['official']['local']['find_links'] = [str(repo_a), str(repo_b)]
        tracker2 = drv.DiagnosticsTracker(diag_path, {'status': 'running'})
        verified, _ = drv._prepare_exact_wheelhouse(manifest=manifest, requested_source='official', wheelhouse=wheelhouse, tracker=tracker2)
        self.assertEqual(len(verified), 2)
        attempted_files = [a['filename'] for a in (tracker2.payload.get('download_attempts') or [])]
        self.assertNotIn(w1.name, attempted_files)
        self.assertIn(w2.name, attempted_files)

        # 3) Corrupted cached wheel (tampered bytes) MUST be rejected and re-downloaded!
        (wheelhouse / w1.name).write_bytes(b'corrupted-wheel-bytes')
        tracker3 = drv.DiagnosticsTracker(diag_path, {'status': 'running'})
        verified3, _ = drv._prepare_exact_wheelhouse(manifest=manifest, requested_source='official', wheelhouse=wheelhouse, tracker=tracker3)
        self.assertEqual(len(verified3), 2)
        attempted_files3 = [a['filename'] for a in (tracker3.payload.get('download_attempts') or [])]
        self.assertIn(w1.name, attempted_files3)
        self.assertNotIn(w2.name, attempted_files3)
        self.assertEqual(_sha256(wheelhouse / w1.name), w1_sha)

    def test_async_repair_worker_cancels_on_close_and_does_not_skip_deferred_safe_mode_cache(self) -> None:
        app = get_app()
        theme = build_theme('classic', 100, theme_mode='light')
        paths = ensure_data_paths(str(TEST_ROOT / 'data_cancel'), str(SAMPLE_ROOT))
        config = AppConfig(vault_path=str(SAMPLE_ROOT), data_root=str(paths.global_root))
        workspace = ConfigWorkspace(config=config, paths=paths, language_code='zh-CN', theme=theme)
        try:
            # Deferred safe_mode snapshot MUST trigger async worker instead of being treated as fresh.
            workspace._acceleration_payload = {'safe_mode': True, 'runtime_status': 'deferred', 'gpu_present': True}
            workers: list[_FakeSlowProbeWorker] = []

            def _make_worker(*_args, **_kwargs):
                w = _FakeSlowProbeWorker(delay_ms=200)
                workers.append(w)
                return w

            with patch('omniclip_rag.ui_next_qt.config_workspace.RuntimeProbeWorker', side_effect=_make_worker):
                workspace._open_runtime_component_repair('gpu-acceleration')
                self.assertEqual(len(workers), 1)
                self.assertTrue(workers[0].started)
                # Closing workspace must actually call cancel() on the running worker!
                workspace.close()
                self.assertTrue(workers[0].cancel_called)
                self.assertIsNone(workspace._runtime_repair_prepare_worker)
        finally:
            workspace.deleteLater()
            app.processEvents()

    # ------------------------------------------------------------------
    # Round 3: All 12 real PowerShell registration integrity & GUI tests
    # ------------------------------------------------------------------
    @unittest.skipUnless(os.name == 'nt', 'Real Windows PowerShell registration integrity test')
    def test_real_powershell_registration_integrity_all_scenarios(self) -> None:
        ps_exe = shutil.which('powershell.exe')
        if not ps_exe:
            self.skipTest('powershell.exe not available')
        script_text = (ROOT / 'scripts' / 'install_runtime.ps1').read_text(encoding='utf-8')
        start_marker = '$registryTempPath = Join-Path $payloadTarget \'_registry_tmp.json\''
        end_marker = 'if ($regExitCode -ne 0) { throw "Runtime registry update failed." }'
        snippet = script_text[script_text.index(start_marker):script_text.index(end_marker) + len(end_marker)]

        def _run_ps_register(
            case_name: str,
            *,
            existing_registry_text: str | None,
            result_text: str | None,
            profile: str = 'cuda',
            component: str = 'semantic-core',
            lock_registry: bool = False,
            lock_result: bool = False,
        ) -> tuple[subprocess.CompletedProcess[str], Path, Path, Path]:
            base = TEST_ROOT / 'reg_r3' / case_name
            reg_dir = base / 'runtime'
            payload_target = reg_dir / 'components' / f'{component}-new'
            payload_target.mkdir(parents=True, exist_ok=True)
            registry_path = reg_dir / '_runtime_components.json'
            if existing_registry_text is not None:
                registry_path.write_text(existing_registry_text, encoding='utf-8')
            result_path = base / 'result.json'
            if result_text is not None:
                result_path.write_text(result_text, encoding='utf-8')
            harness = (
                f"$pythonExe = '{sys.executable}'\n"
                "$pythonPrefix = @()\n"
                f"$componentRegistryPath = '{registry_path}'\n"
                f"$normalizedRequestedComponent = '{component}'\n"
                f"$target = '{reg_dir}'\n"
                f"$payloadTarget = '{payload_target}'\n"
                f"$effectiveProfile = '{profile}'\n"
                "$effectiveSource = 'official'\n"
                f"$resultPath = '{result_path}'\n"
                + snippet
            )
            harness_path = base / 'run_reg.ps1'
            harness_path.write_text(harness, encoding='utf-8-sig')
            h_reg = _open_windows_handle_without_share_delete(registry_path) if lock_registry else None
            h_res = _open_windows_handle_without_share_delete(result_path) if lock_result else None
            try:
                completed = subprocess.run(
                    [ps_exe, '-ExecutionPolicy', 'Bypass', '-NoProfile', '-File', str(harness_path)],
                    capture_output=True,
                    timeout=30,
                )
            finally:
                if h_res is not None:
                    _close_windows_handle(h_res)
                if h_reg is not None:
                    _close_windows_handle(h_reg)
            return completed, registry_path, result_path, payload_target

        def _valid_result(payload_target: Path, *, profile: str = 'cuda', component: str = 'semantic-core') -> str:
            return json.dumps({
                'status': 'ok',
                'driver_validated': True,
                'registration_completed': False,
                'profile': profile,
                'component': component,
                'payload_target': str(payload_target),
                'torch_version': '2.10.0+cu128',
                'torch_cuda_build': '12.8',
                'manifest_sha256': 'sha256digest',
            })

        # 1) First install (no existing registry file) -> creates cleanly
        base1 = TEST_ROOT / 'reg_r3' / 'c1_first' / 'runtime' / 'components' / 'semantic-core-new'
        c1, reg1, res1, _ = _run_ps_register('c1_first', existing_registry_text=None, result_text=_valid_result(base1))
        self.assertEqual(c1.returncode, 0)
        self.assertEqual(json.loads(reg1.read_text(encoding='utf-8'))['semantic-core']['profile'], 'cuda')
        self.assertTrue(json.loads(res1.read_text(encoding='utf-8'))['registration_completed'])

        # 2) Multi-component registry: updating semantic-core preserves vector-store untouched
        existing_multi = json.dumps({
            'semantic-core': {'path': 'components\\semantic-core-old', 'profile': 'cpu', 'validated': True},
            'vector-store': {'path': 'components\\vector-store-v1', 'profile': 'cpu', 'validated': True},
        })
        base2 = TEST_ROOT / 'reg_r3' / 'c2_multi' / 'runtime' / 'components' / 'semantic-core-new'
        c2, reg2, res2, _ = _run_ps_register('c2_multi', existing_registry_text=existing_multi, result_text=_valid_result(base2))
        self.assertEqual(c2.returncode, 0)
        reg2_data = json.loads(reg2.read_text(encoding='utf-8'))
        self.assertEqual(reg2_data['semantic-core']['profile'], 'cuda')
        self.assertEqual(reg2_data['vector-store']['path'], 'components\\vector-store-v1')

        # 3) Corrupted existing registry JSON -> MUST fail and preserve original file byte-for-byte
        corrupt_reg = '{corrupt json'
        base3 = TEST_ROOT / 'reg_r3' / 'c3_corrupt_reg' / 'runtime' / 'components' / 'semantic-core-new'
        c3, reg3, res3, _ = _run_ps_register('c3_corrupt_reg', existing_registry_text=corrupt_reg, result_text=_valid_result(base3))
        self.assertNotEqual(c3.returncode, 0)
        self.assertEqual(reg3.read_text(encoding='utf-8'), corrupt_reg)
        self.assertFalse(json.loads(res3.read_text(encoding='utf-8'))['registration_completed'])

        # 4) Invalid existing registry structure (list & non-dict entry) -> MUST fail and preserve original
        for label, bad_struct in (('c4a_list', '["bad"]'), ('c4b_nondict', '{"semantic-core": "bad"}')):
            base4 = TEST_ROOT / 'reg_r3' / label / 'runtime' / 'components' / 'semantic-core-new'
            c4, reg4, res4, _ = _run_ps_register(label, existing_registry_text=bad_struct, result_text=_valid_result(base4))
            self.assertNotEqual(c4.returncode, 0)
            self.assertEqual(reg4.read_text(encoding='utf-8'), bad_struct)

        # 5) Locked existing registry -> MUST fail and preserve original
        base5 = TEST_ROOT / 'reg_r3' / 'c5_locked_reg' / 'runtime' / 'components' / 'semantic-core-new'
        c5, reg5, _, _ = _run_ps_register('c5_locked_reg', existing_registry_text=existing_multi, result_text=_valid_result(base5), lock_registry=True)
        self.assertNotEqual(c5.returncode, 0)
        self.assertEqual(reg5.read_text(encoding='utf-8'), existing_multi)

        # 6, 7, 8, 9) Empty / {} / corrupt / error / missing driver_validated result.json -> MUST fail & never touch registry
        bad_results = [
            ('c6a_empty', ''),
            ('c6b_empty_obj', '{}'),
            ('c7_corrupt_res', '{not json'),
            ('c8_error_res', json.dumps({'status': 'error', 'error_message': 'boom'})),
            ('c9a_missing_dv', json.dumps({'status': 'ok', 'profile': 'cuda', 'component': 'semantic-core'})),
            ('c9b_false_dv', json.dumps({'status': 'ok', 'driver_validated': False, 'profile': 'cuda', 'component': 'semantic-core'})),
        ]
        for label, bad_res in bad_results:
            c_bad, reg_bad, _, _ = _run_ps_register(label, existing_registry_text=existing_multi, result_text=bad_res)
            self.assertNotEqual(c_bad.returncode, 0, msg=f'Expected failure for {label}')
            self.assertEqual(reg_bad.read_text(encoding='utf-8'), existing_multi)

        # 12) Registry succeeds, but result.json is locked -> registry updated cleanly & error distinguishes notification failure
        base12 = TEST_ROOT / 'reg_r3' / 'c12_locked_res' / 'runtime' / 'components' / 'semantic-core-new'
        c12, reg12, _, _ = _run_ps_register('c12_locked_res', existing_registry_text=existing_multi, result_text=_valid_result(base12), lock_result=True)
        self.assertNotEqual(c12.returncode, 0)
        self.assertEqual(json.loads(reg12.read_text(encoding='utf-8'))['semantic-core']['profile'], 'cuda')
        stderr12 = (c12.stderr or b'').decode('utf-8', errors='replace')
        self.assertIn('registered', stderr12.lower())

        # 11) GUI _poll_runtime_install_progress rejects missing or non-bool registration_completed
        app = get_app()
        theme = build_theme('classic', 100, theme_mode='light')
        paths = ensure_data_paths(str(TEST_ROOT / 'data_r3_gui'), str(SAMPLE_ROOT))
        config = AppConfig(vault_path=str(SAMPLE_ROOT), data_root=str(paths.global_root))
        workspace = ConfigWorkspace(config=config, paths=paths, language_code='zh-CN', theme=theme)
        try:
            for bad_payload in (
                {'status': 'ok', 'driver_validated': True},
                {'status': 'ok', 'driver_validated': True, 'registration_completed': 'true'},
            ):
                gui_res = TEST_ROOT / 'reg_r3' / 'gui_missing_reg.json'
                gui_res.write_text(json.dumps(bad_payload), encoding='utf-8')
                workspace._runtime_install_process = None
                workspace._runtime_install_result_path = gui_res
                workspace._runtime_install_diagnostics_path = TEST_ROOT / 'reg_r3' / 'gui_diag.json'
                workspace._runtime_install_monitor_timer.start()
                with patch.object(workspace, '_request_runtime_management_refresh') as mock_refresh:
                    workspace._poll_runtime_install_progress()
                    mock_refresh.assert_not_called()
                self.assertTrue(workspace._runtime_install_monitor_timer.isActive())
        finally:
            workspace.deleteLater()
            app.processEvents()

    # ------------------------------------------------------------------
    # Round 4: Cross-component mismatch + full PS1 outer catch -> GUI chain
    # ------------------------------------------------------------------
    @unittest.skipUnless(os.name == 'nt', 'Real Windows PowerShell component matching and outer catch test')
    def test_real_powershell_component_strict_matching_and_outer_catch_gui_chain(self) -> None:
        ps_exe = shutil.which('powershell.exe')
        if not ps_exe:
            self.skipTest('powershell.exe not available')
        script_text = (ROOT / 'scripts' / 'install_runtime.ps1').read_text(encoding='utf-8').replace('\r\n', '\n')
        helper_start = script_text.index('function Write-AtomicJsonFile {')
        helper_end = script_text.index('$sharedRoot = Split-Path -Parent $target')
        helper_code = script_text[helper_start:helper_end]
        reg_start = script_text.index('$registryTempPath = Join-Path $payloadTarget \'_registry_tmp.json\'')
        reg_end = script_text.index('Write-Host "Runtime validation succeeded."')
        reg_code = script_text[reg_start:reg_end]
        catch_start = script_text.index('} catch {\n    if ($registryCommitted)')
        catch_code = script_text[catch_start:]

        def _run_outer_ps(
            case_name: str,
            *,
            requested_component: str,
            driver_payload: dict[str, object],
            existing_registry: str | None = None,
            lock_result: bool = False,
        ) -> tuple[subprocess.Popen, int, Path, Path, Path]:
            base = TEST_ROOT / 'reg_r4' / case_name
            reg_dir = base / 'runtime'
            payload_target = reg_dir / 'components' / f'{requested_component}-new'
            payload_target.mkdir(parents=True, exist_ok=True)
            registry_path = reg_dir / '_runtime_components.json'
            if existing_registry is not None:
                registry_path.write_text(existing_registry, encoding='utf-8')
            result_path = base / 'result.json'
            diag_path = base / 'diag.json'
            diag_path.write_text('{"status": "running"}', encoding='utf-8')
            payload_copy = dict(driver_payload)
            if payload_copy.get('payload_target') == '__AUTO__':
                payload_copy['payload_target'] = str(payload_target)
            if payload_copy.get('runtime_root') == '__AUTO__':
                payload_copy['runtime_root'] = str(reg_dir)
            result_path.write_text(json.dumps(payload_copy), encoding='utf-8')

            harness = (
                "$ErrorActionPreference = 'Stop'\n"
                + helper_code
                + f"$pythonExe = '{sys.executable}'\n"
                "$pythonPrefix = @()\n"
                f"$componentRegistryPath = '{registry_path}'\n"
                f"$normalizedRequestedComponent = '{requested_component}'\n"
                f"$target = '{reg_dir}'\n"
                f"$payloadTarget = '{payload_target}'\n"
                "$effectiveProfile = 'cuda'\n"
                "$effectiveSource = 'official'\n"
                f"$diagnosticsPath = '{diag_path}'\n"
                f"$resultPath = '{result_path}'\n"
                "$registryCommitted = $false\n"
                "try {\n"
                + reg_code
                + "\n"
                + catch_code
            )
            harness_path = base / 'run_outer.ps1'
            harness_path.write_text(harness, encoding='utf-8-sig')
            h_res = _open_windows_handle_without_share_delete(result_path) if lock_result else None
            try:
                proc = subprocess.Popen(
                    [ps_exe, '-ExecutionPolicy', 'Bypass', '-NoProfile', '-File', str(harness_path)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                rc = proc.wait(timeout=30)
            finally:
                if h_res is not None:
                    _close_windows_handle(h_res)
            return proc, rc, registry_path, result_path, payload_target

        orig_reg = json.dumps({'vector-store': {'path': 'components\\vector-store-v1', 'profile': 'cpu', 'validated': True}})

        # 1) Cross-component mismatches + missing payload_target -> ALL must fail & preserve orig_reg!
        mismatches = [
            ('all_got_semantic', 'all', {'status': 'ok', 'driver_validated': True, 'profile': 'cuda', 'component': 'semantic-core', 'payload_target': '__AUTO__'}),
            ('all_got_vector', 'all', {'status': 'ok', 'driver_validated': True, 'profile': 'cuda', 'component': 'vector-store', 'payload_target': '__AUTO__'}),
            ('semantic_got_vector', 'semantic-core', {'status': 'ok', 'driver_validated': True, 'profile': 'cuda', 'component': 'vector-store', 'payload_target': '__AUTO__'}),
            ('vector_got_semantic', 'vector-store', {'status': 'ok', 'driver_validated': True, 'profile': 'cuda', 'component': 'semantic-core', 'payload_target': '__AUTO__'}),
            ('semantic_got_all', 'semantic-core', {'status': 'ok', 'driver_validated': True, 'profile': 'cuda', 'component': 'all', 'payload_target': '__AUTO__'}),
            ('missing_payload_target', 'semantic-core', {'status': 'ok', 'driver_validated': True, 'profile': 'cuda', 'component': 'semantic-core'}),
        ]
        for label, req_comp, drv_payload in mismatches:
            _, rc, reg_p, res_p, _ = _run_outer_ps(label, requested_component=req_comp, driver_payload=drv_payload, existing_registry=orig_reg)
            self.assertNotEqual(rc, 0, msg=f'Expected rejection for {label}')
            self.assertEqual(reg_p.read_text(encoding='utf-8'), orig_reg)
            res_after = json.loads(res_p.read_text(encoding='utf-8'))
            self.assertEqual(res_after['status'], 'error')
            self.assertFalse(res_after['registration_completed'])

        # 2) Valid installs for all 3 modes: all, semantic-core, vector-store
        for req_comp, expected_keys in (
            ('all', {'semantic-core', 'vector-store'}),
            ('semantic-core', {'semantic-core'}),
            ('vector-store', {'vector-store'}),
        ):
            _, rc, reg_p, res_p, _ = _run_outer_ps(
                f'valid_{req_comp}',
                requested_component=req_comp,
                driver_payload={'status': 'ok', 'driver_validated': True, 'profile': 'cuda', 'component': req_comp, 'payload_target': '__AUTO__'},
            )
            self.assertEqual(rc, 0, msg=f'Expected success for valid_{req_comp}')
            reg_data = json.loads(reg_p.read_text(encoding='utf-8'))
            self.assertEqual(set(reg_data.keys()), expected_keys)
            self.assertTrue(json.loads(res_p.read_text(encoding='utf-8'))['registration_completed'])

        # 3) Full outer PS1 -> GUI chain when registry succeeds, but result.json is locked during final notification!
        proc_notify, rc_notify, reg_notify, res_notify, _ = _run_outer_ps(
            'registered_notify_failed',
            requested_component='semantic-core',
            driver_payload={
                'status': 'ok',
                'driver_validated': True,
                'registration_completed': False,
                'profile': 'cuda',
                'component': 'semantic-core',
                'runtime_root': '__AUTO__',
                'payload_target': '__AUTO__',
                'torch_version': '2.10.0+cu128',
                'torch_cuda_build': '12.8',
            },
            existing_registry=orig_reg,
            lock_result=True,
        )
        # Outer PowerShell must exit with code 2, keep new registry intact, and NOT overwrite result.json with error!
        self.assertEqual(rc_notify, 2)
        reg_notify_data = json.loads(reg_notify.read_text(encoding='utf-8'))
        self.assertEqual(reg_notify_data['semantic-core']['profile'], 'cuda')
        self.assertEqual(reg_notify_data['vector-store']['profile'], 'cpu')
        res_notify_data = json.loads(res_notify.read_text(encoding='utf-8'))
        self.assertEqual(res_notify_data['status'], 'ok')
        self.assertFalse(res_notify_data['registration_completed'])

        # Now feed this exact exited PowerShell proc + result.json into GUI _poll_runtime_install_progress()!
        app = get_app()
        theme = build_theme('classic', 100, theme_mode='light')
        paths = ensure_data_paths(str(TEST_ROOT / 'data_r4_gui'), str(SAMPLE_ROOT))
        config = AppConfig(vault_path=str(SAMPLE_ROOT), data_root=str(paths.global_root))
        workspace = ConfigWorkspace(config=config, paths=paths, language_code='zh-CN', theme=theme)
        try:
            status_msgs: list[str] = []
            workspace.statusMessageChanged.connect(status_msgs.append)

            # A) Registry on disk is readable & confirms semantic-core is registered -> GUI reports registered-notify-failed (NOT failed!)
            workspace._runtime_install_process = proc_notify
            workspace._runtime_install_result_path = res_notify
            workspace._runtime_install_diagnostics_path = res_notify.with_name('diag.json')
            workspace._runtime_install_component_label = 'N卡 / CUDA 加速'
            workspace._runtime_install_monitor_timer.start()
            with patch.object(workspace, '_request_runtime_management_refresh') as mock_refresh:
                workspace._poll_runtime_install_progress()
                mock_refresh.assert_called_once()
            self.assertFalse(workspace._runtime_install_monitor_timer.isActive())
            self.assertEqual(status_msgs[-1], text('zh-CN', 'runtime_install_registered_notify_failed', component='N卡 / CUDA 加速'))

            # B) If on-disk registry cannot be reliably confirmed (missing runtime_root) -> GUI reports unconfirmed (refresh prompt)!
            res_unconfirmed = res_notify.with_name('result_unconfirmed.json')
            res_unconfirmed.write_text(json.dumps({'status': 'ok', 'driver_validated': True, 'registration_completed': False}), encoding='utf-8')
            workspace._runtime_install_process = proc_notify
            workspace._runtime_install_result_path = res_unconfirmed
            workspace._runtime_install_monitor_timer.start()
            with patch.object(workspace, '_request_runtime_management_refresh') as mock_refresh:
                workspace._poll_runtime_install_progress()
                mock_refresh.assert_called_once()
            self.assertFalse(workspace._runtime_install_monitor_timer.isActive())
            self.assertEqual(status_msgs[-1], text('zh-CN', 'runtime_install_status_unconfirmed', code=2))
        finally:
            workspace.deleteLater()
            app.processEvents()


if __name__ == '__main__':
    unittest.main()
