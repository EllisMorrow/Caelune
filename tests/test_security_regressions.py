from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from build import BuildTarget, _extract_zip, _prepare_bundled_python
from omniclip_rag import config as config_module
from omniclip_rag.config import AppConfig, ensure_data_paths, load_config, save_config
from omniclip_rag.data_root_bootstrap import _load_bootstrap_payload, write_bootstrap_pointer
from omniclip_rag.extensions.models import ExtensionDirectoryState, ExtensionSourceDirectory
from omniclip_rag.extensions.parsers import pdf as pdf_parser
from omniclip_rag.extensions.registry import ExtensionRegistry
from omniclip_rag.extensions.runtimes import tika_runtime
from omniclip_rag.extensions.service import PdfExtensionService, TikaExtensionService
from omniclip_rag.extensions.watch import ExtensionWatchService
from omniclip_rag.models import ChunkRecord, ParsedFile
from omniclip_rag.preflight import _scan_vault as preflight_scan_vault
from omniclip_rag.process_utils import run_hidden
from omniclip_rag.runtime_layout import (
    apply_pending_runtime_updates,
    clear_runtime_component_registry,
    runtime_component_live_roots,
    runtime_component_registry_path,
    runtime_components_root,
    runtime_pending_component_manifest_path,
    runtime_pending_component_payload_dir,
)
from omniclip_rag.service import OmniClipService, _apply_output_redaction, _load_source_lines
from omniclip_rag.storage import MetadataStore
from omniclip_rag.vector_index import _normalize_model_dir_name, get_local_model_dir
from runtime_support import install_runtime_driver


ROOT = Path(__file__).resolve().parents[1]
TEST_ROOT = ROOT / '.tmp' / 'test_security_regressions'


class _FakeProcess:
    def __init__(self, pid: int = 9123) -> None:
        self.pid = pid
        self._returncode = None

    def poll(self):
        return self._returncode

    def terminate(self) -> None:
        self._returncode = 0

    def kill(self) -> None:
        self._returncode = 1

    def wait(self, timeout=None):
        del timeout
        if self._returncode is None:
            self._returncode = 0
        return self._returncode


class SecurityRegressionsTests(unittest.TestCase):
    def setUp(self) -> None:
        if TEST_ROOT.exists():
            shutil.rmtree(TEST_ROOT, ignore_errors=True)
        TEST_ROOT.mkdir(parents=True, exist_ok=True)
        self._env = patch.dict(
            os.environ,
            {
                'APPDATA': str((TEST_ROOT / 'appdata').resolve()),
                'LOCALAPPDATA': str((TEST_ROOT / 'localappdata').resolve()),
                'OMNICLIP_STRICT_TEST_ROOT': str((ROOT / '.tmp').resolve()),
            },
            clear=False,
        )
        self._env.start()

    def tearDown(self) -> None:
        self._env.stop()
        if TEST_ROOT.exists():
            shutil.rmtree(TEST_ROOT, ignore_errors=True)

    def test_run_hidden_supports_input_large_output_and_timeout(self) -> None:
        res = run_hidden(
            [sys.executable, '-c', 'import sys; data = sys.stdin.buffer.read(); sys.stdout.buffer.write(data[::-1])'],
            input=b'abc123',
            capture_output=True,
            check=True,
            timeout=5,
        )
        self.assertEqual(res.stdout, b'321cba')

        large = run_hidden(
            [
                sys.executable,
                '-c',
                'import sys; sys.stdout.write("A" * 70000); sys.stderr.write("B" * 70000)',
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        self.assertEqual(len(large.stdout), 70000)
        self.assertEqual(len(large.stderr), 70000)

        with self.assertRaises(subprocess.TimeoutExpired):
            run_hidden(
                [sys.executable, '-c', 'import time; time.sleep(5)'],
                capture_output=True,
                text=True,
                timeout=0.25,
            )

    def test_win_directory_exists_and_config_backup_recovery(self) -> None:
        if os.name == 'nt':
            missing_dir = TEST_ROOT / 'does_not_exist_dir'
            self.assertFalse(config_module._win_directory_exists(missing_dir))
            with patch.object(Path, 'mkdir', side_effect=PermissionError('denied')):
                with self.assertRaises(PermissionError):
                    config_module._ensure_directory(missing_dir)

        vault = TEST_ROOT / 'vault'
        vault.mkdir(parents=True, exist_ok=True)
        paths = ensure_data_paths(str(TEST_ROOT / 'data'), str(vault))
        self.assertIsNone(load_config(paths))

        first_cfg = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), ui_theme='dark')
        save_config(first_cfg, paths)
        second_cfg = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), ui_theme='nord')
        save_config(second_cfg, paths)

        backup_file = paths.config_file.with_name('config.json.bak')
        self.assertTrue(backup_file.exists())

        paths.config_file.write_text('{broken-json', encoding='utf-8')
        recovered = load_config(paths)
        self.assertIsNotNone(recovered)
        assert recovered is not None
        self.assertEqual(recovered.ui_theme, 'dark')

        backup_file.unlink()
        paths.config_file.write_text('{broken-json-no-backup', encoding='utf-8')
        self.assertIsNone(load_config(paths))

    def test_bootstrap_pointer_recovers_from_backup(self) -> None:
        data_a = TEST_ROOT / 'data_a'
        data_b = TEST_ROOT / 'data_b'
        data_a.mkdir(parents=True, exist_ok=True)
        data_b.mkdir(parents=True, exist_ok=True)
        pointer = write_bootstrap_pointer(data_a)
        write_bootstrap_pointer(data_b)
        pointer.write_text('{corrupt', encoding='utf-8')
        payload = _load_bootstrap_payload(pointer)
        self.assertEqual(Path(payload['active_data_root']).resolve(), data_a.resolve())

    def test_markdown_scanners_and_source_reader_block_out_of_vault_escape(self) -> None:
        vault = TEST_ROOT / 'md_vault'
        outside = TEST_ROOT / 'outside_secret.md'
        vault.mkdir(parents=True, exist_ok=True)
        (vault / 'inside.md').write_text('- inside note\n', encoding='utf-8')
        outside.write_text('- outside secret\n', encoding='utf-8')
        escape_candidate = vault / 'escape.md'
        escape_candidate.write_text('- placeholder\n', encoding='utf-8')

        paths = ensure_data_paths(str(TEST_ROOT / 'md_data'), str(vault))
        config = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), vector_backend='disabled')
        service = OmniClipService(config, paths)
        orig_resolve = Path.resolve

        def fake_resolve(path_self: Path, strict: bool = False) -> Path:
            if path_self.name == 'escape.md':
                return orig_resolve(outside, strict=strict)
            return orig_resolve(path_self, strict=strict)

        try:
            with patch.object(Path, 'resolve', fake_resolve):
                scanned = service.scan_vault()
                self.assertEqual([p.name for p in scanned], ['inside.md'])
                snapshot, err = service._snapshot_safe()
                self.assertIsNone(err)
                assert snapshot is not None
                self.assertEqual(list(snapshot.keys()), ['inside.md'])
                preflight_files = preflight_scan_vault(config)
                self.assertEqual([p.name for p in preflight_files], ['inside.md'])
                stats = service.rebuild_index()
                self.assertEqual(stats['files'], 1)
                self.assertEqual(_load_source_lines(vault, '../outside_secret.md', {}), [])
        finally:
            service.close()

    def test_pdf_parser_enforces_size_limit_and_streaming_sha1(self) -> None:
        sample = TEST_ROOT / 'sample.pdf'
        raw = b'%PDF-1.4\n%test-payload\n'
        sample.write_bytes(raw)
        self.assertEqual(pdf_parser._sha1_file(sample), hashlib.sha1(raw).hexdigest())
        with self.assertRaises(ValueError):
            pdf_parser.inspect_pdf_file(sample, max_file_bytes=4)
        with self.assertRaises(ValueError):
            pdf_parser.parse_pdf_file(TEST_ROOT, sample, max_file_bytes=4)

    def test_extensions_block_out_of_root_files_and_purge_stale_out_of_root_records(self) -> None:
        pdf_root = TEST_ROOT / 'pdf_root'
        tika_root = TEST_ROOT / 'tika_root'
        outside_dir = TEST_ROOT / 'outside_ext'
        pdf_root.mkdir(parents=True, exist_ok=True)
        tika_root.mkdir(parents=True, exist_ok=True)
        outside_dir.mkdir(parents=True, exist_ok=True)

        inside_pdf = pdf_root / 'inside.pdf'
        outside_pdf = outside_dir / 'secret.pdf'
        inside_pdf.write_bytes(b'%PDF-1.4')
        outside_pdf.write_bytes(b'%PDF-1.4')
        escape_pdf = pdf_root / 'escape.pdf'
        escape_pdf.write_bytes(b'%PDF-1.4')

        inside_txt = tika_root / 'inside.txt'
        outside_txt = outside_dir / 'secret.txt'
        inside_txt.write_text('inside text', encoding='utf-8')
        outside_txt.write_text('outside text', encoding='utf-8')
        escape_txt = tika_root / 'escape.txt'
        escape_txt.write_text('placeholder', encoding='utf-8')

        vault = TEST_ROOT / 'ext_vault'
        vault.mkdir(parents=True, exist_ok=True)
        paths = ensure_data_paths(str(TEST_ROOT / 'ext_data'), str(vault))
        config = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), vector_backend='disabled')
        registry = ExtensionRegistry()
        state = registry.load(paths)
        state.pdf_config.enabled = True
        state.pdf_config.source_directories = [
            ExtensionSourceDirectory(path=str(pdf_root), state=ExtensionDirectoryState.ENABLED, selected=True)
        ]
        state.tika_config.enabled = True
        state.tika_config.source_directories = [
            ExtensionSourceDirectory(path=str(tika_root), state=ExtensionDirectoryState.ENABLED, selected=True)
        ]
        for fmt in state.tika_config.selected_formats:
            fmt.enabled = fmt.format_id == 'txt'
        registry.save(paths, state)

        orig_resolve = Path.resolve

        def fake_resolve(path_self: Path, strict: bool = False) -> Path:
            if path_self.name == 'escape.pdf':
                return orig_resolve(outside_pdf, strict=strict)
            if path_self.name == 'escape.txt':
                return orig_resolve(outside_txt, strict=strict)
            return orig_resolve(path_self, strict=strict)

        pdf_service = PdfExtensionService(config, paths)
        tika_service = TikaExtensionService(config, paths)
        watch_service = ExtensionWatchService(config, paths)
        try:
            # Seed a legacy out-of-root indexed record to ensure scan_once purges it.
            stale_pdf = ParsedFile(
                vault_root=outside_dir,
                absolute_path=outside_pdf,
                relative_path=str(outside_pdf.resolve()),
                title='secret.pdf',
                kind='pdf',
                chunks=[
                    ChunkRecord(
                        chunk_id='stale-pdf-1',
                        source_path=str(outside_pdf.resolve()),
                        kind='pdf_paragraph',
                        block_id=None,
                        parent_chunk_id=None,
                        title='secret.pdf',
                        anchor='第 1 页',
                        raw_text='stale secret pdf',
                    )
                ],
                content_hash='h',
                mtime=1.0,
                size=8,
            )
            pdf_service.store.replace_file(stale_pdf)
            stale_tika = ParsedFile(
                vault_root=outside_dir,
                absolute_path=outside_txt,
                relative_path=str(outside_txt.resolve()),
                title='secret.txt',
                kind='tika',
                chunks=[
                    ChunkRecord(
                        chunk_id='stale-tika-1',
                        source_path=str(outside_txt.resolve()),
                        kind='tika_txt',
                        block_id=None,
                        parent_chunk_id=None,
                        title='secret.txt',
                        anchor='Chunk 1',
                        raw_text='stale secret tika',
                    )
                ],
                content_hash='h',
                mtime=1.0,
                size=12,
            )
            tika_service.store.replace_file(stale_tika)

            with patch.object(Path, 'resolve', fake_resolve):
                self.assertEqual([p.name for _, p in pdf_service._iter_pdf_files([pdf_root])], ['inside.pdf'])
                self.assertEqual([p.name for _, p, _ in tika_service._iter_tika_files([tika_root], ['txt'])], ['inside.txt'])
                self.assertEqual(list(watch_service._build_manifest('pdf').keys()), [str(inside_pdf.resolve())])
                self.assertEqual(list(watch_service._build_manifest('tika').keys()), [str(inside_txt.resolve())])

            with patch('omniclip_rag.extensions.service._ensure_pdf_parser_ready', return_value={'parser_schema_version': 'pdf-parser-v1'}), \
                 patch('omniclip_rag.extensions.service._parse_pdf_file', side_effect=lambda sr, ap: ParsedFile(
                     vault_root=sr, absolute_path=ap, relative_path=str(ap), title=ap.name, kind='pdf',
                     chunks=[ChunkRecord(chunk_id='in-pdf-1', source_path=str(ap), kind='pdf_paragraph', block_id=None, parent_chunk_id=None, title=ap.name, anchor='第 1 页', raw_text='inside')],
                     content_hash='h', mtime=ap.stat().st_mtime, size=ap.stat().st_size,
                 )):
                escape_pdf.unlink()
                pdf_service.scan_once()
            self.assertNotIn(str(outside_pdf.resolve()), pdf_service.store.fetch_file_manifest())

            escape_txt.unlink()
            with patch('omniclip_rag.extensions.service._ensure_tika_parser_ready', return_value={'parser_schema_version': 'tika-parser-v1'}), \
                 patch.object(tika_service.runtime_manager, 'ensure_started', return_value=tika_runtime.TikaRuntimeStatus(installed=True, java_available=True, jar_available=True, running=True, healthy=True, port=9998)), \
                 patch('omniclip_rag.extensions.service.parse_file_with_tika', return_value=tika_runtime.TikaParsedContent(content='inside text', content_type='text/plain', strategy='text_plain')):
                tika_service.scan_once()
            self.assertNotIn(str(outside_txt.resolve()), tika_service.store.fetch_file_manifest())
        finally:
            pdf_service.close()
            tika_service.close()

    def test_tika_runtime_security_checksums_zip_slip_and_port_isolation(self) -> None:
        vault = TEST_ROOT / 'tika_rt_vault'
        vault.mkdir(parents=True, exist_ok=True)
        paths = ensure_data_paths(str(TEST_ROOT / 'tika_rt_data'), str(vault))

        with patch('omniclip_rag.extensions.runtimes.tika_runtime._download_file', side_effect=lambda _u, d, **_k: d.write_bytes(b'tampered')):
            with self.assertRaisesRegex(RuntimeError, 'Checksum mismatch'):
                tika_runtime.install_tika_runtime(paths, tika_sha512='0' * 128, jre_sha256='0' * 64)

        bad_zip = TEST_ROOT / 'bad_jre.zip'
        with zipfile.ZipFile(bad_zip, 'w') as zf:
            zf.writestr('../evil.txt', 'pwn')
        with self.assertRaisesRegex(RuntimeError, 'Unsafe archive entry traversal path'):
            tika_runtime._extract_jre_archive(bad_zip, TEST_ROOT / 'jre_out')

        layout = tika_runtime.runtime_layout(paths)
        (layout.jre_root / 'bin').mkdir(parents=True, exist_ok=True)
        (layout.jre_root / 'bin' / 'java.exe').write_text('', encoding='utf-8')
        layout.jar_path.parent.mkdir(parents=True, exist_ok=True)
        layout.jar_path.write_text('', encoding='utf-8')

        # Occupy a port with a foreign socket; manager must not adopt it and must pick an unused port.
        squatter = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        squatter.bind(('127.0.0.1', 0))
        squatter.listen(1)
        occupied_port = squatter.getsockname()[1]
        captured_cmd: list[str] = []
        try:
            manager = tika_runtime.TikaSidecarManager(port=occupied_port, health_timeout=1.0, poll_interval=0.01)
            unstarted = manager.status(paths)
            self.assertFalse(unstarted.running)
            self.assertFalse(unstarted.healthy)

            def fake_popen(cmd, **_kwargs):
                captured_cmd.extend(cmd)
                return _FakeProcess(pid=7788)

            with patch('omniclip_rag.extensions.runtimes.tika_runtime.subprocess.Popen', side_effect=fake_popen), \
                 patch('omniclip_rag.extensions.runtimes.tika_runtime._assign_process_kill_on_close_job', return_value=None), \
                 patch('omniclip_rag.extensions.runtimes.tika_runtime._inspect_listener_ownership', return_value='owned'), \
                 patch('omniclip_rag.extensions.runtimes.tika_runtime.check_tika_health', return_value=True):
                started = manager.ensure_started(paths)
                self.assertTrue(started.running)
                self.assertNotEqual(started.port, occupied_port)
                self.assertEqual(started.pid, 7788)
                self.assertIn('--host', captured_cmd)
                self.assertIn('127.0.0.1', captured_cmd)
                self.assertTrue(any(arg.startswith('-Xmx') for arg in captured_cmd))
                manager.stop()
        finally:
            squatter.close()

        big_file = TEST_ROOT / 'big.bin'
        big_file.write_bytes(b'1234567890')
        with self.assertRaises(tika_runtime.TikaParseError) as ctx:
            tika_runtime.parse_file_with_tika(big_file, max_file_bytes=4)
        self.assertEqual(ctx.exception.code, 'tika_file_too_large')

    def test_runtime_layout_and_model_dir_and_build_guards(self) -> None:
        runtime_dir = TEST_ROOT / 'runtime_guard'
        marker_file = TEST_ROOT / 'must_survive.txt'
        marker_file.write_text('keep', encoding='utf-8')
        outside_dir = TEST_ROOT / 'outside_component'
        outside_dir.mkdir(parents=True, exist_ok=True)
        (outside_dir / 'keep.txt').write_text('keep', encoding='utf-8')

        manifest_path = runtime_pending_component_manifest_path(runtime_dir, 'semantic-core')
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps({'component': 'semantic-core', 'payload_dir': ''}), encoding='utf-8')
        applied = apply_pending_runtime_updates(runtime_dir)
        self.assertEqual(applied, [])
        self.assertTrue(marker_file.exists())

        registry_path = runtime_component_registry_path(runtime_dir)
        registry_path.parent.mkdir(parents=True, exist_ok=True)
        registry_path.write_text(json.dumps({'semantic-core': {'path': str(outside_dir)}}), encoding='utf-8')
        self.assertEqual(clear_runtime_component_registry(runtime_dir, 'semantic-core'), [])
        self.assertTrue(outside_dir.exists())

        models_root = (TEST_ROOT / 'models_data' / 'shared' / 'cache' / 'models').resolve()
        paths = ensure_data_paths(str(TEST_ROOT / 'models_data'), str(TEST_ROOT / 'vault'))
        for malicious in ('..', '.', '../escape', '../../etc'):
            safe_name = _normalize_model_dir_name(malicious)
            self.assertNotIn('..', safe_name)
            resolved = get_local_model_dir(AppConfig(vault_path='', data_root=str(paths.global_root), vector_model=malicious), paths).resolve()
            self.assertTrue(resolved.is_relative_to(models_root))
            self.assertNotEqual(resolved, models_root)

        bad_zip = TEST_ROOT / 'bad_build.zip'
        with zipfile.ZipFile(bad_zip, 'w') as zf:
            zf.writestr('../escape.txt', 'x')
        with self.assertRaisesRegex(RuntimeError, 'Unsafe archive entry'):
            _extract_zip(bad_zip, TEST_ROOT / 'build_out')

        output_dir = TEST_ROOT / 'Caelune-vtest'
        meta_dir = output_dir / 'runtime_support'
        meta_dir.mkdir(parents=True, exist_ok=True)
        (meta_dir / 'bundled_python.json').write_text(
            json.dumps(
                {
                    'package_url': 'https://example.invalid/p.nupkg',
                    'package_filename': 'p.nupkg',
                    'package_sha256': 'a' * 64,
                    'python_executable_relative': 'tools/python.exe',
                }
            ),
            encoding='utf-8',
        )
        fake_pkg = TEST_ROOT / 'p.nupkg'
        with zipfile.ZipFile(fake_pkg, 'w') as zf:
            zf.writestr('tools/python.exe', 'stub')
        target = BuildTarget(
            exe_basename='Caelune',
            spec_path=ROOT / 'Caelune.spec',
            output_name='Caelune-vtest',
            output_dir=output_dir,
            release_zip_path=TEST_ROOT / 'Caelune-vtest.zip',
            support_files={},
        )
        with patch('build._download_file', side_effect=lambda _u, d: shutil.copy2(fake_pkg, d)):
            with self.assertRaisesRegex(RuntimeError, 'checksum mismatch'):
                _prepare_bundled_python(target)

    def test_install_runtime_driver_timeout_without_newline_and_storage_and_redaction(self) -> None:
        with self.assertRaises(TimeoutError):
            install_runtime_driver._run_live(
                [sys.executable, '-c', 'import sys, time; sys.stdout.write("partial"); sys.stdout.flush(); time.sleep(5)'],
                timeout=0.3,
            )

        store = MetadataStore(TEST_ROOT / 'store' / 'meta.sqlite3')
        try:
            parsed = ParsedFile(
                vault_root=TEST_ROOT,
                absolute_path=TEST_ROOT / 'a.md',
                relative_path='a.md',
                title='normal note',
                kind='markdown',
                chunks=[
                    ChunkRecord(chunk_id='c1', source_path='a.md', kind='md_section', block_id=None, parent_chunk_id=None, title='normal note', anchor='h1', raw_text='hello world', position=0),
                    ChunkRecord(chunk_id='c2', source_path='a.md', kind='md_section', block_id=None, parent_chunk_id=None, title='percent 100%_test', anchor='h2', raw_text='100%_test literal', position=1),
                ],
                content_hash='x',
                mtime=1.0,
                size=10,
            )
            store.replace_file(parsed)
            store.update_rendered_chunks([('c1', 'hello world'), ('c2', '100%_test literal')])
            rows_pct = store._search_like('100%_test', 10)
            self.assertEqual([r['chunk_id'] for r in rows_pct], ['c2'])
            self.assertEqual(len(store.fetch_all_rendered_chunks(limit=1)), 1)
        finally:
            store.close()

        cfg = AppConfig(vault_path='', data_root=str(TEST_ROOT), rag_filter_core_enabled=True)
        text = (
            'ghp_1234567890abcdef1234567890abcdef1234 '
            'AKIAIOSFODNN7EXAMPLE '
            '-----BEGIN RSA PRIVATE KEY-----\nSECRET\n-----END RSA PRIVATE KEY-----'
        )
        redacted = _apply_output_redaction(text, cfg)
        self.assertNotIn('ghp_', redacted)
        self.assertNotIn('AKIAIOSFODNN7EXAMPLE', redacted)
        self.assertNotIn('BEGIN RSA PRIVATE KEY', redacted)

    def test_tika_listener_ownership_verification_and_hijack_recovery(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(('127.0.0.1', 0))
        sock.listen(1)
        bound_port = sock.getsockname()[1]
        try:
            self.assertEqual(tika_runtime._inspect_listener_ownership(bound_port, os.getpid()), 'owned')
            if os.name == 'nt':
                self.assertEqual(tika_runtime._inspect_listener_ownership(bound_port, os.getpid() + 99999), 'foreign')
        finally:
            sock.close()

        vault = TEST_ROOT / 'tika_own_vault'
        vault.mkdir(parents=True, exist_ok=True)
        paths = ensure_data_paths(str(TEST_ROOT / 'tika_own_data'), str(vault))
        layout = tika_runtime.runtime_layout(paths)
        (layout.jre_root / 'bin').mkdir(parents=True, exist_ok=True)
        (layout.jre_root / 'bin' / 'java.exe').write_text('', encoding='utf-8')
        layout.jar_path.parent.mkdir(parents=True, exist_ok=True)
        layout.jar_path.write_text('', encoding='utf-8')

        ports_tried: list[int] = []
        procs: list[_FakeProcess] = []

        def fake_popen(cmd, **_kwargs):
            port_val = int(cmd[cmd.index('--port') + 1])
            ports_tried.append(port_val)
            proc = _FakeProcess(pid=8100 + len(procs))
            procs.append(proc)
            return proc

        manager = tika_runtime.TikaSidecarManager(port=0, health_timeout=1.0, poll_interval=0.01)
        with patch('omniclip_rag.extensions.runtimes.tika_runtime.subprocess.Popen', side_effect=fake_popen), \
             patch('omniclip_rag.extensions.runtimes.tika_runtime._assign_process_kill_on_close_job', return_value=None), \
             patch('omniclip_rag.extensions.runtimes.tika_runtime._inspect_listener_ownership', side_effect=['foreign', 'owned', 'owned']), \
             patch('omniclip_rag.extensions.runtimes.tika_runtime.check_tika_health', return_value=True):
            started = manager.ensure_started(paths)
            self.assertEqual(len(ports_tried), 2)
            self.assertNotEqual(ports_tried[0], ports_tried[1])
            self.assertEqual(started.port, ports_tried[1])
            self.assertEqual(procs[0]._returncode, 0)
            self.assertTrue(manager.verify_endpoint_ownership())
            manager.stop()

        manager_fail = tika_runtime.TikaSidecarManager(port=0, health_timeout=1.0, poll_interval=0.01)
        with patch('omniclip_rag.extensions.runtimes.tika_runtime.subprocess.Popen', side_effect=fake_popen), \
             patch('omniclip_rag.extensions.runtimes.tika_runtime._assign_process_kill_on_close_job', return_value=None), \
             patch('omniclip_rag.extensions.runtimes.tika_runtime._inspect_listener_ownership', return_value='foreign'), \
             patch('omniclip_rag.extensions.runtimes.tika_runtime.check_tika_health', return_value=True):
            with self.assertRaisesRegex(RuntimeError, 'Foreign process captured Tika port'):
                manager_fail.ensure_started(paths)

        # Service must refuse to upload file bytes if endpoint ownership cannot be verified.
        config = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), vector_backend='disabled')
        doc = TEST_ROOT / 'private.txt'
        doc.write_text('top secret', encoding='utf-8')
        tika_service = TikaExtensionService(config, paths)
        try:
            with patch.object(tika_service.runtime_manager, 'verify_endpoint_ownership', return_value=False), \
                 patch.object(tika_service.runtime_manager, 'ensure_started', return_value=tika_runtime.TikaRuntimeStatus()), \
                 patch('omniclip_rag.extensions.service.parse_file_with_tika', side_effect=AssertionError('must not upload to unverified endpoint')):
                outcome = tika_service._replace_one_tika_file(TEST_ROOT, doc, 'txt')
                self.assertEqual(outcome.status, 'failed')
                self.assertEqual(outcome.issue_type, 'error_runtime_failed')
        finally:
            tika_service.close()

    def test_apply_pending_runtime_updates_rolls_back_on_move_failure(self) -> None:
        runtime_dir = TEST_ROOT / 'runtime_rollback'
        live_dir = runtime_components_root(runtime_dir) / 'semantic-core'
        live_dir.mkdir(parents=True, exist_ok=True)
        (live_dir / 'marker.txt').write_text('original-live', encoding='utf-8')

        payload_dir = runtime_pending_component_payload_dir(runtime_dir, 'semantic-core')
        payload_dir.mkdir(parents=True, exist_ok=True)
        (payload_dir / 'new.txt').write_text('new-payload', encoding='utf-8')

        manifest_path = runtime_pending_component_manifest_path(runtime_dir, 'semantic-core')
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(
                {
                    'component': 'semantic-core',
                    'payload_dir': str(payload_dir),
                    'cleanup_patterns': [],
                }
            ),
            encoding='utf-8',
        )

        orig_move = shutil.move
        move_calls = 0

        def fail_on_second_move(src, dst, *args, **kwargs):
            nonlocal move_calls
            move_calls += 1
            if move_calls == 2:
                raise OSError('simulated disk move failure')
            return orig_move(src, dst, *args, **kwargs)

        with patch('omniclip_rag.runtime_layout.shutil.move', side_effect=fail_on_second_move):
            with self.assertRaises(OSError):
                apply_pending_runtime_updates(runtime_dir)

        self.assertTrue((live_dir / 'marker.txt').exists())
        self.assertEqual((live_dir / 'marker.txt').read_text(encoding='utf-8'), 'original-live')
        self.assertTrue((payload_dir / 'new.txt').exists())

    def test_isolated_pdf_worker_timeout_and_memory_cap(self) -> None:
        from pypdf import PdfWriter

        sample_pdf = TEST_ROOT / 'isolated.pdf'
        writer = PdfWriter()
        writer.add_blank_page(width=200, height=200)
        with sample_pdf.open('wb') as handle:
            writer.write(handle)

        try:
            info = pdf_parser.inspect_pdf_file(sample_pdf, isolated=True, timeout=15.0)
            self.assertEqual(info['page_count'], 1)
            parsed = pdf_parser.parse_pdf_file(TEST_ROOT, sample_pdf, isolated=True, timeout=15.0)
            self.assertEqual(parsed.title, 'isolated.pdf')

            # Hard timeout must terminate a stalled worker and allow recovery on the next call.
            pdf_parser.shutdown_pdf_worker()
            sleep_worker_code = (
                'import json, os, socket, time; '
                's = socket.socket(); s.connect(("127.0.0.1", int(__import__("sys").argv[1]))); '
                's.sendall((json.dumps({"auth": os.environ["OMNICLIP_PDF_WORKER_TOKEN"]}) + "\\n").encode()); '
                's.recv(4096); time.sleep(5)'
            )
            with patch(
                'omniclip_rag.extensions.parsers.pdf._pdf_worker_command',
                side_effect=lambda port: [sys.executable, '-c', sleep_worker_code, str(port)],
            ):
                with self.assertRaises(TimeoutError):
                    pdf_parser.inspect_pdf_file(sample_pdf, isolated=True, timeout=0.3)

            # Next normal call uses a freshly spawned worker and succeeds.
            recovered = pdf_parser.inspect_pdf_file(sample_pdf, isolated=True, timeout=15.0)
            self.assertEqual(recovered['page_count'], 1)

            if os.name == 'nt':
                pdf_parser.shutdown_pdf_worker()
                with patch('omniclip_rag.extensions.parsers.pdf._assign_pdf_worker_job', return_value=None):
                    with self.assertRaisesRegex(RuntimeError, 'JobObject memory limit'):
                        pdf_parser.inspect_pdf_file(sample_pdf, isolated=True, timeout=5.0)

                pdf_parser.shutdown_pdf_worker()
                oom_worker_code = (
                    'import json, os, socket; '
                    's = socket.socket(); s.connect(("127.0.0.1", int(__import__("sys").argv[1]))); '
                    's.sendall((json.dumps({"auth": os.environ["OMNICLIP_PDF_WORKER_TOKEN"]}) + "\\n").encode()); '
                    's.recv(4096); buf = bytearray(256 * 1024 * 1024); s.sendall(b"{\\"ok\\": true}\\n")'
                )
                with patch(
                    'omniclip_rag.extensions.parsers.pdf._pdf_worker_command',
                    side_effect=lambda port: [sys.executable, '-c', oom_worker_code, str(port)],
                ):
                    with self.assertRaises((RuntimeError, TimeoutError)):
                        pdf_parser.inspect_pdf_file(sample_pdf, isolated=True, timeout=5.0, max_memory_mb=96)
        finally:
            pdf_parser.shutdown_pdf_worker()

    def test_tika_connected_peer_verification_before_upload(self) -> None:
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import threading as _threading

        received_requests: list[tuple[str, bytes]] = []

        class _Handler(BaseHTTPRequestHandler):
            def do_PUT(self):
                length = int(self.headers.get('Content-Length', '0') or 0)
                body = self.rfile.read(length)
                received_requests.append((self.path, body))
                self.send_response(200)
                self.send_header('Content-Type', 'text/plain; charset=utf-8')
                self.end_headers()
                self.wfile.write(b'verified tika content')

            def log_message(self, format, *args):
                del format, args

        server = HTTPServer(('127.0.0.1', 0), _Handler)
        thread = _threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        doc = TEST_ROOT / 'peer_check.txt'
        doc.write_text('confidential payload', encoding='utf-8')
        try:
            port = int(server.server_port)
            parsed = tika_runtime.parse_file_with_tika(
                doc,
                port=port,
                timeout=5.0,
                expected_pid=os.getpid(),
            )
            self.assertEqual(parsed.content, 'verified tika content')
            self.assertEqual(len(received_requests), 1)

            if os.name == 'nt':
                received_requests.clear()
                with self.assertRaises(tika_runtime.TikaParseError) as ctx:
                    tika_runtime.parse_file_with_tika(
                        doc,
                        port=port,
                        timeout=5.0,
                        expected_pid=os.getpid() + 99999,
                    )
                self.assertEqual(ctx.exception.code, 'tika_unverified_endpoint')
                self.assertEqual(received_requests, [])
        finally:
            server.shutdown()
            server.server_close()

    def test_recover_interrupted_rollbacks_on_startup(self) -> None:
        runtime_dir = TEST_ROOT / 'runtime_crash_recovery'
        components_root = runtime_components_root(runtime_dir)
        rollback_dir = components_root / '.semantic-core.rollback.9999'
        rollback_dir.mkdir(parents=True, exist_ok=True)
        (rollback_dir / 'recovered.txt').write_text('safe-backup', encoding='utf-8')

        applied = apply_pending_runtime_updates(runtime_dir)
        self.assertIn('semantic-core', applied)
        live_dir = components_root / 'semantic-core'
        self.assertTrue((live_dir / 'recovered.txt').exists())
        self.assertEqual((live_dir / 'recovered.txt').read_text(encoding='utf-8'), 'safe-backup')
        self.assertFalse(rollback_dir.exists())

        # When live_dir already exists alongside a stale rollback dir, clean up the stale backup.
        stale_rollback = components_root / '.semantic-core.rollback.8888'
        stale_rollback.mkdir(parents=True, exist_ok=True)
        (stale_rollback / 'old.txt').write_text('stale', encoding='utf-8')
        apply_pending_runtime_updates(runtime_dir)
        self.assertTrue((live_dir / 'recovered.txt').exists())
        self.assertFalse(stale_rollback.exists())

    def test_recover_interrupted_rollbacks_legacy_custom_and_versioned_layouts(self) -> None:
        # 1. Legacy single-level component directory directly under runtime_dir.
        legacy_runtime = TEST_ROOT / 'runtime_legacy_recovery'
        legacy_runtime.mkdir(parents=True, exist_ok=True)
        runtime_component_registry_path(legacy_runtime).write_text(
            json.dumps({'semantic-core': {'path': 'legacy_semantic'}}, ensure_ascii=True),
            encoding='utf-8',
        )
        legacy_rollback = legacy_runtime / '.legacy_semantic.rollback.7777'
        legacy_rollback.mkdir(parents=True, exist_ok=True)
        (legacy_rollback / 'recovered.txt').write_text('legacy-backup', encoding='utf-8')

        applied_legacy = apply_pending_runtime_updates(legacy_runtime)
        self.assertIn('semantic-core', applied_legacy)
        legacy_live = legacy_runtime / 'legacy_semantic'
        self.assertTrue((legacy_live / 'recovered.txt').exists())
        self.assertEqual((legacy_live / 'recovered.txt').read_text(encoding='utf-8'), 'legacy-backup')
        self.assertFalse(legacy_rollback.exists())
        self.assertEqual(runtime_component_live_roots(legacy_runtime, 'semantic-core'), (legacy_live.resolve(),))

        # Stale rollback backup beside a non-components legacy directory is removed when live exists.
        stale_legacy_rollback = legacy_runtime / '.legacy_semantic.rollback.7778'
        stale_legacy_rollback.mkdir(parents=True, exist_ok=True)
        (stale_legacy_rollback / 'stale.txt').write_text('stale-legacy', encoding='utf-8')
        apply_pending_runtime_updates(legacy_runtime)
        self.assertTrue((legacy_live / 'recovered.txt').exists())
        self.assertFalse(stale_legacy_rollback.exists())

        # 2. Nested custom component directory with leftover rollback AND a pending update.
        nested_runtime = TEST_ROOT / 'runtime_nested_recovery'
        nested_runtime.mkdir(parents=True, exist_ok=True)
        runtime_component_registry_path(nested_runtime).write_text(
            json.dumps({'vector-store': {'path': 'custom/v1/vec'}}, ensure_ascii=True),
            encoding='utf-8',
        )
        nested_rollback = nested_runtime / 'custom' / 'v1' / '.vec.rollback.6666'
        nested_rollback.mkdir(parents=True, exist_ok=True)
        (nested_rollback / 'old.txt').write_text('old-vec', encoding='utf-8')

        payload_dir = runtime_pending_component_payload_dir(nested_runtime, 'vector-store')
        payload_dir.mkdir(parents=True, exist_ok=True)
        (payload_dir / 'new.txt').write_text('new-vec', encoding='utf-8')
        manifest_path = runtime_pending_component_manifest_path(nested_runtime, 'vector-store')
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps({'component': 'vector-store', 'payload_dir': str(payload_dir), 'cleanup_patterns': []}),
            encoding='utf-8',
        )

        applied_nested = apply_pending_runtime_updates(nested_runtime)
        self.assertIn('vector-store', applied_nested)
        nested_live = nested_runtime / 'custom' / 'v1' / 'vec'
        self.assertTrue((nested_live / 'new.txt').exists())
        self.assertEqual((nested_live / 'new.txt').read_text(encoding='utf-8'), 'new-vec')
        self.assertFalse(nested_rollback.exists())
        self.assertFalse(any(p.name.startswith('.') and '.rollback.' in p.name for p in (nested_runtime / 'custom' / 'v1').iterdir()))
        self.assertEqual(runtime_component_live_roots(nested_runtime, 'vector-store'), (nested_live.resolve(),))

        # 3. Versioned legacy component directory inside components/.
        versioned_runtime = TEST_ROOT / 'runtime_versioned_recovery'
        versioned_components = runtime_components_root(versioned_runtime)
        versioned_components.mkdir(parents=True, exist_ok=True)
        runtime_component_registry_path(versioned_runtime).write_text(
            json.dumps({'semantic-core': {'path': 'components/semantic-core-20260101'}}, ensure_ascii=True),
            encoding='utf-8',
        )
        versioned_rollback = versioned_components / '.semantic-core-20260101.rollback.5555'
        versioned_rollback.mkdir(parents=True, exist_ok=True)
        (versioned_rollback / 'versioned.txt').write_text('v20260101', encoding='utf-8')

        applied_versioned = apply_pending_runtime_updates(versioned_runtime)
        self.assertIn('semantic-core', applied_versioned)
        versioned_live = versioned_components / 'semantic-core-20260101'
        self.assertTrue((versioned_live / 'versioned.txt').exists())
        self.assertEqual((versioned_live / 'versioned.txt').read_text(encoding='utf-8'), 'v20260101')
        self.assertFalse(versioned_rollback.exists())
        self.assertEqual(runtime_component_live_roots(versioned_runtime, 'semantic-core'), (versioned_live.resolve(),))

    def test_runtime_update_cross_process_lock_serializes_concurrent_updaters(self) -> None:
        import time as _time

        runtime_dir = TEST_ROOT / 'runtime_concurrent_lock'
        components_root = runtime_components_root(runtime_dir)
        components_root.mkdir(parents=True, exist_ok=True)
        payload_dir = runtime_pending_component_payload_dir(runtime_dir, 'semantic-core')
        payload_dir.mkdir(parents=True, exist_ok=True)
        (payload_dir / 'updated.txt').write_text('from-updater', encoding='utf-8')
        manifest_path = runtime_pending_component_manifest_path(runtime_dir, 'semantic-core')
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps({'component': 'semantic-core', 'payload_dir': str(payload_dir), 'cleanup_patterns': []}),
            encoding='utf-8',
        )

        marker = TEST_ROOT / 'lock_held.flag'
        holder_code = (
            'import pathlib, sys, time\n'
            'from omniclip_rag.runtime_layout import _runtime_update_lock\n'
            'rt = pathlib.Path(sys.argv[1])\n'
            'mk = pathlib.Path(sys.argv[2])\n'
            'with _runtime_update_lock(rt, timeout=5.0):\n'
            '    mk.write_text("held", encoding="utf-8")\n'
            '    time.sleep(0.7)\n'
        )
        proc = subprocess.Popen(
            [sys.executable, '-c', holder_code, str(runtime_dir), str(marker)],
            cwd=str(ROOT),
        )
        try:
            deadline = _time.monotonic() + 5.0
            while not marker.exists():
                if _time.monotonic() >= deadline:
                    self.fail('Lock holder subprocess did not acquire runtime update lock in time')
                _time.sleep(0.02)

            with self.assertRaises(TimeoutError):
                apply_pending_runtime_updates(runtime_dir, lock_timeout=0.15)

            applied = apply_pending_runtime_updates(runtime_dir, lock_timeout=5.0)
            self.assertIn('semantic-core', applied)
            self.assertEqual((components_root / 'semantic-core' / 'updated.txt').read_text(encoding='utf-8'), 'from-updater')
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=5)

    def test_pypdf_minimum_version_constraint_blocks_vulnerable_7_1_1(self) -> None:
        import tomllib
        from omniclip_rag.extensions import service as ext_service

        pyproject_data = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
        deps = list(pyproject_data['project']['dependencies'])
        self.assertIn('pypdf>=7.2.0,<8.0.0', deps)
        requirements_lines = [line.strip() for line in (ROOT / 'requirements.txt').read_text(encoding='utf-8').splitlines() if line.strip()]
        self.assertIn('pypdf>=7.2.0,<8.0.0', requirements_lines)
        self.assertEqual(ext_service.EXTENSION_SUPPORTED_PYPDF_RANGE, '>=7.2.0,<8.0.0')

    def test_download_worker_job_object_isolation_prevents_pid_reuse_miskill(self) -> None:
        if os.name != 'nt':
            self.skipTest('Windows JobObject isolation is Windows-only')
        from types import SimpleNamespace
        from omniclip_rag.ui_next_qt import config_workspace as cw

        sleep_cmd = [sys.executable, '-c', 'import time; time.sleep(30)']
        owned_proc = subprocess.Popen(sleep_cmd)
        unrelated_proc = subprocess.Popen(sleep_cmd)
        job_handle = None
        try:
            job_handle = cw._assign_download_worker_job(owned_proc)
            self.assertIsNotNone(job_handle)
            self.assertTrue(cw._is_windows_pid_alive(owned_proc.pid, job_handle=job_handle))
            self.assertFalse(cw._is_windows_pid_alive(unrelated_proc.pid, job_handle=job_handle))

            paths = ensure_data_paths(str(TEST_ROOT / 'dl_job_data'), str(TEST_ROOT))
            cfg = AppConfig(vault_path='', data_root=str(paths.global_root))
            state = cw._DownloadTaskState(
                label_key='bootstrap_button',
                kind='vector',
                repo_id='dummy/repo',
                config=cfg,
                paths=paths,
                target_dir=TEST_ROOT / 'dl_target',
                hf_home_dir=TEST_ROOT / 'dl_hf',
                repo_cache_dir=TEST_ROOT / 'dl_cache',
                requested_source='official',
                active_source='official',
                log_path=TEST_ROOT / 'dl.log',
                pid_path=TEST_ROOT / 'dl.pid',
                result_path=TEST_ROOT / 'dl.result.json',
                terminal_title='test',
                start_message='start',
                local_files_only=False,
                on_success=lambda _p: None,
                on_failure=lambda *_a: None,
                success_payload_builder=lambda: {},
                launcher_process=owned_proc,
                # Deliberately point worker_pid at an unrelated process to simulate PID reuse.
                worker_pid=unrelated_proc.pid,
                worker_job_handle=job_handle,
            )
            dummy_ws = SimpleNamespace(
                _download_task_state=state,
                _read_download_worker_pid=lambda st: cw.ConfigWorkspace._read_download_worker_pid(None, st),
            )
            self.assertFalse(cw.ConfigWorkspace._is_download_worker_alive(dummy_ws, unrelated_proc.pid))

            cw.ConfigWorkspace._terminate_download_worker(dummy_ws, state)
            self.assertIsNone(state.worker_job_handle)
            job_handle = None
            owned_proc.wait(timeout=5)
            self.assertIsNone(unrelated_proc.poll())

            # Without a JobObject or owned launcher handle, bare worker_pid must never be killed.
            unverified_state = cw._DownloadTaskState(
                label_key='bootstrap_button',
                kind='vector',
                repo_id='dummy/repo',
                config=cfg,
                paths=paths,
                target_dir=TEST_ROOT / 'dl_target',
                hf_home_dir=TEST_ROOT / 'dl_hf',
                repo_cache_dir=TEST_ROOT / 'dl_cache',
                requested_source='official',
                active_source='official',
                log_path=TEST_ROOT / 'dl2.log',
                pid_path=TEST_ROOT / 'dl2.pid',
                result_path=TEST_ROOT / 'dl2.result.json',
                terminal_title='test',
                start_message='start',
                local_files_only=False,
                on_success=lambda _p: None,
                on_failure=lambda *_a: None,
                success_payload_builder=lambda: {},
                launcher_process=None,
                worker_pid=unrelated_proc.pid,
                worker_job_handle=None,
            )
            stopped_unverified = cw.ConfigWorkspace._terminate_download_worker(dummy_ws, unverified_state)
            self.assertFalse(stopped_unverified)
            self.assertIsNone(unrelated_proc.poll())
        finally:
            if job_handle:
                cw._close_download_worker_job(job_handle)
            for proc in (owned_proc, unrelated_proc):
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except Exception:
                        proc.kill()

    def test_runtime_clear_shares_cross_process_lock_and_reenters_safely(self) -> None:
        import time as _time
        from types import SimpleNamespace
        from PySide6 import QtWidgets
        from omniclip_rag import runtime_layout as rl
        from omniclip_rag.ui_next_qt import config_workspace as cw

        # 1. Same-thread re-entrancy must not deadlock when registry clear runs inside the lock.
        reenter_runtime = TEST_ROOT / 'runtime_reenter_lock'
        reenter_comp = runtime_components_root(reenter_runtime) / 'semantic-core'
        reenter_comp.mkdir(parents=True, exist_ok=True)
        runtime_component_registry_path(reenter_runtime).write_text(
            json.dumps({'semantic-core': {'path': 'components/semantic-core'}}, ensure_ascii=True),
            encoding='utf-8',
        )
        with rl.runtime_update_lock(reenter_runtime, timeout=2.0):
            removed = clear_runtime_component_registry(reenter_runtime, 'semantic-core', lock_timeout=0.5)
        self.assertEqual(removed, [reenter_comp.resolve()])

        # 2. UI runtime cleanup must block when another process holds runtime_update_lock,
        # and cleanly clear both registry and directories once released.
        ui_runtime = TEST_ROOT / 'runtime_ui_clear_lock'
        ui_comp = runtime_components_root(ui_runtime) / 'semantic-core'
        ui_comp.mkdir(parents=True, exist_ok=True)
        (ui_comp / 'keep.txt').write_text('live', encoding='utf-8')
        pending_dir = ui_runtime / '.pending' / 'semantic-core'
        pending_dir.mkdir(parents=True, exist_ok=True)
        (pending_dir / 'manifest.json').write_text('{}', encoding='utf-8')
        registry_path = runtime_component_registry_path(ui_runtime)
        registry_path.write_text(
            json.dumps({'semantic-core': {'path': 'components/semantic-core'}}, ensure_ascii=True),
            encoding='utf-8',
        )

        marker = TEST_ROOT / 'ui_clear_lock_held.flag'
        release_flag = TEST_ROOT / 'ui_clear_lock_release.flag'
        holder_code = (
            'import pathlib, sys, time\n'
            'from omniclip_rag.runtime_layout import runtime_update_lock\n'
            'rt, mk, rel = map(pathlib.Path, sys.argv[1:4])\n'
            'with runtime_update_lock(rt, timeout=5.0):\n'
            '    mk.write_text("held", encoding="utf-8")\n'
            '    deadline = time.monotonic() + 10.0\n'
            '    while not rel.exists() and time.monotonic() < deadline:\n'
            '        time.sleep(0.02)\n'
        )
        proc = subprocess.Popen(
            [sys.executable, '-c', holder_code, str(ui_runtime), str(marker), str(release_flag)],
            cwd=str(ROOT),
        )
        warnings_shown: list[str] = []
        refreshed: list[bool] = []
        dummy_ws = SimpleNamespace(
            _runtime_component_display=lambda cid: (cid, ''),
            _current_runtime_repair_context=lambda force_refresh=True: {'runtime_dir': str(ui_runtime), 'gpu_present': False},
            _runtime_component_state=lambda cid, force_refresh=False, context=None: {'installed_count': 1},
            _ask_yes_no_cancel=lambda _t, _b: QtWidgets.QMessageBox.StandardButton.Yes,
            _tr=lambda key, **_kw: key,
            _refresh_runtime_management_ui=lambda force_refresh=True: refreshed.append(True),
            _refresh_device_options=lambda _acc: None,
            statusMessageChanged=SimpleNamespace(emit=lambda _msg: None),
            _append_log=lambda _msg: None,
        )
        real_lock = rl.runtime_update_lock
        try:
            deadline = _time.monotonic() + 5.0
            while not marker.exists():
                if _time.monotonic() >= deadline:
                    self.fail('Lock holder subprocess did not acquire runtime_update_lock in time')
                _time.sleep(0.02)

            with patch.object(rl, 'runtime_update_lock', side_effect=lambda rt, timeout=15.0: real_lock(rt, timeout=0.15)), \
                 patch('PySide6.QtWidgets.QMessageBox.warning', side_effect=lambda *_a: warnings_shown.append('warn')), \
                 patch.object(cw, 'detect_acceleration', return_value={}):
                cw.ConfigWorkspace._clear_runtime_component(dummy_ws, 'semantic-core')
                cw.ConfigWorkspace._clear_runtime_component(dummy_ws, 'all')

            self.assertEqual(len(warnings_shown), 2)
            self.assertTrue((ui_comp / 'keep.txt').exists())
            self.assertTrue(registry_path.exists())
            self.assertTrue(pending_dir.exists())

            release_flag.write_text('go', encoding='utf-8')
            proc.wait(timeout=5)

            with patch.object(cw, 'detect_acceleration', return_value={}):
                cw.ConfigWorkspace._clear_runtime_component(dummy_ws, 'semantic-core')

            self.assertFalse(ui_comp.exists())
            self.assertFalse(registry_path.exists())
            self.assertFalse(pending_dir.exists())
            self.assertTrue(refreshed)
        finally:
            release_flag.write_text('go', encoding='utf-8')
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=5)

    def test_download_worker_stop_confirmation_blocks_concurrent_restart(self) -> None:
        if os.name != 'nt':
            self.skipTest('Windows JobObject accounting test is Windows-only')
        import time as _time
        from types import SimpleNamespace
        from omniclip_rag.ui_next_qt import config_workspace as cw

        # 1. Parent + child process tree spawned suspended into JobObject:
        # termination waits until ActiveProcesses == 0 across the whole tree (including venv shims).
        child_pid_file = TEST_ROOT / 'job_child.pid'
        parent_code = (
            'import pathlib, subprocess, sys, time\n'
            'child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])\n'
            'pathlib.Path(sys.argv[1]).write_text(str(child.pid), encoding="utf-8")\n'
            'time.sleep(30)\n'
        )
        parent_proc = cw._spawn_download_process_in_job(
            [sys.executable, '-c', parent_code, str(child_pid_file)],
            cwd=str(ROOT),
        )
        unrelated_proc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
        job_handle = parent_proc.job_handle
        child_pid = 0
        try:
            self.assertTrue(bool(job_handle))
            deadline = _time.monotonic() + 5.0
            while not child_pid_file.exists():
                if _time.monotonic() >= deadline:
                    self.fail('Parent process did not spawn child process in time')
                _time.sleep(0.02)
            child_pid = int(child_pid_file.read_text(encoding='utf-8').strip())
            self.assertTrue(cw._is_windows_pid_alive(child_pid, job_handle=job_handle))

            paths = ensure_data_paths(str(TEST_ROOT / 'dl_stop_data'), str(TEST_ROOT))
            cfg = AppConfig(vault_path='', data_root=str(paths.global_root))
            state = cw._DownloadTaskState(
                label_key='bootstrap_button',
                kind='vector',
                repo_id='dummy/repo',
                config=cfg,
                paths=paths,
                target_dir=TEST_ROOT / 'dl_stop_target',
                hf_home_dir=TEST_ROOT / 'dl_stop_hf',
                repo_cache_dir=TEST_ROOT / 'dl_stop_cache',
                requested_source='mirror',
                active_source='mirror',
                log_path=TEST_ROOT / 'dl_stop.log',
                pid_path=TEST_ROOT / 'dl_stop.pid',
                result_path=TEST_ROOT / 'dl_stop.result.json',
                terminal_title='test',
                start_message='start',
                local_files_only=False,
                on_success=lambda _p: None,
                on_failure=lambda *_a: None,
                success_payload_builder=lambda: {},
                launcher_process=parent_proc,
                worker_pid=child_pid,
                worker_job_handle=job_handle,
            )
            dummy_ws = SimpleNamespace(
                _read_download_worker_pid=lambda st: cw.ConfigWorkspace._read_download_worker_pid(None, st),
            )
            stopped = cw.ConfigWorkspace._terminate_download_worker(dummy_ws, state)
            job_handle = None
            self.assertTrue(stopped)
            self.assertIsNotNone(parent_proc.poll())
            self.assertFalse(cw._is_windows_pid_alive(child_pid))

            # 2. If old worker cannot be confirmed stopped, source switch must fail and NOT launch a second worker.
            failed_messages: list[str] = []
            launched: list[bool] = []
            unconfirmed_state = cw._DownloadTaskState(
                label_key='bootstrap_button',
                kind='vector',
                repo_id='dummy/repo',
                config=cfg,
                paths=paths,
                target_dir=TEST_ROOT / 'dl_stop_target',
                hf_home_dir=TEST_ROOT / 'dl_stop_hf',
                repo_cache_dir=TEST_ROOT / 'dl_stop_cache',
                requested_source='mirror',
                active_source='mirror',
                log_path=TEST_ROOT / 'dl_stop2.log',
                pid_path=TEST_ROOT / 'dl_stop2.pid',
                result_path=TEST_ROOT / 'dl_stop2.result.json',
                terminal_title='test',
                start_message='start',
                local_files_only=False,
                on_success=lambda _p: None,
                on_failure=lambda *_a: None,
                success_payload_builder=lambda: {},
                launcher_process=None,
                worker_pid=unrelated_proc.pid,
                worker_job_handle=None,
            )
            restart_ws = SimpleNamespace(
                _append_download_log_entries=lambda *_a, **_kw: None,
                _tr=lambda key, **_kw: key,
                statusMessageChanged=SimpleNamespace(emit=lambda _m: None),
                _read_download_worker_pid=lambda st: cw.ConfigWorkspace._read_download_worker_pid(None, st),
                _terminate_download_worker=lambda st: cw.ConfigWorkspace._terminate_download_worker(dummy_ws, st),
                _launch_download_worker_for_state=lambda _st: launched.append(True) or True,
                _fail_download_task=lambda _st, msg: failed_messages.append(msg),
            )
            cw.ConfigWorkspace._restart_download_via_official(restart_ws, unconfirmed_state)
            self.assertEqual(launched, [])
            self.assertEqual(len(failed_messages), 1)
            self.assertIsNone(unrelated_proc.poll())
        finally:
            if job_handle:
                cw._close_download_worker_job(job_handle)
            for proc in (parent_proc, unrelated_proc):
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except Exception:
                        proc.kill()

    def test_download_target_lock_blocks_manual_retry_and_concurrent_worker(self) -> None:
        import time as _time
        from types import SimpleNamespace
        from omniclip_rag.app_entry import desktop as desktop_entry
        from omniclip_rag.ui_next_qt import config_workspace as cw

        target_dir = TEST_ROOT / 'dl_mutex_target' / 'BAAI--bge-m3'
        hf_home = TEST_ROOT / 'dl_mutex_target' / '_hf_home'
        log_path = TEST_ROOT / 'dl_mutex.log'
        pid_path = TEST_ROOT / 'dl_mutex.pid'
        result_path = TEST_ROOT / 'dl_mutex.result.json'
        marker = TEST_ROOT / 'dl_mutex_held.flag'
        release_flag = TEST_ROOT / 'dl_mutex_release.flag'
        holder_code = (
            'import pathlib, sys, time\n'
            'from omniclip_rag.app_entry.desktop import acquire_download_target_lock, release_download_target_lock\n'
            'target, mk, rel = map(pathlib.Path, sys.argv[1:4])\n'
            'fd = acquire_download_target_lock(target)\n'
            'assert fd is not None\n'
            'try:\n'
            '    mk.write_text("held", encoding="utf-8")\n'
            '    deadline = time.monotonic() + 10.0\n'
            '    while not rel.exists() and time.monotonic() < deadline:\n'
            '        time.sleep(0.02)\n'
            'finally:\n'
            '    release_download_target_lock(fd)\n'
        )
        proc = subprocess.Popen(
            [sys.executable, '-c', holder_code, str(target_dir), str(marker), str(release_flag)],
            cwd=str(ROOT),
        )
        try:
            deadline = _time.monotonic() + 5.0
            while not marker.exists():
                if _time.monotonic() >= deadline:
                    self.fail('Download lock holder subprocess did not acquire target lock in time')
                _time.sleep(0.02)

            self.assertTrue(desktop_entry.is_download_target_locked(target_dir))

            # 1. UI manual retry must be blocked while target lock is held by a live worker.
            info_dialogs: list[str] = []
            dummy_ws = SimpleNamespace(
                _busy=False,
                _watch_active=False,
                _tr=lambda key, **_kw: key,
            )
            paths = ensure_data_paths(str(TEST_ROOT / 'dl_mutex_data'), str(TEST_ROOT))
            cfg = AppConfig(vault_path='', data_root=str(paths.global_root))
            with patch('PySide6.QtWidgets.QMessageBox.information', side_effect=lambda *_a: info_dialogs.append('busy')), \
                 patch.object(cw, 'save_config', side_effect=AssertionError('must not proceed while target locked')):
                cw.ConfigWorkspace._start_download_task(
                    dummy_ws,
                    label_key='bootstrap_button',
                    config=cfg,
                    paths=paths,
                    download_kind='vector',
                    repo_id='BAAI/bge-m3',
                    target_dir=target_dir,
                    hf_home_dir=hf_home,
                    download_source='official',
                    on_success=lambda _p: None,
                    on_failure=lambda *_a: None,
                    log_path=log_path,
                    terminal_title='test',
                    start_message='start',
                    success_payload_builder=lambda: {},
                )
            self.assertEqual(info_dialogs, ['busy'])

            # 2. Worker-side lock must also refuse concurrent execution directly.
            with patch('omniclip_rag.vector_index.download_hf_repo_snapshot', side_effect=AssertionError('must not download while locked')):
                exit_code = desktop_entry.run_download_worker(
                    download_kind='vector',
                    repo_id='BAAI/bge-m3',
                    target_dir=str(target_dir),
                    hf_home=str(hf_home),
                    download_source='official',
                    log_path=str(log_path),
                    pid_path=str(pid_path),
                    result_path=str(result_path),
                    local_files_only=False,
                )
            self.assertEqual(exit_code, 1)
            payload = json.loads(result_path.read_text(encoding='utf-8'))
            self.assertFalse(payload['ok'])
            self.assertIn('already active', str(payload['error']))

            # 3. Once the old worker exits, the OS releases the lock and retry can proceed.
            release_flag.write_text('go', encoding='utf-8')
            proc.wait(timeout=5)
            self.assertFalse(desktop_entry.is_download_target_locked(target_dir))
            fd = desktop_entry.acquire_download_target_lock(target_dir)
            self.assertIsNotNone(fd)
            desktop_entry.release_download_target_lock(fd)
        finally:
            release_flag.write_text('go', encoding='utf-8')
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=5)



if __name__ == '__main__':
    unittest.main()
