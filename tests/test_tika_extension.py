import os
import shutil
import time
import threading
import unittest
import json
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import omniclip_rag  # noqa: F401

from omniclip_rag.extensions import service as extension_service
from omniclip_rag.config import AppConfig, ensure_data_paths
from omniclip_rag.errors import BuildCancelledError
from omniclip_rag.extensions.build_state import read_extension_build_state
from omniclip_rag.extensions.models import ExtensionDirectoryState, ExtensionIndexState, ExtensionSourceDirectory, TikaRuntimeStatus
from omniclip_rag.extensions.normalizers.tika_output import normalize_tika_content, normalize_tika_xhtml
from omniclip_rag.extensions.registry import ExtensionRegistry, ExtensionRegistryState
from omniclip_rag.extensions.runtimes import TikaParsedContent, parse_file_with_tika
from omniclip_rag.extensions.service import TikaExtensionService
from omniclip_rag.service import OmniClipService
from omniclip_rag.extensions.watch import ExtensionWatchService
from omniclip_rag.extensions.paths import build_extension_data_paths
from omniclip_rag.models import ChunkRecord, ParsedFile
from omniclip_rag.storage import MetadataStore

ROOT = Path(__file__).resolve().parents[1]
TEST_ROOT = ROOT / '.tmp' / 'test_tika_extension'


class _FakeTikaRuntimeManager:
    def __init__(self, port: int = 9998) -> None:
        self.port = port
        self.ensure_started_calls = 0

    def ensure_started(self, _paths):
        self.ensure_started_calls += 1
        return TikaRuntimeStatus(installed=True, java_available=True, jar_available=True, running=True, healthy=True, version='3.2.3', port=self.port)

    def status(self, _paths):
        return TikaRuntimeStatus(installed=True, java_available=True, jar_available=True, running=True, healthy=True, version='3.2.3', port=self.port)


class _FakeScanService:
    def __init__(self) -> None:
        self.scan_calls = 0

    def scan_once(self, **_kwargs):
        self.scan_calls += 1

    def close(self):
        return None


class _FakeProgressVectorIndex:
    def __init__(self) -> None:
        self.rebuild_doc_counts: list[int] = []
        self.upsert_doc_counts: list[int] = []
        self.deleted_batches: list[list[str]] = []
        self.stored_chunk_ids: set[str] = set()

    def rebuild(self, documents, *, total=None, on_progress=None, pause_event=None, cancel_event=None, progress_offset=0, reset_index=True):
        del total, pause_event, progress_offset, reset_index
        docs = list(documents)
        self.rebuild_doc_counts.append(len(docs))
        self.stored_chunk_ids = {str(doc.get('chunk_id') or '') for doc in docs if str(doc.get('chunk_id') or '')}
        if cancel_event is not None and cancel_event.is_set():
            raise BuildCancelledError('cancelled')
        if on_progress is not None and docs:
            on_progress({'current': len(docs), 'total': len(docs), 'written_count': len(docs), 'eta_seconds': 0})

    def upsert(self, documents, *, on_progress=None, pause_event=None, cancel_event=None):
        del pause_event
        docs = list(documents)
        self.upsert_doc_counts.append(len(docs))
        self.stored_chunk_ids.update(str(doc.get('chunk_id') or '') for doc in docs if str(doc.get('chunk_id') or ''))
        if not docs:
            return
        halfway = max(len(docs) // 2, 1)
        if on_progress is not None:
            on_progress({'current': halfway, 'total': len(docs), 'written_count': halfway, 'eta_seconds': 2})
        if cancel_event is not None and cancel_event.is_set():
            raise BuildCancelledError('cancelled')
        if on_progress is not None:
            on_progress({'current': len(docs), 'total': len(docs), 'written_count': len(docs), 'eta_seconds': 0})

    def delete(self, chunk_ids):
        batch = list(chunk_ids)
        self.deleted_batches.append(batch)
        self.stored_chunk_ids.difference_update(batch)

    def existing_chunk_ids(self, chunk_ids):
        return {str(cid) for cid in chunk_ids if str(cid) in self.stored_chunk_ids}

    def search(self, query_text, limit):
        del query_text, limit
        return []

    def warmup(self):
        return {}

    def status(self):
        return {'table_ready': True}

    def reset(self):
        return None


class _FakeCancellingVectorIndex(_FakeProgressVectorIndex):
    def upsert(self, documents, *, on_progress=None, pause_event=None, cancel_event=None):
        del pause_event, cancel_event
        docs = list(documents)
        self.upsert_doc_counts.append(len(docs))
        if docs and on_progress is not None:
            halfway = max(len(docs) // 2, 1)
            on_progress({'current': halfway, 'total': len(docs), 'written_count': halfway, 'eta_seconds': 2})
        raise BuildCancelledError('cancelled')


class TikaExtensionTests(unittest.TestCase):
    def setUp(self) -> None:
        if TEST_ROOT.exists():
            shutil.rmtree(TEST_ROOT, ignore_errors=True)

    def tearDown(self) -> None:
        if TEST_ROOT.exists():
            shutil.rmtree(TEST_ROOT, ignore_errors=True)

    def test_normalize_tika_xhtml_extracts_semantic_paragraphs(self) -> None:
        xhtml = '<html xmlns="http://www.w3.org/1999/xhtml"><body><div><h1>Guide</h1><p>First paragraph.</p><p>Second paragraph.</p></div><div>Loose block text.</div></body></html>'
        rows = normalize_tika_xhtml(xhtml)
        self.assertEqual([row['text'] for row in rows], ['First paragraph.', 'Second paragraph.', 'Loose block text.'])
        self.assertEqual(rows[0]['anchor'], 'Guide')

    def test_normalize_tika_content_accepts_plain_text(self) -> None:
        rows = normalize_tika_content('First paragraph.\n\nSecond paragraph.', content_type='text/plain')
        self.assertEqual([row['text'] for row in rows], ['First paragraph.', 'Second paragraph.'])

    def test_normalize_tika_content_accepts_rmeta_json(self) -> None:
        payload = [{'X-TIKA:content': 'Doc body line 1.\n\nDoc body line 2.'}]
        rows = normalize_tika_content(json.dumps(payload), content_type='application/json', metadata=payload)
        self.assertEqual([row['text'] for row in rows], ['Doc body line 1.', 'Doc body line 2.'])

    def test_mhtml_selects_root_html_and_excludes_styles_and_attachments(self) -> None:
        from email.message import EmailMessage
        from tempfile import TemporaryDirectory

        archive = EmailMessage()
        archive.make_related()
        archive.set_param('start', '<article>')
        attachment = EmailMessage()
        attachment.set_content('<p>UnrelatedHtml</p>', subtype='html')
        archive.attach(attachment)
        article = EmailMessage()
        article.set_content(
            '<html><head><title>ArchiveTitle</title><style>.poison{x:y}</style></head>'
            '<body><header><h1>ArticleHeading</h1></header><p>UsefulArticle</p>'
            '<script>PoisonScript</script><nav>UnrelatedNav</nav>'
            '<img src="data:image/png;base64,BBBB" />'
            '<pre>.cssExample { color: red; }</pre></body></html>',
            subtype='html',
        )
        article['Content-ID'] = '<article>'
        archive.attach(article)
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'paper.mht'
            path.write_bytes(archive.as_bytes())
            from omniclip_rag.extensions.parsers.tika import parse_tika_file
            with patch('omniclip_rag.extensions.runtimes.tika_runtime._tika_request') as java:
                result = parse_file_with_tika(path)
                java.assert_not_called()
            parsed = parse_tika_file(path.parent, path, result, format_id='mhtml')
        body = '\n'.join(chunk.raw_text for chunk in parsed.chunks)
        for term in ('ArchiveTitle', 'ArticleHeading', 'UsefulArticle', 'cssExample'):
            self.assertIn(term, body)
        for term in ('UnrelatedHtml', 'PoisonScript', 'UnrelatedNav', 'data:image', '.poison'):
            self.assertNotIn(term, body)

    def test_parse_file_with_tika_prefers_plain_text(self) -> None:
        source = TEST_ROOT / 'plain.txt'
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text('hello', encoding='utf-8')

        class _FakeHeaders:
            def get_content_charset(self, default='utf-8'):
                return default

        class _FakeResponse:
            def __init__(self, body: str) -> None:
                self._body = BytesIO(body.encode('utf-8'))
                self.headers = _FakeHeaders()
                self.status = 200

            def read(self, size=-1):
                return self._body.read(size)

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        with patch('omniclip_rag.extensions.runtimes.tika_runtime.urllib.request.urlopen', return_value=_FakeResponse('Primary text body.')):
            result = parse_file_with_tika(source)

        self.assertEqual(result.strategy, 'text_plain')
        self.assertEqual(result.content_type, 'text/plain')
        self.assertIn('Primary text body.', result.content)

    def test_parse_file_with_tika_falls_back_to_rmeta_json(self) -> None:
        source = TEST_ROOT / 'fallback.epub'
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text('hello', encoding='utf-8')

        class _FakeHeaders:
            def get_content_charset(self, default='utf-8'):
                return default

        class _FakeResponse:
            def __init__(self, body: str) -> None:
                self._body = BytesIO(body.encode('utf-8'))
                self.headers = _FakeHeaders()
                self.status = 200

            def read(self, size=-1):
                return self._body.read(size)

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        http_406 = HTTPError(
            url='http://127.0.0.1:9998/tika',
            code=406,
            msg='Not Acceptable',
            hdrs={},
            fp=BytesIO(b'no xhtml here'),
        )
        json_payload = json.dumps([{'X-TIKA:content': 'Recovered from rmeta.'}])
        with patch(
            'omniclip_rag.extensions.runtimes.tika_runtime.urllib.request.urlopen',
            side_effect=[http_406, _FakeResponse(json_payload)],
        ):
            result = parse_file_with_tika(source)

        self.assertEqual(result.strategy, 'rmeta_json')
        self.assertEqual(result.content_type, 'application/json')
        self.assertIsInstance(result.metadata, list)
        self.assertEqual(result.metadata[0]['X-TIKA:content'], 'Recovered from rmeta.')

    def test_tika_full_rebuild_uses_isolated_storage_and_skips_poisoned_files(self) -> None:
        vault = TEST_ROOT / 'vault'
        vault.mkdir(parents=True, exist_ok=True)
        (vault / 'note.md').write_text('# Main\n\nMarkdown should stay isolated.', encoding='utf-8')
        source_root = TEST_ROOT / 'tika_source'
        source_root.mkdir(parents=True, exist_ok=True)
        (source_root / 'guide.html').write_text('<html/>', encoding='utf-8')
        (source_root / 'slides.docx').write_bytes(b'docx')
        (source_root / 'poisoned.html').write_text('<html/>', encoding='utf-8')

        paths = ensure_data_paths(str(TEST_ROOT / 'data'), str(vault))
        config = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), vector_backend='disabled', reranker_enabled=False)
        state = ExtensionRegistryState()
        state.tika_config.enabled = True
        state.tika_config.source_directories = [ExtensionSourceDirectory(path=str(source_root), selected=True, state=ExtensionDirectoryState.ENABLED)]
        for item in state.tika_config.selected_formats:
            item.enabled = item.format_id in {'html', 'docx'}
        ExtensionRegistry().save(paths, state)

        runtime_manager = _FakeTikaRuntimeManager()
        service = TikaExtensionService(config, paths, runtime_manager=runtime_manager)
        try:
            with patch('omniclip_rag.extensions.service.parse_file_with_tika', side_effect=self._fake_tika_parse):
                report = service.full_rebuild()
        finally:
            service.close()

        self.assertEqual(report.indexed_files, 2)
        self.assertEqual(report.skipped_files, 1)
        self.assertEqual(report.expected_skips, 0)
        self.assertEqual(report.failed_files, 1)
        self.assertTrue(any('poisoned.html' in item for item in report.recent_issues))
        self.assertEqual(set(report.enabled_formats), {'html', 'docx'})
        isolated_paths = build_extension_data_paths(paths, 'tika')
        self.assertTrue(isolated_paths.sqlite_file.exists())
        self.assertIn('extensions', str(isolated_paths.sqlite_file))

        main_store = MetadataStore(paths.sqlite_file)
        try:
            self.assertEqual(main_store.stats()['files'], 0)
        finally:
            main_store.close()

        reloaded = ExtensionRegistry().load(paths)
        self.assertEqual(reloaded.snapshot.tika.index_state, ExtensionIndexState.READY)
        self.assertEqual(reloaded.snapshot.tika.indexed_document_count, 2)
        self.assertTrue(reloaded.snapshot.tika.runtime.running)
        self.assertEqual(runtime_manager.ensure_started_calls, 1)

    def test_tika_preflight_emits_file_level_progress(self) -> None:
        vault = TEST_ROOT / 'vault_preflight'
        vault.mkdir(parents=True, exist_ok=True)
        source_root = TEST_ROOT / 'tika_preflight_source'
        source_root.mkdir(parents=True, exist_ok=True)
        (source_root / 'guide.html').write_text('<html/>', encoding='utf-8')
        (source_root / 'slides.docx').write_bytes(b'docx')

        paths = ensure_data_paths(str(TEST_ROOT / 'data_preflight'), str(vault))
        config = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), vector_backend='disabled', reranker_enabled=False)
        state = ExtensionRegistryState()
        state.tika_config.enabled = True
        state.tika_config.source_directories = [
            ExtensionSourceDirectory(path=str(source_root), selected=True, state=ExtensionDirectoryState.ENABLED)
        ]
        for item in state.tika_config.selected_formats:
            item.enabled = item.format_id in {'html', 'docx'}
        ExtensionRegistry().save(paths, state)

        runtime_manager = _FakeTikaRuntimeManager()
        progress_events: list[dict[str, object]] = []
        service = TikaExtensionService(config, paths, runtime_manager=runtime_manager)
        try:
            report = service.preflight(on_progress=progress_events.append)
        finally:
            service.close()

        self.assertEqual(report.total_files, 2)
        self.assertEqual(runtime_manager.ensure_started_calls, 0)
        stage_sequence = [str(item.get('stage_status') or '') for item in progress_events]
        self.assertIn('scan_sources', stage_sequence)
        self.assertIn('inspect_tika', stage_sequence)
        self.assertIn('finalizing', stage_sequence)
        current_paths = {str(item.get('current_path') or '') for item in progress_events if item.get('current_path')}
        self.assertTrue(any(path.endswith('guide.html') for path in current_paths))
        self.assertTrue(any(path.endswith('slides.docx') for path in current_paths))

    def test_tika_scan_once_updates_changed_and_removed_files(self) -> None:
        vault = TEST_ROOT / 'vault_scan'
        vault.mkdir(parents=True, exist_ok=True)
        source_root = TEST_ROOT / 'tika_scan_source'
        source_root.mkdir(parents=True, exist_ok=True)
        html_path = source_root / 'guide.html'
        docx_path = source_root / 'slides.docx'
        html_path.write_text('v1', encoding='utf-8')
        docx_path.write_bytes(b'docx-v1')

        paths = ensure_data_paths(str(TEST_ROOT / 'data_scan'), str(vault))
        config = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), vector_backend='disabled', reranker_enabled=False)
        state = ExtensionRegistryState()
        state.tika_config.enabled = True
        state.tika_config.source_directories = [ExtensionSourceDirectory(path=str(source_root), selected=True, state=ExtensionDirectoryState.ENABLED)]
        for item in state.tika_config.selected_formats:
            item.enabled = item.format_id in {'html', 'docx'}
        ExtensionRegistry().save(paths, state)

        runtime_manager = _FakeTikaRuntimeManager()
        service = TikaExtensionService(config, paths, runtime_manager=runtime_manager)
        try:
            with patch('omniclip_rag.extensions.service.parse_file_with_tika', side_effect=self._fake_tika_parse):
                service.full_rebuild()
            time.sleep(0.02)
            html_path.write_text('v2', encoding='utf-8')
            docx_path.unlink()
            with patch('omniclip_rag.extensions.service.parse_file_with_tika', side_effect=self._fake_tika_parse):
                report = service.scan_once()
            manifest = service.store.fetch_file_manifest()
        finally:
            service.close()

        self.assertEqual(report.deleted_files, 1)
        self.assertEqual(report.indexed_files, 1)
        self.assertIn(str(html_path.resolve()), manifest)
        self.assertNotIn(str(docx_path.resolve()), manifest)

    def test_tika_scan_once_vector_upsert_emits_progress_after_92_percent(self) -> None:
        vault = TEST_ROOT / 'vault_scan_progress'
        vault.mkdir(parents=True, exist_ok=True)
        source_root = TEST_ROOT / 'tika_scan_progress_source'
        source_root.mkdir(parents=True, exist_ok=True)
        html_path = source_root / 'guide.html'
        html_path.write_text('v1', encoding='utf-8')

        paths = ensure_data_paths(str(TEST_ROOT / 'data_scan_progress'), str(vault))
        config = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), vector_backend='disabled', reranker_enabled=False)
        state = ExtensionRegistryState()
        state.tika_config.enabled = True
        state.tika_config.source_directories = [ExtensionSourceDirectory(path=str(source_root), selected=True, state=ExtensionDirectoryState.ENABLED)]
        for item in state.tika_config.selected_formats:
            item.enabled = item.format_id == 'html'
        ExtensionRegistry().save(paths, state)

        runtime_manager = _FakeTikaRuntimeManager()
        fake_vector_index = _FakeProgressVectorIndex()
        service = TikaExtensionService(config, paths, runtime_manager=runtime_manager)
        service._vector_enabled = True
        service.vector_index = fake_vector_index
        try:
            with patch('omniclip_rag.extensions.service.parse_file_with_tika', side_effect=self._fake_tika_parse):
                service.full_rebuild()
            time.sleep(0.02)
            html_path.write_text('v2-updated', encoding='utf-8')
            progress_events: list[dict[str, object]] = []
            with patch('omniclip_rag.extensions.service.parse_file_with_tika', side_effect=self._fake_tika_parse):
                report = service.scan_once(on_progress=progress_events.append)
        finally:
            service.close()

        self.assertFalse(report.cancelled)
        self.assertTrue(fake_vector_index.upsert_doc_counts)
        write_vector_events = [item for item in progress_events if str(item.get('stage_status') or '') == 'write_vector']
        self.assertTrue(write_vector_events)
        self.assertTrue(any(float(item.get('overall_percent') or 0.0) > 92.0 for item in write_vector_events))

    def test_tika_scan_once_cancel_during_vector_upsert_marks_interrupted(self) -> None:
        vault = TEST_ROOT / 'vault_scan_cancel'
        vault.mkdir(parents=True, exist_ok=True)
        source_root = TEST_ROOT / 'tika_scan_cancel_source'
        source_root.mkdir(parents=True, exist_ok=True)
        html_path = source_root / 'guide.html'
        html_path.write_text('v1', encoding='utf-8')

        paths = ensure_data_paths(str(TEST_ROOT / 'data_scan_cancel'), str(vault))
        config = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), vector_backend='disabled', reranker_enabled=False)
        state = ExtensionRegistryState()
        state.tika_config.enabled = True
        state.tika_config.source_directories = [ExtensionSourceDirectory(path=str(source_root), selected=True, state=ExtensionDirectoryState.ENABLED)]
        for item in state.tika_config.selected_formats:
            item.enabled = item.format_id == 'html'
        ExtensionRegistry().save(paths, state)

        runtime_manager = _FakeTikaRuntimeManager()
        fake_vector_index = _FakeCancellingVectorIndex()
        service = TikaExtensionService(config, paths, runtime_manager=runtime_manager)
        service._vector_enabled = True
        service.vector_index = fake_vector_index
        try:
            with patch('omniclip_rag.extensions.service.parse_file_with_tika', side_effect=self._fake_tika_parse):
                service.full_rebuild()
            time.sleep(0.02)
            html_path.write_text('v2-updated', encoding='utf-8')
            progress_events: list[dict[str, object]] = []
            with patch('omniclip_rag.extensions.service.parse_file_with_tika', side_effect=self._fake_tika_parse):
                report = service.scan_once(source_paths=[str(source_root)], on_progress=progress_events.append)
        finally:
            service.close()

        self.assertTrue(report.cancelled)
        self.assertFalse(report.resume_available)
        write_vector_events = [item for item in progress_events if str(item.get('stage_status') or '') == 'write_vector']
        self.assertTrue(write_vector_events)
        reloaded = ExtensionRegistry().load(paths)
        self.assertEqual(reloaded.snapshot.tika.index_state, ExtensionIndexState.INTERRUPTED)
        self.assertFalse(reloaded.snapshot.tika.query_ready)
        build_state = read_extension_build_state(build_extension_data_paths(paths, 'tika'))
        self.assertIsInstance(build_state, dict)
        self.assertEqual(str(build_state.get('phase') or ''), 'write_vector')

        self.assertIn(str(html_path.resolve()), build_state['retry_paths'])
        recovered = TikaExtensionService(config, paths, runtime_manager=runtime_manager)
        recovered._vector_enabled = True
        recovered.vector_index = _FakeProgressVectorIndex()
        try:
            with patch('omniclip_rag.extensions.service.parse_file_with_tika', side_effect=self._fake_tika_parse) as parse:
                retried = recovered.scan_once(source_paths=[str(source_root)])
            parse.assert_called_once()
            self.assertEqual(retried.parsed_files, 1)
            self.assertGreater(retried.reencoded_chunks, 0)
            self.assertIsNone(read_extension_build_state(recovered.extension_paths))
        finally:
            recovered.close()

    def test_tika_full_rebuild_regroups_oversized_text_carrier_and_logs_issue(self) -> None:
        vault = TEST_ROOT / 'vault_oversized_text'
        vault.mkdir(parents=True, exist_ok=True)
        source_root = TEST_ROOT / 'tika_oversized_text_source'
        source_root.mkdir(parents=True, exist_ok=True)
        docx_path = source_root / 'book.docx'
        docx_path.write_bytes(b'docx-oversized')

        paths = ensure_data_paths(str(TEST_ROOT / 'data_oversized_text'), str(vault))
        config = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), vector_backend='disabled', reranker_enabled=False)
        state = ExtensionRegistryState()
        state.tika_config.enabled = True
        state.tika_config.source_directories = [ExtensionSourceDirectory(path=str(source_root), selected=True, state=ExtensionDirectoryState.ENABLED)]
        for item in state.tika_config.selected_formats:
            item.enabled = item.format_id == 'docx'
        ExtensionRegistry().save(paths, state)

        runtime_manager = _FakeTikaRuntimeManager()
        service = TikaExtensionService(config, paths, runtime_manager=runtime_manager)
        oversized = build_oversized_tika_parsed_file(source_root, docx_path, format_id='docx')
        try:
            with patch('omniclip_rag.extensions.service.parse_file_with_tika', return_value=TikaParsedContent(content='', content_type='text/plain', strategy='text_plain', metadata=None)), \
                patch('omniclip_rag.extensions.service._parse_tika_file', return_value=oversized):
                report = service.full_rebuild()
        finally:
            service.close()

        self.assertEqual(report.indexed_files, 1)
        self.assertEqual(report.skipped_files, 0)
        self.assertEqual(report.regrouped_files, 1)
        self.assertTrue(report.issue_log_path)
        self.assertLess(report.indexed_chunks, 5501)
        issue_lines = Path(report.issue_log_path).read_text(encoding='utf-8').splitlines()
        self.assertTrue(issue_lines)
        self.assertIn('regrouped_oversized_text_carrier', issue_lines[0])

    def test_tika_full_rebuild_skips_oversized_structured_file_and_logs_issue(self) -> None:
        vault = TEST_ROOT / 'vault_oversized_structured'
        vault.mkdir(parents=True, exist_ok=True)
        source_root = TEST_ROOT / 'tika_oversized_structured_source'
        source_root.mkdir(parents=True, exist_ok=True)
        xlsx_path = source_root / 'sheet.xlsx'
        xlsx_path.write_text('xlsx', encoding='utf-8')

        paths = ensure_data_paths(str(TEST_ROOT / 'data_oversized_structured'), str(vault))
        config = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), vector_backend='disabled', reranker_enabled=False)
        state = ExtensionRegistryState()
        state.tika_config.enabled = True
        state.tika_config.source_directories = [ExtensionSourceDirectory(path=str(source_root), selected=True, state=ExtensionDirectoryState.ENABLED)]
        for item in state.tika_config.selected_formats:
            item.enabled = item.format_id == 'xlsx'
        ExtensionRegistry().save(paths, state)

        runtime_manager = _FakeTikaRuntimeManager()
        service = TikaExtensionService(config, paths, runtime_manager=runtime_manager)
        oversized = build_oversized_tika_parsed_file(source_root, xlsx_path, format_id='xlsx')
        try:
            with patch('omniclip_rag.extensions.service.parse_file_with_tika', return_value=TikaParsedContent(content='', content_type='text/plain', strategy='text_plain', metadata=None)), \
                patch('omniclip_rag.extensions.service._parse_tika_file', return_value=oversized):
                report = service.full_rebuild()
        finally:
            service.close()

        self.assertEqual(report.indexed_files, 0)
        self.assertEqual(report.skipped_files, 1)
        self.assertEqual(report.expected_skips, 1)
        self.assertEqual(report.oversized_skipped_files, 1)
        self.assertTrue(report.issue_log_path)
        issue_lines = Path(report.issue_log_path).read_text(encoding='utf-8').splitlines()
        self.assertTrue(issue_lines)
        self.assertIn('skipped_oversized_structured', issue_lines[0])

    def test_tika_unknown_format_oversized_defaults_to_structured_skip(self) -> None:
        vault = TEST_ROOT / 'vault_unknown_oversized'
        vault.mkdir(parents=True, exist_ok=True)
        source_root = TEST_ROOT / 'tika_unknown_oversized_source'
        source_root.mkdir(parents=True, exist_ok=True)
        weird_path = source_root / 'archive.weird'
        weird_path.write_text('weird', encoding='utf-8')

        paths = ensure_data_paths(str(TEST_ROOT / 'data_unknown_oversized'), str(vault))
        config = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), vector_backend='disabled', reranker_enabled=False)
        runtime_manager = _FakeTikaRuntimeManager()
        service = TikaExtensionService(config, paths, runtime_manager=runtime_manager)
        build_context = extension_service.ExtensionBuildContext(
            pipeline='tika',
            build_id='tika-unknown-format',
            task_kind=extension_service.ExtensionTaskKind.FULL_REBUILD,
            manifest_signature='manifest',
            parser_schema_version='schema',
            source_roots=(str(source_root.resolve()),),
            enabled_formats=('weird',),
            issue_log=extension_service._make_issue_log(build_extension_data_paths(paths, 'tika'), pipeline='tika', build_id='tika-unknown-format'),
        )
        oversized = build_oversized_tika_parsed_file(source_root, weird_path, format_id='weird')
        try:
            with patch('omniclip_rag.extensions.service.parse_file_with_tika', return_value=TikaParsedContent(content='', content_type='text/plain', strategy='text_plain', metadata=None)), \
                patch('omniclip_rag.extensions.service._parse_tika_file', return_value=oversized):
                outcome = service._replace_one_tika_file(source_root, weird_path, 'weird', build_context=build_context)
        finally:
            service.close()

        self.assertEqual(outcome.status, 'expected_skip')
        self.assertEqual(outcome.issue_type, 'skipped_oversized_structured')
        issue_lines = build_context.issue_log.path.read_text(encoding='utf-8').splitlines()
        self.assertTrue(issue_lines)
        self.assertIn('"format_id": "weird"', issue_lines[0])
        self.assertIn('skipped_oversized_structured', issue_lines[0])

    def test_main_query_can_return_tika_only_hits_with_subtype_identity(self) -> None:
        vault = TEST_ROOT / 'vault_query'
        vault.mkdir(parents=True, exist_ok=True)
        source_root = TEST_ROOT / 'tika_query_source'
        source_root.mkdir(parents=True, exist_ok=True)
        (source_root / 'guide.docx').write_bytes(b'docx')

        paths = ensure_data_paths(str(TEST_ROOT / 'data_query'), str(vault))
        config = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), vector_backend='disabled', reranker_enabled=False)
        state = ExtensionRegistryState()
        state.tika_config.enabled = True
        state.tika_config.source_directories = [ExtensionSourceDirectory(path=str(source_root), selected=True, state=ExtensionDirectoryState.ENABLED)]
        for item in state.tika_config.selected_formats:
            item.enabled = item.format_id == 'docx'
        ExtensionRegistry().save(paths, state)

        runtime_manager = _FakeTikaRuntimeManager()
        build_service = TikaExtensionService(config, paths, runtime_manager=runtime_manager)
        try:
            with patch('omniclip_rag.extensions.service.parse_file_with_tika', side_effect=self._fake_tika_parse):
                build_service.full_rebuild()
        finally:
            build_service.close()

        main_service = OmniClipService(config, paths)
        try:
            result = main_service.query('Docx Magic Paragraph', limit=5, score_threshold=0, allowed_families={'tika'})
        finally:
            main_service.close()

        self.assertTrue(result.hits)
        self.assertTrue(all(hit.source_family == 'tika' for hit in result.hits))
        self.assertEqual(result.hits[0].source_kind, 'docx')
        self.assertIn('DOCX(Tika) · guide.docx', result.hits[0].source_label)

    def test_tika_watch_service_blocks_when_markdown_rebuild_active(self) -> None:
        vault = TEST_ROOT / 'vault_watch_block'
        source_root = TEST_ROOT / 'watch_block_source'
        source_root.mkdir(parents=True, exist_ok=True)
        paths = ensure_data_paths(str(TEST_ROOT / 'data_watch_block'), str(vault))
        config = AppConfig(vault_path=str(vault), data_root=str(paths.global_root))
        state = ExtensionRegistryState()
        state.tika_config.enabled = True
        state.tika_config.source_directories = [ExtensionSourceDirectory(path=str(source_root), selected=True, state=ExtensionDirectoryState.ENABLED)]
        for item in state.tika_config.selected_formats:
            item.enabled = item.format_id == 'html'
        ExtensionRegistry().save(paths, state)

        fake_scan = _FakeScanService()
        watch = ExtensionWatchService(
            config,
            paths,
            markdown_rebuild_active=lambda: True,
            tika_service_factory=lambda: fake_scan,
            poll_interval=0.1,
        )
        try:
            watch.start_tika_watch()
            time.sleep(0.15)
            (source_root / 'guide.html').write_text('hello', encoding='utf-8')
            time.sleep(0.6)
        finally:
            watch.stop_tika_watch()

        state = ExtensionRegistry().load(paths)
        self.assertGreater(state.snapshot.tika.watch_state.pending_changes, 0)
        self.assertEqual(fake_scan.scan_calls, 0)
        self.assertFalse(state.snapshot.tika.watch_running)

    def test_tika_watch_service_runs_scan_when_idle(self) -> None:
        vault = TEST_ROOT / 'vault_watch_idle'
        source_root = TEST_ROOT / 'watch_idle_source'
        source_root.mkdir(parents=True, exist_ok=True)
        paths = ensure_data_paths(str(TEST_ROOT / 'data_watch_idle'), str(vault))
        config = AppConfig(vault_path=str(vault), data_root=str(paths.global_root))
        state = ExtensionRegistryState()
        state.tika_config.enabled = True
        state.tika_config.source_directories = [ExtensionSourceDirectory(path=str(source_root), selected=True, state=ExtensionDirectoryState.ENABLED)]
        for item in state.tika_config.selected_formats:
            item.enabled = item.format_id == 'html'
        ExtensionRegistry().save(paths, state)

        fake_scan = _FakeScanService()
        watch = ExtensionWatchService(
            config,
            paths,
            markdown_rebuild_active=lambda: False,
            tika_service_factory=lambda: fake_scan,
            poll_interval=0.1,
        )
        try:
            watch.start_tika_watch()
            time.sleep(0.15)
            (source_root / 'guide.html').write_text('hello', encoding='utf-8')
            time.sleep(0.6)
        finally:
            watch.stop_tika_watch()

        state = ExtensionRegistry().load(paths)
        self.assertGreaterEqual(fake_scan.scan_calls, 1)
        self.assertTrue(bool(state.snapshot.tika.watch_state.last_scan_at))
        self.assertFalse(state.snapshot.tika.watch_running)

    def test_tika_build_treats_empty_file_as_expected_skip(self) -> None:
        vault = TEST_ROOT / 'vault_empty'
        vault.mkdir(parents=True, exist_ok=True)
        source_root = TEST_ROOT / 'tika_empty_source'
        source_root.mkdir(parents=True, exist_ok=True)
        (source_root / 'book.epub').write_text('epub marker', encoding='utf-8')
        (source_root / 'empty.docx').write_bytes(b'')

        paths = ensure_data_paths(str(TEST_ROOT / 'data_empty'), str(vault))
        config = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), vector_backend='disabled', reranker_enabled=False)
        state = ExtensionRegistryState()
        state.tika_config.enabled = True
        state.tika_config.source_directories = [ExtensionSourceDirectory(path=str(source_root), selected=True, state=ExtensionDirectoryState.ENABLED)]
        for item in state.tika_config.selected_formats:
            item.enabled = item.format_id in {'epub', 'docx'}
        ExtensionRegistry().save(paths, state)

        runtime_manager = _FakeTikaRuntimeManager()
        service = TikaExtensionService(config, paths, runtime_manager=runtime_manager)
        try:
            with patch('omniclip_rag.extensions.service.parse_file_with_tika', side_effect=self._fake_tika_parse):
                report = service.full_rebuild()
        finally:
            service.close()

        self.assertEqual(report.indexed_files, 1)
        self.assertEqual(report.skipped_files, 1)
        self.assertEqual(report.expected_skips, 1)
        self.assertEqual(report.failed_files, 0)
        self.assertTrue(any('empty.docx' in item for item in report.recent_issues))

    def test_tika_full_rebuild_cancel_marks_resumable_state(self) -> None:
        vault = TEST_ROOT / 'vault_cancel'
        vault.mkdir(parents=True, exist_ok=True)
        source_root = TEST_ROOT / 'tika_cancel_source'
        source_root.mkdir(parents=True, exist_ok=True)
        (source_root / 'guide.html').write_text('<html/>', encoding='utf-8')

        paths = ensure_data_paths(str(TEST_ROOT / 'data_cancel'), str(vault))
        config = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), vector_backend='disabled', reranker_enabled=False)
        state = ExtensionRegistryState()
        state.tika_config.enabled = True
        state.tika_config.source_directories = [ExtensionSourceDirectory(path=str(source_root), selected=True, state=ExtensionDirectoryState.ENABLED)]
        for item in state.tika_config.selected_formats:
            item.enabled = item.format_id == 'html'
        ExtensionRegistry().save(paths, state)

        cancel_event = threading.Event()
        cancel_event.set()
        runtime_manager = _FakeTikaRuntimeManager()
        service = TikaExtensionService(config, paths, runtime_manager=runtime_manager)
        try:
            report = service.full_rebuild(cancel_event=cancel_event)
        finally:
            service.close()

        self.assertTrue(report.cancelled)
        self.assertTrue(report.resume_available)
        reloaded = ExtensionRegistry().load(paths)
        self.assertEqual(reloaded.snapshot.tika.index_state, ExtensionIndexState.RESUMABLE)
        build_state = read_extension_build_state(build_extension_data_paths(paths, 'tika'))
        self.assertIsInstance(build_state, dict)
        self.assertEqual(str(build_state.get('status') or ''), 'resumable')

    def test_tika_full_rebuild_vector_failure_marks_resumable_state(self) -> None:
        vault = TEST_ROOT / 'vault_vector_failure'
        vault.mkdir(parents=True, exist_ok=True)
        source_root = TEST_ROOT / 'tika_vector_failure_source'
        source_root.mkdir(parents=True, exist_ok=True)
        (source_root / 'guide.html').write_text('<html/>', encoding='utf-8')

        paths = ensure_data_paths(str(TEST_ROOT / 'data_vector_failure'), str(vault))
        config = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), vector_backend='disabled', reranker_enabled=False)
        state = ExtensionRegistryState()
        state.tika_config.enabled = True
        state.tika_config.source_directories = [ExtensionSourceDirectory(path=str(source_root), selected=True, state=ExtensionDirectoryState.ENABLED)]
        for item in state.tika_config.selected_formats:
            item.enabled = item.format_id == 'html'
        ExtensionRegistry().save(paths, state)

        runtime_manager = _FakeTikaRuntimeManager()
        service = TikaExtensionService(config, paths, runtime_manager=runtime_manager)
        try:
            with patch('omniclip_rag.extensions.service.parse_file_with_tika', side_effect=self._fake_tika_parse), \
                patch.object(service, '_rebuild_vectors', side_effect=RuntimeError('tika_vector_failure')):
                with self.assertRaisesRegex(RuntimeError, 'tika_vector_failure'):
                    service.full_rebuild()
        finally:
            service.close()

        reloaded = ExtensionRegistry().load(paths)
        self.assertEqual(reloaded.snapshot.tika.index_state, ExtensionIndexState.RESUMABLE)
        self.assertTrue(reloaded.snapshot.tika.resume_available)
        self.assertFalse(reloaded.snapshot.tika.query_ready)
        build_state = read_extension_build_state(build_extension_data_paths(paths, 'tika'))
        self.assertIsInstance(build_state, dict)
        self.assertEqual(str(build_state.get('status') or ''), 'resumable')
        self.assertIn('tika_vector_failure', str(build_state.get('last_error') or ''))

    def test_tika_build_watchdog_writes_diagnostic_report_when_parse_stalls(self) -> None:
        vault = TEST_ROOT / 'vault_watchdog'
        vault.mkdir(parents=True, exist_ok=True)
        source_root = TEST_ROOT / 'tika_watchdog_source'
        source_root.mkdir(parents=True, exist_ok=True)
        (source_root / 'guide.html').write_text('<html/>', encoding='utf-8')

        paths = ensure_data_paths(str(TEST_ROOT / 'data_watchdog'), str(vault))
        config = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), vector_backend='disabled', reranker_enabled=False)
        state = ExtensionRegistryState()
        state.tika_config.enabled = True
        state.tika_config.source_directories = [ExtensionSourceDirectory(path=str(source_root), selected=True, state=ExtensionDirectoryState.ENABLED)]
        for item in state.tika_config.selected_formats:
            item.enabled = item.format_id == 'html'
        ExtensionRegistry().save(paths, state)

        runtime_manager = _FakeTikaRuntimeManager()
        progress_events: list[dict[str, object]] = []
        service = TikaExtensionService(config, paths, runtime_manager=runtime_manager)

        def slow_parse(file_path: Path, *, port: int = 9998, timeout: float = 60.0) -> TikaParsedContent:
            time.sleep(0.12)
            return self._fake_tika_parse(file_path, port=port, timeout=timeout)

        try:
            with patch('omniclip_rag.extensions.service.EXTENSION_BUILD_HEARTBEAT_SECONDS', 0.02), \
                patch('omniclip_rag.extensions.service.EXTENSION_BUILD_WATCHDOG_STALL_SECONDS', 0.05), \
                patch('omniclip_rag.extensions.service.EXTENSION_BUILD_WATCHDOG_REPEAT_SECONDS', 0.05), \
                patch('omniclip_rag.extensions.service.parse_file_with_tika', side_effect=slow_parse):
                report = service.full_rebuild(on_progress=progress_events.append)
        finally:
            service.close()

        self.assertGreaterEqual(report.indexed_files, 1)
        self.assertTrue(any(bool(item.get('watchdog_stalled')) for item in progress_events))
        diagnostics_dir = build_extension_data_paths(paths, 'tika').logs_dir / 'diagnostics'
        diagnostics = sorted(diagnostics_dir.glob('tika-build-watchdog-*.json'))
        self.assertTrue(diagnostics)

    def _fake_tika_parse(self, file_path: Path, *, port: int = 9998, timeout: float = 60.0) -> TikaParsedContent:
        del port, timeout
        name = Path(file_path).name.lower()
        if name == 'poisoned.html':
            raise RuntimeError('poisoned_document')
        if name.endswith('.docx'):
            return TikaParsedContent(
                content=json.dumps([{'X-TIKA:content': 'Docx Magic Paragraph.'}]),
                content_type='application/json',
                strategy='rmeta_json',
                metadata=[{'X-TIKA:content': 'Docx Magic Paragraph.'}],
            )
        if name.endswith('.epub'):
            return TikaParsedContent(
                content='EPUB Magic Paragraph.\n\nAnother EPUB paragraph.',
                content_type='text/plain',
                strategy='text_plain',
                metadata=None,
            )
        return TikaParsedContent(
            content='HTML Magic Paragraph.',
            content_type='text/plain',
            strategy='text_plain',
            metadata=None,
        )


def build_oversized_tika_parsed_file(source_root: Path, absolute_path: Path, *, format_id: str) -> ParsedFile:
    source_root = source_root.resolve()
    absolute_path = absolute_path.resolve()
    stat = absolute_path.stat()
    relative_path = str(absolute_path.relative_to(source_root)).replace('\\', '/')
    chunks: list[ChunkRecord] = []
    for index in range(5501):
        anchor = 'Main Section' if index < 2750 else 'Appendix'
        text = f'第{index + 1}段中文正文。'
        chunks.append(
            ChunkRecord(
                chunk_id=f'{relative_path}::tika::{index + 1}',
                source_path=relative_path,
                kind=format_id,
                block_id=None,
                parent_chunk_id=None,
                title=absolute_path.name,
                anchor=anchor,
                raw_text=text,
                properties={'format_id': format_id},
                refs=[],
                position=index,
                depth=0,
                line_start=index + 1,
                line_end=index + 1,
            )
        )
    return ParsedFile(
        vault_root=source_root,
        absolute_path=absolute_path,
        relative_path=relative_path,
        title=absolute_path.name,
        kind=format_id,
        page_properties={'format_id': format_id},
        chunks=chunks,
        content_hash=f'oversized-{format_id}',
        mtime=float(stat.st_mtime),
        size=int(stat.st_size),
    )


class TikaIncrementalDedupTests(unittest.TestCase):
    def _write_tika_state(self, root: Path, *, vector_backend: str = 'disabled') -> tuple[Path, Path, AppConfig, object]:
        vault = root / 'vault'
        vault.mkdir(parents=True, exist_ok=True)
        src_root = root / 'tika_src'
        src_root.mkdir(parents=True, exist_ok=True)
        paths = ensure_data_paths(str(root / f'data_{vector_backend}'), str(vault))
        cfg = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), vector_backend=vector_backend, reranker_enabled=False)
        state = ExtensionRegistryState()
        state.tika_config.enabled = True
        state.tika_config.source_directories = [
            ExtensionSourceDirectory(path=str(src_root), selected=True, state=ExtensionDirectoryState.ENABLED)
        ]
        for item in state.tika_config.selected_formats:
            item.enabled = item.format_id == 'html'
        ExtensionRegistry().save(paths, state)
        return vault, src_root, cfg, paths

    def _dynamic_tika_parse(self, file_path: Path, *, port: int = 9998, timeout: float = 60.0) -> TikaParsedContent:
        del port, timeout
        body = Path(file_path).read_text(encoding='utf-8')
        return TikaParsedContent(content=body, content_type='text/html', strategy='text_plain', metadata=None)

    def test_unchanged_legacy_web_archive_is_replaced_once(self) -> None:
        from tempfile import TemporaryDirectory

        old = TikaParsedContent('oldcssmarker oldbase64marker', 'text/plain', 'text_plain', None)
        new = TikaParsedContent(
            '<html><body><div><style>.oldcssmarker { color: red; }</style>'
            '<h1>WebTitleMarker</h1><p>RealBodyMarker</p>'
            '<p>Reference <img src="data:image/png;base64,AAAA" /></p>'
            '<pre>.codeExample { color: green; }</pre>'
            '<p>' + ('Sentence content. ' * 200) + '</p></div></body></html>',
            'application/xhtml+xml', 'web_xhtml', None,
        )
        with TemporaryDirectory() as temp:
            _, sources, config, paths = self._write_tika_state(Path(temp))
            target = sources / 'article.html'
            target.write_text('unchanged input', encoding='utf-8')
            svc = TikaExtensionService(config, paths, runtime_manager=_FakeTikaRuntimeManager())
            vectors = _FakeProgressVectorIndex()
            svc._vector_enabled = True
            svc.vector_index = vectors
            try:
                with patch('omniclip_rag.extensions.service.parse_file_with_tika', return_value=old):
                    svc.full_rebuild()
                svc.store.connection.execute(
                    "UPDATE files SET page_properties_json=json_remove(page_properties_json, '$.web_index_version')"
                )
                svc.store.connection.commit()
                current = target.stat()
                with patch('omniclip_rag.extensions.service.parse_file_with_tika', return_value=new) as parse:
                    report = svc.scan_once()
                    self.assertEqual(report.parsed_files, 1)
                    self.assertEqual(svc.scan_once().parsed_files, 0)
                    parse.assert_called_once()
                self.assertEqual((target.stat().st_mtime_ns, target.stat().st_size), (current.st_mtime_ns, current.st_size))
                self.assertFalse(svc.store.search_candidates('oldcssmarker', 5))
                for token in ('WebTitleMarker', 'RealBodyMarker', 'codeExample'):
                    self.assertTrue(svc.store.search_candidates(token, 5), token)
                rows = svc.store.fetch_all_rendered_chunks()
                self.assertTrue(all(len(row['rendered_text']) <= 1400 for row in rows))
                self.assertEqual(vectors.stored_chunk_ids, {row['chunk_id'] for row in rows})
                self.assertTrue(vectors.deleted_batches)
            finally:
                svc.close()

    def test_tika_scan_once_skips_unchanged_and_backfills_old_indexes_with_safety_guards(self) -> None:
        import tempfile

        root = Path(tempfile.mkdtemp(prefix='omniclip-tika-dedup-'))
        try:
            # 1) Keyword-only index (vector_backend='disabled')
            _vault, src_kw, cfg_kw, paths_kw = self._write_tika_state(root / 'kw', vector_backend='disabled')
            html_kw = src_kw / 'guide.html'
            html_kw.write_text('Tika keyword initial v1', encoding='utf-8')
            svc_kw = TikaExtensionService(cfg_kw, paths_kw, runtime_manager=_FakeTikaRuntimeManager(), probe_vector_runtime=False)
            try:
                with patch('omniclip_rag.extensions.service.parse_file_with_tika', side_effect=self._dynamic_tika_parse):
                    svc_kw.full_rebuild()
                new_mtime = html_kw.stat().st_mtime + 15.0
                os.utime(html_kw, (new_mtime, new_mtime))
                with patch('omniclip_rag.extensions.service.parse_file_with_tika') as parse_mock:
                    rep_skip = svc_kw.scan_once()
                parse_mock.assert_not_called()
                self.assertEqual(rep_skip.unchanged_skipped_files, 1)
                self.assertEqual(rep_skip.parsed_files, 0)
                self.assertEqual(rep_skip.reencoded_chunks, 0)
                self.assertAlmostEqual(svc_kw.store.fetch_file_manifest()[str(html_kw.resolve())][0], new_mtime, delta=0.5)

                html_kw.write_text('Tika keyword updated v2', encoding='utf-8')
                with patch('omniclip_rag.extensions.service.parse_file_with_tika', side_effect=self._dynamic_tika_parse):
                    rep_edit = svc_kw.scan_once()
                self.assertEqual(rep_edit.unchanged_skipped_files, 0)
                self.assertEqual(rep_edit.parsed_files, 1)
                self.assertTrue(svc_kw.store.search_candidates('updated v2', 5))
            finally:
                svc_kw.close()

            # 2) Vector-enabled index, legacy missing source_file_sha1 backfill, incomplete chunks, missing vectors, settings change
            _vault2, src_vec, cfg_vec, paths_vec = self._write_tika_state(root / 'vec', vector_backend='lancedb')
            html_vec = src_vec / 'vec.html'
            html_vec.write_text('Tika vector initial v1', encoding='utf-8')
            fake_vec = _FakeProgressVectorIndex()
            fake_vec.status = lambda: {'backend': 'lancedb', 'table_ready': True, 'runtime_ready': True}
            svc_vec = TikaExtensionService(cfg_vec, paths_vec, runtime_manager=_FakeTikaRuntimeManager(), probe_vector_runtime=False)
            svc_vec._vector_enabled = True
            svc_vec.vector_index = fake_vec
            try:
                with patch('omniclip_rag.extensions.service.parse_file_with_tika', side_effect=self._dynamic_tika_parse):
                    svc_vec.full_rebuild()
                fake_vec.upsert_doc_counts.clear()
                fake_vec.deleted_batches.clear()

                bumped = html_vec.stat().st_mtime + 10.0
                os.utime(html_vec, (bumped, bumped))
                with patch('omniclip_rag.extensions.service.parse_file_with_tika') as parse_mock:
                    rep_vec_skip = svc_vec.scan_once()
                parse_mock.assert_not_called()
                self.assertEqual(rep_vec_skip.unchanged_skipped_files, 1)
                self.assertEqual(rep_vec_skip.reencoded_chunks, 0)
                self.assertEqual(fake_vec.upsert_doc_counts, [])
                self.assertEqual(fake_vec.deleted_batches, [])

                # Real edit re-parses and upserts vectors
                html_vec.write_text('Tika vector edited v2', encoding='utf-8')
                with patch('omniclip_rag.extensions.service.parse_file_with_tika', side_effect=self._dynamic_tika_parse):
                    rep_vec_edit = svc_vec.scan_once()
                self.assertEqual(rep_vec_edit.parsed_files, 1)
                self.assertGreater(rep_vec_edit.reencoded_chunks, 0)
                self.assertTrue(fake_vec.upsert_doc_counts)

                # Legacy index lacking source_file_sha1 in page_properties_json:
                # first scan parses + backfills source_file_sha1, subsequent mtime-only scan skips without full rebuild.
                resolved_vec = str(html_vec.resolve())
                old_props = dict(svc_vec.store.fetch_file_index_state([resolved_vec])[resolved_vec]['page_properties'])
                old_props.pop('source_file_sha1', None)
                svc_vec.store.connection.execute(
                    'UPDATE files SET page_properties_json = ? WHERE source_path = ?',
                    (json.dumps(old_props, ensure_ascii=False), resolved_vec),
                )
                svc_vec.store.connection.commit()
                bumped += 10.0
                os.utime(html_vec, (bumped, bumped))
                with patch('omniclip_rag.extensions.service.parse_file_with_tika', side_effect=self._dynamic_tika_parse) as parse_backfill:
                    rep_backfill = svc_vec.scan_once()
                parse_backfill.assert_called_once()
                self.assertEqual(rep_backfill.unchanged_skipped_files, 0)
                self.assertEqual(rep_backfill.parsed_files, 1)
                self.assertTrue(svc_vec.store.fetch_file_index_state([resolved_vec])[resolved_vec]['page_properties'].get('source_file_sha1'))

                bumped += 10.0
                os.utime(html_vec, (bumped, bumped))
                with patch('omniclip_rag.extensions.service.parse_file_with_tika') as parse_after_backfill:
                    rep_after_backfill = svc_vec.scan_once()
                parse_after_backfill.assert_not_called()
                self.assertEqual(rep_after_backfill.unchanged_skipped_files, 1)

                # Incomplete chunk guard
                svc_vec.store.connection.execute('UPDATE chunks SET rendered_text = ""')
                svc_vec.store.connection.commit()
                bumped += 10.0
                os.utime(html_vec, (bumped, bumped))
                with patch('omniclip_rag.extensions.service.parse_file_with_tika', side_effect=self._dynamic_tika_parse):
                    rep_inc = svc_vec.scan_once()
                self.assertEqual(rep_inc.unchanged_skipped_files, 0)
                self.assertEqual(rep_inc.parsed_files, 1)

                # Missing vectors guard
                fake_vec.upsert_doc_counts.clear()
                fake_vec.status = lambda: {'backend': 'lancedb', 'table_ready': False, 'runtime_ready': True}
                bumped += 10.0
                os.utime(html_vec, (bumped, bumped))
                with patch('omniclip_rag.extensions.service.parse_file_with_tika', side_effect=self._dynamic_tika_parse):
                    rep_mvec = svc_vec.scan_once()
                self.assertEqual(rep_mvec.unchanged_skipped_files, 0)
                self.assertEqual(rep_mvec.parsed_files, 1)
                self.assertTrue(fake_vec.upsert_doc_counts)
                fake_vec.status = lambda: {'backend': 'lancedb', 'table_ready': True, 'runtime_ready': True}
                bumped += 10.0
                os.utime(html_vec, (bumped, bumped))
                with patch('omniclip_rag.extensions.service.parse_file_with_tika', side_effect=self._dynamic_tika_parse):
                    svc_vec.scan_once()

                # Parser settings change guard
                bumped += 10.0
                os.utime(html_vec, (bumped, bumped))
                with patch('omniclip_rag.extensions.service._tika_parse_settings_signature', return_value='{"changed":true}'), \
                     patch('omniclip_rag.extensions.service.parse_file_with_tika', side_effect=self._dynamic_tika_parse):
                    rep_cfg = svc_vec.scan_once()
                self.assertEqual(rep_cfg.unchanged_skipped_files, 0)
                self.assertEqual(rep_cfg.parsed_files, 1)

                # Per-file missing vector while table_ready == True guard
                target_chunk_id = svc_vec.store.get_chunk_ids_for_paths([str(html_vec.resolve())])[0]
                fake_vec.stored_chunk_ids.discard(target_chunk_id)
                fake_vec.stored_chunk_ids.add('other-tika-chunk-present')
                fake_vec.upsert_doc_counts.clear()
                bumped += 10.0
                os.utime(html_vec, (bumped, bumped))
                with patch('omniclip_rag.extensions.service.parse_file_with_tika', side_effect=self._dynamic_tika_parse):
                    rep_per_file = svc_vec.scan_once()
                self.assertEqual(rep_per_file.unchanged_skipped_files, 0)
                self.assertEqual(rep_per_file.parsed_files, 1)
                self.assertGreater(rep_per_file.reencoded_chunks, 0)
                self.assertIn(target_chunk_id, fake_vec.stored_chunk_ids)
            finally:
                svc_vec.close()
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_tika_scan_once_does_not_record_new_fingerprint_when_file_replaced_mid_parse(self) -> None:
        import tempfile

        root = Path(tempfile.mkdtemp(prefix='omniclip-tika-toctou-'))
        try:
            _vault, src_root, cfg, paths = self._write_tika_state(root, vector_backend='disabled')
            target = src_root / 'sync_race.html'
            target.write_text('Tika initial v0', encoding='utf-8')
            svc = TikaExtensionService(cfg, paths, runtime_manager=_FakeTikaRuntimeManager(), probe_vector_runtime=False)
            try:
                with patch('omniclip_rag.extensions.service.parse_file_with_tika', side_effect=self._dynamic_tika_parse):
                    svc.full_rebuild()

                target.write_text('Tika stale v1 content', encoding='utf-8')
                replaced_called = {'done': False}

                def race_during_tika_parse(file_path: Path, *, port: int = 9998, timeout: float = 60.0) -> TikaParsedContent:
                    del port, timeout
                    old_text = Path(file_path).read_text(encoding='utf-8')
                    if not replaced_called['done']:
                        replaced_called['done'] = True
                        # Simulate sync tool replacing file on disk mid-extraction (even preserving byte length/mtime or bumping mtime)
                        Path(file_path).write_text('Tika NEW   v2 content', encoding='utf-8')
                    return TikaParsedContent(content=old_text, content_type='text/html', strategy='text_plain', metadata=None)

                with patch('omniclip_rag.extensions.service.parse_file_with_tika', side_effect=race_during_tika_parse):
                    rep_race = svc.scan_once()
                self.assertEqual(rep_race.parsed_files, 1)
                resolved = str(target.resolve())
                stored_after_race = svc.store.fetch_file_index_state([resolved])[resolved]
                self.assertEqual(stored_after_race['page_properties'].get('source_file_sha1'), '')
                self.assertTrue(svc.store.search_candidates('stale v1', 5))

                # Next scan_once MUST NOT skip; it must re-parse and index v2 with valid fingerprint
                with patch('omniclip_rag.extensions.service.parse_file_with_tika', side_effect=self._dynamic_tika_parse) as reparse_mock:
                    rep_recover = svc.scan_once()
                reparse_mock.assert_called_once()
                self.assertEqual(rep_recover.unchanged_skipped_files, 0)
                self.assertEqual(rep_recover.parsed_files, 1)
                self.assertTrue(svc.store.search_candidates('NEW v2 content', 5))
                self.assertTrue(svc.store.fetch_file_index_state([resolved])[resolved]['page_properties'].get('source_file_sha1'))

                # Subsequent mtime-only scan now skips cleanly
                bumped = target.stat().st_mtime + 10.0
                os.utime(target, (bumped, bumped))
                with patch('omniclip_rag.extensions.service.parse_file_with_tika') as skip_mock:
                    rep_skip = svc.scan_once()
                skip_mock.assert_not_called()
                self.assertEqual(rep_skip.unchanged_skipped_files, 1)
            finally:
                svc.close()
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_tika_scan_once_retries_mid_parse_replacement_even_with_identical_size_and_mtime(self) -> None:
        import tempfile

        root = Path(tempfile.mkdtemp(prefix='omniclip-tika-same-stat-race-'))
        try:
            _vault, src_root, cfg, paths = self._write_tika_state(root, vector_backend='disabled')
            target = src_root / 'sync_exact_stat.html'
            target.write_text('Tika initial v0', encoding='utf-8')
            svc = TikaExtensionService(cfg, paths, runtime_manager=_FakeTikaRuntimeManager(), probe_vector_runtime=False)
            try:
                with patch('omniclip_rag.extensions.service.parse_file_with_tika', side_effect=self._dynamic_tika_parse):
                    svc.full_rebuild()

                old_body = 'Tika stale v1 content'
                new_body = 'Tika fresh v2 content'
                self.assertEqual(len(old_body.encode('utf-8')), len(new_body.encode('utf-8')))
                target.write_text(old_body, encoding='utf-8')
                replaced_called = {'done': False}

                def race_with_identical_size_and_mtime(file_path: Path, *, port: int = 9998, timeout: float = 60.0) -> TikaParsedContent:
                    del port, timeout
                    path_obj = Path(file_path)
                    pre_stat = path_obj.stat()
                    extracted = path_obj.read_text(encoding='utf-8')
                    if not replaced_called['done']:
                        replaced_called['done'] = True
                        path_obj.write_text(new_body, encoding='utf-8')
                        os.utime(path_obj, (pre_stat.st_atime, pre_stat.st_mtime))
                    return TikaParsedContent(content=extracted, content_type='text/html', strategy='text_plain', metadata=None)

                with patch('omniclip_rag.extensions.service.parse_file_with_tika', side_effect=race_with_identical_size_and_mtime):
                    rep_race = svc.scan_once()
                self.assertEqual(rep_race.parsed_files, 1)

                resolved = str(target.resolve())
                stored_after_race = svc.store.fetch_file_index_state([resolved])[resolved]
                self.assertEqual(stored_after_race['page_properties'].get('source_file_sha1'), '')
                self.assertEqual(stored_after_race['chunks'][0][3], old_body)

                # Confirm manifest mtime & size match the replaced file identically, yet retry_paths forces re-parse.
                after_stat = target.stat()
                manifest_mtime, manifest_size = svc.store.fetch_file_manifest()[resolved]
                self.assertEqual(manifest_size, int(after_stat.st_size))
                self.assertAlmostEqual(manifest_mtime, float(after_stat.st_mtime), delta=1e-6)
                sig_payload = json.loads((svc.extension_paths.state_dir / 'index_signature.json').read_text(encoding='utf-8'))
                self.assertEqual(sig_payload.get('retry_paths'), [resolved])

                with patch('omniclip_rag.extensions.service.parse_file_with_tika', side_effect=self._dynamic_tika_parse) as retry_mock:
                    rep_retry = svc.scan_once()
                retry_mock.assert_called_once()
                self.assertEqual(rep_retry.unchanged_skipped_files, 0)
                self.assertEqual(rep_retry.parsed_files, 1)
                stored_after_retry = svc.store.fetch_file_index_state([resolved])[resolved]
                self.assertEqual(stored_after_retry['chunks'][0][3], new_body)
                self.assertTrue(stored_after_retry['page_properties'].get('source_file_sha1'))
                sig_after_retry = json.loads((svc.extension_paths.state_dir / 'index_signature.json').read_text(encoding='utf-8'))
                self.assertNotIn('retry_paths', sig_after_retry)

                bumped = target.stat().st_mtime + 10.0
                os.utime(target, (bumped, bumped))
                with patch('omniclip_rag.extensions.service.parse_file_with_tika') as skip_mock:
                    rep_skip = svc.scan_once()
                skip_mock.assert_not_called()
                self.assertEqual(rep_skip.unchanged_skipped_files, 1)
            finally:
                svc.close()
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_tika_full_rebuild_regroups_oversized_mhtml_archive_instead_of_skipping(self) -> None:
        vault = TEST_ROOT / 'vault_regroup_mhtml'
        vault.mkdir(parents=True, exist_ok=True)
        source_root = TEST_ROOT / 'tika_regroup_mhtml_source'
        source_root.mkdir(parents=True, exist_ok=True)
        mhtml_path = source_root / 'article.mhtml'
        mhtml_path.write_text('From: test\n\n<html><body><p>article</p></body></html>', encoding='utf-8')

        paths = ensure_data_paths(str(TEST_ROOT / 'data_regroup_mhtml'), str(vault))
        config = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), vector_backend='disabled', reranker_enabled=False)
        state = ExtensionRegistryState()
        state.tika_config.enabled = True
        state.tika_config.source_directories = [ExtensionSourceDirectory(path=str(source_root), selected=True, state=ExtensionDirectoryState.ENABLED)]
        for item in state.tika_config.selected_formats:
            item.enabled = item.format_id == 'mhtml'
        ExtensionRegistry().save(paths, state)

        runtime_manager = _FakeTikaRuntimeManager()
        service = TikaExtensionService(config, paths, runtime_manager=runtime_manager)
        oversized = build_oversized_tika_parsed_file(source_root, mhtml_path, format_id='mhtml')
        try:
            with patch('omniclip_rag.extensions.service.parse_file_with_tika', return_value=TikaParsedContent(content='', content_type='text/plain', strategy='text_plain', metadata=None)), \
                patch('omniclip_rag.extensions.service._parse_tika_file', return_value=oversized):
                report = service.full_rebuild()
                manifest = service.store.fetch_file_manifest()
                hits = service.store.search_candidates('第1段中文正文', 5)
        finally:
            service.close()

        self.assertEqual(report.indexed_files, 1)
        self.assertEqual(report.skipped_files, 0)
        self.assertEqual(report.regrouped_files, 1)
        self.assertLess(report.indexed_chunks, 5501)
        self.assertIn('article.mhtml', next(iter(manifest.keys())))
        self.assertTrue(hits)

    def test_tika_xhtml_normalizer_skips_navigation_and_boilerplate_subtrees(self) -> None:
        from omniclip_rag.extensions.normalizers.tika_output import normalize_tika_xhtml

        xhtml = (
            '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
            '<nav><ul><li><p>Nav item 1</p></li><li><p>Nav item 2</p></li></ul></nav>'
            '<header><div><span>Site Banner</span></div></header>'
            '<aside><p>Related Ad Noise</p></aside>'
            '<main><h1>Main Article</h1><p>Useful body paragraph.</p></main>'
            '<footer><p>Copyright Footer</p></footer>'
            '<script><p>Hidden Script Text</p></script>'
            '</body></html>'
        )
        rows = normalize_tika_xhtml(xhtml)
        texts = [item['text'] for item in rows]
        self.assertEqual(texts, ['Useful body paragraph.'])
        self.assertEqual(rows[0]['anchor'], 'Main Article')

    def test_tika_runtime_removes_default_size_limit_streams_uploads_and_adapts_heap(self) -> None:
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import threading as _threading
        from omniclip_rag.extensions.runtimes import tika_runtime

        self.assertEqual(tika_runtime.MAX_TIKA_FILE_BYTES, 0)
        self.assertEqual(tika_runtime._compute_adaptive_tika_heap_mb(available_mb=1024), 512)
        self.assertEqual(tika_runtime._compute_adaptive_tika_heap_mb(available_mb=4096), 1536)
        self.assertEqual(tika_runtime._compute_adaptive_tika_heap_mb(available_mb=16384), 3072)
        self.assertEqual(tika_runtime.compute_tika_parse_timeout(5 * 1024 * 1024), 60.0)
        self.assertGreater(tika_runtime.compute_tika_parse_timeout(150 * 1024 * 1024), 120.0)

        received_bodies: list[bytes] = []

        class _StreamHandler(BaseHTTPRequestHandler):
            def do_PUT(self):
                length = int(self.headers.get('Content-Length', '0') or 0)
                received_bodies.append(self.rfile.read(length))
                self.send_response(200)
                self.send_header('Content-Type', 'text/plain; charset=utf-8')
                self.end_headers()
                self.wfile.write(b'streamed ok')

            def log_message(self, format, *args):
                del format, args

        server = HTTPServer(('127.0.0.1', 0), _StreamHandler)
        thread = _threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        big_payload = (b'ABCD1234' * (300 * 1024))  # ~2.4 MiB across >1 read chunk
        doc = TEST_ROOT / 'stream_upload.txt'
        doc.parent.mkdir(parents=True, exist_ok=True)
        doc.write_bytes(big_payload)
        try:
            port = int(server.server_port)
            parsed = tika_runtime.parse_file_with_tika(
                doc,
                port=port,
                timeout=10.0,
                expected_pid=os.getpid(),
            )
            self.assertEqual(parsed.content, 'streamed ok')
            self.assertEqual(received_bodies, [big_payload])
        finally:
            server.shutdown()
            server.server_close()


if __name__ == '__main__':
    unittest.main()
