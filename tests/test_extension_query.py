import shutil
import sqlite3
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import omniclip_rag  # noqa: F401

from omniclip_rag.app_logging import shutdown_logging
from omniclip_rag.config import AppConfig, ensure_data_paths
from omniclip_rag.extensions.models import ExtensionIndexState
from omniclip_rag.extensions.query import ExtensionQueryBroker
from omniclip_rag.extensions.registry import ExtensionRegistry
from omniclip_rag.models import SearchHit
from omniclip_rag.service import OmniClipService

ROOT = Path(__file__).resolve().parents[1]
TEST_ROOT = ROOT / '.tmp' / 'test_extension_query'


class ExtensionQueryBrokerTests(unittest.TestCase):
    def tearDown(self) -> None:
        if TEST_ROOT.exists():
            shutil.rmtree(TEST_ROOT, ignore_errors=True)

    def test_rrf_fusion_keeps_first_rank_of_each_family_competitive(self) -> None:
        paths = ensure_data_paths(str(TEST_ROOT / 'data'))
        broker = ExtensionQueryBroker(config=AppConfig(vault_path='', data_root=str(paths.global_root)), paths=paths)
        markdown_hits = [
            SearchHit(score=11.0, title='Markdown A', anchor='A', source_path='a.md', rendered_text='A', chunk_id='m1', source_family='markdown', source_kind='markdown'),
            SearchHit(score=10.0, title='Markdown B', anchor='B', source_path='b.md', rendered_text='B', chunk_id='m2', source_family='markdown', source_kind='markdown'),
            SearchHit(score=9.0, title='Markdown C', anchor='C', source_path='c.md', rendered_text='C', chunk_id='m3', source_family='markdown', source_kind='markdown'),
        ]
        pdf_hits = [
            SearchHit(score=98.0, title='PDF · guide.pdf · 第 1 页', anchor='第 1 页', source_path='guide.pdf', rendered_text='pdf', chunk_id='p1', source_family='pdf', source_kind='pdf'),
        ]
        tika_hits = [
            SearchHit(score=96.0, title='DOCX(Tika) · guide.docx', anchor='Guide', source_path='guide.docx', rendered_text='docx', chunk_id='t1', source_family='tika', source_kind='docx'),
        ]

        fused = broker.fuse_family_hits({'markdown': markdown_hits, 'pdf': pdf_hits, 'tika': tika_hits}, limit=3)

        self.assertGreaterEqual(len(fused), 3)
        self.assertEqual({hit.source_family for hit in fused[:3]}, {'markdown', 'pdf', 'tika'})
        score_by_family = {hit.source_family: hit.score for hit in fused[:3]}
        self.assertEqual(score_by_family['markdown'], 11.0)
        self.assertEqual(score_by_family['pdf'], 98.0)
        self.assertEqual(score_by_family['tika'], 96.0)

    def test_service_query_respects_allowed_families_for_extension_only_search(self) -> None:
        vault = TEST_ROOT / 'vault'
        vault.mkdir(parents=True, exist_ok=True)
        (vault / 'note.md').write_text('# Main\n\nMarkdown token only.\n', encoding='utf-8')
        paths = ensure_data_paths(str(TEST_ROOT / 'data_service'), str(vault))
        config = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), vector_backend='disabled', reranker_enabled=False)
        service = OmniClipService(config, paths)
        real_broker = ExtensionQueryBroker(config=config, paths=paths)
        seen_allowed: list[tuple[str, ...]] = []

        def collect_extension_hits(query_text: str, *, limit: int, profile, allowed_families: set[str] | None = None):
            del query_text, limit, profile
            normalized = tuple(sorted(allowed_families or set()))
            seen_allowed.append(normalized)
            result: dict[str, list[SearchHit]] = {}
            if 'pdf' in (allowed_families or set()):
                result['pdf'] = [
                    SearchHit(
                        score=88.0,
                        title='PDF · guide.pdf · 第 1 页',
                        anchor='第 1 页',
                        source_path='guide.pdf',
                        rendered_text='extension token',
                        chunk_id='pdf-1',
                        source_family='pdf',
                        source_kind='pdf',
                        source_label='PDF · guide.pdf · 第 1 页',
                        page_no=1,
                    )
                ]
            if 'tika' in (allowed_families or set()):
                result['tika'] = [
                    SearchHit(
                        score=86.0,
                        title='DOCX(Tika) · guide.docx',
                        anchor='Guide',
                        source_path='guide.docx',
                        rendered_text='extension token',
                        chunk_id='tika-1',
                        source_family='tika',
                        source_kind='docx',
                        source_label='DOCX(Tika) · guide.docx',
                    )
                ]
            return result

        service.extension_query_broker = SimpleNamespace(
            collect_extension_hits=collect_extension_hits,
            fuse_family_hits=real_broker.fuse_family_hits,
            close=lambda: None,
        )
        try:
            result = service.query('extension token', limit=5, score_threshold=0, allowed_families={'pdf'})
        finally:
            service.close()

        self.assertEqual(seen_allowed[-1], ('pdf',))
        self.assertTrue(result.hits)
        self.assertTrue(all(hit.source_family == 'pdf' for hit in result.hits))

    def test_two_markdown_vaults_use_one_extension_registry(self):
        from omniclip_rag.query_subprocess import config_to_payload, execute_query_request

        vaults = [TEST_ROOT / name for name in ('phone', 'primary')]
        for vault in vaults:
            vault.mkdir(parents=True, exist_ok=True)
            (vault / 'note.md').write_text(f'- shared token {vault.name}\n', encoding='utf8')
            paths = ensure_data_paths(str(TEST_ROOT / 'data'), str(vault))
            config = AppConfig(vault_path=str(vault), data_root=str(paths.global_root),
                               md_selected_vault_paths=list(map(str, vaults)), vault_paths=list(map(str, vaults)),
                               vector_backend='disabled', reranker_enabled=False)
            service = OmniClipService(config, paths)
            try:
                service.rebuild_index()
            finally:
                service.close()
        registry = ExtensionRegistry()
        state = registry.load(paths)
        state.pdf_config.enabled = state.tika_config.enabled = True
        state.snapshot.pdf.index_state = state.snapshot.tika.index_state = ExtensionIndexState.READY
        registry.save(paths, state)
        try:
            with patch('omniclip_rag.extensions.service.PdfExtensionService') as pdf, patch(
                    'omniclip_rag.extensions.service.TikaExtensionService') as tika:
                for mock, family in [(pdf, 'pdf'), (tika, 'tika')]:
                    mock.return_value.query_hits.return_value = [
                        SearchHit(90, family, '', family, 'shared token ' + family, family, source_family=family)]
                result, _ = execute_query_request(dict(config=config_to_payload(config), query_text='shared token',
                    allowed_families=['markdown', 'pdf', 'tika'], query_mode='lexical-only'))
                for mock in (pdf, tika):
                    mock.assert_called_once()
                    self.assertEqual(mock.call_args.args[1].root, paths.root)
                    mock.return_value.query_hits.assert_called_once()
            self.assertEqual({h.source_family for h in result.hits}, {'markdown', 'pdf', 'tika'})
            self.assertEqual({h.source_vault_path for h in result.hits if h.source_family == 'markdown'}, set(map(str, vaults)))
            self.assertFalse({'pdf_extension_disabled', 'tika_extension_disabled'} & set(result.insights.runtime_warnings))
        finally:
            shutdown_logging()

    def test_service_query_isolates_extension_init_lock_and_returns_markdown_hits(self) -> None:
        vault = TEST_ROOT / 'vault_init_lock'
        vault.mkdir(parents=True, exist_ok=True)
        (vault / 'note.md').write_text('# Main\n\nMarkdown fallback hit survives extension lock.\n', encoding='utf-8')
        paths = ensure_data_paths(str(TEST_ROOT / 'data_init_lock'), str(vault))
        config = AppConfig(vault_path=str(vault), data_root=str(paths.global_root), vector_backend='disabled', reranker_enabled=False)

        registry = ExtensionRegistry()
        ext_state = registry.load(paths)
        ext_state.pdf_config.enabled = True
        ext_state.tika_config.enabled = True
        ext_state.snapshot.pdf.index_state = ExtensionIndexState.READY
        ext_state.snapshot.pdf.query_ready = True
        ext_state.snapshot.tika.index_state = ExtensionIndexState.READY
        ext_state.snapshot.tika.query_ready = True
        registry.save(paths, ext_state)

        service = OmniClipService(config, paths)
        try:
            service.rebuild_index()
            with patch(
                'omniclip_rag.extensions.service.TikaExtensionService',
                side_effect=sqlite3.OperationalError('database is locked'),
            ), patch(
                'omniclip_rag.extensions.service.PdfExtensionService',
                side_effect=sqlite3.OperationalError('database is locked'),
            ):
                result = service.query(
                    'Markdown fallback hit',
                    limit=5,
                    score_threshold=0,
                    allowed_families={'markdown', 'pdf', 'tika'},
                )
        finally:
            service.close()
            shutdown_logging()

        self.assertTrue(result.hits)
        self.assertTrue(all(hit.source_family == 'markdown' for hit in result.hits))
        self.assertTrue(any('Markdown fallback hit' in hit.rendered_text for hit in result.hits))
        self.assertIn('tika_database_locked', result.insights.runtime_warnings)
        self.assertIn('pdf_database_locked', result.insights.runtime_warnings)
        issues = result.insights.query_stage.get('extension_issues') or {}
        self.assertEqual(issues['tika']['reason'], 'database_locked')
        self.assertEqual(issues['pdf']['reason'], 'database_locked')
