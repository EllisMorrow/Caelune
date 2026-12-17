from __future__ import annotations

import json
import os
import shutil
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6 import QtCore, QtWidgets

from omniclip_rag.config import AppConfig, ensure_data_paths
from omniclip_rag.extensions.models import (
    ExtensionIndexState,
    ExtensionSourceDirectory,
    ExtensionDirectoryState,
)
from omniclip_rag.models import SearchHit
from omniclip_rag.service import OmniClipService
from omniclip_rag.ui_i18n import text
from omniclip_rag.ui_next_qt.config_workspace import ConfigWorkspace, _DownloadTaskState
from omniclip_rag.ui_next_qt.query_table_model import QueryResultsTableModel, result_key
from omniclip_rag.ui_next_qt.query_workspace import QueryWorkspace
from omniclip_rag.ui_next_qt.theme import (
    THEME_FAMILY_ORDER,
    _TooltipProxyStyle,
    apply_application_style,
    build_theme,
    color_contrast_ratio,
)
from omniclip_rag.vector_index import runtime_component_status


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_ROOT = ROOT / '笔记样本'
TEST_ROOT = ROOT / '.tmp' / 'test_issue_fixes_v074'


def get_app() -> QtWidgets.QApplication:
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _make_hit(
    *,
    chunk_id: str,
    title: str,
    source_path: str,
    display_text: str,
    anchor: str = 'Section',
    score: float = 85.0,
    vault_path: str = 'D:/vault-a',
    source_family: str = 'markdown',
) -> SearchHit:
    return SearchHit(
        score=score,
        title=title,
        anchor=anchor,
        source_path=source_path,
        rendered_text=display_text,
        chunk_id=chunk_id,
        display_text=display_text,
        preview_text=display_text[:80],
        reason='semantic',
        source_family=source_family,
        source_vault_path=vault_path,
        source_label=title,
    )


class IssueFixesV074Tests(unittest.TestCase):
    def setUp(self) -> None:
        if TEST_ROOT.exists():
            shutil.rmtree(TEST_ROOT, ignore_errors=True)
        TEST_ROOT.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        if TEST_ROOT.exists():
            shutil.rmtree(TEST_ROOT, ignore_errors=True)

    # ------------------------------------------------------------------
    # Issue #14: CUDA registry mismatch, disk inspection, and UI states
    # ------------------------------------------------------------------
    def test_issue14_runtime_component_status_detects_actual_cpu_torch_under_cuda_registry(self) -> None:
        runtime_dir = TEST_ROOT / 'runtime_mismatch'
        comp_dir = runtime_dir / 'components' / 'semantic-core-20261216150838191'
        for mod in ('torch', 'numpy', 'scipy', 'sentence_transformers', 'transformers', 'huggingface_hub', 'safetensors'):
            (comp_dir / mod).mkdir(parents=True, exist_ok=True)
            (comp_dir / mod / '__init__.py').write_text('# stub\n', encoding='utf-8')
        (comp_dir / 'torch' / 'version.py').write_text("__version__ = '2.10.0+cpu'\ncuda = None\n", encoding='utf-8')
        dist = comp_dir / 'torch-2.10.0+cpu.dist-info'
        dist.mkdir(parents=True, exist_ok=True)
        (dist / 'METADATA').write_text('Metadata-Version: 2.1\nName: torch\nVersion: 2.10.0+cpu\n', encoding='utf-8')
        # Manifest falsely claims CUDA while actual disk payload is CPU.
        (comp_dir / '_runtime_manifest.json').write_text(
            json.dumps({'profile': 'cuda', 'requirements': [{'name': 'torch', 'version': '2.10.0+cu128'}]}),
            encoding='utf-8',
        )
        (runtime_dir / '_runtime_components.json').write_text(
            json.dumps({'semantic-core': {'path': str(comp_dir), 'profile': 'cuda', 'validated': True}}),
            encoding='utf-8',
        )

        with patch('omniclip_rag.vector_index.inspect_runtime_environment', return_value={
            'runtime_dir': runtime_dir,
            'runtime_exists': True,
            'runtime_complete': True,
            'runtime_pending_components': [],
        }):
            state = runtime_component_status('semantic-core')

        self.assertEqual(state['profile'], 'cuda')
        self.assertEqual(state['actual_profile'], 'cpu')
        self.assertEqual(state['actual_torch_version'], '2.10.0+cpu')
        self.assertEqual(state['actual_torch_cuda_build'], '')
        self.assertTrue(state['profile_mismatch'])
        self.assertEqual(state['package_versions'].get('torch'), '2.10.0+cpu')

    def test_issue14_ui_rejects_cuda_registry_when_actual_torch_is_cpu(self) -> None:
        app = get_app()
        theme = build_theme('classic', 100, theme_mode='light')
        paths = ensure_data_paths(str(TEST_ROOT / 'data14'), str(SAMPLE_ROOT))
        config = AppConfig(vault_path=str(SAMPLE_ROOT), data_root=str(paths.global_root))
        workspace = ConfigWorkspace(config=config, paths=paths, language_code='zh-CN', theme=theme)
        try:
            with patch.object(workspace, '_current_runtime_repair_context', return_value={
                'gpu_present': True,
                'torch_available': True,
                'torch_version': '2.10.0+cpu',
                'torch_cuda_build': '',
                'cuda_available': False,
                'gpu_probe_state': 'not-run',
                'gpu_probe_verified': False,
                'gpu_execution_state': 'not-run',
                'gpu_execution_verified': False,
            }), patch('omniclip_rag.ui_next_qt.config_workspace.runtime_component_status', return_value={
                'component_id': 'semantic-core',
                'status': 'ready',
                'ready': True,
                'missing_items': [],
                'installed_count': 7,
                'total_count': 7,
                'cleanup_patterns': tuple(),
                'profile': 'cuda',
                'actual_profile': 'cpu',
                'actual_torch_version': '2.10.0+cpu',
                'actual_torch_cuda_build': '',
            }), patch('omniclip_rag.ui_next_qt.config_workspace.runtime_component_usage', return_value={'disk_usage': '0 GB', 'download_usage': '0 GB'}):
                state = workspace._runtime_component_state('gpu-acceleration')

            self.assertFalse(state['ready'])
            self.assertEqual(state['status'], 'incomplete')
            self.assertEqual(state['profile'], 'cpu')
            self.assertIn(
                text('zh-CN', 'runtime_missing_gpu_registry_mismatch_cpu', version='2.10.0+cpu'),
                state['missing_items'],
            )
        finally:
            workspace.deleteLater()
            app.processEvents()

    def test_issue14_ui_distinguishes_cuda_installed_from_driver_unavailable(self) -> None:
        app = get_app()
        theme = build_theme('classic', 100, theme_mode='light')
        paths = ensure_data_paths(str(TEST_ROOT / 'data14b'), str(SAMPLE_ROOT))
        config = AppConfig(vault_path=str(SAMPLE_ROOT), data_root=str(paths.global_root))
        workspace = ConfigWorkspace(config=config, paths=paths, language_code='zh-CN', theme=theme)
        try:
            with patch.object(workspace, '_current_runtime_repair_context', return_value={
                'gpu_present': True,
                'torch_available': True,
                'torch_version': '2.10.0+cu128',
                'torch_cuda_build': '12.8',
                'torch_error': 'CUDA driver version is insufficient',
                'cuda_available': False,
                'gpu_probe_state': 'not-run',
                'gpu_probe_verified': False,
                'gpu_execution_state': 'not-run',
                'gpu_execution_verified': False,
            }), patch('omniclip_rag.ui_next_qt.config_workspace.runtime_component_status', return_value={
                'component_id': 'semantic-core',
                'status': 'ready',
                'ready': True,
                'missing_items': [],
                'installed_count': 7,
                'total_count': 7,
                'cleanup_patterns': tuple(),
                'profile': 'cuda',
                'actual_profile': 'cuda',
                'actual_torch_version': '2.10.0+cu128',
                'actual_torch_cuda_build': '12.8',
            }), patch('omniclip_rag.ui_next_qt.config_workspace.runtime_component_usage', return_value={'disk_usage': '0 GB', 'download_usage': '0 GB'}):
                state = workspace._runtime_component_state('gpu-acceleration')

            self.assertFalse(state['ready'])
            expected = text(
                'zh-CN',
                'runtime_missing_gpu_cuda_device_unavailable',
                version='2.10.0+cu128',
                detail='CUDA driver version is insufficient',
            )
            self.assertIn(expected, state['missing_items'])
            self.assertNotIn(text('zh-CN', 'runtime_missing_gpu_semantic_profile_cpu'), state['missing_items'])
        finally:
            workspace.deleteLater()
            app.processEvents()

    # ------------------------------------------------------------------
    # Issue #13: Download log tailing must never hijack active tab
    # ------------------------------------------------------------------
    def test_issue13_download_log_updates_never_emit_show_query_log_requested(self) -> None:
        app = get_app()
        theme = build_theme('classic', 100, theme_mode='light')
        paths = ensure_data_paths(str(TEST_ROOT / 'data13'), str(SAMPLE_ROOT))
        config = AppConfig(vault_path=str(SAMPLE_ROOT), data_root=str(paths.global_root))
        workspace = ConfigWorkspace(config=config, paths=paths, language_code='zh-CN', theme=theme)
        try:
            focus_requests: list[bool] = []
            logged_lines: list[str] = []
            status_lines: list[str] = []
            workspace.showQueryLogRequested.connect(lambda: focus_requests.append(True))
            workspace.logMessageAdded.connect(logged_lines.append)
            workspace.statusMessageChanged.connect(status_lines.append)

            log_file = TEST_ROOT / 'download.log'
            log_file.write_text('[2026-12-17 10:00:00] 正在下载 BAAI/bge-m3\n', encoding='utf-8')
            state = _DownloadTaskState(
                label_key='bootstrap_button',
                kind='model',
                repo_id='BAAI/bge-m3',
                config=config,
                paths=paths,
                target_dir=TEST_ROOT / 'target',
                hf_home_dir=TEST_ROOT / 'hf',
                repo_cache_dir=TEST_ROOT / 'cache',
                requested_source='mirror',
                active_source='mirror',
                log_path=log_file,
                pid_path=TEST_ROOT / 'download.pid',
                result_path=TEST_ROOT / 'download.result.json',
                terminal_title='Download',
                start_message='Starting download',
                local_files_only=False,
                on_success=None,
                on_failure=None,
                success_payload_builder=lambda: {},
                started_at=time.monotonic(),
                last_sample_at=time.monotonic(),
                last_progress_at=time.monotonic(),
                last_material_progress_at=time.monotonic(),
            )

            # Simulate multiple download heartbeat and progress polling cycles.
            self.assertTrue(workspace._tail_download_log_updates(state))
            with log_file.open('a', encoding='utf-8') as handle:
                handle.write('[2026-12-17 10:00:05] 下载心跳：已下载 120 MB\n')
            self.assertFalse(workspace._tail_download_log_updates(state))
            with log_file.open('a', encoding='utf-8') as handle:
                handle.write('[2026-12-17 10:00:10] 下载心跳：已下载 240 MB\n')
            self.assertFalse(workspace._tail_download_log_updates(state))

            self.assertEqual(focus_requests, [])
            self.assertEqual(len(logged_lines), 3)
            self.assertIn('下载心跳：已下载 240 MB', status_lines[-1])

            # Explicit user click to view activity log still navigates normally.
            workspace._on_preflight_notice_link('logs')
            self.assertEqual(len(focus_requests), 1)
        finally:
            workspace.deleteLater()
            app.processEvents()

    # ------------------------------------------------------------------
    # Issue #17: Knowledge base index status aggregates active sources
    # ------------------------------------------------------------------
    def test_issue17_overview_index_chip_reflects_pdf_tika_empty_and_mixed_states(self) -> None:
        app = get_app()
        theme = build_theme('classic', 100, theme_mode='light')
        paths = ensure_data_paths(str(TEST_ROOT / 'data17'), str(SAMPLE_ROOT))
        config = AppConfig(vault_path=str(SAMPLE_ROOT), data_root=str(paths.global_root), vector_backend='lancedb')
        workspace = ConfigWorkspace(config=config, paths=paths, language_code='zh-CN', theme=theme)
        try:
            pdf_dir = TEST_ROOT / 'pdfs'
            pdf_dir.mkdir(parents=True, exist_ok=True)
            # 1) PDF-only user: Markdown has 0 files / 0 chunks + vector_table_ready=False, PDF has 34 ready docs.
            workspace._status_snapshot = {
                'stats': {'files': 0, 'chunks': 0, 'refs': 0},
                'index_state': 'ready',
                'index_ready': True,
                'vector_table_ready': False,
            }
            workspace._extension_state.pdf_config.enabled = True
            workspace._extension_state.pdf_config.source_directories = [
                ExtensionSourceDirectory(path=str(pdf_dir), state=ExtensionDirectoryState.ENABLED, selected=True)
            ]
            workspace._extension_state.snapshot.pdf.index_state = ExtensionIndexState.READY
            workspace._extension_state.snapshot.pdf.indexed_document_count = 34
            workspace._extension_state.snapshot.pdf.query_ready = True
            workspace._extension_state.snapshot.pdf.vector_ready = True
            workspace._refresh_overview_chips()
            self.assertEqual(workspace.index_chip.text(), text('zh-CN', 'index_pdf_ready_count', count=34))
            self.assertNotEqual(workspace.index_chip.text(), text('zh-CN', 'index_ready_semantic_missing'))
            self.assertIn('34', workspace.index_chip.toolTip())

            # 2) Empty Markdown index with no extensions enabled -> index_empty, no semantic-missing warning.
            workspace._extension_state.pdf_config.enabled = False
            workspace._refresh_overview_chips()
            self.assertEqual(workspace.index_chip.text(), text('zh-CN', 'index_empty'))
            self.assertFalse(workspace._semantic_vector_rebuild_needed(config, workspace._status_snapshot))

            # 3) Tika-only ready -> Tika ready with doc count.
            workspace._extension_state.tika_config.enabled = True
            workspace._extension_state.tika_config.source_directories = [
                ExtensionSourceDirectory(path=str(pdf_dir), state=ExtensionDirectoryState.ENABLED, selected=True)
            ]
            workspace._extension_state.snapshot.tika.index_state = ExtensionIndexState.READY
            workspace._extension_state.snapshot.tika.indexed_document_count = 12
            workspace._extension_state.snapshot.tika.query_ready = True
            workspace._extension_state.snapshot.tika.vector_ready = True
            workspace._refresh_overview_chips()
            self.assertEqual(workspace.index_chip.text(), text('zh-CN', 'index_tika_ready_count', count=12))

            # 4) Mixed: Markdown ready with data + Tika has error -> partial unready.
            workspace._status_snapshot = {
                'stats': {'files': 5, 'chunks': 20, 'refs': 0},
                'index_state': 'ready',
                'index_ready': True,
                'vector_table_ready': True,
            }
            workspace._extension_state.snapshot.tika.index_state = ExtensionIndexState.ERROR
            workspace._extension_state.snapshot.tika.last_error = 'tika failed'
            workspace._refresh_overview_chips()
            self.assertEqual(workspace.index_chip.text(), text('zh-CN', 'index_partial_unready'))

            # 5) Building state -> index_building.
            workspace._extension_state.snapshot.tika.index_state = ExtensionIndexState.BUILDING
            workspace._extension_state.snapshot.tika.last_error = ''
            workspace._extension_state.snapshot.tika.build_in_progress = True
            workspace._refresh_overview_chips()
            self.assertEqual(workspace.index_chip.text(), text('zh-CN', 'index_building'))

            # 6) PDF ready with 34 docs, vector backend enabled, but PDF vector_ready=False -> semantic missing warning.
            workspace._extension_state.tika_config.enabled = False
            workspace._extension_state.snapshot.tika.build_in_progress = False
            workspace._status_snapshot = {
                'stats': {'files': 0, 'chunks': 0, 'refs': 0},
                'index_state': 'ready',
                'index_ready': True,
                'vector_table_ready': False,
            }
            workspace._extension_state.pdf_config.enabled = True
            workspace._extension_state.snapshot.pdf.index_state = ExtensionIndexState.READY
            workspace._extension_state.snapshot.pdf.indexed_document_count = 34
            workspace._extension_state.snapshot.pdf.query_ready = True
            workspace._extension_state.snapshot.pdf.vector_ready = False
            workspace._refresh_overview_chips()
            self.assertEqual(workspace.index_chip.text(), text('zh-CN', 'index_pdf_ready_semantic_missing'))

            # 7) Same PDF (vector_ready=False), but vector backend disabled (lexical-only) -> ready with count!
            workspace.backend_combo.setCurrentText('disabled')
            workspace._refresh_overview_chips()
            self.assertEqual(workspace.index_chip.text(), text('zh-CN', 'index_pdf_ready_count', count=34))
            workspace.backend_combo.setCurrentText('lancedb')

            # 8) Tika ready with 12 docs, vector backend enabled, but Tika vector_ready=False -> semantic missing warning.
            workspace._extension_state.pdf_config.enabled = False
            workspace._extension_state.tika_config.enabled = True
            workspace._extension_state.snapshot.tika.index_state = ExtensionIndexState.READY
            workspace._extension_state.snapshot.tika.indexed_document_count = 12
            workspace._extension_state.snapshot.tika.query_ready = True
            workspace._extension_state.snapshot.tika.vector_ready = False
            workspace._refresh_overview_chips()
            self.assertEqual(workspace.index_chip.text(), text('zh-CN', 'index_tika_ready_semantic_missing'))

            # 9) Markdown ready with data, while enabled+configured PDF is NOT_BUILT -> partial unready!
            workspace._extension_state.tika_config.enabled = False
            workspace._status_snapshot = {
                'stats': {'files': 5, 'chunks': 20, 'refs': 0},
                'index_state': 'ready',
                'index_ready': True,
                'vector_table_ready': True,
            }
            workspace._extension_state.pdf_config.enabled = True
            workspace._extension_state.snapshot.pdf.index_state = ExtensionIndexState.NOT_BUILT
            workspace._extension_state.snapshot.pdf.indexed_document_count = 0
            workspace._extension_state.snapshot.pdf.query_ready = False
            workspace._extension_state.snapshot.pdf.vector_ready = False
            workspace._refresh_overview_chips()
            self.assertEqual(workspace.index_chip.text(), text('zh-CN', 'index_partial_unready'))
        finally:
            workspace.deleteLater()
            app.processEvents()

    # ------------------------------------------------------------------
    # Issue #15: Multi-theme checkbox contrast & scaling
    # ------------------------------------------------------------------
    def test_issue15_all_themes_meet_checkbox_contrast_and_scaling(self) -> None:
        app = get_app()
        for family in THEME_FAMILY_ORDER:
            for mode in ('light', 'dark'):
                theme = build_theme(family, 100, theme_mode=mode)
                colors = theme.colors
                for surface in ('card', 'tree_bg', 'table_alt', 'input_bg'):
                    ratio = color_contrast_ratio(colors['checkbox_border'], colors[surface])
                    self.assertGreaterEqual(ratio, 3.5, msg=f'{family}-{mode} border vs {surface}: {ratio:.2f}')
                selected_ratio = color_contrast_ratio(colors['checkbox_border_selected'], colors['select'])
                self.assertGreaterEqual(selected_ratio, 3.8, msg=f'{family}-{mode} selected border: {selected_ratio:.2f}')
                check_ratio = color_contrast_ratio(colors['checkbox_check_fg'], colors['checkbox_checked_bg'])
                self.assertGreaterEqual(check_ratio, 4.5, msg=f'{family}-{mode} check contrast: {check_ratio:.2f}')

        # Verify indicator size scales monotonically across 100/125/150/200%.
        extents: list[int] = []
        for scale_pct in (100, 125, 150, 200):
            theme = build_theme('classic', scale_pct, theme_mode='dark')
            apply_application_style(app, theme)
            extents.append(app.style().pixelMetric(QtWidgets.QStyle.PixelMetric.PM_IndicatorWidth))
        self.assertEqual(extents, sorted(extents))
        self.assertGreater(extents[-1], extents[0])

    # ------------------------------------------------------------------
    # Issue #16: Query result -> Full Context precise jump linkage
    # ------------------------------------------------------------------
    def test_issue16_context_follows_clicked_and_selected_results_precisely(self) -> None:
        app = get_app()
        theme = build_theme('classic', 100, theme_mode='light')
        paths = ensure_data_paths(str(TEST_ROOT / 'data16'), str(SAMPLE_ROOT))
        config = AppConfig(vault_path=str(SAMPLE_ROOT), data_root=str(paths.global_root))
        workspace = QueryWorkspace(config=config, paths=paths, language_code='zh-CN', theme=theme)
        try:
            # Build hits covering:
            # - Two distinct fragments in the SAME document (Doc Alpha)
            # - A duplicate/covered hit in Doc Alpha that deduplicates into fragment 1
            # - Another document (Doc Beta) containing identical text to verify mapping is NOT text-search based
            # - A third document from a PDF source
            long_filler = '\n'.join(f'填充行 {i}' for i in range(1, 20))
            hit_a1 = _make_hit(
                chunk_id='a1',
                title='Doc Alpha',
                source_path='notes/alpha.md',
                display_text=f'Alpha 第一段\n{long_filler}',
                anchor='Part 1',
                score=95.0,
                vault_path='D:/vault-a',
            )
            hit_a1_dup = _make_hit(
                chunk_id='a1_dup',
                title='Doc Alpha',
                source_path='notes/alpha.md',
                display_text='Alpha 第一段',
                anchor='Part 1 dup',
                score=92.0,
                vault_path='D:/vault-a',
            )
            hit_a2 = _make_hit(
                chunk_id='a2',
                title='Doc Alpha',
                source_path='notes/alpha.md',
                display_text=f'Alpha 第二段\n{long_filler}',
                anchor='Part 2',
                score=90.0,
                vault_path='D:/vault-a',
            )
            hit_b1 = _make_hit(
                chunk_id='b1',
                title='Doc Beta',
                source_path='notes/beta.md',
                display_text=f'Alpha 第二段\n{long_filler}',  # Same text as hit_a2, different document!
                anchor='Beta Section',
                score=85.0,
                vault_path='D:/vault-b',
            )
            hit_pdf = _make_hit(
                chunk_id='pdf1',
                title='Report.pdf',
                source_path='docs/report.pdf',
                display_text='PDF 第三页核心结论',
                anchor='Page 3',
                score=80.0,
                vault_path='D:/pdfs',
                source_family='pdf',
            )
            hits = [hit_a1, hit_a1_dup, hit_a2, hit_b1, hit_pdf]

            # Verify compose_context_pack_text output text is clean and unchanged in format.
            sections: list[dict[str, object]] = []
            pack_text = OmniClipService.compose_context_pack_text('测试', hits, sections=sections)
            self.assertIn('# 笔记名：Doc Alpha', pack_text)
            self.assertIn('# 笔记名：Doc Beta', pack_text)
            self.assertIn('# 笔记名：Report.pdf', pack_text)
            self.assertEqual(len(sections), 3)

            workspace._current_query_text = '测试'
            workspace.results_model.set_results(hits)
            workspace._rebuild_context_view()

            # Switch to Full Context tab.
            workspace.detail_tabs.setCurrentWidget(workspace.context_panel)

            # Verify every hit has a mapped target, including deduplicated hit_a1_dup -> hit_a1's line!
            t_a1 = workspace._context_hit_targets[result_key(hit_a1)]
            t_a1_dup = workspace._context_hit_targets[result_key(hit_a1_dup)]
            t_a2 = workspace._context_hit_targets[result_key(hit_a2)]
            t_b1 = workspace._context_hit_targets[result_key(hit_b1)]
            t_pdf = workspace._context_hit_targets[result_key(hit_pdf)]
            self.assertEqual(t_a1['line'], t_a1_dup['line'])
            self.assertGreater(t_a2['line'], t_a1['line'])
            self.assertGreater(t_b1['line'], t_a2['line'])
            self.assertGreater(t_pdf['line'], t_b1['line'])

            scrolled_lines: list[int] = []
            with patch.object(workspace.context_panel, 'scroll_to_line', side_effect=scrolled_lines.append), \
                 patch.object(workspace, '_rebuild_context_view', side_effect=AssertionError('clicking row must not rebuild context')):
                # Click row 2 (hit_a2 in Doc Alpha) -> jumps to fragment 2 of Doc Alpha.
                workspace._handle_table_clicked(workspace.results_model.index(2, QueryResultsTableModel.COLUMN_TITLE))
                self.assertEqual(scrolled_lines[-1], t_a2['line'])
                self.assertEqual(workspace.context_jump_combo.currentIndex(), 0)

                # Click row 3 (hit_b1 in Doc Beta, identical text!) -> jumps to Doc Beta's line, NOT Doc Alpha's!
                workspace._handle_table_clicked(workspace.results_model.index(3, QueryResultsTableModel.COLUMN_TITLE))
                self.assertEqual(scrolled_lines[-1], t_b1['line'])
                self.assertEqual(workspace.context_jump_combo.currentIndex(), 1)

                # Click row 4 (PDF hit) -> jumps to PDF section.
                workspace._handle_table_clicked(workspace.results_model.index(4, QueryResultsTableModel.COLUMN_TITLE))
                self.assertEqual(scrolled_lines[-1], t_pdf['line'])
                self.assertEqual(workspace.context_jump_combo.currentIndex(), 2)

                # Click already-selected row 4 again -> re-scrolls to PDF section.
                workspace._handle_table_clicked(workspace.results_model.index(4, QueryResultsTableModel.COLUMN_TITLE))
                self.assertEqual(scrolled_lines[-1], t_pdf['line'])
                self.assertEqual(len(scrolled_lines), 4)

                # Programmatic selection restore must NOT jump context.
                workspace._restore_selection_by_chunk_id(result_key(hit_a1))
                self.assertEqual(len(scrolled_lines), 4)

                # When Preview tab is active, clicking row does NOT jump context.
                workspace.detail_tabs.setCurrentWidget(workspace.preview_panel)
                workspace._handle_table_clicked(workspace.results_model.index(0, QueryResultsTableModel.COLUMN_TITLE))
                self.assertEqual(len(scrolled_lines), 4)

            # Uncheck hit_pdf via checkbox column -> must NOT auto-recheck when clicked later, and emits hint.
            workspace.detail_tabs.setCurrentWidget(workspace.context_panel)
            workspace._handle_table_clicked(workspace.results_model.index(4, QueryResultsTableModel.COLUMN_INCLUDE))
            self.assertNotIn(result_key(hit_pdf), workspace._context_hit_targets)
            status_hints: list[str] = []
            workspace.statusMessageChanged.connect(status_hints.append)
            workspace._handle_table_clicked(workspace.results_model.index(4, QueryResultsTableModel.COLUMN_TITLE))
            self.assertEqual(
                workspace.results_model.data(
                    workspace.results_model.index(4, QueryResultsTableModel.COLUMN_INCLUDE),
                    QtCore.Qt.ItemDataRole.CheckStateRole,
                ),
                QtCore.Qt.CheckState.Unchecked,
            )
            self.assertTrue(any('Report.pdf' in msg for msg in status_hints))
        finally:
            workspace.deleteLater()
            app.processEvents()


if __name__ == '__main__':
    unittest.main()
