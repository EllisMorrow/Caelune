import asyncio
import contextlib
import importlib
import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from omniclip_rag import __version__
from omniclip_rag.__main__ import main as cli_main
from omniclip_rag.app_logging import shutdown_logging
from omniclip_rag.config import AppConfig, ensure_data_paths, save_config
from omniclip_rag.app_entry.mcp import main as mcp_entry_main, run_mcp_selfcheck
from omniclip_rag.extensions.models import ExtensionIndexState
from omniclip_rag.extensions.paths import build_extension_data_paths
from omniclip_rag.extensions.registry import ExtensionRegistry
from omniclip_rag.headless.bootstrap import HeadlessContext, RuntimeBundle
from omniclip_rag.mcp.core import MCP_READ_TOOL, MCP_SEARCH_TOOL, MCP_STATUS_TOOL, OmniClipMcpApplication
from omniclip_rag.models import ChunkRecord, ParsedFile, QueryInsights, QueryResult, SearchHit
from omniclip_rag.service import OmniClipService
from omniclip_rag.storage import MetadataStore


ROOT = Path(__file__).resolve().parents[1]
TEST_ROOT = ROOT / '.tmp' / 'test_mcp'


class _FakeService:
    def __init__(self, *, config: AppConfig, paths, status_payload: dict[str, object], query_result: QueryResult | None = None) -> None:
        self.config = config
        self.paths = paths
        self._status_payload = dict(status_payload)
        self._query_result = query_result
        self.query_calls: list[dict[str, object]] = []

    def status_snapshot(self) -> dict[str, object]:
        return dict(self._status_payload)

    def query(self, query_text: str, **kwargs) -> QueryResult:
        self.query_calls.append({'query_text': query_text, **kwargs})
        if self._query_result is None:
            raise RuntimeError('query should not have been called')
        return self._query_result

    def _index_trace_metadata(self) -> dict[str, object]:
        return {'index_generation_id': 'index-generation:test123'}

    @staticmethod
    def _normalize_query_families(allowed_families) -> set[str]:
        supported = {'markdown', 'pdf', 'tika'}
        if allowed_families is None:
            return set(supported)
        normalized = {str(item).strip().lower() for item in allowed_families if str(item).strip()}
        return {item for item in normalized if item in supported}

    def close(self) -> None:
        return None


def _make_context(*, query_allowed: bool = True, query_result: QueryResult | None = None):
    data_paths = ensure_data_paths(str(TEST_ROOT / 'data'))
    config = AppConfig(vault_path='', data_root=str(data_paths.global_root), vector_backend='lancedb', vector_device='cpu')
    status_payload = {
        'query_allowed': query_allowed,
        'query_available_families': ['markdown', 'pdf', 'tika'] if query_allowed else [],
        'pending_rebuild': None,
        'index_state': 'ready' if query_allowed else 'missing',
        'index_ready': query_allowed,
        'snapshot_id': 'index-generation:test123',
    }
    service = _FakeService(config=config, paths=data_paths, status_payload=status_payload, query_result=query_result)
    bundle = SimpleNamespace(config=config, paths=data_paths, language_code='zh-CN', theme_code='system', scale_percent=100)
    return SimpleNamespace(bundle=bundle, service=service, applied_components=(), close=service.close)


class McpTests(unittest.TestCase):
    def tearDown(self) -> None:
        if TEST_ROOT.exists():
            shutil.rmtree(TEST_ROOT, ignore_errors=True)

    def test_mcp_entry_import_does_not_import_qt(self) -> None:
        removed: dict[str, object] = {}
        target_prefixes = ('PySide6', 'omniclip_rag.ui_next_qt')
        target_names = {'omniclip_rag.app_entry.mcp'}
        for name in list(sys.modules):
            if name in target_names or any(name.startswith(prefix) for prefix in target_prefixes):
                module = sys.modules.pop(name, None)
                if module is not None:
                    removed[name] = module
        try:
            importlib.import_module('omniclip_rag.app_entry.mcp')
            self.assertFalse(any(name.startswith('PySide6') for name in sys.modules))
            self.assertFalse(any(name.startswith('omniclip_rag.ui_next_qt') for name in sys.modules))
        finally:
            for name in list(sys.modules):
                if name in removed:
                    sys.modules.pop(name, None)
            sys.modules.update(removed)

    def test_mcp_initialize_reports_caelune_release_version(self) -> None:
        app = OmniClipMcpApplication(_make_context())
        options = app.server._mcp_server.create_initialization_options()
        self.assertEqual(options.server_name, 'Caelune MCP Server')
        self.assertEqual(options.server_version, __version__)

    def test_status_tool_schema_is_read_only(self) -> None:
        context = _make_context()
        app = OmniClipMcpApplication(context)
        with patch('omniclip_rag.mcp.core.inspect_runtime_environment', return_value={'runtime_complete': True, 'active_runtime_dir': Path('D:/runtime'), 'preferred_runtime_dir': Path('D:/runtime')}), \
             patch('omniclip_rag.mcp.core.detect_acceleration', return_value={'torch_available': True, 'sentence_transformers_available': True, 'cuda_available': False}), \
             patch('omniclip_rag.mcp.core.is_local_model_ready', return_value=True), \
             patch('omniclip_rag.mcp.core.runtime_dependency_issue', return_value=''):
            tools = asyncio.run(app.server.list_tools())
        names = {tool.name: tool for tool in tools}
        self.assertIn(MCP_STATUS_TOOL, names)
        self.assertIn(MCP_SEARCH_TOOL, names)
        self.assertTrue(names[MCP_STATUS_TOOL].annotations.readOnlyHint)
        self.assertFalse(names[MCP_STATUS_TOOL].annotations.destructiveHint)
        self.assertTrue(names[MCP_STATUS_TOOL].annotations.idempotentHint)
        self.assertFalse(names[MCP_STATUS_TOOL].annotations.openWorldHint)

    def test_search_tool_returns_structured_content_and_text(self) -> None:
        hit = SearchHit(
            score=0.82,
            title='笔记样本',
            anchor='思维方式',
            source_path='pages/笔记样本.md',
            rendered_text='我的思维方式是先分析再行动。',
            chunk_id='chunk-1',
            display_text='我的思维方式是先分析再行动。',
            preview_text='我的思维方式是先分析再行动。',
            source_family='markdown',
            source_kind='markdown',
            source_label='Markdown · 笔记样本.md',
        )
        result = QueryResult(
            hits=[hit],
            context_text='context',
            insights=QueryInsights(runtime_warnings=('markdown_vector_cpu_ready',), query_stage={}),
        )
        context = _make_context(query_result=result)
        app = OmniClipMcpApplication(context)
        with patch('omniclip_rag.mcp.core.inspect_runtime_environment', return_value={'runtime_complete': True, 'active_runtime_dir': Path('D:/runtime'), 'preferred_runtime_dir': Path('D:/runtime')}), \
             patch('omniclip_rag.mcp.core.detect_acceleration', return_value={'torch_available': True, 'sentence_transformers_available': True, 'cuda_available': False}), \
             patch('omniclip_rag.mcp.core.is_local_model_ready', return_value=True), \
             patch('omniclip_rag.mcp.core.runtime_dependency_issue', return_value=''):
            payload = asyncio.run(app.server.call_tool(MCP_SEARCH_TOOL, {'query': '我的思维'}))
        self.assertFalse(payload.isError)
        self.assertEqual(payload.structuredContent['query'], '我的思维')
        self.assertEqual(payload.structuredContent['returned'], 1)
        self.assertEqual(payload.structuredContent['results'][0]['source_label'], 'Markdown · 笔记样本.md')
        self.assertIn('Markdown · 笔记样本.md', payload.content[0].text)
        self.assertFalse(context.service.query_calls[0]['export_result'])

    def test_search_tool_backfills_missing_source_label(self) -> None:
        hit = SearchHit(
            score=0.7,
            title='资本家',
            anchor='我的想法',
            source_path='pages/资本家.md',
            rendered_text='我的想法',
            chunk_id='chunk-source-label',
            display_text='我的想法',
            preview_text='我的想法',
            source_family='markdown',
            source_kind='markdown',
            source_label='',
        )
        result = QueryResult(hits=[hit], context_text='context', insights=QueryInsights())
        context = _make_context(query_result=result)
        app = OmniClipMcpApplication(context)
        with patch('omniclip_rag.mcp.core.inspect_runtime_environment', return_value={'runtime_complete': True, 'active_runtime_dir': Path('D:/runtime'), 'preferred_runtime_dir': Path('D:/runtime')}), \
             patch('omniclip_rag.mcp.core.detect_acceleration', return_value={'torch_available': True, 'sentence_transformers_available': True, 'cuda_available': False}), \
             patch('omniclip_rag.mcp.core.is_local_model_ready', return_value=True), \
             patch('omniclip_rag.mcp.core.runtime_dependency_issue', return_value=''):
            payload = asyncio.run(app.server.call_tool(MCP_SEARCH_TOOL, {'query': '我的想法'}))
        self.assertFalse(payload.isError)
        self.assertEqual(payload.structuredContent['results'][0]['source_label'], 'Markdown · 资本家')

    def test_search_tool_marks_lexical_degradation(self) -> None:
        hit = SearchHit(
            score=0.55,
            title='降级笔记',
            anchor='段落',
            source_path='pages/降级笔记.md',
            rendered_text='降级后仍然返回字面结果。',
            chunk_id='chunk-2',
            display_text='降级后仍然返回字面结果。',
            preview_text='降级后仍然返回字面结果。',
            source_family='markdown',
            source_kind='markdown',
            source_label='Markdown · 降级笔记.md',
        )
        result = QueryResult(
            hits=[hit],
            context_text='context',
            insights=QueryInsights(
                runtime_warnings=('markdown_vector_runtime_unavailable',),
                query_stage={'fallback_reason': 'vector_runtime_unavailable'},
            ),
        )
        context = _make_context(query_result=result)
        app = OmniClipMcpApplication(context)
        with patch('omniclip_rag.mcp.core.inspect_runtime_environment', return_value={'runtime_complete': False, 'runtime_missing_items': ['sentence-transformers'], 'active_runtime_dir': Path('D:/runtime'), 'preferred_runtime_dir': Path('D:/runtime')}), \
             patch('omniclip_rag.mcp.core.detect_acceleration', return_value={'torch_available': False, 'sentence_transformers_available': False, 'cuda_available': False}), \
             patch('omniclip_rag.mcp.core.is_local_model_ready', return_value=False), \
             patch('omniclip_rag.mcp.core.runtime_dependency_issue', return_value='runtime missing'):
            payload = asyncio.run(app.server.call_tool(MCP_SEARCH_TOOL, {'query': '我的思维'}))
        self.assertFalse(payload.isError)
        self.assertTrue(payload.structuredContent['degraded'])
        self.assertEqual(payload.structuredContent['effective_mode'], 'lexical_only')

    def test_search_tool_marks_backend_disabled_as_degraded(self) -> None:
        hit = SearchHit(
            score=0.6,
            title='后端关闭',
            anchor='段落',
            source_path='pages/backend-disabled.md',
            rendered_text='当前只走字面检索。',
            chunk_id='chunk-backend-disabled',
            display_text='当前只走字面检索。',
            preview_text='当前只走字面检索。',
            source_family='markdown',
            source_kind='markdown',
            source_label='Markdown · backend-disabled.md',
        )
        result = QueryResult(
            hits=[hit],
            context_text='context',
            insights=QueryInsights(
                runtime_warnings=('markdown_vector_backend_disabled',),
                query_stage={'fallback_reason': 'vector_backend_disabled'},
            ),
        )
        context = _make_context(query_result=result)
        context.bundle.config = replace(context.bundle.config, vector_backend='disabled')
        context.service.config = context.bundle.config
        app = OmniClipMcpApplication(context)
        with patch('omniclip_rag.mcp.core.inspect_runtime_environment', return_value={'runtime_complete': True, 'runtime_missing_items': [], 'active_runtime_dir': Path('D:/runtime'), 'preferred_runtime_dir': Path('D:/runtime')}), \
             patch('omniclip_rag.mcp.core.detect_acceleration', return_value={'torch_available': True, 'sentence_transformers_available': True, 'cuda_available': False}), \
             patch('omniclip_rag.mcp.core.is_local_model_ready', return_value=True), \
             patch('omniclip_rag.mcp.core.runtime_dependency_issue', return_value=''):
            payload = asyncio.run(app.server.call_tool(MCP_SEARCH_TOOL, {'query': '我的思维'}))
        self.assertFalse(payload.isError)
        self.assertTrue(payload.structuredContent['degraded'])
        self.assertEqual(payload.structuredContent['effective_mode'], 'lexical_only')
        self.assertIn('markdown_vector_backend_disabled', payload.structuredContent['warnings'])

    def test_search_tool_respects_top_k_and_snippet_limit(self) -> None:
        hits = [
            SearchHit(
                score=0.9 - index * 0.1,
                title=f'Note {index}',
                anchor='Anchor',
                source_path=f'pages/note-{index}.md',
                rendered_text='这是一个很长的片段内容 ' * 20,
                chunk_id=f'chunk-{index}',
                display_text='这是一个很长的片段内容 ' * 20,
                preview_text='这是一个很长的片段内容 ' * 20,
                source_family='markdown',
                source_kind='markdown',
                source_label=f'Markdown · note-{index}.md',
            )
            for index in range(3)
        ]
        result = QueryResult(hits=hits, context_text='context', insights=QueryInsights())
        context = _make_context(query_result=result)
        app = OmniClipMcpApplication(context)
        with patch('omniclip_rag.mcp.core.inspect_runtime_environment', return_value={'runtime_complete': True, 'active_runtime_dir': Path('D:/runtime'), 'preferred_runtime_dir': Path('D:/runtime')}), \
             patch('omniclip_rag.mcp.core.detect_acceleration', return_value={'torch_available': True, 'sentence_transformers_available': True, 'cuda_available': False}), \
             patch('omniclip_rag.mcp.core.is_local_model_ready', return_value=True), \
             patch('omniclip_rag.mcp.core.runtime_dependency_issue', return_value=''):
            payload = asyncio.run(app.server.call_tool(MCP_SEARCH_TOOL, {'query': '长片段', 'top_k': 2, 'max_snippet_chars': 90}))
        self.assertFalse(payload.isError)
        self.assertEqual(payload.structuredContent['returned'], 2)
        self.assertLessEqual(len(payload.structuredContent['results'][0]['snippet']), 90)

    def test_search_tool_returns_index_not_ready_error(self) -> None:
        context = _make_context(query_allowed=False, query_result=None)
        app = OmniClipMcpApplication(context)
        with patch('omniclip_rag.mcp.core.inspect_runtime_environment', return_value={'runtime_complete': False, 'runtime_missing_items': [], 'active_runtime_dir': Path('D:/runtime'), 'preferred_runtime_dir': Path('D:/runtime')}), \
             patch('omniclip_rag.mcp.core.detect_acceleration', return_value={'torch_available': False, 'sentence_transformers_available': False, 'cuda_available': False}), \
             patch('omniclip_rag.mcp.core.is_local_model_ready', return_value=False), \
             patch('omniclip_rag.mcp.core.runtime_dependency_issue', return_value='runtime missing'):
            payload = asyncio.run(app.server.call_tool(MCP_SEARCH_TOOL, {'query': '我的思维'}))
        self.assertTrue(payload.isError)
        self.assertEqual(payload.structuredContent['error_code'], 'index_not_ready')

    def test_selfcheck_persists_shared_payload(self) -> None:
        hit = SearchHit(
            score=0.88,
            title='Canary',
            anchor='Section',
            source_path='pages/canary.md',
            rendered_text='canary body',
            chunk_id='chunk-3',
            display_text='canary body',
            preview_text='canary body',
            source_family='markdown',
            source_kind='markdown',
            source_label='Markdown · canary.md',
        )
        result = QueryResult(hits=[hit], context_text='ctx', insights=QueryInsights())
        context = _make_context(query_result=result)
        app = OmniClipMcpApplication(context)
        with patch('omniclip_rag.mcp.core.inspect_runtime_environment', return_value={'runtime_complete': True, 'runtime_missing_items': [], 'active_runtime_dir': Path('D:/runtime'), 'preferred_runtime_dir': Path('D:/runtime')}), \
             patch('omniclip_rag.mcp.core.detect_acceleration', return_value={'torch_available': True, 'sentence_transformers_available': True, 'cuda_available': False}), \
             patch('omniclip_rag.mcp.core.is_local_model_ready', return_value=True), \
             patch('omniclip_rag.mcp.core.runtime_dependency_issue', return_value=''):
            payload = app.selfcheck_payload(query='我的思维')
        self.assertTrue(payload['ok'])
        self.assertTrue((context.bundle.paths.shared_root / 'mcp_selfcheck.json').exists())

    def test_run_mcp_selfcheck_writes_output_file(self) -> None:
        hit = SearchHit(
            score=0.88,
            title='Canary',
            anchor='Section',
            source_path='pages/canary.md',
            rendered_text='canary body',
            chunk_id='chunk-4',
            display_text='canary body',
            preview_text='canary body',
            source_family='markdown',
            source_kind='markdown',
            source_label='Markdown · canary.md',
        )
        result = QueryResult(hits=[hit], context_text='ctx', insights=QueryInsights())
        context = _make_context(query_result=result)
        output_path = TEST_ROOT / 'selfcheck.json'
        with patch('omniclip_rag.app_entry.mcp.create_headless_context', return_value=context), \
             patch('omniclip_rag.mcp.core.inspect_runtime_environment', return_value={'runtime_complete': True, 'runtime_missing_items': [], 'active_runtime_dir': Path('D:/runtime'), 'preferred_runtime_dir': Path('D:/runtime')}), \
             patch('omniclip_rag.mcp.core.detect_acceleration', return_value={'torch_available': True, 'sentence_transformers_available': True, 'cuda_available': False}), \
             patch('omniclip_rag.mcp.core.is_local_model_ready', return_value=True), \
             patch('omniclip_rag.mcp.core.runtime_dependency_issue', return_value=''):
            exit_code = run_mcp_selfcheck(data_root='', vault_path='', query='我的思维', output_path=str(output_path))
        self.assertEqual(exit_code, 0)
        payload = json.loads(output_path.read_text(encoding='utf-8'))
        self.assertTrue(payload['ok'])
        self.assertEqual(payload['query'], '我的思维')

    def test_run_stdio_prewarms_acceleration_on_windows_before_starting_server(self) -> None:
        context = _make_context()
        app = OmniClipMcpApplication(context)
        call_order: list[str] = []

        def fake_detect(*, force_refresh: bool = False):
            call_order.append(f'detect:{force_refresh}')
            return {'torch_available': True}

        def fake_server_run(*, transport: str = 'stdio') -> None:
            call_order.append(f'run:{transport}')

        with patch('omniclip_rag.mcp.core.os.name', 'nt'), \
             patch('omniclip_rag.mcp.core.inspect_runtime_environment', return_value={'runtime_exists': True}), \
             patch('omniclip_rag.mcp.core.detect_acceleration', side_effect=fake_detect), \
             patch.object(app.server, 'run', side_effect=fake_server_run):
            app.run_stdio()
        self.assertEqual(call_order, ['detect:False', 'run:stdio'])

        call_order.clear()
        with patch('omniclip_rag.mcp.core.os.name', 'nt'), \
             patch('omniclip_rag.mcp.core.inspect_runtime_environment', return_value={'runtime_exists': False}), \
             patch('omniclip_rag.mcp.core.detect_acceleration', side_effect=fake_detect), \
             patch.object(app.server, 'run', side_effect=fake_server_run):
            app.run_stdio()
        self.assertEqual(call_order, ['run:stdio'])

    def test_read_tool_schema_is_strictly_read_only(self) -> None:
        context = _make_context()
        app = OmniClipMcpApplication(context)
        tools = asyncio.run(app.server.list_tools())
        names = {tool.name: tool for tool in tools}
        self.assertIn(MCP_READ_TOOL, names)
        self.assertTrue(names[MCP_READ_TOOL].annotations.readOnlyHint)
        self.assertFalse(names[MCP_READ_TOOL].annotations.destructiveHint)
        self.assertTrue(names[MCP_READ_TOOL].annotations.idempotentHint)
        self.assertFalse(names[MCP_READ_TOOL].annotations.openWorldHint)

    def test_snippet_preserves_multiline_and_outline_indentation(self) -> None:
        hit = SearchHit(
            score=0.91,
            title='层级笔记',
            anchor='主主题',
            source_path='pages/hierarchy.md',
            rendered_text='- 主主题\n  - 子节点 A\n\n\n  - 子节点 B',
            chunk_id='chunk-indent',
            display_text='- 主主题\n  - 子节点 A\n\n\n  - 子节点 B',
            preview_text='- 主主题\n  - 子节点 A\n\n\n  - 子节点 B',
            source_family='markdown',
            source_kind='markdown',
            source_label='Markdown · hierarchy.md',
        )
        result = QueryResult(hits=[hit], context_text='ctx', insights=QueryInsights())
        app = OmniClipMcpApplication(_make_context(query_result=result))
        payload, is_error = app.search_payload(query='子节点')
        self.assertFalse(is_error)
        snippet = payload['results'][0]['snippet']
        self.assertIn('\n  - 子节点 A', snippet)
        self.assertNotIn('\n\n\n', snippet)
        self.assertTrue(payload['results'][0]['ref'].endswith(':chunk-indent'))

    def test_multi_vault_discovery_explicit_search_scoped_read_and_cli_json(self) -> None:
        root = Path(tempfile.mkdtemp(prefix='omniclip-mcp-v2-test-'))
        try:
            vault_a = root / 'VaultAlpha'
            vault_b = root / 'VaultBeta'
            vault_c = root / 'VaultUnindexed'
            for folder in (vault_a, vault_b, vault_c):
                folder.mkdir(parents=True, exist_ok=True)
            data_root = root / 'data'

            (vault_a / 'alpha.md').write_text(
                '- Alpha 交易策略 前置条件\n'
                '- Alpha 策略 核心复盘 秘诀 token: super-secret-value-123456\n'
                '- Alpha 策略 后续验证\n',
                encoding='utf-8',
            )
            (vault_b / 'research').mkdir()
            (vault_b / 'research' / 'beta.md').write_text(
                '# Beta 交易笔记\n\n第一段背景说明。\n\n## Beta 核心策略\n\nBeta 策略 验证记录 ' + ('细节补充 ' * 60) + '\n\n## 结尾总结\n\n收敛动作。\n',
                encoding='utf-8',
            )
            (vault_c / 'pending.md').write_text('- 未建库内容\n', encoding='utf-8')

            paths_a = ensure_data_paths(str(data_root), str(vault_a))
            cfg_a = AppConfig(
                vault_path=str(vault_a),
                vault_paths=[str(vault_a), str(vault_b), str(vault_c)],
                md_selected_vault_paths=[str(vault_a), str(vault_b)],
                data_root=str(paths_a.global_root),
                vector_backend='disabled',
                reranker_enabled=False,
            )
            save_config(cfg_a, paths_a)
            svc_a = OmniClipService(cfg_a, paths_a)
            try:
                svc_a.rebuild_index()
            finally:
                svc_a.close()

            paths_b = ensure_data_paths(str(data_root), str(vault_b))
            cfg_b = AppConfig(
                vault_path=str(vault_b),
                vault_paths=[str(vault_a), str(vault_b), str(vault_c)],
                data_root=str(paths_b.global_root),
                vector_backend='disabled',
                reranker_enabled=False,
            )
            svc_b = OmniClipService(cfg_b, paths_b)
            try:
                svc_b.rebuild_index()
            finally:
                svc_b.close()

            service = OmniClipService(cfg_a, paths_a)
            try:
                bundle = RuntimeBundle(config=cfg_a, paths=paths_a, language_code='zh-CN', theme_code='system', scale_percent=100)
                app = OmniClipMcpApplication(HeadlessContext(bundle=bundle, service=service))

                # 1) status lists all configured vaults with ready/stats metadata
                status = app.status_payload()
                vaults_by_name = {item['name']: item for item in status['vaults']}
                self.assertEqual(set(vaults_by_name.keys()), {'VaultAlpha', 'VaultBeta', 'VaultUnindexed'})
                self.assertTrue(vaults_by_name['VaultAlpha']['is_active'])
                self.assertTrue(vaults_by_name['VaultAlpha']['query_ready'])
                self.assertTrue(vaults_by_name['VaultBeta']['query_ready'])
                self.assertFalse(vaults_by_name['VaultUnindexed']['query_ready'])
                self.assertEqual(vaults_by_name['VaultBeta']['files'], 1)
                self.assertGreater(vaults_by_name['VaultBeta']['chunks'], 0)

                # 2) default search WITHOUT vaults stays single-vault (VaultAlpha only)
                default_search, default_err = app.search_payload(query='策略', top_k=5)
                self.assertFalse(default_err)
                self.assertTrue(default_search['results'])
                self.assertEqual({item['vault_name'] for item in default_search['results']}, {'VaultAlpha'})

                # 3) explicit multi-vault search returns both ready vaults + warnings for unready/unknown
                multi_search, multi_err = app.search_payload(
                    query='策略',
                    vaults=['VaultAlpha', 'VaultBeta', 'VaultUnindexed', 'MissingVault'],
                    top_k=6,
                )
                self.assertFalse(multi_err)
                hit_vaults = {item['vault_name'] for item in multi_search['results']}
                self.assertEqual(hit_vaults, {'VaultAlpha', 'VaultBeta'})
                self.assertIn('vault_not_found:MissingVault', multi_search['warnings'])
                self.assertTrue(any(w.startswith('vault_not_ready:') for w in multi_search['warnings']))

                self.assertTrue(all(item['timing_ms']['query'] >= 0 for item in multi_search['searched_vaults']))
                found = asyncio.run(app.server.call_tool('omniclip.find_documents', {
                    'query': 'research/beta.md', 'vaults': ['all'],
                }))
                self.assertFalse(found.isError)
                document = found.structuredContent['results'][0]
                self.assertEqual(document['relative_path'], 'research/beta.md')
                title_results, failed = app.find_documents_payload('Beta 交易笔记', ['VaultBeta'])
                self.assertFalse(failed)
                self.assertEqual(title_results['results'][0]['document_id'], document['document_id'])
                for scope in ({'document_id': document['document_id']}, {'directory': 'research'}):
                    scoped = asyncio.run(app.server.call_tool(MCP_SEARCH_TOOL, {
                        'query': '策略', 'vaults': ['all'], 'query_mode': 'lexical-only', **scope,
                    }))
                    self.assertFalse(scoped.isError)
                    self.assertTrue(scoped.structuredContent['results'])
                    self.assertEqual({hit['source_name'] for hit in scoped.structuredContent['results']}, {'beta.md'})
                empty, failed = app.search_payload(query='策略', vaults=['all'], directory='research-other')
                self.assertFalse(failed)
                self.assertFalse(empty['results'])
                invalid, failed = app.search_payload(query='策略', directory='../vault')
                self.assertTrue(failed)
                self.assertEqual(invalid['error_code'], 'invalid_scope')

                alpha_hit = next(item for item in multi_search['results'] if item['vault_name'] == 'VaultAlpha')
                beta_hit = next(item for item in multi_search['results'] if item['vault_name'] == 'VaultBeta')
                self.assertTrue(alpha_hit['ref'].startswith('v1:'))
                self.assertIn('line_start', alpha_hit)
                self.assertIn('line_end', alpha_hit)

                # Search specifically for middle chunk so before=1 & after=1 checks both directions
                mid_search, mid_err = app.search_payload(query='核心复盘', top_k=3)
                self.assertFalse(mid_err)
                mid_hit = mid_search['results'][0]

                # 4) omniclip.read via search ref expands context and redacts secrets idempotently
                read_alpha = asyncio.run(
                    app.server.call_tool(
                        MCP_READ_TOOL,
                        {'ref': mid_hit['ref'], 'before_chunks': 1, 'after_chunks': 1, 'max_chars': 2000},
                    )
                )
                self.assertFalse(read_alpha.isError)
                alpha_text = read_alpha.structuredContent['text']
                self.assertIn('前置条件', alpha_text)
                self.assertIn('后续验证', alpha_text)
                self.assertNotIn('super-secret-value-123456', alpha_text)
                self.assertEqual(alpha_text.count('Filtered by RAG'), 1)

                # 5) omniclip.read across secondary vault respects max_chars cap
                read_beta, read_beta_err = app.read_payload(
                    ref=beta_hit['ref'],
                    before_chunks=1,
                    after_chunks=1,
                    max_chars=220,
                )
                self.assertFalse(read_beta_err)
                self.assertTrue(read_beta['truncated'])
                self.assertLessEqual(len(read_beta['text']), 220)
                self.assertEqual(read_beta['vault_name'], 'VaultBeta')

                # 6) invalid / raw-path / unknown-vault / missing-chunk refs rejected safely
                for bad_ref, expected_code in (
                    ('pages/alpha.md', 'invalid_ref'),
                    ('v1:abc:../alpha.md', 'invalid_ref'),
                    ('v1:nonexistent_vault:chunk1', 'vault_not_found'),
                    (f"v1:{status['active_vault_id']}:missing-chunk-id", 'chunk_not_found'),
                ):
                    err_res = asyncio.run(app.server.call_tool(MCP_READ_TOOL, {'ref': bad_ref}))
                    self.assertTrue(err_res.isError)
                    self.assertEqual(err_res.structuredContent['error_code'], expected_code)

                # 7) CLI entrypoints (both app_entry.mcp `cli ...` and __main__ `--json`)
                config_before = paths_a.config_file.read_text(encoding='utf-8')
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = mcp_entry_main(['cli', 'status', '--json', '--data-root', str(data_root)])
                self.assertEqual(rc, 0)
                cli_status = json.loads(buf.getvalue())
                self.assertEqual({v['name'] for v in cli_status['vaults']}, {'VaultAlpha', 'VaultBeta', 'VaultUnindexed'})

                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = mcp_entry_main(['cli', 'query', '策略', '--vaults', 'VaultBeta', '--mode', 'lexical', '--json', '--data-root', str(data_root)])
                self.assertEqual(rc, 0)
                cli_query = json.loads(buf.getvalue())
                self.assertEqual(cli_query['results'][0]['vault_name'], 'VaultBeta')

                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = mcp_entry_main(['cli', 'read', beta_hit['ref'], '--before', '0', '--after', '0', '--max-chars', '300', '--json', '--data-root', str(data_root)])
                self.assertEqual(rc, 0)
                cli_read = json.loads(buf.getvalue())
                self.assertEqual(cli_read['ref'], beta_hit['ref'])

                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = cli_main(['query', '策略', '--vault', str(vault_b), '--json', '--data-dir', str(data_root)])
                self.assertEqual(rc, 0)
                main_query = json.loads(buf.getvalue())
                self.assertEqual(main_query['results'][0]['vault_name'], 'VaultBeta')
                # Read-only CLI query/read must not mutate persisted active vault config
                self.assertEqual(paths_a.config_file.read_text(encoding='utf-8'), config_before)

                # Fresh process check guarantees `app_entry.mcp cli` never pulls in PySide6 / Qt
                env = dict(os.environ)
                env['OMNICLIP_DATA_ROOT'] = str(data_root)
                probe_code = (
                    "import json, sys; "
                    "from omniclip_rag.app_entry.mcp import main; "
                    f"rc = main(['cli', 'status', '--json', '--data-root', {str(data_root)!r}]); "
                    "assert rc == 0; "
                    "assert not any(n.startswith(('PySide6', 'omniclip_rag.ui_next_qt')) for n in sys.modules)"
                )
                completed = subprocess.run(
                    [sys.executable, '-c', probe_code],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                self.assertEqual(completed.returncode, 0, completed.stderr)
                self.assertIn('VaultBeta', completed.stdout)
            finally:
                service.close()
        finally:
            shutdown_logging()
            shutil.rmtree(root, ignore_errors=True)

    def test_search_returned_ref_is_readable_for_markdown_pdf_and_tika(self) -> None:
        root = Path(tempfile.mkdtemp(prefix='omniclip-mcp-families-read-test-'))
        try:
            vault = root / 'MixedVault'
            vault.mkdir(parents=True, exist_ok=True)
            data_root = root / 'data'
            (vault / 'notes.md').write_text(
                '# 风控笔记\n\n第一段 Markdown 背景。\n\n## 风控要点\n\nMarkdown 统一主题词 核心结论。\n\n## 尾段\n\nMarkdown 收尾。',
                encoding='utf-8',
            )
            paths = ensure_data_paths(str(data_root), str(vault))
            cfg = AppConfig(
                vault_path=str(vault),
                vault_paths=[str(vault)],
                data_root=str(paths.global_root),
                vector_backend='disabled',
                reranker_enabled=False,
            )
            save_config(cfg, paths)

            # Build real Markdown index
            svc_init = OmniClipService(cfg, paths)
            try:
                svc_init.rebuild_index()
            finally:
                svc_init.close()

            # Build isolated PDF index in the same workspace
            pdf_paths = build_extension_data_paths(paths, 'pdf')
            pdf_store = MetadataStore(pdf_paths.sqlite_file)
            try:
                pdf_file = ParsedFile(
                    vault_root=root,
                    absolute_path=root / 'guide.pdf',
                    relative_path='docs/guide.pdf',
                    title='guide.pdf',
                    kind='pdf',
                    chunks=[
                        ChunkRecord(
                            chunk_id='pdf:chunk-0',
                            source_path='docs/guide.pdf',
                            kind='pdf',
                            block_id=None,
                            parent_chunk_id=None,
                            title='guide.pdf',
                            anchor='第 1 页',
                            raw_text='PDF 前页背景。',
                            properties={'page_no': '1'},
                            position=0,
                            line_start=1,
                            line_end=1,
                        ),
                        ChunkRecord(
                            chunk_id='pdf:chunk-1',
                            source_path='docs/guide.pdf',
                            kind='pdf',
                            block_id=None,
                            parent_chunk_id=None,
                            title='guide.pdf',
                            anchor='第 2 页',
                            raw_text='PDF 统一主题词 核心风控条款 token: pdf-secret-987654321。',
                            properties={'page_no': '2'},
                            position=1,
                            line_start=2,
                            line_end=2,
                        ),
                        ChunkRecord(
                            chunk_id='pdf:chunk-2',
                            source_path='docs/guide.pdf',
                            kind='pdf',
                            block_id=None,
                            parent_chunk_id=None,
                            title='guide.pdf',
                            anchor='第 3 页',
                            raw_text='PDF 后页执行细则。',
                            properties={'page_no': '3'},
                            position=2,
                            line_start=3,
                            line_end=3,
                        ),
                    ],
                    content_hash='pdf-hash-1',
                    mtime=1.0,
                    size=100,
                )
                pdf_store.replace_file(pdf_file)
                pdf_store.update_rendered_chunks(
                    [(c.chunk_id, c.raw_text) for c in pdf_file.chunks]
                )
            finally:
                pdf_store.close()

            # Build isolated Tika index in the same workspace
            tika_paths = build_extension_data_paths(paths, 'tika')
            tika_store = MetadataStore(tika_paths.sqlite_file)
            try:
                tika_file = ParsedFile(
                    vault_root=root,
                    absolute_path=root / 'spec.docx',
                    relative_path='docs/spec.docx',
                    title='spec.docx',
                    kind='tika',
                    chunks=[
                        ChunkRecord(
                            chunk_id='tika:chunk-0',
                            source_path='docs/spec.docx',
                            kind='docx',
                            block_id=None,
                            parent_chunk_id=None,
                            title='spec.docx',
                            anchor='第一章',
                            raw_text='Tika 文档前置章节。',
                            position=0,
                            line_start=1,
                            line_end=1,
                        ),
                        ChunkRecord(
                            chunk_id='tika:chunk-1',
                            source_path='docs/spec.docx',
                            kind='docx',
                            block_id=None,
                            parent_chunk_id=None,
                            title='spec.docx',
                            anchor='第二章',
                            raw_text='Tika 统一主题词 多资产风控方案。\n  第二行保留缩进。',
                            position=1,
                            line_start=2,
                            line_end=3,
                        ),
                        ChunkRecord(
                            chunk_id='tika:chunk-2',
                            source_path='docs/spec.docx',
                            kind='docx',
                            block_id=None,
                            parent_chunk_id=None,
                            title='spec.docx',
                            anchor='第三章',
                            raw_text='Tika 文档末尾附录。',
                            position=2,
                            line_start=4,
                            line_end=4,
                        ),
                    ],
                    content_hash='tika-hash-1',
                    mtime=1.0,
                    size=100,
                )
                tika_store.replace_file(tika_file)
                tika_store.update_rendered_chunks(
                    [(c.chunk_id, c.raw_text) for c in tika_file.chunks]
                )
            finally:
                tika_store.close()

            registry = ExtensionRegistry()
            ext_state = registry.load(paths)
            ext_state.pdf_config.enabled = True
            ext_state.tika_config.enabled = True
            ext_state.snapshot.pdf.index_state = ExtensionIndexState.READY
            ext_state.snapshot.pdf.query_ready = True
            ext_state.snapshot.pdf.indexed_document_count = 1
            ext_state.snapshot.tika.index_state = ExtensionIndexState.READY
            ext_state.snapshot.tika.query_ready = True
            ext_state.snapshot.tika.indexed_document_count = 1
            registry.save(paths, ext_state)

            service = OmniClipService(cfg, paths)
            try:
                bundle = RuntimeBundle(config=cfg, paths=paths, language_code='zh-CN', theme_code='system', scale_percent=100)
                app = OmniClipMcpApplication(HeadlessContext(bundle=bundle, service=service))

                status = app.status_payload()
                self.assertEqual(set(status['available_families']), {'markdown', 'pdf', 'tika'})

                # Cross-family search returns hits across all 3 families and every returned ref is readable
                search_res, search_err = app.search_payload(
                    query='统一主题词',
                    allowed_families=['markdown', 'pdf', 'tika'],
                    top_k=8,
                )
                self.assertFalse(search_err)
                seen_families: set[str] = set()
                for hit in search_res['results']:
                    seen_families.add(hit['source_family'])
                    self.assertIn('ref', hit)
                    read_res, read_err = app.read_payload(
                        ref=hit['ref'],
                        before_chunks=1,
                        after_chunks=1,
                        max_chars=4000,
                    )
                    self.assertFalse(read_err, f"Expected ref {hit['ref']} to be readable, got {read_res}")
                    self.assertEqual(read_res['source_family'], hit['source_family'])

                self.assertEqual(seen_families, {'markdown', 'pdf', 'tika'})

                refs = [hit['ref'] for hit in search_res['results'][:7]]
                batch = asyncio.run(app.server.call_tool(MCP_READ_TOOL, {
                    'refs': [*refs, 'bad-ref'], 'max_chars': 200,
                }))
                self.assertFalse(batch.isError)
                payload = batch.structuredContent
                self.assertEqual([row['ref'] for row in payload['results']], refs)
                self.assertEqual(payload['errors'][0]['error_code'], 'invalid_ref')
                self.assertLessEqual(sum(len(row['text']) for row in payload['passages']), 200)
                lexical = asyncio.run(app.server.call_tool(MCP_SEARCH_TOOL, {
                    'query': '统一主题词', 'query_mode': 'lexical-only',
                }))
                self.assertFalse(lexical.isError)
                self.assertEqual(lexical.structuredContent['effective_mode'], 'lexical_only')

                for family in ('pdf', 'tika'):
                    hit = next(row for row in search_res['results'] if row['source_family'] == family)
                    located, failed = app.find_documents_payload(
                        hit['source_name'], allowed_families=[family],
                    )
                    self.assertFalse(failed)
                    self.assertEqual(len(located['results']), 1)
                    scoped, failed = app.search_payload(
                        query='统一主题词', document_id=located['results'][0]['document_id'],
                        query_mode='lexical-only',
                    )
                    self.assertFalse(failed)
                    self.assertTrue(scoped['results'])
                    self.assertEqual({row['source_family'] for row in scoped['results']}, {family})

                # Verify adjacent expansion + redaction + multiline preservation per extension family
                pdf_hit = next(item for item in search_res['results'] if item['source_family'] == 'pdf')
                pdf_read = asyncio.run(
                    app.server.call_tool(MCP_READ_TOOL, {'ref': pdf_hit['ref'], 'before_chunks': 1, 'after_chunks': 1})
                )
                self.assertFalse(pdf_read.isError)
                self.assertIn('PDF 前页背景', pdf_read.structuredContent['text'])
                self.assertIn('PDF 后页执行细则', pdf_read.structuredContent['text'])
                self.assertNotIn('pdf-secret-987654321', pdf_read.structuredContent['text'])
                self.assertEqual(pdf_read.structuredContent['page_no'], 2)

                tika_hit = next(item for item in search_res['results'] if item['source_family'] == 'tika')
                tika_read = asyncio.run(
                    app.server.call_tool(MCP_READ_TOOL, {'ref': tika_hit['ref'], 'before_chunks': 1, 'after_chunks': 1})
                )
                self.assertFalse(tika_read.isError)
                self.assertIn('Tika 文档前置章节', tika_read.structuredContent['text'])
                self.assertIn('\n  第二行保留缩进', tika_read.structuredContent['text'])
                self.assertIn('Tika 文档末尾附录', tika_read.structuredContent['text'])

                # Unsupported family never emits an unreadable ref
                unsupported_payload = app._format_hit_payload(
                    rank=1,
                    hit=SearchHit(
                        score=0.5,
                        title='Other',
                        anchor='',
                        source_path='other.bin',
                        rendered_text='other',
                        chunk_id='custom-1',
                        source_family='custom',
                        source_kind='custom',
                    ),
                    snippet_limit=200,
                )
                self.assertNotIn('ref', unsupported_payload)

                # Strict mode=ro: read succeeds without MetadataStore writes even while a writer holds BEGIN IMMEDIATE
                pdf_writer = sqlite3.connect(str(pdf_paths.sqlite_file), timeout=0.5)
                tika_writer = sqlite3.connect(str(tika_paths.sqlite_file), timeout=0.5)
                try:
                    pdf_writer.execute('BEGIN IMMEDIATE')
                    pdf_writer.execute(
                        "UPDATE chunks SET rendered_text = 'uncommitted write' WHERE chunk_id = 'pdf:chunk-1'"
                    )
                    tika_writer.execute('BEGIN IMMEDIATE')
                    tika_writer.execute(
                        "UPDATE chunks SET rendered_text = 'uncommitted write' WHERE chunk_id = 'tika:chunk-1'"
                    )
                    with patch('omniclip_rag.service.MetadataStore', side_effect=AssertionError('MetadataStore must not be opened on extension read')):
                        ro_pdf, ro_pdf_err = app.read_payload(ref=pdf_hit['ref'], before_chunks=1, after_chunks=1)
                        ro_tika, ro_tika_err = app.read_payload(ref=tika_hit['ref'], before_chunks=1, after_chunks=1)
                    self.assertFalse(ro_pdf_err)
                    self.assertFalse(ro_tika_err)
                    self.assertIn('核心风控条款', ro_pdf['text'])
                    self.assertNotIn('uncommitted write', ro_pdf['text'])
                    self.assertIn('多资产风控方案', ro_tika['text'])
                    self.assertNotIn('uncommitted write', ro_tika['text'])
                finally:
                    pdf_writer.rollback()
                    pdf_writer.close()
                    tika_writer.rollback()
                    tika_writer.close()
            finally:
                service.close()
        finally:
            shutdown_logging()
            shutil.rmtree(root, ignore_errors=True)

    def test_first_run_onboarding_guidance_states_and_cli_help(self) -> None:
        from omniclip_rag.app_entry.mcp import build_readonly_cli_parser

        # 0) CLI help shows desktop download & --data-root guidance
        help_text = build_readonly_cli_parser().format_help()
        self.assertIn('Caelune.exe', help_text)
        self.assertIn('--data-root', help_text)
        self.assertIn('cli read', help_text)

        # 1) Empty data directory (no vault configured yet)
        root = Path(tempfile.mkdtemp(prefix='omniclip-onboarding-test-'))
        try:
            empty_data = root / 'empty_data'
            empty_paths = ensure_data_paths(str(empty_data))
            empty_cfg = AppConfig(vault_path='', data_root=str(empty_paths.global_root), vector_backend='disabled', reranker_enabled=False)
            svc_empty = OmniClipService(empty_cfg, empty_paths)
            try:
                app_empty = OmniClipMcpApplication(
                    HeadlessContext(
                        bundle=RuntimeBundle(config=empty_cfg, paths=empty_paths, language_code='zh-CN', theme_code='system', scale_percent=100),
                        service=svc_empty,
                    )
                )
                status_empty = app_empty.status_payload()
                self.assertEqual(status_empty['setup_state'], 'no_vault_configured')
                self.assertEqual(status_empty['vaults'], [])
                self.assertIn('Caelune.exe', ' '.join(status_empty['next_steps']))
                self.assertIn(str(empty_paths.global_root), ' '.join(status_empty['next_steps']))
                self.assertIn('--data-root', ' '.join(status_empty['next_steps']))
                status_empty_txt = app_empty._format_status_text(status_empty)
                self.assertIn(f"Data root: {empty_paths.global_root}", status_empty_txt)
                self.assertIn('Guidance:', status_empty_txt)

                search_empty, search_empty_err = app_empty.search_payload(query='test')
                self.assertTrue(search_empty_err)
                self.assertEqual(search_empty['error_code'], 'index_not_ready')
                self.assertIn('Caelune.exe', ' '.join(search_empty['next_steps']))

                read_bad, read_bad_err = app_empty.read_payload(ref='not-a-ref')
                self.assertTrue(read_bad_err)
                self.assertEqual(read_bad['error_code'], 'invalid_ref')
                self.assertIn('omniclip.search', ' '.join(read_bad['next_steps']))
                self.assertIn('invalid_ref', app_empty._format_read_error_text(read_bad))
            finally:
                svc_empty.close()

            # 2) Vault configured, index missing & building states
            vault_unbuilt = root / 'UnbuiltVault'
            vault_unbuilt.mkdir()
            (vault_unbuilt / 'a.md').write_text('- note\n', encoding='utf-8')
            unbuilt_data = root / 'unbuilt_data'
            unbuilt_paths = ensure_data_paths(str(unbuilt_data), str(vault_unbuilt))
            unbuilt_cfg = AppConfig(
                vault_path=str(vault_unbuilt),
                vault_paths=[str(vault_unbuilt)],
                data_root=str(unbuilt_paths.global_root),
                vector_backend='disabled',
                reranker_enabled=False,
            )
            save_config(unbuilt_cfg, unbuilt_paths)
            svc_unbuilt = OmniClipService(unbuilt_cfg, unbuilt_paths)
            try:
                app_unbuilt = OmniClipMcpApplication(
                    HeadlessContext(
                        bundle=RuntimeBundle(config=unbuilt_cfg, paths=unbuilt_paths, language_code='zh-CN', theme_code='system', scale_percent=100),
                        service=svc_unbuilt,
                    )
                )
                status_missing = app_unbuilt.status_payload()
                self.assertEqual(status_missing['setup_state'], 'index_missing')
                self.assertIn('UnbuiltVault', status_missing['guidance'])
                self.assertIn('--data-root', ' '.join(status_missing['next_steps']))

                # Simulate rebuild in progress
                (unbuilt_paths.state_dir / 'rebuild_state.json').write_text(
                    json.dumps({'phase': 'indexing', 'indexing_cursor': 0, 'total_files': 1}),
                    encoding='utf-8',
                )
                status_building = app_unbuilt.status_payload()
                self.assertEqual(status_building['setup_state'], 'index_building')
                self.assertIn('UnbuiltVault', status_building['guidance'])

                # Clean rebuild_state, build index, verify ready_lexical_only guidance
                (unbuilt_paths.state_dir / 'rebuild_state.json').unlink()
                svc_unbuilt.rebuild_index()
                status_ready_lex = app_unbuilt.status_payload()
                self.assertEqual(status_ready_lex['setup_state'], 'ready_lexical_only')
                self.assertIn('lexical_only', status_ready_lex['guidance'])
                self.assertIn('vector_backend_disabled', status_ready_lex['warnings'])
                self.assertNotIn('semantic_runtime_unavailable', status_ready_lex['warnings'])
                self.assertIn('Caelune.exe', ' '.join(status_ready_lex['next_steps']))
                search_lex, search_lex_err = app_unbuilt.search_payload(query='note', query_mode='lexical-only')
                self.assertFalse(search_lex_err)
                self.assertEqual(search_lex['effective_mode'], 'lexical_only')
                self.assertFalse(search_lex['degraded'])
                self.assertIn('explicitly selected', search_lex['guidance'])

                # Verify extension issues (database_locked, disabled, index_not_ready) surface while keeping Markdown hits
                fake_locked_res = QueryResult(
                    hits=[
                        SearchHit(
                            score=0.95,
                            title='Guide',
                            anchor='Top',
                            source_path='guide.md',
                            rendered_text='- fallback md',
                            chunk_id='md-1',
                            source_family='markdown',
                            source_kind='markdown',
                        )
                    ],
                    context_text='ctx',
                    insights=QueryInsights(
                        runtime_warnings=('pdf_database_locked', 'tika_index_not_ready'),
                        query_stage={
                            'extension_issues': {
                                'pdf': {'family': 'pdf', 'reason': 'database_locked', 'detail': 'database is locked'},
                                'tika': {'family': 'tika', 'reason': 'index_not_ready', 'detail': 'disabled'},
                            }
                        },
                    ),
                )
                with patch.object(svc_unbuilt, 'query', return_value=fake_locked_res):
                    ext_payload, ext_err = app_unbuilt.search_payload(
                        query='note',
                        allowed_families=['markdown', 'pdf', 'tika'],
                    )
                self.assertFalse(ext_err)
                self.assertEqual(len(ext_payload['results']), 1)
                self.assertEqual({item['family'] for item in ext_payload['unavailable_sources']}, {'pdf', 'tika'})
                self.assertIn('temporarily locked', ext_payload['guidance'])
                self.assertIn('Retry the query shortly', ' '.join(ext_payload['next_steps']))
                ext_txt = app_unbuilt._format_search_text(ext_payload)
                self.assertIn('Unavailable sources:', ext_txt)

                # Invalid data root handling in CLI (--json & text) and stdio (stderr only, stdout empty)
                invalid_root_file = root / 'not_a_dir.txt'
                invalid_root_file.write_text('not an environment', encoding='utf-8')
                out_json_buf = io.StringIO()
                err_txt_buf = io.StringIO()
                with contextlib.redirect_stdout(out_json_buf), contextlib.redirect_stderr(err_txt_buf):
                    rc_bad_json = mcp_entry_main(['cli', 'status', '--json', '--data-root', str(invalid_root_file)])
                self.assertEqual(rc_bad_json, 1)
                bad_json_payload = json.loads(out_json_buf.getvalue())
                self.assertEqual(bad_json_payload['error_code'], 'data_root_unavailable')
                self.assertIn('--data-root', ' '.join(bad_json_payload['next_steps']))

                out_stdio_buf = io.StringIO()
                err_stdio_buf = io.StringIO()
                with contextlib.redirect_stdout(out_stdio_buf), contextlib.redirect_stderr(err_stdio_buf):
                    rc_bad_stdio = mcp_entry_main(['--data-root', str(invalid_root_file)])
                self.assertEqual(rc_bad_stdio, 1)
                self.assertEqual(out_stdio_buf.getvalue(), '')
                self.assertIn('data_root_unavailable', err_stdio_buf.getvalue())
                self.assertIn('--data-root', err_stdio_buf.getvalue())

                # Multi-vault mixed mode accuracy: active vault degraded vs secondary vault hybrid
                vault2 = root / 'HybridVault'
                vault2.mkdir()
                (vault2 / 'b.md').write_text('- hybrid note\n', encoding='utf-8')
                paths2 = ensure_data_paths(str(unbuilt_data), str(vault2))
                cfg2 = replace(unbuilt_cfg, vault_path=str(vault2), vault_paths=[str(vault_unbuilt), str(vault2)])
                save_config(cfg2, paths2)
                svc2 = OmniClipService(cfg2, paths2)
                try:
                    svc2.rebuild_index()
                finally:
                    svc2.close()
                # Re-point active back to unbuilt_cfg with both vaults configured
                cfg_both = replace(unbuilt_cfg, vault_paths=[str(vault_unbuilt), str(vault2)])
                app_both = OmniClipMcpApplication(
                    HeadlessContext(
                        bundle=RuntimeBundle(config=cfg_both, paths=unbuilt_paths, language_code='zh-CN', theme_code='system', scale_percent=100),
                        service=svc_unbuilt,
                    )
                )
                degraded_hit_res = QueryResult(
                    hits=[SearchHit(score=0.9, title='A', anchor='A', source_path='a.md', rendered_text='a', chunk_id='c1')],
                    context_text='ctx',
                    insights=QueryInsights(runtime_warnings=('markdown_vector_index_missing',)),
                )
                hybrid_hit_res = QueryResult(
                    hits=[SearchHit(score=0.95, title='B', anchor='B', source_path='b.md', rendered_text='b', chunk_id='c2')],
                    context_text='ctx',
                    insights=QueryInsights(runtime_warnings=()),
                )

                class _FakeVault2Service:
                    def query(self, *args, **kwargs):
                        return hybrid_hit_res

                    def close(self, *args, **kwargs):
                        return None

                with patch.object(svc_unbuilt, 'query', return_value=degraded_hit_res), \
                     patch.object(app_both, '_open_service_for_vault', side_effect=[(svc_unbuilt, False), (_FakeVault2Service(), False)]):
                    mixed_payload, mixed_err = app_both.search_payload(
                        query='note',
                        vaults=[vault_unbuilt.name, vault2.name],
                    )
                self.assertFalse(mixed_err)
                self.assertEqual(mixed_payload['effective_mode'], 'mixed')
                self.assertEqual({item['name']: item['effective_mode'] for item in mixed_payload['searched_vaults']}, {vault_unbuilt.name: 'lexical_only', vault2.name: 'hybrid'})
            finally:
                svc_unbuilt.close()
        finally:
            shutdown_logging()
            shutil.rmtree(root, ignore_errors=True)

    def test_startup_error_reports_accurate_data_root_for_env_bootstrap_and_unknown(self) -> None:
        TEST_ROOT.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix='mcp_startup_root_', dir=str(TEST_ROOT)))
        try:
            bad_env_root = root / 'bad_env_root.txt'
            bad_env_root.write_text('not a directory', encoding='utf-8')
            bad_bootstrap_root = root / 'bad_bootstrap_root.txt'
            bad_bootstrap_root.write_text('not a directory', encoding='utf-8')
            bootstrap_json = root / 'bootstrap.json'
            bootstrap_json.write_text(
                json.dumps(
                    {
                        'schema_version': 2,
                        'active_data_root': str(bad_bootstrap_root),
                        'known_data_roots': [str(bad_bootstrap_root)],
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding='utf-8',
            )

            # 1) CAELUNE_DATA_ROOT override points to an unavailable location
            with patch.dict(
                os.environ,
                {
                    'CAELUNE_DATA_ROOT': str(bad_env_root),
                    'OMNICLIP_DATA_ROOT': '',
                    'CAELUNE_BOOTSTRAP_PATH': '',
                    'OMNICLIP_BOOTSTRAP_PATH': '',
                },
                clear=False,
            ):
                out_env_json = io.StringIO()
                err_env_json = io.StringIO()
                with contextlib.redirect_stdout(out_env_json), contextlib.redirect_stderr(err_env_json):
                    rc_env_json = mcp_entry_main(['cli', 'status', '--json'])
                self.assertEqual(rc_env_json, 1)
                self.assertEqual(err_env_json.getvalue(), '')
                payload_env = json.loads(out_env_json.getvalue())
                self.assertEqual(payload_env['error_code'], 'data_root_unavailable')
                self.assertEqual(payload_env['data_root'], str(bad_env_root.resolve()))

                out_env_stdio = io.StringIO()
                err_env_stdio = io.StringIO()
                with contextlib.redirect_stdout(out_env_stdio), contextlib.redirect_stderr(err_env_stdio):
                    rc_env_stdio = mcp_entry_main([])
                self.assertEqual(rc_env_stdio, 1)
                self.assertEqual(out_env_stdio.getvalue(), '')
                self.assertIn('data_root_unavailable', err_env_stdio.getvalue())
                self.assertIn(f'Data root: {bad_env_root.resolve()}', err_env_stdio.getvalue())

            # 2) Desktop-saved custom data root in bootstrap.json
            with patch.dict(
                os.environ,
                {
                    'CAELUNE_DATA_ROOT': '',
                    'OMNICLIP_DATA_ROOT': '',
                    'CAELUNE_BOOTSTRAP_PATH': str(bootstrap_json),
                    'OMNICLIP_BOOTSTRAP_PATH': '',
                },
                clear=False,
            ):
                out_boot_json = io.StringIO()
                err_boot_json = io.StringIO()
                with contextlib.redirect_stdout(out_boot_json), contextlib.redirect_stderr(err_boot_json):
                    rc_boot_json = mcp_entry_main(['cli', 'status', '--json'])
                self.assertEqual(rc_boot_json, 1)
                self.assertEqual(err_boot_json.getvalue(), '')
                payload_boot = json.loads(out_boot_json.getvalue())
                self.assertEqual(payload_boot['error_code'], 'data_root_unavailable')
                self.assertEqual(payload_boot['data_root'], str(bad_bootstrap_root.resolve()))
                self.assertNotIn('default AppData', payload_boot['data_root'])

                out_boot_stdio = io.StringIO()
                err_boot_stdio = io.StringIO()
                with contextlib.redirect_stdout(out_boot_stdio), contextlib.redirect_stderr(err_boot_stdio):
                    rc_boot_stdio = mcp_entry_main([])
                self.assertEqual(rc_boot_stdio, 1)
                self.assertEqual(out_boot_stdio.getvalue(), '')
                self.assertIn('data_root_unavailable', err_boot_stdio.getvalue())
                self.assertIn(f'Data root: {bad_bootstrap_root.resolve()}', err_boot_stdio.getvalue())

            # 3) Resolver cannot determine active data root
            with patch.dict(
                os.environ,
                {
                    'CAELUNE_DATA_ROOT': '',
                    'OMNICLIP_DATA_ROOT': '',
                    'CAELUNE_BOOTSTRAP_PATH': '',
                    'OMNICLIP_BOOTSTRAP_PATH': '',
                },
                clear=False,
            ), patch('omniclip_rag.app_entry.mcp.create_headless_context', side_effect=OSError('disk offline')), patch(
                'omniclip_rag.app_entry.mcp.resolve_active_data_root',
                side_effect=OSError('disk offline'),
            ):
                out_unknown_json = io.StringIO()
                err_unknown_json = io.StringIO()
                with contextlib.redirect_stdout(out_unknown_json), contextlib.redirect_stderr(err_unknown_json):
                    rc_unknown_json = mcp_entry_main(['cli', 'status', '--json'])
                self.assertEqual(rc_unknown_json, 1)
                self.assertEqual(err_unknown_json.getvalue(), '')
                payload_unknown = json.loads(out_unknown_json.getvalue())
                self.assertEqual(payload_unknown['error_code'], 'data_root_unavailable')
                self.assertEqual(payload_unknown['data_root'], '(unable to determine active data root)')
                self.assertIn('Unable to determine', payload_unknown['guidance'])
                self.assertNotIn('default AppData', payload_unknown['data_root'])

                out_unknown_stdio = io.StringIO()
                err_unknown_stdio = io.StringIO()
                with contextlib.redirect_stdout(out_unknown_stdio), contextlib.redirect_stderr(err_unknown_stdio):
                    rc_unknown_stdio = mcp_entry_main([])
                self.assertEqual(rc_unknown_stdio, 1)
                self.assertEqual(out_unknown_stdio.getvalue(), '')
                self.assertIn('Data root: (unable to determine active data root)', err_unknown_stdio.getvalue())
        finally:
            shutdown_logging()
            shutil.rmtree(root, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
