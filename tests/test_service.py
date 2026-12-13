from pathlib import Path
from contextlib import nullcontext
import json
import os
import shutil
import sys
import threading
import time
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from omniclip_rag import parser as parser_module
from omniclip_rag import service as service_module
from omniclip_rag.app_logging import shutdown_logging
from omniclip_rag.build_control import ResourceMonitor, ResourceSample
from omniclip_rag.config import AppConfig, ensure_data_paths
from omniclip_rag.errors import BuildCancelledError, RuntimeDependencyError
from omniclip_rag.models import RerankOutcome, SearchHit
from omniclip_rag.retrieval_policy import build_query_profile
from omniclip_rag.service import OmniClipService, _VaultEventHandler, _WatchBacklogEta
from omniclip_rag.timing import load_build_history
from omniclip_rag.vector_index import LanceDbVectorIndex
ROOT = Path(__file__).resolve().parents[1]
SAMPLE_ROOT = ROOT / "笔记样本"
TEST_DATA_ROOT = ROOT / ".tmp" / "test_service_data"
class _StubVectorIndex:
    def __init__(self) -> None:
        self.reset_called = False
    def rebuild(self, documents, *, total=None, on_progress=None, pause_event=None, cancel_event=None, progress_offset=0, reset_index=True):
        return None
    def upsert(self, documents, *, on_progress=None, pause_event=None, cancel_event=None):
        return None
    def delete(self, chunk_ids):
        return None
    def search(self, query_text, limit):
        return []
    def warmup(self):
        return {"backend": "stub", "model": None, "dimension": 0}
    def reset(self):
        self.reset_called = True
class _InjectVectorIndex(_StubVectorIndex):
    def __init__(self) -> None:
        super().__init__()
        self.injected: list[SimpleNamespace] = []
    def search(self, query_text, limit):
        return list(self.injected[:limit])
class _GpuVectorIndex(_InjectVectorIndex):
    def last_execution_report(self):
        return {
            'requested_device': 'cuda',
            'resolved_device': 'cuda',
            'model_device': 'cuda:0',
            'actual_device': 'cuda:0',
            'cuda_peak_mem_before': 1024,
            'cuda_peak_mem_after': 4096,
            'cuda_peak_mem_delta': 3072,
            'execution_error_class': '',
            'execution_error_message': '',
        }
class _FailingVectorIndex(_StubVectorIndex):
    def __init__(self) -> None:
        super().__init__()
        self.fail_upsert_once = True
        self.deleted_batches: list[list[str]] = []
        self.upsert_batches: list[list[str]] = []
    def upsert(self, documents, *, on_progress=None, pause_event=None, cancel_event=None):
        self.upsert_batches.append([item.get('chunk_id', '') for item in documents])
        if self.fail_upsert_once:
            self.fail_upsert_once = False
            raise RuntimeError('vector busy')
        return None
    def delete(self, chunk_ids):
        self.deleted_batches.append(list(chunk_ids))
        return None


class _CancellableVectorIndex(_StubVectorIndex):
    def __init__(self) -> None:
        super().__init__()
        self.upsert_started = threading.Event()

    def upsert(self, documents, *, on_progress=None, pause_event=None, cancel_event=None):
        self.upsert_started.set()
        while cancel_event is None or not cancel_event.wait(0.01):
            pass
        raise BuildCancelledError('cancelled')


class _ProfilingVectorIndex(_StubVectorIndex):
    def rebuild(self, documents, *, total=None, on_progress=None, pause_event=None, cancel_event=None, progress_offset=0, reset_index=True):
        count = int(total or 0)
        if on_progress is not None:
            on_progress(
                {
                    'stage': 'vectorizing',
                    'current': count,
                    'total': count,
                    'encoded_count': count,
                    'written_count': count,
                    'write_queue_depth': 0,
                    'write_queue_capacity': 4,
                    'staged_write_rows': 0,
                    'model_load_elapsed_ms': 25.0,
                    'encode_elapsed_total_ms': 120.0,
                    'prepare_elapsed_total_ms': 80.0,
                    'write_elapsed_total_ms': 40.0,
                    'pressure_wait_elapsed_ms': 15.0,
                    'write_flush_count': 3,
                    'pressure_flush_count': 1,
                }
            )
        return None
class _ResumeAwareVectorIndex(_StubVectorIndex):
    def __init__(self, *, fail_once: bool = False) -> None:
        super().__init__()
        self.fail_once = fail_once
        self.rebuild_calls: list[dict[str, object]] = []
        self.deleted_batches: list[list[str]] = []

    def rebuild(self, documents, *, total=None, on_progress=None, pause_event=None, cancel_event=None, progress_offset=0, reset_index=True):
        docs = list(documents)
        self.rebuild_calls.append({'progress_offset': progress_offset, 'reset_index': reset_index, 'docs': [item.get('chunk_id', '') for item in docs]})
        if self.fail_once:
            self.fail_once = False
            if on_progress is not None:
                on_progress({
                    'stage': 'vectorizing',
                    'current': min(progress_offset + 2, int(total or (progress_offset + len(docs)))),
                    'total': int(total or (progress_offset + len(docs))),
                    'encoded_count': progress_offset + 2,
                    'written_count': progress_offset + 2,
                    'write_queue_depth': 0,
                    'write_queue_capacity': 4,
                    'staged_write_rows': 0,
                })
            raise RuntimeError('cuda out of memory while encoding vectors')
        if on_progress is not None:
            final_total = int(total or (progress_offset + len(docs)))
            on_progress({
                'stage': 'vectorizing',
                'current': final_total,
                'total': final_total,
                'encoded_count': final_total,
                'written_count': final_total,
                'write_queue_depth': 0,
                'write_queue_capacity': 4,
                'staged_write_rows': 0,
            })
        return None

    def delete(self, chunk_ids):
        self.deleted_batches.append(list(chunk_ids))
        return None
class _SlowVectorIndex(_StubVectorIndex):
    def rebuild(self, documents, *, total=None, on_progress=None, pause_event=None, cancel_event=None, progress_offset=0, reset_index=True):
        time.sleep(0.25)
        docs = list(documents)
        if on_progress is not None:
            final_total = int(total or (progress_offset + len(docs)))
            on_progress({
                'stage': 'vectorizing',
                'current': final_total,
                'total': final_total,
                'encoded_count': final_total,
                'written_count': final_total,
                'write_queue_depth': 0,
                'write_queue_capacity': 4,
                'staged_write_rows': 0,
            })
        return None
class _CudaReranker:
    def rerank(self, query_text, hits, limit):
        limited = list(hits[:limit])
        return limited, RerankOutcome(
            enabled=True,
            applied=True,
            requested_device='cuda',
            resolved_device='cuda',
            model_device='cuda:0',
            actual_device='cuda:0',
            candidate_count=len(hits),
            reranked_count=len(limited),
            cuda_peak_mem_before=2048,
            cuda_peak_mem_after=8192,
            cuda_peak_mem_delta=6144,
        )
class _LoweringReranker:
    def __init__(self) -> None:
        self.last_candidate_limit: int | None = None
    def warmup(self, *, allow_download: bool = False):
        return {'backend': 'stub', 'model': 'stub', 'model_ready': True}
    def rerank(self, query_text: str, hits: list[SearchHit], candidate_limit: int):
        self.last_candidate_limit = candidate_limit
        reranked: list[SearchHit] = []
        for index, hit in enumerate(hits):
            score = hit.score
            if index == 0:
                score = 29.0
            reranked.append(
                SearchHit(
                    score=score,
                    title=hit.title,
                    anchor=hit.anchor,
                    source_path=hit.source_path,
                    rendered_text=hit.rendered_text,
                    chunk_id=hit.chunk_id,
                    display_text=hit.display_text,
                    preview_text=hit.preview_text,
                    reason=hit.reason,
                )
            )
        return reranked, SimpleNamespace(enabled=True, applied=True, resolved_device='cpu', reranked_count=min(candidate_limit, len(hits)), degraded_to_cpu=False, oom_recovered=False)
class _FailingReranker:
    def rerank(self, query_text, hits, limit):
        return list(hits), RerankOutcome(
            enabled=True,
            applied=False,
            model='BAAI/bge-reranker-v2-m3',
            requested_device='auto',
            resolved_device='cpu',
            candidate_count=min(limit, len(hits)),
            skipped_reason='OSError',
            fallback_reason='reranker_execution_failed',
            error_class='OSError',
            error_message='model shard cannot be opened',
        )
class ServiceTests(unittest.TestCase):
    def tearDown(self) -> None:
        for path in (
            TEST_DATA_ROOT,
            ROOT / ".tmp" / "watch_vault_test",
            ROOT / ".tmp" / "watch_data_test",
            ROOT / ".tmp" / "duplicate_vault_test",
            ROOT / ".tmp" / "duplicate_data_test",
            ROOT / ".tmp" / "resume_vault_test",
            ROOT / ".tmp" / "resume_data_test",
            ROOT / ".tmp" / "paused_vault_test",
            ROOT / ".tmp" / "paused_data_test",
            ROOT / ".tmp" / "vector_merge_vault_test",
            ROOT / ".tmp" / "vector_merge_data_test",
            ROOT / ".tmp" / "redact_vault_test",
            ROOT / ".tmp" / "redact_data_test",
            ROOT / ".tmp" / "ref_vault_test",
            ROOT / ".tmp" / "ref_data_test",
            ROOT / ".tmp" / "semantic_floor_vault_test",
            ROOT / ".tmp" / "semantic_floor_data_test",
            ROOT / ".tmp" / "dedupe_vault_test",
            ROOT / ".tmp" / "dedupe_data_test",
            ROOT / ".tmp" / "page_block_vault_test",
            ROOT / ".tmp" / "page_block_data_test",
            ROOT / ".tmp" / "reindex_locked_vault_test",
            ROOT / ".tmp" / "reindex_locked_data_test",
            ROOT / ".tmp" / "vector_dirty_vault_test",
            ROOT / ".tmp" / "vector_dirty_data_test",
            ROOT / ".tmp" / "snapshot_offline_vault_test",
            ROOT / ".tmp" / "snapshot_offline_data_test",
            ROOT / '.tmp' / 'cancelled_rebuild_vault_test',
            ROOT / '.tmp' / 'cancelled_rebuild_data_test',
            ROOT / '.tmp' / 'watch_guard_vault_test',
            ROOT / '.tmp' / 'watch_guard_data_test',
            ROOT / '.tmp' / 'vector_resume_vault_test',
            ROOT / '.tmp' / 'vector_resume_data_test',
            ROOT / '.tmp' / 'bootstrap_model_only',
            ROOT / '.tmp' / 'reranker_disabled_vault_test',
            ROOT / '.tmp' / 'reranker_disabled_data_test',
            ROOT / '.tmp' / 'service_retry_guard_vault_test',
            ROOT / '.tmp' / 'service_retry_guard_data_test',
        ):
            shutdown_logging()
            if path.exists():
                shutil.rmtree(path)
    def test_rebuild_and_query(self) -> None:
        data_paths = ensure_data_paths(str(TEST_DATA_ROOT))
        config = AppConfig(vault_path=str(SAMPLE_ROOT), data_root=str(data_paths.global_root))
        service = OmniClipService(config, data_paths)
        try:
            stats = service.rebuild_index()
            self.assertGreaterEqual(stats["files"], 3)
            hits, context_pack = service.query("块嵌入", limit=5)
            self.assertTrue(hits)
            self.assertIn("# RAG结果", context_pack)
            self.assertIn("# 笔记名：笔记样本", context_pack)
            self.assertIn("笔记片段1：", context_pack)
            self.assertNotIn("## Usage protocol", context_pack)
            self.assertIn("- 下边是块嵌入（块内嵌）", hits[0].display_text)
            self.assertIn("这是一个块的子内容（C）", hits[0].display_text)
        finally:
            service.close()
    def test_query_emits_progress_stages(self) -> None:
        data_paths = ensure_data_paths(str(TEST_DATA_ROOT / 'query_progress'))
        config = AppConfig(vault_path=str(SAMPLE_ROOT), data_root=str(data_paths.global_root))
        service = OmniClipService(config, data_paths)
        try:
            service.rebuild_index()
            progress: list[dict[str, object]] = []
            result = service.query('块嵌入', limit=5, on_progress=progress.append)
            self.assertTrue(result.hits)
            self.assertGreaterEqual(len(progress), 4)
            self.assertEqual(progress[0].get('stage'), 'query')
            self.assertEqual(progress[0].get('stage_status'), 'prepare')
            stages = [str(item.get('stage_status')) for item in progress]
            self.assertIn('rank', stages)
            self.assertEqual(stages[-1], 'context')
            self.assertTrue(all(float(item.get('overall_percent', 0.0) or 0.0) >= 0.0 for item in progress))
        finally:
            service.close()

    def test_markdown_query_degrades_to_lexical_when_vector_runtime_is_not_ready(self) -> None:
        data_paths = ensure_data_paths(str(TEST_DATA_ROOT / 'query_runtime_degraded'))
        config = AppConfig(vault_path=str(SAMPLE_ROOT), data_root=str(data_paths.global_root), vector_backend='lancedb', reranker_enabled=False)
        service = OmniClipService(config, data_paths)
        service.vector_index = _StubVectorIndex()
        try:
            with patch.object(service, '_ensure_vector_runtime_ready', return_value=None):
                service.rebuild_index()
            with patch('omniclip_rag.service.runtime_dependency_issue', return_value='当前还不能开始本地语义建库或向量查询。'):
                result = service.query('块嵌入', limit=5, score_threshold=0, allowed_families={'markdown'})
            self.assertTrue(result.hits)
            self.assertTrue(all(hit.source_family == 'markdown' for hit in result.hits))
            self.assertEqual(result.insights.runtime_warnings, ('markdown_vector_runtime_unavailable',))
        finally:
            service.close()

    def test_markdown_query_does_not_report_missing_vector_index_when_backend_is_disabled(self) -> None:
        data_paths = ensure_data_paths(str(TEST_DATA_ROOT / 'query_runtime_backend_disabled'))
        config = AppConfig(vault_path=str(SAMPLE_ROOT), data_root=str(data_paths.global_root), vector_backend='disabled', reranker_enabled=False)
        service = OmniClipService(config, data_paths)
        try:
            service.rebuild_index()
            result = service.query('块嵌入', limit=5, score_threshold=0, allowed_families={'markdown'})
            self.assertTrue(result.hits)
            self.assertEqual(result.insights.runtime_warnings, ('markdown_vector_backend_disabled',))
            self.assertFalse(bool(result.insights.query_plan.get('vector_enabled')))
            self.assertEqual(result.insights.query_plan.get('seed_strategy'), 'lexical_only')
            self.assertNotIn('Markdown 语义向量召回', tuple(result.insights.query_plan.get('expected_steps') or ()))
            self.assertFalse(bool(result.insights.query_stage.get('vector_query_planned')))
            self.assertNotIn('markdown_vector_index_missing', result.insights.runtime_warnings)
        finally:
            service.close()

    def test_markdown_query_reports_cpu_ready_when_semantic_runtime_is_healthy_without_cuda(self) -> None:
        data_paths = ensure_data_paths(str(TEST_DATA_ROOT / 'query_runtime_cpu_ready'))
        config = AppConfig(vault_path=str(SAMPLE_ROOT), data_root=str(data_paths.global_root), vector_backend='lancedb', vector_device='auto', reranker_enabled=False)
        service = OmniClipService(config, data_paths)
        service.vector_index = _StubVectorIndex()
        try:
            with patch.object(service, '_ensure_vector_runtime_ready', return_value=None):
                service.rebuild_index()
            with patch('omniclip_rag.service.runtime_dependency_issue', return_value=None),                  patch('omniclip_rag.service.planned_vector_device', return_value='cpu'):
                result = service.query('块嵌入', limit=5, score_threshold=0, allowed_families={'markdown'})
            self.assertTrue(result.hits)
            self.assertIn('markdown_vector_cpu_ready', result.insights.runtime_warnings)
            self.assertNotIn('markdown_vector_runtime_unavailable', result.insights.runtime_warnings)
        finally:
            service.close()

    def test_markdown_query_reports_cuda_execution_when_vector_and_reranker_run_on_gpu(self) -> None:
        data_paths = ensure_data_paths(str(TEST_DATA_ROOT / 'query_runtime_cuda_ready'))
        config = AppConfig(
            vault_path=str(SAMPLE_ROOT),
            data_root=str(data_paths.global_root),
            vector_backend='lancedb',
            vector_device='cuda',
            reranker_enabled=True,
        )
        service = OmniClipService(config, data_paths)
        service.vector_index = _GpuVectorIndex()
        service.reranker = _CudaReranker()
        progress: list[dict[str, object]] = []
        vector_started_after_stage: list[bool] = []

        original_search = service.vector_index.search

        def observed_search(query_text, limit):
            vector_started_after_stage.append(
                bool(progress) and progress[-1].get('stage_status') == 'vector'
            )
            return original_search(query_text, limit)

        service.vector_index.search = observed_search
        try:
            with patch.object(service, '_ensure_vector_runtime_ready', return_value=None), \
                 patch('omniclip_rag.service.planned_vector_device', return_value='cuda'):
                service.rebuild_index()
                chunk_row = service.store.connection.execute(
                    "SELECT chunk_id FROM chunks ORDER BY chunk_id LIMIT 1"
                ).fetchone()
                self.assertIsNotNone(chunk_row)
                service.vector_index.injected = [SimpleNamespace(chunk_id=chunk_row['chunk_id'], score=0.95)]
                result = service.query(
                    '块嵌入',
                    limit=5,
                    score_threshold=0,
                    allowed_families={'markdown'},
                    on_progress=progress.append,
                )
            self.assertTrue(result.hits)
            self.assertEqual(vector_started_after_stage, [True])
            stages = [str(item.get('stage_status') or '') for item in progress]
            self.assertLess(stages.index('candidate'), stages.index('vector'))
            self.assertLess(stages.index('vector'), stages.index('rank'))
            self.assertLess(stages.index('rank'), stages.index('rerank'))
            self.assertIn('markdown_vector_cuda_ready', result.insights.runtime_warnings)
            self.assertIn('markdown_reranker_cuda_ready', result.insights.runtime_warnings)
            self.assertNotIn('markdown_vector_system_memory_to_cpu', result.insights.runtime_warnings)
            self.assertEqual(result.insights.query_stage['vector_actual_device'], 'cuda:0')
            self.assertEqual(result.insights.query_stage['reranker_actual_device'], 'cuda:0')
        finally:
            service.close()

    def test_query_reports_actionable_reranker_failure_details(self) -> None:
        data_paths = ensure_data_paths(str(TEST_DATA_ROOT / 'query_reranker_failure'))
        config = AppConfig(
            vault_path=str(SAMPLE_ROOT),
            data_root=str(data_paths.global_root),
            vector_backend='disabled',
            reranker_enabled=True,
        )
        service = OmniClipService(config, data_paths)
        service.reranker = _FailingReranker()
        try:
            service.rebuild_index()
            result = service.query(
                '块嵌入',
                limit=5,
                score_threshold=0,
                allowed_families={'markdown'},
            )
            self.assertTrue(result.hits)
            self.assertIn('markdown_reranker_unavailable', result.insights.runtime_warnings)
            self.assertEqual(result.insights.query_stage['reranker_error_class'], 'OSError')
            self.assertEqual(
                result.insights.query_stage['reranker_error_message'],
                'model shard cannot be opened',
            )
            requirement = result.insights.runtime_requirements[0]
            self.assertEqual(requirement['kind'], 'reranker')
            self.assertEqual(requirement['error_message'], 'model shard cannot be opened')
        finally:
            service.close()

    def test_single_character_query_skips_vector_noise(self) -> None:
        vault_copy = ROOT / ".tmp" / "single_char_vault_test"
        data_root = ROOT / ".tmp" / "single_char_data_test"
        vault_copy.mkdir(parents=True, exist_ok=True)
        (vault_copy / "page_a.md").write_text("- 鞋子记录\n  id:: 11111111-1111-1111-1111-111111111111\n", encoding="utf-8")
        (vault_copy / "page_b.md").write_text("- 完全无关的日志\n  id:: 22222222-2222-2222-2222-222222222222\n", encoding="utf-8")
        data_paths = ensure_data_paths(str(data_root))
        config = AppConfig(vault_path=str(vault_copy), data_root=str(data_paths.global_root))
        service = OmniClipService(config, data_paths)
        vector_stub = _InjectVectorIndex()
        service.vector_index = vector_stub
        try:
            service.rebuild_index()
            page_b_chunk = service.store.connection.execute(
                "SELECT chunk_id FROM chunks WHERE source_path = 'page_b.md' LIMIT 1"
            ).fetchone()["chunk_id"]
            vector_stub.injected = [SimpleNamespace(chunk_id=page_b_chunk, score=0.99)]
            hits, context = service.query("鞋", limit=5)
            self.assertTrue(hits)
            self.assertNotIn("page_b", {hit.title for hit in hits})
            self.assertNotIn("完全无关的日志", context)
        finally:
            service.close()
    def test_bootstrap_reranker_works_when_disabled(self) -> None:
        data_paths = ensure_data_paths(str(TEST_DATA_ROOT / 'bootstrap_reranker_disabled'))
        config = AppConfig(vault_path=str(SAMPLE_ROOT), data_root=str(data_paths.global_root), reranker_enabled=False)
        service = OmniClipService(config, data_paths)
        try:
            with patch('omniclip_rag.service.CrossEncoderReranker') as reranker_cls:
                reranker_cls.return_value.warmup.return_value = {'backend': 'cross-encoder', 'model': config.reranker_model, 'model_ready': True}
                result = service.bootstrap_reranker()
            reranker_cls.assert_called_once()
            reranker_cls.return_value.warmup.assert_called_once_with(
                allow_download=True,
                download_source='official',
                download_log=None,
                warmup_after_download=False,
            )
            self.assertTrue(result['model_ready'])
        finally:
            service.close()

    def test_bootstrap_model_downloads_snapshot_without_vector_runtime(self) -> None:
        data_paths = ensure_data_paths(str(TEST_DATA_ROOT / 'bootstrap_model_only'))
        config = AppConfig(vault_path=str(SAMPLE_ROOT), data_root=str(data_paths.global_root), vector_backend='lancedb', vector_device='cuda')
        service = OmniClipService(config, data_paths)
        try:
            with patch('omniclip_rag.service.prepare_local_model_snapshot', return_value={'model_ready': True, 'model': config.vector_model}) as prepare_mock, \
                 patch('omniclip_rag.service.runtime_dependency_issue', return_value='runtime missing') as runtime_mock:
                result = service.bootstrap_model()
            prepare_mock.assert_called_once_with(
                config,
                data_paths,
                allow_download=True,
                download_source='official',
                download_log=None,
            )
            runtime_mock.assert_not_called()
            self.assertTrue(result['model_ready'])
        finally:
            service.close()

    def test_bootstrap_model_forwards_requested_download_source(self) -> None:
        data_paths = ensure_data_paths(str(TEST_DATA_ROOT / 'bootstrap_model_mirror'))
        config = AppConfig(vault_path=str(SAMPLE_ROOT), data_root=str(data_paths.global_root), vector_backend='lancedb')
        service = OmniClipService(config, data_paths)
        try:
            with patch('omniclip_rag.service.prepare_local_model_snapshot', return_value={'model_ready': True, 'model': config.vector_model}) as prepare_mock:
                service.bootstrap_model(download_source='mirror')
            prepare_mock.assert_called_once_with(
                config,
                data_paths,
                allow_download=True,
                download_source='mirror',
                download_log=None,
            )
        finally:
            service.close()

    def test_bootstrap_reranker_forwards_requested_download_source_and_log(self) -> None:
        data_paths = ensure_data_paths(str(TEST_DATA_ROOT / 'bootstrap_reranker_mirror'))
        config = AppConfig(vault_path=str(SAMPLE_ROOT), data_root=str(data_paths.global_root), reranker_enabled=True)
        service = OmniClipService(config, data_paths)
        callback = lambda _message: None
        try:
            with patch('omniclip_rag.service.CrossEncoderReranker') as reranker_cls:
                reranker_cls.return_value.warmup.return_value = {'backend': 'cross-encoder', 'model': config.reranker_model, 'model_ready': True}
                service.bootstrap_reranker(download_source='mirror', download_log=callback)
            reranker_cls.return_value.warmup.assert_called_once_with(
                allow_download=True,
                download_source='mirror',
                download_log=callback,
                warmup_after_download=False,
            )
        finally:
            service.close()

    def test_query_skips_reranker_when_disabled_even_if_instance_exists(self) -> None:
        vault_copy = ROOT / '.tmp' / 'reranker_disabled_vault_test'
        data_root = ROOT / '.tmp' / 'reranker_disabled_data_test'
        vault_copy.mkdir(parents=True, exist_ok=True)
        (vault_copy / 'page_a.md').write_text('- 我的日程\n  id:: 11111111-1111-1111-1111-111111111111\n', encoding='utf-8')
        (vault_copy / 'page_b.md').write_text('- 我的待办\n  id:: 22222222-2222-2222-2222-222222222222\n', encoding='utf-8')
        data_paths = ensure_data_paths(str(data_root))
        config = AppConfig(vault_path=str(vault_copy), data_root=str(data_paths.global_root), vector_backend='disabled', reranker_enabled=False)
        service = OmniClipService(config, data_paths)
        reranker_called: list[bool] = []

        class _GuardReranker:
            def warmup(self, *, allow_download: bool = False):
                return {'backend': 'guard'}
            def rerank(self, query_text: str, hits: list[SearchHit], candidate_limit: int):
                reranker_called.append(True)
                raise AssertionError('reranker should stay disabled')

        service.reranker = _GuardReranker()
        service.vector_index = _StubVectorIndex()
        try:
            service.rebuild_index()
            result = service.query('我的', limit=10, score_threshold=0)
            self.assertTrue(result.hits)
            self.assertEqual(reranker_called, [])
            self.assertFalse(result.insights.reranker.applied)
            self.assertEqual(result.insights.reranker.skipped_reason, 'disabled')
        finally:
            service.close()

    def test_query_filters_by_final_reranked_score(self) -> None:
        vault_copy = ROOT / ".tmp" / "threshold_rerank_vault_test"
        data_root = ROOT / ".tmp" / "threshold_rerank_data_test"
        vault_copy.mkdir(parents=True, exist_ok=True)
        (vault_copy / "page_a.md").write_text("- 我的日程\n  id:: 11111111-1111-1111-1111-111111111111\n", encoding="utf-8")
        (vault_copy / "page_b.md").write_text("- 我的待办\n  id:: 22222222-2222-2222-2222-222222222222\n", encoding="utf-8")
        data_paths = ensure_data_paths(str(data_root))
        config = AppConfig(vault_path=str(vault_copy), data_root=str(data_paths.global_root), reranker_enabled=True)
        service = OmniClipService(config, data_paths)
        service.vector_index = _StubVectorIndex()
        service.reranker = _LoweringReranker()
        try:
            service.rebuild_index()
            result = service.query("我的", limit=39, score_threshold=35)
            self.assertTrue(result.hits)
            self.assertTrue(all(hit.score >= 35 for hit in result.hits))
            self.assertEqual(service.reranker.last_candidate_limit, min(2, max(39, build_query_profile("我的", 39).hydration_pool_size)))
        finally:
            service.close()

    def test_query_only_reranks_candidates_passing_entry_threshold(self) -> None:
        vault_copy = ROOT / ".tmp" / "entry_threshold_rerank_vault"
        data_root = ROOT / ".tmp" / "entry_threshold_rerank_data"
        vault_copy.mkdir(parents=True, exist_ok=True)
        (vault_copy / "page_a.md").write_text("- 我的日程\n  id:: 11111111-1111-1111-1111-111111111111\n", encoding="utf-8")
        (vault_copy / "page_b.md").write_text("- 无关条目\n  id:: 22222222-2222-2222-2222-222222222222\n", encoding="utf-8")
        data_paths = ensure_data_paths(str(data_root))
        config = AppConfig(vault_path=str(vault_copy), data_root=str(data_paths.global_root), reranker_enabled=True)
        service = OmniClipService(config, data_paths)

        seen_inputs: list[list[str]] = []

        class _RecordingReranker:
            def warmup(self, *, allow_download: bool = False):
                return {'backend': 'recording'}

            def rerank(self, query_text: str, hits: list[SearchHit], candidate_limit: int):
                del query_text, candidate_limit
                seen_inputs.append([h.chunk_id for h in hits])
                return hits, RerankOutcome(enabled=True, applied=bool(hits), candidate_count=len(hits), reranked_count=len(hits))

        service.vector_index = _InjectVectorIndex()
        service.reranker = _RecordingReranker()
        try:
            service.rebuild_index()
            # Vector score 0.30 produces fused score < 35.0; lexical hit for "日程" passes >= 35.0
            row_b = service.store.connection.execute(
                "SELECT chunk_id FROM chunks WHERE source_path = 'page_b.md' LIMIT 1"
            ).fetchone()["chunk_id"]
            service.vector_index.injected = [SimpleNamespace(chunk_id=row_b, score=0.30)]
            result = service.query("日程", limit=10, score_threshold=35.0)
            self.assertTrue(result.hits)
            self.assertEqual(len(seen_inputs), 1)
            self.assertNotIn(row_b, seen_inputs[0])
            self.assertTrue(all(h.source_path == 'page_a.md' for h in result.hits))
        finally:
            service.close()
    def test_semantic_only_hits_keep_reasonable_score_floor(self) -> None:
        vault_copy = ROOT / ".tmp" / "semantic_floor_vault_test"
        data_root = ROOT / ".tmp" / "semantic_floor_data_test"
        vault_copy.mkdir(parents=True, exist_ok=True)
        (vault_copy / "page_a.md").write_text("- 鞋履搭配\n  id:: 77777777-7777-7777-7777-777777777777\n", encoding="utf-8")
        data_paths = ensure_data_paths(str(data_root))
        config = AppConfig(vault_path=str(vault_copy), data_root=str(data_paths.global_root), vector_backend='lancedb')
        service = OmniClipService(config, data_paths)
        vector_stub = _InjectVectorIndex()
        service.vector_index = vector_stub
        try:
            service.rebuild_index()
            page_chunk = service.store.connection.execute(
                "SELECT chunk_id FROM chunks WHERE source_path = 'page_a.md' LIMIT 1"
            ).fetchone()["chunk_id"]
            vector_stub.injected = [SimpleNamespace(chunk_id=page_chunk, score=0.32)]
            hits, _ = service.query("穿搭风格", limit=3, score_threshold=12)
            self.assertTrue(hits)
            self.assertGreaterEqual(hits[0].score, 12.0)
            self.assertIn("语义相似", hits[0].reason)
        finally:
            service.close()
    def test_query_merges_vector_only_candidates(self) -> None:
        vault_copy = ROOT / ".tmp" / "vector_merge_vault_test"
        data_root = ROOT / ".tmp" / "vector_merge_data_test"
        vault_copy.mkdir(parents=True, exist_ok=True)
        (vault_copy / "page_a.md").write_text("- 鞋子记录\n  id:: 11111111-1111-1111-1111-111111111111\n", encoding="utf-8")
        (vault_copy / "page_b.md").write_text("- 足部装备\n  id:: 22222222-2222-2222-2222-222222222222\n", encoding="utf-8")
        data_paths = ensure_data_paths(str(data_root))
        config = AppConfig(vault_path=str(vault_copy), data_root=str(data_paths.global_root), vector_backend='lancedb')
        service = OmniClipService(config, data_paths)
        vector_stub = _InjectVectorIndex()
        service.vector_index = vector_stub
        try:
            service.rebuild_index()
            page_b_chunk = service.store.connection.execute(
                "SELECT chunk_id FROM chunks WHERE source_path = 'page_b.md' LIMIT 1"
            ).fetchone()["chunk_id"]
            vector_stub.injected = [SimpleNamespace(chunk_id=page_b_chunk, score=0.97)]
            hits, _ = service.query("鞋子", limit=5)
            self.assertGreaterEqual(len(hits), 2)
            self.assertIn("page_a", {hit.title for hit in hits})
            self.assertIn("page_b", {hit.title for hit in hits})
        finally:
            service.close()
    def test_context_pack_merges_same_parent_siblings(self) -> None:
        hits = [
            SearchHit(
                score=96.0,
                title='如何极致的用好MyLifeOrganized',
                anchor='总结 > 第二部分 > 步骤三 > 区分“日程”与“待办” > 核心原则',
                source_path='pages/mlo.md',
                rendered_text='',
                chunk_id='a',
                display_text='- **总结**\n    - **第二部分**\n        - **步骤三**\n            - **区分“日程”与“待办”**\n                - **核心原则**：MLO 是待办，不是日程表。',
            ),
            SearchHit(
                score=95.0,
                title='如何极致的用好MyLifeOrganized',
                anchor='总结 > 第二部分 > 步骤三 > 区分“日程”与“待办” > 如何操作',
                source_path='pages/mlo.md',
                rendered_text='',
                chunk_id='b',
                display_text='- **总结**\n    - **第二部分**\n        - **步骤三**\n            - **区分“日程”与“待办”**\n                - **如何操作**：固定出席型事务放进日历，而不是待办。',
            ),
            SearchHit(
                score=94.0,
                title='如何极致的用好MyLifeOrganized',
                anchor='总结 > 第二部分 > 步骤三 > 区分“日程”与“待办” > 极致用法',
                source_path='pages/mlo.md',
                rendered_text='',
                chunk_id='c',
                display_text='- **总结**\n    - **第二部分**\n        - **步骤三**\n            - **区分“日程”与“待办”**\n                - **极致用法**：与日历双向同步，保持待办列表纯净。',
            ),
        ]
        context = OmniClipService.compose_context_pack_text('我的日程', hits)
        self.assertEqual(context.count('笔记片段1：'), 1)
        self.assertEqual(context.count('笔记片段2：'), 0)
        self.assertIn('**核心原则**', context)
        self.assertIn('**如何操作**', context)
        self.assertIn('**极致用法**', context)
    def test_context_pack_redacts_core_secrets(self) -> None:
        vault_copy = ROOT / ".tmp" / "redact_vault_test"
        data_root = ROOT / ".tmp" / "redact_data_test"
        vault_copy.mkdir(parents=True, exist_ok=True)
        (vault_copy / "付款记录.md").write_text(
            "- 付款记录\n  - 鞋子订单\n    - 密码: abc123456\n    - 备注: 已付款\n",
            encoding="utf-8",
        )
        data_paths = ensure_data_paths(str(data_root))
        config = AppConfig(vault_path=str(vault_copy), data_root=str(data_paths.global_root))
        service = OmniClipService(config, data_paths)
        service.vector_index = _StubVectorIndex()
        try:
            service.rebuild_index()
            hits, context = service.query("密码", limit=3)
            self.assertTrue(hits)
            self.assertIn("[被RAG过滤/Filtered by RAG]", context)
            self.assertNotIn("abc123456", context)
        finally:
            service.close()
    def test_context_pack_resolves_block_ref_without_uuid(self) -> None:
        vault_copy = ROOT / ".tmp" / "ref_vault_test"
        data_root = ROOT / ".tmp" / "ref_data_test"
        vault_copy.mkdir(parents=True, exist_ok=True)
        (vault_copy / "穿着.md").write_text(
            "- 黄帝客\n"
            "  id:: 33333333-3333-3333-3333-333333333333\n"
            "  - 1:1底 7000步\n"
            "- 我今天的穿着\n"
            "  - ((33333333-3333-3333-3333-333333333333))\n",
            encoding="utf-8",
        )
        data_paths = ensure_data_paths(str(data_root))
        config = AppConfig(vault_path=str(vault_copy), data_root=str(data_paths.global_root))
        service = OmniClipService(config, data_paths)
        service.vector_index = _StubVectorIndex()
        try:
            service.rebuild_index()
            hits, context = service.query("穿着", limit=3)
            self.assertTrue(hits)
            self.assertIn("黄帝客", context)
            self.assertNotIn("33333333-3333-3333-3333-333333333333", context)
        finally:
            service.close()
    def test_query_dedupes_overlapping_and_duplicate_fragments(self) -> None:
        vault_copy = ROOT / ".tmp" / "dedupe_vault_test"
        data_root = ROOT / ".tmp" / "dedupe_data_test"
        vault_copy.mkdir(parents=True, exist_ok=True)
        (vault_copy / "手机笔记.md").write_text(
            "- 鞋子记录\n"
            "  - 棕色鞋\n"
            "    - 20260219 9000步\n"
            "  - 白鞋\n"
            "    - 20250228 7000步最跟部已经磨开\n"
            "- 鞋底胶综合硬度不如木片，是否能垫小木片\n",
            encoding="utf-8",
        )
        (vault_copy / "2026-02-24T11_42_55.580Z.android.md").write_text(
            "- 鞋子记录\n"
            "  - 棕色鞋\n"
            "    - 20260219 9000步\n"
            "  - 白鞋\n"
            "    - 20250228 7000步最跟部已经磨开\n",
            encoding="utf-8",
        )
        data_paths = ensure_data_paths(str(data_root))
        config = AppConfig(vault_path=str(vault_copy), data_root=str(data_paths.global_root))
        service = OmniClipService(config, data_paths)
        service.vector_index = _StubVectorIndex()
        try:
            service.rebuild_index()
            hits, context = service.query("鞋", limit=5)
            self.assertGreaterEqual([hit.title for hit in hits].count("手机笔记"), 2)
            self.assertIn("手机笔记", {hit.title for hit in hits})
            self.assertIn("鞋底胶综合硬度不如木片", context)
            self.assertEqual(sum(1 for hit in hits if hit.title == "手机笔记" and hit.anchor.startswith("鞋子记录")), 2)
        finally:
            service.close()
    def test_ai_collaboration_export_mode_adds_guidance_without_changing_hits(self) -> None:
        vault_copy = ROOT / '.tmp' / 'ai_collab_vault_test'
        data_root = ROOT / '.tmp' / 'ai_collab_data_test'
        vault_copy.mkdir(parents=True, exist_ok=True)
        (vault_copy / '手机笔记.md').write_text('- 鞋子记录\n  - 棕色鞋\n    - 20260219 9000步\n', encoding='utf-8')
        data_paths = ensure_data_paths(str(data_root))
        config = AppConfig(vault_path=str(vault_copy), data_root=str(data_paths.global_root), context_export_mode='ai-collab')
        service = OmniClipService(config, data_paths)
        service.vector_index = _StubVectorIndex()
        try:
            service.rebuild_index()
            result = service.query('鞋', limit=3)
            self.assertTrue(result.hits)
            self.assertIn('AI协作模式', result.context_text)
            self.assertIn('检索关键词', result.context_text)
        finally:
            service.close()
    def test_query_supports_page_blocklist_rules(self) -> None:
        vault_copy = ROOT / ".tmp" / "page_block_vault_test"
        data_root = ROOT / ".tmp" / "page_block_data_test"
        vault_copy.mkdir(parents=True, exist_ok=True)
        (vault_copy / "2026-02-24T11_42_55.580Z.android.md").write_text("- 棕色鞋\n  - 20260219 9000步\n", encoding="utf-8")
        (vault_copy / "手机笔记.md").write_text("- 鞋子记录\n  - 棕色鞋\n    - 20260219 9000步\n", encoding="utf-8")
        data_paths = ensure_data_paths(str(data_root))
        config = AppConfig(
            vault_path=str(vault_copy),
            data_root=str(data_paths.global_root),
            page_blocklist_rules="1\t^2026-.*\\.android$\n0\t^手机笔记$",
        )
        service = OmniClipService(config, data_paths)
        service.vector_index = _StubVectorIndex()
        try:
            service.rebuild_index()
            hits, context = service.query("鞋", limit=5)
            self.assertTrue(hits)
            self.assertEqual({hit.title for hit in hits}, {"手机笔记"})
            self.assertIn("手机笔记", context)
            self.assertNotIn("2026-02-24T11_42_55.580Z.android", context)
        finally:
            service.close()
    def test_reindex_updates_changed_file(self) -> None:
        vault_copy = ROOT / ".tmp" / "watch_vault_test"
        data_root = ROOT / ".tmp" / "watch_data_test"
        shutil.copytree(SAMPLE_ROOT, vault_copy)
        data_paths = ensure_data_paths(str(data_root))
        config = AppConfig(vault_path=str(vault_copy), data_root=str(data_paths.global_root))
        service = OmniClipService(config, data_paths)
        try:
            service.rebuild_index()
            target = vault_copy / "pages" / "笔记样本.md"
            with target.open("a", encoding="utf-8") as handle:
                handle.write("\n- 热更新查询验证\n  id:: 22222222-2222-2222-2222-222222222222\n")
            service.reindex_paths(["pages/笔记样本.md"], [])
            hits, _ = service.query("热更新查询验证", limit=3)
            self.assertTrue(hits)
            self.assertEqual(hits[0].anchor, "热更新查询验证")
        finally:
            service.close()
    def test_reindex_keeps_previous_index_when_changed_file_is_temporarily_unreadable(self) -> None:
        vault_copy = ROOT / '.tmp' / 'reindex_locked_vault_test'
        data_root = ROOT / '.tmp' / 'reindex_locked_data_test'
        vault_copy.mkdir(parents=True, exist_ok=True)
        target = vault_copy / 'page_a.md'
        target.write_text('- 旧内容\n  id:: dddddddd-dddd-dddd-dddd-dddddddddddd\n', encoding='utf-8')
        data_paths = ensure_data_paths(str(data_root))
        config = AppConfig(vault_path=str(vault_copy), data_root=str(data_paths.global_root))
        service = OmniClipService(config, data_paths)
        service.vector_index = _StubVectorIndex()
        try:
            service.rebuild_index()
            target.write_text('- 新内容\n  id:: dddddddd-dddd-dddd-dddd-dddddddddddd\n', encoding='utf-8')
            with patch('omniclip_rag.parser.parse_markdown_file', side_effect=PermissionError('locked')):
                stats = service.reindex_paths(['page_a.md'], [])
            old_hits, _ = service.query('旧内容', limit=3)
            new_hits, _ = service.query('新内容', limit=3)
            self.assertTrue(old_hits)
            self.assertFalse(new_hits)
            self.assertIn('page_a.md', stats.get('skipped_changed_paths', []))
        finally:
            service.close()
    def test_reindex_marks_vector_state_dirty_then_repairs_it(self) -> None:
        vault_copy = ROOT / '.tmp' / 'vector_dirty_vault_test'
        data_root = ROOT / '.tmp' / 'vector_dirty_data_test'
        vault_copy.mkdir(parents=True, exist_ok=True)
        target = vault_copy / 'page_a.md'
        target.write_text('- 初始内容\n  id:: eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee\n', encoding='utf-8')
        data_paths = ensure_data_paths(str(data_root))
        config = AppConfig(vault_path=str(vault_copy), data_root=str(data_paths.global_root))
        service = OmniClipService(config, data_paths)
        service.vector_index = _StubVectorIndex()
        try:
            service.rebuild_index()
            failing_vector = _FailingVectorIndex()
            service.vector_index = failing_vector
            target.write_text('- 更新内容\n  id:: eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee\n', encoding='utf-8')
            stats = service.reindex_paths(['page_a.md'], [])
            self.assertEqual(stats.get('vector_dirty'), 1)
            self.assertIn('page_a.md', (service._read_watch_state() or {}).get('dirty_vector_paths', []))
            hits, _ = service.query('更新内容', limit=3)
            self.assertTrue(hits)
            snapshot, _ = service._snapshot_safe()
            repair_events = service._repair_watch_state(snapshot or {})
            self.assertTrue(repair_events)
            self.assertIsNone(service._read_watch_state())
            self.assertGreaterEqual(len(failing_vector.upsert_batches), 2)
        finally:
            service.close()

    def test_watch_repair_clears_stale_missing_paths_instead_of_spinning(self) -> None:
        vault_copy = ROOT / '.tmp' / 'stale_watch_repair_vault_test'
        data_root = ROOT / '.tmp' / 'stale_watch_repair_data_test'
        shutil.rmtree(data_root, ignore_errors=True)
        shutil.rmtree(vault_copy, ignore_errors=True)
        vault_copy.mkdir(parents=True, exist_ok=True)
        data_paths = ensure_data_paths(str(data_root), str(vault_copy))
        config = AppConfig(
            vault_path=str(vault_copy),
            data_root=str(data_paths.global_root),
            vector_backend='disabled',
        )
        service = OmniClipService(config, data_paths)
        try:
            service._update_watch_state(
                add_paths=['already-removed.md'],
                add_vector_paths=['already-removed.md'],
            )
            events = service._repair_watch_state({})
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]['stale_paths'], 1)
            self.assertEqual(events[0]['stale_vector_paths'], 1)
            self.assertIsNone(service._read_watch_state())
        finally:
            service.close()
            shutil.rmtree(data_root, ignore_errors=True)
            shutil.rmtree(vault_copy, ignore_errors=True)
    def test_snapshot_safe_reports_vault_offline_instead_of_empty_snapshot(self) -> None:
        vault_copy = ROOT / '.tmp' / 'snapshot_offline_vault_test'
        data_root = ROOT / '.tmp' / 'snapshot_offline_data_test'
        vault_copy.mkdir(parents=True, exist_ok=True)
        (vault_copy / 'page_a.md').write_text('- 初始内容\n', encoding='utf-8')
        data_paths = ensure_data_paths(str(data_root))
        config = AppConfig(vault_path=str(vault_copy), data_root=str(data_paths.global_root))
        service = OmniClipService(config, data_paths)
        service.vector_index = _StubVectorIndex()
        try:
            service.rebuild_index()
            shutil.rmtree(vault_copy)
            snapshot, reason = service._snapshot_safe()
            self.assertIsNone(snapshot)
            self.assertIn('vault', (reason or '').lower())
        finally:
            service.close()
    def test_rebuild_skips_unreadable_markdown_files(self) -> None:
        data_paths = ensure_data_paths(str(TEST_DATA_ROOT))
        config = AppConfig(vault_path=str(SAMPLE_ROOT), data_root=str(data_paths.global_root))
        service = OmniClipService(config, data_paths)
        service.vector_index = _StubVectorIndex()
        original_parse = parser_module.parse_markdown_file
        def side_effect(vault_root, absolute_path):
            if absolute_path.name == "这是一个标题点击后可以进入另外一篇笔记.md":
                raise PermissionError("denied")
            return original_parse(vault_root, absolute_path)
        try:
            with patch("omniclip_rag.parser.parse_markdown_file", side_effect=side_effect):
                stats = service.rebuild_index()
            self.assertGreaterEqual(stats["files"], 1)
            self.assertGreaterEqual(stats["chunks"], 1)
        finally:
            service.close()
    def test_rebuild_demotes_duplicate_block_ids_instead_of_crashing(self) -> None:
        vault_copy = ROOT / '.tmp' / 'duplicate_vault_test'
        data_root = ROOT / '.tmp' / 'duplicate_data_test'
        if vault_copy.exists():
            shutil.rmtree(vault_copy)
        if data_root.exists():
            shutil.rmtree(data_root)
        vault_copy.mkdir(parents=True, exist_ok=True)
        (vault_copy / 'page_a.md').write_text(
            '- 第一块\n  id:: 11111111-1111-1111-1111-111111111111\n',
            encoding='utf-8',
        )
        (vault_copy / 'page_b.md').write_text(
            '- 第二块\n  id:: 11111111-1111-1111-1111-111111111111\n',
            encoding='utf-8',
        )
        data_paths = ensure_data_paths(str(data_root))
        config = AppConfig(vault_path=str(vault_copy), data_root=str(data_paths.global_root))
        service = OmniClipService(config, data_paths)
        service.vector_index = _StubVectorIndex()
        try:
            stats = service.rebuild_index()
            self.assertEqual(stats['files'], 2)
            self.assertEqual(stats['duplicate_block_ids'], 1)
            rows = service.store.connection.execute(
                'SELECT source_path, block_id, properties_json FROM chunks ORDER BY source_path'
            ).fetchall()
            self.assertEqual(rows[0]['block_id'], '11111111-1111-1111-1111-111111111111')
            self.assertIsNone(rows[1]['block_id'])
            self.assertIn('_duplicate_block_id', rows[1]['properties_json'])
        finally:
            service.close()
    def test_rebuild_waits_while_paused_then_continues(self) -> None:
        vault_copy = ROOT / '.tmp' / 'paused_vault_test'
        data_root = ROOT / '.tmp' / 'paused_data_test'
        vault_copy.mkdir(parents=True, exist_ok=True)
        (vault_copy / 'page_a.md').write_text('- 第一块\n  id:: cccccccc-cccc-cccc-cccc-cccccccccccc\n', encoding='utf-8')
        data_paths = ensure_data_paths(str(data_root))
        config = AppConfig(vault_path=str(vault_copy), data_root=str(data_paths.global_root))
        original_parse = parser_module.parse_markdown_file
        parse_called = threading.Event()
        pause_event = threading.Event()
        pause_event.set()
        outcome: dict[str, object] = {}
        def wrapped_parse(vault_root, absolute_path):
            parse_called.set()
            return original_parse(vault_root, absolute_path)
        def worker():
            service = OmniClipService(config, data_paths)
            service.vector_index = _StubVectorIndex()
            try:
                outcome['stats'] = service.rebuild_index(pause_event=pause_event)
            except Exception as exc:
                outcome['error'] = exc
            finally:
                service.close()
        thread = threading.Thread(target=worker, daemon=True)
        with patch('omniclip_rag.parser.parse_markdown_file', side_effect=wrapped_parse):
            thread.start()
            time.sleep(0.25)
            self.assertTrue(thread.is_alive())
            self.assertFalse(parse_called.is_set())
            pause_event.clear()
            thread.join(timeout=3)
        self.assertFalse(thread.is_alive())
        self.assertNotIn('error', outcome)
        self.assertEqual(outcome['stats']['files'], 1)
    def test_rebuild_can_resume_after_interruption(self) -> None:
        vault_copy = ROOT / '.tmp' / 'resume_vault_test'
        data_root = ROOT / '.tmp' / 'resume_data_test'
        vault_copy.mkdir(parents=True, exist_ok=True)
        (vault_copy / 'page_a.md').write_text('- 第一块\n  id:: aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa\n', encoding='utf-8')
        (vault_copy / 'page_b.md').write_text('- 第二块\n  id:: bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb\n', encoding='utf-8')
        data_paths = ensure_data_paths(str(data_root))
        config = AppConfig(vault_path=str(vault_copy), data_root=str(data_paths.global_root))
        service = OmniClipService(config, data_paths)
        service.vector_index = _StubVectorIndex()
        original_parse = parser_module.parse_markdown_file
        call_count = {'value': 0}
        def failing_parse(vault_root, absolute_path):
            call_count['value'] += 1
            if call_count['value'] == 2:
                raise RuntimeError('simulated crash')
            return original_parse(vault_root, absolute_path)
        try:
            with patch('omniclip_rag.parser.parse_markdown_file', side_effect=failing_parse):
                with self.assertRaises(RuntimeError):
                    service.rebuild_index()
            pending = service.pending_rebuild()
            self.assertIsNotNone(pending)
            self.assertEqual(pending['completed'], 1)
        finally:
            service.close()
        resumed = OmniClipService(config, data_paths)
        resumed.vector_index = _StubVectorIndex()
        try:
            stats = resumed.rebuild_index(resume=True)
            self.assertEqual(stats['files'], 2)
            self.assertIsNone(resumed.pending_rebuild())
        finally:
            resumed.close()
    def test_rebuild_resume_state_is_compact(self) -> None:
        vault_copy = ROOT / '.tmp' / 'resume_vault_test'
        data_root = ROOT / '.tmp' / 'resume_data_test'
        vault_copy.mkdir(parents=True, exist_ok=True)
        (vault_copy / 'page_a.md').write_text('- 第一块\n  id:: aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa\n', encoding='utf-8')
        (vault_copy / 'page_b.md').write_text('- 第二块\n  id:: bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb\n', encoding='utf-8')
        data_paths = ensure_data_paths(str(data_root))
        config = AppConfig(vault_path=str(vault_copy), data_root=str(data_paths.global_root))
        service = OmniClipService(config, data_paths)
        service.vector_index = _StubVectorIndex()
        original_parse = parser_module.parse_markdown_file
        call_count = {'value': 0}

        def failing_parse(vault_root, absolute_path):
            call_count['value'] += 1
            if call_count['value'] == 2:
                raise RuntimeError('simulated crash')
            return original_parse(vault_root, absolute_path)

        try:
            with patch('omniclip_rag.parser.parse_markdown_file', side_effect=failing_parse):
                with self.assertRaises(RuntimeError):
                    service.rebuild_index()
            payload = json.loads(service._rebuild_state_file.read_text(encoding='utf-8'))
            self.assertIn('manifest_signature', payload)
            self.assertNotIn('file_manifest', payload)
            self.assertNotIn('completed_paths', payload)
            self.assertEqual(int(payload.get('indexing_cursor', 0) or 0), 1)
        finally:
            service.close()

    def test_rebuild_can_resume_vector_stage_from_durable_cursor(self) -> None:
        vault_copy = ROOT / '.tmp' / 'vector_resume_vault_test'
        data_root = ROOT / '.tmp' / 'vector_resume_data_test'
        vault_copy.mkdir(parents=True, exist_ok=True)
        (vault_copy / 'page_a.md').write_text(
            '- 第一块\n  id:: 11111111-1111-1111-1111-111111111111\n- 第二块\n  id:: 22222222-2222-2222-2222-222222222222\n- 第三块\n  id:: 33333333-3333-3333-3333-333333333333\n',
            encoding='utf-8',
        )
        data_paths = ensure_data_paths(str(data_root))
        config = AppConfig(vault_path=str(vault_copy), data_root=str(data_paths.global_root))
        service = OmniClipService(config, data_paths)
        service.vector_index = _ResumeAwareVectorIndex(fail_once=True)
        try:
            with patch('omniclip_rag.service.REBUILD_VECTOR_RESUME_REWIND', 1):
                with self.assertRaises(RuntimeError):
                    service.rebuild_index()
                pending = service.pending_rebuild()
                self.assertIsNotNone(pending)
                self.assertEqual(pending['phase'], 'vectorizing')
                self.assertEqual(int(pending['completed']), 2)
        finally:
            service.close()

        resumed = OmniClipService(config, data_paths)
        tracker = _ResumeAwareVectorIndex(fail_once=False)
        resumed.vector_index = tracker
        try:
            with patch('omniclip_rag.service.REBUILD_VECTOR_RESUME_REWIND', 1):
                stats = resumed.rebuild_index(resume=True)
            self.assertEqual(stats['files'], 1)
            self.assertTrue(tracker.deleted_batches)
            self.assertEqual(tracker.rebuild_calls[0]['progress_offset'], 1)
            self.assertEqual(resumed.last_rebuild_timings['session_vectors'], len(tracker.rebuild_calls[0]['docs']))
            self.assertFalse(bool(tracker.rebuild_calls[0]['reset_index']))
        finally:
            resumed.close()

    def test_rebuild_watchdog_writes_diagnostic_report_when_progress_stalls(self) -> None:
        data_paths = ensure_data_paths(str(TEST_DATA_ROOT / 'watchdog_rebuild'))
        config = AppConfig(vault_path=str(SAMPLE_ROOT), data_root=str(data_paths.global_root))
        service = OmniClipService(config, data_paths)
        service.vector_index = _SlowVectorIndex()
        progress_events: list[dict[str, object]] = []
        try:
            with patch('omniclip_rag.service.REBUILD_WATCHDOG_INTERVAL_SECONDS', 0.02), \
                 patch('omniclip_rag.service.REBUILD_WATCHDOG_STALL_SECONDS', 0.05), \
                 patch('omniclip_rag.service.REBUILD_WATCHDOG_REPEAT_SECONDS', 0.05):
                service.rebuild_index(on_progress=lambda payload: progress_events.append(dict(payload)))
            self.assertTrue(any(bool(item.get('watchdog_stalled')) for item in progress_events))
            diagnostics = sorted((data_paths.logs_dir / 'diagnostics').glob('rebuild-watchdog-*.json'))
            self.assertTrue(diagnostics)
        finally:
            service.close()

    def test_rebuild_fails_fast_when_vector_runtime_is_not_ready(self) -> None:
        data_paths = ensure_data_paths(str(TEST_DATA_ROOT / 'runtime_precheck'))
        config = AppConfig(vault_path=str(SAMPLE_ROOT), data_root=str(data_paths.global_root), vector_backend='lancedb')
        service = OmniClipService(config, data_paths)
        service.vector_index = _StubVectorIndex()
        try:
            with patch('omniclip_rag.service.runtime_dependency_issue', return_value='当前还不能开始本地语义建库或向量查询。'):
                with self.assertRaises(RuntimeDependencyError):
                    service.rebuild_index()
        finally:
            service.close()
    def test_cancelled_rebuild_keeps_index_pending(self) -> None:
        vault_copy = ROOT / '.tmp' / 'cancelled_rebuild_vault_test'
        data_root = ROOT / '.tmp' / 'cancelled_rebuild_data_test'
        vault_copy.mkdir(parents=True, exist_ok=True)
        (vault_copy / 'page_a.md').write_text('- 第一块\n  id:: aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa\n', encoding='utf-8')
        (vault_copy / 'page_b.md').write_text('- 第二块\n  id:: bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb\n', encoding='utf-8')
        data_paths = ensure_data_paths(str(data_root))
        config = AppConfig(vault_path=str(vault_copy), data_root=str(data_paths.global_root))
        cancel_event = threading.Event()
        service = OmniClipService(config, data_paths)
        service.vector_index = _StubVectorIndex()
        try:
            def on_progress(payload: dict[str, object]) -> None:
                if str(payload.get('stage') or '') == 'indexing' and int(payload.get('current', 0) or 0) >= 1:
                    cancel_event.set()
            with self.assertRaises(BuildCancelledError):
                service.rebuild_index(on_progress=on_progress, cancel_event=cancel_event)
            snapshot = service.status_snapshot()
            self.assertEqual(snapshot['index_state'], 'pending')
            self.assertFalse(snapshot['index_ready'])
            self.assertFalse(snapshot['query_allowed'])
            self.assertIsNotNone(snapshot['pending_rebuild'])
            self.assertGreaterEqual(int((snapshot['stats'] or {}).get('chunks', 0) or 0), 1)
        finally:
            service.close()
    def test_watch_requires_ready_index_marker(self) -> None:
        vault_copy = ROOT / '.tmp' / 'watch_guard_vault_test'
        data_root = ROOT / '.tmp' / 'watch_guard_data_test'
        vault_copy.mkdir(parents=True, exist_ok=True)
        (vault_copy / 'page_a.md').write_text('- 第一块\n  id:: cccccccc-cccc-cccc-cccc-cccccccccccc\n', encoding='utf-8')
        data_paths = ensure_data_paths(str(data_root))
        config = AppConfig(vault_path=str(vault_copy), data_root=str(data_paths.global_root))
        service = OmniClipService(config, data_paths)
        service.vector_index = _StubVectorIndex()
        try:
            with self.assertRaises(RuntimeError):
                service.watch_until_stopped(threading.Event(), interval=0.01, force_polling=True)
            snapshot = service.status_snapshot()
            self.assertEqual(snapshot['index_state'], 'missing')
            self.assertFalse(snapshot['watch_allowed'])
            self.assertEqual(snapshot['stats'], {'files': 0, 'chunks': 0, 'refs': 0})
        finally:
            service.close()

    def test_reindex_cancellation_interrupts_vector_upsert_and_leaves_repair_state(self) -> None:
        vault_copy = ROOT / '.tmp' / 'watch_cancel_vault_test'
        data_root = ROOT / '.tmp' / 'watch_cancel_data_test'
        vault_copy.mkdir(parents=True, exist_ok=True)
        target = vault_copy / 'page_a.md'
        target.write_text('- 初始内容\n  id:: aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee\n', encoding='utf-8')
        data_paths = ensure_data_paths(str(data_root))
        config = AppConfig(vault_path=str(vault_copy), data_root=str(data_paths.global_root))
        service = OmniClipService(config, data_paths)
        service.vector_index = _StubVectorIndex()
        try:
            service.rebuild_index()
            cancellable_vector = _CancellableVectorIndex()
            service.vector_index = cancellable_vector
            target.write_text('- 更新内容\n  id:: aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee\n', encoding='utf-8')
            cancel_event = threading.Event()

            def request_cancel() -> None:
                if cancellable_vector.upsert_started.wait(2.0):
                    cancel_event.set()

            canceller = threading.Thread(target=request_cancel)
            canceller.start()
            with self.assertRaises(BuildCancelledError):
                service.reindex_paths(['page_a.md'], [], cancel_event=cancel_event)
            canceller.join(timeout=2.0)

            self.assertFalse(canceller.is_alive())
            self.assertTrue(cancel_event.is_set())
            self.assertIn('page_a.md', (service._read_watch_state() or {}).get('dirty_vector_paths', []))
        finally:
            service.close()

    def test_watch_with_pre_requested_stop_returns_without_starting_scan(self) -> None:
        data_paths = ensure_data_paths(str(ROOT / '.tmp' / 'watch_pre_stopped_data_test'))
        config = AppConfig(vault_path=str(SAMPLE_ROOT), data_root=str(data_paths.global_root))
        service = OmniClipService(config, data_paths)
        stop_event = threading.Event()
        stop_event.set()
        try:
            with patch.object(service, '_snapshot_safe', wraps=service._snapshot_safe) as snapshot_mock:
                service.watch_until_stopped(stop_event, interval=0.01, force_polling=True)
            snapshot_mock.assert_not_called()
        finally:
            service.close()

    def test_watchdog_idle_does_not_repeat_full_vault_scans(self) -> None:
        data_root = ROOT / '.tmp' / 'watchdog_idle_data_test'
        vault = ROOT / '.tmp' / 'watchdog_idle_vault_test'
        vault.mkdir(parents=True, exist_ok=True)
        (vault / 'page.md').write_text('- idle watch\n', encoding='utf-8')
        data_paths = ensure_data_paths(str(data_root), str(vault))
        config = AppConfig(
            vault_path=str(vault),
            data_root=str(data_paths.global_root),
            vector_backend='disabled',
        )
        service = OmniClipService(config, data_paths)
        service.vector_index = _StubVectorIndex()

        class FakeObserver:
            def schedule(self, handler, path, recursive=True):
                self.handler = handler

            def start(self):
                pass

            def stop(self):
                pass

            def join(self, timeout=None):
                pass

            def is_alive(self):
                return False

        try:
            service.rebuild_index()
            stop_event = threading.Event()
            runner_calls: list[tuple[list[str], list[str]]] = []
            stopper = threading.Timer(1.2, stop_event.set)
            with patch('omniclip_rag.service.Observer', FakeObserver), \
                 patch.object(service, '_snapshot_safe', wraps=service._snapshot_safe) as snapshot_mock:
                stopper.start()
                service.watch_until_stopped(
                    stop_event=stop_event,
                    interval=0.5,
                    reindex_runner=lambda changed, deleted, _stop: (
                        runner_calls.append((list(changed), list(deleted)))
                        or {'stats': service.store.stats(), 'events': []}
                    ),
                )
                stopper.join(timeout=2.0)
            self.assertFalse(stopper.is_alive())
            self.assertEqual(snapshot_mock.call_count, 1)
            self.assertEqual(runner_calls, [])
        finally:
            service.close()

    def test_watchdog_handler_waits_for_configured_quiet_period(self) -> None:
        vault = ROOT / '.tmp' / 'watchdog_debounce_vault_test'
        vault.mkdir(parents=True, exist_ok=True)
        target = vault / 'page.md'
        target.write_text('- first\n', encoding='utf-8')
        handler = _VaultEventHandler(vault, set())
        event = SimpleNamespace(is_directory=False, src_path=str(target), event_type='modified')

        with patch('omniclip_rag.service.time.time', return_value=100.0):
            handler.on_any_event(event)
        with patch('omniclip_rag.service.time.time', return_value=109.9):
            self.assertEqual(handler.pop_due_changes(10.0), ([], []))
        with patch('omniclip_rag.service.time.time', return_value=110.1):
            self.assertEqual(handler.pop_due_changes(10.0), (['page.md'], []))

    def test_watchdog_batches_offline_reconciliation_and_prioritizes_new_live_edit(self) -> None:
        data_root = ROOT / '.tmp' / 'watchdog_priority_data_test'
        vault = ROOT / '.tmp' / 'watchdog_priority_vault_test'
        shutil.rmtree(data_root, ignore_errors=True)
        shutil.rmtree(vault, ignore_errors=True)
        vault.mkdir(parents=True, exist_ok=True)
        offline_targets = []
        for index in range(9):
            target = vault / f'offline-{index}.md'
            target.write_text(f'- original {index}\n', encoding='utf-8')
            offline_targets.append(target)
        live_target = vault / 'live.md'
        live_target.write_text('- live original\n', encoding='utf-8')
        data_paths = ensure_data_paths(str(data_root), str(vault))
        config = AppConfig(
            vault_path=str(vault),
            data_root=str(data_paths.global_root),
            vector_backend='disabled',
            watch_resource_peak_percent=5,
        )
        service = OmniClipService(config, data_paths)

        class FakeObserver:
            latest = None

            def __init__(self):
                FakeObserver.latest = self
                self.handler = None

            def schedule(self, handler, path, recursive=True):
                self.handler = handler

            def start(self):
                pass

            def stop(self):
                pass

            def join(self, timeout=None):
                pass

            def is_alive(self):
                return False

        try:
            service.rebuild_index()
            for index, target in enumerate(offline_targets):
                target.write_text(f'- offline changed {index}\n', encoding='utf-8')

            stop_event = threading.Event()
            calls: list[tuple[list[str], list[str]]] = []
            updates: list[dict[str, object]] = []

            def runner(changed, deleted, _stop):
                calls.append((list(changed), list(deleted)))
                if len(calls) == 1:
                    live_target.write_text('- newest live edit\n', encoding='utf-8')
                    assert FakeObserver.latest is not None
                    assert FakeObserver.latest.handler is not None
                    FakeObserver.latest.handler.on_any_event(
                        SimpleNamespace(
                            is_directory=False,
                            src_path=str(live_target),
                            event_type='modified',
                        )
                    )
                    time.sleep(0.65)
                if len(calls) >= 3:
                    stop_event.set()
                return {'stats': service.store.stats(), 'events': []}

            with patch('omniclip_rag.service.Observer', FakeObserver):
                service.watch_until_stopped(
                    stop_event=stop_event,
                    interval=0.5,
                    reindex_runner=runner,
                    on_update=lambda payload: updates.append(dict(payload)),
                )

            self.assertGreaterEqual(len(calls), 2)
            self.assertEqual(len(calls[0][0]) + len(calls[0][1]), 4)
            self.assertEqual(calls[1], (['live.md'], []))
            reconcile_events = [
                event
                for payload in updates
                for event in payload.get('events', [])
                if event.get('kind') == 'reconcile_queued'
            ]
            self.assertEqual(len(reconcile_events), 1)
            self.assertEqual(reconcile_events[0]['total'], 9)
        finally:
            service.close()
            shutil.rmtree(data_root, ignore_errors=True)
            shutil.rmtree(vault, ignore_errors=True)

    def test_watch_backlog_eta_recalculates_from_completed_batches(self) -> None:
        now = [100.0]
        tracker = _WatchBacklogEta(clock=lambda: now[0])
        tracker.observe_pending(10)

        now[0] = 104.0
        first = tracker.record_batch(completed=2, remaining=8, batch_seconds=4.0)
        self.assertTrue(first['eta_tracked'])
        self.assertEqual(first['eta_completed'], 2)
        self.assertEqual(first['eta_total'], 10)
        self.assertEqual(first['eta_seconds'], 16)

        now[0] = 110.0
        second = tracker.record_batch(completed=2, remaining=6, batch_seconds=6.0)
        self.assertEqual(second['eta_completed'], 4)
        self.assertEqual(second['eta_samples'], 2)
        self.assertNotEqual(second['eta_seconds'], first['eta_seconds'])

        now[0] = 116.0
        completed = tracker.record_batch(completed=6, remaining=0, batch_seconds=6.0)
        self.assertEqual(completed['eta_completed'], 10)
        self.assertEqual(completed['eta_remaining'], 0)
        self.assertEqual(completed['eta_elapsed_seconds'], 16)

    def test_watch_backlog_uses_larger_fair_turn_without_changing_small_live_batch(self) -> None:
        data_root = ROOT / '.tmp' / 'watch_batch_limit_data_test'
        vault = ROOT / '.tmp' / 'watch_batch_limit_vault_test'
        shutil.rmtree(data_root, ignore_errors=True)
        shutil.rmtree(vault, ignore_errors=True)
        vault.mkdir(parents=True, exist_ok=True)
        data_paths = ensure_data_paths(str(data_root), str(vault))
        service = OmniClipService(
            AppConfig(
                vault_path=str(vault),
                data_root=str(data_paths.global_root),
                vector_backend='disabled',
                watch_resource_peak_percent=15,
            ),
            data_paths,
        )
        try:
            self.assertEqual(service._watch_batch_limit(3), 4)
            self.assertEqual(service._watch_batch_limit(4), 16)
            self.assertEqual(service._watch_batch_limit(1000), 16)
        finally:
            service.close()
            shutil.rmtree(data_root, ignore_errors=True)
            shutil.rmtree(vault, ignore_errors=True)

    @unittest.skipUnless(service_module.WATCHDOG_AVAILABLE, 'watchdog is not installed')
    def test_real_watchdog_applies_add_modify_delete_and_offline_restart_change(self) -> None:
        data_root = ROOT / '.tmp' / 'watchdog_real_data_test'
        vault = ROOT / '.tmp' / 'watchdog_real_vault_test'
        shutil.rmtree(data_root, ignore_errors=True)
        shutil.rmtree(vault, ignore_errors=True)
        vault.mkdir(parents=True, exist_ok=True)
        kept = vault / 'kept.md'
        removed = vault / 'removed.md'
        added = vault / 'added.md'
        kept.write_text('- initial content\n', encoding='utf-8')
        removed.write_text('- remove me\n', encoding='utf-8')
        data_paths = ensure_data_paths(str(data_root), str(vault))
        config = AppConfig(
            vault_path=str(vault),
            data_root=str(data_paths.global_root),
            vector_backend='disabled',
            watch_resource_peak_percent=90,
        )
        initial_service = OmniClipService(config, data_paths)
        try:
            initial_service.rebuild_index()
        finally:
            initial_service.close()

        def start_watch():
            stop_event = threading.Event()
            observer_ready = threading.Event()
            updates: list[dict[str, object]] = []
            errors: list[BaseException] = []
            real_observer = service_module.Observer

            class NotifyingObserver(real_observer):
                def start(self):
                    super().start()
                    observer_ready.set()

            def run() -> None:
                thread_paths = ensure_data_paths(str(data_root), str(vault))
                thread_service = OmniClipService(config, thread_paths)
                try:
                    with patch('omniclip_rag.service.Observer', NotifyingObserver):
                        thread_service.watch_until_stopped(
                            stop_event=stop_event,
                            interval=0.5,
                            on_update=lambda payload: updates.append(dict(payload)),
                        )
                except BaseException as exc:
                    errors.append(exc)
                finally:
                    thread_service.close()

            thread = threading.Thread(target=run)
            thread.start()
            self.assertTrue(observer_ready.wait(3.0))
            return stop_event, thread, updates, errors

        def wait_for_paths(
            updates: list[dict[str, object]],
            *,
            changed: set[str],
            deleted: set[str],
            timeout: float = 10.0,
        ) -> bool:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                seen_changed = {
                    path
                    for payload in list(updates)
                    for path in payload.get('changed', [])
                }
                seen_deleted = {
                    path
                    for payload in list(updates)
                    for path in payload.get('deleted', [])
                }
                if changed <= seen_changed and deleted <= seen_deleted:
                    return True
                time.sleep(0.05)
            return False

        try:
            stop_event, watch_thread, updates, errors = start_watch()
            kept.write_text('- live-modified-token\n', encoding='utf-8')
            added.write_text('- live-added-token\n', encoding='utf-8')
            removed.unlink()
            self.assertTrue(
                wait_for_paths(
                    updates,
                    changed={'kept.md', 'added.md'},
                    deleted={'removed.md'},
                )
            )
            stop_event.set()
            watch_thread.join(timeout=5.0)
            self.assertFalse(watch_thread.is_alive())
            self.assertEqual(errors, [])

            # The next watcher start must reconcile an edit made while the app
            # was closed, without requiring another filesystem event.
            kept.write_text('- offline-restart-token\n', encoding='utf-8')
            stop_event, watch_thread, updates, errors = start_watch()
            self.assertTrue(
                wait_for_paths(updates, changed={'kept.md'}, deleted=set())
            )
            stop_event.set()
            watch_thread.join(timeout=5.0)
            self.assertFalse(watch_thread.is_alive())
            self.assertEqual(errors, [])

            verify_paths = ensure_data_paths(str(data_root), str(vault))
            verify_service = OmniClipService(config, verify_paths)
            try:
                self.assertEqual(
                    set(verify_service.store.fetch_file_manifest()),
                    {'kept.md', 'added.md'},
                )
                self.assertTrue(verify_service.store.search_candidates('offline-restart-token', 5))
                self.assertTrue(verify_service.store.search_candidates('live-added-token', 5))
            finally:
                verify_service.close()
        finally:
            if 'stop_event' in locals():
                stop_event.set()
            if 'watch_thread' in locals() and watch_thread.is_alive():
                watch_thread.join(timeout=5.0)
            shutil.rmtree(data_root, ignore_errors=True)
            shutil.rmtree(vault, ignore_errors=True)

    def test_snapshot_ignores_logseq_generated_history_directories(self) -> None:
        vault = ROOT / '.tmp' / 'watch_ignore_generated_vault_test'
        data_root = ROOT / '.tmp' / 'watch_ignore_generated_data_test'
        (vault / 'pages').mkdir(parents=True, exist_ok=True)
        (vault / 'pages' / 'kept.md').write_text('- keep\n', encoding='utf-8')
        for relative in (
            Path('.stversions') / 'old.md',
            Path('logseq') / 'bak' / 'old.md',
            Path('logseq') / '.recycle' / 'old.md',
            Path('logseq') / '.tine-trash' / 'old.md',
        ):
            target = vault / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text('- ignore\n', encoding='utf-8')
        data_paths = ensure_data_paths(str(data_root), str(vault))
        config = AppConfig(vault_path=str(vault), data_root=str(data_paths.global_root))
        service = OmniClipService(config, data_paths)
        try:
            snapshot, reason = service._snapshot_safe()
            self.assertIsNone(reason)
            self.assertEqual(set(snapshot or {}), {'pages/kept.md'})
        finally:
            service.close()

    def test_estimate_space_records_preflight(self) -> None:
        data_paths = ensure_data_paths(str(TEST_DATA_ROOT))
        config = AppConfig(vault_path=str(SAMPLE_ROOT), data_root=str(data_paths.global_root), vector_backend="lancedb")
        service = OmniClipService(config, data_paths)
        try:
            report = service.estimate_space()
            self.assertGreater(report.vault_file_count, 0)
            self.assertGreater(report.required_free_bytes, 0)
            latest = service.store.fetch_latest_preflight()
            self.assertIsNotNone(latest)
            self.assertEqual(latest["vault_file_count"], report.vault_file_count)
        finally:
            service.close()
    def test_rebuild_records_vector_pipeline_history(self) -> None:
        data_paths = ensure_data_paths(str(TEST_DATA_ROOT))
        config = AppConfig(vault_path=str(SAMPLE_ROOT), data_root=str(data_paths.global_root))
        service = OmniClipService(config, data_paths)
        service.vector_index = _ProfilingVectorIndex()
        try:
            stats = service.rebuild_index()
            self.assertTrue(all(isinstance(value, int) for value in stats.values()))
            history = load_build_history(data_paths.state_dir / 'build_history.json')
            self.assertTrue(history)
            latest = history[-1]
            self.assertAlmostEqual(float(latest['vector_load_seconds']), 0.025, places=3)
            self.assertAlmostEqual(float(latest['vector_encode_seconds']), 0.12, places=3)
            self.assertAlmostEqual(float(latest['vector_prepare_seconds']), 0.08, places=3)
            self.assertAlmostEqual(float(latest['vector_write_seconds']), 0.04, places=3)
            self.assertAlmostEqual(float(latest['vector_pressure_wait_seconds']), 0.015, places=3)
            self.assertEqual(int(latest['vector_write_flush_count']), 3)
            self.assertEqual(int(latest['vector_pressure_flush_count']), 1)
            self.assertGreaterEqual(float(latest['scan_seconds']), 0.0)
            self.assertGreaterEqual(float(latest['indexing_seconds']), 0.0)
            self.assertGreaterEqual(float(latest['rendering_seconds']), 0.0)
            self.assertGreaterEqual(float(latest['total_seconds']), 0.0)
            self.assertEqual(service.last_rebuild_timings['session_vectors'], stats['chunks'])
            self.assertAlmostEqual(float(service.last_rebuild_timings['vector_encode_seconds']), 0.12, places=3)
            self.assertAlmostEqual(float(service.last_rebuild_timings['vector_load_seconds']), 0.025, places=3)
        finally:
            service.close()
    def test_clear_exports_removes_export_files(self) -> None:
        data_paths = ensure_data_paths(str(TEST_DATA_ROOT))
        config = AppConfig(vault_path=str(SAMPLE_ROOT), data_root=str(data_paths.global_root))
        service = OmniClipService(config, data_paths)
        try:
            export_path = data_paths.exports_dir / 'old_context.md'
            export_path.write_text('stale', encoding='utf-8')
            service.clear_data(clear_exports=True)
            self.assertFalse(export_path.exists())
        finally:
            service.close()
    @unittest.skipUnless(os.name == 'nt', 'Windows file sharing')
    def test_busy_index_preserves_vector_table_and_connection(self):
        paths = ensure_data_paths(str(TEST_DATA_ROOT))
        service = OmniClipService(AppConfig(vault_path=str(SAMPLE_ROOT), data_root=str(paths.global_root)), paths)
        try:
            stub = service.vector_index = _StubVectorIndex()
            service.rebuild_index()
            before = service.store.stats()
            stub.reset_called = False
            with paths.sqlite_file.open('rb'):
                with self.assertRaises(PermissionError):
                    service.clear_data(clear_index=True)
                self.assertFalse(stub.reset_called)
                self.assertEqual(service.store.stats(), before)
            service.clear_data(clear_index=True)
            self.assertTrue(stub.reset_called)
        finally:
            service.close()

    def test_clear_index_also_resets_vector_storage(self) -> None:
        data_paths = ensure_data_paths(str(TEST_DATA_ROOT))
        config = AppConfig(vault_path=str(SAMPLE_ROOT), data_root=str(data_paths.global_root))
        service = OmniClipService(config, data_paths)
        stub = _StubVectorIndex()
        service.vector_index = stub
        try:
            service.rebuild_index()
            self.assertTrue(data_paths.sqlite_file.exists())
            service.clear_data(clear_index=True)
            self.assertTrue(stub.reset_called)
            self.assertEqual(service.store.stats(), {"files": 0, "chunks": 0, "refs": 0})
        finally:
            service.close()

    def test_rebuild_index_rejects_retry_while_old_vector_writer_active_and_preserves_state(self) -> None:
        vault_copy = ROOT / '.tmp' / 'service_retry_guard_vault_test'
        data_root = ROOT / '.tmp' / 'service_retry_guard_data_test'
        vault_copy.mkdir(parents=True, exist_ok=True)
        for file_idx in range(12):
            lines = [f"- 条目 {file_idx}-{item_idx}" for item_idx in range(20)]
            (vault_copy / f"page_{file_idx}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

        release_writer = threading.Event()
        add_started = threading.Event()
        block_first_add = {"enabled": True}
        concurrency_lock = threading.Lock()
        concurrency_state = {"in_flight": 0, "max_concurrent": 0}
        recorded_batches: list[list[str]] = []

        class _FakeFieldType:
            def __init__(self, list_size: int):
                self.list_size = list_size

        class _FakeField:
            def __init__(self, list_size: int):
                self.type = _FakeFieldType(list_size)

        class _FakeSchema:
            def __init__(self, list_size: int):
                self._field = _FakeField(list_size)

            def field(self, _name: str):
                return self._field

        class _BlockingTable:
            def __init__(self, db, name: str, schema):
                self._db = db
                self.name = name
                self.schema = schema
                self.rows: list[dict[str, object]] = []

            def add(self, rows):
                batch_rows = [dict(row) for row in rows]
                with concurrency_lock:
                    concurrency_state["in_flight"] += 1
                    concurrency_state["max_concurrent"] = max(
                        concurrency_state["max_concurrent"],
                        concurrency_state["in_flight"],
                    )
                recorded_batches.append([str(row["chunk_id"]) for row in batch_rows])
                try:
                    if block_first_add["enabled"]:
                        add_started.set()
                        release_writer.wait(timeout=5.0)
                    self.rows.extend(batch_rows)
                finally:
                    with concurrency_lock:
                        concurrency_state["in_flight"] -= 1

            def delete(self, _condition: str):
                return None

        class _FakeDb:
            def __init__(self):
                self.tables: dict[str, _BlockingTable] = {}
                self.drop_table_calls = 0

            def create_table(self, name: str, schema=None, mode="overwrite"):
                if mode == "overwrite" or name not in self.tables:
                    self.tables[name] = _BlockingTable(self, name, schema)
                return self.tables[name]

            def drop_table(self, name: str):
                self.drop_table_calls += 1
                self.tables.pop(name, None)

            def open_table(self, name: str):
                return self.tables[name]

            def list_tables(self):
                return list(self.tables.keys())

        fake_db = _FakeDb()
        fake_lancedb = types.ModuleType("lancedb")
        fake_lancedb.__file__ = str(ROOT / "runtime" / "lancedb" / "__init__.py")
        fake_lancedb.connect = lambda _path: fake_db
        fake_pyarrow = types.ModuleType("pyarrow")
        fake_pyarrow.__file__ = str(ROOT / "runtime" / "pyarrow" / "__init__.py")
        fake_pyarrow.string = lambda: "string"
        fake_pyarrow.float32 = lambda: "float32"
        fake_pyarrow.list_ = lambda _inner, dimension: ("list", dimension)
        fake_pyarrow.field = lambda name, spec: (name, spec)
        fake_pyarrow.schema = lambda fields: _FakeSchema(fields[-1][1][1])
        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                max_memory_allocated=lambda _device=None: 0,
                reset_peak_memory_stats=lambda _device=None: None,
                synchronize=lambda _device=None: None,
            )
        )

        class _FakeEmbedder:
            def encode(self, texts, *, batch_size=16, show_progress_bar=False, normalize_embeddings=True):
                return [[float(len(text)), 1.0, 0.0] for text in texts]

        high_vram_sample = ResourceSample(
            timestamp=time.time(),
            cpu_percent=35.0,
            memory_percent=92.0,
            gpu_percent=50.0,
            gpu_memory_percent=95.0,
            gpu_memory_used_mb=11673.0,
            gpu_memory_total_mb=12288.0,
        )
        healthy_sample = ResourceSample(
            timestamp=time.time(),
            cpu_percent=15.0,
            memory_percent=30.0,
            gpu_percent=20.0,
            gpu_memory_percent=25.0,
            gpu_memory_used_mb=3072.0,
            gpu_memory_total_mb=12288.0,
        )

        data_paths = ensure_data_paths(str(data_root))
        config = AppConfig(
            vault_path=str(vault_copy),
            data_root=str(data_paths.global_root),
            vector_backend="lancedb",
            vector_device="cuda",
            build_resource_profile="balanced",
            vector_batch_size=16,
        )
        service = OmniClipService(config, data_paths)
        service.vector_index = LanceDbVectorIndex(config, data_paths, embedder_factory=_FakeEmbedder)
        try:
            with patch.dict(sys.modules, {"lancedb": fake_lancedb, "pyarrow": fake_pyarrow, "torch": fake_torch}), \
                 patch("omniclip_rag.service.runtime_dependency_issue", return_value=""), \
                 patch("omniclip_rag.service.is_local_model_ready", return_value=True), \
                 patch("omniclip_rag.service.planned_vector_device", return_value="cuda"), \
                 patch("omniclip_rag.vector_index._runtime_import_environment", side_effect=lambda **_: nullcontext()), \
                 patch("omniclip_rag.vector_index.resolve_vector_device", return_value="cuda"), \
                 patch("omniclip_rag.vector_index._release_vector_memory"), \
                 patch("omniclip_rag.vector_index._VECTOR_PRESSURE_SLEEP_SECONDS", 0.05), \
                 patch("omniclip_rag.vector_index._VECTOR_PRESSURE_STALL_TIMEOUT_SECONDS", 0.2), \
                 patch("omniclip_rag.vector_index._VECTOR_WRITER_JOIN_TIMEOUT_SECONDS", 0.05), \
                 patch("omniclip_rag.vector_index._VECTOR_WRITER_SETTLE_WAIT_SECONDS", 0.05):
                with patch.object(ResourceMonitor, "sample", return_value=high_vram_sample):
                    with self.assertRaises(RuntimeError) as first_exc:
                        service.rebuild_index(resume=False)
                self.assertIn("resource pressure", str(first_exc.exception).lower())
                self.assertTrue(add_started.is_set())

                sqlite_stats_before = service.store.stats()
                self.assertGreaterEqual(sqlite_stats_before["chunks"], 200)
                self.assertTrue(service._rebuild_state_file.exists())
                rebuild_state_before = service._rebuild_state_file.read_text(encoding="utf-8")
                self.assertEqual(json.loads(rebuild_state_before).get("phase"), "vectorizing")
                drop_calls_before = fake_db.drop_table_calls
                existing_vector_table = fake_db.tables.get("chunks")
                vector_rows_before = len(existing_vector_table.rows) if existing_vector_table is not None else 0

                # Immediate retries from service entrypoint must be rejected before clearing state or resetting SQLite/LanceDB.
                with patch.object(service, "_clear_index_state", wraps=service._clear_index_state) as clear_spy, \
                     patch.object(service.store, "reset_all", wraps=service.store.reset_all) as store_reset_spy, \
                     patch.object(service.vector_index, "reset", wraps=service.vector_index.reset) as vector_reset_spy:
                    with self.assertRaises(RuntimeError) as retry_fresh_exc:
                        service.rebuild_index(resume=False)
                    self.assertIn("still active", str(retry_fresh_exc.exception).lower())

                    with self.assertRaises(RuntimeError) as retry_resume_exc:
                        service.rebuild_index(resume=True)
                    self.assertIn("still active", str(retry_resume_exc.exception).lower())

                    clear_spy.assert_not_called()
                    store_reset_spy.assert_not_called()
                    vector_reset_spy.assert_not_called()

                self.assertEqual(service.store.stats(), sqlite_stats_before)
                self.assertEqual(service._rebuild_state_file.read_text(encoding="utf-8"), rebuild_state_before)
                self.assertEqual(fake_db.drop_table_calls, drop_calls_before)
                if existing_vector_table is not None:
                    self.assertEqual(len(existing_vector_table.rows), vector_rows_before)

                # Once old writer unblocks and exits, retrying rebuild completes cleanly.
                block_first_add["enabled"] = False
                release_writer.set()
                with patch("omniclip_rag.vector_index._VECTOR_WRITER_SETTLE_WAIT_SECONDS", 2.0), \
                     patch.object(ResourceMonitor, "sample", return_value=healthy_sample):
                    stats = service.rebuild_index(resume=True)

                self.assertEqual(stats["chunks"], sqlite_stats_before["chunks"])
                self.assertFalse(service._rebuild_state_file.exists())
                self.assertTrue(service._index_state_file.exists())
                self.assertEqual(len(fake_db.tables["chunks"].rows), stats["chunks"])
                self.assertEqual(concurrency_state["max_concurrent"], 1)
                self.assertEqual(sum(len(batch) for batch in recorded_batches), len(fake_db.tables["chunks"].rows) + len(recorded_batches[0]))
        finally:
            block_first_add["enabled"] = False
            release_writer.set()
            service.close()

    def test_watch_event_handler_ignores_read_only_events(self) -> None:
        from omniclip_rag.service import _VaultEventHandler

        vault_copy = ROOT / '.tmp' / 'service_event_filter_vault_test'
        if vault_copy.exists():
            shutil.rmtree(vault_copy, ignore_errors=True)
        vault_copy.mkdir(parents=True, exist_ok=True)
        try:
            note = vault_copy / 'sample.md'
            note.write_text('- alpha\n', encoding='utf-8')
            handler = _VaultEventHandler(vault_copy, set())
            for event_type in ('opened', 'closed_no_write', 'closed'):
                handler.on_any_event(types.SimpleNamespace(is_directory=False, src_path=str(note), event_type=event_type))
            self.assertEqual(handler._changed, {})
            self.assertEqual(handler._deleted, {})

            handler.on_any_event(types.SimpleNamespace(is_directory=False, src_path=str(note), event_type='modified'))
            self.assertIn('sample.md', handler._changed)
            handler.on_any_event(types.SimpleNamespace(is_directory=False, src_path=str(note), event_type='deleted'))
            self.assertIn('sample.md', handler._deleted)
            self.assertNotIn('sample.md', handler._changed)
        finally:
            shutil.rmtree(vault_copy, ignore_errors=True)

    def test_reindex_paths_skips_unchanged_and_updates_manifest_without_vector_encode(self) -> None:
        import tempfile

        root = Path(tempfile.mkdtemp(prefix='omniclip-watch-skip-'))
        vault_copy = root / 'vault'
        data_root = root / 'data'
        vault_copy.mkdir(parents=True, exist_ok=True)

        class _SpyVectorIndex(_StubVectorIndex):
            def __init__(self) -> None:
                super().__init__()
                self.upsert_calls: list[list[str]] = []
                self.delete_calls: list[list[str]] = []

            def upsert(self, documents, *, cancel_event=None, **kwargs) -> None:
                self.upsert_calls.append([str(item.get('chunk_id') or '') for item in documents])

            def delete(self, chunk_ids: list[str]) -> None:
                self.delete_calls.append(list(chunk_ids))

        note = vault_copy / 'alpha.md'
        note.write_text('- 策略 复盘\n', encoding='utf-8')
        data_paths = ensure_data_paths(str(data_root))
        config = AppConfig(
            vault_path=str(vault_copy),
            data_root=str(data_paths.global_root),
            vector_backend='disabled',
            reranker_enabled=False,
        )
        service = OmniClipService(config, data_paths)
        spy_vector = _SpyVectorIndex()
        service.vector_index = spy_vector
        try:
            service.rebuild_index()
            spy_vector.upsert_calls.clear()
            spy_vector.delete_calls.clear()

            old_mtime = note.stat().st_mtime
            new_mtime = old_mtime + 12.0
            os.utime(note, (new_mtime, new_mtime))

            stats = service.reindex_paths(['alpha.md'], [])
            self.assertEqual(stats['skipped_unchanged'], ['alpha.md'])
            self.assertEqual(stats['skipped_unchanged_count'], 1)
            self.assertEqual(stats['reencoded_chunks'], 0)
            self.assertEqual(spy_vector.upsert_calls, [])
            self.assertEqual(spy_vector.delete_calls, [])
            manifest_mtime, _manifest_size = service.store.fetch_file_manifest()['alpha.md']
            self.assertAlmostEqual(manifest_mtime, new_mtime, delta=0.5)
            self.assertIn('timings', stats)
            for key in ('parse_seconds', 'sqlite_seconds', 'render_seconds', 'runtime_check_seconds', 'vector_seconds', 'total_seconds'):
                self.assertIn(key, stats['timings'])

            # Real edit + delete + rename still index normally.
            note.write_text('- 策略 更新内容\n', encoding='utf-8')
            renamed = vault_copy / 'renamed.md'
            renamed.write_text('- 重命名 新条目\n', encoding='utf-8')
            stats_edit = service.reindex_paths(['alpha.md', 'renamed.md'], ['missing.md'])
            self.assertEqual(stats_edit['skipped_unchanged_count'], 0)
            self.assertGreater(stats_edit['reencoded_chunks'], 0)
            self.assertTrue(service.store.search_candidates('更新内容', 5))
            self.assertTrue(service.store.search_candidates('重命名', 5))

            spy_vector.upsert_calls.clear()
            note.unlink()
            stats_del = service.reindex_paths([], ['alpha.md'])
            self.assertEqual(stats_del['skipped_unchanged_count'], 0)
            self.assertTrue(spy_vector.delete_calls)
            self.assertNotIn('alpha.md', service.store.fetch_file_manifest())
        finally:
            service.close()
            shutdown_logging()
            shutil.rmtree(root, ignore_errors=True)

    def test_reindex_paths_does_not_skip_pending_repair_or_stale_chunk_layout_and_updates_cross_file_refs(self) -> None:
        import tempfile

        root = Path(tempfile.mkdtemp(prefix='omniclip-watch-repair-ref-'))
        vault_copy = root / 'vault'
        data_root = root / 'data'
        vault_copy.mkdir(parents=True, exist_ok=True)

        class _SpyVectorIndex(_StubVectorIndex):
            def __init__(self) -> None:
                super().__init__()
                self.upserted_paths: list[str] = []

            def upsert(self, documents, *, cancel_event=None, **kwargs) -> None:
                for doc in documents:
                    self.upserted_paths.append(str(doc.get('source_path') or ''))

        ref_note = vault_copy / 'referrer.md'
        target_note = vault_copy / 'target.md'
        block_uuid = '11111111-1111-1111-1111-111111111123'
        ref_note.write_text(f'- 引用旧目标 (({block_uuid}))\n', encoding='utf-8')
        target_note.write_text(f'- 原始目标文本\n  id:: {block_uuid}\n', encoding='utf-8')

        data_paths = ensure_data_paths(str(data_root))
        config = AppConfig(
            vault_path=str(vault_copy),
            data_root=str(data_paths.global_root),
            vector_backend='disabled',
            reranker_enabled=False,
        )
        service = OmniClipService(config, data_paths)
        spy_vector = _SpyVectorIndex()
        service.vector_index = spy_vector
        try:
            service.rebuild_index()

            # 1) Unchanged content with pending dirty_vector_paths must NOT skip.
            service._update_watch_state(add_vector_paths=['target.md'])
            stats_dirty = service.reindex_paths(['target.md'], [])
            self.assertEqual(stats_dirty['skipped_unchanged_count'], 0)
            self.assertGreater(stats_dirty['reencoded_chunks'], 0)

            # 2) Unchanged content with unrendered/stale chunk must NOT skip.
            service.store.connection.execute("UPDATE chunks SET rendered_text = '' WHERE source_path = 'target.md'")
            service.store.connection.commit()
            stats_stale = service.reindex_paths(['target.md'], [])
            self.assertEqual(stats_stale['skipped_unchanged_count'], 0)
            self.assertGreater(stats_stale['reencoded_chunks'], 0)

            # 3) Cross-file block ref updated in same batch: referrer.md content is unchanged,
            #    yet target.md changed blk-123, so referrer.md MUST still re-render and re-encode.
            spy_vector.upserted_paths.clear()
            bumped = ref_note.stat().st_mtime + 10.0
            os.utime(ref_note, (bumped, bumped))
            target_note.write_text(f'- 最新目标文本已修改\n  id:: {block_uuid}\n', encoding='utf-8')
            stats_ref = service.reindex_paths(['referrer.md', 'target.md'], [])
            self.assertEqual(stats_ref['skipped_unchanged'], ['referrer.md'])
            self.assertIn('referrer.md', spy_vector.upserted_paths)
            self.assertIn('target.md', spy_vector.upserted_paths)
            ref_rows = service.store.connection.execute(
                "SELECT rendered_text FROM chunks WHERE source_path = 'referrer.md'"
            ).fetchall()
            self.assertTrue(any('最新目标文本已修改' in row['rendered_text'] for row in ref_rows))
        finally:
            service.close()
            shutdown_logging()
            shutil.rmtree(root, ignore_errors=True)

    def test_reindex_paths_defers_runtime_check_on_pure_skip_and_recovers_failed_vector_sync(self) -> None:
        import tempfile

        root = Path(tempfile.mkdtemp(prefix='omniclip-watch-runtime-defer-'))
        vault_copy = root / 'vault'
        data_root = root / 'data'
        vault_copy.mkdir(parents=True, exist_ok=True)

        class _SpyVectorIndex(_StubVectorIndex):
            def __init__(self) -> None:
                super().__init__()
                self.upsert_calls: list[list[str]] = []
                self.delete_calls: list[list[str]] = []

            def upsert(self, documents, *, cancel_event=None, **kwargs) -> None:
                self.upsert_calls.append([str(item.get('source_path') or '') for item in documents])

            def delete(self, chunk_ids: list[str]) -> None:
                self.delete_calls.append(list(chunk_ids))

        note = vault_copy / 'alpha.md'
        note.write_text('- 初始条目\n', encoding='utf-8')
        data_paths = ensure_data_paths(str(data_root))
        config = AppConfig(
            vault_path=str(vault_copy),
            data_root=str(data_paths.global_root),
            vector_backend='lancedb',
            reranker_enabled=False,
        )
        service = OmniClipService(config, data_paths)
        spy_vector = _SpyVectorIndex()
        service.vector_index = spy_vector
        try:
            with patch('omniclip_rag.service.runtime_dependency_issue', return_value=None):
                service.rebuild_index()
            spy_vector.upsert_calls.clear()
            spy_vector.delete_calls.clear()

            # 1) Pure-skip batch (mtime changed, content unchanged) must NOT run runtime check.
            bumped = note.stat().st_mtime + 15.0
            os.utime(note, (bumped, bumped))
            with patch('omniclip_rag.service.runtime_dependency_issue', return_value='should-not-be-called') as rt_skip:
                skip_stats = service.reindex_paths(['alpha.md'], [])
            rt_skip.assert_not_called()
            self.assertEqual(skip_stats['skipped_unchanged'], ['alpha.md'])
            self.assertEqual(skip_stats['timings']['runtime_check_seconds'], 0.0)

            # 2) Real edit MUST run runtime check; if runtime fails, Markdown/FTS still updates and journal stays dirty.
            note.write_text('- 运行时失败但正文先入库\n', encoding='utf-8')
            with patch('omniclip_rag.service.runtime_dependency_issue', return_value='runtime unavailable') as rt_fail:
                fail_stats = service.reindex_paths(['alpha.md'], [])
            rt_fail.assert_called_once()
            self.assertEqual(fail_stats['vector_dirty'], 1)
            self.assertEqual(fail_stats['vector_error'], 'runtime unavailable')
            self.assertGreaterEqual(float(fail_stats['timings']['runtime_check_seconds']), 0.0)
            self.assertTrue(service.store.search_candidates('正文先入库', 5))
            self.assertIn('alpha.md', (service._read_watch_state() or {}).get('dirty_vector_paths', []))

            # 3) Recovery via _repair_watch_state once runtime becomes healthy checks runtime, upserts, and clears journal.
            snapshot = {'alpha.md': (note.stat().st_mtime, note.stat().st_size)}
            with patch('omniclip_rag.service.runtime_dependency_issue', return_value=None) as rt_recover:
                events = service._repair_watch_state(snapshot)
            rt_recover.assert_called_once()
            self.assertTrue(events)
            self.assertIn(['alpha.md'], spy_vector.upsert_calls)
            self.assertEqual((service._read_watch_state() or {}).get('dirty_vector_paths', []), [])

            # 4) Deletion MUST also run runtime check and delete previous vector chunks.
            spy_vector.delete_calls.clear()
            note.unlink()
            with patch('omniclip_rag.service.runtime_dependency_issue', return_value=None) as rt_del:
                del_stats = service.reindex_paths([], ['alpha.md'])
            rt_del.assert_called_once()
            self.assertTrue(spy_vector.delete_calls)
            self.assertGreaterEqual(float(del_stats['timings']['runtime_check_seconds']), 0.0)
        finally:
            service.close()
            shutdown_logging()
            shutil.rmtree(root, ignore_errors=True)

    def test_watch_with_watchdog_ignores_read_only_last_access_but_captures_real_edits_deletes_and_renames(self) -> None:
        import tempfile
        from watchdog.observers import Observer
        from omniclip_rag.parser import parse_markdown_file
        from omniclip_rag.service import _VaultEventHandler

        root = Path(tempfile.mkdtemp(prefix='omniclip-watchdog-lastaccess-'))
        try:
            vault = root / 'vault'
            vault.mkdir()
            old_ts = time.time() - 7200
            for idx in range(16):
                p = vault / f'note_{idx:02d}.md'
                p.write_text(f'- note {idx:02d} text\n', encoding='utf-8')
                os.utime(p, (old_ts, old_ts))

            data_paths = ensure_data_paths(str(root / 'data'), str(vault))
            config = AppConfig(vault_path=str(vault), data_root=str(data_paths.global_root), vector_backend='disabled', reranker_enabled=False)
            service = OmniClipService(config, data_paths)
            try:
                service._disable_windows_last_access_notify()
                handler = _VaultEventHandler(vault, set())
                observer = Observer()
                observer.schedule(handler, str(vault), recursive=True)
                observer.start()
                try:
                    time.sleep(0.3)
                    handler.pop_due_changes(0.0)
                    for idx in range(16):
                        parse_markdown_file(vault, vault / f'note_{idx:02d}.md')
                    time.sleep(0.5)
                    read_changed, read_deleted = handler.pop_due_changes(0.0)
                    self.assertEqual(read_changed, [])
                    self.assertEqual(read_deleted, [])

                    # Real edit, same-length overwrite preserving mtime, delete, and rename must all be captured.
                    (vault / 'note_00.md').write_text('- note 00 edited\n', encoding='utf-8')
                    same_len = vault / 'note_01.md'
                    prev_stat = same_len.stat()
                    same_len.write_text('- note XX text\n', encoding='utf-8')
                    os.utime(same_len, (prev_stat.st_atime, prev_stat.st_mtime))
                    (vault / 'note_02.md').unlink()
                    (vault / 'note_03.md').rename(vault / 'note_03_renamed.md')

                    time.sleep(0.5)
                    real_changed, real_deleted = handler.pop_due_changes(0.0)
                    self.assertEqual(set(real_changed), {'note_00.md', 'note_01.md', 'note_03_renamed.md'})
                    self.assertEqual(set(real_deleted), {'note_02.md', 'note_03.md'})
                finally:
                    observer.stop()
                    observer.join(timeout=2.0)
            finally:
                service.close()
                shutdown_logging()
        finally:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
