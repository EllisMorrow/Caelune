import shutil
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from omniclip_rag.canary_backend import CANARY_RERANKER_MODEL_ID
from omniclip_rag.config import AppConfig, ensure_data_paths
from omniclip_rag.models import SearchHit
from omniclip_rag.reranker import (
    CanaryTorchReranker,
    CrossEncoderReranker,
    _normalize_rerank_scores,
    create_reranker,
    get_local_reranker_dir,
    is_local_reranker_ready,
    release_process_reranker_resources,
    reranker_download_guidance_context,
)
from omniclip_rag.vector_index import _MODEL_DOWNLOAD_IGNORE_PATTERNS
from omniclip_rag.vector_index import semantic_query_session


ROOT = Path(__file__).resolve().parents[1]
TEST_DATA_ROOT = ROOT / ".tmp" / "test_reranker_data"


class _FakeModel:
    def __init__(self, device: str) -> None:
        self.device = device

    def predict(self, pairs, batch_size=4, show_progress_bar=False):
        if self.device == 'cuda':
            raise RuntimeError('CUDA out of memory')
        return [0.9 - index * 0.1 for index, _pair in enumerate(pairs)]


class _SuccessfulFakeModel:
    def __init__(self, device: str) -> None:
        self.device = device

    def predict(self, pairs, batch_size=4, show_progress_bar=False):
        del batch_size, show_progress_bar
        return [0.9 - index * 0.1 for index, _pair in enumerate(pairs)]


class RerankerTests(unittest.TestCase):
    def tearDown(self) -> None:
        if TEST_DATA_ROOT.exists():
            shutil.rmtree(TEST_DATA_ROOT)

    def test_create_reranker_returns_null_when_disabled(self) -> None:
        paths = ensure_data_paths(str(TEST_DATA_ROOT))
        config = AppConfig(vault_path='.', data_root=str(paths.global_root), reranker_enabled=False)
        reranker = create_reranker(config, paths)
        hits, outcome = reranker.rerank('test', [], 10)
        self.assertEqual(hits, [])
        self.assertFalse(outcome.enabled)

    def test_create_reranker_returns_builtin_canary_backend(self) -> None:
        paths = ensure_data_paths(str(TEST_DATA_ROOT / 'canary'))
        config = AppConfig(
            vault_path='.',
            data_root=str(paths.global_root),
            reranker_enabled=True,
            reranker_model=CANARY_RERANKER_MODEL_ID,
        )
        reranker = create_reranker(config, paths)
        self.assertIsInstance(reranker, CanaryTorchReranker)
        self.assertTrue(is_local_reranker_ready(config, paths))

    def test_cross_encoder_reranker_falls_back_to_cpu_after_cuda_oom(self) -> None:
        paths = ensure_data_paths(str(TEST_DATA_ROOT))
        model_dir = paths.cache_dir / 'models' / 'BAAI__bge-reranker-v2-m3'
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / 'config.json').write_text('{}', encoding='utf-8')
        (model_dir / 'pytorch_model.bin').write_text('x', encoding='utf-8')
        config = AppConfig(
            vault_path='.',
            data_root=str(paths.global_root),
            reranker_enabled=True,
            reranker_batch_size_cpu=2,
            reranker_batch_size_cuda=4,
            vector_device='cuda',
        )
        reranker = CrossEncoderReranker(config, paths, loader=lambda local_dir, device: _FakeModel(device))
        hits = [
            SearchHit(score=40.0, title='A', anchor='A', source_path='a.md', rendered_text='alpha', chunk_id='a'),
            SearchHit(score=30.0, title='B', anchor='B', source_path='b.md', rendered_text='beta', chunk_id='b'),
        ]
        with patch('omniclip_rag.reranker.resolve_vector_device', return_value='cuda'):
            reranked, outcome = reranker.rerank('test', hits, 2)
        self.assertTrue(outcome.enabled)
        self.assertTrue(outcome.applied)
        self.assertTrue(outcome.oom_recovered)
        self.assertTrue(outcome.degraded_to_cpu)
        self.assertEqual(outcome.resolved_device, 'cpu')
        self.assertEqual(len(reranked), 2)

    def test_cross_encoder_reranker_preserves_extension_source_metadata(self) -> None:
        paths = ensure_data_paths(str(TEST_DATA_ROOT / 'extension_metadata'))
        model_dir = paths.cache_dir / 'models' / 'BAAI__bge-reranker-v2-m3'
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / 'config.json').write_text('{}', encoding='utf-8')
        (model_dir / 'pytorch_model.bin').write_text('x', encoding='utf-8')
        config = AppConfig(vault_path='.', data_root=str(paths.global_root), reranker_enabled=True, vector_device='cpu')
        reranker = CrossEncoderReranker(config, paths, loader=lambda _local_dir, _device: _SuccessfulFakeModel('cpu'))
        hits = [
            SearchHit(
                score=40.0,
                title='PDF guide',
                anchor='Page 3',
                source_path='guide.pdf',
                rendered_text='PDF content',
                chunk_id='pdf-1',
                source_family='pdf',
                source_kind='pdf',
                source_label='PDF · guide.pdf · Page 3',
                page_no=3,
            ),
            SearchHit(
                score=30.0,
                title='DOCX guide',
                anchor='Overview',
                source_path='guide.docx',
                rendered_text='DOCX content',
                chunk_id='tika-1',
                source_family='tika',
                source_kind='docx',
                source_label='DOCX(Tika) · guide.docx',
            ),
        ]

        reranked, outcome = reranker.rerank('test', hits, 2)

        self.assertTrue(outcome.applied)
        metadata_by_chunk = {
            hit.chunk_id: (hit.source_family, hit.source_kind, hit.source_label, hit.page_no)
            for hit in reranked
        }
        self.assertEqual(metadata_by_chunk['pdf-1'], ('pdf', 'pdf', 'PDF · guide.pdf · Page 3', 3))
        self.assertEqual(metadata_by_chunk['tika-1'], ('tika', 'docx', 'DOCX(Tika) · guide.docx', 0))

    def test_reranker_model_load_oom_does_not_retry_cuda_for_smaller_batches(self) -> None:
        paths = ensure_data_paths(str(TEST_DATA_ROOT / 'loader_oom'))
        model_dir = paths.cache_dir / 'models' / 'BAAI__bge-reranker-v2-m3'
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / 'config.json').write_text('{}', encoding='utf-8')
        (model_dir / 'pytorch_model.bin').write_text('x', encoding='utf-8')
        config = AppConfig(
            vault_path='.',
            data_root=str(paths.global_root),
            reranker_enabled=True,
            vector_device='cuda',
        )
        loaded_devices: list[str] = []

        def loader(_local_dir, device):
            loaded_devices.append(device)
            if device == 'cuda':
                raise RuntimeError('CUDA out of memory while loading reranker')
            return _FakeModel(device)

        reranker = CrossEncoderReranker(config, paths, loader=loader)
        hits = [
            SearchHit(score=40.0, title='A', anchor='A', source_path='a.md', rendered_text='alpha', chunk_id='a'),
            SearchHit(score=30.0, title='B', anchor='B', source_path='b.md', rendered_text='beta', chunk_id='b'),
        ]
        with patch('omniclip_rag.reranker.resolve_vector_device', return_value='cuda'), semantic_query_session():
            reranked, outcome = reranker.rerank('test', hits, 2)
        self.assertTrue(outcome.applied)
        self.assertTrue(outcome.degraded_to_cpu)
        self.assertEqual(loaded_devices, ['cuda', 'cpu'])
        self.assertEqual(len(reranked), 2)

    def test_reranker_failure_preserves_error_for_multi_vault_circuit(self) -> None:
        paths = ensure_data_paths(str(TEST_DATA_ROOT / 'failure_detail'))
        model_dir = paths.cache_dir / 'models' / 'BAAI__bge-reranker-v2-m3'
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / 'config.json').write_text('{}', encoding='utf-8')
        (model_dir / 'pytorch_model.bin').write_text('x', encoding='utf-8')
        config = AppConfig(
            vault_path='.',
            data_root=str(paths.global_root),
            reranker_enabled=True,
            vector_device='cpu',
        )

        def failing_loader(_local_dir, _device):
            raise OSError('model shard cannot be opened')

        reranker = CrossEncoderReranker(config, paths, loader=failing_loader)
        hits = [
            SearchHit(score=40.0, title='A', anchor='A', source_path='a.md', rendered_text='alpha', chunk_id='a'),
            SearchHit(score=30.0, title='B', anchor='B', source_path='b.md', rendered_text='beta', chunk_id='b'),
        ]
        with semantic_query_session():
            _first_hits, first = reranker.rerank('test', hits, 2)
            _second_hits, second = reranker.rerank('test', hits, 2)

        self.assertEqual(first.error_class, 'OSError')
        self.assertEqual(first.error_message, 'model shard cannot be opened')
        self.assertEqual(first.fallback_reason, 'reranker_execution_failed')
        self.assertEqual(second.skipped_reason, 'query_circuit_open')
        self.assertEqual(second.error_class, 'OSError')
        self.assertEqual(second.error_message, 'model shard cannot be opened')

    def test_known_transformers_regression_is_reported_as_runtime_incompatibility(self) -> None:
        paths = ensure_data_paths(str(TEST_DATA_ROOT / 'transformers_runtime_incompatible'))
        model_dir = paths.cache_dir / 'models' / 'BAAI__bge-reranker-v2-m3'
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / 'config.json').write_text('{"model_type":"xlm-roberta"}', encoding='utf-8')
        (model_dir / 'pytorch_model.bin').write_text('x', encoding='utf-8')
        config = AppConfig(vault_path='.', data_root=str(paths.global_root), reranker_enabled=True, vector_device='cpu')
        reranker = CrossEncoderReranker(
            config,
            paths,
            loader=Mock(side_effect=AttributeError("'dict' object has no attribute 'model_type'")),
        )
        hits = [
            SearchHit(score=40.0, title='A', anchor='A', source_path='a.md', rendered_text='alpha', chunk_id='a'),
            SearchHit(score=30.0, title='B', anchor='B', source_path='b.md', rendered_text='beta', chunk_id='b'),
        ]

        with patch(
            'omniclip_rag.reranker.runtime_transformers_compatibility_issue',
            return_value='Runtime transformers 4.57.2 is incompatible.',
        ):
            _reranked, outcome = reranker.rerank('test', hits, 2)

        self.assertFalse(outcome.applied)
        self.assertEqual(outcome.fallback_reason, 'reranker_runtime_incompatible')
        self.assertEqual(outcome.error_class, 'RuntimeCompatibilityError')
        self.assertIn('4.57.2', outcome.error_message)

    def test_auto_uses_model_specific_resource_budget_instead_of_fixed_ten_gib(self) -> None:
        paths = ensure_data_paths(str(TEST_DATA_ROOT / 'adaptive_resource_allow'))
        model_dir = paths.cache_dir / 'models' / 'BAAI__bge-reranker-v2-m3'
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / 'config.json').write_text('{}', encoding='utf-8')
        (model_dir / 'pytorch_model.bin').write_text('x', encoding='utf-8')
        config = AppConfig(
            vault_path='.',
            data_root=str(paths.global_root),
            reranker_enabled=True,
            vector_device='auto',
        )
        loader = Mock(side_effect=lambda _local_dir, device: _SuccessfulFakeModel(device))
        reranker = CrossEncoderReranker(config, paths, loader=loader)
        hits = [
            SearchHit(score=40.0, title='A', anchor='A', source_path='a.md', rendered_text='alpha', chunk_id='a'),
            SearchHit(score=30.0, title='B', anchor='B', source_path='b.md', rendered_text='beta', chunk_id='b'),
        ]
        with patch('omniclip_rag.reranker.resolve_vector_device', return_value='cuda'), \
             patch('omniclip_rag.reranker._reranker_weight_bytes', return_value=2 * 1024**3), \
             patch(
                 'omniclip_rag.reranker._query_memory_pressure_snapshot',
                 return_value={
                     'commit_headroom_bytes': 6 * 1024**3,
                     'available_physical_bytes': 10 * 1024**3,
                 },
             ), \
             patch(
                 'omniclip_rag.reranker._query_cuda_memory_snapshot',
                 return_value={
                     'cuda_free_bytes': 6 * 1024**3,
                     'cuda_total_bytes': 12 * 1024**3,
                 },
             ):
            reranked, outcome = reranker.rerank('test', hits, 2)

        self.assertTrue(outcome.applied)
        self.assertEqual(len(reranked), 2)
        self.assertLess(
            int(outcome.resource_requirements['min_commit_headroom_bytes']),
            6 * 1024**3,
        )
        loader.assert_called_once_with(model_dir, 'cuda')

    def test_auto_skips_reranker_below_model_specific_commit_budget(self) -> None:
        paths = ensure_data_paths(str(TEST_DATA_ROOT / 'adaptive_resource_guard'))
        model_dir = paths.cache_dir / 'models' / 'BAAI__bge-reranker-v2-m3'
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / 'config.json').write_text('{}', encoding='utf-8')
        (model_dir / 'pytorch_model.bin').write_text('x', encoding='utf-8')
        config = AppConfig(
            vault_path='.',
            data_root=str(paths.global_root),
            reranker_enabled=True,
            vector_device='auto',
        )
        loader = Mock()
        reranker = CrossEncoderReranker(config, paths, loader=loader)
        hits = [
            SearchHit(score=40.0, title='A', anchor='A', source_path='a.md', rendered_text='alpha', chunk_id='a'),
            SearchHit(score=30.0, title='B', anchor='B', source_path='b.md', rendered_text='beta', chunk_id='b'),
        ]
        with patch('omniclip_rag.reranker.resolve_vector_device', return_value='cuda'), \
             patch('omniclip_rag.reranker._reranker_weight_bytes', return_value=2 * 1024**3), \
             patch(
                 'omniclip_rag.reranker._query_memory_pressure_snapshot',
                 return_value={
                     'commit_headroom_bytes': 3 * 1024**3,
                     'available_physical_bytes': 10 * 1024**3,
                 },
             ), \
             patch(
                 'omniclip_rag.reranker._query_cuda_memory_snapshot',
                 return_value={
                     'cuda_free_bytes': 6 * 1024**3,
                     'cuda_total_bytes': 12 * 1024**3,
                 },
             ):
            reranked, outcome = reranker.rerank('test', hits, 2)

        self.assertEqual(reranked, hits)
        self.assertFalse(outcome.applied)
        self.assertEqual(outcome.fallback_reason, 'reranker_resource_guard')
        self.assertEqual(outcome.error_class, 'LowCommitHeadroom')
        self.assertEqual(
            outcome.resource_snapshot['commit_headroom_bytes'],
            3 * 1024**3,
        )
        loader.assert_not_called()

    def test_explicit_cuda_remains_a_user_override_of_auto_resource_guard(self) -> None:
        paths = ensure_data_paths(str(TEST_DATA_ROOT / 'explicit_cuda_override'))
        model_dir = paths.cache_dir / 'models' / 'BAAI__bge-reranker-v2-m3'
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / 'config.json').write_text('{}', encoding='utf-8')
        (model_dir / 'pytorch_model.bin').write_text('x', encoding='utf-8')
        config = AppConfig(
            vault_path='.',
            data_root=str(paths.global_root),
            reranker_enabled=True,
            vector_device='cuda',
        )
        loader = Mock(side_effect=lambda _local_dir, device: _SuccessfulFakeModel(device))
        reranker = CrossEncoderReranker(config, paths, loader=loader)
        hits = [
            SearchHit(score=40.0, title='A', anchor='A', source_path='a.md', rendered_text='alpha', chunk_id='a'),
            SearchHit(score=30.0, title='B', anchor='B', source_path='b.md', rendered_text='beta', chunk_id='b'),
        ]
        with patch('omniclip_rag.reranker.resolve_vector_device', return_value='cuda'), \
             patch(
                 'omniclip_rag.reranker._evaluate_reranker_resources',
                 return_value=Mock(
                     allowed=False,
                     current={'commit_headroom_bytes': 1},
                     required={'min_commit_headroom_bytes': 2},
                 ),
             ):
            reranked, outcome = reranker.rerank('test', hits, 2)

        self.assertTrue(outcome.applied)
        self.assertEqual(len(reranked), 2)
        loader.assert_called_once_with(model_dir, 'cuda')

    def test_reranker_download_guidance_context_builds_commands_and_dirs(self) -> None:
        paths = ensure_data_paths(str(TEST_DATA_ROOT / 'manual_reranker_context'))
        config = AppConfig(vault_path='.', data_root=str(paths.global_root), reranker_enabled=True)
        result = reranker_download_guidance_context(config, paths)
        self.assertEqual(result['model'], config.reranker_model)
        self.assertTrue(Path(result['model_dir']).exists())
        self.assertIn('https://huggingface.co/', result['official_url'])
        self.assertIn('https://hf-mirror.com/', result['mirror_url'])
        self.assertIn('hf download', result['official_download_command'])
        self.assertIn('HF_ENDPOINT', result['mirror_download_command'])
        for key in ('official_download_command', 'mirror_download_command'):
            self.assertIn('--revision', result[key])
            self.assertIn('model.safetensors', result[key])
            self.assertNotIn('onnx/', result[key])
            for pattern in _MODEL_DOWNLOAD_IGNORE_PATTERNS:
                self.assertNotIn(pattern, result[key])

    def test_cross_encoder_reranker_warmup_forwards_download_source_and_log(self) -> None:
        paths = ensure_data_paths(str(TEST_DATA_ROOT / 'warmup_download_source'))
        config = AppConfig(vault_path='.', data_root=str(paths.global_root), reranker_enabled=True)
        reranker = CrossEncoderReranker(config, paths)
        callback = lambda _message: None
        with patch('omniclip_rag.reranker.is_local_reranker_ready', side_effect=[False, True]), \
             patch('omniclip_rag.reranker.download_hf_repo_snapshot') as download_mock, \
             patch.object(reranker, '_load_model', return_value=object()):
            result = reranker.warmup(allow_download=True, download_source='mirror', download_log=callback)
        download_mock.assert_called_once_with(
            repo_id=config.reranker_model,
            local_dir=get_local_reranker_dir(config, paths),
            hf_home_dir=paths.cache_dir / 'models' / '_hf_home',
            local_files_only=False,
            download_source='mirror',
            download_log=callback,
            missing_dependency_message='当前还缺少 huggingface-hub 运行时，暂时不能下载重排模型缓存。',
        )
        self.assertTrue(result['model_ready'])

    def test_cross_encoder_reranker_warmup_can_skip_prewarm_after_download(self) -> None:
        paths = ensure_data_paths(str(TEST_DATA_ROOT / 'warmup_download_only'))
        config = AppConfig(vault_path='.', data_root=str(paths.global_root), reranker_enabled=True)
        reranker = CrossEncoderReranker(config, paths)
        with patch('omniclip_rag.reranker.is_local_reranker_ready', side_effect=[False, True]), \
             patch('omniclip_rag.reranker.download_hf_repo_snapshot'), \
             patch.object(reranker, '_load_model') as load_mock:
            result = reranker.warmup(allow_download=True, warmup_after_download=False)
        load_mock.assert_not_called()
        self.assertTrue(result['model_ready'])

    def test_release_process_reranker_resources_clears_loaded_models(self) -> None:
        paths = ensure_data_paths(str(TEST_DATA_ROOT / 'release_process_reranker'))
        config = AppConfig(vault_path='.', data_root=str(paths.global_root), reranker_enabled=True)
        reranker = CrossEncoderReranker(config, paths, loader=lambda _local_dir, _device: object())
        model = Mock()
        reranker._models['cuda'] = model
        release_process_reranker_resources(clear_cuda=False)
        self.assertEqual(reranker._models, {})
        model.cpu.assert_not_called()

    def test_default_loader_uses_direct_local_files_only_flag(self) -> None:
        paths = ensure_data_paths(str(TEST_DATA_ROOT))
        config = AppConfig(vault_path='.', data_root=str(paths.global_root), reranker_enabled=True)
        reranker = CrossEncoderReranker(config, paths)
        cross_encoder_ctor = Mock(return_value=object())
        fake_module = types.SimpleNamespace(CrossEncoder=cross_encoder_ctor)
        with patch.dict(sys.modules, {'sentence_transformers': fake_module}):
            reranker._default_loader(paths.cache_dir / 'models' / 'BAAI__bge-reranker-v2-m3', 'cpu')
        cross_encoder_ctor.assert_called_once()
        self.assertTrue(cross_encoder_ctor.call_args.kwargs.get('local_files_only'))
        self.assertNotIn('automodel_args', cross_encoder_ctor.call_args.kwargs)

    def test_already_loaded_cuda_reranker_skips_weight_double_count_in_resource_guard(self) -> None:
        paths = ensure_data_paths(str(TEST_DATA_ROOT / 'warm_reranker_guard'))
        model_dir = paths.cache_dir / 'models' / 'BAAI__bge-reranker-v2-m3'
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / 'config.json').write_text('{}', encoding='utf-8')
        # Simulate a ~2.1 GiB local weight file via stat size check or fallback; empty file uses fallback 2 GiB
        (model_dir / 'pytorch_model.bin').write_text('x', encoding='utf-8')
        config = AppConfig(
            vault_path='.',
            data_root=str(paths.global_root),
            reranker_enabled=True,
            vector_device='auto',
        )
        loader = Mock(side_effect=lambda _local_dir, device: _SuccessfulFakeModel(device))
        reranker = CrossEncoderReranker(config, paths, loader=loader)
        # Pre-seed loaded CUDA model as if q1 already loaded it
        reranker._models['cuda'] = _SuccessfulFakeModel('cuda')
        hits = [
            SearchHit(score=40.0, title='A', anchor='A', source_path='a.md', rendered_text='alpha', chunk_id='a'),
            SearchHit(score=30.0, title='B', anchor='B', source_path='b.md', rendered_text='beta', chunk_id='b'),
        ]
        # Free VRAM = 2.0 GiB (below cold ~3.05 GiB requirement, well above warm ~0.75 GiB reserve + activation)
        mem_snapshot = {
            'commit_headroom_bytes': 2 * 1024**3,
            'available_physical_bytes': 2 * 1024**3,
        }
        cuda_snapshot = {
            'cuda_free_bytes': 2 * 1024**3,
            'cuda_total_bytes': 12 * 1024**3,
        }
        with patch('omniclip_rag.reranker.resolve_vector_device', return_value='cuda'), \
             patch('omniclip_rag.reranker._query_memory_pressure_snapshot', return_value=mem_snapshot), \
             patch('omniclip_rag.reranker._query_cuda_memory_snapshot', return_value=cuda_snapshot):
            reranked, outcome = reranker.rerank('test', hits, 2)

        self.assertTrue(outcome.applied)
        self.assertTrue(outcome.resource_requirements.get('model_already_loaded'))
        self.assertLess(outcome.resource_requirements['min_cuda_free_bytes'], 2 * 1024**3)
        self.assertEqual(len(reranked), 2)
        loader.assert_not_called()

    def test_already_loaded_cuda_reranker_still_guards_critical_low_vram(self) -> None:
        paths = ensure_data_paths(str(TEST_DATA_ROOT / 'warm_reranker_critical_vram'))
        model_dir = paths.cache_dir / 'models' / 'BAAI__bge-reranker-v2-m3'
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / 'config.json').write_text('{}', encoding='utf-8')
        (model_dir / 'pytorch_model.bin').write_text('x', encoding='utf-8')
        config = AppConfig(
            vault_path='.',
            data_root=str(paths.global_root),
            reranker_enabled=True,
            vector_device='auto',
        )
        reranker = CrossEncoderReranker(config, paths, loader=lambda _dir, dev: _SuccessfulFakeModel(dev))
        reranker._models['cuda'] = _SuccessfulFakeModel('cuda')
        hits = [
            SearchHit(score=40.0, title='A', anchor='A', source_path='a.md', rendered_text='alpha', chunk_id='a'),
            SearchHit(score=30.0, title='B', anchor='B', source_path='b.md', rendered_text='beta', chunk_id='b'),
        ]
        with patch('omniclip_rag.reranker.resolve_vector_device', return_value='cuda'), \
             patch('omniclip_rag.reranker._query_memory_pressure_snapshot', return_value={
                 'commit_headroom_bytes': 4 * 1024**3,
                 'available_physical_bytes': 4 * 1024**3,
             }), \
             patch('omniclip_rag.reranker._query_cuda_memory_snapshot', return_value={
                 'cuda_free_bytes': 150 * 1024**2,
                 'cuda_total_bytes': 12 * 1024**3,
             }):
            reranked, outcome = reranker.rerank('test', hits, 2)

        self.assertFalse(outcome.applied)
        self.assertEqual(outcome.fallback_reason, 'reranker_resource_guard')
        self.assertEqual(outcome.error_class, 'LowCudaMemory')
        self.assertEqual(reranked, hits)

    def test_default_loader_shares_reranker_model_across_instances_and_clears_on_release(self) -> None:
        release_process_reranker_resources(clear_cuda=False)
        paths = ensure_data_paths(str(TEST_DATA_ROOT / 'shared_reranker_cache'))
        model_dir = paths.cache_dir / 'models' / 'BAAI__bge-reranker-v2-m3'
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / 'config.json').write_text('{}', encoding='utf-8')
        (model_dir / 'pytorch_model.bin').write_text('x', encoding='utf-8')
        config = AppConfig(vault_path='.', data_root=str(paths.global_root), reranker_enabled=True)

        created_models: list[object] = []

        def fake_cross_encoder(*args, **kwargs):
            del args, kwargs
            obj = _SuccessfulFakeModel('cpu')
            created_models.append(obj)
            return obj

        fake_module = types.SimpleNamespace(CrossEncoder=Mock(side_effect=fake_cross_encoder))
        try:
            with patch.dict(sys.modules, {'sentence_transformers': fake_module}):
                first = CrossEncoderReranker(config, paths)
                second = CrossEncoderReranker(config, paths)
                m1 = first._load_model('cpu')
                m2 = second._load_model('cpu')
            self.assertIs(m1, m2)
            self.assertEqual(len(created_models), 1)
            self.assertIsNotNone(second._get_cached_model(model_dir, 'cpu'))
            release_process_reranker_resources(clear_cuda=False)
            self.assertIsNone(first._get_cached_model(model_dir, 'cpu'))
            self.assertIsNone(second._get_cached_model(model_dir, 'cpu'))
        finally:
            release_process_reranker_resources(clear_cuda=False)

    def test_reranker_does_not_inflate_weak_batch_via_min_max(self) -> None:
        paths = ensure_data_paths(str(TEST_DATA_ROOT / 'no_minmax_weak'))
        model_dir = paths.cache_dir / 'models' / 'BAAI__bge-reranker-v2-m3'
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / 'config.json').write_text('{}', encoding='utf-8')
        (model_dir / 'pytorch_model.bin').write_text('x', encoding='utf-8')
        config = AppConfig(vault_path='.', data_root=str(paths.global_root), reranker_enabled=True, vector_device='cpu')

        class _WeakProbModel:
            device = 'cpu'
            def predict(self, pairs, batch_size=4, show_progress_bar=False):
                del pairs, batch_size, show_progress_bar
                return [0.03, 0.01, 0.002]

        class _NegativeLogitModel:
            device = 'cpu'
            score_space = 'logit'
            def predict(self, pairs, batch_size=4, show_progress_bar=False):
                del pairs, batch_size, show_progress_bar
                return [-8.0, -5.0, -6.5]

        hits = [
            SearchHit(score=38.0, title='A', anchor='A', source_path='a.md', rendered_text='alpha', chunk_id='a'),
            SearchHit(score=36.0, title='B', anchor='B', source_path='b.md', rendered_text='beta', chunk_id='b'),
            SearchHit(score=35.5, title='C', anchor='C', source_path='c.md', rendered_text='gamma', chunk_id='c'),
        ]
        prob_reranker = CrossEncoderReranker(config, paths, loader=lambda _d, _dev: _WeakProbModel())
        prob_hits, prob_outcome = prob_reranker.rerank('unrelated query', hits, 3)
        self.assertTrue(prob_outcome.applied)
        self.assertTrue(all(h.score < 20.0 for h in prob_hits), [h.score for h in prob_hits])

        logit_reranker = CrossEncoderReranker(config, paths, loader=lambda _d, _dev: _NegativeLogitModel())
        logit_hits, logit_outcome = logit_reranker.rerank('unrelated query', hits, 3)
        self.assertTrue(logit_outcome.applied)
        self.assertTrue(all(h.score < 20.0 for h in logit_hits), [h.score for h in logit_hits])

    def test_reranker_preserves_ordering_and_high_scores_for_strong_candidates(self) -> None:
        paths = ensure_data_paths(str(TEST_DATA_ROOT / 'strong_abs_order'))
        model_dir = paths.cache_dir / 'models' / 'BAAI__bge-reranker-v2-m3'
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / 'config.json').write_text('{}', encoding='utf-8')
        (model_dir / 'pytorch_model.bin').write_text('x', encoding='utf-8')
        config = AppConfig(vault_path='.', data_root=str(paths.global_root), reranker_enabled=True, vector_device='cpu')

        class _StrongModel:
            device = 'cpu'
            def predict(self, pairs, batch_size=4, show_progress_bar=False):
                del pairs, batch_size, show_progress_bar
                return [0.25, 0.96]

        hits = [
            SearchHit(score=60.0, title='A', anchor='A', source_path='a.md', rendered_text='alpha', chunk_id='a'),
            SearchHit(score=55.0, title='B', anchor='B', source_path='b.md', rendered_text='beta', chunk_id='b'),
        ]
        reranker = CrossEncoderReranker(config, paths, loader=lambda _d, _dev: _StrongModel())
        reranked, outcome = reranker.rerank('strong query', hits, 2)
        self.assertTrue(outcome.applied)
        self.assertEqual([h.chunk_id for h in reranked], ['b', 'a'])
        self.assertGreater(reranked[0].score, 80.0)
        self.assertAlmostEqual(reranked[1].score, 60.0 * 0.35 + 25.0 * 0.65, places=3)

    def test_reranker_score_conversion_is_invariant_to_peer_candidates(self) -> None:
        # 1) Direct helper verification with GPT's exact reproduction inputs [0.2, 0.8] vs [0.2, 0.8, -0.1]
        prob_two = _normalize_rerank_scores([0.2, 0.8], score_space='probability')
        prob_three = _normalize_rerank_scores([0.2, 0.8, -0.1], score_space='probability')
        self.assertAlmostEqual(prob_two[0], 20.0, places=6)
        self.assertAlmostEqual(prob_three[0], 20.0, places=6)
        self.assertAlmostEqual(prob_three[2], 0.0, places=6)

        logit_two = _normalize_rerank_scores([0.2, 0.8], score_space='logit')
        logit_three = _normalize_rerank_scores([0.2, 0.8, -0.1], score_space='logit')
        self.assertAlmostEqual(logit_two[0], logit_three[0], places=6)
        self.assertAlmostEqual(logit_two[1], logit_three[1], places=6)

        # 2) End-to-end backend invariance for explicit Sigmoid (probability) vs Identity (logit)
        paths = ensure_data_paths(str(TEST_DATA_ROOT / 'peer_invariance'))
        model_dir = paths.cache_dir / 'models' / 'BAAI__bge-reranker-v2-m3'
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / 'config.json').write_text('{}', encoding='utf-8')
        (model_dir / 'pytorch_model.bin').write_text('x', encoding='utf-8')
        config = AppConfig(vault_path='.', data_root=str(paths.global_root), reranker_enabled=True, vector_device='cpu')

        class Sigmoid:
            pass

        class Identity:
            pass

        class _FixedMapModel:
            device = 'cpu'

            def __init__(self, activation_fn, score_by_text: dict[str, float]) -> None:
                self.activation_fn = activation_fn
                self._score_by_text = score_by_text

            def predict(self, pairs, batch_size=4, show_progress_bar=False):
                del batch_size, show_progress_bar
                out = []
                for _q, doc in pairs:
                    for key, val in self._score_by_text.items():
                        if key in doc:
                            out.append(val)
                            break
                return out

        hit_a = SearchHit(score=50.0, title='A', anchor='A', source_path='a.md', rendered_text='doc_alpha', chunk_id='a')
        hit_b = SearchHit(score=50.0, title='B', anchor='B', source_path='b.md', rendered_text='doc_beta', chunk_id='b')
        hit_c = SearchHit(score=50.0, title='C', anchor='C', source_path='c.md', rendered_text='doc_gamma', chunk_id='c')
        scores_map = {'doc_alpha': 0.2, 'doc_beta': 0.8, 'doc_gamma': -0.1}

        for act_cls in (Sigmoid, Identity):
            model = _FixedMapModel(act_cls(), scores_map)
            reranker = CrossEncoderReranker(config, paths, loader=lambda _d, _dev, m=model: m)
            two_hits, _ = reranker.rerank('q', [hit_a, hit_b], 2)
            three_hits, _ = reranker.rerank('q', [hit_a, hit_b, hit_c], 3)
            score_a_two = next(h.score for h in two_hits if h.chunk_id == 'a')
            score_a_three = next(h.score for h in three_hits if h.chunk_id == 'a')
            self.assertAlmostEqual(score_a_two, score_a_three, places=6)

if __name__ == '__main__':
    unittest.main()
