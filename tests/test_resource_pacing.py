import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from omniclip_rag import resource_pacing as pacing
from omniclip_rag.config import AppConfig, ensure_data_paths
from omniclip_rag.errors import BuildCancelledError
from omniclip_rag.onnx_encoder import OnnxEncoder
from omniclip_rag.reranker import _driver_can_try_shared_memory
from omniclip_rag.vector_index import LanceDbVectorIndex


def memory(ram=8, commit=8):
    return SimpleNamespace(available_physical_bytes=int(ram*pacing.GIB),
                           commit_headroom_bytes=int(commit*pacing.GIB))


def test_gpu_low_then_gradual_recovery(monkeypatch):
    notices = []
    clock = [0]
    monkeypatch.setattr(pacing, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(pacing, 'read_memory_status', memory)
    pacer = pacing.MemoryPacer(notices.append)
    assert pacer.check(8, 0) == pacer.check(8, 100) == 1
    assert len(notices) == 1
    assert '显存' in pacing.notice_text(notices[0], False)
    for t, expected in [(1, 1), (4, 2), (6, 4), (8, 8)]:
        clock[0] = t
        assert pacer.check(8, 2*pacing.GIB) == expected
    assert [n['resource_state'] for n in notices] == ['limited', 'recovered']


def test_only_wait_for_gpu_after_real_allocation_failure(monkeypatch):
    notices = []
    monkeypatch.setattr(pacing, 'read_memory_status', memory)
    gpu = Mock(side_effect=[0, 0, 2*pacing.GIB])
    pacer = pacing.MemoryPacer(notices.append)
    assert pacer.check(8, gpu) == 1
    assert pacer.check(8, gpu, after_gpu_oom=True, sleep=lambda _: None) == 1
    assert [n['resource_state'] for n in notices] == ['limited', 'waiting', 'recovered']


def test_wait_heartbeat_and_timeout(monkeypatch):
    notices = []
    times = [0]
    monkeypatch.setattr(pacing, 'time', SimpleNamespace(monotonic=lambda: times[0]))
    monkeypatch.setattr(pacing, 'read_memory_status', lambda: memory(commit=0.25))
    def tick(delta):
        times[0] += delta
    with pytest.raises(MemoryError):
        pacing.MemoryPacer(notices.append).check(8, sleep=tick, timeout=6)
    assert [n['wait_seconds'] for n in notices] == [0, 5]


def test_ram_wait_then_resume(monkeypatch):
    notices = []
    monkeypatch.setattr(pacing, 'read_memory_status', Mock(side_effect=[memory(.3), memory(.8), memory()]))
    with pacing.progress_scope(notices.append):
        pacer = pacing.MemoryPacer()
        assert pacer.check(8, sleep=lambda _: None) == 1
        assert pacer.check(8) == 1
    assert [n['resource_state'] for n in notices] == ['waiting', 'limited', 'recovered']


@pytest.mark.parametrize('method', ['upsert', 'rebuild'])
def test_cancel_before_index_mutation(method, monkeypatch, tmp_path):
    paths = ensure_data_paths(str(tmp_path))
    cfg = AppConfig(vault_path=str(tmp_path), data_root=str(paths.global_root), vector_backend='lancedb', vector_device='cpu')
    index = LanceDbVectorIndex(cfg, paths, embedder_factory=Mock())
    monkeypatch.setattr(index, '_embedding_device', lambda: 'cpu')
    monkeypatch.setattr(pacing, 'read_memory_status', lambda: memory(.1))
    index.delete = Mock()
    index.reset = Mock()
    cancel = threading.Event()
    def notify(payload):
        if payload.get('resource_state') == 'waiting':
            cancel.set()
    with pytest.raises(BuildCancelledError):
        getattr(index, method)([{'chunk_id':'x'}], cancel_event=cancel, on_progress=notify)
    index.delete.assert_not_called()
    index.reset.assert_not_called()
    index._embedder_factory.assert_not_called()


def test_onnx_retry_keeps_order_and_gpu(monkeypatch):
    monkeypatch.setattr(pacing, 'read_memory_status', memory)
    encoder = OnnxEncoder(None, None, 'directml', rank=True)
    def batch(items):
        if len(items) > 2:
            raise RuntimeError('out of memory')
        return [item[1] for item in items]
    encoder._batch = batch
    assert encoder.encode([('q', str(i)) for i in range(7)]) == list('0123456')
    assert encoder.device == 'directml'


def test_shared_memory_is_conditional(monkeypatch):
    monkeypatch.setattr('sys.platform', 'win32')
    g = pacing.GIB
    decision = SimpleNamespace(reason='low-cuda-memory',
        required=dict(min_cuda_free_bytes=3*g, min_physical_available_bytes=3*g, min_commit_headroom_bytes=4*g),
        current=dict(cuda_free_bytes=0, available_physical_bytes=8*g, commit_headroom_bytes=8*g))
    assert _driver_can_try_shared_memory(decision)
    decision.current['commit_headroom_bytes'] = 6*g
    assert not _driver_can_try_shared_memory(decision)
