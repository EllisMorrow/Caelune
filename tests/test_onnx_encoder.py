from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from omniclip_rag import onnx_encoder as ort


def test_device_requires_verified_model(tmp_path):
    paths = SimpleNamespace(shared_root=tmp_path)
    cfg = SimpleNamespace(vector_runtime='torch', vector_model='BAAI/bge-m3', vector_device='auto')
    assert not ort.supported(cfg)
    cfg.vector_runtime = 'onnx'
    assert ort.supported(cfg)
    assert ort.device_for(cfg, paths, tmp_path) == 'cpu'
    folder = tmp_path / 'onnx'
    folder.mkdir()
    for filename in ('tokenizer.json', 'model.onnx', 'Constant_7_attr__value'):
        (folder / filename).write_text('test')
    assert not ort.complete(tmp_path)
    (folder / 'model.onnx_data').write_text('weights')
    assert ort.complete(tmp_path)
    ort.package(paths).mkdir(parents=True)
    (ort.package(paths) / 'verified').write_text(ort.signature(tmp_path))
    assert ort.device_for(cfg, paths, tmp_path) == 'directml'
    cfg.vector_device = 'directml'
    assert ort.device_for(cfg, paths, tmp_path) == 'directml'
    cfg.vector_device = 'cpu'
    assert ort.device_for(cfg, paths, tmp_path) == 'cpu'
    cfg.vector_device = 'cuda'
    with pytest.raises(ValueError):
        ort.device_for(cfg, paths, tmp_path)
    (folder / 'model.onnx').write_text('changed')
    assert not ort.verified(paths, tmp_path)
    cfg.vector_device = 'directml'
    with pytest.raises(RuntimeError, match='DirectML verification required'):
        ort.device_for(cfg, paths, tmp_path)


def test_fixed_directml_never_retries_cpu():
    encoder = ort.OnnxEncoder(None, None, 'directml')
    encoder.fixed_gpu = True
    encoder._batch = Mock(side_effect=RuntimeError('GPU'))
    with pytest.raises(RuntimeError, match='GPU'):
        encoder.encode(['test'])
    assert encoder.device == 'directml' and not encoder.fallback
    encoder._batch.assert_called_once()


def test_directml_retry_only_once():
    encoder = ort.OnnxEncoder(None, None, 'directml')
    encoder._batch = Mock(side_effect=[RuntimeError('GPU'), RuntimeError('CPU')])
    with pytest.raises(RuntimeError, match='CPU'):
        encoder.encode(['test'])
    assert encoder.device == 'cpu' and encoder.fallback
    assert encoder._batch.call_count == 2


def test_probe_must_not_fall_back():
    encoder = ort.OnnxEncoder(None, None, 'directml', probe_dir='probe')
    encoder._batch = Mock(side_effect=RuntimeError('GPU'))
    with pytest.raises(RuntimeError, match='GPU'):
        encoder.encode(['test'])
    encoder._batch.assert_called_once()


def test_wrong_wheel_is_not_installed(tmp_path, monkeypatch):
    from io import BytesIO
    paths = SimpleNamespace(shared_root=tmp_path)
    def bad_response(*args, **kwargs):
        response = BytesIO(b'wrong')
        response.headers = {}
        response.geturl = lambda: ort.WHEEL
        return response
    monkeypatch.setattr('omniclip_rag.downloads.urlopen', bad_response)
    with pytest.raises(RuntimeError, match='checksum mismatch'):
        ort.install(paths)
    assert not ort.package(paths).exists()


@pytest.mark.parametrize('device,limit,sizes', [('cpu', 4, [4, 1, 2]), ('directml', 4, [2, 2, 1, 2]), ('directml', 1, [1]*7), ('cpu', 1, [1]*7)])
def test_mixed_embedding_batches_preserve_order(monkeypatch, device, limit, sizes):
    import sys
    from omniclip_rag.resource_pacing import MemoryPacer
    monkeypatch.setitem(sys.modules, 'numpy', SimpleNamespace(asarray=lambda x, dtype: x, float32=float))
    monkeypatch.setattr(MemoryPacer, 'check', lambda self, n, gpu: min(n, limit))
    encoder = ort.OnnxEncoder(None, None, device)
    encoder._batch = Mock(side_effect=list)
    texts = ['a', 'bb', 'c', 'd', 'x'*513, 'ccc', 'dddd']
    assert encoder.encode(texts) == texts
    assert [len(call.args[0]) for call in encoder._batch.call_args_list] == sizes


def test_mixed_directml_retries_same_position_on_allocation_failure(monkeypatch):
    import sys
    from omniclip_rag.resource_pacing import MemoryPacer
    monkeypatch.setitem(sys.modules, 'numpy', SimpleNamespace(asarray=lambda x, dtype: x, float32=float))
    monkeypatch.setattr(MemoryPacer, 'check', lambda self, n, gpu: n)
    encoder = ort.OnnxEncoder(None, None, 'directml')
    encoder.fixed_gpu = True
    texts = ['x'*513, 'a', 'b', 'c']
    encoder._batch = Mock(side_effect=[[texts[0]], RuntimeError('out of memory'), ['a'], ['b'], ['c']])
    assert encoder.encode(texts) == texts
    assert [call.args[0] for call in encoder._batch.call_args_list] == [texts[:1], texts[1:3], ['a'], ['b'], ['c']]
    assert not encoder.fallback
