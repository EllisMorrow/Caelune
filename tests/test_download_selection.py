import hashlib
import io
from unittest.mock import Mock

from omniclip_rag import downloads as dl
from omniclip_rag.config import AppConfig
from omniclip_rag.reranker import rank_runtime
from runtime_support.install_runtime_driver import _artifact_sources


def test_switch_weights_reuses_local_files(tmp_path, monkeypatch):
    monkeypatch.setitem(dl.REPOS, dl.EMBED, ('v', {
        'config.json': (2, 'git:x'), 'pytorch_model.bin': (2, 'a'), 'onnx/model.onnx': (2, 'b')}))
    calls = []
    def fake(urls, path, *args):
        calls.append(path.name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'{}')
    monkeypatch.setattr(dl, 'fetch_verified', fake)
    for mode in ['torch', 'onnx', 'torch', 'onnx']:
        dl.download_model(dl.EMBED, mode, tmp_path, 'mirror')
    assert calls == ['config.json', 'pytorch_model.bin', 'model.onnx']


def test_rank_precision_reuse(tmp_path, monkeypatch):
    cfg = AppConfig(vault_path='.', data_root=str(tmp_path), vector_runtime='onnx', vector_device='cpu')
    assert rank_runtime(cfg, tmp_path) == 'onnx-fp32'
    assert 'onnx/model_fp16.onnx' not in dl.selected_files(dl.ORT_RANK, 'onnx-fp32')
    assert 'onnx/model.onnx_data' not in dl.selected_files(dl.ORT_RANK, 'onnx-fp16')
    monkeypatch.setitem(dl.REPOS, dl.ORT_RANK, ('v', {k: (1, 'a') for k in dl.REPOS[dl.ORT_RANK][1]}))
    (tmp_path / 'onnx').mkdir()
    (tmp_path / 'onnx/model_fp16.onnx').write_bytes(b'x')
    (tmp_path / 'tokenizer.json').write_bytes(b'x')
    assert rank_runtime(cfg, tmp_path) == 'onnx-fp16'
    cfg.onnx_reranker_precision = 'fp32'
    assert rank_runtime(cfg, tmp_path) == 'onnx-fp32'


def test_corrupt_mirror_switches_before_publish(tmp_path, monkeypatch):
    dest = tmp_path / 'model'
    dest.write_bytes(b'old')
    urls = dl.model_urls(dl.EMBED, 'config.json', 'mirror')
    def response(url, **kwargs):
        assert dest.read_bytes() == b'old'
        result = io.BytesIO(b'bad' if url != urls[-1] else b'new')
        result.geturl = lambda: url
        result.headers = {}
        return result
    mock = Mock(side_effect=response)
    monkeypatch.setattr(dl, 'urlopen', mock)
    dl.fetch_verified(urls, dest, 3, hashlib.sha256(b'new').hexdigest())
    assert mock.call_count == 5 and dest.read_bytes() == b'new'


def test_runtime_sources():
    manifest = {'source_profiles': {'official': {'pytorch': {'index_url': 'https://download.pytorch.org/whl/cpu'},
                                                'pypi': {'index_url': 'https://pypi.org/simple'}}, 'mirror': {}}}
    for key in ['pypi', 'pytorch']:
        artifact = dict(source_key=key, filename='torch-1+cpu.whl', requirement='torch')
        from itertools import islice
        chain = list(islice(_artifact_sources(manifest, 'mirror', artifact), 4))
        assert len({s[0] for s in chain}) >= 4 and chain[-1][0] == 'official'
        assert chain[-1] == next(_artifact_sources(manifest, 'official', artifact))
