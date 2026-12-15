from __future__ import annotations

from pathlib import Path

import pytest

from omniclip_rag.config import AppConfig, build_data_paths
from omniclip_rag.models import SearchHit
from omniclip_rag.reranker import (
    CrossEncoderReranker,
    RERANK_EXACT_DEDUP_ENV,
    RERANK_LENGTH_BUCKET_ENV,
    rerank_exact_dedup_enabled,
    rerank_length_bucket_enabled,
)
from omniclip_rag.vector_index import semantic_query_session


class _FakeCrossEncoder:
    def __init__(self, *, device: str = 'cuda:0', fail_on_call: int | None = None) -> None:
        self.device = device
        self.calls: list[list[tuple[str, str]]] = []
        self.fail_on_call = fail_on_call

    def predict(self, pairs, batch_size: int = 8, show_progress_bar: bool = False):
        call_no = len(self.calls) + 1
        self.calls.append(list(pairs))
        if self.fail_on_call is not None and call_no == self.fail_on_call:
            raise RuntimeError('CUDA out of memory simulated')
        # Deterministic score derived purely from content length & characters
        return [float(sum(ord(ch) for ch in (p[0] + p[1])) % 1000) / 100.0 for p in pairs]


def _make_reranker(tmp_path: Path, model: _FakeCrossEncoder, *, max_chars: int = 1200, runtime: str = 'torch') -> CrossEncoderReranker:
    paths = build_data_paths(tmp_path, str(tmp_path / 'vault'))
    cfg = AppConfig(
        vault_path=str(tmp_path / 'vault'),
        data_root=str(paths.global_root),
        reranker_enabled=True,
        reranker_max_chars=max_chars,
        vector_runtime=runtime,
    )
    return CrossEncoderReranker(cfg, paths, loader=lambda _d, _dev: model)


def test_d1_enabled_by_default_and_d2_disabled_by_default(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv(RERANK_LENGTH_BUCKET_ENV, raising=False)
    monkeypatch.delenv(RERANK_EXACT_DEDUP_ENV, raising=False)
    assert rerank_length_bucket_enabled() is True
    assert rerank_exact_dedup_enabled() is False

    fake = _FakeCrossEncoder(device='cuda:0')
    rr = _make_reranker(tmp_path, fake)
    pairs = [('q', 'long document text here'), ('q', 'short'), ('q', 'short')]
    scores, dev, *_ = rr._predict(pairs, 'cuda', batch_size=2)
    assert dev == 'cuda:0'
    # D1 length-sorts batches on CUDA Torch by default, while D2 stays off (duplicates preserved)
    assert fake.calls == [[('q', 'short'), ('q', 'short'), ('q', 'long document text here')]]
    assert rr.last_timing_report['length_bucket_applied'] is True
    assert rr.last_timing_report['dedup_reused_pairs'] == 0
    expected = [float(sum(ord(ch) for ch in (p[0] + p[1])) % 1000) / 100.0 for p in pairs]
    assert scores == expected

    # Explicit env override '0' disables D1 and preserves raw order
    monkeypatch.setenv(RERANK_LENGTH_BUCKET_ENV, '0')
    assert rerank_length_bucket_enabled() is False
    fake_off = _FakeCrossEncoder(device='cuda:0')
    rr_off = _make_reranker(tmp_path, fake_off)
    scores_off, *_ = rr_off._predict(pairs, 'cuda', batch_size=2)
    assert fake_off.calls == [pairs]
    assert rr_off.last_timing_report['length_bucket_applied'] is False
    assert rr_off.last_timing_report['dedup_reused_pairs'] == 0
    assert scores_off == expected


def test_d1_length_bucket_applies_only_to_cuda_torch_and_restores_exact_order(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv(RERANK_LENGTH_BUCKET_ENV, '1')
    monkeypatch.delenv(RERANK_EXACT_DEDUP_ENV, raising=False)

    pairs = [
        ('q', 'xxxxxxxxxxxx'),  # len 13 (idx 0)
        ('q', 'a'),             # len 2  (idx 1)
        ('q', 'bbbbb'),         # len 6  (idx 2)
        ('q', 'c'),             # len 2  (idx 3, tie with idx 1 -> stable order keeps idx 1 before idx 3)
    ]

    # 1. CUDA Torch -> length bucket applied and original order scores restored
    fake_cuda = _FakeCrossEncoder(device='cuda:0')
    rr_cuda = _make_reranker(tmp_path, fake_cuda, runtime='torch')
    scores_cuda, *_ = rr_cuda._predict(pairs, 'cuda', batch_size=2)
    assert rr_cuda.last_timing_report['length_bucket_applied'] is True
    assert fake_cuda.calls[0] == [('q', 'a'), ('q', 'c'), ('q', 'bbbbb'), ('q', 'xxxxxxxxxxxx')]
    expected = [float(sum(ord(ch) for ch in (p[0] + p[1])) % 1000) / 100.0 for p in pairs]
    assert scores_cuda == expected

    # 2. CPU -> must NOT apply length bucketing
    fake_cpu = _FakeCrossEncoder(device='cpu')
    rr_cpu = _make_reranker(tmp_path, fake_cpu, runtime='torch')
    scores_cpu, *_ = rr_cpu._predict(pairs, 'cpu', batch_size=2)
    assert rr_cpu.last_timing_report['length_bucket_applied'] is False
    assert fake_cpu.calls[0] == pairs
    assert scores_cpu == expected

    # 3. ONNX runtime -> must NOT apply length bucketing even if device string starts with cuda
    fake_onnx = _FakeCrossEncoder(device='cuda:0')
    rr_onnx = _make_reranker(tmp_path, fake_onnx, runtime='onnx')
    scores_onnx, *_ = rr_onnx._predict(pairs, 'cuda', batch_size=2)
    assert rr_onnx.last_timing_report['length_bucket_applied'] is False
    assert fake_onnx.calls[0] == pairs
    assert scores_onnx == expected


def test_d2_intra_vault_cross_vault_full_hit_session_cleanup_and_compat_isolation(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv(RERANK_LENGTH_BUCKET_ENV, '0')
    monkeypatch.setenv(RERANK_EXACT_DEDUP_ENV, '1')

    fake_cuda = _FakeCrossEncoder(device='cuda:0')
    rr = _make_reranker(tmp_path, fake_cuda)

    with semantic_query_session():
        # Vault A: intra-vault duplicate ('q', 'dup') appears twice
        s1, dev1, *_ = rr._predict([('q', 'dup'), ('q', 'uniq_a'), ('q', 'dup')], 'cuda', batch_size=8)
        assert len(fake_cuda.calls) == 1
        assert fake_cuda.calls[0] == [('q', 'dup'), ('q', 'uniq_a')]
        assert s1[0] == s1[2]
        assert dev1 == 'cuda:0'
        assert rr.last_timing_report['dedup_reused_pairs'] == 1

        # Vault B: 100% session cache hit -> zero model.predict calls, live device resolved cleanly
        s2, dev2, c_before, c_after, c_delta, _ = rr._predict([('q', 'dup'), ('q', 'uniq_a')], 'cuda', batch_size=8)
        assert len(fake_cuda.calls) == 1
        assert s2 == [s1[0], s1[1]]
        assert dev2 == 'cuda:0'
        assert (c_before, c_after, c_delta) == (0, 0, 0)
        assert rr.last_timing_report['dedup_reused_pairs'] == 2

        # Different device (CPU) in same session MUST NOT reuse CUDA score
        fake_cpu = _FakeCrossEncoder(device='cpu')
        rr_cpu = _make_reranker(tmp_path, fake_cpu)
        rr_cpu._predict([('q', 'dup')], 'cpu', batch_size=8)
        assert len(fake_cpu.calls) == 1

        # Different max_chars MUST NOT reuse score
        fake_trunc = _FakeCrossEncoder(device='cuda:0')
        rr_trunc = _make_reranker(tmp_path, fake_trunc, max_chars=800)
        rr_trunc._predict([('q', 'dup')], 'cuda', batch_size=8)
        assert len(fake_trunc.calls) == 1

    # Next query session: cache must have been cleared (zero cross-query caching)
    with semantic_query_session():
        rr._predict([('q', 'dup')], 'cuda', batch_size=8)
        assert len(fake_cuda.calls) == 2


def test_d2_preserves_distinct_hit_base_scores_and_does_not_cache_on_error(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv(RERANK_LENGTH_BUCKET_ENV, '1')
    monkeypatch.setenv(RERANK_EXACT_DEDUP_ENV, '1')

    # Exception / OOM must never pollute session cache
    failing = _FakeCrossEncoder(device='cuda:0', fail_on_call=1)
    rr_fail = _make_reranker(tmp_path, failing)
    with semantic_query_session():
        with pytest.raises(RuntimeError, match='CUDA out of memory'):
            rr_fail._predict([('q', 'same_doc')], 'cuda', batch_size=8)
        # Second call succeeds -> must run model.predict, not read corrupt cache
        failing.fail_on_call = None
        scores, *_ = rr_fail._predict([('q', 'same_doc')], 'cuda', batch_size=8)
        assert len(failing.calls) == 2
        assert len(scores) == 1

    # Same text with different base hit.score must keep distinct combined scores
    from omniclip_rag import reranker as rr_mod
    monkeypatch.setattr(rr_mod, 'is_local_reranker_ready', lambda *_a, **_kw: True)
    monkeypatch.setattr(rr_mod, 'resolve_vector_device', lambda *_a, **_kw: 'cuda')
    fake_ok = _FakeCrossEncoder(device='cuda:0')
    rr_ok = _make_reranker(tmp_path, fake_ok)
    hit_a = SearchHit(score=90.0, title='Same', anchor='', source_path='a.md', rendered_text='identical body', chunk_id='id_a')
    hit_b = SearchHit(score=40.0, title='Same', anchor='', source_path='b.md', rendered_text='identical body', chunk_id='id_b')
    with semantic_query_session():
        rescored, outcome = rr_ok.rerank('q', [hit_a, hit_b], candidate_limit=2)
    assert outcome.applied is True
    assert len(fake_ok.calls) == 1
    assert len(fake_ok.calls[0]) == 1  # deduplicated to 1 model input
    assert [h.chunk_id for h in rescored] == ['id_a', 'id_b']
    assert rescored[0].score > rescored[1].score
