from __future__ import annotations

import os
from pathlib import Path

from omniclip_rag.config import (
    AppConfig,
    DEFAULT_QUERY_MODEL_IDLE_MINUTES,
    QUERY_MODEL_IDLE_MINUTES_OPTIONS,
    build_data_paths,
    load_config,
    normalize_query_model_idle_minutes,
    save_config,
)
from omniclip_rag.query_subprocess import (
    ResidentQueryWorkerManager,
    query_worker_daemon_command,
)
from omniclip_rag.vector_index import (
    LanceDbVectorIndex,
    semantic_query_session,
    semantic_query_vector_cache_stats,
    snapshot_session_index_versions,
)


def test_query_model_idle_minutes_normalization_and_persistence(tmp_path: Path) -> None:
    assert DEFAULT_QUERY_MODEL_IDLE_MINUTES == 0
    assert QUERY_MODEL_IDLE_MINUTES_OPTIONS == (0, 60, 30, 15, 5)
    assert normalize_query_model_idle_minutes(0) == 0
    assert normalize_query_model_idle_minutes(-10) == 0
    assert normalize_query_model_idle_minutes(30) == 30
    assert normalize_query_model_idle_minutes(28) == 30
    assert normalize_query_model_idle_minutes('bad', default=0) == 0

    paths = build_data_paths(tmp_path, str(tmp_path / 'vault'))
    paths.root.mkdir(parents=True, exist_ok=True)
    cfg = AppConfig(
        vault_path=str(tmp_path / 'vault'),
        data_root=str(paths.global_root),
        query_model_idle_minutes=30,
    )
    save_config(cfg, paths)
    loaded = load_config(paths)
    assert loaded is not None
    assert loaded.query_model_idle_minutes == 30


def test_resident_worker_idle_timeout_policy() -> None:
    cmd_forever = query_worker_daemon_command(worker_port=12345, idle_timeout=None)
    assert '--idle-timeout' in cmd_forever
    assert cmd_forever[cmd_forever.index('--idle-timeout') + 1] == '0'

    cmd_30m = query_worker_daemon_command(worker_port=12345, idle_timeout=1800.0)
    assert cmd_30m[cmd_30m.index('--idle-timeout') + 1] == '1800.000'

    client = ResidentQueryWorkerManager(idle_timeout=0)
    assert client._idle_timeout is None
    client._arm_idle_timer_locked()
    assert client._idle_timer is None

    client.set_idle_timeout(1800.0)
    assert client._idle_timeout == 1800.0
    client.set_idle_timeout(0)
    assert client._idle_timeout is None


class _FakeLanceQuery:
    def __init__(self, rows: list[dict[str, object]], *, support_select: bool = True) -> None:
        self._rows = rows
        self._support_select = support_select
        self.selected_columns: list[str] | None = None

    def where(self, _expr: str, prefilter: bool = True):
        return self

    def select(self, columns: list[str]):
        if not self._support_select:
            raise RuntimeError('select not supported')
        self.selected_columns = list(columns)
        return self

    def limit(self, n: int):
        self._limit = n
        return self

    def to_list(self) -> list[dict[str, object]]:
        rows = self._rows[: getattr(self, '_limit', len(self._rows))]
        if self.selected_columns is not None:
            return [{k: r[k] for k in self.selected_columns if k in r} for r in rows]
        return list(rows)


class _FakeLanceTable:
    def __init__(self, rows: list[dict[str, object]], *, support_select: bool = True, version: int = 1) -> None:
        self._rows = rows
        self._support_select = support_select
        self.version = version
        self.last_query: _FakeLanceQuery | None = None

    def search(self, _vector: list[float]) -> _FakeLanceQuery:
        self.last_query = _FakeLanceQuery(self._rows, support_select=self._support_select)
        return self.last_query


def test_per_request_query_vector_reuse_and_lancedb_projection_equivalence(tmp_path: Path) -> None:
    paths_a = build_data_paths(tmp_path, str(tmp_path / 'vault_a'))
    paths_b = build_data_paths(tmp_path, str(tmp_path / 'vault_b'))
    cfg_a = AppConfig(vault_path=str(tmp_path / 'vault_a'), data_root=str(paths_a.global_root), vector_model='bge-m3')
    cfg_b = AppConfig(vault_path=str(tmp_path / 'vault_b'), data_root=str(paths_b.global_root), vector_model='bge-m3')

    rows = [
        {'chunk_id': 'c1', '_distance': 0.1, 'vector': [0.1, 0.2, 0.3], 'extra': 'ignored'},
        {'chunk_id': 'c2', '_distance': 0.25, 'vector': [0.4, 0.5, 0.6], 'extra': 'ignored'},
    ]
    table_a = _FakeLanceTable(rows, support_select=True)
    table_b = _FakeLanceTable(rows, support_select=False)

    idx_a = LanceDbVectorIndex(cfg_a, paths_a)
    idx_b = LanceDbVectorIndex(cfg_b, paths_b)
    encode_calls: list[str] = []

    def _fake_encode(texts: list[str]) -> list[list[float]]:
        encode_calls.extend(texts)
        return [[0.1, 0.2, 0.3] for _ in texts]

    idx_a._table_exists = lambda: True  # type: ignore[method-assign]
    idx_b._table_exists = lambda: True  # type: ignore[method-assign]
    idx_a._table = lambda: table_a  # type: ignore[method-assign]
    idx_b._table = lambda: table_b  # type: ignore[method-assign]
    idx_a._embedding_device = lambda: 'cuda'  # type: ignore[method-assign]
    idx_b._embedding_device = lambda: 'cuda'  # type: ignore[method-assign]
    idx_a._encode = _fake_encode  # type: ignore[method-assign]
    idx_b._encode = _fake_encode  # type: ignore[method-assign]
    idx_a._vector_dimension = 3
    idx_b._vector_dimension = 3

    with semantic_query_session():
        hits_a = idx_a.search('hello world', limit=5)
        hits_b = idx_b.search('hello world', limit=5)
        stats = semantic_query_vector_cache_stats()

    assert len(encode_calls) == 1
    assert stats == {'hits': 1, 'misses': 1}
    assert table_a.last_query is not None and table_a.last_query.selected_columns == ['chunk_id', '_distance']
    assert [(h.chunk_id, h.score) for h in hits_a] == [(h.chunk_id, h.score) for h in hits_b]

    # Outside session: cache is cleared and next query re-encodes
    with semantic_query_session():
        idx_a.search('hello world', limit=5)
    assert len(encode_calls) == 2


def test_config_workspace_query_model_idle_ui(tmp_path: Path) -> None:
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PySide6 import QtWidgets
    from omniclip_rag.ui_next_qt.config_workspace import ConfigWorkspace
    from omniclip_rag.ui_next_qt.theme import build_theme

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert app is not None

    paths = build_data_paths(tmp_path, str(tmp_path / 'vault'))
    paths.root.mkdir(parents=True, exist_ok=True)
    cfg = AppConfig(vault_path=str(tmp_path / 'vault'), data_root=str(paths.global_root), ui_language='zh-CN')
    workspace = ConfigWorkspace(config=cfg, paths=paths, language_code='zh-CN', theme=build_theme('classic', 100))
    try:
        labels = [workspace.query_model_idle_combo.itemText(i) for i in range(workspace.query_model_idle_combo.count())]
        assert labels == ['持续驻留', '60 分钟', '30 分钟（推荐）', '15 分钟', '5 分钟']
        assert workspace._query_model_idle_value() == 0
        workspace._set_query_model_idle_value(30)
        collected, _ = workspace._collect_config(False)
        assert collected.query_model_idle_minutes == 30
    finally:
        workspace.close()


def test_desktop_entry_idle_timeout_zero_means_stay_resident(monkeypatch) -> None:
    from omniclip_rag.app_entry import desktop as desktop_mod
    from omniclip_rag import query_subprocess as qs_mod

    captured: list[tuple[int, float | None]] = []

    def _fake_daemon(*, worker_port: int, idle_timeout: float | None = None) -> int:
        captured.append((worker_port, idle_timeout))
        return 0

    monkeypatch.setattr(qs_mod, 'run_query_worker_daemon', _fake_daemon)

    assert desktop_mod.main(['--query-worker', '--worker-port', '54321', '--idle-timeout', '0']) == 0
    assert captured[-1] == (54321, None)

    assert desktop_mod.main(['--query-worker', '--worker-port', '54321', '--idle-timeout', '1800']) == 0
    assert captured[-1] == (54321, 1800.0)


def test_vector_reuse_restores_execution_report_and_respects_index_stamp(tmp_path: Path) -> None:
    paths_a = build_data_paths(tmp_path, str(tmp_path / 'vault_a'))
    paths_b = build_data_paths(tmp_path, str(tmp_path / 'vault_b'))
    cfg_a = AppConfig(vault_path=str(tmp_path / 'vault_a'), data_root=str(paths_a.global_root), vector_model='bge-m3')
    cfg_b = AppConfig(vault_path=str(tmp_path / 'vault_b'), data_root=str(paths_b.global_root), vector_model='bge-m3')

    rows = [{'chunk_id': 'c1', '_distance': 0.1}]
    idx_a = LanceDbVectorIndex(cfg_a, paths_a)
    idx_b = LanceDbVectorIndex(cfg_b, paths_b)
    encode_calls = 0

    def _fake_encode_a(texts: list[str]) -> list[list[float]]:
        nonlocal encode_calls
        encode_calls += 1
        idx_a._last_execution_report = {'resolved_device': 'cuda', 'requested_device': 'cuda'}
        return [[0.1, 0.2, 0.3] for _ in texts]

    def _fake_encode_b(texts: list[str]) -> list[list[float]]:
        nonlocal encode_calls
        encode_calls += 1
        idx_b._last_execution_report = {'resolved_device': 'cuda', 'requested_device': 'cuda'}
        return [[0.1, 0.2, 0.3] for _ in texts]

    for idx, enc in ((idx_a, _fake_encode_a), (idx_b, _fake_encode_b)):
        idx._table_exists = lambda: True  # type: ignore[method-assign]
        idx._table = lambda: _FakeLanceTable(rows, support_select=True)  # type: ignore[method-assign]
        idx._embedding_device = lambda: 'cuda'  # type: ignore[method-assign]
        idx._encode = enc  # type: ignore[method-assign]
        idx._vector_dimension = 3

    idx_a._index_version_token = lambda: (('version', 125),)  # type: ignore[method-assign]
    version_b = (('version', 37),)
    idx_b._index_version_token = lambda: version_b  # type: ignore[method-assign]

    with semantic_query_session():
        idx_a.search('test query', limit=5)
        idx_b.search('test query', limit=5)
        assert encode_calls == 1
        assert idx_b.last_execution_report()['resolved_device'] == 'cuda'
        assert idx_b.last_execution_report()['query_vector_reused'] is True

        # Index version changes on vault B -> must NOT reuse stale cache entry
        version_b = (('version', 38),)
        idx_b.search('test query', limit=5)
        assert encode_calls == 2
        assert idx_b.last_execution_report()['query_vector_reused'] is False


def test_real_lancedb_projection_and_dual_vault_reuse_with_write_invalidation(tmp_path: Path) -> None:
    import pytest
    lancedb = pytest.importorskip('lancedb')

    paths_a = build_data_paths(tmp_path, str(tmp_path / 'vault_a'))
    paths_b = build_data_paths(tmp_path, str(tmp_path / 'vault_b'))
    cfg_a = AppConfig(vault_path=str(tmp_path / 'vault_a'), data_root=str(paths_a.global_root), vector_model='bge-m3')
    cfg_b = AppConfig(vault_path=str(tmp_path / 'vault_b'), data_root=str(paths_b.global_root), vector_model='bge-m3')

    idx_a = LanceDbVectorIndex(cfg_a, paths_a)
    idx_b = LanceDbVectorIndex(cfg_b, paths_b)
    db_a = lancedb.connect(str(idx_a._db_dir))
    db_b = lancedb.connect(str(idx_b._db_dir))
    table_a = db_a.create_table(
        idx_a._table_name,
        [{'chunk_id': 'a1', 'source_path': 'doc_a.md', 'vector': [1.0, 0.0, 0.0]}],
    )
    table_b = db_b.create_table(
        idx_b._table_name,
        [{'chunk_id': 'b1', 'source_path': 'doc_b.md', 'vector': [1.0, 0.0, 0.0]}],
    )
    # Advance vault A to a different version than vault B to mirror real multi-vault state
    table_a.add([{'chunk_id': 'a2', 'source_path': 'doc_a2.md', 'vector': [0.0, 1.0, 0.0]}])
    assert table_a.version != table_b.version

    # Verify projection equivalence on real LanceDB
    projected = table_a.search([1.0, 0.0, 0.0]).select(['chunk_id', '_distance']).limit(2).to_list()
    full = table_a.search([1.0, 0.0, 0.0]).limit(2).to_list()
    assert [(r['chunk_id'], r['_distance']) for r in projected] == [(r['chunk_id'], r['_distance']) for r in full]

    encode_calls = 0

    def _fake_encode(texts: list[str]) -> list[list[float]]:
        nonlocal encode_calls
        encode_calls += 1
        return [[1.0, 0.0, 0.0] for _ in texts]

    idx_a._db = db_a
    idx_b._db = db_b
    idx_a._embedding_device = lambda: 'cpu'  # type: ignore[method-assign]
    idx_b._embedding_device = lambda: 'cpu'  # type: ignore[method-assign]
    idx_a._encode = _fake_encode  # type: ignore[method-assign]
    idx_b._encode = _fake_encode  # type: ignore[method-assign]
    idx_a._vector_dimension = 3
    idx_b._vector_dimension = 3

    with semantic_query_session():
        snapshot_session_index_versions([idx_a._table_storage_path(), idx_b._table_storage_path()])
        hits_a = idx_a.search('real lance query', limit=5)
        hits_b = idx_b.search('real lance query', limit=5)
        stats = semantic_query_vector_cache_stats()
        assert encode_calls == 1
        assert stats == {'hits': 1, 'misses': 1}
        assert [h.chunk_id for h in hits_a][0] == 'a1'
        assert [h.chunk_id for h in hits_b] == ['b1']

        # Real write to vault B increments table version -> must NOT reuse cached vector
        table_b.add([{'chunk_id': 'b2', 'source_path': 'doc_b2.md', 'vector': [0.99, 0.01, 0.0]}])
        hits_b_after = idx_b.search('real lance query', limit=5)
        assert encode_calls == 2
        assert idx_b.last_execution_report()['query_vector_reused'] is False
        assert set(h.chunk_id for h in hits_b_after) == {'b1', 'b2'}

    # Pre-snapshot scenario: query A, write to B BEFORE first search on B -> B must NOT reuse
    encode_calls = 0
    with semantic_query_session():
        snapshot_session_index_versions([idx_a._table_storage_path(), idx_b._table_storage_path()])
        idx_a.search('pre-snapshot query', limit=5)
        assert encode_calls == 1
        table_b.add([{'chunk_id': 'b3', 'source_path': 'doc_b3.md', 'vector': [0.98, 0.02, 0.0]}])
        hits_b_pre = idx_b.search('pre-snapshot query', limit=5)
        assert encode_calls == 2
        assert idx_b.last_execution_report()['query_vector_reused'] is False
        assert 'b3' in {h.chunk_id for h in hits_b_pre}


def test_real_subprocess_dynamic_idle_timeout_sync(caplog) -> None:
    import logging
    import time

    caplog.set_level(logging.WARNING, logger='omniclip_rag.query_subprocess')
    manager = ResidentQueryWorkerManager(idle_timeout=0.6)
    try:
        manager._spawn(('sig', 'test'))
        proc = manager._process
        assert proc is not None and proc.poll() is None

        # Switch live worker from 0.6s to stay-resident (None)
        manager.set_idle_timeout(None)
        deadline = time.monotonic() + 1.5
        while manager._pending_idle_sync and time.monotonic() < deadline:
            time.sleep(0.02)
        assert manager._pending_idle_sync is False, 'ACK was not accepted; _pending_idle_sync remained True'
        assert 'unexpected ack' not in caplog.text.lower()

        time.sleep(1.0)
        assert proc.poll() is None, 'Child worker exited on old 0.6s timeout instead of staying resident'

        # Now shorten live worker timeout to 0.3s and verify it exits cleanly
        manager.set_idle_timeout(0.3)
        deadline = time.monotonic() + 2.0
        while proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert proc.poll() is not None, 'Child worker did not exit after shortening idle timeout to 0.3s'
        assert 'unexpected ack' not in caplog.text.lower()
    finally:
        manager.shutdown()


def test_missing_baseline_forbids_vector_reuse(tmp_path: Path) -> None:
    from omniclip_rag.vector_index import check_session_index_unchanged

    missing_dir = tmp_path / 'nonexistent_table.lance'
    with semantic_query_session():
        snapshot_session_index_versions([missing_dir])
        assert check_session_index_unchanged(str(missing_dir), (('version', 1),)) is False
        assert check_session_index_unchanged(str(missing_dir), None) is False


def test_real_dual_vault_resident_worker_preserves_per_vault_query_stage_and_writes_anonymous_summary(
    tmp_path: Path,
) -> None:
    import json
    from omniclip_rag.config import ensure_data_paths
    from omniclip_rag.query_subprocess import config_to_payload
    from omniclip_rag.service import OmniClipService

    vault_a = tmp_path / 'vault_alpha'
    vault_b = tmp_path / 'vault_beta'
    vault_a.mkdir()
    vault_b.mkdir()
    (vault_a / 'note_a.md').write_text('# Alpha\n- secret_term_xyz in alpha note\n', encoding='utf-8')
    (vault_b / 'note_b.md').write_text('# Beta\n- secret_term_xyz in beta note\n', encoding='utf-8')

    data_root = tmp_path / 'data'
    for vp in (vault_a, vault_b):
        paths = ensure_data_paths(str(data_root), str(vp))
        cfg = AppConfig(
            vault_path=str(vp),
            vault_paths=[str(vault_a), str(vault_b)],
            md_selected_vault_paths=[str(vault_a), str(vault_b)],
            data_root=str(paths.global_root),
            vector_backend='disabled',
            reranker_enabled=False,
        )
        svc = OmniClipService(cfg, paths)
        svc.rebuild_index()
        svc.close()

    base_paths = ensure_data_paths(str(data_root), str(vault_a))
    query_cfg = AppConfig(
        vault_path=str(vault_a),
        vault_paths=[str(vault_a), str(vault_b)],
        md_selected_vault_paths=[str(vault_a), str(vault_b)],
        data_root=str(base_paths.global_root),
        vector_backend='disabled',
        reranker_enabled=False,
        query_model_idle_minutes=0,
    )
    request = {
        'config': config_to_payload(query_cfg),
        'query_text': 'secret_term_xyz',
        'score_threshold': 0.0,
        'allowed_families': ['markdown'],
        'copy_result': False,
        'query_mode': 'hybrid',
        'limit': 10,
    }

    manager = ResidentQueryWorkerManager(idle_timeout=None)
    try:
        payload1, err1 = manager.run_query(request)
        assert err1 == '' and payload1 is not None
        payload2, err2 = manager.run_query(request)
        assert err2 == '' and payload2 is not None

        for idx, payload in enumerate((payload1, payload2), start=1):
            insights = payload['result']['insights']
            trace_lines = insights['trace_lines']
            stage_lines = [line for line in trace_lines if str(line).startswith('QUERY_STAGE ')]
            worker_lines = [line for line in trace_lines if str(line).startswith('QUERY_WORKER ')]
            assert len(stage_lines) == 2, f'Expected 2 per-vault QUERY_STAGE lines, got {len(stage_lines)}'
            assert len(worker_lines) == 1
            for sline in stage_lines:
                parsed = json.loads(sline[len('QUERY_STAGE '):])
                assert 'stage_ms' in parsed and 'fts' in parsed['stage_ms'] and 'like' in parsed['stage_ms']
                assert 'candidate_funnel' in parsed
                assert 'total_ms' in parsed
            worker_info = json.loads(worker_lines[0][len('QUERY_WORKER '):])
            assert worker_info['worker_spawned'] is (idx == 1)
            assert worker_info['worker_query_count'] == idx

        summary_file = base_paths.state_dir / 'query_perf_summary.jsonl'
        assert summary_file.exists()
        summary_text = summary_file.read_text(encoding='utf-8')
        assert 'secret_term_xyz' not in summary_text
        assert 'vault_alpha' not in summary_text
        assert 'vault_beta' not in summary_text
        records = [json.loads(line) for line in summary_text.splitlines() if line.strip()]
        assert len(records) == 2
        assert records[0]['vault_count'] == 2
        assert records[0]['elapsed_ms'] > 0
        assert records[1]['elapsed_ms'] > 0
        assert records[0]['elapsed_ms'] >= int(records[0]['worker']['worker_startup_ms'])
        assert records[1]['worker']['worker_query_count'] == 2
    finally:
        manager.shutdown()


def test_vector_reuse_zeroes_load_and_infer_timings_and_clears_release_reason(tmp_path: Path) -> None:
    paths_a = build_data_paths(tmp_path, str(tmp_path / 'vault_a'))
    paths_b = build_data_paths(tmp_path, str(tmp_path / 'vault_b'))
    cfg_a = AppConfig(vault_path=str(tmp_path / 'vault_a'), data_root=str(paths_a.global_root), vector_model='bge-m3')
    cfg_b = AppConfig(vault_path=str(tmp_path / 'vault_b'), data_root=str(paths_b.global_root), vector_model='bge-m3')

    rows = [{'chunk_id': 'c1', '_distance': 0.1}]
    idx_a = LanceDbVectorIndex(cfg_a, paths_a)
    idx_b = LanceDbVectorIndex(cfg_b, paths_b)

    def _fake_encode_a(texts: list[str]) -> list[list[float]]:
        idx_a._last_execution_report = {
            'resolved_device': 'cuda',
            'model_load_ms': 2959.73,
            'infer_ms': 270.11,
            'model_cache_hit': False,
            'encoder_release_reason': 'gpu_memory_pressure',
        }
        return [[0.1, 0.2, 0.3] for _ in texts]

    for idx in (idx_a, idx_b):
        idx._table_exists = lambda: True  # type: ignore[method-assign]
        idx._table = lambda: _FakeLanceTable(rows, support_select=True)  # type: ignore[method-assign]
        idx._embedding_device = lambda: 'cuda'  # type: ignore[method-assign]
        idx._vector_dimension = 3
    idx_a._encode = _fake_encode_a  # type: ignore[method-assign]
    idx_b._encode = lambda _t: (_ for _ in ()).throw(AssertionError('Should reuse cached vector'))  # type: ignore[method-assign]

    with semantic_query_session():
        idx_a.search('timing check', limit=5)
        idx_b.search('timing check', limit=5)

    rep_b = idx_b.last_execution_report()
    assert rep_b['query_vector_reused'] is True
    assert rep_b['resolved_device'] == 'cuda'
    assert rep_b['encode_ms'] == 0.0
    assert rep_b['model_load_ms'] == 0.0
    assert rep_b['infer_ms'] == 0.0
    assert 'encoder_release_reason' not in rep_b


def test_shared_reranker_clears_stale_timing_report_when_skipped(tmp_path: Path) -> None:
    from omniclip_rag.models import SearchHit
    from omniclip_rag.reranker import CrossEncoderReranker

    paths = build_data_paths(tmp_path, str(tmp_path / 'vault'))
    cfg = AppConfig(vault_path=str(tmp_path / 'vault'), data_root=str(paths.global_root), reranker_enabled=True)
    reranker = CrossEncoderReranker(cfg, paths)
    reranker.last_timing_report = {'model_load_ms': 1500.0, 'infer_ms': 3200.0, 'model_cache_hit': False}

    single_hit = [
        SearchHit(score=80.0, title='T', anchor='', source_path='a.md', rendered_text='body', chunk_id='c1')
    ]
    _, outcome = reranker.rerank('query', single_hit, candidate_limit=1)
    assert outcome.applied is False
    assert reranker.last_timing_report == {}


def test_eval_retrieval_quality_compare_detects_exact_match_and_diff() -> None:
    import importlib.util
    import json

    script_path = Path(__file__).resolve().parents[1] / 'scripts' / 'eval_retrieval_quality.py'
    spec = importlib.util.spec_from_file_location('eval_retrieval_quality', script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert len(mod.DEFAULT_SYNTHETIC_QUERIES) == 12
    sample_stage = {
        'stage_ms': {'fts': 1},
        'candidate_funnel': {
            'fts': 1, 'like': 0, 'fused': 1, 'after_threshold': 1,
            'threshold_dropped': 0, 'hydrated': 1, 'final_returned': 1, 'rerank_applied': False,
        },
        'candidate_hashes': {
            'fts_ids_hash': '1111111111111111',
            'like_ids_hash': '2222222222222222',
            'vector_ids_hash': '3333333333333333',
            'fused_ids_hash': '4444444444444444',
            'rerank_input_order_hash': '5555555555555555',
            'final_order_hash': '6666666666666666',
        },
        'total_ms': 10,
    }
    sample_meta = {
        'limit': 35, 'threshold': 35.0, 'vector_model': 'bge-m3', 'reranker_model': 'rr',
        'vector_runtime': 'torch', 'vector_device': 'cuda', 'onnx_reranker_precision': 'auto',
        'allowed_families': ['markdown'], 'vault_index_fingerprints': ['abcdef0123456789'],
    }
    sample_payload = {
        'status': 'ok',
        'result': {
            'hits': [
                {'chunk_id': 'c1', 'source_family': 'markdown', 'source_label': 'A', 'source_path': 'a.md', 'score': 82.5, 'display_text': 'txt', 'preview_text': 'pre'}
            ],
            'context_text': 'ctx',
            'insights': {'elapsed_ms': 120, 'trace_lines': [f'QUERY_STAGE {json.dumps(sample_stage)}']},
        }
    }
    base = {'metadata': sample_meta, 'queries': [mod.summarize_query_payload('q1', 'zh_short', sample_payload, query_text='q')]}
    same = {'metadata': sample_meta, 'queries': [mod.summarize_query_payload('q1', 'zh_short', sample_payload, query_text='q')]}
    rep_ok = mod.compare_eval_runs(base, same)
    assert rep_ok['passed'] is True
    assert rep_ok['quality']['max_score_diff'] == 0.0

    altered_payload = {
        'status': 'ok',
        'result': {
            'hits': [
                {'chunk_id': 'c1', 'source_family': 'markdown', 'source_label': 'A', 'source_path': 'a.md', 'score': 82.51, 'display_text': 'txt', 'preview_text': 'pre'}
            ],
            'context_text': 'ctx',
            'insights': {'elapsed_ms': 120, 'trace_lines': [f'QUERY_STAGE {json.dumps(sample_stage)}']},
        }
    }
    diff_run = {'metadata': sample_meta, 'queries': [mod.summarize_query_payload('q1', 'zh_short', altered_payload, query_text='q')]}
    rep_fail = mod.compare_eval_runs(base, diff_run, score_tol=0.0)
    assert rep_fail['passed'] is False
    assert abs(rep_fail['quality']['max_score_diff'] - 0.01) < 1e-9
