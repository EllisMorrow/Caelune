from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from omniclip_rag.config import AppConfig, ensure_data_paths, save_config
from omniclip_rag.service import OmniClipService


def _load_eval_module():
    script_path = Path(__file__).resolve().parents[1] / 'scripts' / 'eval_retrieval_quality.py'
    spec = importlib.util.spec_from_file_location('eval_retrieval_quality_mod', script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sample_meta(*, vector_device: str = 'cuda', fingerprints: list[str] | None = None):
    return {
        'limit': 35,
        'threshold': 35.0,
        'vector_model': 'bge-m3',
        'reranker_model': 'rr',
        'vector_runtime': 'torch',
        'vector_device': vector_device,
        'onnx_reranker_precision': 'auto',
        'allowed_families': ['markdown'],
        'vault_index_fingerprints': list(fingerprints or ['abcdef0123456789']),
    }


def _sample_ok_payload(*, fts_count: int = 10, fts_hash: str = 'aaaa1111aaaa1111', score: float = 82.5, warnings: list[str] | None = None, context_text: str = 'ctx'):
    stage = {
        'stage_ms': {'fts': 5, 'like': 2},
        'candidate_funnel': {
            'fts': fts_count,
            'like': 2,
            'fused': 10,
            'after_threshold': 10,
            'threshold_dropped': 0,
            'hydrated': 1,
            'final_returned': 1,
            'rerank_applied': False,
        },
        'candidate_hashes': {
            'fts_ids_hash': fts_hash,
            'like_ids_hash': 'bbbb2222bbbb2222',
            'vector_ids_hash': 'cccc3333cccc3333',
            'fused_ids_hash': 'dddd4444dddd4444',
            'rerank_input_order_hash': 'eeee5555eeee5555',
            'final_order_hash': 'ffff0000ffff0000',
        },
        'total_ms': 20,
    }
    return {
        'status': 'ok',
        'result': {
            'hits': [
                {
                    'chunk_id': 'c1',
                    'source_family': 'markdown',
                    'source_label': 'PrivateVaultName',
                    'source_path': 'D:/private/secret_note.md',
                    'score': score,
                    'display_text': 'some display text',
                    'preview_text': 'some preview',
                }
            ],
            'context_text': context_text,
            'insights': {
                'elapsed_ms': 100,
                'runtime_warnings': list(warnings or []),
                'scoped_warnings': [],
                'trace_lines': [f'QUERY_STAGE {json.dumps(stage)}'],
            },
        },
    }


def test_eval_rejects_empty_sets_duplicates_extra_ids_and_changed_query_text() -> None:
    mod = _load_eval_module()

    # 1. Empty sets must fail
    assert mod.compare_eval_runs({}, {})['passed'] is False
    assert mod.compare_eval_runs({'queries': []}, {'queries': []})['passed'] is False

    q1 = mod.summarize_query_payload('q1', 'zh_short', _sample_ok_payload(), query_text='alpha')
    q2 = mod.summarize_query_payload('q2', 'zh_short', _sample_ok_payload(), query_text='beta')

    # 2. Duplicate query IDs must fail
    dup_rep = mod.compare_eval_runs({'queries': [q1, q1]}, {'queries': [q1]})
    assert dup_rep['passed'] is False
    assert any(m['reason'] == 'duplicate_query_id' for m in dup_rep['quality']['mismatches'])

    # 3. Extra query ID in candidate must fail
    extra_rep = mod.compare_eval_runs({'queries': [q1]}, {'queries': [q1, q2]})
    assert extra_rep['passed'] is False
    assert any(m['reason'] == 'extra_in_candidate' for m in extra_rep['quality']['mismatches'])

    # 4. Same ID but different query text must fail
    q1_changed = mod.summarize_query_payload('q1', 'zh_short', _sample_ok_payload(), query_text='gamma')
    changed_rep = mod.compare_eval_runs({'queries': [q1]}, {'queries': [q1_changed]})
    assert changed_rep['passed'] is False
    assert any(m['reason'] == 'query_text_mismatch' for m in changed_rep['quality']['mismatches'])


def test_eval_detects_funnel_and_candidate_hash_regression_even_when_final_hits_match() -> None:
    mod = _load_eval_module()

    base_q = mod.summarize_query_payload('q1', 'zh_short', _sample_ok_payload(fts_count=10, fts_hash='aaaa1111aaaa1111'), query_text='alpha')
    cand_q_count = mod.summarize_query_payload('q1', 'zh_short', _sample_ok_payload(fts_count=0, fts_hash='aaaa1111aaaa1111'), query_text='alpha')
    rep_count = mod.compare_eval_runs({'metadata': _sample_meta(), 'queries': [base_q]}, {'metadata': _sample_meta(), 'queries': [cand_q_count]})
    assert rep_count['passed'] is False
    assert any(m['reason'] == 'candidate_funnel_mismatch' for m in rep_count['quality']['mismatches'])

    cand_q_hash = mod.summarize_query_payload('q1', 'zh_short', _sample_ok_payload(fts_count=10, fts_hash='bbbb2222bbbb2222'), query_text='alpha')
    rep_hash = mod.compare_eval_runs({'metadata': _sample_meta(), 'queries': [base_q]}, {'metadata': _sample_meta(), 'queries': [cand_q_hash]})
    assert rep_hash['passed'] is False
    assert any(m['reason'] == 'candidate_hashes_mismatch' for m in rep_hash['quality']['mismatches'])


def test_eval_rejects_error_status_and_degraded_runs_and_protects_privacy() -> None:
    mod = _load_eval_module()

    ok_q = mod.summarize_query_payload('q1', 'zh_short', _sample_ok_payload(), query_text='secret_user_query')
    # Privacy check: plaintext query, private path, and vault label must not appear in summary
    dumped = json.dumps(ok_q, ensure_ascii=False)
    assert 'secret_user_query' not in dumped
    assert 'PrivateVaultName' not in dumped
    assert 'secret_note.md' not in dumped

    err_q = mod.summarize_query_payload('q1', 'zh_short', {'status': 'error', 'error_message': 'boom'}, query_text='secret_user_query')
    assert err_q['status'] == 'error'
    rep_err = mod.compare_eval_runs({'queries': [ok_q]}, {'queries': [err_q]})
    assert rep_err['passed'] is False
    assert any(m['reason'] == 'query_execution_error' for m in rep_err['quality']['mismatches'])

    deg_q = mod.summarize_query_payload(
        'q1',
        'zh_short',
        _sample_ok_payload(warnings=['markdown_vector_query_failed']),
        query_text='secret_user_query',
    )
    assert deg_q['degraded'] is True
    rep_deg = mod.compare_eval_runs({'queries': [ok_q]}, {'queries': [deg_q]})
    assert rep_deg['passed'] is False
    assert any(m['reason'] == 'query_degraded' for m in rep_deg['quality']['mismatches'])


def test_eval_reconstructs_non_empty_context_hash_for_multi_vault_empty_context() -> None:
    mod = _load_eval_module()

    empty_ctx_payload = _sample_ok_payload(context_text='')
    q = mod.summarize_query_payload('q1', 'multi_vault', empty_ctx_payload, query_text='alpha')
    assert q['context_hash'] != ''
    assert q['context_hash'] != mod._sha256_short('')


def test_eval_cli_end_to_end_real_dual_vault_resident_worker(tmp_path: Path) -> None:
    mod = _load_eval_module()

    vault_a = tmp_path / 'vault_private_a'
    vault_b = tmp_path / 'vault_private_b'
    vault_a.mkdir()
    vault_b.mkdir()
    (vault_a / 'doc_a.md').write_text('# Alpha\n- eval_token_123 first note\n- eval_token_123 second line\n', encoding='utf-8')
    (vault_b / 'doc_b.md').write_text('# Beta\n- eval_token_123 third note\n', encoding='utf-8')

    data_root = tmp_path / 'iso_data'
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
        save_config(cfg, paths)
        svc = OmniClipService(cfg, paths)
        svc.rebuild_index()
        svc.close()

    qfile = tmp_path / 'queries.txt'
    qfile.write_text('eval_token_123\nnonexistent_zero_match_xyz\n', encoding='utf-8')
    baseline_path = tmp_path / 'baseline.json'

    # Refuse overwriting same baseline file
    rc_same = mod.main([
        '--data-root', str(data_root),
        '--queries-file', str(qfile),
        '--save-baseline', str(baseline_path),
        '--compare-baseline', str(baseline_path),
    ])
    assert rc_same == 2

    # Save baseline with --limit 2 (verify CLI limit actually takes effect)
    rc_save = mod.main([
        '--data-root', str(data_root),
        '--queries-file', str(qfile),
        '--limit', '2',
        '--threshold', '0',
        '--families', 'markdown',
        '--save-baseline', str(baseline_path),
    ])
    assert rc_save == 0
    assert baseline_path.exists()

    saved_text = baseline_path.read_text(encoding='utf-8')
    assert 'eval_token_123' not in saved_text
    assert 'vault_private_a' not in saved_text
    assert 'vault_private_b' not in saved_text

    saved = json.loads(saved_text)
    assert saved['metadata']['limit'] == 2
    q_hit = saved['queries'][0]
    q_zero = saved['queries'][1]
    assert q_hit['hit_count'] <= 2 and q_hit['hit_count'] > 0
    assert q_hit['context_hash'] != mod._sha256_short('')
    assert len(q_hit['vault_stages']) == 2
    assert q_hit['vault_stages'][0]['candidate_hashes'].get('fts_ids_hash')
    assert q_zero['hit_count'] == 0 and q_zero['status'] == 'ok'

    # Compare against baseline -> must pass with 0 mismatches
    rc_cmp = mod.main([
        '--data-root', str(data_root),
        '--queries-file', str(qfile),
        '--limit', '2',
        '--threshold', '0',
        '--families', 'markdown',
        '--compare-baseline', str(baseline_path),
    ])
    assert rc_cmp == 0


def test_eval_mode_pdf_only_tika_only_and_missing_markdown_index_no_unbound_local(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv('OMNICLIP_EVAL_CANDIDATE_HASHES', '1')
    vault = tmp_path / 'vault_ext'
    vault.mkdir()
    paths = ensure_data_paths(str(tmp_path / 'data'), str(vault))
    cfg = AppConfig(
        vault_path=str(vault),
        vault_paths=[str(vault)],
        md_selected_vault_paths=[str(vault)],
        data_root=str(paths.global_root),
        vector_backend='disabled',
        reranker_enabled=False,
    )
    svc = OmniClipService(cfg, paths)
    try:
        # 1. PDF-only without markdown index built
        res_pdf = svc.query('hello', limit=5, allowed_families=('pdf',))
        assert 'candidate_hashes' in res_pdf.insights.query_stage

        # 2. Tika-only without markdown index built
        res_tika = svc.query('hello', limit=5, allowed_families=('tika',))
        assert 'candidate_hashes' in res_tika.insights.query_stage

        # 3. Markdown requested while markdown index is NOT ready + PDF requested
        res_mixed = svc.query('hello', limit=5, allowed_families=('markdown', 'pdf'))
        assert 'candidate_hashes' in res_mixed.insights.query_stage
    finally:
        svc.close()


def test_eval_rejects_incomplete_records_corrupt_trace_missing_status_reranker_degradation_and_device_mismatch(
    tmp_path: Path,
    monkeypatch,
) -> None:
    mod = _load_eval_module()

    # 1. Records containing only ID must fail (no false pass on symmetric missing data)
    bare = {'queries': [{'id': 'q1'}]}
    bare_rep = mod.compare_eval_runs(bare, bare)
    assert bare_rep['passed'] is False
    assert any(m['reason'] == 'incomplete_eval_record' for m in bare_rep['quality']['mismatches'])

    # 2. Missing status field must NOT default to ok
    no_status_payload = {'result': {'hits': [], 'context_text': '', 'insights': {'elapsed_ms': 1, 'trace_lines': []}}}
    no_status_q = mod.summarize_query_payload('q1', 'zh_short', no_status_payload, query_text='alpha')
    assert no_status_q['status'] == 'error'

    # 3. Corrupt QUERY_STAGE JSON must fail instead of being silently ignored
    corrupt_payload = _sample_ok_payload()
    corrupt_payload['result']['insights']['trace_lines'] = ['QUERY_STAGE {broken_json']
    corrupt_q = mod.summarize_query_payload('q1', 'zh_short', corrupt_payload, query_text='alpha')
    assert corrupt_q['trace_parse_errors'] == 1
    corrupt_rep = mod.compare_eval_runs({'queries': [corrupt_q]}, {'queries': [corrupt_q]})
    assert corrupt_rep['passed'] is False
    assert any(m['reason'] == 'trace_parse_error' for m in corrupt_rep['quality']['mismatches'])

    # 4. Real production reranker degradation warnings must be caught
    ok_q = mod.summarize_query_payload('q1', 'zh_short', _sample_ok_payload(), query_text='alpha')
    for warn in ('markdown_reranker_unavailable', 'markdown_reranker_resource_guard'):
        deg_q = mod.summarize_query_payload('q1', 'zh_short', _sample_ok_payload(warnings=[warn]), query_text='alpha')
        assert deg_q['degraded'] is True
        rep_w = mod.compare_eval_runs({'queries': [ok_q]}, {'queries': [deg_q]})
        assert rep_w['passed'] is False
        assert any(m['reason'] == 'query_degraded' for m in rep_w['quality']['mismatches'])

    # 5. Structured reranker failure (enabled=True, applied=False, skipped_reason='runtime_error') must be caught
    struct_payload = _sample_ok_payload()
    struct_payload['result']['insights']['reranker'] = {
        'enabled': True,
        'applied': False,
        'skipped_reason': 'runtime_error',
    }
    struct_q = mod.summarize_query_payload('q1', 'zh_short', struct_payload, query_text='alpha')
    assert struct_q['degraded'] is True

    # 6. Benign insufficient_candidates skip is NOT degradation
    benign_payload = _sample_ok_payload()
    benign_payload['result']['insights']['reranker'] = {
        'enabled': True,
        'applied': False,
        'skipped_reason': 'insufficient_candidates',
    }
    benign_q = mod.summarize_query_payload('q1', 'zh_short', benign_payload, query_text='alpha')
    assert benign_q['degraded'] is False

    # 7. Device mismatch (CUDA vs CPU) must fail strict comparison and flag performance non-comparable
    base_cuda = {'metadata': _sample_meta(vector_device='cuda'), 'queries': [ok_q]}
    cand_cpu = {'metadata': _sample_meta(vector_device='cpu'), 'queries': [ok_q]}
    dev_rep = mod.compare_eval_runs(base_cuda, cand_cpu)
    assert dev_rep['passed'] is False
    assert dev_rep['performance']['comparable'] is False
    assert any(m['reason'] == 'vector_device_mismatch' for m in dev_rep['quality']['mismatches'])


def test_eval_production_root_guard_with_real_resolved_active_data_root(tmp_path: Path, monkeypatch) -> None:
    import pytest
    from omniclip_rag.data_root_bootstrap import ResolvedActiveDataRoot

    mod = _load_eval_module()
    default_prod = tmp_path / 'default_prod'
    active_prod = tmp_path / 'custom_active_prod'
    known_prod = tmp_path / 'legacy_known_prod'
    iso_dir = tmp_path / 'safe_isolated_copy'
    for d in (default_prod, active_prod, known_prod, iso_dir):
        d.mkdir()
    active_sub = active_prod / 'workspaces' / 'sub'
    active_sub.mkdir(parents=True)

    resolved_obj = ResolvedActiveDataRoot(
        path=active_prod,
        source='bootstrap',
        bootstrap_file=tmp_path / 'bootstrap.json',
        known_data_roots=(str(active_prod), str(known_prod)),
        bootstrap_state='ok',
    )
    monkeypatch.setattr(mod, 'default_data_root', lambda: default_prod)
    monkeypatch.setattr(mod, 'resolve_active_data_root', lambda: resolved_obj)

    # All production roots & subdirectories MUST be rejected
    for forbidden in (default_prod, active_prod, active_sub, known_prod):
        with pytest.raises(ValueError):
            mod.assert_isolated_data_root(forbidden)

    # Legal isolated directory is allowed
    mod.assert_isolated_data_root(iso_dir)

    # Fail-closed when active data root resolution raises or is corrupt
    monkeypatch.setattr(mod, 'resolve_active_data_root', lambda: (_ for _ in ()).throw(RuntimeError('boom')))
    with pytest.raises(ValueError):
        mod.assert_isolated_data_root(iso_dir)

    corrupt_obj = ResolvedActiveDataRoot(
        path=active_prod,
        source='bootstrap',
        bootstrap_file=tmp_path / 'bootstrap.json',
        bootstrap_state='corrupt',
    )
    monkeypatch.setattr(mod, 'resolve_active_data_root', lambda: corrupt_obj)
    with pytest.raises(ValueError):
        mod.assert_isolated_data_root(iso_dir)


def test_eval_multi_vault_precheck_rejects_missing_empty_corrupt_and_missing_tables(tmp_path: Path) -> None:
    import pytest
    import sqlite3

    mod = _load_eval_module()
    vault_a = tmp_path / 'va'
    vault_b = tmp_path / 'vb'
    vault_a.mkdir()
    vault_b.mkdir()
    (vault_a / 'a.md').write_text('# A\n- valid note\n', encoding='utf-8')
    data_root = tmp_path / 'iso_precheck'

    # Build valid index for vault A only
    paths_a = ensure_data_paths(str(data_root), str(vault_a))
    cfg = AppConfig(
        vault_path=str(vault_a),
        vault_paths=[str(vault_a), str(vault_b)],
        md_selected_vault_paths=[str(vault_a), str(vault_b)],
        data_root=str(paths_a.global_root),
        vector_backend='disabled',
        reranker_enabled=False,
    )
    svc = OmniClipService(cfg, paths_a)
    svc.rebuild_index()
    svc.close()

    # 1. A valid, B missing -> MUST fail
    with pytest.raises(ValueError, match='vault #2'):
        mod.precheck_isolated_environment(cfg, paths_a, allowed_families=['markdown'])

    # 2. B has 0-byte empty sqlite file -> MUST fail
    paths_b = ensure_data_paths(str(data_root), str(vault_b))
    paths_b.sqlite_file.write_bytes(b'')
    with pytest.raises(ValueError, match='empty'):
        mod.precheck_isolated_environment(cfg, paths_a, allowed_families=['markdown'])

    # 3. B has corrupt sqlite file -> MUST fail
    paths_b.sqlite_file.write_bytes(b'not a valid sqlite database bytes')
    with pytest.raises(ValueError, match='corrupt'):
        mod.precheck_isolated_environment(cfg, paths_a, allowed_families=['markdown'])

    # 4. B has valid sqlite file but missing files/chunks tables -> MUST fail
    paths_b.sqlite_file.unlink()
    conn = sqlite3.connect(str(paths_b.sqlite_file))
    conn.execute('CREATE TABLE dummy (id INTEGER)')
    conn.commit()
    conn.close()
    with pytest.raises(ValueError, match='missing required tables'):
        mod.precheck_isolated_environment(cfg, paths_a, allowed_families=['markdown'])

    # 5. Requesting PDF when extension registry is missing -> MUST fail
    with pytest.raises(ValueError, match=r'extensions_registry\.json is missing'):
        mod.precheck_isolated_environment(cfg, paths_a, allowed_families=['pdf'])


def test_eval_rejects_partial_candidate_hashes_even_when_identical_on_both_sides() -> None:
    mod = _load_eval_module()

    partial_payload = _sample_ok_payload()
    partial_stage = {
        'stage_ms': {'fts': 5, 'like': 2},
        'candidate_funnel': {
            'fts': 10, 'like': 2, 'fused': 10, 'after_threshold': 10,
            'threshold_dropped': 0, 'hydrated': 1, 'final_returned': 1, 'rerank_applied': False,
        },
        # Only 1 of 6 required hashes present
        'candidate_hashes': {'fts_ids_hash': 'aaaa1111aaaa1111'},
        'total_ms': 20,
    }
    partial_payload['result']['insights']['trace_lines'] = [f'QUERY_STAGE {json.dumps(partial_stage)}']
    q_partial = mod.summarize_query_payload('q1', 'zh_short', partial_payload, query_text='alpha')
    run_partial = {'metadata': _sample_meta(), 'queries': [q_partial]}

    # Symmetric missing 5 of 6 hashes MUST FAIL
    rep = mod.compare_eval_runs(run_partial, run_partial)
    assert rep['passed'] is False
    assert any(m['reason'] == 'incomplete_candidate_hashes' for m in rep['quality']['mismatches'])

    # Invalid hash format (not 16 hex chars) MUST FAIL
    bad_fmt_stage = dict(partial_stage)
    bad_fmt_stage['candidate_hashes'] = {k: 'NOT_HEX!' for k in mod.REQUIRED_CANDIDATE_HASH_KEYS}
    partial_payload['result']['insights']['trace_lines'] = [f'QUERY_STAGE {json.dumps(bad_fmt_stage)}']
    q_bad = mod.summarize_query_payload('q1', 'zh_short', partial_payload, query_text='alpha')
    rep_bad = mod.compare_eval_runs({'metadata': _sample_meta(), 'queries': [q_bad]}, {'metadata': _sample_meta(), 'queries': [q_bad]})
    assert rep_bad['passed'] is False
    assert any(m['reason'] == 'invalid_candidate_hash_format' for m in rep_bad['quality']['mismatches'])


def test_eval_path_independent_index_fingerprint_passes_across_copied_dirs_and_fails_on_content_change(
    tmp_path: Path,
) -> None:
    import shutil

    mod = _load_eval_module()
    vault_a = tmp_path / 'vault_a'
    vault_a.mkdir()
    note_a = vault_a / 'note.md'
    note_a.write_text('# Title\n- copy_check_token original content\n', encoding='utf-8')

    copy1_root = tmp_path / 'iso_copy_1'
    paths1 = ensure_data_paths(str(copy1_root), str(vault_a))
    cfg1 = AppConfig(
        vault_path=str(vault_a),
        vault_paths=[str(vault_a)],
        md_selected_vault_paths=[str(vault_a)],
        data_root=str(paths1.global_root),
        vector_backend='disabled',
        reranker_enabled=False,
    )
    save_config(cfg1, paths1)
    svc1 = OmniClipService(cfg1, paths1)
    svc1.rebuild_index()
    svc1.close()

    # Copy exact same index to a different isolated directory
    copy2_root = tmp_path / 'iso_copy_2'
    shutil.copytree(copy1_root, copy2_root)
    paths2 = ensure_data_paths(str(copy2_root), str(vault_a))
    cfg2 = AppConfig(
        vault_path=str(vault_a),
        vault_paths=[str(vault_a)],
        md_selected_vault_paths=[str(vault_a)],
        data_root=str(paths2.global_root),
        vector_backend='disabled',
        reranker_enabled=False,
    )
    save_config(cfg2, paths2)

    qfile = tmp_path / 'q.txt'
    qfile.write_text('copy_check_token\n', encoding='utf-8')
    baseline_path = tmp_path / 'base_copy1.json'

    assert mod.main([
        '--data-root', str(copy1_root),
        '--queries-file', str(qfile),
        '--limit', '5',
        '--threshold', '0',
        '--families', 'markdown',
        '--save-baseline', str(baseline_path),
    ]) == 0

    # Running against copy2 (different physical directory, identical index) MUST PASS
    assert mod.main([
        '--data-root', str(copy2_root),
        '--queries-file', str(qfile),
        '--limit', '5',
        '--threshold', '0',
        '--families', 'markdown',
        '--compare-baseline', str(baseline_path),
    ]) == 0

    # Now modify real note content and rebuild index in copy2 -> fingerprint changes -> MUST FAIL
    note_a.write_text('# Title\n- copy_check_token modified content with extra text\n', encoding='utf-8')
    svc2 = OmniClipService(cfg2, paths2)
    svc2.rebuild_index()
    svc2.close()

    assert mod.main([
        '--data-root', str(copy2_root),
        '--queries-file', str(qfile),
        '--limit', '5',
        '--threshold', '0',
        '--families', 'markdown',
        '--compare-baseline', str(baseline_path),
    ]) == 1


def test_eval_fingerprint_detects_same_length_text_change_and_valid_pdf_registry_passes(tmp_path: Path) -> None:
    import sqlite3
    from omniclip_rag.extensions.models import (
        ExtensionDirectoryState,
        ExtensionSourceDirectory,
        PdfExtensionConfig,
    )
    from omniclip_rag.extensions.registry import ExtensionRegistry, ExtensionRegistryState

    mod = _load_eval_module()
    vault = tmp_path / 'v_samelen'
    vault.mkdir()
    note = vault / 'doc.md'
    note.write_text('# T\n- aaa\n', encoding='utf-8')
    paths = ensure_data_paths(str(tmp_path / 'iso_samelen'), str(vault))
    cfg = AppConfig(
        vault_path=str(vault),
        vault_paths=[str(vault)],
        md_selected_vault_paths=[str(vault)],
        data_root=str(paths.global_root),
        vector_backend='disabled',
        reranker_enabled=False,
    )
    svc = OmniClipService(cfg, paths)
    svc.rebuild_index()
    svc.close()

    fp_before = mod.compute_vault_index_content_fingerprint(paths)
    # Directly mutate rendered_text in SQLite from 'aaa' to same-length 'bbb' without changing files table
    conn = sqlite3.connect(str(paths.sqlite_file))
    conn.execute("UPDATE chunks SET rendered_text = REPLACE(rendered_text, 'aaa', 'bbb')")
    conn.commit()
    conn.close()
    fp_after = mod.compute_vault_index_content_fingerprint(paths)
    assert fp_after != fp_before

    # Valid ExtensionRegistry with enabled PDF source directory passes precheck
    pdf_dir = tmp_path / 'pdfs'
    pdf_dir.mkdir()
    reg = ExtensionRegistry()
    state = ExtensionRegistryState(
        pdf_config=PdfExtensionConfig(
            enabled=True,
            include_in_query=True,
            source_directories=[
                ExtensionSourceDirectory(
                    path=str(pdf_dir),
                    state=ExtensionDirectoryState.ENABLED,
                    selected=True,
                )
            ],
        )
    )
    reg.save(paths, state)
    mod.precheck_isolated_environment(cfg, paths, allowed_families=['pdf'])
