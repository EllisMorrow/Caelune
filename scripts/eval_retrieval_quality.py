from __future__ import annotations

"""Reusable local retrieval quality & equivalence evaluation tool (Task C).

Compares query outputs (hit IDs, sources, order, exact scores, text/preview/
context hashes, per-vault candidate funnels, all 6 intermediate candidate
hashes, path-independent vault index content fingerprints, execution devices,
and structured degradation states) against a saved baseline snapshot, while
strictly separating quality equivalence from performance comparability.

Privacy & safety guarantees:
- Built-in sample queries are synthetic and generic.
- Private query files (--queries-file) are read locally and never written to the repo.
- Refuses to run against any active, default, or known production data root
  (or any subdirectory thereof), and fails closed if production roots cannot
  be reliably resolved.
- Pre-checks EVERY participating vault's SQLite readability/schema, vector
  indexes, extension sources, and local models before running; enforces
  vector_local_files_only=True to prevent accidental downloads.
- Hashes query text, source paths, and vault labels in reports so private data
  is not written in plaintext.
- Validates report completeness on BOTH --save-baseline and --compare-baseline.
- Refuses to overwrite a baseline file that is simultaneously used for comparison.
"""

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from omniclip_rag.config import build_data_paths, default_data_root, load_config
from omniclip_rag.data_root_bootstrap import ResolvedActiveDataRoot, resolve_active_data_root
from omniclip_rag.extensions.models import ExtensionDirectoryState
from omniclip_rag.extensions.registry import ExtensionRegistry
from omniclip_rag.models import SearchHit
from omniclip_rag.query_subprocess import ResidentQueryWorkerManager, config_to_payload
from omniclip_rag.reranker import is_local_reranker_ready
from omniclip_rag.service import OmniClipService
from omniclip_rag.vector_index import is_local_model_ready, lancedb_table_version_token

DEFAULT_SYNTHETIC_QUERIES: tuple[dict[str, str], ...] = (
    {'id': 'zh_short_1', 'category': 'zh_short', 'query': '认知偏差'},
    {'id': 'zh_short_2', 'category': 'zh_short', 'query': '复盘'},
    {'id': 'zh_phrase_1', 'category': 'zh_phrase', 'query': '长期记忆与学习效率'},
    {'id': 'zh_phrase_2', 'category': 'zh_phrase', 'query': '知识管理'},
    {'id': 'zh_long_1', 'category': 'zh_long', 'query': '为什么在复杂决策中人们容易高估直觉而忽略基础概率？'},
    {'id': 'zh_synonym_1', 'category': 'zh_synonym', 'query': '如何建立可持续的个人笔记检索与回顾流程'},
    {'id': 'mixed_1', 'category': 'zh_en_mixed', 'query': 'RAG 检索召回率与 Reranker 重排'},
    {'id': 'mixed_2', 'category': 'zh_en_mixed', 'query': 'SQLite FTS 与 LanceDB 向量索引'},
    {'id': 'exact_num_1', 'category': 'exact_term', 'query': '2026 复盘模板'},
    {'id': 'exact_en_1', 'category': 'exact_term', 'query': 'BGE-M3'},
    {'id': 'low_hit_1', 'category': 'low_hit', 'query': '量子纠缠咖啡机说明书'},
    {'id': 'multi_vault_1', 'category': 'multi_vault', 'query': '逆向思维与长期主义'},
)

DEGRADATION_WARNING_CODES = frozenset({
    'markdown_vector_query_failed',
    'markdown_vector_runtime_unavailable',
    'markdown_vector_index_missing',
    'markdown_cuda_execution_unverified',
    'markdown_vector_system_memory_to_cpu',
    'markdown_vector_cuda_memory_to_cpu',
    'markdown_vector_directml_fallback',
    'markdown_reranker_dml_fallback',
    'markdown_reranker_unavailable',
    'markdown_reranker_resource_guard',
    'markdown_reranker_degraded_to_cpu',
    'vault_sources_unavailable',
    'pdf_query_failed',
    'tika_query_failed',
})

BENIGN_RERANK_SKIP_REASONS = frozenset({'', 'insufficient_candidates', 'disabled'})

REQUIRED_METADATA_KEYS: tuple[str, ...] = (
    'limit',
    'threshold',
    'vector_model',
    'reranker_model',
    'vector_runtime',
    'vector_device',
    'onnx_reranker_precision',
    'allowed_families',
    'vault_index_fingerprints',
)

REQUIRED_QUERY_RECORD_KEYS: tuple[str, ...] = (
    'id',
    'status',
    'query_hash',
    'hit_count',
    'context_hash',
    'hits',
    'vault_stages',
)

REQUIRED_CANDIDATE_FUNNEL_KEYS: tuple[str, ...] = (
    'fts',
    'like',
    'fused',
    'after_threshold',
    'threshold_dropped',
    'hydrated',
    'final_returned',
    'rerank_applied',
)

REQUIRED_CANDIDATE_HASH_KEYS: tuple[str, ...] = (
    'fts_ids_hash',
    'like_ids_hash',
    'vector_ids_hash',
    'fused_ids_hash',
    'rerank_input_order_hash',
    'final_order_hash',
)

_HEX16_RE = re.compile(r'^[0-9a-f]{16}$')


def _sha256_short(text: str) -> str:
    return hashlib.sha256(str(text or '').encode('utf-8')).hexdigest()[:16]


def _is_path_inside(candidate: Path, root: Path) -> bool:
    try:
        cand_res = candidate.resolve(strict=False)
        root_res = root.resolve(strict=False)
        return cand_res == root_res or root_res in cand_res.parents
    except OSError:
        return True  # fail closed on path resolution errors


def _extract_protected_paths(active: object) -> list[Path]:
    paths: list[Path] = []
    if isinstance(active, ResolvedActiveDataRoot):
        if active.bootstrap_state == 'corrupt':
            raise ValueError('Active data root bootstrap state is corrupt; refusing evaluation for safety.')
        paths.append(Path(active.path))
        for item in active.known_data_roots or ():
            if str(item).strip():
                paths.append(Path(item))
        return paths
    if isinstance(active, (Path, str)) and str(active).strip():
        paths.append(Path(active))
        return paths
    raw_path = getattr(active, 'path', None)
    if isinstance(raw_path, (Path, str)) and str(raw_path).strip():
        paths.append(Path(raw_path))
        for item in getattr(active, 'known_data_roots', ()) or ():
            if str(item).strip():
                paths.append(Path(item))
        return paths
    raise ValueError(f'Unable to reliably interpret active data root object: {type(active).__name__}')


def assert_isolated_data_root(data_root: Path) -> None:
    """Refuse to run evaluation against any active, default, or known production data root.

    Fails closed if production roots cannot be reliably resolved.
    """
    protected_roots: list[Path] = []
    try:
        protected_roots.append(Path(default_data_root()))
    except Exception as exc:
        raise ValueError(f'Unable to resolve default production data root safely: {exc}') from exc

    try:
        active = resolve_active_data_root()
    except Exception as exc:
        raise ValueError(f'Unable to resolve active production data root safely: {exc}') from exc

    protected_roots.extend(_extract_protected_paths(active))
    if not protected_roots:
        raise ValueError('No production data roots resolved; refusing evaluation for safety.')

    for protected in protected_roots:
        if _is_path_inside(data_root, protected):
            raise ValueError(
                'Refusing to run evaluation against a production data root (or subdirectory); '
                'please pass an isolated copy via --data-root.'
            )


def _verify_sqlite_index_readable(sqlite_file: Path) -> None:
    if not sqlite_file.exists():
        raise ValueError(f'SQLite index file is missing: {sqlite_file.name}')
    if sqlite_file.stat().st_size <= 0:
        raise ValueError(f'SQLite index file is empty (0 bytes): {sqlite_file.name}')
    conn: sqlite3.Connection | None = None
    try:
        uri = sqlite_file.resolve().as_uri() + '?mode=ro'
        conn = sqlite3.connect(uri, uri=True)
        tables = {
            str(row[0])
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        missing_tables = {'files', 'chunks'} - tables
        if missing_tables:
            raise ValueError(f'SQLite index missing required tables: {sorted(missing_tables)}')
        conn.execute('SELECT COUNT(*) FROM files').fetchone()
        conn.execute('SELECT COUNT(*) FROM chunks').fetchone()
    except sqlite3.DatabaseError as exc:
        raise ValueError(f'SQLite index is corrupt or unreadable: {exc}') from exc
    finally:
        if conn is not None:
            conn.close()


def compute_vault_index_content_fingerprint(v_paths) -> str:
    """Compute a path-independent content fingerprint for one vault's SQLite + LanceDB index.

    Copying the exact same index to another isolated directory produces the
    identical fingerprint; any real content or index update changes it.
    """
    sqlite_file = Path(v_paths.sqlite_file)
    _verify_sqlite_index_readable(sqlite_file)
    hasher = hashlib.sha256()
    conn: sqlite3.Connection | None = None
    try:
        uri = sqlite_file.resolve().as_uri() + '?mode=ro'
        conn = sqlite3.connect(uri, uri=True)
        file_rows = conn.execute(
            'SELECT content_hash, size, kind, title FROM files ORDER BY content_hash, size, kind, title'
        ).fetchall()
        hasher.update(f'files:{len(file_rows)}\n'.encode('utf-8'))
        for row in file_rows:
            hasher.update(f'{row[0]}|{row[1]}|{row[2]}|{row[3]}\n'.encode('utf-8'))
        cur = conn.execute('SELECT chunk_id, rendered_text FROM chunks ORDER BY chunk_id')
        chunk_count = 0
        while True:
            batch = cur.fetchmany(2048)
            if not batch:
                break
            for row in batch:
                chunk_count += 1
                text_str = str(row[1] or '')
                text_digest = hashlib.sha256(text_str.encode('utf-8')).hexdigest()[:16]
                hasher.update(f'{row[0]}|{len(text_str)}|{text_digest}\n'.encode('utf-8'))
        hasher.update(f'chunks:{chunk_count}\n'.encode('utf-8'))
    finally:
        if conn is not None:
            conn.close()

    table_dir = Path(v_paths.state_dir) / 'lancedb' / 'chunks.lance'
    lance_token = lancedb_table_version_token(table_dir)
    hasher.update(f'lancedb:{lance_token!r}\n'.encode('utf-8'))
    return hasher.hexdigest()[:16]


def precheck_isolated_environment(cfg, paths, *, allowed_families: list[str]) -> list[str]:
    """Verify ALL participating vaults, required indexes, extension sources, and local models.

    Returns path-independent vault index content fingerprints in vault order.
    Never triggers automatic downloads.
    """
    vault_fingerprints: list[str] = []
    if 'markdown' in allowed_families:
        vaults = list(getattr(cfg, 'md_selected_vault_paths', ()) or ()) or ([cfg.vault_path] if cfg.vault_path else [])
        if not vaults:
            raise ValueError('No markdown vaults configured in isolated config.')
        vector_enabled = str(getattr(cfg, 'vector_backend', 'disabled') or 'disabled').strip().lower() != 'disabled'
        if vector_enabled and not is_local_model_ready(cfg, paths):
            raise ValueError('Local embedding model is missing in isolated data root (auto-download is forbidden).')
        for idx, vp in enumerate(vaults):
            v_paths = build_data_paths(paths.global_root, vp)
            try:
                _verify_sqlite_index_readable(v_paths.sqlite_file)
            except ValueError as exc:
                raise ValueError(f'Markdown vault #{idx + 1} failed precheck: {exc}') from exc
            if vector_enabled:
                table_dir = v_paths.state_dir / 'lancedb' / 'chunks.lance'
                if not table_dir.exists() or lancedb_table_version_token(table_dir) is None:
                    raise ValueError(f'Markdown vault #{idx + 1} is missing a valid LanceDB vector index.')
            vault_fingerprints.append(compute_vault_index_content_fingerprint(v_paths))

    if any(ext in allowed_families for ext in ('pdf', 'tika')):
        registry = ExtensionRegistry()
        registry_file = registry.file_path(paths)
        if not registry_file.exists():
            raise ValueError('Extension source requested, but extensions_registry.json is missing.')
        try:
            reg_state = registry.load(paths)
        except Exception as exc:
            raise ValueError(f'Extension registry is unreadable: {exc}') from exc
        for ext_family in ('pdf', 'tika'):
            if ext_family not in allowed_families:
                continue
            ext_cfg = reg_state.pdf_config if ext_family == 'pdf' else reg_state.tika_config
            active_dirs = [
                d for d in (ext_cfg.source_directories or ())
                if getattr(d, 'selected', False) or getattr(d, 'state', None) == ExtensionDirectoryState.ENABLED
            ]
            if not ext_cfg.enabled or not active_dirs:
                raise ValueError(
                    f'Extension source "{ext_family}" requested, but no enabled {ext_family} sources exist in extensions_registry.json.'
                )

    if bool(getattr(cfg, 'reranker_enabled', False)):
        if not is_local_reranker_ready(cfg, paths):
            raise ValueError('Local reranker model is missing in isolated data root (auto-download is forbidden).')

    return vault_fingerprints


def load_queries(queries_file: Path | None) -> list[dict[str, str]]:
    if queries_file is None:
        return [dict(item) for item in DEFAULT_SYNTHETIC_QUERIES]
    raw = queries_file.read_text(encoding='utf-8').strip()
    if not raw:
        raise ValueError('Queries file is empty.')
    result: list[dict[str, str]] = []
    if queries_file.suffix.lower() == '.json':
        data = json.loads(raw)
        if not isinstance(data, list):
            raise ValueError('JSON queries file must contain a list of strings or objects.')
        for idx, item in enumerate(data, start=1):
            if isinstance(item, str) and item.strip():
                result.append({'id': f'q_{idx:02d}', 'category': 'custom', 'query': item.strip()})
            elif isinstance(item, dict) and str(item.get('query') or '').strip():
                result.append({
                    'id': str(item.get('id') or f'q_{idx:02d}'),
                    'category': str(item.get('category') or 'custom'),
                    'query': str(item['query']).strip(),
                })
    else:
        lines = [line.strip() for line in raw.splitlines() if line.strip() and not line.strip().startswith('#')]
        result = [{'id': f'q_{idx:02d}', 'category': 'custom', 'query': line} for idx, line in enumerate(lines, start=1)]

    if not result:
        raise ValueError('No valid queries loaded.')
    seen_ids: set[str] = set()
    for item in result:
        qid = item['id']
        if qid in seen_ids:
            raise ValueError(f'Duplicate query id in query set: {qid}')
        seen_ids.add(qid)
    return result


def _compose_eval_context(query_text: str, hits_dicts: list[dict[str, Any]], *, export_mode: str = 'standard', language: str = 'zh-CN') -> str:
    """Reconstruct context pack via production composer without touching the clipboard."""
    hit_objects: list[SearchHit] = []
    for raw in hits_dicts:
        hit_objects.append(
            SearchHit(
                score=float(raw.get('score', 0.0) or 0.0),
                title=str(raw.get('title') or ''),
                anchor=str(raw.get('anchor') or ''),
                source_path=str(raw.get('source_path') or ''),
                rendered_text=str(raw.get('rendered_text') or ''),
                chunk_id=str(raw.get('chunk_id') or ''),
                display_text=str(raw.get('display_text') or ''),
                preview_text=str(raw.get('preview_text') or ''),
                reason=str(raw.get('reason') or ''),
                source_family=str(raw.get('source_family') or 'markdown'),
                source_kind=str(raw.get('source_kind') or 'markdown'),
                source_label=str(raw.get('source_label') or ''),
                page_no=int(raw.get('page_no', 0) or 0),
            )
        )
    return OmniClipService.compose_context_pack_text(
        query_text,
        hit_objects,
        export_mode=export_mode,
        language=language,
    )


def summarize_query_payload(
    query_id: str,
    category: str,
    payload: dict[str, Any],
    *,
    query_text: str = '',
    export_mode: str = 'standard',
    language: str = 'zh-CN',
) -> dict[str, Any]:
    if not isinstance(payload, dict) or 'status' not in payload:
        return {
            'id': query_id,
            'category': category,
            'query_hash': _sha256_short(query_text),
            'status': 'error',
            'error': 'missing_status',
            'degraded': True,
            'degradation_reasons': ['missing_status'],
            'trace_parse_errors': 0,
            'elapsed_ms': 0,
            'hit_count': 0,
            'context_hash': '',
            'hits': [],
            'vault_stages': [],
        }
    status = str(payload.get('status') or '').strip().lower()
    if status != 'ok':
        error_msg = str(payload.get('error_message') or payload.get('error') or f'status={status}')
        return {
            'id': query_id,
            'category': category,
            'query_hash': _sha256_short(query_text),
            'status': 'error',
            'error': error_msg,
            'degraded': True,
            'degradation_reasons': [f'status:{status}'],
            'trace_parse_errors': 0,
            'elapsed_ms': 0,
            'hit_count': 0,
            'context_hash': '',
            'hits': [],
            'vault_stages': [],
        }

    res = payload.get('result') if isinstance(payload.get('result'), dict) else {}
    hits = res.get('hits') if isinstance(res.get('hits'), list) else []
    insights = res.get('insights') if isinstance(res.get('insights'), dict) else {}

    runtime_warnings = [str(w) for w in (insights.get('runtime_warnings') or ())]
    scoped_warnings = [str(item[1]) for item in (insights.get('scoped_warnings') or ()) if isinstance(item, (list, tuple)) and len(item) >= 2]
    all_warnings = sorted(set(runtime_warnings + scoped_warnings))
    degradation_reasons: list[str] = [w for w in all_warnings if w in DEGRADATION_WARNING_CODES]

    reranker_obj = insights.get('reranker')
    if isinstance(reranker_obj, dict):
        if bool(reranker_obj.get('degraded_to_cpu')):
            degradation_reasons.append('reranker_degraded_to_cpu')
        if bool(reranker_obj.get('oom_recovered')):
            degradation_reasons.append('reranker_oom_recovered')
        if str(reranker_obj.get('fallback_reason') or '').strip():
            degradation_reasons.append(f"reranker_fallback:{reranker_obj['fallback_reason']}")
        if str(reranker_obj.get('error_class') or '').strip():
            degradation_reasons.append(f"reranker_error:{reranker_obj['error_class']}")
        if bool(reranker_obj.get('enabled')) and not bool(reranker_obj.get('applied')):
            skip = str(reranker_obj.get('skipped_reason') or '').strip()
            if skip not in BENIGN_RERANK_SKIP_REASONS:
                degradation_reasons.append(f'reranker_skipped:{skip}')

    context_text = str(res.get('context_text') or '')
    if not context_text and hits:
        context_text = _compose_eval_context(query_text, hits, export_mode=export_mode, language=language)

    compact_hits = []
    for hit in hits:
        if not isinstance(hit, dict):
            continue
        compact_hits.append({
            'chunk_id': str(hit.get('chunk_id') or ''),
            'source_family': str(hit.get('source_family') or ''),
            'source_label_hash': _sha256_short(str(hit.get('source_label') or '')),
            'source_path_hash': _sha256_short(str(hit.get('source_path') or '')),
            'score': float(hit.get('score', 0.0) or 0.0),
            'text_hash': _sha256_short(str(hit.get('display_text') or hit.get('rendered_text') or '')),
            'preview_hash': _sha256_short(str(hit.get('preview_text') or '')),
        })

    vault_stages: list[dict[str, Any]] = []
    trace_parse_errors = 0
    for line in insights.get('trace_lines', ()):
        s = str(line)
        if s.startswith('QUERY_FINGERPRINT '):
            try:
                parsed_fp = json.loads(s[len('QUERY_FINGERPRINT '):])
                if not isinstance(parsed_fp, dict):
                    trace_parse_errors += 1
            except Exception:
                trace_parse_errors += 1
        elif s.startswith('QUERY_STAGE '):
            try:
                parsed = json.loads(s[len('QUERY_STAGE '):])
                if not isinstance(parsed, dict):
                    trace_parse_errors += 1
                    continue
                stage_fallback = str(parsed.get('fallback_reason') or '').strip()
                if stage_fallback:
                    degradation_reasons.append(f'stage_fallback:{stage_fallback}')
                if bool(parsed.get('rerank_degraded_to_cpu')):
                    degradation_reasons.append('rerank_degraded_to_cpu')
                if bool(parsed.get('rerank_oom_recovered')):
                    degradation_reasons.append('rerank_oom_recovered')
                if str(parsed.get('rerank_fallback_reason') or '').strip():
                    degradation_reasons.append(f"rerank_fallback:{parsed['rerank_fallback_reason']}")
                if str(parsed.get('rerank_error_class') or '').strip():
                    degradation_reasons.append(f"rerank_error:{parsed['rerank_error_class']}")
                if bool(parsed.get('rerank_enabled')) and not bool(parsed.get('rerank_applied')):
                    skip = str(parsed.get('rerank_skipped_reason') or '').strip()
                    if skip not in BENIGN_RERANK_SKIP_REASONS:
                        degradation_reasons.append(f'rerank_skipped:{skip}')

                vault_stages.append({
                    'stage_ms': parsed.get('stage_ms', {}),
                    'candidate_funnel': parsed.get('candidate_funnel', {}),
                    'candidate_hashes': parsed.get('candidate_hashes', {}),
                    'total_ms': parsed.get('total_ms'),
                    'unaccounted_ms': parsed.get('unaccounted_ms'),
                    'vector_actual_device': str(parsed.get('vector_actual_device') or parsed.get('vector_resolved_device') or ''),
                    'rerank_actual_device': str(parsed.get('rerank_actual_device') or ''),
                    'query_vector_reused': parsed.get('query_vector_reused'),
                    'encoder_release_reason': parsed.get('encoder_release_reason'),
                })
            except Exception:
                trace_parse_errors += 1

    dedup_degradation = sorted(set(degradation_reasons))
    return {
        'id': query_id,
        'category': category,
        'query_hash': _sha256_short(query_text),
        'status': 'ok',
        'error': '',
        'degraded': bool(dedup_degradation),
        'degradation_reasons': dedup_degradation,
        'trace_parse_errors': trace_parse_errors,
        'elapsed_ms': int(insights.get('elapsed_ms', 0) or 0),
        'hit_count': len(compact_hits),
        'context_hash': _sha256_short(context_text),
        'hits': compact_hits,
        'vault_stages': vault_stages,
    }


def _validate_query_record_schema(item: dict[str, Any], side: str, *, require_candidate_hashes: bool) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    qid = str(item.get('id') or '')
    missing = [k for k in REQUIRED_QUERY_RECORD_KEYS if k not in item]
    if missing:
        errors.append({'id': qid, 'side': side, 'reason': 'incomplete_eval_record', 'missing_fields': missing})
        return errors
    if not isinstance(item['hits'], list) or not isinstance(item['vault_stages'], list):
        errors.append({'id': qid, 'side': side, 'reason': 'invalid_record_types'})
        return errors
    if int(item['hit_count']) != len(item['hits']):
        errors.append({'id': qid, 'side': side, 'reason': 'hit_count_inconsistent_with_hits'})
    if int(item.get('trace_parse_errors', 0) or 0) > 0:
        errors.append({'id': qid, 'side': side, 'reason': 'trace_parse_error', 'count': int(item['trace_parse_errors'])})
    if item.get('status') == 'ok':
        if len(item['vault_stages']) == 0:
            errors.append({'id': qid, 'side': side, 'reason': 'missing_vault_stages'})
        for v_idx, stage in enumerate(item['vault_stages']):
            if not isinstance(stage, dict):
                errors.append({'id': qid, 'side': side, 'vault_index': v_idx, 'reason': 'invalid_vault_stage'})
                continue
            funnel = stage.get('candidate_funnel')
            if not isinstance(funnel, dict):
                errors.append({'id': qid, 'side': side, 'vault_index': v_idx, 'reason': 'missing_candidate_funnel'})
            else:
                missing_funnel = [k for k in REQUIRED_CANDIDATE_FUNNEL_KEYS if k not in funnel]
                if missing_funnel:
                    errors.append({
                        'id': qid,
                        'side': side,
                        'vault_index': v_idx,
                        'reason': 'incomplete_candidate_funnel',
                        'missing_fields': missing_funnel,
                    })
            if require_candidate_hashes:
                hashes = stage.get('candidate_hashes')
                if not isinstance(hashes, dict):
                    errors.append({'id': qid, 'side': side, 'vault_index': v_idx, 'reason': 'missing_candidate_hashes'})
                else:
                    missing_hashes = [k for k in REQUIRED_CANDIDATE_HASH_KEYS if k not in hashes]
                    if missing_hashes:
                        errors.append({
                            'id': qid,
                            'side': side,
                            'vault_index': v_idx,
                            'reason': 'incomplete_candidate_hashes',
                            'missing_fields': missing_hashes,
                        })
                    else:
                        bad_hashes = [
                            k for k in REQUIRED_CANDIDATE_HASH_KEYS
                            if not isinstance(hashes.get(k), str) or not _HEX16_RE.fullmatch(hashes[k])
                        ]
                        if bad_hashes:
                            errors.append({
                                'id': qid,
                                'side': side,
                                'vault_index': v_idx,
                                'reason': 'invalid_candidate_hash_format',
                                'invalid_fields': bad_hashes,
                            })
    return errors


def validate_eval_run(run: dict[str, Any], *, side: str = 'run', require_candidate_hashes: bool = True) -> list[dict[str, Any]]:
    """Shared completeness validator enforced on BOTH --save-baseline and --compare-baseline."""
    errors: list[dict[str, Any]] = []
    if not isinstance(run, dict):
        return [{'side': side, 'reason': 'invalid_run_object'}]

    meta = run.get('metadata')
    if not isinstance(meta, dict):
        errors.append({'side': side, 'reason': 'missing_metadata'})
    else:
        missing_meta = [k for k in REQUIRED_METADATA_KEYS if k not in meta]
        if missing_meta:
            errors.append({'side': side, 'reason': 'incomplete_metadata', 'missing_fields': missing_meta})

    raw_list = run.get('queries')
    if not isinstance(raw_list, list) or len(raw_list) == 0:
        errors.append({'side': side, 'reason': 'empty_eval_set'})
        return errors

    expected_vault_count = len(meta.get('vault_index_fingerprints', [])) if isinstance(meta, dict) and isinstance(meta.get('vault_index_fingerprints'), list) else 0
    seen_ids: set[str] = set()
    for item in raw_list:
        if not isinstance(item, dict) or not str(item.get('id') or '').strip():
            errors.append({'side': side, 'reason': 'invalid_query_entry'})
            continue
        qid = str(item['id'])
        if qid in seen_ids:
            errors.append({'id': qid, 'side': side, 'reason': 'duplicate_query_id'})
            continue
        seen_ids.add(qid)
        errors.extend(_validate_query_record_schema(item, side, require_candidate_hashes=require_candidate_hashes))
        if expected_vault_count > 0 and item.get('status') == 'ok' and isinstance(item.get('vault_stages'), list):
            if len(item['vault_stages']) != expected_vault_count:
                errors.append({
                    'id': qid,
                    'side': side,
                    'reason': 'vault_stage_count_does_not_match_metadata',
                    'expected': expected_vault_count,
                    'actual': len(item['vault_stages']),
                })
    return errors


def compare_eval_runs(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    score_tol: float = 0.0,
    allow_degraded: bool = False,
    allow_cross_device: bool = False,
    require_candidate_hashes: bool = True,
) -> dict[str, Any]:
    mismatches: list[dict[str, Any]] = []
    perf_warnings: list[dict[str, Any]] = []

    mismatches.extend(validate_eval_run(baseline, side='baseline', require_candidate_hashes=require_candidate_hashes))
    mismatches.extend(validate_eval_run(candidate, side='candidate', require_candidate_hashes=require_candidate_hashes))

    base_meta = baseline.get('metadata') if isinstance(baseline.get('metadata'), dict) else {}
    cand_meta = candidate.get('metadata') if isinstance(candidate.get('metadata'), dict) else {}
    if base_meta and cand_meta:
        for key in (
            'limit',
            'threshold',
            'vector_model',
            'reranker_model',
            'vector_runtime',
            'onnx_reranker_precision',
            'allowed_families',
        ):
            if base_meta.get(key) != cand_meta.get(key):
                mismatches.append({
                    'reason': 'metadata_mismatch',
                    'field': key,
                    'baseline': base_meta.get(key),
                    'candidate': cand_meta.get(key),
                })
        if base_meta.get('vault_index_fingerprints') != cand_meta.get('vault_index_fingerprints'):
            mismatches.append({
                'reason': 'vault_index_fingerprint_mismatch',
                'baseline': base_meta.get('vault_index_fingerprints'),
                'candidate': cand_meta.get('vault_index_fingerprints'),
            })
        if base_meta.get('vector_device') != cand_meta.get('vector_device'):
            entry = {
                'reason': 'vector_device_mismatch',
                'baseline': base_meta.get('vector_device'),
                'candidate': cand_meta.get('vector_device'),
            }
            perf_warnings.append(entry)
            if not allow_cross_device:
                mismatches.append(entry)

    base_list = baseline.get('queries') if isinstance(baseline.get('queries'), list) else []
    cand_list = candidate.get('queries') if isinstance(candidate.get('queries'), list) else []
    base_map = {str(q['id']): q for q in base_list if isinstance(q, dict) and str(q.get('id') or '').strip()}
    cand_map = {str(q['id']): q for q in cand_list if isinstance(q, dict) and str(q.get('id') or '').strip()}

    for extra_id in sorted(set(cand_map.keys()) - set(base_map.keys())):
        mismatches.append({'id': extra_id, 'reason': 'extra_in_candidate'})

    total_positions = 0
    exact_score_matches = 0
    max_score_diff = 0.0
    base_elapsed_total = 0
    cand_elapsed_total = 0

    for qid, base_q in base_map.items():
        cand_q = cand_map.get(qid)
        if cand_q is None:
            mismatches.append({'id': qid, 'reason': 'missing_in_candidate'})
            continue

        if any(k not in base_q or k not in cand_q for k in REQUIRED_QUERY_RECORD_KEYS):
            continue

        if base_q['query_hash'] != cand_q['query_hash']:
            mismatches.append({'id': qid, 'reason': 'query_text_mismatch'})
            continue

        if base_q['status'] != 'ok' or cand_q['status'] != 'ok':
            mismatches.append({
                'id': qid,
                'reason': 'query_execution_error',
                'baseline_status': base_q.get('status'),
                'candidate_status': cand_q.get('status'),
            })
            continue

        if not allow_degraded and (base_q.get('degraded') or cand_q.get('degraded')):
            mismatches.append({
                'id': qid,
                'reason': 'query_degraded',
                'baseline_reasons': base_q.get('degradation_reasons', []),
                'candidate_reasons': cand_q.get('degradation_reasons', []),
            })

        base_elapsed_total += int(base_q.get('elapsed_ms', 0) or 0)
        cand_elapsed_total += int(cand_q.get('elapsed_ms', 0) or 0)

        if base_q['hit_count'] != cand_q['hit_count']:
            mismatches.append({
                'id': qid,
                'reason': 'hit_count_mismatch',
                'baseline': base_q['hit_count'],
                'candidate': cand_q['hit_count'],
            })
        if base_q['context_hash'] != cand_q['context_hash']:
            mismatches.append({'id': qid, 'reason': 'context_hash_mismatch'})

        base_stages = base_q['vault_stages']
        cand_stages = cand_q['vault_stages']
        if len(base_stages) != len(cand_stages):
            mismatches.append({
                'id': qid,
                'reason': 'vault_stage_count_mismatch',
                'baseline': len(base_stages),
                'candidate': len(cand_stages),
            })
        else:
            for v_idx, (bs, cs) in enumerate(zip(base_stages, cand_stages)):
                if bs.get('candidate_funnel', {}) != cs.get('candidate_funnel', {}):
                    mismatches.append({
                        'id': qid,
                        'vault_index': v_idx,
                        'reason': 'candidate_funnel_mismatch',
                        'baseline': bs.get('candidate_funnel', {}),
                        'candidate': cs.get('candidate_funnel', {}),
                    })
                if bs.get('candidate_hashes', {}) != cs.get('candidate_hashes', {}):
                    mismatches.append({
                        'id': qid,
                        'vault_index': v_idx,
                        'reason': 'candidate_hashes_mismatch',
                        'baseline': bs.get('candidate_hashes', {}),
                        'candidate': cs.get('candidate_hashes', {}),
                    })
                for dev_key in ('vector_actual_device', 'rerank_actual_device'):
                    b_dev = str(bs.get(dev_key) or '')
                    c_dev = str(cs.get(dev_key) or '')
                    if b_dev != c_dev:
                        dev_entry = {
                            'id': qid,
                            'vault_index': v_idx,
                            'reason': f'{dev_key}_mismatch',
                            'baseline': b_dev,
                            'candidate': c_dev,
                        }
                        perf_warnings.append(dev_entry)
                        if not allow_cross_device:
                            mismatches.append(dev_entry)

        for pos, (bh, ch) in enumerate(zip(base_q['hits'], cand_q['hits'])):
            total_positions += 1
            for field in ('chunk_id', 'source_family', 'source_label_hash', 'source_path_hash', 'text_hash', 'preview_hash'):
                if bh.get(field) != ch.get(field):
                    mismatches.append({'id': qid, 'pos': pos, 'reason': f'{field}_mismatch'})
            diff = abs(float(bh['score']) - float(ch['score']))
            if diff > max_score_diff:
                max_score_diff = diff
            if diff <= score_tol:
                exact_score_matches += 1
            else:
                mismatches.append({'id': qid, 'pos': pos, 'reason': 'score_mismatch', 'diff': diff})

    quality_report = {
        'passed': len(mismatches) == 0,
        'queries_compared': len(base_map),
        'total_positions': total_positions,
        'exact_score_matches': exact_score_matches,
        'max_score_diff': max_score_diff,
        'mismatch_count': len(mismatches),
        'mismatches': mismatches[:50],
    }
    performance_report = {
        'comparable': len(perf_warnings) == 0,
        'warnings': perf_warnings[:20],
        'baseline_total_elapsed_ms': base_elapsed_total,
        'candidate_total_elapsed_ms': cand_elapsed_total,
        'delta_ms': cand_elapsed_total - base_elapsed_total,
    }
    return {
        'passed': quality_report['passed'],
        'quality': quality_report,
        'performance': performance_report,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Caelune local retrieval quality & equivalence evaluator.')
    parser.add_argument('--data-root', required=True, help='Path to isolated Caelune data root containing config.json')
    parser.add_argument('--queries-file', default='', help='Optional local JSON or newline-delimited TXT query set')
    parser.add_argument('--limit', type=int, default=35)
    parser.add_argument('--threshold', type=float, default=35.0)
    parser.add_argument('--families', default='markdown,pdf,tika', help='Comma-separated allowed source families')
    parser.add_argument('--save-baseline', default='', help='Write evaluation summary JSON to this path')
    parser.add_argument('--compare-baseline', default='', help='Compare current run against a baseline JSON')
    parser.add_argument('--score-tol', type=float, default=0.0, help='Maximum allowed score difference (default: 0.0)')
    parser.add_argument('--allow-degraded', action='store_true', help='Allow degraded/fallback runs during comparison')
    parser.add_argument('--allow-cross-device', action='store_true', help='Allow quality comparison across different execution devices')
    args = parser.parse_args(argv)

    if args.save_baseline and args.compare_baseline:
        if Path(args.save_baseline).resolve() == Path(args.compare_baseline).resolve():
            print('ERROR: --save-baseline and --compare-baseline must not point to the same file.', file=sys.stderr)
            return 2

    data_root = Path(args.data_root).resolve()
    try:
        assert_isolated_data_root(data_root)
    except ValueError as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 2

    paths = build_data_paths(data_root)
    cfg = load_config(paths)
    if cfg is None:
        print(f'ERROR: config.json not found under {data_root}', file=sys.stderr)
        return 2

    cfg.vector_local_files_only = True
    cfg.query_limit = max(int(args.limit), 1)
    allowed_families = [f.strip().lower() for f in str(args.families).split(',') if f.strip()]
    try:
        vault_fingerprints = precheck_isolated_environment(cfg, paths, allowed_families=allowed_families)
    except ValueError as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 2

    queries = load_queries(Path(args.queries_file) if args.queries_file else None)
    results: list[dict[str, Any]] = []

    prev_eval_env = os.environ.get('OMNICLIP_EVAL_CANDIDATE_HASHES')
    os.environ['OMNICLIP_EVAL_CANDIDATE_HASHES'] = '1'
    manager = ResidentQueryWorkerManager(idle_timeout=None)
    try:
        for item in queries:
            request = {
                'config': config_to_payload(cfg),
                'query_text': item['query'],
                'score_threshold': float(args.threshold),
                'allowed_families': allowed_families,
                'copy_result': False,
                'query_mode': 'hybrid',
                'limit': int(cfg.query_limit),
            }
            payload, err = manager.run_query(request)
            if err or payload is None:
                print(f"ERROR on query {item['id']}: {err}", file=sys.stderr)
                return 1
            summary = summarize_query_payload(
                item['id'],
                item['category'],
                payload,
                query_text=item['query'],
                export_mode=getattr(cfg, 'context_export_mode', 'standard'),
                language=getattr(cfg, 'ui_language', 'zh-CN'),
            )
            if summary['status'] != 'ok':
                print(f"ERROR on query {item['id']}: {summary['error']}", file=sys.stderr)
                return 1
            results.append(summary)
    finally:
        manager.shutdown()
        if prev_eval_env is None:
            os.environ.pop('OMNICLIP_EVAL_CANDIDATE_HASHES', None)
        else:
            os.environ['OMNICLIP_EVAL_CANDIDATE_HASHES'] = prev_eval_env

    run_summary = {
        'metadata': {
            'limit': int(cfg.query_limit),
            'threshold': float(args.threshold),
            'vector_model': str(cfg.vector_model),
            'reranker_model': str(cfg.reranker_model),
            'vector_runtime': str(getattr(cfg, 'vector_runtime', '')),
            'vector_device': str(cfg.vector_device),
            'onnx_reranker_precision': str(getattr(cfg, 'onnx_reranker_precision', '')),
            'allowed_families': allowed_families,
            'vault_index_fingerprints': vault_fingerprints,
        },
        'query_count': len(results),
        'queries': results,
    }

    validation_errors = validate_eval_run(run_summary, side='current', require_candidate_hashes=True)
    if validation_errors:
        print(f'ERROR: Evaluation run failed completeness validation: {json.dumps(validation_errors, ensure_ascii=False)}', file=sys.stderr)
        return 1

    if args.save_baseline:
        out_path = Path(args.save_baseline)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(run_summary, ensure_ascii=False, indent=2), encoding='utf-8')
        print(f'Saved baseline to {out_path} ({len(results)} queries).')

    if args.compare_baseline:
        base_summary = json.loads(Path(args.compare_baseline).read_text(encoding='utf-8'))
        report = compare_eval_runs(
            base_summary,
            run_summary,
            score_tol=float(args.score_tol),
            allow_degraded=bool(args.allow_degraded),
            allow_cross_device=bool(args.allow_cross_device),
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report['passed'] else 1

    print(json.dumps({
        'query_count': len(results),
        'elapsed_ms': [r['elapsed_ms'] for r in results],
        'degraded_count': sum(1 for r in results if r.get('degraded')),
    }, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
