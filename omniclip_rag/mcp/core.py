from __future__ import annotations

import contextlib
import hashlib
import time
import json
import logging
import os
import re
import sqlite3
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from mcp import types
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from .. import __version__
from ..config import build_data_paths, ensure_data_paths, normalize_vault_path
from ..extensions.models import ExtensionIndexState
from ..extensions.registry import ExtensionRegistry
from ..headless.bootstrap import HeadlessContext
from ..models import QueryResult, SearchHit
from ..service import OmniClipService
from ..vector_index import detect_acceleration, inspect_runtime_environment, is_local_model_ready, runtime_dependency_issue


LOGGER = logging.getLogger(__name__)

MCP_SEARCH_TOOL = 'omniclip.search'
MCP_STATUS_TOOL = 'omniclip.status'
MCP_READ_TOOL = 'omniclip.read'
MCP_FIND_TOOL = 'omniclip.find_documents'
MCP_DEFAULT_TOP_K = 5
MCP_MAX_TOP_K = 8
MCP_DEFAULT_SNIPPET_CHARS = 800
MCP_MAX_SNIPPET_CHARS = 1200
MCP_DEFAULT_READ_CHUNKS = 1
MCP_MAX_READ_CHUNKS = 5
MCP_DEFAULT_READ_CHARS = 4000
MCP_MAX_READ_CHARS = 12000
MCP_SELFTEST_QUERY = '我的思维'
GITHUB_PROJECT_URL = 'https://github.com/EllisMorrow/Caelune'
DESKTOP_RELEASES_URL = f'{GITHUB_PROJECT_URL}/releases/latest'
DESKTOP_SETUP_STEPS = (
    f'Download Caelune-v…-WIN-EXE.zip from {DESKTOP_RELEASES_URL}. Extract it, run Caelune.exe, '
    'choose your notes folder, and build the first index in Start.',
    f'Caelune project and setup documentation: {GITHUB_PROJECT_URL}',
    'Already built an index? In the desktop app, open Config → Start and copy the Data directory that contains your Caelune settings and indexes. '
    'Run Caelune-MCP.exe cli status --data-root "C:/path/to/Caelune-data" --json. '
    'For MCP, set CAELUNE_DATA_ROOT in the client environment to that same Caelune data directory, then reconnect.',
)
_READABLE_FAMILIES = frozenset({'markdown', 'pdf', 'tika'})
_VAULT_ID_PATTERN = re.compile(r'^[A-Za-z0-9._-]+$')
_DEGRADED_WARNING_CODES = {
    'markdown_vector_backend_disabled',
    'markdown_vector_runtime_unavailable',
    'markdown_vector_index_missing',
    'markdown_vector_query_failed',
}
_READ_ONLY_ANNOTATIONS = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=False,
)


class OmniClipMcpApplication:
    def __init__(self, context: HeadlessContext) -> None:
        self.context = context
        self.bundle = context.bundle
        self.service = context.service
        self.server = FastMCP(
            'Caelune MCP Server',
            instructions=(
                'Use omniclip.status to inspect configured vaults, readiness, and degradation before deep search. '
                'Use omniclip.search for read-only local knowledge retrieval (default active vault, or explicit vaults list). '
                'Use omniclip.read with a search-returned ref to expand surrounding chunks from an indexed note.'
            ),
            log_level='WARNING',
        )
        # The current FastMCP constructor does not expose the low-level server
        # version. Without setting it here, initialize reports the MCP SDK
        # version instead of the Caelune release version.
        self.server._mcp_server.version = __version__
        self._register_tools()

    def _register_tools(self) -> None:
        @self.server.tool(
            name=MCP_STATUS_TOOL,
            description='Return Caelune query readiness, runtime status, configured vaults, and current snapshot.',
            annotations=_READ_ONLY_ANNOTATIONS,
        )
        def status() -> types.CallToolResult:
            return self.status_result()

        @self.server.tool(
            name=MCP_SEARCH_TOOL,
            description='Search Caelune local knowledge across Markdown, PDF, and Tika-backed sources.',
            annotations=_READ_ONLY_ANNOTATIONS,
        )
        def search(
            query: str,
            allowed_families: list[str] | None = None,
            top_k: int | None = None,
            max_snippet_chars: int | None = None,
            vaults: list[str] | None = None,
            query_mode: str = 'hybrid',
            document_id: str | None = None,
            directory: str | None = None,
        ) -> types.CallToolResult:
            return self.search_result(
                query=query,
                allowed_families=allowed_families,
                top_k=top_k,
                max_snippet_chars=max_snippet_chars,
                vaults=vaults,
                query_mode=query_mode,
                document_id=document_id,
                directory=directory,
            )

        @self.server.tool(
            name=MCP_FIND_TOOL,
            description='Find indexed documents by title, filename, or relative path. Use document_id to scope search.',
            annotations=_READ_ONLY_ANNOTATIONS,
        )
        def find_documents(
            query: str, vaults: list[str] | None = None, allowed_families: list[str] | None = None,
            limit: int = 10,
        ) -> types.CallToolResult:
            payload, failed = self.find_documents_payload(query, vaults, allowed_families, limit)
            return self._result(payload=payload, text=self.format_document_results(payload), is_error=failed)

        @self.server.tool(
            name=MCP_READ_TOOL,
            description='Read a matched passage and adjacent chunks using an opaque ref returned by omniclip.search.',
            annotations=_READ_ONLY_ANNOTATIONS,
        )
        def read(
            ref: str | None = None,
            refs: list[str] | None = None,
            before_chunks: int | None = None,
            after_chunks: int | None = None,
            max_chars: int | None = None,
        ) -> types.CallToolResult:
            return self.read_result(
                ref=ref,
                refs=refs,
                before_chunks=before_chunks,
                after_chunks=after_chunks,
                max_chars=max_chars,
            )

    def run_stdio(self) -> None:
        self._prewarm_stdio_runtime()
        self.server.run(transport='stdio')

    def _prewarm_stdio_runtime(self) -> None:
        # Why: on Windows, importing numpy/torch for the first time after FastMCP's
        # stdio reader thread starts can deadlock inside _multiarray_umath init.
        if os.name != 'nt':
            return
        try:
            runtime_state = inspect_runtime_environment()
            if runtime_state.get('runtime_exists'):
                detect_acceleration(force_refresh=False)
        except Exception as exc:
            LOGGER.warning('MCP stdio runtime prewarm skipped: %s', exc)

    def _active_vault_id(self) -> str:
        active_path = normalize_vault_path(getattr(self.bundle.config, 'vault_path', '') or '')
        if active_path:
            return build_data_paths(self.bundle.paths.global_root, vault_path=active_path).workspace_id
        return str(getattr(self.bundle.paths, 'workspace_id', '') or getattr(self.bundle.paths.root, 'name', '') or 'active')

    def _inspect_secondary_vault(self, vault_path: str, *, is_selected: bool) -> dict[str, Any]:
        vault_paths = build_data_paths(self.bundle.paths.global_root, vault_path=vault_path)
        pending_rebuild = (vault_paths.state_dir / 'rebuild_state.json').exists()
        index_state_file = vault_paths.state_dir / 'index_state.json'
        index_ready = (not pending_rebuild) and index_state_file.exists()
        index_state = 'pending' if pending_rebuild else ('ready' if index_ready else 'missing')
        files_count = 0
        chunks_count = 0
        if vault_paths.sqlite_file.exists():
            try:
                uri = f'{vault_paths.sqlite_file.resolve().as_uri()}?mode=ro'
                with contextlib.closing(sqlite3.connect(uri, uri=True, timeout=2.0)) as conn:
                    conn.execute('PRAGMA query_only=ON;')
                    files_count = int(conn.execute('SELECT COUNT(*) FROM files').fetchone()[0] or 0)
                    chunks_count = int(conn.execute('SELECT COUNT(*) FROM chunks').fetchone()[0] or 0)
            except (sqlite3.Error, OSError, ValueError):
                files_count = 0
                chunks_count = 0
        available_families = ['markdown'] if index_ready else []
        if vault_paths.root.exists():
            try:
                ext_state = ExtensionRegistry().load(vault_paths)
                if ext_state.pdf_config.enabled and ext_state.snapshot.pdf.index_state == ExtensionIndexState.READY:
                    available_families.append('pdf')
                if ext_state.tika_config.enabled and ext_state.snapshot.tika.index_state == ExtensionIndexState.READY:
                    available_families.append('tika')
            except Exception:
                pass
        query_ready = bool(available_families)
        return {
            'vault_id': vault_paths.workspace_id,
            'name': Path(vault_path).name or vault_path,
            'path': vault_path,
            'is_active': False,
            'is_selected': is_selected,
            'index_state': index_state,
            'query_ready': query_ready,
            'available_families': available_families,
            'files': files_count,
            'chunks': chunks_count,
            'pending_rebuild': pending_rebuild,
            'snapshot_id': '',
        }

    def _configured_vaults(self, *, active_status: dict[str, Any] | None = None, active_meta: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        config = self.bundle.config
        active_path = normalize_vault_path(getattr(config, 'vault_path', '') or '')
        selected_set = {
            normalize_vault_path(item)
            for item in (getattr(config, 'md_selected_vault_paths', []) or [])
            if normalize_vault_path(item)
        }
        ordered_paths: list[str] = []
        for candidate in [
            active_path,
            *(getattr(config, 'vault_paths', []) or []),
            *(getattr(config, 'md_selected_vault_paths', []) or []),
        ]:
            normalized = normalize_vault_path(candidate)
            if normalized and normalized not in ordered_paths:
                ordered_paths.append(normalized)

        service_status = active_status if active_status is not None else self.service.status_snapshot()
        index_meta = active_meta if active_meta is not None else self.service._index_trace_metadata()
        active_stats = dict(service_status.get('stats') or {}) if isinstance(service_status.get('stats'), dict) else {}

        if not ordered_paths:
            if bool(service_status.get('query_allowed')) or bool(service_status.get('pending_rebuild')):
                vault_id = str(getattr(self.bundle.paths, 'workspace_id', '') or 'active')
                return [
                    {
                        'vault_id': vault_id,
                        'name': 'default',
                        'path': '',
                        'is_active': True,
                        'is_selected': True,
                        'index_state': str(service_status.get('index_state') or ('ready' if service_status.get('query_allowed') else 'missing')),
                        'query_ready': bool(service_status.get('query_allowed')),
                        'available_families': list(service_status.get('query_available_families') or []),
                        'files': int(active_stats.get('files', 0) or 0),
                        'chunks': int(active_stats.get('chunks', 0) or 0),
                        'pending_rebuild': bool(service_status.get('pending_rebuild')),
                        'snapshot_id': str(index_meta.get('index_generation_id') or service_status.get('snapshot_id') or ''),
                    }
                ]
            return []

        vaults: list[dict[str, Any]] = []
        for vault_path in ordered_paths:
            if vault_path == active_path:
                vaults.append(
                    {
                        'vault_id': build_data_paths(self.bundle.paths.global_root, vault_path=vault_path).workspace_id,
                        'name': Path(vault_path).name or vault_path,
                        'path': vault_path,
                        'is_active': True,
                        'is_selected': (vault_path in selected_set) or not selected_set,
                        'index_state': str(service_status.get('index_state') or ('ready' if service_status.get('query_allowed') else 'missing')),
                        'query_ready': bool(service_status.get('query_allowed')),
                        'available_families': list(service_status.get('query_available_families') or []),
                        'files': int(active_stats.get('files', 0) or 0),
                        'chunks': int(active_stats.get('chunks', 0) or 0),
                        'pending_rebuild': bool(service_status.get('pending_rebuild')),
                        'snapshot_id': str(index_meta.get('index_generation_id') or service_status.get('snapshot_id') or ''),
                    }
                )
            else:
                vaults.append(self._inspect_secondary_vault(vault_path, is_selected=vault_path in selected_set))
        return vaults

    def _open_service_for_vault(self, vault_entry: dict[str, Any]) -> tuple[Any, bool]:
        if vault_entry.get('is_active'):
            return self.service, False
        vault_path = str(vault_entry.get('path') or '').strip()
        vault_paths = ensure_data_paths(self.bundle.paths.global_root, vault_path=vault_path)
        vault_config = replace(self.bundle.config, vault_path=vault_path)
        extra_service = OmniClipService(vault_config, vault_paths)
        return extra_service, True

    def status_payload(self) -> dict[str, Any]:
        service_status = self.service.status_snapshot()
        runtime_state = inspect_runtime_environment()
        acceleration = detect_acceleration(force_refresh=False)
        vector_enabled = str(self.bundle.config.vector_backend or 'disabled').strip().lower() not in {'', 'disabled', 'none', 'off'}
        model_ready = bool(is_local_model_ready(self.bundle.config, self.bundle.paths)) if vector_enabled else False
        from ..onnx_encoder import supported
        from ..vector_index import planned_vector_device
        resolved_device = planned_vector_device(self.bundle.config, self.bundle.paths)
        torch_ready = (runtime_state.get('runtime_complete') and acceleration.get('torch_available')
                       and acceleration.get('sentence_transformers_available'))
        semantic_runtime_ready = bool(
            vector_enabled
            and resolved_device != 'unavailable'
            and (supported(self.bundle.config) or torch_ready)
            and model_ready
            and not runtime_dependency_issue(self.bundle.config)
        )
        query_ready = bool(service_status.get('query_allowed'))
        default_mode = 'hybrid' if query_ready and semantic_runtime_ready else 'lexical_only'
        degraded_default = default_mode != 'hybrid'
        if not query_ready or resolved_device == 'unavailable':
            device = 'unavailable'
        elif semantic_runtime_ready and resolved_device in ('directml', 'unavailable'):
            device = resolved_device
        elif semantic_runtime_ready and acceleration.get('cuda_available') and resolved_device == 'cuda':
            device = 'cuda'
        else:
            device = 'cpu'
        warnings = self._status_warnings(
            service_status=service_status,
            runtime_state=runtime_state,
            semantic_runtime_ready=semantic_runtime_ready,
            degraded_default=degraded_default,
            vector_enabled=vector_enabled,
        )
        index_meta = self.service._index_trace_metadata()
        vaults = self._configured_vaults(active_status=service_status, active_meta=index_meta)
        if not vaults and 'no_vault_configured' not in warnings:
            warnings.insert(0, 'no_vault_configured')
        active_vault_id = next((str(v['vault_id']) for v in vaults if v.get('is_active')), '')
        data_root_str = str(self.bundle.paths.global_root)
        setup_state, guidance, next_steps = self._build_status_guidance(
            query_ready=query_ready,
            degraded_default=degraded_default,
            vaults=vaults,
            data_root=data_root_str,
            vector_enabled=vector_enabled,
            runtime_state=runtime_state,
            acceleration=acceleration,
            model_ready=model_ready,
            runtime_issue=runtime_dependency_issue(self.bundle.config) if vector_enabled else '',
            pending_rebuild=bool(service_status.get('pending_rebuild')),
        )
        return {
            'version': __version__,
            'query_ready': query_ready,
            'setup_state': setup_state,
            'default_mode': default_mode,
            'semantic_runtime_ready': semantic_runtime_ready,
            'degraded_default': degraded_default,
            'device': device,
            'available_families': list(service_status.get('query_available_families') or []),
            'active_vault_id': active_vault_id,
            'vaults': vaults,
            'data_root': data_root_str,
            'runtime_root': str(runtime_state.get('active_runtime_dir') or ''),
            'runtime_preferred_root': str(runtime_state.get('preferred_runtime_dir') or ''),
            'snapshot_id': str(index_meta.get('index_generation_id') or ''),
            'warnings': warnings,
            'guidance': guidance,
            'next_steps': next_steps,
            'last_selfcheck_ok': bool(self._last_selfcheck_payload().get('ok')),
        }

    @staticmethod
    def _vault_display_label(vault: dict[str, Any]) -> str:
        name = str(vault.get('name') or vault.get('vault_id') or 'vault')
        path = str(vault.get('path') or '').strip()
        return f'{name} ({path})' if path else name

    def _semantic_checklist_items(
        self,
        *,
        vector_enabled: bool,
        runtime_state: dict[str, Any],
        acceleration: dict[str, Any],
        model_ready: bool,
        runtime_issue: str,
    ) -> list[str]:
        checks: list[str] = []
        if not vector_enabled:
            checks.append("enable a vector backend such as 'lancedb' in Settings")
        from ..onnx_encoder import supported
        standalone = supported(self.bundle.config)
        if not standalone and not runtime_state.get('runtime_complete'):
            checks.append('install or repair the external semantic Runtime in Caelune.exe')
        if vector_enabled and not standalone and not (acceleration.get('torch_available') and acceleration.get('sentence_transformers_available')):
            checks.append('verify Torch / Sentence-Transformers availability in Runtime Settings')
        if vector_enabled and not model_ready:
            checks.append('download/prepare the local embedding model cache in Caelune.exe')
        if runtime_issue:
            checks.append(f'resolve runtime dependency issue ({runtime_issue})')
        return checks or ['check Semantic Runtime and local embedding model status in Caelune.exe']

    def _build_status_guidance(
        self,
        *,
        query_ready: bool,
        degraded_default: bool,
        vaults: list[dict[str, Any]],
        data_root: str,
        vector_enabled: bool,
        runtime_state: dict[str, Any],
        acceleration: dict[str, Any],
        model_ready: bool,
        runtime_issue: str,
        pending_rebuild: bool,
    ) -> tuple[str, str, list[str]]:
        if not vaults and not query_ready:
            return (
                'no_vault_configured',
                'No knowledge base is configured in the active data directory yet. MCP and CLI are read-only and cannot create or build indexes automatically.',
                [
                    *DESKTOP_SETUP_STEPS,
                    f'Already built an index before? You do not need to rebuild. Current data root is "{data_root}". Point --data-root (CLI/MCP) or OMNICLIP_DATA_ROOT to your existing Caelune data directory and run status again.',
                ],
            )

        building_vaults = [self._vault_display_label(v) for v in vaults if v.get('pending_rebuild')]
        if not query_ready and (pending_rebuild or building_vaults):
            target_label = ', '.join(building_vaults) if building_vaults else 'the active vault'
            return (
                'index_building',
                f'Unfinished index build state exists (rebuild_state.json) for: {target_label}. MCP and CLI cannot confirm whether Caelune.exe is currently running that build.',
                [
                    f'Open Caelune desktop app (Caelune.exe, {DESKTOP_RELEASES_URL}) to check build progress or resume/rebuild the index, then re-check status.',
                    DESKTOP_SETUP_STEPS[-1],
                    f'If your finished index lives in another folder, current data root is "{data_root}" — reconnect with --data-root <existing_data_dir> or OMNICLIP_DATA_ROOT.',
                ],
            )

        if not query_ready:
            missing_vaults = [self._vault_display_label(v) for v in vaults if not v.get('query_ready')]
            target_label = ', '.join(missing_vaults) if missing_vaults else 'configured vault'
            return (
                'index_missing',
                f'Vault(s) configured ({target_label}), but no ready search index exists yet in this data directory. MCP and CLI are read-only and cannot build indexes.',
                [
                    f'To build an index here: open Caelune desktop app Caelune.exe ({DESKTOP_RELEASES_URL}), select the vault above, and finish building its index.',
                    DESKTOP_SETUP_STEPS[-1],
                    f'Already built an index before? Current data root is "{data_root}". Reconnect using --data-root <existing_data_dir> or set OMNICLIP_DATA_ROOT to your existing data directory instead of rebuilding.',
                ],
            )

        if degraded_default:
            if not vector_enabled:
                return (
                    'ready_lexical_only',
                    'Keyword search (lexical_only) is ready now. Semantic hybrid search is turned off in Settings (vector_backend is disabled), not a Runtime fault.',
                    [
                        'Continue querying right now with omniclip.search or Caelune-MCP.exe cli query "<keywords>" --json (then pass hit ref to read).',
                        f'To enable semantic hybrid search later, open Caelune.exe ({DESKTOP_RELEASES_URL}), choose a vector backend such as "lancedb" in Settings, and verify your Runtime/model.',
                    ],
                )
            checks = self._semantic_checklist_items(
                vector_enabled=vector_enabled,
                runtime_state=runtime_state,
                acceleration=acceleration,
                model_ready=model_ready,
                runtime_issue=runtime_issue,
            )
            return (
                'ready_lexical_only',
                'Keyword search (lexical_only) is ready now. Semantic hybrid search is unavailable, so results rely on lexical matching.',
                [
                    'Continue querying right now with omniclip.search or Caelune-MCP.exe cli query "<keywords>" --json (then pass hit ref to read).',
                    f'To enable semantic hybrid search, open Caelune.exe ({DESKTOP_RELEASES_URL}) and check: {"; ".join(checks)}.',
                ],
            )

        return (
            'ready',
            'Hybrid search (semantic + keyword) is ready.',
            [
                'Search notes via omniclip.search or: Caelune-MCP.exe cli query "<keywords>" --json',
                'Expand surrounding chunks from any hit using its ref via omniclip.read or: Caelune-MCP.exe cli read <ref> --json',
            ],
        )

    def status_result(self) -> types.CallToolResult:
        payload = self.status_payload()
        return self._result(
            payload=payload,
            text=self._format_status_text(payload),
        )

    def _resolve_requested_vaults(
        self,
        requested_vaults: list[str] | None,
        configured_vaults: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[str]]:
        if not requested_vaults:
            active_entry = next((entry for entry in configured_vaults if entry.get('is_active')), configured_vaults[0])
            return [active_entry], []
        warnings: list[str] = []
        matched: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for raw_selector in requested_vaults:
            selector = str(raw_selector or '').strip()
            if not selector:
                continue
            lowered = selector.lower()
            if lowered in {'all', '*'}:
                for entry in configured_vaults:
                    vid = str(entry['vault_id'])
                    if vid not in seen_ids:
                        seen_ids.add(vid)
                        matched.append(entry)
                continue
            normalized_selector = normalize_vault_path(selector) if any(sep in selector for sep in ('/', '\\', ':')) else ''
            found: list[dict[str, Any]] = [
                entry
                for entry in configured_vaults
                if (
                    str(entry['vault_id']) == selector
                    or str(entry['name']).lower() == lowered
                    or (normalized_selector and str(entry['path']) == normalized_selector)
                )
            ]
            if not found:
                warnings.append(f'vault_not_found:{selector}')
                continue
            for entry in found:
                vid = str(entry['vault_id'])
                if vid not in seen_ids:
                    seen_ids.add(vid)
                    matched.append(entry)
        return matched, warnings

    @staticmethod
    def _chunk_line_lookup(target_service: Any, hits: list[SearchHit]) -> dict[str, tuple[int, int]]:
        store = getattr(target_service, 'store', None)
        fetch_fn = getattr(store, 'fetch_chunk_lookup', None)
        if not callable(fetch_fn):
            return {}
        chunk_ids = [
            str(hit.chunk_id or '').strip()
            for hit in hits
            if str(hit.chunk_id or '').strip()
            and (str(getattr(hit, 'source_family', '') or 'markdown').strip().lower() or 'markdown') == 'markdown'
        ]
        if not chunk_ids:
            return {}
        try:
            rows = fetch_fn(chunk_ids)
        except Exception:
            return {}
        lines_by_chunk: dict[str, tuple[int, int]] = {}
        for cid, row in rows.items():
            try:
                lines_by_chunk[str(cid)] = (int(row['line_start']), int(row['line_end']))
            except (KeyError, TypeError, ValueError):
                continue
        return lines_by_chunk

    @staticmethod
    def _merge_vault_hits(buckets: list[list[dict[str, Any]]], *, limit: int) -> list[dict[str, Any]]:
        non_empty = [sorted(bucket, key=lambda item: float(item.get('score') or 0.0), reverse=True) for bucket in buckets if bucket]
        if not non_empty:
            return []
        if len(non_empty) == 1:
            merged = non_empty[0][:limit]
        else:
            seeded = sorted((bucket[0] for bucket in non_empty), key=lambda item: float(item.get('score') or 0.0), reverse=True)
            if limit <= len(seeded):
                merged = seeded[:limit]
            else:
                rest = sorted(
                    (item for bucket in non_empty for item in bucket[1:]),
                    key=lambda item: float(item.get('score') or 0.0),
                    reverse=True,
                )
                merged = (seeded + rest)[:limit]
        for rank, item in enumerate(merged, start=1):
            item['rank'] = rank
        return merged

    @staticmethod
    def _relative_selector(value: str) -> str:
        normalized = value.strip().replace('\\', '/').strip()
        path = PurePosixPath(normalized)
        if not normalized or path.is_absolute() or ':' in normalized or '..' in path.parts or not path.parts:
            raise ValueError('Use a relative directory inside the selected vault or extension source.')
        return path.as_posix().casefold()

    def _indexed_documents(self, entry: dict[str, Any], families: set[str], *, include_heading: bool = False):
        paths = build_data_paths(self.bundle.paths.global_root, entry['path'])
        registry = ExtensionRegistry().load(paths)
        for family in sorted(families.intersection(entry.get('available_families', ()))):
            roots = [Path(entry['path'])]
            db = paths.sqlite_file
            if family != 'markdown':
                db = paths.root / 'extensions' / family / 'state' / f'{family}.sqlite3'
                roots.extend(
                    Path(item.path) for item in getattr(registry, f'{family}_config').source_directories
                    if item.path
                )
            if not db.is_file():
                continue
            with contextlib.closing(sqlite3.connect(f'{db.resolve().as_uri()}?mode=ro', uri=True, timeout=2)) as conn:
                query = 'SELECT source_path, title, NULL FROM files'
                if family == 'markdown' and include_heading:
                    query = '''
                        SELECT files.source_path, files.title, (
                            SELECT chunks.anchor FROM chunks
                            WHERE chunks.source_path = files.source_path
                                AND chunks.kind = 'md_section' AND chunks.depth = 0
                                AND chunks.anchor <> '' AND chunks.anchor <> files.title
                            ORDER BY chunks.position LIMIT 1
                        )
                        FROM files
                    '''
                rows = conn.execute(query).fetchall()
            for source_path, title, heading in rows:
                source = Path(source_path)
                relatives = (
                    [source.relative_to(root).as_posix() for root in roots if source.is_relative_to(root)]
                    if source.is_absolute() else [source.as_posix()]
                )
                identity = hashlib.sha256(
                    f"{entry['vault_id']}\0{family}\0{source_path}".encode('utf-8')
                ).hexdigest()
                yield source_path, relatives, {
                    'document_id': identity, 'vault_id': entry['vault_id'],
                    'vault_name': entry['name'], 'source_family': family,
                    'title': heading or title or source.stem, 'filename': source.name,
                    'relative_path': relatives[0] if relatives else '',
                }

    def find_documents_payload(
        self, query: str, vaults: list[str] | None = None,
        allowed_families: list[str] | None = None, limit: int = 10,
    ) -> tuple[dict[str, Any], bool]:
        needle = query.strip().replace('\\', '/').casefold()
        if not needle:
            return {'error_code': 'query_empty', 'message': 'Enter a title, filename, or relative path.'}, True
        status = self.status_payload()
        configured = status.get('vaults') or []
        if not configured:
            return {**status, 'error_code': 'no_vault_configured', 'message': 'No vault configured.'}, True
        entries, warnings = self._resolve_requested_vaults(vaults, configured)
        families = self.service._normalize_query_families(allowed_families)
        matches: list[tuple[int, dict[str, Any]]] = []
        for entry in entries:
            try:
                for _, relatives, metadata in self._indexed_documents(entry, families, include_heading=True):
                    values = [metadata['title'].casefold(), metadata['filename'].casefold(),
                              *(path.casefold() for path in relatives)]
                    if any(needle in value for value in values):
                        matches.append((0 if needle in values else 1, metadata))
            except (sqlite3.Error, OSError) as exc:
                warnings.append(f"document_lookup_failed:{entry['vault_id']}:{exc}")
        matches.sort(key=lambda item: (item[0], item[1]['title'].casefold(), item[1]['document_id']))
        return {'results': [item for _, item in matches[:min(max(limit, 1), 50)]],
                'warnings': warnings}, False

    @staticmethod
    def format_document_results(payload: dict[str, Any]) -> str:
        lines = [payload.get('message') or 'Indexed documents']
        lines.extend(
            f"{row['title']} | {row['vault_name']} | {row['relative_path'] or row['filename']} | {row['document_id']}"
            for row in payload.get('results', [])
        )
        lines.extend(payload.get('warnings', []))
        lines.extend(payload.get('next_steps', []))
        return '\n'.join(lines)

    def _search_scope(
        self, entry: dict[str, Any], families: set[str], document_id: str | None, directory: str | None,
    ) -> dict[str, Any]:
        if document_id is None and directory is None:
            return {}
        selected = {
            path for path, relatives, metadata in self._indexed_documents(entry, families)
            if (document_id is None or metadata['document_id'] == document_id)
            and (directory is None or any(rel.casefold().startswith(directory + '/') for rel in relatives))
        }
        return {'source_paths': selected}

    def search_payload(
        self,
        *,
        query: str,
        allowed_families: list[str] | None = None,
        top_k: int | None = None,
        max_snippet_chars: int | None = None,
        vaults: list[str] | None = None,
        query_mode: str = 'hybrid',
        score_threshold: float | None = None,
        document_id: str | None = None,
        directory: str | None = None,
    ) -> tuple[dict[str, Any], bool]:
        try:
            directory = self._relative_selector(directory) if directory is not None else None
            if document_id is not None and not re.fullmatch(r'[0-9a-f]{64}', document_id):
                raise ValueError('Use a document_id returned by omniclip.find_documents.')
        except ValueError as exc:
            return {'error_code': 'invalid_scope', 'message': str(exc)}, True
        if query_mode not in {'hybrid', 'lexical-only'}:
            return {'error_code': 'invalid_query_mode', 'message': 'Use hybrid or lexical-only.'}, True
        normalized_query = str(query or '').strip()
        if not normalized_query:
            return (
                {
                    'error_code': 'query_empty',
                    'message': 'Query text is required.',
                },
                True,
            )
        normalized_families = self.service._normalize_query_families(allowed_families)
        if not normalized_families:
            return (
                {
                    'error_code': 'query_family_none_selected',
                    'message': 'No supported query families were selected.',
                    'supported_families': ['markdown', 'pdf', 'tika'],
                },
                True,
            )
        status_payload = self.status_payload()
        requested_vaults = [str(item).strip() for item in (vaults or []) if str(item).strip()]
        configured_vaults = list(status_payload.get('vaults') or [])

        limit = min(max(int(top_k or MCP_DEFAULT_TOP_K), 1), MCP_MAX_TOP_K)
        snippet_limit = min(max(int(max_snippet_chars or MCP_DEFAULT_SNIPPET_CHARS), 80), MCP_MAX_SNIPPET_CHARS)

        if not requested_vaults:
            if not status_payload.get('query_ready'):
                return (
                    {
                        'error_code': 'index_not_ready',
                        'message': 'Caelune indexes are not ready yet.',
                        'data_root': status_payload.get('data_root', ''),
                        'setup_state': status_payload.get('setup_state', ''),
                        'guidance': status_payload.get('guidance', ''),
                        'next_steps': list(status_payload.get('next_steps') or []),
                        'status': status_payload,
                    },
                    True,
                )
            active_entry = next((entry for entry in configured_vaults if entry.get('is_active')), {'vault_id': self._active_vault_id(), 'name': 'default'})
            try:
                query_kwargs: dict[str, Any] = {
                    'limit': limit,
                    'allowed_families': sorted(normalized_families),
                    'query_mode': query_mode,
                    'export_result': False,
                }
                if score_threshold is not None:
                    query_kwargs['score_threshold'] = float(score_threshold)
                scope_started = time.perf_counter()
                query_kwargs.update(self._search_scope(active_entry, normalized_families, document_id, directory))
                query_started = time.perf_counter()
                scope_ms = round((query_started - scope_started) * 1000, 2)
                result = self.service.query(normalized_query, **query_kwargs)
                query_ms = round((time.perf_counter() - query_started) * 1000, 2)
            except (RuntimeError, sqlite3.Error, OSError) as exc:
                error_message = str(exc).strip() or exc.__class__.__name__
                error_code = 'index_not_ready' if ('索引还没建立' in error_message or '当前索引未完成' in error_message) else 'query_failed'
                return (
                    {
                        'error_code': error_code,
                        'message': error_message,
                        'data_root': status_payload.get('data_root', ''),
                        'guidance': status_payload.get('guidance', ''),
                        'next_steps': list(status_payload.get('next_steps') or []),
                        'status': status_payload,
                    },
                    True,
                )

            payload = self._build_search_payload(
                query=normalized_query,
                requested_families=sorted(normalized_families),
                limit=limit,
                snippet_limit=snippet_limit,
                result=result,
                status_payload=status_payload,
                vault_entry=active_entry,
                target_service=self.service,
                query_mode=query_mode,
            )
            if payload['searched_vaults']:
                payload['searched_vaults'][0]['timing_ms'] = {
                    'open': 0.0, 'scope': scope_ms, 'query': query_ms,
                    'stages': (result.insights.query_stage or {}).get('stage_ms', {}),
                }
            return payload, False

        matched_vaults, selection_warnings = self._resolve_requested_vaults(requested_vaults, configured_vaults)
        if not matched_vaults:
            data_root_str = str(status_payload.get('data_root') or '')
            if not configured_vaults:
                guidance = status_payload.get('guidance', '')
                next_steps = list(status_payload.get('next_steps') or [])
            else:
                available_names = ', '.join(f"{v['name']} ({v['vault_id']})" for v in configured_vaults)
                guidance = f'None of the requested vaults were found in the active data directory "{data_root_str}". Available vaults: {available_names}.'
                next_steps = [
                    'Run omniclip.status / cli status to list configured vault names and IDs, or retry search without vaults to query the active vault.',
                    f'If the requested vault lives in another Caelune data directory, pass --data-root <existing_data_dir> or set OMNICLIP_DATA_ROOT.',
                ]
            return (
                {
                    'error_code': 'vault_not_found',
                    'message': 'None of the requested vaults were found in configuration.',
                    'data_root': data_root_str,
                    'warnings': selection_warnings,
                    'vaults': configured_vaults,
                    'guidance': guidance,
                    'next_steps': next_steps,
                },
                True,
            )
        ready_vaults = [entry for entry in matched_vaults if entry.get('query_ready')]
        skipped_vaults: list[dict[str, Any]] = [
            {
                'vault_id': str(entry['vault_id']),
                'name': str(entry['name']),
                'path': str(entry.get('path') or ''),
                'reason': 'index_building' if entry.get('pending_rebuild') else 'index_missing',
            }
            for entry in matched_vaults
            if not entry.get('query_ready')
        ]
        for warn in selection_warnings:
            if warn.startswith('vault_not_found:'):
                skipped_vaults.append(
                    {
                        'vault_id': '',
                        'name': warn.split(':', 1)[1],
                        'path': '',
                        'reason': 'vault_not_found',
                    }
                )
        unready_warnings = [f"vault_not_ready:{entry['vault_id']}" for entry in matched_vaults if not entry.get('query_ready')]
        all_warnings = list(dict.fromkeys([*selection_warnings, *unready_warnings]))
        if not ready_vaults:
            unready_labels = ', '.join(self._vault_display_label(entry) for entry in matched_vaults)
            has_building = any(entry.get('pending_rebuild') for entry in matched_vaults)
            data_root_str = str(status_payload.get('data_root') or '')
            if has_building:
                guidance = f'Unfinished index build state exists (rebuild_state.json) for requested vault(s): {unready_labels}. MCP and CLI cannot confirm whether Caelune.exe is currently running the build.'
                next_steps = [
                    f'Open Caelune.exe ({DESKTOP_RELEASES_URL}) to check build progress or resume/rebuild the index, then re-check status.',
                    f'Already built an index elsewhere? Current data root is "{data_root_str}" — point --data-root or OMNICLIP_DATA_ROOT to that data directory.',
                ]
            else:
                guidance = f'Requested vault(s) have no ready index yet in "{data_root_str}": {unready_labels}. MCP and CLI cannot build indexes automatically.'
                next_steps = [
                    f'To build an index here: open Caelune.exe ({DESKTOP_RELEASES_URL}), select the vault(s) above, and build their index.',
                    f'Already built an index before? Current data root is "{data_root_str}" — reconnect with --data-root <existing_data_dir> or OMNICLIP_DATA_ROOT instead of rebuilding.',
                ]
            return (
                {
                    'error_code': 'index_not_ready',
                    'message': 'None of the requested vaults have ready indexes yet.',
                    'data_root': data_root_str,
                    'skipped_vaults': skipped_vaults,
                    'warnings': all_warnings,
                    'guidance': guidance,
                    'next_steps': next_steps,
                    'status': status_payload,
                },
                True,
            )

        per_vault_limit = min(MCP_MAX_TOP_K, max(limit, 3))
        buckets: list[list[dict[str, Any]]] = []
        searched_vaults: list[dict[str, Any]] = []
        unavailable_sources: list[dict[str, Any]] = []
        vault_modes: list[str] = []
        any_vault_degraded = False
        for entry in ready_vaults:
            service_started = time.perf_counter()
            target_service, should_close = self._open_service_for_vault(entry)
            open_ms = round((time.perf_counter() - service_started) * 1000, 2)
            try:
                query_kwargs = {
                    'limit': per_vault_limit,
                    'allowed_families': sorted(normalized_families),
                    'query_mode': query_mode,
                    'export_result': False,
                }
                if score_threshold is not None:
                    query_kwargs['score_threshold'] = float(score_threshold)
                scope_started = time.perf_counter()
                query_kwargs.update(self._search_scope(entry, normalized_families, document_id, directory))
                query_started = time.perf_counter()
                scope_ms = round((query_started - scope_started) * 1000, 2)
                result = target_service.query(normalized_query, **query_kwargs)
                query_ms = round((time.perf_counter() - query_started) * 1000, 2)
                vault_warnings = list(dict.fromkeys(str(item) for item in (result.insights.runtime_warnings or ()) if str(item)))
                query_stage = dict(result.insights.query_stage or {})
                if str(query_stage.get('fallback_reason') or '').strip() == 'markdown_index_not_ready':
                    vault_warnings.append('markdown_index_not_ready')
                vault_degraded = (
                    query_mode != 'lexical-only'
                    and any(item in _DEGRADED_WARNING_CODES or item == 'markdown_index_not_ready' for item in vault_warnings)
                )
                if vault_degraded:
                    any_vault_degraded = True
                vault_effective_mode = 'lexical_only' if (query_mode == 'lexical-only' or vault_degraded) else 'hybrid'
                vault_modes.append(vault_effective_mode)
                ext_issues = query_stage.get('extension_issues')
                if isinstance(ext_issues, dict):
                    for fam, info in ext_issues.items():
                        if isinstance(info, dict):
                            unavailable_sources.append(
                                {
                                    'vault_id': str(entry['vault_id']),
                                    'vault_name': str(entry['name']),
                                    'family': str(info.get('family') or fam),
                                    'reason': str(info.get('reason') or ''),
                                    'detail': str(info.get('detail') or ''),
                                }
                            )
                for item in vault_warnings:
                    if item not in all_warnings:
                        all_warnings.append(item)
                line_lookup = self._chunk_line_lookup(target_service, result.hits[:per_vault_limit])
                buckets.append(
                    [
                        self._format_hit_payload(
                            rank=index + 1,
                            hit=hit,
                            snippet_limit=snippet_limit,
                            vault_id=str(entry['vault_id']),
                            vault_name=str(entry['name']),
                            line_range=line_lookup.get(str(hit.chunk_id or '')),
                        )
                        for index, hit in enumerate(result.hits[:per_vault_limit])
                    ]
                )
                searched_vaults.append(
                    {
                        'vault_id': str(entry['vault_id']),
                        'name': str(entry['name']),
                        'effective_mode': vault_effective_mode,
                        'timing_ms': {
                            'open': open_ms,
                            'scope': scope_ms,
                            'query': query_ms,
                            'stages': query_stage.get('stage_ms', {}),
                        },
                        'snapshot_id': str(entry.get('snapshot_id') or ''),
                    }
                )
            except (RuntimeError, sqlite3.Error, OSError) as exc:
                all_warnings.append(f"vault_query_failed:{entry['vault_id']}:{str(exc).strip() or exc.__class__.__name__}")
            finally:
                if should_close:
                    target_service.close(release_process_resources=False)

        merged_hits = self._merge_vault_hits(buckets, limit=limit)
        unique_modes = set(vault_modes)
        if unique_modes == {'hybrid'}:
            effective_mode = 'hybrid'
            degraded = False
        elif unique_modes == {'hybrid', 'lexical_only'}:
            effective_mode = 'mixed'
            degraded = True
        elif query_mode == 'lexical-only':
            effective_mode = 'lexical_only'
            degraded = False
        else:
            effective_mode = 'lexical_only' if (any_vault_degraded or bool(status_payload.get('degraded_default'))) else 'hybrid'
            degraded = effective_mode == 'lexical_only'

        guidance_parts, next_steps = self._compose_search_guidance(
            effective_mode=effective_mode,
            degraded=degraded,
            query_mode=query_mode,
            skipped_vaults=skipped_vaults,
            unavailable_sources=unavailable_sources,
            status_payload=status_payload,
            searched_vaults=searched_vaults,
        )
        payload: dict[str, Any] = {
            'query': normalized_query,
            'effective_mode': effective_mode,
            'degraded': degraded,
            'warnings': all_warnings,
            'available_families': status_payload['available_families'],
            'requested_families': sorted(normalized_families),
            'searched_vaults': searched_vaults,
            'returned': len(merged_hits),
            'snapshot_id': str(status_payload.get('snapshot_id') or ''),
            'results': merged_hits,
            'next_steps': next_steps,
        }
        if skipped_vaults:
            payload['skipped_vaults'] = skipped_vaults
        if unavailable_sources:
            payload['unavailable_sources'] = unavailable_sources
        if guidance_parts:
            payload['guidance'] = ' '.join(guidance_parts)
        return payload, False

    def search_result(
        self,
        *,
        query: str,
        allowed_families: list[str] | None = None,
        top_k: int | None = None,
        max_snippet_chars: int | None = None,
        vaults: list[str] | None = None,
        query_mode: str = 'hybrid',
        document_id: str | None = None,
        directory: str | None = None,
    ) -> types.CallToolResult:
        payload, is_error = self.search_payload(
            query=query,
            allowed_families=allowed_families,
            top_k=top_k,
            max_snippet_chars=max_snippet_chars,
            vaults=vaults,
            query_mode=query_mode,
            document_id=document_id,
            directory=directory,
        )
        formatter = self._format_search_error_text if is_error else self._format_search_text
        return self._result(payload=payload, text=formatter(payload), is_error=is_error)

    @staticmethod
    def _parse_scoped_ref(ref: str) -> tuple[str, str, str] | None:
        raw_ref = str(ref or '').strip()
        if not raw_ref.startswith('v1:') or '..' in raw_ref or '/' in raw_ref or '\\' in raw_ref:
            return None
        parts = raw_ref.split(':', 3)
        if len(parts) < 3:
            return None
        vault_id = parts[1].strip()
        if not _VAULT_ID_PATTERN.match(vault_id):
            return None
        if len(parts) == 4 and parts[2].strip().lower() in _READABLE_FAMILIES:
            source_family = parts[2].strip().lower()
            chunk_id = parts[3].strip()
        else:
            source_family = 'markdown'
            chunk_id = raw_ref.split(':', 2)[2].strip()
        if not chunk_id or any(ch.isspace() for ch in chunk_id):
            return None
        return vault_id, source_family, chunk_id

    def read_payload(
        self,
        *,
        ref: str | None = None,
        refs: list[str] | None = None,
        include_segments: bool = False,
        before_chunks: int | None = None,
        after_chunks: int | None = None,
        max_chars: int | None = None,
    ) -> tuple[dict[str, Any], bool]:
        if refs is not None:
            if ref is not None or not 1 <= len(refs) <= 8:
                return {'error_code': 'invalid_refs', 'message': 'Supply either ref or 1–8 refs.'}, True
            return self._read_batch(refs, before_chunks, after_chunks, max_chars)
        parsed_ref = self._parse_scoped_ref(ref or '')
        data_root_str = str(self.bundle.paths.global_root)
        if parsed_ref is None:
            return (
                {
                    'error_code': 'invalid_ref',
                    'message': 'Invalid passage ref. Pass a scoped ref returned by omniclip.search.',
                    'data_root': data_root_str,
                    'guidance': 'read only accepts an opaque scoped ref returned by omniclip.search or cli query — raw file paths are not supported.',
                    'next_steps': [
                        'First run omniclip.search (or Caelune-MCP.exe cli query "<keywords>" --json) to find matching hits.',
                        'Then copy the "ref" field from a hit result and pass it to omniclip.read (or Caelune-MCP.exe cli read <ref> --json).',
                    ],
                },
                True,
            )
        vault_id, source_family, chunk_id = parsed_ref
        configured_vaults = self._configured_vaults()
        entry = next((item for item in configured_vaults if str(item['vault_id']) == vault_id), None)
        if entry is None:
            return (
                {
                    'error_code': 'vault_not_found',
                    'message': f'Vault not configured for ref: {vault_id}',
                    'vault_id': vault_id,
                    'data_root': data_root_str,
                    'guidance': f'Vault "{vault_id}" is not configured in the active data root "{data_root_str}".',
                    'next_steps': [
                        'Run omniclip.status / cli status to verify configured vaults and data root (use --data-root or OMNICLIP_DATA_ROOT if your index is in another directory).',
                        'Run omniclip.search / cli query again to obtain a valid ref from the current vaults.',
                        *(DESKTOP_SETUP_STEPS if not configured_vaults else (DESKTOP_SETUP_STEPS[-1],)),
                    ],
                },
                True,
            )
        safe_before = min(max(int(MCP_DEFAULT_READ_CHUNKS if before_chunks is None else before_chunks), 0), MCP_MAX_READ_CHUNKS)
        safe_after = min(max(int(MCP_DEFAULT_READ_CHUNKS if after_chunks is None else after_chunks), 0), MCP_MAX_READ_CHUNKS)
        safe_max_chars = min(max(int(MCP_DEFAULT_READ_CHARS if max_chars is None else max_chars), 200), MCP_MAX_READ_CHARS)

        target_service, should_close = self._open_service_for_vault(entry)
        try:
            read_fn = getattr(target_service, 'read_chunk_context', None)
            if not callable(read_fn):
                return (
                    {
                        'error_code': 'read_unsupported',
                        'message': 'Passage context reader is unavailable on this service instance.',
                    },
                    True,
                )
            context_payload = read_fn(
                chunk_id,
                before_chunks=safe_before,
                after_chunks=safe_after,
                max_chars=safe_max_chars,
                source_family=source_family,
                **({'include_segments': True} if include_segments else {}),
            )
        finally:
            if should_close:
                target_service.close(release_process_resources=False)

        if not context_payload:
            return (
                {
                    'error_code': 'chunk_not_found',
                    'message': f'Passage ref could not be resolved in current index: {ref}',
                    'vault_id': vault_id,
                    'source_family': source_family,
                    'chunk_id': chunk_id,
                    'data_root': data_root_str,
                    'guidance': 'The referenced passage was not found (the note may have been re-indexed or removed, or the wrong data root is active).',
                    'next_steps': [
                        'Re-run omniclip.search (or Caelune-MCP.exe cli query "<keywords>" --json) to fetch a fresh ref.',
                        f'If your notes were indexed in another directory, check Data root "{data_root_str}" via status.',
                    ],
                },
                True,
            )

        source_path = str(context_payload.get('source_path') or '')
        canonical_ref = f'v1:{vault_id}:{source_family}:{chunk_id}'
        return (
            {
                'ref': canonical_ref,
                'vault_id': vault_id,
                'vault_name': str(entry.get('name') or ''),
                'source_family': source_family,
                'source_name': Path(source_path).name if source_path else '',
                **context_payload,
            },
            False,
        )

    def _read_batch(
        self, refs: list[str], before: int | None, after: int | None, max_chars: int | None,
    ) -> tuple[dict[str, Any], bool]:
        budget = min(max(MCP_DEFAULT_READ_CHARS if max_chars is None else max_chars, 200), MCP_MAX_READ_CHARS)
        remaining = budget
        passages: list[dict[str, Any]] = []
        results: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        seen: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        for ref in dict.fromkeys(refs):
            payload, failed = self.read_payload(
                ref=ref, before_chunks=before, after_chunks=after, include_segments=True,
            )
            if failed:
                errors.append({**payload, 'ref': ref})
                continue
            ids = []
            truncated = False
            for segment in payload.pop('segments'):
                key = (payload['vault_id'], payload['source_family'], payload['source_path'], segment['chunk_id'])
                passage = seen.get(key)
                if passage is None:
                    if not remaining:
                        truncated = True
                        continue
                    text = segment['text'][:remaining]
                    remaining -= len(text)
                    passage = {
                        **segment, 'text': text, 'passage_id': len(passages) + 1,
                        'truncated': len(text) < len(segment['text']),
                    }
                    seen[key] = passage
                    passages.append(passage)
                ids.append(passage['passage_id'])
                truncated |= passage['truncated']
            payload.pop('text')
            results.append({**payload, 'ref': ref, 'passage_ids': ids, 'truncated': truncated})
        return {'results': results, 'passages': passages, 'errors': errors,
                'max_chars': budget, 'used_chars': budget - remaining}, not results

    def read_result(
        self,
        *,
        ref: str | None = None,
        refs: list[str] | None = None,
        before_chunks: int | None = None,
        after_chunks: int | None = None,
        max_chars: int | None = None,
    ) -> types.CallToolResult:
        payload, is_error = self.read_payload(
            ref=ref,
            refs=refs,
            before_chunks=before_chunks,
            after_chunks=after_chunks,
            max_chars=max_chars,
        )
        formatter = self._format_read_error_text if is_error else self._format_read_text
        return self._result(payload=payload, text=formatter(payload), is_error=is_error)

    def selfcheck_payload(self, *, query: str = MCP_SELFTEST_QUERY) -> dict[str, Any]:
        status_payload = self.status_payload()
        search_payload, search_error = self.search_payload(
            query=query,
            allowed_families=['markdown', 'pdf', 'tika'],
            top_k=3,
            max_snippet_chars=240,
        )
        ok = bool(status_payload.get('query_ready')) and not search_error
        payload = {
            'ok': ok,
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'status': status_payload,
            'search': search_payload,
            'query': query,
        }
        self._write_last_selfcheck(payload)
        return payload

    def _compose_search_guidance(
        self,
        *,
        effective_mode: str,
        degraded: bool,
        query_mode: str,
        skipped_vaults: list[dict[str, Any]],
        unavailable_sources: list[dict[str, Any]],
        status_payload: dict[str, Any],
        searched_vaults: list[dict[str, Any]] | None = None,
    ) -> tuple[list[str], list[str]]:
        guidance_parts: list[str] = []
        next_steps: list[str] = []
        if skipped_vaults:
            skipped_labels = ', '.join(f"{item['name']} ({item['reason']})" for item in skipped_vaults)
            guidance_parts.append(f'Returned results from ready vaults; skipped unready or unknown vault(s): {skipped_labels}.')
            next_steps.append(f'To include skipped vault(s), open Caelune.exe ({DESKTOP_RELEASES_URL}) to finish indexing or verify vault names with status.')
        if unavailable_sources:
            locked_fams: list[str] = []
            unbuilt_fams: list[str] = []
            disabled_fams: list[str] = []
            failed_fams: list[str] = []
            for item in unavailable_sources:
                fam = str(item.get('family') or '').upper()
                reason = str(item.get('reason') or '')
                vault_prefix = f"{item['vault_name']}:" if item.get('vault_name') else ''
                label = f'{vault_prefix}{fam}'
                if reason == 'database_locked':
                    locked_fams.append(label)
                elif reason == 'index_not_ready':
                    unbuilt_fams.append(label)
                elif reason == 'disabled':
                    disabled_fams.append(label)
                else:
                    failed_fams.append(f"{label} ({item.get('detail') or reason})")
            issue_clauses: list[str] = []
            if locked_fams:
                issue_clauses.append(f"{', '.join(locked_fams)} index was temporarily locked by another writer")
                next_steps.append(f"Retry the query shortly for {', '.join(locked_fams)} once background indexing finishes writing.")
            if unbuilt_fams:
                issue_clauses.append(f"{', '.join(unbuilt_fams)} index is not ready yet")
                next_steps.append(f"Open Caelune.exe ({DESKTOP_RELEASES_URL}) to build the index for {', '.join(unbuilt_fams)}.")
            if disabled_fams:
                issue_clauses.append(f"{', '.join(disabled_fams)} is disabled in Settings")
                next_steps.append(f"Enable {', '.join(disabled_fams)} in Caelune.exe Settings and build its index if you want results from that source.")
            if failed_fams:
                issue_clauses.append(f"{', '.join(failed_fams)} query failed")
                next_steps.append(f"Check Caelune logs or re-verify {', '.join(failed_fams)} in Caelune.exe.")
            if issue_clauses:
                guidance_parts.append('Some requested source families could not be searched (other available results were kept): ' + '; '.join(issue_clauses) + '.')
        if effective_mode == 'mixed' and searched_vaults:
            mode_summary = ', '.join(f"{v['name']}={v['effective_mode']}" for v in searched_vaults)
            guidance_parts.append(f'Multi-vault search used mixed modes ({mode_summary}).')
        elif query_mode == 'lexical-only':
            guidance_parts.append('Keyword-only mode was explicitly selected (`lexical`).')
        elif effective_mode == 'lexical_only' and degraded:
            vector_enabled = str(self.bundle.config.vector_backend or 'disabled').strip().lower() not in {'', 'disabled', 'none', 'off'}
            if not vector_enabled:
                guidance_parts.append('Results used keyword matching (lexical_only) because semantic search is turned off in Settings (vector_backend is disabled).')
            else:
                guidance_parts.append('Results used keyword matching (lexical_only) because semantic hybrid search is currently unavailable.')
            status_steps = list(status_payload.get('next_steps') or [])
            if len(status_steps) >= 2:
                next_steps.append(status_steps[1])
        next_steps.append('Pass any hit ref to omniclip.read / cli read <ref> to read full surrounding context.')
        return guidance_parts, list(dict.fromkeys(next_steps))

    def _build_search_payload(
        self,
        *,
        query: str,
        requested_families: list[str],
        limit: int,
        snippet_limit: int,
        result: QueryResult,
        status_payload: dict[str, Any] | None = None,
        vault_entry: dict[str, Any] | None = None,
        target_service: Any | None = None,
        query_mode: str = 'hybrid',
    ) -> dict[str, Any]:
        warnings = list(dict.fromkeys(str(item) for item in (result.insights.runtime_warnings or ()) if str(item)))
        query_stage = dict(result.insights.query_stage or {})
        if str(query_stage.get('fallback_reason') or '').strip() == 'markdown_index_not_ready':
            warnings.append('markdown_index_not_ready')
        degraded = (
            query_mode != 'lexical-only'
            and any(item in _DEGRADED_WARNING_CODES or item == 'markdown_index_not_ready' for item in warnings)
        )
        active_service = target_service or self.service
        index_meta = active_service._index_trace_metadata()
        resolved_status = status_payload if status_payload is not None else self.status_payload()
        if query_mode == 'lexical-only':
            effective_mode = 'lexical_only'
        else:
            effective_mode = 'lexical_only' if degraded else 'hybrid'
        active_vault_id = str((vault_entry or {}).get('vault_id') or resolved_status.get('active_vault_id') or self._active_vault_id())
        active_vault_name = str((vault_entry or {}).get('name') or 'default')
        unavailable_sources: list[dict[str, Any]] = []
        ext_issues = query_stage.get('extension_issues')
        if isinstance(ext_issues, dict):
            for fam, info in ext_issues.items():
                if isinstance(info, dict):
                    unavailable_sources.append(
                        {
                            'family': str(info.get('family') or fam),
                            'reason': str(info.get('reason') or ''),
                            'detail': str(info.get('detail') or ''),
                        }
                    )
        line_lookup = self._chunk_line_lookup(active_service, result.hits[:limit])
        hits_payload = [
            self._format_hit_payload(
                rank=index + 1,
                hit=hit,
                snippet_limit=snippet_limit,
                vault_id=active_vault_id,
                vault_name=active_vault_name,
                line_range=line_lookup.get(str(hit.chunk_id or '')),
            )
            for index, hit in enumerate(result.hits[:limit])
        ]
        guidance_parts, next_steps = self._compose_search_guidance(
            effective_mode=effective_mode,
            degraded=degraded,
            query_mode=query_mode,
            skipped_vaults=[],
            unavailable_sources=unavailable_sources,
            status_payload=resolved_status,
        )
        payload: dict[str, Any] = {
            'query': query,
            'effective_mode': effective_mode,
            'degraded': degraded,
            'warnings': warnings,
            'available_families': resolved_status['available_families'],
            'requested_families': requested_families,
            'searched_vaults': [
                {
                    'vault_id': active_vault_id,
                    'name': active_vault_name,
                    'effective_mode': effective_mode,
                    'snapshot_id': str(index_meta.get('index_generation_id') or ''),
                }
            ],
            'returned': len(hits_payload),
            'snapshot_id': str(index_meta.get('index_generation_id') or ''),
            'results': hits_payload,
            'next_steps': next_steps,
        }
        if unavailable_sources:
            payload['unavailable_sources'] = unavailable_sources
        if guidance_parts:
            payload['guidance'] = ' '.join(guidance_parts)
        return payload

    @staticmethod
    def _truncate_text(text: str, limit: int) -> str:
        raw = str(text or '').replace('\r\n', '\n').replace('\r', '\n')
        cleaned_lines: list[str] = []
        blank_run = 0
        for line in raw.splitlines():
            trimmed_right = line.rstrip()
            if not trimmed_right:
                blank_run += 1
                if blank_run <= 1 and cleaned_lines:
                    cleaned_lines.append('')
                continue
            blank_run = 0
            cleaned_lines.append(trimmed_right)
        normalized = '\n'.join(cleaned_lines).strip('\n')
        if len(normalized) <= limit:
            return normalized
        return normalized[: max(limit - 1, 1)].rstrip() + '…'

    def _format_hit_payload(
        self,
        *,
        rank: int,
        hit: SearchHit,
        snippet_limit: int,
        vault_id: str = '',
        vault_name: str = '',
        line_range: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        snippet_source = hit.preview_text or hit.display_text or hit.rendered_text
        source_label = self._resolve_source_label(hit)
        chunk_id = str(getattr(hit, 'chunk_id', '') or '').strip()
        resolved_vault_id = str(vault_id or self._active_vault_id()).strip()
        source_family = str(hit.source_family or 'markdown').strip().lower() or 'markdown'
        payload: dict[str, Any] = {
            'rank': rank,
            'source_family': source_family,
            'source_kind': str(hit.source_kind or source_family),
            'source_label': source_label,
            'score': float(hit.score or 0.0),
            'snippet': self._truncate_text(snippet_source, snippet_limit),
            'source_name': Path(hit.source_path).name if str(hit.source_path or '').strip() else '',
            'vault_id': resolved_vault_id,
        }
        if vault_name:
            payload['vault_name'] = vault_name
        if chunk_id and source_family in _READABLE_FAMILIES:
            payload['chunk_id'] = chunk_id
            payload['ref'] = f'v1:{resolved_vault_id}:{source_family}:{chunk_id}'
        elif chunk_id:
            payload['chunk_id'] = chunk_id
        if line_range is not None:
            payload['line_start'] = int(line_range[0])
            payload['line_end'] = int(line_range[1])
        if int(hit.page_no or 0) > 0:
            payload['page_no'] = int(hit.page_no)
        section_heading = str(hit.anchor or '').strip()
        if section_heading:
            payload['section_heading'] = section_heading
        return payload

    def _resolve_source_label(self, hit: SearchHit) -> str:
        explicit = str(getattr(hit, 'source_label', '') or '').strip()
        if explicit:
            return explicit
        family = str(getattr(hit, 'source_family', '') or 'markdown').strip().lower() or 'markdown'
        source_name = Path(str(getattr(hit, 'source_path', '') or '')).name or str(getattr(hit, 'title', '') or '').strip() or family.upper()
        if family == 'pdf':
            page_no = int(getattr(hit, 'page_no', 0) or 0)
            page_label = f'第 {page_no} 页' if page_no > 0 else (str(getattr(hit, 'anchor', '') or '').strip() or 'PDF')
            return f'PDF · {source_name} · {page_label}'
        if family == 'tika':
            source_kind = str(getattr(hit, 'source_kind', '') or 'tika').strip().lower() or 'tika'
            format_label = source_kind.upper() if source_kind else 'Tika'
            return f'{format_label}(Tika) · {source_name}'
        title = str(getattr(hit, 'title', '') or '').strip()
        label_name = title or source_name or 'Markdown'
        return f'Markdown · {label_name}'

    @staticmethod
    def _append_guidance_lines(lines: list[str], payload: dict[str, Any]) -> None:
        guidance = str(payload.get('guidance') or '').strip()
        next_steps = [str(item).strip() for item in (payload.get('next_steps') or []) if str(item).strip()]
        if guidance:
            lines.append(f'Guidance: {guidance}')
        if next_steps:
            lines.append('Next steps:')
            for index, step in enumerate(next_steps, start=1):
                lines.append(f'  {index}. {step}')

    def _format_status_text(self, payload: dict[str, Any]) -> str:
        warnings = payload.get('warnings') or []
        warning_line = f"Warnings: {', '.join(warnings)}" if warnings else 'Warnings: none'
        lines = [
            'Caelune MCP status',
            f"Version: {payload.get('version')}",
            f"Setup state: {payload.get('setup_state') or ('ready' if payload.get('query_ready') else 'index_missing')}",
            f"Query ready: {payload.get('query_ready')}",
            f"Default mode: {payload.get('default_mode')}",
            f"Semantic runtime ready: {payload.get('semantic_runtime_ready')}",
            f"Device: {payload.get('device')}",
            f"Available families: {', '.join(payload.get('available_families') or []) or 'none'}",
            f"Data root: {payload.get('data_root') or 'none'}",
            f"Active vault: {payload.get('active_vault_id') or 'none'}",
            f"Snapshot: {payload.get('snapshot_id') or 'none'}",
            warning_line,
        ]
        vaults = payload.get('vaults') or []
        if vaults:
            lines.append(f'Vaults ({len(vaults)}):')
            for vault in vaults:
                marker = '* ' if vault.get('is_active') else '  '
                path_part = f" path={vault.get('path')}" if vault.get('path') else ''
                lines.append(
                    f"  {marker}{vault.get('name')} ({vault.get('vault_id')}) "
                    f"state={vault.get('index_state')} files={vault.get('files')} chunks={vault.get('chunks')}{path_part}"
                )
        else:
            lines.append('Vaults (0): none configured')
        self._append_guidance_lines(lines, payload)
        return '\n'.join(lines)

    def _format_search_text(self, payload: dict[str, Any]) -> str:
        lines = [
            f"Caelune search returned {payload.get('returned', 0)} result(s).",
            f"Effective mode: {payload.get('effective_mode')}.",
        ]
        warnings = payload.get('warnings') or []
        if warnings:
            lines.append(f"Warnings: {', '.join(warnings)}")
        skipped = payload.get('skipped_vaults') or []
        if skipped:
            lines.append(
                'Skipped vaults: '
                + ', '.join(f"{item.get('name')} ({item.get('reason')})" for item in skipped)
            )
        unavailable = payload.get('unavailable_sources') or []
        if unavailable:
            lines.append(
                'Unavailable sources: '
                + ', '.join(
                    f"{(item.get('vault_name') + ':') if item.get('vault_name') else ''}{item.get('family')} ({item.get('reason')})"
                    for item in unavailable
                )
            )
        for item in payload.get('results', []):
            ref_part = f" ref={item.get('ref')}" if item.get('ref') else ''
            vault_part = f" ({item.get('vault_name')})" if item.get('vault_name') else ''
            lines.append(f"{item.get('rank')}. [{item.get('source_label')}]{vault_part} score {float(item.get('score') or 0.0):.3f}{ref_part}")
            lines.append(f"   Snippet:\n{item.get('snippet')}")
        self._append_guidance_lines(lines, payload)
        return '\n'.join(lines)

    def _format_search_error_text(self, payload: dict[str, Any]) -> str:
        lines = [
            'Caelune search failed.',
            f"Error: {payload.get('error_code')}",
            f"Message: {payload.get('message')}",
        ]
        data_root = str(payload.get('data_root') or '').strip()
        status = payload.get('status')
        if not data_root and isinstance(status, dict):
            data_root = str(status.get('data_root') or '').strip()
        if data_root:
            lines.append(f"Data root: {data_root}")
        if isinstance(status, dict):
            families = ', '.join(status.get('available_families') or []) or 'none'
            lines.append(f"Available families: {families}")
            lines.append(f"Default mode: {status.get('default_mode')}")
        self._append_guidance_lines(lines, payload)
        return '\n'.join(lines)

    def _format_read_text(self, payload: dict[str, Any]) -> str:
        if 'results' in payload:
            lines = [
                f"{row['ref']} → passages {row['passage_ids']}" + (' (truncated)' if row['truncated'] else '')
                for row in payload['results']
            ]
            lines.extend(f"[{row['passage_id']}] {row['text']}" for row in payload['passages'])
            lines.extend(f"{row['ref']}: {row['message']}" for row in payload['errors'])
            return '\n'.join(lines)
        header = (
            f"Passage {payload.get('ref')} | vault={payload.get('vault_name') or payload.get('vault_id')} "
            f"| path={payload.get('source_path')} | lines={payload.get('window_line_start')}-{payload.get('window_line_end')}"
        )
        lines = [header]
        if payload.get('anchor'):
            lines.append(f"Section: {payload.get('anchor')}")
        if payload.get('truncated'):
            lines.append(f"Truncated: true ({payload.get('total_chars')} chars total)")
        lines.append('')
        lines.append(str(payload.get('text') or ''))
        return '\n'.join(lines)

    def _format_read_error_text(self, payload: dict[str, Any]) -> str:
        if 'results' in payload:
            return self._format_read_text(payload)
        lines = [
            'Caelune read failed.',
            f"Error: {payload.get('error_code')}",
            f"Message: {payload.get('message')}",
        ]
        if payload.get('data_root'):
            lines.append(f"Data root: {payload.get('data_root')}")
        self._append_guidance_lines(lines, payload)
        return '\n'.join(lines)

    def _status_warnings(
        self,
        *,
        service_status: dict[str, Any],
        runtime_state: dict[str, Any],
        semantic_runtime_ready: bool,
        degraded_default: bool,
        vector_enabled: bool = True,
    ) -> list[str]:
        warnings: list[str] = []
        if service_status.get('pending_rebuild'):
            warnings.append('index_pending_rebuild')
        if not service_status.get('query_allowed'):
            warnings.append('index_not_ready')
        if not vector_enabled:
            warnings.append('vector_backend_disabled')
        elif degraded_default:
            warnings.append('semantic_runtime_unavailable')
            missing_items = [str(item) for item in (runtime_state.get('runtime_missing_items') or []) if str(item)]
            if missing_items:
                warnings.append('runtime_missing:' + ','.join(missing_items[:6]))
        return warnings

    def _last_selfcheck_path(self) -> Path:
        return self.bundle.paths.shared_root / 'mcp_selfcheck.json'

    def _last_selfcheck_payload(self) -> dict[str, Any]:
        path = self._last_selfcheck_path()
        if not path.exists():
            return {}
        try:
            payload = json.loads(path.read_text(encoding='utf-8'))
        except Exception:
            return {}
        return payload if isinstance(payload, dict) else {}

    def _write_last_selfcheck(self, payload: dict[str, Any]) -> None:
        path = self._last_selfcheck_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding='utf-8')

    @staticmethod
    def _result(*, payload: dict[str, Any], text: str, is_error: bool = False) -> types.CallToolResult:
        return types.CallToolResult(
            content=[types.TextContent(type='text', text=text)],
            structuredContent=payload,
            isError=is_error,
        )
