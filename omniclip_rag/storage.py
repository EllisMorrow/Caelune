from __future__ import annotations

import hashlib
import os
import json
import re
import sqlite3
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

from .models import ParsedFile, SpaceEstimate
from .text_search import build_fts_queries, prepare_fts_text

FTS_INDEX_VERSION = "2"
QUERY_TOKEN_RE = re.compile(r"[\w\u4e00-\u9fff-]+", re.UNICODE)


class MetadataStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.db_path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=WAL;")
        self.connection.execute("PRAGMA busy_timeout=5000;")
        self.connection.execute("PRAGMA foreign_keys=ON;")
        self._variable_limit = self._resolve_variable_limit()
        self._initialize_schema()

    def close(self) -> None:
        self.connection.close()

    def _initialize_schema(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS files (
                source_path TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                title TEXT NOT NULL,
                page_properties_json TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                mtime REAL NOT NULL,
                size INTEGER NOT NULL,
                indexed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                source_path TEXT NOT NULL,
                kind TEXT NOT NULL,
                block_id TEXT,
                parent_chunk_id TEXT,
                title TEXT NOT NULL,
                anchor TEXT NOT NULL,
                raw_text TEXT NOT NULL,
                rendered_text TEXT NOT NULL DEFAULT '',
                properties_json TEXT NOT NULL,
                position INTEGER NOT NULL,
                depth INTEGER NOT NULL DEFAULT 0,
                line_start INTEGER NOT NULL,
                line_end INTEGER NOT NULL,
                FOREIGN KEY(source_path) REFERENCES files(source_path) ON DELETE CASCADE
            );

            CREATE UNIQUE INDEX IF NOT EXISTS chunks_block_id_idx
            ON chunks(block_id)
            WHERE block_id IS NOT NULL;

            CREATE INDEX IF NOT EXISTS chunks_source_path_idx
            ON chunks(source_path);

            CREATE TABLE IF NOT EXISTS refs (
                source_chunk_id TEXT NOT NULL,
                target_block_id TEXT NOT NULL,
                ref_type TEXT NOT NULL,
                PRIMARY KEY (source_chunk_id, target_block_id, ref_type),
                FOREIGN KEY(source_chunk_id) REFERENCES chunks(chunk_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS refs_target_idx
            ON refs(target_block_id);

            CREATE TABLE IF NOT EXISTS preflight_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_at TEXT NOT NULL,
                vault_path TEXT NOT NULL,
                vector_backend TEXT NOT NULL,
                vector_model TEXT NOT NULL,
                vault_file_count INTEGER NOT NULL,
                vault_total_bytes INTEGER NOT NULL,
                parsed_chunk_count INTEGER NOT NULL,
                ref_count INTEGER NOT NULL,
                logseq_file_count INTEGER NOT NULL,
                markdown_file_count INTEGER NOT NULL,
                estimated_sqlite_bytes INTEGER NOT NULL,
                estimated_fts_bytes INTEGER NOT NULL,
                estimated_vector_bytes INTEGER NOT NULL,
                estimated_model_bytes INTEGER NOT NULL,
                estimated_peak_temp_bytes INTEGER NOT NULL,
                safety_margin_bytes INTEGER NOT NULL,
                current_state_bytes INTEGER NOT NULL,
                current_model_cache_bytes INTEGER NOT NULL,
                required_free_bytes INTEGER NOT NULL,
                available_free_bytes INTEGER NOT NULL,
                can_proceed INTEGER NOT NULL,
                risk_level TEXT NOT NULL,
                notes_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
            USING fts5(
                chunk_id UNINDEXED,
                title,
                anchor,
                rendered_text,
                tokenize = 'unicode61'
            );

            CREATE TABLE IF NOT EXISTS store_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TRIGGER IF NOT EXISTS chunks_fts_dirty_after_update
            AFTER UPDATE OF rendered_text ON chunks
            BEGIN
                INSERT OR REPLACE INTO store_meta (key, value) VALUES ('fts_dirty', '1');
            END;

            CREATE TRIGGER IF NOT EXISTS chunks_fts_dirty_after_insert
            AFTER INSERT ON chunks
            WHEN NEW.rendered_text <> ''
            BEGIN
                INSERT OR REPLACE INTO store_meta (key, value) VALUES ('fts_dirty', '1');
            END;
            """
        )
        self.connection.commit()
        self._migrate_schema()

    def _migrate_schema(self) -> None:
        columns = {
            row[1] for row in self.connection.execute("PRAGMA table_info(chunks)").fetchall()
        }
        if 'parent_chunk_id' not in columns:
            self.connection.execute("ALTER TABLE chunks ADD COLUMN parent_chunk_id TEXT")
        if 'depth' not in columns:
            self.connection.execute("ALTER TABLE chunks ADD COLUMN depth INTEGER NOT NULL DEFAULT 0")
        self.connection.commit()
        self._ensure_fts_index_version()

    def _ensure_fts_index_version(self) -> None:
        meta_rows = {
            row["key"]: str(row["value"])
            for row in self.connection.execute(
                "SELECT key, value FROM store_meta WHERE key IN ('fts_index_version', 'fts_dirty')"
            ).fetchall()
        }
        if meta_rows.get("fts_index_version") == FTS_INDEX_VERSION and meta_rows.get("fts_dirty", "0") != "1":
            return
        with self.connection:
            self._rebuild_fts_from_chunks_tx()

    def _rebuild_fts_from_chunks_tx(self) -> None:
        self.connection.execute("DELETE FROM chunks_fts")
        cursor = self.connection.execute(
            """
            SELECT chunk_id, title, anchor, rendered_text
            FROM chunks
            WHERE rendered_text <> ''
            """
        )
        batch: list[tuple[str, str, str, str]] = []
        for row in cursor:
            batch.append(
                (
                    row["chunk_id"],
                    prepare_fts_text(row["title"]),
                    prepare_fts_text(row["anchor"]),
                    prepare_fts_text(row["rendered_text"]),
                )
            )
            if len(batch) >= 500:
                self.connection.executemany(
                    """
                    INSERT INTO chunks_fts (chunk_id, title, anchor, rendered_text)
                    VALUES (?, ?, ?, ?)
                    """,
                    batch,
                )
                batch.clear()
        if batch:
            self.connection.executemany(
                """
                INSERT INTO chunks_fts (chunk_id, title, anchor, rendered_text)
                VALUES (?, ?, ?, ?)
                """,
                batch,
            )
        self.connection.execute(
            """
            INSERT INTO store_meta (key, value)
            VALUES ('fts_index_version', ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (FTS_INDEX_VERSION,),
        )
        self.connection.execute(
            "INSERT OR REPLACE INTO store_meta (key, value) VALUES ('fts_dirty', '0')"
        )

    def reset_all(self) -> None:
        self.connection.executescript(
            """
            DELETE FROM refs;
            DELETE FROM chunks_fts;
            DELETE FROM chunks;
            DELETE FROM files;
            INSERT OR REPLACE INTO store_meta (key, value) VALUES ('fts_dirty', '0');
            """
        )
        self.connection.commit()

    def record_preflight(self, report: SpaceEstimate, vault_path: str) -> None:
        payload = asdict(report)
        notes = payload.pop("notes")
        payload.pop("headroom_bytes", None)
        payload.pop("estimated_index_bytes", None)
        self.connection.execute(
            """
            INSERT INTO preflight_runs (
                run_at, vault_path, vector_backend, vector_model,
                vault_file_count, vault_total_bytes, parsed_chunk_count, ref_count,
                logseq_file_count, markdown_file_count,
                estimated_sqlite_bytes, estimated_fts_bytes, estimated_vector_bytes,
                estimated_model_bytes, estimated_peak_temp_bytes, safety_margin_bytes,
                current_state_bytes, current_model_cache_bytes,
                required_free_bytes, available_free_bytes,
                can_proceed, risk_level, notes_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                payload["run_at"],
                vault_path,
                payload["vector_backend"],
                payload["vector_model"],
                payload["vault_file_count"],
                payload["vault_total_bytes"],
                payload["parsed_chunk_count"],
                payload["ref_count"],
                payload["logseq_file_count"],
                payload["markdown_file_count"],
                payload["estimated_sqlite_bytes"],
                payload["estimated_fts_bytes"],
                payload["estimated_vector_bytes"],
                payload["estimated_model_bytes"],
                payload["estimated_peak_temp_bytes"],
                payload["safety_margin_bytes"],
                payload["current_state_bytes"],
                payload["current_model_cache_bytes"],
                payload["required_free_bytes"],
                payload["available_free_bytes"],
                1 if payload["can_proceed"] else 0,
                payload["risk_level"],
                json.dumps(notes, ensure_ascii=False),
            ),
        )
        self.connection.commit()

    def fetch_latest_preflight(self) -> sqlite3.Row | None:
        return self.connection.execute(
            """
            SELECT *
            FROM preflight_runs
            ORDER BY id DESC
            LIMIT 1
            """
        ).fetchone()

    def replace_file(self, parsed_file: ParsedFile) -> list[str]:
        duplicate_block_ids = self._demote_duplicate_block_ids(parsed_file)
        with self.connection:
            self._delete_files_tx([parsed_file.relative_path])
            self.connection.execute(
                """
                INSERT INTO files (
                    source_path, kind, title, page_properties_json,
                    content_hash, mtime, size
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    parsed_file.relative_path,
                    parsed_file.kind,
                    parsed_file.title,
                    json.dumps(parsed_file.page_properties, ensure_ascii=False),
                    parsed_file.content_hash,
                    parsed_file.mtime,
                    parsed_file.size,
                ),
            )
            for chunk in parsed_file.chunks:
                self.connection.execute(
                    """
                    INSERT INTO chunks (
                        chunk_id, source_path, kind, block_id, parent_chunk_id, title, anchor,
                        raw_text, rendered_text, properties_json,
                        position, depth, line_start, line_end
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, '', ?, ?, ?, ?, ?)
                    """,
                    (
                        chunk.chunk_id,
                        chunk.source_path,
                        chunk.kind,
                        chunk.block_id,
                        chunk.parent_chunk_id,
                        chunk.title,
                        chunk.anchor,
                        chunk.raw_text,
                        json.dumps(chunk.properties, ensure_ascii=False),
                        chunk.position,
                        chunk.depth,
                        chunk.line_start,
                        chunk.line_end,
                    ),
                )
                for ref_type, target in chunk.refs:
                    self.connection.execute(
                        """
                        INSERT OR IGNORE INTO refs (source_chunk_id, target_block_id, ref_type)
                        VALUES (?, ?, ?)
                        """,
                        (chunk.chunk_id, target, ref_type),
                    )
        return duplicate_block_ids

    def delete_files(self, relative_paths: Iterable[str]) -> None:
        paths = [item for item in relative_paths if item]
        if not paths:
            return
        with self.connection:
            self._delete_files_tx(paths)

    def _delete_files_tx(self, paths: list[str]) -> None:
        if not paths:
            return
        for batch in self._batched_values(paths):
            placeholders = ",".join("?" for _ in batch)
            self.connection.execute(
                f"DELETE FROM chunks_fts WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE source_path IN ({placeholders}))",
                batch,
            )
            self.connection.execute(
                f"DELETE FROM files WHERE source_path IN ({placeholders})",
                batch,
            )

    def get_block_ids_for_paths(self, relative_paths: Iterable[str]) -> set[str]:
        paths = [item for item in relative_paths if item]
        if not paths:
            return set()
        block_ids: set[str] = set()
        for batch in self._batched_values(paths):
            placeholders = ",".join("?" for _ in batch)
            rows = self.connection.execute(
                f"""
                SELECT block_id
                FROM chunks
                WHERE source_path IN ({placeholders}) AND block_id IS NOT NULL
                """,
                batch,
            ).fetchall()
            block_ids.update(row["block_id"] for row in rows if row["block_id"])
        return block_ids

    def get_chunk_ids_for_paths(self, relative_paths: Iterable[str]) -> list[str]:
        paths = [item for item in relative_paths if item]
        if not paths:
            return []
        chunk_ids: list[str] = []
        for batch in self._batched_values(paths):
            placeholders = ",".join("?" for _ in batch)
            rows = self.connection.execute(
                f"SELECT chunk_id FROM chunks WHERE source_path IN ({placeholders})",
                batch,
            ).fetchall()
            chunk_ids.extend(row["chunk_id"] for row in rows)
        return chunk_ids

    def get_transitive_dependent_paths(self, block_ids: set[str]) -> set[str]:
        frontier = set(block_ids)
        seen_ids = set(block_ids)
        paths: set[str] = set()
        while frontier:
            rows: list[sqlite3.Row] = []
            for batch in self._batched_values(sorted(frontier)):
                placeholders = ",".join("?" for _ in batch)
                rows.extend(
                    self.connection.execute(
                        f"""
                        SELECT DISTINCT chunks.block_id, chunks.source_path
                        FROM refs
                        JOIN chunks ON chunks.chunk_id = refs.source_chunk_id
                        WHERE refs.target_block_id IN ({placeholders})
                        """,
                        batch,
                    ).fetchall()
                )
            next_frontier: set[str] = set()
            for row in rows:
                paths.add(row["source_path"])
                block_id = row["block_id"]
                if block_id and block_id not in seen_ids:
                    seen_ids.add(block_id)
                    next_frontier.add(block_id)
            frontier = next_frontier
        return paths

    def count_render_rows(self, source_paths: Iterable[str] | None = None) -> int:
        if source_paths is None:
            return int(self.connection.execute("SELECT COUNT(*) AS count FROM chunks").fetchone()["count"])
        paths = [item for item in source_paths if item]
        if not paths:
            return 0
        total = 0
        for batch in self._batched_values(sorted(paths)):
            placeholders = ",".join("?" for _ in batch)
            total += int(
                self.connection.execute(
                    f"SELECT COUNT(*) AS count FROM chunks WHERE source_path IN ({placeholders})",
                    batch,
                ).fetchone()["count"]
            )
        return total

    def iter_render_rows(self, source_paths: Iterable[str] | None = None):
        if source_paths is None:
            cursor = self.connection.execute(
                """
                SELECT chunks.*, files.page_properties_json
                FROM chunks
                JOIN files ON files.source_path = chunks.source_path
                ORDER BY chunks.source_path, chunks.position
                """
            )
            for row in cursor:
                yield row
            return

        paths = [item for item in source_paths if item]
        if not paths:
            return
        for batch in self._batched_values(sorted(paths)):
            placeholders = ",".join("?" for _ in batch)
            cursor = self.connection.execute(
                f"""
                SELECT chunks.*, files.page_properties_json
                FROM chunks
                JOIN files ON files.source_path = chunks.source_path
                WHERE chunks.source_path IN ({placeholders})
                ORDER BY chunks.source_path, chunks.position
                """,
                batch,
            )
            for row in cursor:
                yield row

    def fetch_render_rows(self, source_paths: Iterable[str] | None = None) -> list[sqlite3.Row]:
        return list(self.iter_render_rows(source_paths))

    def list_source_paths(self) -> list[str]:
        rows = self.connection.execute(
            """
            SELECT source_path
            FROM files
            ORDER BY source_path
            """
        ).fetchall()
        return [str(row["source_path"]) for row in rows if row["source_path"]]

    def fetch_block_lookup(self) -> dict[str, sqlite3.Row]:
        rows = self.connection.execute(
            """
            SELECT chunks.*, files.page_properties_json
            FROM chunks
            JOIN files ON files.source_path = chunks.source_path
            WHERE chunks.block_id IS NOT NULL
            """
        ).fetchall()
        return {row["block_id"]: row for row in rows if row["block_id"]}

    def fetch_block_row(self, block_id: str) -> sqlite3.Row | None:
        if not block_id:
            return None
        return self.connection.execute(
            """
            SELECT chunks.*, files.page_properties_json
            FROM chunks
            JOIN files ON files.source_path = chunks.source_path
            WHERE chunks.block_id = ?
            LIMIT 1
            """
            ,(block_id,),
        ).fetchone()

    def fetch_chunk_row(self, chunk_id: str) -> sqlite3.Row | None:
        if not chunk_id:
            return None
        return self.connection.execute(
            """
            SELECT chunks.*, files.page_properties_json
            FROM chunks
            JOIN files ON files.source_path = chunks.source_path
            WHERE chunks.chunk_id = ?
            LIMIT 1
            """
            ,(chunk_id,),
        ).fetchone()

    def fetch_adjacent_chunks(
        self,
        source_path: str,
        chunk_id: str,
        *,
        before_chunks: int = 1,
        after_chunks: int = 1,
    ) -> tuple[list[sqlite3.Row], int, int]:
        if not source_path or not chunk_id:
            return [], 0, 0
        rows = self.connection.execute(
            """
            SELECT chunks.*, files.page_properties_json
            FROM chunks
            JOIN files ON files.source_path = chunks.source_path
            WHERE chunks.source_path = ?
            ORDER BY chunks.position ASC, chunks.chunk_id ASC
            """,
            (source_path,),
        ).fetchall()
        target_index = -1
        for index, row in enumerate(rows):
            if row["chunk_id"] == chunk_id:
                target_index = index
                break
        if target_index < 0:
            return [], 0, 0
        start_index = max(0, target_index - max(int(before_chunks), 0))
        end_index = min(len(rows), target_index + max(int(after_chunks), 0) + 1)
        return rows[start_index:end_index], target_index - start_index, (end_index - 1) - target_index

    def fetch_chunk_lookup(self, chunk_ids: Iterable[str] | None = None) -> dict[str, sqlite3.Row]:
        query = """
            SELECT chunks.*, files.page_properties_json
            FROM chunks
            JOIN files ON files.source_path = chunks.source_path
        """
        if chunk_ids is not None:
            values = [item for item in chunk_ids if item]
            if not values:
                return {}
            rows: list[sqlite3.Row] = []
            for batch in self._batched_values(values):
                placeholders = ",".join("?" for _ in batch)
                rows.extend(
                    self.connection.execute(
                        query + f" WHERE chunks.chunk_id IN ({placeholders})",
                        batch,
                    ).fetchall()
                )
            return {row["chunk_id"]: row for row in rows}
        rows = self.connection.execute(query).fetchall()
        return {row["chunk_id"]: row for row in rows}

    def fetch_rows_by_chunk_ids(self, chunk_ids: Iterable[str]) -> list[sqlite3.Row]:
        values = [item for item in chunk_ids if item]
        if not values:
            return []
        rows: list[sqlite3.Row] = []
        for batch in self._batched_values(values):
            placeholders = ",".join("?" for _ in batch)
            rows.extend(
                self.connection.execute(
                    f"""
                    SELECT chunks.*, files.page_properties_json, NULL AS fts_rank, 0 AS like_hits
                    FROM chunks
                    JOIN files ON files.source_path = chunks.source_path
                    WHERE chunks.chunk_id IN ({placeholders})
                    """,
                    batch,
                ).fetchall()
            )
        return rows

    def update_rendered_chunks(self, payloads: list[tuple[str, str]]) -> None:
        if not payloads:
            return
        with self.connection:
            # Acquire the SQLite write lock before sampling `fts_dirty` and before
            # updating `chunks` triggers flip `fts_dirty` to '1'.
            self.connection.execute(
                "UPDATE store_meta SET value = value WHERE key = 'fts_index_version'"
            )
            meta_rows = {
                row["key"]: str(row["value"])
                for row in self.connection.execute(
                    "SELECT key, value FROM store_meta WHERE key IN ('fts_index_version', 'fts_dirty')"
                ).fetchall()
            }
            needs_full_fts_heal = (
                meta_rows.get("fts_index_version") != FTS_INDEX_VERSION
                or meta_rows.get("fts_dirty", "0") == "1"
            )
            self.connection.executemany(
                "UPDATE chunks SET rendered_text = ? WHERE chunk_id = ?",
                [(rendered, chunk_id) for chunk_id, rendered in payloads],
            )
            if needs_full_fts_heal:
                self._rebuild_fts_from_chunks_tx()
                return
            chunk_ids = [chunk_id for chunk_id, _ in payloads if chunk_id]
            for batch in self._batched_values(chunk_ids):
                placeholders = ",".join("?" for _ in batch)
                self.connection.execute(
                    f"DELETE FROM chunks_fts WHERE chunk_id IN ({placeholders})",
                    batch,
                )
                rows = self.connection.execute(
                    f"""
                    SELECT chunk_id, title, anchor, rendered_text
                    FROM chunks
                    WHERE chunk_id IN ({placeholders})
                    """,
                    batch,
                ).fetchall()
                self.connection.executemany(
                    """
                    INSERT INTO chunks_fts (chunk_id, title, anchor, rendered_text)
                    VALUES (?, ?, ?, ?)
                    """,
                    [
                        (
                            row["chunk_id"],
                            prepare_fts_text(row["title"]),
                            prepare_fts_text(row["anchor"]),
                            prepare_fts_text(row["rendered_text"]),
                        )
                        for row in rows
                    ],
                )
            self.connection.execute(
                "INSERT OR REPLACE INTO store_meta (key, value) VALUES ('fts_dirty', '0')"
            )

    def fetch_all_rendered_chunks(self, limit: int | None = None, *, source_paths: set[str] | None = None) -> list[sqlite3.Row]:
        sql = """
            SELECT chunk_id, title, anchor, source_path, rendered_text
            FROM chunks
            WHERE (? IS NULL OR source_path IN (SELECT value FROM json_each(?)))
            ORDER BY source_path, position
            """
        scope = json.dumps(sorted(source_paths)) if source_paths is not None else None
        if limit is not None:
            safe_limit = max(int(limit), 1)
            return self.connection.execute(sql + " LIMIT ?", (scope, scope, safe_limit)).fetchall()
        return self.connection.execute(sql, (scope, scope)).fetchall()

    def count_vector_documents(self, source_paths: Iterable[str] | None = None) -> int:
        if source_paths is None:
            return int(self.connection.execute("SELECT COUNT(*) AS count FROM chunks WHERE rendered_text <> ''").fetchone()["count"])
        paths = [item for item in source_paths if item]
        if not paths:
            return 0
        total = 0
        for batch in self._batched_values(sorted(paths)):
            placeholders = ",".join("?" for _ in batch)
            total += int(
                self.connection.execute(
                    f"SELECT COUNT(*) AS count FROM chunks WHERE source_path IN ({placeholders}) AND rendered_text <> ''",
                    batch,
                ).fetchone()["count"]
            )
        return total

    def iter_vector_documents(self, source_paths: Iterable[str] | None = None):
        for row in self.iter_render_rows(source_paths):
            if not row["rendered_text"]:
                continue
            yield {
                "chunk_id": row["chunk_id"],
                "source_path": row["source_path"],
                "title": row["title"],
                "anchor": row["anchor"],
                "rendered_text": row["rendered_text"],
            }

    def fetch_vector_documents(self, source_paths: Iterable[str] | None = None) -> list[dict[str, str]]:
        return list(self.iter_vector_documents(source_paths))

    def search_candidates(self, query_text: str, limit: int, *, source_paths: set[str] | None = None) -> list[dict[str, object]]:
        import time as _time
        self._ensure_fts_index_version()
        candidate_map: dict[str, dict[str, object]] = {}
        fts_started = _time.perf_counter()
        fts_rows = self._search_fts(query_text, limit, source_paths=source_paths)
        fts_ms = max(int((_time.perf_counter() - fts_started) * 1000), 0)
        for row in fts_rows:
            candidate_map[row["chunk_id"]] = dict(row)
        like_started = _time.perf_counter()
        like_rows = self._search_like(query_text, limit, source_paths=source_paths)
        like_ms = max(int((_time.perf_counter() - like_started) * 1000), 0)
        for row in like_rows:
            payload = dict(row)
            existing = candidate_map.get(row["chunk_id"])
            if existing is None:
                candidate_map[row["chunk_id"]] = payload
                continue
            existing["like_hits"] = max(int(existing.get("like_hits") or 0), int(payload.get("like_hits") or 0))
            if existing.get("fts_rank") is None and payload.get("fts_rank") is not None:
                existing["fts_rank"] = payload["fts_rank"]
        self.last_search_metrics = {
            'fts_ms': fts_ms,
            'like_ms': like_ms,
            'fts_candidates': len(fts_rows),
            'like_candidates': len(like_rows),
        }
        if os.environ.get('OMNICLIP_EVAL_CANDIDATE_HASHES') == '1':
            self.last_search_metrics['fts_ids_hash'] = hashlib.sha256(
                '\n'.join(sorted(str(r['chunk_id']) for r in fts_rows)).encode('utf-8')
            ).hexdigest()[:16]
            self.last_search_metrics['like_ids_hash'] = hashlib.sha256(
                '\n'.join(sorted(str(r['chunk_id']) for r in like_rows)).encode('utf-8')
            ).hexdigest()[:16]
        return list(candidate_map.values())

    def stats(self) -> dict[str, int]:
        file_count = self.connection.execute("SELECT COUNT(*) AS count FROM files").fetchone()["count"]
        chunk_count = self.connection.execute("SELECT COUNT(*) AS count FROM chunks").fetchone()["count"]
        ref_count = self.connection.execute("SELECT COUNT(*) AS count FROM refs").fetchone()["count"]
        return {"files": file_count, "chunks": chunk_count, "refs": ref_count}

    def fetch_file_manifest(self) -> dict[str, tuple[float, int]]:
        rows = self.connection.execute(
            """
            SELECT source_path, mtime, size
            FROM files
            """
        ).fetchall()
        return {
            row["source_path"]: (float(row["mtime"]), int(row["size"]))
            for row in rows
            if row["source_path"]
        }

    def fetch_file_property(self, name: str) -> dict[str, object]:
        rows = self.connection.execute(
            "SELECT source_path, CASE WHEN json_valid(page_properties_json) "
            "THEN json_extract(page_properties_json, ?) END AS value FROM files",
            (f'$.{name}',),
        )
        return {row['source_path']: row['value'] for row in rows}

    def fetch_file_index_state(self, source_paths: Iterable[str]) -> dict[str, dict[str, object]]:
        """Fetch stored file hashes and ordered chunk signatures for unchanged-file checks."""
        targets = [str(item).strip() for item in source_paths if str(item).strip()]
        if not targets:
            return {}
        result: dict[str, dict[str, object]] = {}
        for batch in self._batched_values(targets):
            placeholders = ",".join("?" for _ in batch)
            file_rows = self.connection.execute(
                f"""
                SELECT source_path, page_properties_json, content_hash, mtime, size
                FROM files
                WHERE source_path IN ({placeholders})
                """,
                batch,
            ).fetchall()
            for row in file_rows:
                raw_props = str(row["page_properties_json"] or "").strip()
                try:
                    parsed_props = json.loads(raw_props) if raw_props else {}
                except Exception:
                    parsed_props = {}
                if not isinstance(parsed_props, dict):
                    parsed_props = {}
                result[row["source_path"]] = {
                    "content_hash": str(row["content_hash"] or ""),
                    "mtime": float(row["mtime"]),
                    "size": int(row["size"]),
                    "page_properties": parsed_props,
                    "chunks": [],
                }
            chunk_rows = self.connection.execute(
                f"""
                SELECT source_path, chunk_id, line_start, line_end, raw_text, rendered_text
                FROM chunks
                WHERE source_path IN ({placeholders})
                ORDER BY source_path ASC, position ASC, chunk_id ASC
                """,
                batch,
            ).fetchall()
            for row in chunk_rows:
                entry = result.get(row["source_path"])
                if entry is None:
                    continue
                chunks = entry["chunks"]
                if isinstance(chunks, list):
                    chunks.append(
                        (
                            str(row["chunk_id"] or ""),
                            int(row["line_start"]),
                            int(row["line_end"]),
                            str(row["raw_text"] or ""),
                            str(row["rendered_text"] or ""),
                        )
                    )
        return result

    def touch_file_metadata(self, updates: Iterable[tuple[str, float, int]]) -> int:
        """Update file mtime/size in SQLite without disturbing existing chunks or vectors."""
        rows = [
            (float(mtime), int(size), str(source_path))
            for source_path, mtime, size in updates
            if str(source_path).strip()
        ]
        if not rows:
            return 0
        with self.connection:
            cursor = self.connection.executemany(
                """
                UPDATE files
                SET mtime = ?, size = ?, indexed_at = CURRENT_TIMESTAMP
                WHERE source_path = ?
                """,
                rows,
            )
        return int(cursor.rowcount or 0)

    # Why: 真实 Logseq 库里偶尔会出现被复制或冲突合并过的重复 id:: UUID。
    # 如果直接硬插入，整轮建库会因为唯一键崩掉。这里保住首个块的 block_id，
    # 把后续重复块降级为普通 chunk，确保索引继续可用，同时让引用解析仍有唯一目标。
    def _demote_duplicate_block_ids(self, parsed_file: ParsedFile) -> list[str]:
        candidate_ids = [chunk.block_id for chunk in parsed_file.chunks if chunk.block_id]
        if not candidate_ids:
            return []
        existing_ids = self._find_existing_block_ids(
            candidate_ids,
            exclude_source_path=parsed_file.relative_path,
        )
        seen_ids: set[str] = set()
        duplicates: list[str] = []
        for chunk in parsed_file.chunks:
            block_id = chunk.block_id
            if not block_id:
                continue
            if block_id in seen_ids or block_id in existing_ids:
                duplicates.append(block_id)
                chunk.properties.setdefault('_duplicate_block_id', block_id)
                chunk.properties.setdefault('_duplicate_block_resolution', 'demoted_to_plain_chunk')
                chunk.chunk_id = self._fallback_chunk_id(parsed_file.relative_path, chunk.kind, chunk.position, block_id)
                chunk.block_id = None
                continue
            seen_ids.add(block_id)
        return duplicates

    def _find_existing_block_ids(self, block_ids: list[str], *, exclude_source_path: str | None = None) -> set[str]:
        unique_ids = sorted({item for item in block_ids if item})
        if not unique_ids:
            return set()
        existing_ids: set[str] = set()
        for batch in self._batched_values(unique_ids):
            placeholders = ','.join('?' for _ in batch)
            if exclude_source_path:
                rows = self.connection.execute(
                    f'SELECT block_id FROM chunks WHERE source_path != ? AND block_id IN ({placeholders})',
                    [exclude_source_path, *batch],
                ).fetchall()
            else:
                rows = self.connection.execute(
                    f'SELECT block_id FROM chunks WHERE block_id IN ({placeholders})',
                    batch,
                ).fetchall()
            existing_ids.update(row['block_id'] for row in rows if row['block_id'])
        return existing_ids

    def _fallback_chunk_id(self, source_path: str, kind: str, position: int, block_id: str) -> str:
        digest = hashlib.sha1(f'{source_path}|{kind}|{position}|{block_id}'.encode('utf-8')).hexdigest()[:20]
        return f'dedup:{digest}'

    def _search_fts(self, query_text: str, limit: int, *, source_paths: set[str] | None = None) -> list[sqlite3.Row]:
        scope = json.dumps(sorted(source_paths)) if source_paths is not None else None
        fts_queries = build_fts_queries(query_text)
        if not fts_queries:
            return []
        merged: list[sqlite3.Row] = []
        seen_ids: set[str] = set()
        for fts_query in fts_queries:
            try:
                rows = self.connection.execute(
                    """
                    SELECT
                        chunks.*,
                        files.page_properties_json,
                        bm25(chunks_fts, 0.0, 8.0, 4.0, 1.0) AS fts_rank,
                        0 AS like_hits
                    FROM chunks_fts
                    JOIN chunks ON chunks.chunk_id = chunks_fts.chunk_id
                    JOIN files ON files.source_path = chunks.source_path
                    WHERE chunks_fts MATCH ?
                    AND (? IS NULL OR chunks.source_path IN (SELECT value FROM json_each(?)))
                    ORDER BY fts_rank
                    LIMIT ?
                    """,
                    (fts_query, scope, scope, limit),
                ).fetchall()
            except sqlite3.OperationalError:
                continue
            for row in rows:
                chunk_id = row["chunk_id"]
                if chunk_id in seen_ids:
                    continue
                seen_ids.add(chunk_id)
                merged.append(row)
                if len(merged) >= limit:
                    return merged
        return merged

    def _search_like(self, query_text: str, limit: int, *, source_paths: set[str] | None = None) -> list[sqlite3.Row]:
        normalized = query_text.strip()
        if not normalized:
            return []
        escaped = normalized.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        like = f"%{escaped}%"
        scope = json.dumps(sorted(source_paths)) if source_paths is not None else None
        return self.connection.execute(
            """
            SELECT
                chunks.*,
                files.page_properties_json,
                NULL AS fts_rank,
                (
                    CASE WHEN chunks.title LIKE ? ESCAPE '\\' THEN 3 ELSE 0 END +
                    CASE WHEN chunks.anchor LIKE ? ESCAPE '\\' THEN 2 ELSE 0 END +
                    CASE WHEN chunks.rendered_text LIKE ? ESCAPE '\\' THEN 1 ELSE 0 END
                ) AS like_hits
            FROM chunks
            JOIN files ON files.source_path = chunks.source_path
            WHERE (chunks.title LIKE ? ESCAPE '\\' OR chunks.anchor LIKE ? ESCAPE '\\' OR chunks.rendered_text LIKE ? ESCAPE '\\')
            AND (? IS NULL OR chunks.source_path IN (SELECT value FROM json_each(?)))
            ORDER BY like_hits DESC, chunks.source_path, chunks.position
            LIMIT ?
            """,
            (like, like, like, like, like, like, scope, scope, limit),
        ).fetchall()

    def _resolve_variable_limit(self) -> int:
        if hasattr(self.connection, 'getlimit') and hasattr(sqlite3, 'SQLITE_LIMIT_VARIABLE_NUMBER'):
            try:
                limit = int(self.connection.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER))
            except Exception:
                limit = 0
            if limit > 32:
                return max(limit - 8, 128)
        return 900

    def _batched_values(self, values: Iterable[str]):
        batch: list[str] = []
        for value in values:
            if not value:
                continue
            batch.append(value)
            if len(batch) >= self._variable_limit:
                yield batch
                batch = []
        if batch:
            yield batch



def _build_fts_query(query_text: str) -> str | None:
    queries = build_fts_queries(query_text)
    return queries[0] if queries else None
