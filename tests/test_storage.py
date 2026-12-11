from dataclasses import replace
from pathlib import Path
import shutil
import sqlite3
import unittest

from omniclip_rag.models import ChunkRecord, ParsedFile
from omniclip_rag.storage import FTS_INDEX_VERSION, MetadataStore


ROOT = Path(__file__).resolve().parents[1]
TMP_ROOT = ROOT / ".tmp" / "test_storage_data"


def _build_parsed_file(relative_path: str, count: int) -> ParsedFile:
    absolute_path = TMP_ROOT / "vault" / relative_path
    chunks = [
        ChunkRecord(
            chunk_id=f"chunk-{index}",
            source_path=relative_path,
            kind="markdown",
            block_id=None,
            parent_chunk_id=None,
            title="大页",
            anchor=f"片段 {index}",
            raw_text=f"- 原始文本 {index}",
            position=index,
            depth=0,
            line_start=index + 1,
            line_end=index + 1,
        )
        for index in range(count)
    ]
    return ParsedFile(
        vault_root=TMP_ROOT / "vault",
        absolute_path=absolute_path,
        relative_path=relative_path,
        title="大页",
        kind="markdown",
        chunks=chunks,
        content_hash="hash",
        mtime=1.0,
        size=1,
    )


class MetadataStoreTests(unittest.TestCase):
    def tearDown(self) -> None:
        if TMP_ROOT.exists():
            shutil.rmtree(TMP_ROOT)

    def test_update_rendered_chunks_batches_large_payloads(self) -> None:
        store = MetadataStore(TMP_ROOT / "state" / "metadata.db")
        store._variable_limit = 32
        parsed = _build_parsed_file("large.md", 120)
        try:
            store.replace_file(parsed)
            payloads = [(chunk.chunk_id, f"- 渲染文本 {index}") for index, chunk in enumerate(parsed.chunks)]
            store.update_rendered_chunks(payloads)
            fts_count = store.connection.execute("SELECT COUNT(*) AS count FROM chunks_fts").fetchone()["count"]
            sample = store.connection.execute(
                "SELECT rendered_text FROM chunks WHERE chunk_id = ?",
                (parsed.chunks[-1].chunk_id,),
            ).fetchone()["rendered_text"]
            self.assertEqual(fts_count, len(parsed.chunks))
            self.assertEqual(sample, "- 渲染文本 119")
        finally:
            store.close()

    def test_document_scope_filters_before_keyword_candidate_limit(self) -> None:
        store = MetadataStore(TMP_ROOT / "state" / "scoped.db")
        try:
            outside = _build_parsed_file("outside.md", 60)
            target = _build_parsed_file("research/topic.md", 1)
            target.chunks = [replace(target.chunks[0], chunk_id="scoped-target")]
            for document in (outside, target):
                store.replace_file(document)
                store.update_rendered_chunks([(chunk.chunk_id, "quartz evidence") for chunk in document.chunks])
            self.assertEqual(
                [row["chunk_id"] for row in store.search_candidates("quartz", 1, source_paths={"research/topic.md"})],
                ["scoped-target"],
            )
            self.assertEqual(store.search_candidates("quartz", 1, source_paths=set()), [])
        finally:
            store.close()

    def test_bm25_column_weights_rank_title_above_anchor_and_body(self) -> None:
        store = MetadataStore(TMP_ROOT / "state" / "bm25_weights.db")
        try:
            files = [
                ParsedFile(
                    vault_root=TMP_ROOT / "vault",
                    absolute_path=TMP_ROOT / "vault" / "body.md",
                    relative_path="body.md",
                    title="日常随笔",
                    kind="markdown",
                    chunks=[
                        ChunkRecord(
                            chunk_id="body-hit",
                            source_path="body.md",
                            kind="md_section",
                            block_id=None,
                            parent_chunk_id=None,
                            title="日常随笔",
                            anchor="备忘录",
                            raw_text="顺便提到 增量缓存清理 的词",
                            position=0,
                            depth=0,
                            line_start=1,
                            line_end=1,
                        )
                    ],
                    content_hash="h1",
                    mtime=1.0,
                    size=1,
                ),
                ParsedFile(
                    vault_root=TMP_ROOT / "vault",
                    absolute_path=TMP_ROOT / "vault" / "anchor.md",
                    relative_path="anchor.md",
                    title="维护手册",
                    kind="markdown",
                    chunks=[
                        ChunkRecord(
                            chunk_id="anchor-hit",
                            source_path="anchor.md",
                            kind="md_section",
                            block_id=None,
                            parent_chunk_id=None,
                            title="维护手册",
                            anchor="增量缓存清理",
                            raw_text="维护说明",
                            position=0,
                            depth=0,
                            line_start=1,
                            line_end=1,
                        )
                    ],
                    content_hash="h2",
                    mtime=1.0,
                    size=1,
                ),
                ParsedFile(
                    vault_root=TMP_ROOT / "vault",
                    absolute_path=TMP_ROOT / "vault" / "title.md",
                    relative_path="title.md",
                    title="增量缓存清理",
                    kind="markdown",
                    chunks=[
                        ChunkRecord(
                            chunk_id="title-hit",
                            source_path="title.md",
                            kind="md_section",
                            block_id=None,
                            parent_chunk_id=None,
                            title="增量缓存清理",
                            anchor="步骤",
                            raw_text="操作记录",
                            position=0,
                            depth=0,
                            line_start=1,
                            line_end=1,
                        )
                    ],
                    content_hash="h3",
                    mtime=1.0,
                    size=1,
                ),
            ]
            for parsed in files:
                store.replace_file(parsed)
            store.update_rendered_chunks(
                [
                    ("body-hit", "日常随笔\n备忘录\n顺便提到 增量缓存清理 的词"),
                    ("anchor-hit", "维护手册\n增量缓存清理\n维护说明"),
                    ("title-hit", "增量缓存清理\n步骤\n操作记录"),
                ]
            )
            rows = store._search_fts("增量缓存清理", 10)
            self.assertEqual([row["chunk_id"] for row in rows[:3]], ["title-hit", "anchor-hit", "body-hit"])
            self.assertLess(rows[0]["fts_rank"], rows[1]["fts_rank"])
            self.assertLess(rows[1]["fts_rank"], rows[2]["fts_rank"])
        finally:
            store.close()

    def test_chinese_natural_query_and_mixed_code_recall(self) -> None:
        store = MetadataStore(TMP_ROOT / "state" / "cn_recall.db")
        try:
            parsed = ParsedFile(
                vault_root=TMP_ROOT / "vault",
                absolute_path=TMP_ROOT / "vault" / "opt.md",
                relative_path="opt.md",
                title="向量建库优化",
                kind="logseq",
                chunks=[
                    ChunkRecord(
                        chunk_id="c-mem",
                        source_path="opt.md",
                        kind="logseq_block",
                        block_id=None,
                        parent_chunk_id=None,
                        title="向量建库优化",
                        anchor="向量建库内存峰值可通过减小批大小控制",
                        raw_text="向量建库内存峰值可通过减小批大小控制",
                        position=0,
                        depth=0,
                        line_start=1,
                        line_end=1,
                    ),
                    ChunkRecord(
                        chunk_id="c-oom",
                        source_path="opt.md",
                        kind="logseq_block",
                        block_id=None,
                        parent_chunk_id=None,
                        title="向量建库优化",
                        anchor="CUDA OOM 修复",
                        raw_text="触发 cuda_oom_to_cpu 回退",
                        position=1,
                        depth=0,
                        line_start=2,
                        line_end=2,
                    ),
                ],
                content_hash="h",
                mtime=1.0,
                size=1,
            )
            store.replace_file(parsed)
            store.update_rendered_chunks(
                [
                    ("c-mem", "向量建库优化\n向量建库内存峰值可通过减小批大小控制"),
                    ("c-oom", "向量建库优化\nCUDA OOM 修复\n触发 cuda_oom_to_cpu 回退"),
                ]
            )
            cn_rows = store._search_fts("如何降低向量建库内存峰值", 10)
            self.assertTrue(any(row["chunk_id"] == "c-mem" for row in cn_rows))

            two_char_rows = store._search_fts("峰值", 10)
            self.assertTrue(any(row["chunk_id"] == "c-mem" for row in two_char_rows))

            mixed_rows = store._search_fts("OOM 修复", 10)
            self.assertEqual([row["chunk_id"] for row in mixed_rows[:1]], ["c-oom"])

            code_rows = store._search_fts("cuda_oom_to_cpu 回退", 10)
            self.assertEqual([row["chunk_id"] for row in code_rows[:1]], ["c-oom"])
        finally:
            store.close()

    def test_old_db_migration_backfills_fts_without_touching_chunks(self) -> None:
        db_path = TMP_ROOT / "state" / "legacy.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path)
        conn.executescript(
            """
            CREATE TABLE files (
                source_path TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                title TEXT NOT NULL,
                page_properties_json TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                mtime REAL NOT NULL,
                size INTEGER NOT NULL,
                indexed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE chunks (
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
                line_end INTEGER NOT NULL
            );
            CREATE TABLE refs (
                source_chunk_id TEXT NOT NULL,
                target_block_id TEXT NOT NULL,
                ref_type TEXT NOT NULL,
                PRIMARY KEY (source_chunk_id, target_block_id, ref_type)
            );
            CREATE VIRTUAL TABLE chunks_fts
            USING fts5(chunk_id UNINDEXED, title, anchor, rendered_text, tokenize = 'unicode61');
            """
        )
        original_rendered = "向量建库内存峰值可通过减小批大小控制"
        conn.execute(
            "INSERT INTO files (source_path, kind, title, page_properties_json, content_hash, mtime, size) VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("legacy.md", "logseq", "向量建库优化", "{}", "h", 1.0, 10),
        )
        conn.execute(
            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("legacy-1", "legacy.md", "logseq_block", None, None, "向量建库优化", "向量建库优化", original_rendered, original_rendered, "{}", 0, 0, 1, 1),
        )
        # Raw un-bigrammed FTS row simulating pre-upgrade DB
        conn.execute(
            "INSERT INTO chunks_fts (chunk_id, title, anchor, rendered_text) VALUES (?, ?, ?, ?)",
            ("legacy-1", "向量建库优化", "向量建库优化", original_rendered),
        )
        conn.commit()
        conn.close()

        store = MetadataStore(db_path)
        try:
            ver = store.connection.execute(
                "SELECT value FROM store_meta WHERE key = 'fts_index_version'"
            ).fetchone()["value"]
            self.assertEqual(ver, FTS_INDEX_VERSION)
            stored_text = store.connection.execute(
                "SELECT rendered_text FROM chunks WHERE chunk_id = 'legacy-1'"
            ).fetchone()["rendered_text"]
            self.assertEqual(stored_text, original_rendered)
            rows = store.search_candidates("如何降低向量建库内存峰值", 10)
            self.assertTrue(any(row["chunk_id"] == "legacy-1" for row in rows))
        finally:
            store.close()

    def test_mixed_version_legacy_writeback_triggers_dirty_and_auto_heals_on_reopen(self) -> None:
        db_path = TMP_ROOT / "state" / "mixed_version.db"
        store = MetadataStore(db_path)
        try:
            parsed = ParsedFile(
                vault_root=TMP_ROOT / "vault",
                absolute_path=TMP_ROOT / "vault" / "mix.md",
                relative_path="mix.md",
                title="兼容测试",
                kind="markdown",
                chunks=[
                    ChunkRecord(
                        chunk_id="mix-1",
                        source_path="mix.md",
                        kind="md_section",
                        block_id=None,
                        parent_chunk_id=None,
                        title="兼容测试",
                        anchor="章节",
                        raw_text="向量建库内存峰值可通过减小批大小控制",
                        position=0,
                        depth=0,
                        line_start=1,
                        line_end=1,
                    )
                ],
                content_hash="h",
                mtime=1.0,
                size=1,
            )
            store.replace_file(parsed)
            store.update_rendered_chunks([("mix-1", "向量建库内存峰值可通过减小批大小控制")])
            self.assertEqual(
                store.connection.execute("SELECT value FROM store_meta WHERE key = 'fts_dirty'").fetchone()["value"],
                "0",
            )
            self.assertTrue(store.search_candidates("如何降低向量建库内存峰值", 10))
        finally:
            store.close()

        # Simulate an older binary writing raw un-bigrammed text directly to chunks + chunks_fts
        legacy_conn = sqlite3.connect(db_path)
        updated_text = "显存压缩缓存可通过调整批处理阈值稳定"
        legacy_conn.execute("UPDATE chunks SET rendered_text = ? WHERE chunk_id = 'mix-1'", (updated_text,))
        legacy_conn.execute("DELETE FROM chunks_fts WHERE chunk_id = 'mix-1'")
        legacy_conn.execute(
            "INSERT INTO chunks_fts (chunk_id, title, anchor, rendered_text) VALUES (?, ?, ?, ?)",
            ("mix-1", "兼容测试", "章节", updated_text),
        )
        dirty_flag = legacy_conn.execute("SELECT value FROM store_meta WHERE key = 'fts_dirty'").fetchone()[0]
        ver_flag = legacy_conn.execute("SELECT value FROM store_meta WHERE key = 'fts_index_version'").fetchone()[0]
        legacy_conn.commit()
        legacy_conn.close()
        self.assertEqual(ver_flag, FTS_INDEX_VERSION)
        self.assertEqual(dirty_flag, "1")

        healed_store = MetadataStore(db_path)
        try:
            self.assertEqual(
                healed_store.connection.execute("SELECT value FROM store_meta WHERE key = 'fts_dirty'").fetchone()["value"],
                "0",
            )
            healed_rows = healed_store.search_candidates("怎么调整批处理阈值稳定显存缓存", 10)
            self.assertTrue(any(row["chunk_id"] == "mix-1" for row in healed_rows))
        finally:
            healed_store.close()

    def test_interleaved_legacy_write_before_new_incremental_update_heals_legacy_chunk(self) -> None:
        db_path = TMP_ROOT / "state" / "interleaved.db"
        open_store = MetadataStore(db_path)
        try:
            parsed = ParsedFile(
                vault_root=TMP_ROOT / "vault",
                absolute_path=TMP_ROOT / "vault" / "interleaved.md",
                relative_path="interleaved.md",
                title="交错写入测试",
                kind="markdown",
                chunks=[
                    ChunkRecord(
                        chunk_id="chunk-a",
                        source_path="interleaved.md",
                        kind="md_section",
                        block_id=None,
                        parent_chunk_id=None,
                        title="交错写入测试",
                        anchor="片段甲",
                        raw_text="旧内容甲",
                        position=0,
                        depth=0,
                        line_start=1,
                        line_end=1,
                    ),
                    ChunkRecord(
                        chunk_id="chunk-b",
                        source_path="interleaved.md",
                        kind="md_section",
                        block_id=None,
                        parent_chunk_id=None,
                        title="交错写入测试",
                        anchor="片段乙",
                        raw_text="旧内容乙",
                        position=1,
                        depth=0,
                        line_start=2,
                        line_end=2,
                    ),
                ],
                content_hash="h",
                mtime=1.0,
                size=1,
            )
            open_store.replace_file(parsed)
            open_store.update_rendered_chunks([("chunk-a", "旧内容甲"), ("chunk-b", "旧内容乙")])

            # While `open_store` remains open, simulate an older binary updating chunk A directly.
            legacy_conn = sqlite3.connect(db_path)
            legacy_text_a = "向量建库内存峰值可通过减小批大小控制"
            legacy_conn.execute("UPDATE chunks SET rendered_text = ? WHERE chunk_id = 'chunk-a'", (legacy_text_a,))
            legacy_conn.execute("DELETE FROM chunks_fts WHERE chunk_id = 'chunk-a'")
            legacy_conn.execute(
                "INSERT INTO chunks_fts (chunk_id, title, anchor, rendered_text) VALUES (?, ?, ?, ?)",
                ("chunk-a", "交错写入测试", "片段甲", legacy_text_a),
            )
            legacy_conn.commit()
            legacy_conn.close()

            # Now the already-open new connection incrementally updates only chunk B.
            open_store.update_rendered_chunks([("chunk-b", "更新后的片段乙内容说明")])
            dirty_after_inc = open_store.connection.execute(
                "SELECT value FROM store_meta WHERE key = 'fts_dirty'"
            ).fetchone()["value"]
            self.assertEqual(dirty_after_inc, "0")

            # Chunk A must already be healed on the open connection and after reopening.
            same_conn_rows = open_store.search_candidates("如何降低向量建库内存峰值", 10)
            self.assertTrue(any(row["chunk_id"] == "chunk-a" for row in same_conn_rows))
        finally:
            open_store.close()

        reopened = MetadataStore(db_path)
        try:
            reopened_rows = reopened.search_candidates("如何降低向量建库内存峰值", 10)
            self.assertTrue(any(row["chunk_id"] == "chunk-a" for row in reopened_rows))
        finally:
            reopened.close()


if __name__ == "__main__":
    unittest.main()
