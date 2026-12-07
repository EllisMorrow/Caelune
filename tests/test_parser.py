from pathlib import Path
import shutil
import unittest

from omniclip_rag.app_logging import shutdown_logging
from omniclip_rag.config import AppConfig, ensure_data_paths
from omniclip_rag.parser import LONG_MARKDOWN_SECTION_MAX_CHARS, parse_markdown_file
from omniclip_rag.service import OmniClipService, _diff_snapshot
from omniclip_rag.vector_index import _prepare_vector_text


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_ROOT = ROOT / "笔记样本"


class ParserTests(unittest.TestCase):
    def test_logseq_sample_extracts_blocks_and_refs(self) -> None:
        parsed = parse_markdown_file(SAMPLE_ROOT, SAMPLE_ROOT / "pages" / "笔记样本.md")
        self.assertEqual(parsed.kind, "logseq")
        self.assertTrue(parsed.page_properties)
        block_ids = {chunk.block_id for chunk in parsed.chunks if chunk.block_id}
        self.assertIn("68a922fb-da84-41fa-aa7e-e741d66a0a6f", block_ids)
        self.assertTrue(any(ref_type == "embed" for chunk in parsed.chunks for ref_type, _ in chunk.refs))

    def test_bullet_only_outline_without_id_is_still_chunked_as_outline(self) -> None:
        vault = ROOT / ".tmp" / "parser_outline_vault"
        if vault.exists():
            shutil.rmtree(vault)
        vault.mkdir(parents=True, exist_ok=True)
        target = vault / "bullet_outline.md"
        target.write_text(
            "- 鞋子记录\n  - 棕色鞋\n    - 9000步\n- 鞋底胶综合硬度不如木片\n",
            encoding="utf-8",
        )
        try:
            parsed = parse_markdown_file(vault, target)
            self.assertEqual(parsed.kind, "logseq")
            self.assertGreaterEqual(len(parsed.chunks), 4)
        finally:
            shutil.rmtree(vault)

    def test_empty_page_becomes_stub(self) -> None:
        parsed = parse_markdown_file(SAMPLE_ROOT, SAMPLE_ROOT / "pages" / "这是一个标题点击后可以进入另外一篇笔记.md")
        self.assertEqual(len(parsed.chunks), 1)
        self.assertEqual(parsed.chunks[0].kind, "page_stub")

    def test_short_markdown_section_keeps_original_anchor_and_id_contract(self) -> None:
        vault = ROOT / ".tmp" / "parser_short_md"
        if vault.exists():
            shutil.rmtree(vault)
        vault.mkdir(parents=True, exist_ok=True)
        target = vault / "short.md"
        target.write_text("# 短笔记\n\n## 第一节\n\n一段普通正文。\n", encoding="utf-8")
        try:
            parsed = parse_markdown_file(vault, target)
            self.assertEqual(len(parsed.chunks), 3)
            self.assertEqual(parsed.chunks[-1].anchor, "短笔记 > 第一节")
            self.assertNotIn("(1/", parsed.chunks[-1].anchor)
        finally:
            shutil.rmtree(vault)

    def test_long_markdown_section_splits_preserving_middle_code_fence_and_line_ranges(self) -> None:
        vault = ROOT / ".tmp" / "parser_long_md"
        if vault.exists():
            shutil.rmtree(vault)
        vault.mkdir(parents=True, exist_ok=True)
        target = vault / "long.md"
        before = ["前段铺垫：用于模拟长篇 Markdown 笔记的常规描述文本。" * 10 for _ in range(30)]
        middle = (
            "中段唯一关键字：MID_ANCHOR_CHECKPOINT_9918。\n\n"
            "```python\n"
            "def keep_fence_intact():\n"
            "    # 空行不能拆散代码块\n\n"
            "    return 'MID_FENCE_OK'\n"
            "```"
        )
        after = ["后段铺垫：用于模拟长篇 Markdown 笔记的收尾描述文本。" * 10 for _ in range(30)]
        content = "\n\n".join(["# 长笔记", "## 超长章节", *before, middle, *after]) + "\n"
        self.assertGreater(len(content), 15000)
        target.write_text(content, encoding="utf-8")
        try:
            parsed = parse_markdown_file(vault, target)
            section_chunks = [chunk for chunk in parsed.chunks if chunk.anchor.startswith("长笔记 > 超长章节")]
            self.assertGreater(len(section_chunks), 5)
            anchors = [chunk.anchor for chunk in section_chunks]
            self.assertEqual(len(anchors), len(set(anchors)))
            self.assertTrue(all(anchor.startswith("长笔记 > 超长章节 (") for anchor in anchors))
            mid_chunks = [chunk for chunk in section_chunks if "MID_ANCHOR_CHECKPOINT_9918" in chunk.raw_text]
            self.assertEqual(len(mid_chunks), 1)
            mid_chunk = mid_chunks[0]
            self.assertLessEqual(len(mid_chunk.raw_text), LONG_MARKDOWN_SECTION_MAX_CHARS + 200)
            self.assertIn("MID_FENCE_OK", mid_chunk.raw_text)
            vec_text, meta = _prepare_vector_text(mid_chunk.raw_text, max_chars=2048)
            self.assertIn("MID_ANCHOR_CHECKPOINT_9918", vec_text)
            self.assertFalse(bool(meta["truncated"]))
            lines = content.splitlines()
            extracted = "\n".join(lines[mid_chunk.line_start - 1 : mid_chunk.line_end])
            self.assertIn("MID_ANCHOR_CHECKPOINT_9918", extracted)
        finally:
            shutil.rmtree(vault)

    def test_unmodified_long_markdown_recovers_middle_after_explicit_rebuild(self) -> None:
        base = ROOT / ".tmp" / "parser_long_upgrade"
        if base.exists():
            shutil.rmtree(base)
        vault = base / "vault"
        data = base / "data"
        vault.mkdir(parents=True, exist_ok=True)
        note = vault / "guide.md"
        before = ["前置背景内容用于撑开长笔记体积。" * 12 for _ in range(20)]
        middle = "中段关键结论：MID_REBUILD_RECOVERY_TOKEN 位于文章正中央。"
        after = ["后续背景内容用于撑开长笔记体积。" * 12 for _ in range(20)]
        full_body = "\n\n".join([*before, middle, *after])
        note.write_text("\n\n".join(["# 指南", "## 长章", full_body]) + "\n", encoding="utf-8")
        paths = ensure_data_paths(str(data), str(vault))
        cfg = AppConfig(vault_path=str(vault), data_root=str(data), vector_backend="disabled")
        svc = OmniClipService(cfg, paths)
        try:
            # Simulate an existing DB built before secondary chunking (one unsplit chunk)
            stat = note.stat()
            from omniclip_rag.models import ChunkRecord, ParsedFile
            legacy_parsed = ParsedFile(
                vault_root=vault,
                absolute_path=note,
                relative_path="guide.md",
                title="guide",
                kind="markdown",
                chunks=[
                    ChunkRecord(
                        chunk_id="legacy-long-1",
                        source_path="guide.md",
                        kind="md_section",
                        block_id=None,
                        parent_chunk_id=None,
                        title="guide",
                        anchor="指南 > 长章",
                        raw_text=full_body,
                        position=0,
                        depth=1,
                        line_start=1,
                        line_end=len(note.read_text(encoding="utf-8").splitlines()),
                    )
                ],
                content_hash="legacy",
                mtime=stat.st_mtime,
                size=stat.st_size,
            )
            svc.store.replace_file(legacy_parsed)
            svc.store.update_rendered_chunks([("legacy-long-1", f"guide\n指南 > 长章\n{full_body}")])

            # Unmodified file has empty incremental diff, so old unsplit chunk remains truncated
            changed, deleted = _diff_snapshot(svc.store.fetch_file_manifest(), svc._snapshot())
            self.assertEqual((changed, deleted), ([], []))
            pre_vec, pre_meta = _prepare_vector_text(
                svc.store.fetch_chunk_row("legacy-long-1")["rendered_text"],
                max_chars=2048,
            )
            self.assertTrue(bool(pre_meta["truncated"]))
            self.assertNotIn("MID_REBUILD_RECOVERY_TOKEN", pre_vec)

            # Explicit rebuild splits unmodified file and restores middle-section visibility
            svc.rebuild_index()
            res = svc.query("MID_REBUILD_RECOVERY_TOKEN", limit=5, export_result=False)
            self.assertTrue(res.hits)
            vec_text, post_meta = _prepare_vector_text(res.hits[0].rendered_text, max_chars=2048)
            self.assertFalse(bool(post_meta["truncated"]))
            self.assertIn("MID_REBUILD_RECOVERY_TOKEN", vec_text)
        finally:
            svc.close()
            shutdown_logging()
            shutil.rmtree(base)

    def test_splitting_earlier_long_section_preserves_following_short_section_chunk_id(self) -> None:
        vault = ROOT / ".tmp" / "parser_stable_chunk_id"
        if vault.exists():
            shutil.rmtree(vault)
        vault.mkdir(parents=True, exist_ok=True)
        short_doc = vault / "note.md"
        long_doc_body = "\n\n".join(["前置段落用于触发超长切分。" * 15 for _ in range(12)])
        short_tail = "## 后续短节\n\n这段短节正文完全未改。"
        try:
            short_doc.write_text(f"# 标题\n\n## 前置章节\n\n短正文。\n\n{short_tail}\n", encoding="utf-8")
            parsed_before = parse_markdown_file(vault, short_doc)
            tail_before = [c for c in parsed_before.chunks if c.anchor.endswith("后续短节")][0]

            short_doc.write_text(f"# 标题\n\n## 前置章节\n\n{long_doc_body}\n\n{short_tail}\n", encoding="utf-8")
            parsed_after = parse_markdown_file(vault, short_doc)
            tail_after = [c for c in parsed_after.chunks if c.anchor.endswith("后续短节")][0]

            self.assertGreater(len(parsed_after.chunks), len(parsed_before.chunks))
            self.assertEqual(tail_after.chunk_id, tail_before.chunk_id)
            self.assertEqual(tail_after.anchor, tail_before.anchor)
        finally:
            shutil.rmtree(vault)

    def test_four_backtick_fence_ignores_inner_three_backtick_fence_and_hash_lines(self) -> None:
        vault = ROOT / ".tmp" / "parser_fence_nesting"
        if vault.exists():
            shutil.rmtree(vault)
        vault.mkdir(parents=True, exist_ok=True)
        note = vault / "fenced.md"
        note.write_text(
            "# 文档\n\n## 嵌套围栏\n\n"
            "````markdown\n"
            "外层说明\n"
            "```python\n"
            "# 这是代码注释不是标题\n"
            "print('ok')\n"
            "```\n"
            "# 依然在四反引号围栏内部\n"
            "````\n\n"
            "## 真正的下一节\n\n结尾正文。\n",
            encoding="utf-8",
        )
        try:
            parsed = parse_markdown_file(vault, note)
            anchors = [chunk.anchor for chunk in parsed.chunks]
            self.assertFalse(any("这是代码注释不是标题" in a or "依然在四反引号围栏内部" in a for a in anchors))
            fenced_chunk = [c for c in parsed.chunks if c.anchor == "文档 > 嵌套围栏"][0]
            self.assertIn("# 这是代码注释不是标题", fenced_chunk.raw_text)
            self.assertIn("# 依然在四反引号围栏内部", fenced_chunk.raw_text)
            self.assertIn("文档 > 真正的下一节", anchors)
        finally:
            shutil.rmtree(vault)

    def test_super_long_single_line_slices_hydrate_and_export_independently(self) -> None:
        base = ROOT / ".tmp" / "parser_single_line_e2e"
        if base.exists():
            shutil.rmtree(base)
        vault = base / "vault"
        data = base / "data"
        vault.mkdir(parents=True, exist_ok=True)
        long_line = (
            ("第一部分前缀说明用于测试超长单行。" * 55)
            + " KEYWORD_FIRST_HALF 位于第一片。"
            + ("中间连接文本。" * 130)
            + " KEYWORD_SECOND_HALF 位于第二片。"
            + ("末尾收尾文本。" * 35)
        )
        self.assertGreater(len(long_line), 2100)
        (vault / "single.md").write_text(f"# 单行笔记\n\n## 超长单行节\n\n{long_line}\n", encoding="utf-8")
        paths = ensure_data_paths(str(data), str(vault))
        cfg = AppConfig(vault_path=str(vault), data_root=str(data), vector_backend="disabled")
        svc = OmniClipService(cfg, paths)
        try:
            svc.rebuild_index()
            res = svc.query("超长单行节 KEYWORD_FIRST_HALF KEYWORD_SECOND_HALF", limit=5, export_result=False)
            self.assertGreaterEqual(len(res.hits), 2)
            displays = [hit.display_text for hit in res.hits]
            self.assertTrue(any("KEYWORD_FIRST_HALF" in d and "KEYWORD_SECOND_HALF" not in d for d in displays))
            self.assertTrue(any("KEYWORD_SECOND_HALF" in d and "KEYWORD_FIRST_HALF" not in d for d in displays))
            self.assertTrue(all(len(d) < len(long_line) for d in displays))
            context_body = "\n".join(line for line in res.context_text.splitlines() if not line.startswith("搜索词："))
            self.assertIn("KEYWORD_FIRST_HALF", context_body)
            self.assertIn("KEYWORD_SECOND_HALF", context_body)
        finally:
            svc.close()
            shutdown_logging()
            shutil.rmtree(base)


if __name__ == "__main__":
    unittest.main()
