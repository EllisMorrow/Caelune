from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from omniclip_rag.app_logging import shutdown_logging
from omniclip_rag.config import AppConfig, ensure_data_paths
from omniclip_rag.service import OmniClipService, _diff_snapshot
from omniclip_rag.storage import FTS_INDEX_VERSION, MetadataStore
from omniclip_rag.vector_index import _prepare_vector_text


def build_eval_vault(vault_dir: Path) -> None:
    pages = vault_dir / "pages"
    pages.mkdir(parents=True, exist_ok=True)

    # 1. Logseq outline note (includes the canonical CN recall & OOM cases)
    (pages / "向量建库优化.md").write_text(
        "\n".join([
            "tags:: 性能优化, 向量建库",
            "- 向量建库内存峰值可通过减小批大小控制",
            "  id:: 11111111-1111-4111-8111-111111111101",
            "  - 在低内存环境下限制写库队列容量与编码字符预算",
            "- CUDA OOM 修复与自动降级策略",
            "  id:: 11111111-1111-4111-8111-111111111102",
            "  - 当显卡显存不足时先将 batch_size 减半再清理缓存",
            "  - 若模型构造期失败则触发 cuda_oom_to_cpu 回退到 CPU 推理",
            "- 嵌入模型 bge-m3 与重排模型配置说明",
            "  - 默认向量模型为 BAAI/bge-m3，支持 1024 维归一化向量",
            "  - 向量化阶段每批文本上限受 item_char_limit 控制",
        ]) + "\n",
        encoding="utf-8",
    )

    # 2. Long Markdown note (~19,000 chars inside a single section + normal short sections)
    filler_paras_before = [
        f"第 {i} 段背景铺垫：本段描述桌面端本地知识库在常规索引流程中的文件扫描、编码转换与日志轮转细节，用于模拟长篇笔记的上下文体积，不包含目标故障锚点。" * 4
        for i in range(1, 22)
    ]
    middle_block = (
        "中段核心结论：写库队列背压阈值设为 0.95 可避免主线程空转，同时配合 MID_ANCHOR_WAL_CHECKPOINT 周期性刷盘防止数据丢失。\n\n"
        "```python\n"
        "def recover_pipeline_stall(cooldown_seconds: float, shrink_ratio: float) -> float:\n"
        "    # 流水线拥塞恢复需要结合冷却窗口与批大小衰减\n"
        "    return max(cooldown_seconds * shrink_ratio, 0.25)\n"
        "```\n\n"
        "中段补充实验：当单节文本超过一千二百字符时，如果只截取首尾两端，中间的异步调度参数与异常堆栈就会彻底不可见。"
    )
    filler_paras_after = [
        f"第 {i} 段后续记录：这里汇总日常接口兼容性、Windows 路径规范化与界面提示文案调整，同样不重复中段实验结论。" * 4
        for i in range(22, 43)
    ]
    long_md = "\n\n".join([
        "# 长文档技术指南",
        "## 简介与日常入口",
        "本指南整理桌面应用在长笔记解析、存储校验和故障排查中的实战记录。",
        "## 架构设计与长篇排查记录",
        *filler_paras_before,
        middle_block,
        *filler_paras_after,
        "尾段补充：软件强制重启前必须落盘状态文件并校验校验和。",
        "## 常见边界与特殊符号",
        "测试特殊字符转义场景：100%_test 字面量匹配、UTF-8 BOM 跳过、以及只读目录保护机制。",
    ])
    (pages / "长文档技术指南.md").write_text(long_md + "\n", encoding="utf-8")

    # 3. Parameter-sensitive near-duplicate blocks & Logseq tree
    (pages / "参数对比实验.md").write_text(
        "\n".join([
            "- 批处理参数对比实验记录",
            "  - 批处理参数对比实验 A：在 Windows RTX 4060 环境跑向量建库时，设置 batch_size=8 可将显存峰值稳定在 2.1GB，建议开启自适应降批",
            "  - 批处理参数对比实验 B：在 Windows RTX 4060 环境跑向量建库时，设置 batch_size=64 会导致显存峰值飙升到 7.8GB，建议关闭大批量预分配",
            "- 鞋子记录",
            "  - 棕色鞋",
            "    - 20260219 9000步",
            "  - 白鞋",
            "    - 20250228 7000步最跟部已经磨开",
            "- 冷启动预热对比",
            "  - 方案甲：开启延迟预热且阈值 8GB 时，低配笔记本直接跳过后台加载",
            "  - 方案乙：关闭延迟预热且不限制内存时，开机即加载大模型导致卡顿",
        ]) + "\n",
        encoding="utf-8",
    )

    # 4. Standard Markdown + BM25 field priority + incremental & ref notes
    (pages / "检索架构笔记.md").write_text(
        "\n\n".join([
            "# 检索架构笔记",
            "## 思维模型",
            "思维模型帮助我们在复杂工程问题中快速定位第一性原理，避免盲目堆砌补丁。",
            "## 混合召回与 BM25 权重",
            "SQLite FTS5 通过 bm25 函数对标题、语义路径和渲染正文分别加权，确保标题直接命中时排在正文偶发命中前面。",
            "## 增量更新快照机制",
            "增量更新通过对比文件 mtime 与 size 决定是否重新解析，未改动的文件在普通增量扫描中不会重新切块。",
            "## 双链引用示例",
            "引用之前的结论：((11111111-1111-4111-8111-111111111101)) 并且补充跨页说明。",
        ]) + "\n",
        encoding="utf-8",
    )

    # 5. Title vs body priority test notes
    (pages / "增量缓存清理.md").write_text(
        "# 增量缓存清理\n\n## 操作步骤\n\n清理过期临时目录后重新核对磁盘剩余空间。\n",
        encoding="utf-8",
    )
    (pages / "随手杂记.md").write_text(
        "# 随手杂记\n\n## 备忘录\n\n今天顺便提了一下增量缓存清理这个词，但这段其实只是在记录周末买菜清单和电影排片。\n",
        encoding="utf-8",
    )

    # 6. Distractors (share partial words, must NOT trigger no-answer false positives)
    (pages / "日常干扰笔记.md").write_text(
        "\n\n".join([
            "# 日常干扰笔记",
            "## 读书摘录",
            "今天思考了系统工程的边界问题，如何保持专注、减少焦虑，以及在周末整理书架和咖啡豆研磨刻度。",
            "## 硬件采购清单",
            "对比了几款固态硬盘和机箱风扇的噪音曲线，内存条暂时不急着加装，先观察日常办公负载。",
            "## 向量几何复习",
            "高中数学里的平面向量点积和投影公式复习，包括三角形重心性质与坐标系旋转变换。",
        ]) + "\n",
        encoding="utf-8",
    )

    # 7. Holdout-specific source notes
    (pages / "独立验收笔记.md").write_text(
        "\n\n".join([
            "# 独立验收笔记",
            "## 运行时校验与修复",
            "打包版桌面程序通过清单文件校验 wheel 的 SHA256 哈希，确保离线安装依赖时不发生版本漂移。",
            "## 剪贴板导出脱敏",
            "导出上下文包时默认启用核心脱敏规则，会自动遮蔽 GitHub Token 和私钥片段防止泄露。",
            "## 并发写库锁冲突排查",
            "SQLite 开启 WAL 模式并设置五秒忙等待超时，防止后台监听线程与查询进程同时读库报错。",
            "## 界面缩放与主题配置",
            "支持从百分之八十到百分之两百的界面缩放比例，以及深色、护眼棕和石墨灰等多种主题切换。",
        ]) + "\n",
        encoding="utf-8",
    )


DEV_QUERIES = [
    {"id": "dev_cn_nl_1", "cat": "cn_nl", "query": "如何降低向量建库内存峰值", "expect_substrings": ["向量建库内存峰值可通过减小批大小控制"], "expect_source": "向量建库优化.md"},
    {"id": "dev_cn_nl_2", "cat": "cn_nl", "query": "显卡显存不足时怎么自动降级", "expect_substrings": ["batch_size 减半", "cuda_oom_to_cpu"], "expect_source": "向量建库优化.md"},
    {"id": "dev_cn_nl_3", "cat": "cn_nl", "query": "增量更新如何判断文件有没有改动", "expect_substrings": ["mtime 与 size"], "expect_source": "检索架构笔记.md"},
    {"id": "dev_cn_nl_4", "cat": "cn_nl", "query": "强制重启软件之前要注意什么", "expect_substrings": ["尾段补充：软件强制重启前必须落盘状态文件"], "expect_source": "长文档技术指南.md"},
    {"id": "dev_cn_nl_5", "cat": "cn_nl", "query": "为什么标题直接命中应该排在正文前面", "expect_substrings": ["bm25 函数对标题、语义路径和渲染正文"], "expect_source": "检索架构笔记.md"},
    {"id": "dev_cn_short_1", "cat": "cn_short", "query": "内存", "expect_substrings": ["向量建库内存峰值可通过减小批大小控制"], "expect_source": "向量建库优化.md"},
    {"id": "dev_cn_short_2", "cat": "cn_short", "query": "思维模型", "expect_substrings": ["第一性原理"], "expect_source": "检索架构笔记.md"},
    {"id": "dev_cn_short_3", "cat": "cn_short", "query": "显存", "expect_substrings": ["batch_size"], "expect_source": None},
    {"id": "dev_cn_short_4", "cat": "cn_short", "query": "增", "expect_substrings": ["增量"], "expect_source": None},
    {"id": "dev_mixed_1", "cat": "cn_en_code", "query": "OOM 修复", "expect_substrings": ["CUDA OOM 修复"], "expect_source": "向量建库优化.md"},
    {"id": "dev_mixed_2", "cat": "cn_en_code", "query": "cuda_oom_to_cpu 回退", "expect_substrings": ["cuda_oom_to_cpu"], "expect_source": "向量建库优化.md"},
    {"id": "dev_mixed_3", "cat": "cn_en_code", "query": "bge-m3 向量维度", "expect_substrings": ["1024 维"], "expect_source": "向量建库优化.md"},
    {"id": "dev_mixed_4", "cat": "cn_en_code", "query": "100%_test 字面量", "expect_substrings": ["100%_test"], "expect_source": "长文档技术指南.md"},
    {"id": "dev_bm25_1", "cat": "bm25_rank", "query": "增量缓存清理", "expect_top1_source": "增量缓存清理.md", "expect_substrings": ["清理过期临时目录"], "expect_source": "增量缓存清理.md"},
    {"id": "dev_long_1", "cat": "long_md", "query": "写库队列背压阈值怎么设置", "expect_substrings": ["0.95"], "expect_source": "长文档技术指南.md", "check_vector_visible": "0.95"},
    {"id": "dev_long_2", "cat": "long_md", "query": "MID_ANCHOR_WAL_CHECKPOINT", "expect_substrings": ["MID_ANCHOR_WAL_CHECKPOINT"], "expect_source": "长文档技术指南.md", "check_vector_visible": "MID_ANCHOR_WAL_CHECKPOINT"},
    {"id": "dev_long_3", "cat": "long_md", "query": "流水线拥塞恢复冷却窗口", "expect_substrings": ["recover_pipeline_stall"], "expect_source": "长文档技术指南.md", "check_vector_visible": "recover_pipeline_stall"},
    {"id": "dev_dedupe_1", "cat": "dedupe_pair", "query": "Windows RTX 4060 batch_size 显存峰值", "expect_all_substrings": ["batch_size=8", "batch_size=64"], "expect_source": "参数对比实验.md"},
    {"id": "dev_dedupe_2", "cat": "dedupe_pair", "query": "延迟预热 内存 卡顿 方案", "expect_all_substrings": ["方案甲", "方案乙"], "expect_source": "参数对比实验.md"},
    {"id": "dev_logseq_1", "cat": "logseq", "query": "棕色鞋 白鞋 步数", "expect_substrings": ["9000步", "7000步"], "expect_source": "参数对比实验.md"},
    {"id": "dev_noans_1", "cat": "no_answer", "query": "区块链智能合约部署流程", "expect_no_answer": True},
    {"id": "dev_noans_2", "cat": "no_answer", "query": "如何用向量模型预测明天股票涨跌", "expect_no_answer": True},
    {"id": "dev_noans_3", "cat": "no_answer", "query": "内存条超频时序电压怎么调", "expect_no_answer": True},
    {"id": "dev_noans_4", "cat": "no_answer", "query": "法式可颂面包发酵温度与时间", "expect_no_answer": True},
    {"id": "dev_noans_5", "cat": "no_answer", "query": "Kubernetes Pod 探针重启策略", "expect_no_answer": True},
]

HOLDOUT_QUERIES = [
    {"id": "hold_cn_nl_1", "cat": "cn_nl", "query": "如何通过哈希校验防止依赖版本漂移", "expect_substrings": ["SHA256"], "expect_source": "独立验收笔记.md"},
    {"id": "hold_cn_nl_2", "cat": "cn_nl", "query": "导出上下文时如何防止密钥泄露", "expect_substrings": ["Token", "私钥"], "expect_source": "独立验收笔记.md"},
    {"id": "hold_cn_nl_3", "cat": "cn_nl", "query": "并发读写数据库怎么避免锁冲突报错", "expect_substrings": ["WAL 模式"], "expect_source": "独立验收笔记.md"},
    {"id": "hold_cn_nl_4", "cat": "cn_nl", "query": "界面缩放比例范围支持多少", "expect_substrings": ["百分之八十到百分之两百"], "expect_source": "独立验收笔记.md"},
    {"id": "hold_cn_nl_5", "cat": "cn_nl", "query": "低内存条件下写库队列和编码字符有什么限制", "expect_substrings": ["写库队列容量与编码字符预算"], "expect_source": "向量建库优化.md"},
    {"id": "hold_cn_nl_6", "cat": "cn_nl", "query": "为什么未改动的长笔记普通增量更新不会重新切块", "expect_substrings": ["mtime 与 size"], "expect_source": "检索架构笔记.md"},
    {"id": "hold_cn_short_1", "cat": "cn_short", "query": "脱敏", "expect_substrings": ["核心脱敏规则"], "expect_source": "独立验收笔记.md"},
    {"id": "hold_cn_short_2", "cat": "cn_short", "query": "缩放", "expect_substrings": ["界面缩放"], "expect_source": "独立验收笔记.md"},
    {"id": "hold_cn_short_3", "cat": "cn_short", "query": "批大小", "expect_substrings": ["批大小"], "expect_source": None},
    {"id": "hold_mixed_1", "cat": "cn_en_code", "query": "SHA256 wheel 离线安装", "expect_substrings": ["SHA256"], "expect_source": "独立验收笔记.md"},
    {"id": "hold_mixed_2", "cat": "cn_en_code", "query": "SQLite WAL 超时", "expect_substrings": ["WAL 模式"], "expect_source": "独立验收笔记.md"},
    {"id": "hold_mixed_3", "cat": "cn_en_code", "query": "UTF-8 BOM 跳过", "expect_substrings": ["UTF-8 BOM"], "expect_source": "长文档技术指南.md"},
    {"id": "hold_long_1", "cat": "long_md", "query": "单节超过一千二百字符只截取首尾会怎样", "expect_substrings": ["异步调度参数与异常堆栈就会彻底不可见"], "expect_source": "长文档技术指南.md", "check_vector_visible": "异步调度参数与异常堆栈"},
    {"id": "hold_long_2", "cat": "long_md", "query": "批大小衰减与冷却窗口函数", "expect_substrings": ["recover_pipeline_stall"], "expect_source": "长文档技术指南.md", "check_vector_visible": "recover_pipeline_stall"},
    {"id": "hold_dedupe_1", "cat": "dedupe_pair", "query": "显存峰值 2.1GB 和 7.8GB", "expect_all_substrings": ["2.1GB", "7.8GB"], "expect_source": "参数对比实验.md"},
    {"id": "hold_noans_1", "cat": "no_answer", "query": "如何训练大语言模型强化学习奖励函数", "expect_no_answer": True},
    {"id": "hold_noans_2", "cat": "no_answer", "query": "SQLite 跨数据库分布式事务两阶段提交", "expect_no_answer": True},
    {"id": "hold_noans_3", "cat": "no_answer", "query": "笔记本电脑蓝牙耳机断连怎么排查", "expect_no_answer": True},
    {"id": "hold_noans_4", "cat": "no_answer", "query": "Python 异步爬虫代理池自动切换实现", "expect_no_answer": True},
    {"id": "hold_noans_5", "cat": "no_answer", "query": "家庭咖啡机萃取压力参数设置标准", "expect_no_answer": True},
]


def _hit_text(hit) -> str:
    return "\n".join([
        str(getattr(hit, "title", "") or ""),
        str(getattr(hit, "anchor", "") or ""),
        str(getattr(hit, "display_text", "") or ""),
        str(getattr(hit, "rendered_text", "") or ""),
    ])


def evaluate_queries(service: OmniClipService, queries: list[dict[str, object]], *, threshold: float = 35.0, limit: int = 10) -> dict[str, object]:
    details: list[dict[str, object]] = []
    answerable_total = 0
    hit_at_1 = 0
    hit_at_5 = 0
    hit_at_10 = 0
    no_answer_total = 0
    no_answer_fp = 0
    by_cat: dict[str, dict[str, int]] = {}

    for spec in queries:
        q = str(spec["query"])
        cat = str(spec["cat"])
        cat_stats = by_cat.setdefault(cat, {"total": 0, "passed": 0})
        cat_stats["total"] += 1

        res = service.query(q, limit=limit, export_result=False, score_threshold=threshold)
        hits = list(res.hits)
        top_scores = [round(h.score, 2) for h in hits[:5]]

        if spec.get("expect_no_answer"):
            no_answer_total += 1
            passed = len(hits) == 0
            if not passed:
                no_answer_fp += 1
            if passed:
                cat_stats["passed"] += 1
            details.append({
                "id": spec["id"],
                "cat": cat,
                "query": q,
                "passed": passed,
                "hit_count": len(hits),
                "top_scores": top_scores,
                "top_sources": [h.source_path for h in hits[:3]],
            })
            continue

        answerable_total += 1
        expect_src = spec.get("expect_source")
        expect_top1_src = spec.get("expect_top1_source")
        expect_subs = [str(s) for s in spec.get("expect_substrings", ())]
        expect_all_subs = [str(s) for s in spec.get("expect_all_substrings", ())]
        check_vec = str(spec.get("check_vector_visible") or "")

        matched_rank = None
        if expect_all_subs:
            combined_top10 = "\n".join(_hit_text(h) for h in hits[:10])
            if all(sub in combined_top10 for sub in expect_all_subs):
                ranks = []
                for sub in expect_all_subs:
                    for idx, h in enumerate(hits[:10], start=1):
                        if sub in _hit_text(h) and (not expect_src or str(expect_src) in h.source_path):
                            ranks.append(idx)
                            break
                if len(ranks) == len(expect_all_subs):
                    matched_rank = max(ranks)
        else:
            for idx, h in enumerate(hits[:10], start=1):
                txt = _hit_text(h)
                src_ok = (not expect_src) or (str(expect_src) in h.source_path)
                sub_ok = all(sub in txt for sub in expect_subs)
                if src_ok and sub_ok:
                    if check_vec:
                        vec_text, _meta = _prepare_vector_text(h.rendered_text, max_chars=2048)
                        if check_vec not in vec_text:
                            continue
                    matched_rank = idx
                    break

        top1_ok = True
        if expect_top1_src:
            top1_ok = bool(hits) and (str(expect_top1_src) in hits[0].source_path)

        passed = (matched_rank is not None) and top1_ok
        if passed:
            cat_stats["passed"] += 1
            hit_at_10 += 1
            if matched_rank <= 5:
                hit_at_5 += 1
            if matched_rank == 1:
                hit_at_1 += 1

        details.append({
            "id": spec["id"],
            "cat": cat,
            "query": q,
            "passed": passed,
            "matched_rank": matched_rank,
            "top1_ok": top1_ok,
            "hit_count": len(hits),
            "top_scores": top_scores,
            "top_sources": [h.source_path for h in hits[:3]],
            "top_reasons": [h.reason for h in hits[:3]],
        })

    return {
        "summary": {
            "answerable_total": answerable_total,
            "hit_at_1": hit_at_1,
            "hit_at_5": hit_at_5,
            "hit_at_10": hit_at_10,
            "no_answer_total": no_answer_total,
            "no_answer_fp": no_answer_fp,
            "by_cat": by_cat,
        },
        "details": details,
    }


def verify_upgrade_and_audit_paths() -> dict[str, object]:
    """Verify pre-v2 DB backfill, legacy writeback dirty healing, long-MD rebuild, and long single-line display."""
    report: dict[str, object] = {}

    with tempfile.TemporaryDirectory(prefix="caelune_eval_upgrade_") as tmp_dir:
        tmp_path = Path(tmp_dir)

        # 1. Pre-v2 DB auto-backfill + legacy writeback dirty-trigger healing
        db_path = tmp_path / "legacy.sqlite3"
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
        legacy_text = "向量建库内存峰值可通过减小批大小控制"
        conn.execute(
            "INSERT INTO files (source_path, kind, title, page_properties_json, content_hash, mtime, size) VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("legacy.md", "logseq", "向量建库优化", "{}", "h1", 1.0, 10),
        )
        conn.execute(
            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("legacy-1", "legacy.md", "logseq_block", None, None, "向量建库优化", "向量建库优化", legacy_text, legacy_text, "{}", 0, 0, 1, 1),
        )
        conn.execute(
            "INSERT INTO chunks_fts (chunk_id, title, anchor, rendered_text) VALUES (?, ?, ?, ?)",
            ("legacy-1", "向量建库优化", "向量建库优化", legacy_text),
        )
        conn.commit()
        conn.close()

        store = MetadataStore(db_path)
        try:
            backfill_rows = store.search_candidates("如何降低向量建库内存峰值", 10)
            ver = store.connection.execute("SELECT value FROM store_meta WHERE key = 'fts_index_version'").fetchone()["value"]
            dirty_after_open = store.connection.execute("SELECT value FROM store_meta WHERE key = 'fts_dirty'").fetchone()["value"]
        finally:
            store.close()

        # Simulate an older binary writing raw text back to chunks + chunks_fts
        legacy_writer = sqlite3.connect(db_path)
        updated_text = "显存压缩缓存可通过调整批处理阈值稳定"
        legacy_writer.execute("UPDATE chunks SET rendered_text = ? WHERE chunk_id = 'legacy-1'", (updated_text,))
        legacy_writer.execute("DELETE FROM chunks_fts WHERE chunk_id = 'legacy-1'")
        legacy_writer.execute(
            "INSERT INTO chunks_fts (chunk_id, title, anchor, rendered_text) VALUES (?, ?, ?, ?)",
            ("legacy-1", "向量建库优化", "向量建库优化", updated_text),
        )
        dirty_after_legacy_write = legacy_writer.execute("SELECT value FROM store_meta WHERE key = 'fts_dirty'").fetchone()[0]
        legacy_writer.commit()
        legacy_writer.close()

        healed_store = MetadataStore(db_path)
        try:
            healed_rows = healed_store.search_candidates("怎么调整批处理阈值稳定显存缓存", 10)
            dirty_after_heal = healed_store.connection.execute("SELECT value FROM store_meta WHERE key = 'fts_dirty'").fetchone()["value"]

            # Interleaved test: add a second chunk while `healed_store` is open, let legacy
            # writer touch chunk `legacy-1`, then incrementally update only `legacy-2`.
            healed_store.connection.execute(
                "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("legacy-2", "legacy.md", "logseq_block", None, None, "向量建库优化", "辅助节点", "旧辅助内容", "旧辅助内容", "{}", 1, 0, 2, 2),
            )
            healed_store.connection.commit()
            healed_store.update_rendered_chunks([("legacy-2", "辅助节点初始内容")])

            interleaved_legacy = sqlite3.connect(db_path)
            interleaved_text = "多轮检索噪声可通过限制二元词上限控制"
            interleaved_legacy.execute("UPDATE chunks SET rendered_text = ? WHERE chunk_id = 'legacy-1'", (interleaved_text,))
            interleaved_legacy.execute("DELETE FROM chunks_fts WHERE chunk_id = 'legacy-1'")
            interleaved_legacy.execute(
                "INSERT INTO chunks_fts (chunk_id, title, anchor, rendered_text) VALUES (?, ?, ?, ?)",
                ("legacy-1", "向量建库优化", "向量建库优化", interleaved_text),
            )
            interleaved_legacy.commit()
            interleaved_legacy.close()

            healed_store.update_rendered_chunks([("legacy-2", "辅助节点增量更新内容")])
            dirty_after_interleaved = healed_store.connection.execute("SELECT value FROM store_meta WHERE key = 'fts_dirty'").fetchone()["value"]
            interleaved_rows = healed_store.search_candidates("怎么限制二元词上限控制检索噪声", 10)
        finally:
            healed_store.close()

        report["old_db_and_legacy_writeback"] = {
            "fts_index_version": ver,
            "dirty_after_open": dirty_after_open,
            "backfill_hits": len(backfill_rows),
            "dirty_after_legacy_write": dirty_after_legacy_write,
            "dirty_after_heal": dirty_after_heal,
            "healed_hits": len(healed_rows),
            "dirty_after_interleaved_inc_update": dirty_after_interleaved,
            "interleaved_healed_hits": len(interleaved_rows),
        }

        # 2. Unmodified long-Markdown rebuild recovery + ~2,200-char single-line end-to-end path
        vault_dir = tmp_path / "vault"
        data_dir = tmp_path / "data"
        vault_dir.mkdir(parents=True, exist_ok=True)
        single_line_body = (
            ("第一段长单行前缀背景描述用于拉长字符偏移。" * 45)
            + " SINGLE_LINE_KEY_ALPHA 位于前半段核心说明。"
            + ("中间填充文本不重复关键标记。" * 70)
            + " SINGLE_LINE_KEY_BETA 位于后半段补充结论。"
            + ("末尾收束描述文本。" * 20)
        )
        assert len(single_line_body) > 2100
        (vault_dir / "single_line.md").write_text(f"# 单行长文\n\n## 超长单行章节\n\n{single_line_body}\n", encoding="utf-8")

        paths = ensure_data_paths(str(data_dir), str(vault_dir))
        cfg = AppConfig(vault_path=str(vault_dir), data_root=str(data_dir), vector_backend="disabled")
        svc = OmniClipService(cfg, paths)
        try:
            svc.rebuild_index()
            res_alpha = svc.query("SINGLE_LINE_KEY_ALPHA", limit=5, export_result=False)
            res_beta = svc.query("SINGLE_LINE_KEY_BETA", limit=5, export_result=False)
            res_both = svc.query("超长单行章节 SINGLE_LINE_KEY_ALPHA SINGLE_LINE_KEY_BETA", limit=5, export_result=False)
            alpha_display = res_alpha.hits[0].display_text if res_alpha.hits else ""
            beta_display = res_beta.hits[0].display_text if res_beta.hits else ""
            both_displays = [hit.display_text for hit in res_both.hits]
            context_body = "\n".join(
                line for line in res_both.context_text.splitlines() if not line.startswith("搜索词：")
            )
            report["single_line_2200_path"] = {
                "line_chars": len(single_line_body),
                "alpha_hits": len(res_alpha.hits),
                "beta_hits": len(res_beta.hits),
                "both_query_hits": len(res_both.hits),
                "alpha_display_chars": len(alpha_display),
                "beta_display_chars": len(beta_display),
                "alpha_excludes_beta": ("SINGLE_LINE_KEY_BETA" not in alpha_display) if alpha_display else False,
                "beta_excludes_alpha": ("SINGLE_LINE_KEY_ALPHA" not in beta_display) if beta_display else False,
                "both_distinct_displays": (
                    len(both_displays) >= 2
                    and any("SINGLE_LINE_KEY_ALPHA" in txt and "SINGLE_LINE_KEY_BETA" not in txt for txt in both_displays)
                    and any("SINGLE_LINE_KEY_BETA" in txt and "SINGLE_LINE_KEY_ALPHA" not in txt for txt in both_displays)
                ),
                "context_body_has_both": ("SINGLE_LINE_KEY_ALPHA" in context_body and "SINGLE_LINE_KEY_BETA" in context_body),
            }
        finally:
            svc.close()
            shutdown_logging()

    return report


def run_benchmark(*, include_holdout: bool = False, verify_upgrade: bool = False, output_path: Path | None = None) -> None:
    with tempfile.TemporaryDirectory(prefix="caelune_eval_bench_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        vault_dir = tmp_path / "vault"
        data_dir = tmp_path / "data"
        build_eval_vault(vault_dir)
        paths = ensure_data_paths(str(data_dir), str(vault_dir))
        cfg = AppConfig(vault_path=str(vault_dir), data_root=str(data_dir), vector_backend="disabled")
        svc = OmniClipService(cfg, paths)
        try:
            index_stats = svc.rebuild_index()
            dev_eval = evaluate_queries(svc, DEV_QUERIES)
            payload: dict[str, object] = {
                "index_stats": index_stats,
                "dev": dev_eval,
            }
            if include_holdout:
                payload["holdout"] = evaluate_queries(svc, HOLDOUT_QUERIES)
        finally:
            svc.close()
            shutdown_logging()

    if verify_upgrade:
        payload["upgrade_and_audit_checks"] = verify_upgrade_and_audit_paths()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== DEV SUMMARY ===")
    print(json.dumps(dev_eval["summary"], ensure_ascii=False, indent=2))
    for item in dev_eval["details"]:
        mark = "PASS" if item["passed"] else "FAIL"
        print(f"  [{mark}] {item['id']} ({item['cat']}) q={item['query']!r} rank={item.get('matched_rank')} hits={item['hit_count']} scores={item['top_scores']}")

    if include_holdout:
        holdout_eval = payload["holdout"]
        print("=== HOLDOUT SUMMARY ===")
        print(json.dumps(holdout_eval["summary"], ensure_ascii=False, indent=2))  # type: ignore[index]
        for item in holdout_eval["details"]:  # type: ignore[index]
            mark = "PASS" if item["passed"] else "FAIL"
            print(f"  [{mark}] {item['id']} ({item['cat']}) q={item['query']!r} rank={item.get('matched_rank')} hits={item['hit_count']} scores={item['top_scores']}")

    if verify_upgrade:
        print("=== UPGRADE & AUDIT CHECKS ===")
        print(json.dumps(payload["upgrade_and_audit_checks"], ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible Batch 1 retrieval evaluation for Caelune.")
    parser.add_argument("--holdout", action="store_true", help="Also run the frozen 20-query holdout set.")
    parser.add_argument("--verify-upgrade", action="store_true", help="Verify pre-v2 DB backfill, legacy writeback healing, and ~2200-char single-line display.")
    parser.add_argument("--output", default="", help="Optional JSON output path.")
    args = parser.parse_args()
    output_path = Path(args.output).resolve() if str(args.output).strip() else None
    run_benchmark(include_holdout=args.holdout, verify_upgrade=args.verify_upgrade, output_path=output_path)


if __name__ == "__main__":
    main()
