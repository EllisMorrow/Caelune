import unittest

from omniclip_rag.retrieval_policy import _score_fts_rank, build_query_profile, rank_candidates


class RetrievalPolicyTests(unittest.TestCase):
    def test_single_character_profile_disables_vector_and_expands_candidates(self) -> None:
        profile = build_query_profile('鞋', 15)
        self.assertEqual(profile.kind, 'single_char')
        self.assertFalse(profile.use_vector)
        self.assertGreaterEqual(profile.candidate_limit, 240)

    def test_concept_profile_keeps_vector_enabled(self) -> None:
        profile = build_query_profile('思维模型', 15)
        self.assertEqual(profile.kind, 'concept')
        self.assertTrue(profile.use_vector)
        self.assertGreaterEqual(profile.candidate_limit, 96)

    def test_natural_query_profile_prefers_balanced_retrieval(self) -> None:
        profile = build_query_profile('压力反应和识人模型有什么关系？', 15)
        self.assertEqual(profile.kind, 'natural_query')
        self.assertTrue(profile.use_vector)
        self.assertGreater(profile.rrf_weight, 0.8 - 0.01)

    def test_rank_candidates_uses_vector_support_without_overriding_direct_hit(self) -> None:
        rows = [
            {
                'chunk_id': 'direct',
                'title': '思维模型',
                'anchor': '思维模型',
                'source_path': 'pages/a.md',
                'rendered_text': '- 思维模型\n  - 定义',
                'fts_rank': 0.0,
                'like_hits': 3,
            },
            {
                'chunk_id': 'semantic',
                'title': '高度整合的思辨者',
                'anchor': '卓越的元认知与思维框架',
                'source_path': 'pages/b.md',
                'rendered_text': '- 学识（思维模型）和经验的结合',
                'fts_rank': None,
                'like_hits': 0,
            },
        ]
        profile = build_query_profile('思维模型', 15)
        hits = rank_candidates('思维模型', rows, {'semantic': 0.92}, profile)
        self.assertEqual(hits[0].chunk_id, 'direct')
        self.assertEqual(hits[1].chunk_id, 'semantic')
        self.assertIn('语义相似', hits[1].reason)

    def test_score_fts_rank_preserves_monotonic_order_for_negative_bm25(self) -> None:
        strong = _score_fts_rank(-18.0)
        medium = _score_fts_rank(-6.0)
        weak = _score_fts_rank(-1.2)
        self.assertGreater(strong, medium)
        self.assertGreater(medium, weak)
        self.assertGreater(weak, 0.0)
        self.assertLess(strong, 24.0)

    def test_chinese_natural_query_clears_threshold_and_filters_single_bigram_noise(self) -> None:
        query_mem = '如何降低向量建库内存峰值'
        profile_mem = build_query_profile(query_mem, 10)
        self.assertEqual(profile_mem.kind, 'natural_query')
        rows = [
            {
                'chunk_id': 'target',
                'title': '向量建库优化',
                'anchor': '向量建库内存峰值可通过减小批大小控制',
                'source_path': 'pages/opt.md',
                'rendered_text': '向量建库内存峰值可通过减小批大小控制',
                'fts_rank': -14.0,
                'like_hits': 0,
            },
            {
                'chunk_id': 'noise',
                'title': '日常随笔',
                'anchor': '采购清单',
                'source_path': 'pages/daily.md',
                'rendered_text': '今天看看内存条价格变化',
                'fts_rank': -2.0,
                'like_hits': 0,
            },
        ]
        hits = rank_candidates(query_mem, rows, {}, profile_mem)
        self.assertEqual([h.chunk_id for h in hits if h.score >= 35.0], ['target'])

        # Exact long-CJK unit match inside natural query must score cleanly above threshold too
        query_bp = '写库队列背压阈值怎么设置'
        profile_bp = build_query_profile(query_bp, 10)
        bp_rows = [
            {
                'chunk_id': 'bp',
                'title': '长文档技术指南',
                'anchor': '架构设计 (10/18)',
                'source_path': 'pages/guide.md',
                'rendered_text': '中段核心结论：写库队列背压阈值设为 0.95 可避免主线程空转',
                'fts_rank': -15.0,
                'like_hits': 0,
            }
        ]
        bp_hits = rank_candidates(query_bp, bp_rows, {}, profile_bp)
        self.assertTrue(bp_hits and bp_hits[0].score >= 35.0)


if __name__ == '__main__':
    unittest.main()
