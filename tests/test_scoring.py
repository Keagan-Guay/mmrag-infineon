"""Unit tests that need NO models, network or PDFs:  python project.py test"""
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mmrag_ext import scoring as S  # noqa: E402


class TestTokenAndChunk(unittest.TestCase):
    def test_tokenize(self):
        self.assertEqual(S.tokenize("650 V, 2.5 mΩ"), ["650", "v", "2.5", "m"])
        self.assertEqual(S.tokenize("R_DS(on)"), ["r", "ds", "on"])

    def test_chunk_short_page_is_one_chunk(self):
        self.assertEqual(S.chunk_words("a b c", size=90), ["a b c"])
        self.assertEqual(S.chunk_words(""), [""])

    def test_chunk_overlap_and_coverage(self):
        words = [f"w{i}" for i in range(200)]
        ch = S.chunk_words(" ".join(words), size=90, stride=60)
        self.assertTrue(all(len(c.split()) <= 90 for c in ch))
        self.assertEqual(ch[0].split()[0], "w0")
        self.assertIn("w199", ch[-1].split())


class TestBM25(unittest.TestCase):
    def setUp(self):
        docs = ["gate charge qg total", "thermal resistance junction case", "gate driver output current", "pfc boost inductor"]
        self.bm = S.BM25([S.tokenize(d) for d in docs])

    def test_exact_term_wins(self):
        s = self.bm.scores(S.tokenize("thermal resistance"))
        self.assertEqual(int(np.argmax(s)), 1)

    def test_unknown_terms_score_zero(self):
        self.assertTrue(np.all(self.bm.scores(["zzz"]) == 0))

    def test_rarer_term_weighs_more(self):
        s = self.bm.scores(["gate", "charge"])
        self.assertEqual(int(np.argmax(s)), 0)  # 'charge' is rarer than 'gate'


class TestFusion(unittest.TestCase):
    def test_minmax_matches_award_backend_source(self):
        """The award formula must be reproduced verbatim: compare against the frozen v1 source text."""
        src = (ROOT / "v1_award_version" / "backend.py").read_text(encoding="utf-8")
        self.assertIn("return ((x - lo) / (hi - lo)).astype(np.float32)", src)
        self.assertIn("(np.abs(x) / s).astype(np.float32) if s > 1e-12 else np.ones_like(x) / len(x)", src)
        x = np.array([1.0, 3.0, 2.0])
        np.testing.assert_allclose(S.minmax_scale(x), [0.0, 1.0, 0.5])
        np.testing.assert_allclose(S.minmax_scale(np.zeros(4)), np.ones(4) / 4)

    def test_weighted_fusion_5050_is_award_formula(self):
        a, b = np.array([0.1, 0.9, 0.5]), np.array([5.0, 1.0, 3.0])
        f = S.weighted_fusion([a, b], [0.5, 0.5])
        np.testing.assert_allclose(f, 0.5 * S.minmax_scale(a) + 0.5 * S.minmax_scale(b), rtol=1e-6)

    def test_ranks_and_rrf(self):
        s = np.array([0.2, 0.9, 0.5])
        self.assertEqual(S.ranks_from_scores(s).tolist(), [3, 1, 2])
        out = S.rrf([s, s[::-1]], k=60)
        self.assertAlmostEqual(out[1], 2 / 61)  # item 1 is rank 1 in both lists
        self.assertEqual(len(out), 3)

    def test_chunk_to_page_pooling(self):
        out = S.page_scores_from_chunks(np.array([0.1, 0.8, 0.3]), np.array([0, 0, 2]), 3)
        np.testing.assert_allclose(out, [0.8, 0.1, 0.3])


class TestMetrics(unittest.TestCase):
    def test_first_gold_rank(self):
        self.assertEqual(S.first_gold_rank(["a", "b", "c"], ["c", "b"]), 2)
        self.assertIsNone(S.first_gold_rank(["a"], ["z"]))

    def test_retrieval_metrics(self):
        m = S.retrieval_metrics([1, 3, None, 6])
        self.assertAlmostEqual(m["R@1"], 0.25)
        self.assertAlmostEqual(m["R@3"], 0.5)
        self.assertAlmostEqual(m["R@5"], 0.5)
        self.assertAlmostEqual(m["MRR"], (1 + 1 / 3 + 0 + 1 / 6) / 4)

    def test_bootstrap_ci_contains_mean_and_is_deterministic(self):
        v = [1, 0, 1, 1, 0, 1, 1, 1]
        lo, hi = S.bootstrap_ci(v, seed=1)
        self.assertLessEqual(lo, np.mean(v)); self.assertGreaterEqual(hi, np.mean(v))
        self.assertEqual((lo, hi), S.bootstrap_ci(v, seed=1))

    def test_paired_diff_zero_for_identical(self):
        d, lo, hi = S.paired_bootstrap_diff([1, 0, 1], [1, 0, 1])
        self.assertEqual((d, lo, hi), (0.0, 0.0, 0.0))


class TestRouter(unittest.TestCase):
    def test_routes(self):
        self.assertEqual(S.route_query("Which figure shows the safe operating area?"), "visual")
        self.assertEqual(S.route_query("What is the maximum drain-source voltage?"), "table")
        self.assertEqual(S.route_query("Explain why bootstrap diodes are used"), "text")


class TestAbstainAndFaith(unittest.TestCase):
    def test_threshold_separates(self):
        t, ba = S.best_threshold([0.8, 0.9, 0.7], [0.1, 0.2, 0.3])
        self.assertEqual(ba, 1.0)
        self.assertTrue(0.3 < t <= 0.7)
        self.assertTrue(S.abstain_decision(0.2, t)); self.assertFalse(S.abstain_decision(0.8, t))

    def test_auroc(self):
        self.assertEqual(S.auroc([2, 3], [0, 1]), 1.0)
        self.assertEqual(S.auroc([1], [1]), 0.5)

    def test_faithfulness(self):
        ctx = "The gate threshold is 3.5 V and RDS(on) is 16 mOhm at 25 C."
        self.assertTrue(S.faithfulness_check("It is 3.5 V.", ctx)["supported"])
        r = S.faithfulness_check("It is 4.1 V and 16 mOhm.", ctx)
        self.assertFalse(r["supported"]); self.assertEqual(r["unsupported_numbers"], ["4.1"])
        self.assertIsNone(S.faithfulness_check("No figures here.", ctx)["supported"])
        self.assertTrue(S.faithfulness_check("It is 3,50 V", "value 3.5 V")["supported"])


class TestAnswerHelpers(unittest.TestCase):
    def test_best_block_picks_overlapping_region(self):
        from mmrag_ext import answer
        page = {"blocks": [{"bbox": [0, 0, 1, 1], "text": "legal notice and trademarks"},
                           {"bbox": [5, 5, 9, 9], "text": "Gate threshold voltage VGS(th) 3.7 V typical"}]}
        self.assertEqual(answer.best_block(page, "what is the gate threshold voltage")["bbox"], [5, 5, 9, 9])
        self.assertIsNone(answer.best_block({"blocks": []}, "anything"))

    def test_groq_key_only_from_env(self):
        src = (ROOT / "mmrag_ext" / "answer.py").read_text(encoding="utf-8")
        self.assertIn('os.environ.get("GROQ_API_KEY")', src)


class TestBenchmarkFiles(unittest.TestCase):
    """Sanity of the committed benchmark definition (no PDFs needed)."""

    def setUp(self):
        self.q = json.loads((ROOT / "benchmark" / "questions.json").read_text(encoding="utf-8"))["questions"]
        self.src = json.loads((ROOT / "benchmark" / "sources.json").read_text(encoding="utf-8"))["documents"]

    def test_schema(self):
        ids = [x["id"] for x in self.q]
        self.assertEqual(len(ids), len(set(ids)))
        docs = {d["id"]: d["max_pages"] for d in self.src}
        for x in self.q:
            self.assertIn(x["split"], {"tune", "heldout"})
            self.assertIn(x["qtype"], {"text", "table", "figure", "unanswerable"})
            if x["qtype"] == "unanswerable":
                self.assertEqual(x["gold"], [])
            else:
                self.assertTrue(x["gold"])
                for g in x["gold"]:
                    self.assertIn(g["doc"], docs); self.assertTrue(1 <= g["page"] <= docs[g["doc"]])

    def test_no_document_straddles_splits(self):
        by_doc = {}
        for x in self.q:
            for g in x["gold"]:
                by_doc.setdefault(g["doc"], set()).add(x["split"])
        self.assertTrue(all(len(s) == 1 for s in by_doc.values()), by_doc)

    def test_sources_have_hashes(self):
        for d in self.src:
            self.assertEqual(len(d["sha256"]), 64); self.assertTrue(d["url"].startswith("https://"))


class TestV1Frozen(unittest.TestCase):
    def test_v1_hashes(self):
        import hashlib
        for line in (ROOT / "v1_award_version" / "SHA256SUMS.txt").read_text().splitlines():
            h, name = line.split(maxsplit=1)
            name = name.strip().lstrip("*")
            self.assertEqual(hashlib.sha256((ROOT / "v1_award_version" / name).read_bytes()).hexdigest(), h, name)

    def test_no_hardcoded_secret(self):
        for p in list(ROOT.glob("*.py")) + list((ROOT / "mmrag_ext").glob("*.py")) + list((ROOT / "v1_award_version").glob("*.py")):
            t = p.read_text(encoding="utf-8")
            self.assertNotIn("gsk_", t, p.name)
        self.assertIn('os.environ.get("GROQ_API_KEY")', (ROOT / "backend.py").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
