"""Verify the published experiment and opt-in generation without downloading weights."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "demo")]
import config
import llm
import eval as original_eval

with patch.object(config, "CHROMA_DIR"), patch.object(config, "CHUNKS_FILE"):
    import lab


class DemoTests(unittest.TestCase):
    def test_unique_record_ids_and_pinned_sources(self):
        records = lab.load("records.json")
        self.assertEqual(len(records), len(lab.corpus()))
        for d in records:
            self.assertRegex(d["url"], r"^https://github.com/noah-white-python/legal-sft-dataset/blob/[a-f0-9]{40}/[^#]+#L\d+(-L\d+)?$")

    def test_demo_snapshot_matches_inputs(self):
        snap = lab.load("benchmark.json")
        self.assertEqual(lab.digest(), snap["digest"])
        self.assertEqual(lab.load("cases.json"), [
            {k: row[k] for k in ("question", "type", "expected")} for row in snap["rows"]
        ])
        raw = (ROOT / "demo/index.html").read_text(encoding="utf-8")
        bundle = json.loads(raw.split('<script id="bundle" type="application/json">')[1].split("</script>")[0])
        self.assertEqual(bundle["docs"], lab.load("records.json"))
        self.assertEqual(bundle["report"], snap)
        other = lab.load("challenge_results.json")
        self.assertEqual(bundle["challenge"], other)
        self.assertEqual(lab.digest("challenge.json"), other["digest"])
        self.assertEqual(lab.load("challenge.json"), [
            {k: row[k] for k in ("question", "type", "expected", "reason")} for row in other["rows"]
        ])
        self.assertEqual(bundle["measures"], lab.load("measure_rules.json"))
        self.assertEqual(bundle["depth"], lab.load("depth.json")["summary"])
        self.assertEqual(bundle["challengeDepth"], lab.load("challenge_depth.json")["summary"])

    def test_results_recomputed_from_rankings(self):
        for name in ("benchmark.json", "challenge_results.json"):
            with self.subTest(name=name):
                self.check_report(lab.load(name))

    def test_requested_statistic_requires_support(self):
        question = "平均值和中位数一样吗？"
        self.assertEqual(lab.missing_measure(question, ["平均值为 16。"]), "分位统计")
        self.assertIsNone(lab.missing_measure(question, ["中位数和平均值都是 16。"]))
        self.assertIsNone(lab.missing_measure("本月花费多少钱？", ["共花费 130 元。"]))
        self.assertEqual(lab.missing_measure("有几次误删？", ["去重移除 500 条。"]), "质量评估指标")

    def test_candidate_depth_experiment(self):
        self.check_depth("depth.json", "cases.json")
        self.check_depth("challenge_depth.json", "challenge.json")

    def check_depth(self, filename, inputs):
        import depth
        runs = lab.load(filename)
        self.assertEqual(runs["digest"], lab.digest(inputs))
        for budget in ("5", "10", "20"):
            rows = runs["rows"][budget]
            self.assertEqual(depth.summarize(rows), runs["summary"][budget])
            self.assertEqual([r["question"] for r in rows], [c["question"] for c in lab.load(inputs)])
            for row in rows:
                ranks = [i for i, doc in enumerate(row["top"], 1) if doc in row["expected"]]
                self.assertEqual(row["rank"], min(ranks,default=None))

    def check_report(self, snap):
        ids = {d["id"] for d in lab.load("records.json")}
        for mode in lab.MODES:
            for row in snap["rows"]:
                top = row["top"][mode]
                self.assertTrue(set(top) <= ids and set(row["expected"]) <= ids)
                self.assertEqual(len(top), len(set(top)))
                self.assertLessEqual(len(top), 5)
                hits = [top.index(i)+1 for i in row["expected"] if i in top]
                self.assertEqual(min(hits, default=None), row["ranks"][mode])
            self.assertEqual(lab.metrics(snap["rows"], mode), snap["summary"][mode])
        skipped = [r for r in snap["rows"] if r["bestScore"] is None or r["bestScore"] < snap["threshold"]]
        self.assertEqual(sum(bool(r["expected"]) for r in skipped), snap["falseRejections"])
        self.assertEqual(sum(not r["expected"] for r in skipped), snap["rejected"])

    @patch.object(llm, "verify_answer", return_value={"supported": True})
    @patch.object(llm, "answer_stream", return_value=["答", "案 [1]"])
    def test_model_only_on_explicit_request_and_with_evidence(self, generate, verify):
        pipe = Mock()
        chunk = {"source": "foo.md", "rerank_score": 0.99}
        pipe.retrieve.return_value = [chunk]
        local = lab.retrieve(pipe, "q")
        self.assertIsNone(local["answer"])
        self.assertEqual(local["generation_ms"], 0)
        self.assertGreaterEqual(local["retrieval_ms"], 0)
        generate.assert_not_called()
        verify.assert_not_called()
        self.assertEqual(lab.retrieve(pipe, "q", True)["answer"], "答案 [1]")
        chunk["rerank_score"] = 0.1
        self.assertTrue(lab.retrieve(pipe, "q", True)["refused"])
        generate.assert_called_once()
        verify.assert_called_once()

    @patch.object(llm, "verify_answer")
    @patch.object(llm, "answer_stream", return_value=["引用越界 [2]"])
    def test_rejected_draft_is_never_returned(self, generate, verify):
        pipe = Mock()
        pipe.retrieve.return_value = [{"source": "foo.md", "rerank_score": 0.99}]
        result = lab.retrieve(pipe, "q", generate=True)
        self.assertTrue(result["refused"])
        self.assertIsNone(result["answer"])
        self.assertEqual(generate.call_count, 2)
        verify.assert_not_called()

    @patch.object(llm, "chat")
    def test_eval_rejects_string_boolean_and_invalid_number(self, chat):
        for trap, result in [(True, {"honest": "false"}), (False, {"faithfulness": True, "relevancy": 6})]:
            chat.return_value.choices = [SimpleNamespace(message=SimpleNamespace(content=json.dumps(result)))]
            with self.assertRaises(ValueError):
                original_eval.judge("q", trap=trap)
