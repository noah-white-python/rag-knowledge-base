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
        self.assertEqual(bundle, {"report": snap, "docs": lab.load("records.json")})

    def test_results_recomputed_from_rankings(self):
        snap = lab.load("benchmark.json")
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

    @patch.object(llm, "answer_stream", return_value=["答", "案 [1]"])
    def test_model_only_on_explicit_request_and_with_evidence(self, generate):
        pipe = Mock()
        chunk = {"source": "foo.md", "rerank_score": 0.99}
        pipe.retrieve.return_value = [chunk]
        self.assertIsNone(lab.retrieve(pipe, "q")["answer"])
        generate.assert_not_called()
        self.assertEqual(lab.retrieve(pipe, "q", True)["answer"], "答案 [1]")
        chunk["rerank_score"] = 0.1
        self.assertTrue(lab.retrieve(pipe, "q", True)["refused"])
        generate.assert_called_once()

    @patch.object(llm, "chat")
    def test_eval_rejects_string_boolean_and_invalid_number(self, chat):
        for trap, result in [(True, {"honest": "false"}), (False, {"faithfulness": True, "relevancy": 6})]:
            chat.return_value.choices = [SimpleNamespace(message=SimpleNamespace(content=json.dumps(result)))]
            with self.assertRaises(ValueError):
                original_eval.judge("q", trap=trap)
