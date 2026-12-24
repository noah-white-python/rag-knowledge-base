"""Offline checks for evidence gates, bounded retries and API response handling."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import config
import llm
import pipeline


DOC = {"source": "example.md", "text": "测试资料"}


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.pipe = pipeline.RAGPipeline.__new__(pipeline.RAGPipeline)
        self.pipe.retrieve = Mock(return_value=[DOC])

    @patch.object(llm, "answer_stream")
    def test_no_generation_when_evidence_is_empty_or_weak(self, generate):
        for chunks, expected in [
            ([], pipeline.NO_EVIDENCE),
            ([{**DOC, "rerank_score": config.LOW_RELEVANCE_THRESHOLD - 0.01}], pipeline.LOW_SCORE),
            ([{**DOC, "rerank_score": float("nan")}], pipeline.LOW_SCORE),
        ]:
            with self.subTest(chunks=chunks):
                self.pipe.retrieve.return_value = chunks
                _, kept, answer = self.pipe.ask("q", use_check=True)
                self.assertEqual([], kept)
                self.assertEqual(expected, "".join(answer))
        generate.assert_not_called()

    @patch.object(llm, "answer_stream", return_value=["one", "two"])
    def test_rrf_and_threshold_boundary_keep_streaming(self, generate):
        for scores in [{"rrf_score": 0.001}, {"rerank_score": config.LOW_RELEVANCE_THRESHOLD}]:
            self.pipe.retrieve.return_value = [{**DOC, **scores}]
            _, _, answer = self.pipe.ask("q")
            self.assertEqual(["one", "two"], list(answer))
        self.assertEqual(2, generate.call_count)

    @patch.object(llm, "rewrite_query", return_value="rewritten")
    @patch.object(llm, "grade_chunks", return_value=[False])
    @patch.object(llm, "answer_stream")
    def test_crag_retry_is_graded_again_as_original_question(self, generate, grade, rewrite):
        retry = [{**DOC, "text": "另一个片段"}]
        self.pipe.retrieve.side_effect = [[DOC], retry]
        query, kept, answer = self.pipe.ask("original", use_crag=True)
        self.assertEqual("rewritten", query)
        self.assertEqual([], kept)
        self.assertEqual(pipeline.NO_EVIDENCE, "".join(answer))
        self.assertEqual(grade.call_args_list, [call("original", [DOC]), call("original", retry)])
        rewrite.assert_called_once_with("original")
        self.assertEqual(2, self.pipe.retrieve.call_count)
        generate.assert_not_called()

    @patch.object(llm, "rewrite_query", return_value="retry")
    @patch.object(llm, "grade_chunks", side_effect=[[False], [False, True]])
    @patch.object(llm, "answer_stream", return_value=["ok [1]"])
    def test_crag_only_sends_approved_retry_evidence(self, generate, grade, rewrite):
        good = {**DOC, "text": "new"}
        self.pipe.retrieve.side_effect = [[DOC], [DOC, good]]
        _, kept, answer = self.pipe.ask("q", use_crag=True)
        self.assertEqual([good], kept)
        self.assertEqual("ok [1]", "".join(answer))
        generate.assert_called_once_with("q", [good], [])

    @patch.object(llm, "verify_answer", side_effect=[{"supported": False}, {"supported": True}])
    @patch.object(llm, "answer_stream", side_effect=[["bad [1]"], ["ok [1]"]])
    def test_checked_mode_hides_rejected_draft_and_verifies_retry(self, generate, verify):
        _, _, answer = self.pipe.ask("q", use_check=True)
        self.assertEqual(["ok [1]"], list(answer))
        self.assertEqual(2, verify.call_count)
        self.assertEqual([False, True], [c.kwargs["strict"] for c in generate.call_args_list])

    @patch.object(llm, "verify_answer", return_value={"supported": "false"})
    @patch.object(llm, "answer_stream", return_value=["unverified [1]"])
    def test_checked_mode_stops_after_two_rejected_drafts(self, generate, verify):
        _, _, answer = self.pipe.ask("q", use_check=True)
        self.assertEqual(pipeline.NOT_VERIFIED, "".join(answer))
        self.assertEqual(2, generate.call_count)
        self.assertEqual(2, verify.call_count)

    @patch.object(llm, "verify_answer")
    @patch.object(llm, "answer_stream", side_effect=[["no reference"], ["bad [1] [2]"]])
    def test_missing_or_out_of_range_references_fail_before_llm_check(self, generate, verify):
        _, _, answer = self.pipe.ask("q", use_check=True)
        self.assertEqual(pipeline.NOT_VERIFIED, "".join(answer))
        self.assertEqual(2, generate.call_count)
        verify.assert_not_called()


class ResponseTests(unittest.TestCase):
    @patch.object(llm, "chat")
    def test_bad_grades_never_pass_through(self, chat):
        for text in [None, "", "bad json", "[]", "{}", '{"relevant":[]}',
                     '{"relevant":[1]}', '{"relevant":["false"]}', '{"relevant":"1"}']:
            with self.subTest(text=text):
                chat.return_value.choices = [Mock(message=Mock(content=text))]
                with self.assertRaises(llm.ModelError):
                    llm.grade_chunks("q", [DOC])
        chat.return_value.choices = [Mock(message=Mock(content='{"relevant":[false]}'))]
        self.assertEqual([False], llm.grade_chunks("q", [DOC]))

    @patch.dict(sys.modules, {"openai": SimpleNamespace(APIError=ConnectionError)})
    def test_stream_skips_usage_and_handles_empty_or_truncated_output(self):
        usage = Mock(choices=[])
        text = Mock(choices=[Mock(finish_reason=None, delta=Mock(content="ok"))])
        cut = Mock(choices=[Mock(finish_reason="length")])
        self.assertEqual([text], list(llm._checked_events([text, usage])))
        for events in ([], [usage], [text, cut]):
            with self.assertRaises(llm.ModelError):
                list(llm._checked_events(events))

    @patch.dict(sys.modules, {"openai": SimpleNamespace(APIError=ConnectionError)})
    @patch.object(llm, "get_client")
    def test_api_error_message_does_not_repeat_upstream_details(self, client):
        client.return_value.chat.completions.create.side_effect = ConnectionError("sensitive")
        with self.assertRaises(llm.ModelError) as error:
            llm.chat([])
        self.assertNotIn("sensitive", str(error.exception))


if __name__ == "__main__":
    unittest.main()
