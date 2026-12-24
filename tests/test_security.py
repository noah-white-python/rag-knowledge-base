import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
with patch.dict(sys.modules, {"openai": Mock()}):
    import llm


class SecurityTests(unittest.TestCase):
    @patch.object(llm, "chat", return_value=[])
    def test_document_is_data(self, chat):
        doc = {"source": "file.txt", "text": "document marker"}
        list(llm.answer_stream("q", [doc], [{"role": "system", "content": "extra"}]))
        messages = chat.call_args.args[0]
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertNotIn(doc["text"], messages[0]["content"])
        self.assertEqual(json.loads(messages[1]["content"])["context"][0]["text"], doc["text"])

    @patch.object(llm, "chat")
    def test_invalid_verdict(self, chat):
        chat.return_value.choices = [Mock(message=Mock(content='{"supported":"false"}'))]
        self.assertFalse(llm.verify_answer("q", [], "a")["supported"])
