"""HTTP-level checks against a loopback port. No credentials or model imports."""
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
from pathlib import Path
import sys
from threading import Event, Thread
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo"))
import local_server


class LocalServerTests(unittest.TestCase):
    def start(self, generate=False):
        self.search = Mock(return_value={"rows": [], "refused": True, "answer": None, "ms": 1})
        server = local_server.create_server(self.search, generate, 0, queue_timeout=0.05)
        self.host = f"127.0.0.1:{server.server_port}"
        thread = Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)

    def request(self, path, body=None, **headers):
        connection = HTTPConnection(self.host, timeout=3)
        try:
            if body is not None:
                headers.setdefault("Origin", f"http://{self.host}")
                headers.setdefault("Content-Type", "application/json")
            connection.request("GET" if body is None else "POST", path, body, headers)
            reply = connection.getresponse()
            content = reply.read()
            if reply.headers.get_content_type() == "application/json":
                content = json.loads(content)
            return reply.status, content, reply.headers
        finally:
            connection.close()

    def test_bundled_page_and_health(self):
        self.start()
        code, body, _ = self.request("/")
        self.assertEqual(code, 200)
        self.assertIn(b'data-mode="local"', body)
        code, health, _ = self.request("/api/health")
        records = json.loads((local_server.HERE / "records.json").read_text(encoding="utf-8"))
        self.assertEqual(health, {"status": "ok", "mode": "local", "records": len(records)})
        self.assertEqual(code, 200)
        self.search.assert_not_called()

    def test_explicit_generation_mode_and_search(self):
        self.start(generate=True)
        self.assertIn(b'data-mode="generate"', self.request("/")[1])
        self.assertEqual(self.request("/api/health")[1]["mode"], "generate")
        code, data, headers = self.request("/api/search", '{"q":" 样本量 "}'.encode())
        self.assertEqual(code, 200)
        self.assertEqual(data["ms"], 1)
        self.assertGreaterEqual(data["queue_ms"], 0)
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.search.assert_called_once_with("样本量")

    def test_only_local_page_can_submit(self):
        self.start()
        self.assertEqual(self.request("/src/config.py")[0], 404)
        self.assertEqual(self.request("/api/health", Host="example.org")[0], 403)
        body = b'{"q":"query"}'
        self.assertEqual(self.request("/api/search", body, Origin="null")[0], 403)
        self.assertEqual(self.request("/api/search", body, **{"Content-Type": "text/plain"})[0], 415)
        self.search.assert_not_called()

    def test_bad_input_never_reaches_the_model(self):
        self.start()
        for raw in [b"{", b"[]", b'{"q":" "}', b'{"q":false}', b'{"q":"\\ud800"}',
                    b'\xff', json.dumps({"q": "a" * 241}).encode()]:
            with self.subTest(raw=raw):
                code, data, _ = self.request("/api/search", raw)
                self.assertEqual(code, 400)
                self.assertIn("error", data)
        self.assertEqual(self.request("/api/search", b"x" * 4097)[0], 413)
        self.search.assert_not_called()

    def test_inference_failure_releases_slot_without_leaking_details(self):
        self.start()
        self.search.side_effect = [RuntimeError("sensitive text"), self.search.return_value]
        code, data, _ = self.request("/api/search", b'{"q":"first"}')
        self.assertEqual(code, 502)
        self.assertNotIn("sensitive text", data["error"])
        self.assertEqual(self.request("/api/search", b'{"q":"retry"}')[0], 200)

    def test_busy_inference_keeps_health_responsive_and_expires_waiter(self):
        self.start()
        entered, done = Event(), Event()

        def hold(_):
            entered.set()
            done.wait(4)
            return self.search.return_value

        self.search.side_effect = hold
        with ThreadPoolExecutor(max_workers=1) as executor:
            active = executor.submit(self.request, "/api/search", b'{"q":"one"}')
            try:
                self.assertTrue(entered.wait(2))
                self.assertEqual(self.request("/api/health")[0], 200)
                code, _, headers = self.request("/api/search", b'{"q":"two"}')
                self.assertEqual(code, 429)
                self.assertEqual(headers["Retry-After"], "3")
                self.search.assert_called_once_with("one")
            finally:
                done.set()
            self.assertEqual(active.result(timeout=2)[0], 200)

    def test_stale_bundle_is_rejected(self):
        with patch.object(local_server.Path, "read_text", side_effect=[
            'data-mode="static"<script id="bundle" type="application/json">{"docs":[]}</script>',
            '[{"id":"new-doc"}]',
        ]):
            with self.assertRaisesRegex(ValueError, "pack.py"):
                local_server.load_page("local")
