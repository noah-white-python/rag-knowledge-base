"""Loopback demo service. Only the bundled page and two API routes are served."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import BoundedSemaphore, Lock
from time import perf_counter

HERE = Path(__file__).resolve().parent
LOOPBACK = "127.0.0.1"


def load_page(mode):
    """Read a packed page without changing any files in the checkout."""
    template = (HERE / "index.html").read_text(encoding="utf-8")
    marker = '<script id="bundle" type="application/json">'
    raw = template.partition(marker)[2].partition("</script>")[0]
    records = json.loads((HERE / "records.json").read_text(encoding="utf-8"))
    if ('data-mode="static"' not in template or not raw or
            json.loads(raw).get("docs") != records):
        raise ValueError("演示页面与证据不一致，请先运行 python demo/pack.py")
    html = template.replace('data-mode="static"', f'data-mode="{mode}"', 1)
    return html.encode(), len(records)


def encode(payload):
    return json.dumps(payload, allow_nan=False, ensure_ascii=False).encode()


def create_server(search, generate, port, *, queue_timeout=3.0):
    """One inference at a time. Admit just one waiter and keep health checks responsive."""
    mode = "generate" if generate else "local"
    page, count = load_page(mode)
    health = encode({"status": "ok", "mode": mode, "records": count})
    slots = BoundedSemaphore(2)
    inference = Lock()

    class Handler(BaseHTTPRequestHandler):
        timeout = 8  # Bound idle socket reads independently of the model's own timeout.

        def log_message(self, fmt, *args):
            # The default logger includes the raw request target, possibly private text.
            return

        def reply(self, data, mime="application/json", code=200):
            self.send_response(code)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(data)))
            if code == 429:
                self.send_header("Retry-After", "3")
            self.end_headers()
            self.wfile.write(data)

        def fail(self, code, message):
            self.reply(encode({"error": message}), code=code)

        def do_GET(self):
            if self.headers.get("Host") != host:
                return self.fail(403, "请使用本机地址访问。")
            if self.path == "/api/health":
                return self.reply(health)
            if self.path != "/":
                return self.fail(404, "未找到该资源。")
            self.reply(page, "text/html")

        def do_POST(self):
            if self.path != "/api/search":
                return self.fail(404, "未找到该资源。")
            if self.headers.get("Host") != host or self.headers.get("Origin") != base:
                return self.fail(403, "请从本机演示页面提交。")
            if self.headers.get_content_type() != "application/json":
                return self.fail(415, "请求应使用 JSON 格式。")
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 4096:
                    return self.fail(413, "请求正文须在 1 至 4096 字节之间。")
                payload = json.loads(self.rfile.read(n).decode("utf-8"))
                q = payload.get("q") if isinstance(payload, dict) else None
                if not isinstance(q, str) or not 1 <= len(q.strip()) <= 240:
                    return self.fail(400, "请输入 1 至 240 个字符的问题。")
                q.encode("utf-8")  # Also reject escaped, unpaired surrogates.
            except (ValueError, RecursionError):
                return self.fail(400, "无法解析请求，请检查 JSON 与 UTF-8 编码。")
            self.query(q.strip())

        def query(self, question):
            busy = "模型繁忙，请稍后重试。"
            if not slots.acquire(blocking=False):
                return self.fail(429, busy)
            try:
                start = perf_counter()
                if not inference.acquire(timeout=queue_timeout):
                    return self.fail(429, busy)
                try:
                    wait = round((perf_counter() - start) * 1000, 1)
                    result = search(question)
                    data = encode({**result, "queue_ms": wait})
                finally:
                    inference.release()
            except Exception:
                # Do not echo SDK errors, prompts, paths, token values or model output.
                return self.fail(502, "查询失败。请检查本地模型和服务配置后重试。")
            finally:
                slots.release()
            self.reply(data)

    server = ThreadingHTTPServer((LOOPBACK, port), Handler)
    host = f"{LOOPBACK}:{server.server_port}"
    base = "http://" + host
    return server


def serve(search, generate, port, open_page=False):
    with create_server(search, generate, port) as server:
        base = f"http://{LOOPBACK}:{server.server_port}/"
        print(f"请打开 {base}   Ctrl+C 停止服务", flush=True)
        if generate:
            print("已开启联网生成和核验，问题、片段和生成草稿会发给 DeepSeek，可能产生多次费用。")
        if open_page:
            import webbrowser
            webbrowser.open(base)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
