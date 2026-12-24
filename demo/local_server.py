"""Small loopback-only server. Never serve the project tree or environment files."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Lock


def serve(search, generate, port, open_page=False):
    host = f"127.0.0.1:{port}"
    base = "http://" + host
    mode = "generate" if generate else "local"
    template = Path(__file__).with_name("index.html").read_text(encoding="utf-8")
    page = template.replace('data-mode="static"', f'data-mode="{mode}"', 1).encode()
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, data, mime="application/json", code=200):
            self.send_response(code)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.headers.get("Host") != host or self.path != "/":
                return self.send_error(404)
            self.reply(page, "text/html")

        def do_POST(self):
            if (self.path != "/api/search" or self.headers.get("Host") != host or
                    self.headers.get("Origin") != base or
                    self.headers.get_content_type() != "application/json"):
                return self.send_error(403)
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 4096:
                    return self.send_error(413)
                payload = json.loads(self.rfile.read(n))
                q = payload.get("q") if isinstance(payload, dict) else None
                if not isinstance(q, str) or not 1 <= len(q.strip()) <= 240:
                    return self.send_error(400)
            except (TypeError, ValueError):
                return self.send_error(400)
            try:
                with lock:
                    data = json.dumps(search(q.strip()), allow_nan=False, ensure_ascii=False)
            except Exception:
                return self.reply(b'{"error":"query failed"}', code=502)
            self.reply(data.encode())

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"请打开 {base}/   Ctrl+C 停止服务", flush=True)
        if generate:
            print("已开启联网生成，提交的问题与相关片段会发给 DeepSeek 并可能计费。")
        if open_page:
            import webbrowser
            webbrowser.open(base + "/")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
