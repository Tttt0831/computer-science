"""第 2、3 章：一个很小的推理服务。
  python app.py --port 8101 --version v1 [--bug 0.05] [--warmup 0.8]
GET /health  启动完成以后返回 200（就绪检查）
GET /predict?id=请求编号  返回 {"version": ..., "y": ...}
--warmup：启动时先“加载模型”这么多秒，然后才开始监听端口
--bug：有这个比例的请求返回 500。按请求编号的哈希决定，同一个请求每次结果都一样
--delay：每个请求额外花多少毫秒"""
import argparse
import hashlib
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse


def make_handler(version, bug, delay_ms):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):                  # 不打印访问日志
            pass

        def reply(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/health":
                return self.reply(200, {"version": version, "ok": True})
            if u.path != "/predict":
                return self.reply(404, {"error": "not found"})
            rid = parse_qs(u.query).get("id", ["0"])[0]
            if delay_ms:
                time.sleep(delay_ms / 1000)
            h = int(hashlib.sha256(rid.encode()).hexdigest()[:8], 16) / 16 ** 8
            if h < bug:
                return self.reply(500, {"version": version, "error": "bug"})
            return self.reply(200, {"version": version, "y": len(rid) % 3})
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--version", default="v1")
    ap.add_argument("--bug", type=float, default=0.0)
    ap.add_argument("--warmup", type=float, default=0.8)
    ap.add_argument("--delay", type=float, default=0.0)
    a = ap.parse_args()
    time.sleep(a.warmup)                              # “加载模型”
    srv = ThreadingHTTPServer(("127.0.0.1", a.port),
                              make_handler(a.version, a.bug, a.delay))
    srv.daemon_threads = True
    print("ready", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
