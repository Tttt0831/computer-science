"""推理服务：读一个制品，在本机开一个 HTTP 服务。只用标准库。
  GET  /health    {"ok": true, "model": 指纹前 12 位, "labels": 类别数}
  POST /predict   请求 {"text": "一段文字"}
                  返回 {"course": 课程, "confidence": 置信度,
                        "top3": [[课程, 概率], ...], "model": ...}
请求有问题返回 400（坏 JSON、缺 text、text 为空）或 413（超过 64 KB），
路径不对返回 404。
运行：python serve.py artifacts/<编号>              默认端口 8401
      python serve.py artifacts/<编号> --port 0     端口由系统挑（smoke.py 用）"""
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from clf import artifact

MAX_BODY = 64 * 1024


def make_handler(nb, man):
    model_id = man["fingerprint"][:12]

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                return self.reply(200, {"ok": True, "model": model_id,
                                        "labels": len(nb.labels)})
            self.reply(404, {"error": "没有这个路径"})

        def do_POST(self):
            if self.path != "/predict":
                return self.reply(404, {"error": "没有这个路径"})
            size = int(self.headers.get("Content-Length") or 0)
            if size > MAX_BODY:
                return self.reply(413, {"error": f"请求太大，最多 {MAX_BODY} 字节"})
            try:
                body = json.loads(self.rfile.read(size).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return self.reply(400, {"error": "请求不是合法的 JSON"})
            if not isinstance(body, dict) or not isinstance(body.get("text"), str):
                return self.reply(400, {"error": "要有字符串字段 text"})
            text = body["text"]
            if not text.strip():
                return self.reply(400, {"error": "text 不能为空"})
            p = nb.proba(text)
            top = sorted(range(len(p)), key=lambda i: -p[i])[:3]
            self.reply(200, {"course": nb.labels[top[0]],
                             "confidence": float(p[top[0]]),
                             "top3": [[nb.labels[i], float(p[i])] for i in top],
                             "model": model_id})

        def log_message(self, *args):       # 默认每个请求都打到 stderr，关掉
            pass

    return Handler


def main():
    art = sys.argv[1]
    port = 8401
    if "--port" in sys.argv:
        port = int(sys.argv[sys.argv.index("--port") + 1])
    nb, man = artifact.load(art)
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(nb, man))
    print(f"serving {man['fingerprint'][:12]} on 127.0.0.1:{server.server_port}",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
