"""阶段 06 第 1 章：一个最小的推理服务，只用标准库。
服务端（单独一个进程）：HTTP 线程负责收请求和预处理，一个批处理线程把排队的请求拼成一批送进 GPU。
客户端：若干个线程同时发请求，统计吞吐和延迟。对比两种服务端：
  - 不拼批：每个请求单独跑一次模型（max_batch = 1）；
  - 动态批处理：最多等 2 ms，最多拼 32 个请求。
python serve_demo.py                   # 打印结果
python serve_demo.py --json data.json  # 同时把网页可视化用的数据存进文件"""
import http.client
import json
import queue
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

VERSION = "fmnist-cnn-v1"


# ======================= 服务端 =======================
def serve(port, max_batch, max_wait_ms):
    from common import CLASSES, MEAN, STD, dev, get_cnn
    model = get_cnn()
    q = queue.Queue()
    stats = {"batches": 0, "items": 0}

    def batcher():                                          # 唯一碰 GPU 的线程
        while True:
            items = [q.get()]                               # 阻塞，等第一个请求
            deadline = time.perf_counter() + max_wait_ms / 1000
            # 最多再等 max_wait_ms。Windows 上 q.get(timeout=…) 的精度只有约 15 ms，
            # 所以这里用“取不到就睡 0.2 ms”来等
            while len(items) < max_batch and time.perf_counter() < deadline:
                try:
                    items.append(q.get_nowait())
                except queue.Empty:
                    time.sleep(0.0002)
            x = torch.stack([it["x"] for it in items]).to(dev)
            with torch.inference_mode():
                pred = model(x).argmax(1).tolist()
            for it, p in zip(items, pred):
                it["y"], it["n"] = p, len(items)
                it["done"].set()
            stats["batches"] += 1
            stats["items"] += len(items)

    threading.Thread(target=batcher, daemon=True).start()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"                       # 保持连接，客户端不用每次重新握手

        def reply(self, obj):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):                                   # 健康检查和统计
            if self.path == "/health":
                self.reply({"status": "ok", "version": VERSION})
            elif self.path == "/stats":
                self.reply(stats)

        def do_POST(self):                                  # 推理：请求体是 784 个字节的原始像素
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            x = torch.frombuffer(bytearray(raw), dtype=torch.uint8).float().div(255).view(1, 28, 28)
            x = (x - MEAN) / STD                            # 预处理在服务里做，和训练时完全一致
            it = {"x": x, "done": threading.Event()}
            q.put(it)
            it["done"].wait()
            self.reply({"class": it["y"], "name": CLASSES[it["y"]], "version": VERSION, "batch": it["n"]})

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print("ready", flush=True)
    srv.serve_forever()


# ======================= 客户端 =======================
def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def load_test(port, images, clients, per_client):
    lat, preds, batches = [], [], []
    lock = threading.Lock()

    def worker(c):
        conn = http.client.HTTPConnection("127.0.0.1", port)
        mine = []
        for r in range(per_client):
            k = (c * per_client + r) % len(images)
            t = time.perf_counter()
            conn.request("POST", "/predict", body=images[k], headers={"Content-Type": "application/octet-stream"})
            resp = json.loads(conn.getresponse().read())
            mine.append(((time.perf_counter() - t) * 1000, k, resp["class"], resp["batch"]))
        conn.close()
        with lock:
            for m, k, y, n in mine:
                lat.append(m)
                preds.append((k, y))
                batches.append(n)

    ths = [threading.Thread(target=worker, args=(c,)) for c in range(clients)]
    t0 = time.perf_counter()
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    wall = time.perf_counter() - t0
    lat.sort()
    pct = lambda p: lat[min(len(lat) - 1, int(p * len(lat)))]
    return dict(rps=len(lat) / wall, p50=pct(0.5), p99=pct(0.99), avg_batch=sum(batches) / len(batches)), preds


def main():
    from torchvision import datasets
    from common import DATA
    ds = datasets.FashionMNIST(DATA, train=False, download=True)
    images = [ds.data[k].numpy().tobytes() for k in range(2000)]
    labels = ds.targets[:2000].tolist()
    out = {"rows": []}
    configs = [("不拼批", 1, 0.0), ("动态批处理", 32, 2.0)]
    print("1) 客户端并发数不同时，两种服务端的吞吐和延迟（每个客户端连续发请求）：")
    print("   服务端        并发   每秒请求数   延迟中位数 ms   延迟 p99 ms   平均批次")
    for name, mb, wait in configs:
        port = free_port()
        p = subprocess.Popen([sys.executable, __file__, "--serve", str(port), str(mb), str(wait)],
                             stdout=subprocess.PIPE, text=True)
        assert p.stdout.readline().strip() == "ready"
        conn = http.client.HTTPConnection("127.0.0.1", port)
        conn.request("GET", "/health")
        health = json.loads(conn.getresponse().read())
        load_test(port, images, 4, 50)                     # 预热
        for clients in [1, 4, 16, 64]:
            per = max(50, 1600 // clients)
            r, preds = load_test(port, images, clients, per)
            served = dict(preds)                           # 图片编号 → 服务返回的类别（重复的请求只留一个）
            out["rows"].append([name, clients, round(r["rps"]), round(r["p50"], 2), round(r["p99"], 2),
                                round(r["avg_batch"], 1)])
            w = sum(2 if ord(c) > 0x2e80 else 1 for c in name)
            print(f"   {name}{' ' * (12 - w)}{clients:5d}  {r['rps']:11,.0f}  {r['p50']:14.2f}  "
                  f"{r['p99']:12.2f}  {r['avg_batch']:9.1f}")
        p.terminate()
        p.wait()
    print(f"\n2) 健康检查 GET /health 返回：{json.dumps(health, ensure_ascii=False)}")
    from common import MEAN, STD, dev, get_cnn
    model = get_cnn()
    x = (ds.data[:2000].float().div(255).unsqueeze(1) - MEAN) / STD
    with torch.inference_mode():
        direct = model(x.to(dev)).argmax(1).tolist()
    agree = sum(served[k] == direct[k] for k in served) / len(served)
    acc = sum(served[k] == labels[k] for k in served) / len(served)
    print(f"   服务返回的 {len(served)} 张图的预测：和直接调用模型一致的比例 {agree:.1%}，准确率 {acc:.3f}")
    out["health"] = health
    out["acc"] = round(acc, 3)
    if "--json" in sys.argv:
        with open(sys.argv[sys.argv.index("--json") + 1], "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)


if __name__ == "__main__":
    if "--serve" in sys.argv:
        i = sys.argv.index("--serve")
        serve(int(sys.argv[i + 1]), int(sys.argv[i + 2]), float(sys.argv[i + 3]))
    else:
        main()
