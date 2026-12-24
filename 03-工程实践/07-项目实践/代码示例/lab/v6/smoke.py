"""冒烟测试：真的把服务启动起来，像用户一样发请求。
1. 启动 serve.py（端口由系统挑），等 /health 回应，核对模型编号；
2. 把测试集每一段发过去，和在本进程里直接用制品算的结果逐段比；
3. 发几个坏请求，看状态码对不对；
4. 记下每个请求的延迟（客户端测，一个接一个地发）。
任何一项不对，退出码就不是 0。
请求不设 socket 超时：Windows 上带超时的 socket 等数据时，按约 15.6 毫秒的
时钟粒度醒来，量出的延迟会多一截不属于服务的尾巴。防止卡死靠看门狗：
整个测试超过 120 秒就杀掉服务。
运行：python smoke.py artifacts/<编号>"""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

from clf import artifact, config, data

HERE = os.path.dirname(os.path.abspath(__file__))


def call(url, body=None, raw=None, timeout=None):
    if raw is None and body is not None:
        raw = json.dumps(body).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    req = urllib.request.Request(url, data=raw, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def main():
    art = sys.argv[1]
    nb, man = artifact.load(art)
    cfg = config.load(os.path.join(HERE, "config.json"))
    rows, _ = data.load(cfg["data"])
    test = data.split(rows, cfg["split"], cfg["seed"], cfg["test_ratio"])[1]
    t0 = time.perf_counter()
    cmd = [sys.executable, os.path.join(HERE, "serve.py"), art, "--port", "0"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
    watchdog = threading.Timer(120, proc.kill)
    watchdog.start()
    problems = []
    try:
        port = proc.stdout.readline().split(":")[-1].strip()
        base = f"http://127.0.0.1:{port}"
        code, h = call(base + "/health")
        up = time.perf_counter() - t0
        print(f"服务启动用了 {up:.1f} 秒，/health → {code}，模型 {h['model']}")
        if h["model"] != man["fingerprint"][:12]:
            problems.append("服务加载的模型不是这个制品")
        diff, lat = 0, []
        for r in test:
            t = time.perf_counter()
            code, out = call(base + "/predict", {"text": r["text"]})
            lat.append((time.perf_counter() - t) * 1000)
            p = nb.proba(r["text"])
            want = nb.labels[int(p.argmax())]
            same = (code == 200 and out["course"] == want
                    and abs(out["confidence"] - float(p.max())) <= 1e-12)
            if not same:
                diff += 1
        print(f"测试集 {len(test)} 段：服务的结果和离线不同的有 {diff} 段")
        if diff:
            problems.append(f"{diff} 段和离线结果不同")
        bad = [("坏 JSON", "/predict", None, b"{not json"),
               ("缺 text", "/predict", {"txt": "a"}, None),
               ("text 为空", "/predict", {"text": "  "}, None),
               ("未知路径", "/nope", None, None)]
        want_codes = [400, 400, 400, 404]
        got = [call(base + path, body, raw)[0] for _, path, body, raw in bad]
        print("坏请求：" + "，".join(f"{n} → {c}" for (n, *_), c in zip(bad, got)))
        if got != want_codes:
            problems.append("坏请求的状态码不对")
        print(f"延迟（毫秒）：p50 {pct(lat, .5):.2f}  p90 {pct(lat, .9):.2f}  "
              f"p99 {pct(lat, .99):.2f}  最大 {max(lat):.2f}")
    finally:
        watchdog.cancel()
        proc.terminate()
        proc.wait()
    if problems:
        print("冒烟测试失败：" + "；".join(problems))
    else:
        print("冒烟测试通过")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
