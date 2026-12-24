"""第 1 章第 6 节：一份可以交付的制品。
训练一个小模型，把它和推理代码、配置、依赖清单打成一个包：
1) 同样的文件打两次包：普通的 zip 不一样，固定时间和顺序的 zip 一样
2) 清单：每个文件的哈希，加上代码、数据、依赖的版本和评估结果
3) 校验：改掉一位，加载之前就能发现
4) 在一个干净的进程里加载制品、预测，结果和训练时完全一样
所有文件都在临时目录里，运行完删除。"""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

PREDICT = '''"""推理代码：只依赖 NumPy。"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


def load():
    cfg = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    W = np.load(HERE / "weights.npy")
    return cfg, W


def predict(x, cfg, W):
    x = (np.asarray(x, np.float64) - cfg["mean"]) / cfg["std"]
    z = np.c_[x, np.ones(len(x))] @ W
    return (z.argmax(1)).tolist()


if __name__ == "__main__":
    cfg, W = load()
    print(json.dumps(predict(json.loads(sys.stdin.read()), cfg, W)))
'''


def sha(b):
    return hashlib.sha256(b).hexdigest()


def train(seed=0):
    """三类、二维的合成数据上训练一个 softmax 回归（几十行梯度下降）。"""
    rng = np.random.default_rng(seed)
    centers = np.array([[0, 0], [3, 1], [1, 3]])
    y = rng.integers(0, 3, 600)
    x = centers[y] + rng.normal(0, 0.8, (600, 2))
    mean, std = x.mean(0), x.std(0)
    xb = np.c_[(x - mean) / std, np.ones(len(x))]
    W = np.zeros((3, 3))
    for _ in range(300):
        p = np.exp(xb @ W)
        p /= p.sum(1, keepdims=True)
        W -= 0.5 * xb.T @ (p - np.eye(3)[y]) / len(x)
    acc = float(((xb @ W).argmax(1) == y).mean())
    cfg = {"mean": mean.tolist(), "std": std.tolist(),
           "classes": ["甲", "乙", "丙"]}
    return W, cfg, acc, x


def zip_plain(src, dst):
    """普通的打包：文件的修改时间写进 zip，顺序跟着文件系统走。"""
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
        for p in Path(src).iterdir():
            z.write(p, p.name)


def zip_repro(src, dst):
    """可复现的打包：按文件名排序，时间固定为 1980-01-01，权限固定。"""
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(Path(src).iterdir()):
            info = zipfile.ZipInfo(p.name, date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, p.read_bytes())


def manifest(src, meta):
    files = {p.name: {"sha256": sha(p.read_bytes()), "bytes": p.stat().st_size}
             for p in sorted(Path(src).iterdir()) if p.name != "MANIFEST.json"}
    return {"files": files, **meta}


def verify(src):
    """按清单逐个核对文件；返回不一致的文件名。"""
    m = json.loads((Path(src) / "MANIFEST.json").read_text(encoding="utf-8"))
    return [n for n, f in m["files"].items()
            if sha((Path(src) / n).read_bytes()) != f["sha256"]]


def main():
    out = {}
    tmp = Path(tempfile.mkdtemp())
    W, cfg, acc, x = train()

    pkg = tmp / "model-v1"
    pkg.mkdir()
    np.save(pkg / "weights.npy", W)
    (pkg / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    (pkg / "predict.py").write_text(PREDICT, encoding="utf-8")
    (pkg / "requirements.lock").write_text(f"numpy=={np.__version__}\n")

    print("1) 同样的四个文件打两次包")
    res = {}
    for name, fn in [("普通 zip", zip_plain), ("可复现的 zip", zip_repro)]:
        h = []
        for k in range(2):
            for p in pkg.iterdir():              # 模拟“过了一会儿重新生成”
                p.touch()
            fn(pkg, tmp / f"a{k}.zip")
            h.append(sha((tmp / f"a{k}.zip").read_bytes()))
            time.sleep(2.1)
        res[name] = h
        w = 14 - sum(2 if ord(c) > 0x2E80 else 1 for c in name)
        print(f"   {name}{' ' * w}{h[0][:16]}  {h[1][:16]}  "
              f"{'一样' if h[0] == h[1] else '不一样'}")
    out["zip"] = res

    print("\n2) 清单 MANIFEST.json")
    meta = {"name": "toy-classifier", "version": "1.0.0",
            "code": sha(PREDICT.encode())[:12],
            "data": "synthetic-3class seed=0 n=600",
            "lock": sha((pkg / "requirements.lock").read_bytes())[:12],
            "metrics": {"train_acc": round(acc, 4)},
            "python": sys.version.split()[0]}
    m = manifest(pkg, meta)
    (pkg / "MANIFEST.json").write_text(json.dumps(m, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    for n, f in m["files"].items():
        print(f"   {n:<18}{f['bytes']:>6} 字节  sha256 {f['sha256'][:16]}…")
    for k in ["version", "code", "data", "lock", "metrics", "python"]:
        print(f"   {k:<8} {m[k]}")
    out["manifest"] = m

    print("\n3) 校验")
    print(f"   原样：不一致的文件 {verify(pkg) or '无'}")
    w = bytearray((pkg / "weights.npy").read_bytes())
    w[-3] ^= 1                                    # 改掉最后一个权重里的一位
    (pkg / "weights.npy").write_bytes(bytes(w))
    W2 = np.load(pkg / "weights.npy")
    print(f"   改掉 weights.npy 的一位：不一致的文件 {verify(pkg)}")
    print(f"   （那个权重从 {W[-1, -1]:.6f} 变成 {W2[-1, -1]:.6f}，"
          "不校验的话，模型照样能加载、照样能预测）")
    np.save(pkg / "weights.npy", W)

    print("\n4) 在一个干净的进程里加载制品、预测")
    sample = x[:8].tolist()
    p = subprocess.run([sys.executable, "-I", str(pkg / "predict.py")],
                       input=json.dumps(sample), capture_output=True, text=True)
    got = json.loads(p.stdout or p.stderr)
    z = np.c_[(x[:8] - cfg["mean"]) / cfg["std"], np.ones(8)] @ W
    want = z.argmax(1).tolist()
    print(f"   子进程的预测 {got}")
    print(f"   训练进程里的 {want}：{'完全一样' if got == want else '不一样'}")
    out["same"] = got == want
    shutil.rmtree(tmp)
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
