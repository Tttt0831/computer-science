"""第 3 章：多进程跑一批训练，结果逐条追加到 JSONL 文件里；
已经跑过的配置直接读结果，不重跑。"""
import json
import multiprocessing as mp
from pathlib import Path

KEYS = ("E", "L", "tokens", "lr", "seed")
_data = None


def key(j):
    return tuple(j.get(k, 0) for k in KEYS)


def _init():
    global _data
    import corpus
    _data = corpus.load()


def _one(job):
    import tinylm
    r = tinylm.train(_data, job["E"], job["L"], job["tokens"], job["lr"],
                     seed=job.get("seed", 0), evals=job.get("evals", 0))
    r["tokens"] = job["tokens"]
    return r


def read(path):
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]


def run_all(jobs, path, workers=4, verbose=True):
    done = {key(r): r for r in read(path)}
    todo = [j for j in jobs if key(j) not in done]
    if todo:
        Path(path).parent.mkdir(exist_ok=True)
        with mp.Pool(workers, initializer=_init) as pool, \
                open(path, "a", encoding="utf-8", newline="\n") as f:
            for i, r in enumerate(pool.imap_unordered(_one, todo)):
                f.write(json.dumps(r) + "\n")
                f.flush()
                done[key(r)] = r
                if verbose:
                    print(f"   [{i + 1}/{len(todo)}] E={r['E']} D={r['D']}"
                          f" lr={r['lr']:.4g} 损失 {r['val']:.3f}"
                          f"（{r['secs']:.0f} 秒）", flush=True)
    return [done[key(j)] for j in jobs]
