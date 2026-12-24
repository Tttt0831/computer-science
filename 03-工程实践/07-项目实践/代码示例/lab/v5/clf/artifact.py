"""模型制品：一个目录，里面是服务需要的全部东西，和训练代码无关。
  manifest.json   指纹、配置、数据和代码的哈希、温度、测试集指标、每个文件的哈希
  labels.json  vocab.json  prior.npy  unk.npy  logp.npy
读回来时先核对每个文件的哈希，再重算模型指纹，有一处对不上就拒绝加载。"""
import hashlib
import json
import os
import shutil

import numpy as np

from clf.model import NaiveBayes


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def save(nb, out_dir, meta):
    """写进 out_dir.tmp，全部写完再改名成 out_dir。返回 manifest。"""
    tmp = out_dir + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    head, arrays = nb.parts()
    for name in ("labels", "vocab"):
        with open(os.path.join(tmp, name + ".json"), "w", encoding="utf-8") as f:
            json.dump(head[name], f, ensure_ascii=False)
    for name, a in arrays.items():
        a = np.ascontiguousarray(a, dtype="<f8")
        np.save(os.path.join(tmp, name + ".npy"), a)
    files = {n: sha256(os.path.join(tmp, n)) for n in sorted(os.listdir(tmp))}
    man = {"fingerprint": nb.fingerprint(), "ngram": head["ngram"],
           "alpha": head["alpha"], "temperature": head["temperature"], **meta,
           "files": files}
    with open(os.path.join(tmp, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=1)
    shutil.rmtree(out_dir, ignore_errors=True)
    os.replace(tmp, out_dir)
    return man


def load(art_dir):
    with open(os.path.join(art_dir, "manifest.json"), encoding="utf-8") as f:
        man = json.load(f)
    for name, digest in man["files"].items():
        if sha256(os.path.join(art_dir, name)) != digest:
            raise ValueError(f"制品里的 {name} 被改过：哈希和 manifest 对不上")
    head = {k: man[k] for k in ("ngram", "alpha", "temperature")}
    for name in ("labels", "vocab"):
        with open(os.path.join(art_dir, name + ".json"), encoding="utf-8") as f:
            head[name] = json.load(f)
    arrays = {n: np.load(os.path.join(art_dir, n + ".npy"))
              for n in ("prior", "unk", "logp")}
    nb = NaiveBayes.from_parts(head, arrays)
    if nb.fingerprint() != man["fingerprint"]:
        raise ValueError("读回来的模型指纹和 manifest 记的不一样")
    return nb, man
