"""从零写一个列式存储格式 mcol：Parquet 的极简版，只用标准库和 numpy。
文件结构：MCOL | 行组 1 的各列 | 行组 2 的各列 | ... | 文件尾 | 文件尾长度 | MCOL
  · 每 group_rows 行分成一个“行组”；行组里每一列单独编码、单独压缩，连续存放；
  · 文件尾记下每一块的位置、大小，以及这一块的最小值和最大值（长文本列不记）；
  · 读的时候先读文件尾，只读需要的列；从最小值、最大值看出一定不满足条件的行组，
    整组跳过。
"""
import json
import struct
import zlib

import numpy as np

MAGIC = b"MCOL"


def encode(values, typ):
    """把一列值变成字节。返回（编码方式, 字节）。"""
    if typ == "int":
        return "plain", np.asarray(values, np.int32).tobytes()
    distinct = sorted(set(values))
    if len(distinct) <= 255:        # 字典编码：先存字典，每个值只存 1 个字节的编号
        index = {v: i for i, v in enumerate(distinct)}
        head = json.dumps(distinct, ensure_ascii=False).encode("utf-8")
        codes = np.array([index[v] for v in values], np.uint8).tobytes()
        return "dict", struct.pack("<I", len(head)) + head + codes
    data = [v.encode("utf-8") for v in values]    # 普通字符串：先存长度，再存字节
    lengths = np.array([len(b) for b in data], np.int32).tobytes()
    return "plain", lengths + b"".join(data)


def decode(raw, typ, enc, n):
    if typ == "int":
        return np.frombuffer(raw, np.int32).tolist()
    if enc == "dict":
        (h,) = struct.unpack("<I", raw[:4])
        distinct = json.loads(raw[4:4 + h])
        return [distinct[i] for i in raw[4 + h:]]
    lengths = np.frombuffer(raw[:4 * n], np.int32)
    out, pos = [], 4 * n
    for ln in lengths:
        out.append(raw[pos:pos + ln].decode("utf-8"))
        pos += ln
    return out


def write(path, rows, schema, group_rows=500, level=6):
    """schema 是 [(列名, "int" 或 "str"), ...]。"""
    meta = {"schema": schema, "groups": []}
    with open(path, "wb") as f:
        f.write(MAGIC)
        for g0 in range(0, len(rows), group_rows):
            chunk = rows[g0:g0 + group_rows]
            group = {"rows": len(chunk), "cols": {}}
            for name, typ in schema:
                vals = [r[name] for r in chunk]
                enc, raw = encode(vals, typ)
                data = zlib.compress(raw, level)
                col = {"offset": f.tell(), "size": len(data), "enc": enc}
                if typ == "int" or enc == "dict":   # 长文本的最小、最大值没用，不记
                    col["min"], col["max"] = min(vals), max(vals)
                group["cols"][name] = col
                f.write(data)
            meta["groups"].append(group)
        footer = json.dumps(meta, ensure_ascii=False).encode("utf-8")
        f.write(footer + struct.pack("<I", len(footer)) + MAGIC)


class Reader:
    def __init__(self, path):
        self.f = open(path, "rb")
        self.bytes_read = 0
        self.f.seek(-8, 2)
        (n,) = struct.unpack("<I", self._read(4))
        self.f.seek(-8 - n, 2)
        self.meta = json.loads(self._read(n))
        self.footer = n + 8
        self.types = dict(self.meta["schema"])
        self.skipped = 0

    def _read(self, n):
        self.bytes_read += n
        return self.f.read(n)

    def _column(self, group, name):
        c = group["cols"][name]
        self.f.seek(c["offset"])
        raw = zlib.decompress(self._read(c["size"]))
        return decode(raw, self.types[name], c["enc"], group["rows"])

    def scan(self, columns, where=None):
        """读出 columns 这几列。where = (列名, 值)：只要这一列等于这个值的行。"""
        for group in self.meta["groups"]:
            if where:
                st = group["cols"][where[0]]
                if "min" in st and not st["min"] <= where[1] <= st["max"]:
                    self.skipped += 1    # 最小值和最大值说明这一组里不可能有，跳过
                    continue
            need = list(dict.fromkeys(columns + ([where[0]] if where else [])))
            data = {name: self._column(group, name) for name in need}
            for i in range(group["rows"]):
                if where and data[where[0]][i] != where[1]:
                    continue
                yield {name: data[name][i] for name in columns}

    def close(self):
        self.f.close()
