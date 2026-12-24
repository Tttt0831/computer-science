"""自己算一个文件作为 blob 对象的 SHA-1，和 git hash-object 对照。
用法：python blob_sha.py 文件"""
import hashlib
import sys
from pathlib import Path

data = Path(sys.argv[1]).read_bytes()
head = f"blob {len(data)}".encode() + b"\0"
print(f"头部 {head!r} + 内容 {len(data)} 字节")
print("SHA-1 =", hashlib.sha1(head + data).hexdigest())
