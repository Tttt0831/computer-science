"""解压 .git/objects 下的一个松散对象，看它原本的字节。
用法：python show_object.py .git/objects/ce/013625030ba8dba906f756967f9e9ca394464a"""
import sys
import zlib
from pathlib import Path

packed = Path(sys.argv[1]).read_bytes()
raw = zlib.decompress(packed)
print(f"磁盘上 {len(packed)} 字节（zlib 压缩），解压后 {len(raw)} 字节：")
print(repr(raw[:80]) + (" …" if len(raw) > 80 else ""))
