"""打印这个程序收到的参数：shell 把一行命令切成了几个词，每个词是什么。"""
import sys

args = sys.argv[1:]
print(f"收到 {len(args)} 个参数：" + "  ".join(f"[{a}]" for a in args))
