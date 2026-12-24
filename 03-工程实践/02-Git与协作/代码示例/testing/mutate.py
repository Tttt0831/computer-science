"""从零写一个变异测试：每次把被测代码改坏一处（比如 < 换成 <=），再跑一遍测试。
测试失败，说明它“杀死”了这个变异；测试照样通过，说明这处改动测试发现不了。
运行：python mutate.py 被测文件.py 测试文件.py [结果.json]
"""
import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile

SWAP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt,
        ast.Eq: ast.NotEq, ast.NotEq: ast.Eq,                 # 比较：边界差一
        ast.Add: ast.Sub, ast.Sub: ast.Add, ast.FloorDiv: ast.Div,
        ast.Div: ast.FloorDiv, ast.Mult: ast.Add,             # 算术
        ast.And: ast.Or, ast.Or: ast.And}                     # 逻辑


class Mutator(ast.NodeTransformer):
    """数出所有能变的地方；target 为第 k 个时，只把那一处改掉。"""

    def __init__(self, target=-1):
        self.target, self.count, self.hit = target, 0, None

    def _maybe(self, node, change):
        if self.count == self.target:
            before = ast.unparse(node)
            change(node)
            self.hit = (node.lineno, before, ast.unparse(node))
        self.count += 1

    def visit_Compare(self, node):
        self.generic_visit(node)
        if type(node.ops[0]) in SWAP:
            swap = lambda n: n.ops.__setitem__(0, SWAP[type(n.ops[0])]())
            self._maybe(node, swap)
        return node

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if type(node.op) in SWAP:
            self._maybe(node, lambda n: setattr(n, "op", SWAP[type(n.op)]()))
        return node

    def visit_BoolOp(self, node):
        self.generic_visit(node)
        self._maybe(node, lambda n: setattr(n, "op", SWAP[type(n.op)]()))
        return node

    def visit_Constant(self, node):                           # 整数常量加一
        if type(node.value) is int:
            self._maybe(node, lambda n: setattr(n, "value", n.value + 1))
        return node


def run_tests(folder, test_file):
    """在 folder 里跑测试；返回 True 表示全部通过。
    -B：不写 .pyc 缓存。同一秒内改写的同样长短的文件，缓存可能认不出它变了。"""
    cmd = [sys.executable, "-B", "-m", "unittest", "-q", test_file[:-3]]
    r = subprocess.run(cmd, cwd=folder, capture_output=True, timeout=60)
    return r.returncode == 0


def mutants(source):
    total = Mutator()
    total.visit(ast.parse(source))
    for k in range(total.count):
        m = Mutator(k)
        tree = m.visit(ast.parse(source))
        yield m.hit, ast.unparse(tree)


if __name__ == "__main__":
    target, test_file = sys.argv[1], sys.argv[2]
    source = open(target, encoding="utf-8").read()
    rows = []
    with tempfile.TemporaryDirectory() as d:
        shutil.copy(test_file, d)
        for (line, before, after), code in mutants(source):
            path = os.path.join(d, os.path.basename(target))
            with open(path, "w", encoding="utf-8") as f:
                f.write(code)
            killed = not run_tests(d, os.path.basename(test_file))
            rows.append({"line": line, "before": before, "after": after,
                         "killed": killed})
            print(f"第 {line:>2} 行  {before}  →  {after}   "
                  f"{'杀死' if killed else '存活'}")
    k = sum(r["killed"] for r in rows)
    print(f"{test_file}：{len(rows)} 个变异，杀死 {k} 个，"
          f"变异得分 {k / len(rows):.0%}")
    if len(sys.argv) > 3:
        with open(sys.argv[3], "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False)
