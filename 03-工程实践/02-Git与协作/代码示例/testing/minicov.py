"""从零写一个行覆盖率统计：运行测试时，用 sys.settrace 记下被测文件里执行过哪些行。
运行：python minicov.py 被测文件.py 测试文件.py [结果.json]
"""
import ast
import importlib
import io
import json
import os
import sys
import unittest


def statement_lines(path):
    """被测文件里所有“可执行语句”所在的行（文档字符串不算，它不产生执行事件）。"""
    tree = ast.parse(open(path, encoding="utf-8").read())
    docs = {node.body[0].lineno for node in ast.walk(tree)
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef))
            and node.body and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)}
    stmts = {node.lineno for node in ast.walk(tree) if isinstance(node, ast.stmt)}
    return stmts - docs


def run_with_trace(target, test_file):
    """在跟踪下导入并运行测试；返回执行过的行号和测试结果。"""
    target = os.path.normcase(os.path.abspath(target))
    hits = set()

    def tracer(frame, event, arg):
        if os.path.normcase(frame.f_code.co_filename) != target:
            return None                          # 别的文件里的函数不跟踪
        if event == "line":
            hits.add(frame.f_lineno)
        return tracer

    sys.path.insert(0, os.path.dirname(os.path.abspath(test_file)))
    sys.settrace(tracer)                 # 先开始跟踪再导入：def 那几行也算执行过
    try:
        module = importlib.import_module(os.path.basename(test_file)[:-3])
        suite = unittest.defaultTestLoader.loadTestsFromModule(module)
        result = unittest.TextTestRunner(stream=io.StringIO()).run(suite)
    finally:
        sys.settrace(None)
    return hits, result


if __name__ == "__main__":
    target, test_file = sys.argv[1], sys.argv[2]
    lines = statement_lines(target)
    hits, result = run_with_trace(target, test_file)
    missed = sorted(lines - hits)
    print(f"{test_file}：{result.testsRun} 个测试，"
          f"{'全部通过' if result.wasSuccessful() else '有失败'}")
    print(f"语句行 {len(lines)}，执行过 {len(lines & hits)}，"
          f"覆盖率 {len(lines & hits) / len(lines):.0%}；"
          f"没执行到的行：{missed or '无'}")
    if len(sys.argv) > 3:
        src = open(target, encoding="utf-8").read().splitlines()
        state = lambda i: "" if i not in lines else "hit" if i in hits else "miss"
        rows = [{"n": i, "text": t, "state": state(i)}
                for i, t in enumerate(src, 1)]
        with open(sys.argv[3], "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False)
