"""数据的测试：按章划分的性质；清单对不上时拒绝训练。"""
import hashlib
import json
import os
import shutil
import tempfile
import unittest

from clf import config, data

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class ChapterSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = config.load(os.path.join(ROOT, "config.json"))
        cls.rows, _ = data.load(cfg["data"])
        cls.train, cls.test = data.split(cls.rows, "chapter", 0)

    def test_no_chapter_on_both_sides(self):
        both = ({(r["course"], r["chapter"]) for r in self.train} &
                {(r["course"], r["chapter"]) for r in self.test})
        self.assertEqual(both, set(), f"这些章两边都有：{sorted(both)}")

    def test_every_course_in_test(self):
        courses = lambda rows: {r["course"] for r in rows}
        self.assertEqual(courses(self.test), courses(self.rows))

    def test_nothing_lost(self):
        ids = sorted(r["id"] for r in self.train + self.test)
        self.assertEqual(ids, sorted(r["id"] for r in self.rows))

    def test_stable(self):
        """同一个种子分出来一样；换种子会换掉一些章。"""
        again = data.split(self.rows, "chapter", 0)[1]
        other = data.split(self.rows, "chapter", 1)[1]
        self.assertEqual([r["id"] for r in again], [r["id"] for r in self.test])
        self.assertNotEqual([r["id"] for r in other], [r["id"] for r in self.test])

    def test_folds(self):
        """交叉验证的每一折：验证集是若干整章，和训练部分不重叠；
        各折的验证集合起来正好是训练集。"""
        folds = data.folds(self.train, 2, 0)
        seen = []
        for tr, va in folds:
            chap = lambda rows: {(r["course"], r["chapter"]) for r in rows}
            self.assertEqual(chap(tr) & chap(va), set())
            self.assertEqual(chap(va) & chap(self.test), set())
            seen += [r["id"] for r in va]
        self.assertEqual(sorted(seen), sorted(r["id"] for r in self.train))


class Manifest(unittest.TestCase):
    """用临时目录里的两行小数据测清单校验，不碰真实数据。"""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "d.jsonl")
        with open(self.path, "w", encoding="utf-8", newline="\n") as f:
            f.write('{"text": "甲"}\n{"text": "乙"}\n')

    def tearDown(self):
        shutil.rmtree(self.dir)

    def manifest(self, **change):
        with open(self.path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        man = {"path": "d.jsonl", "rows": 2, "sha256": digest}
        man.update(change)
        p = os.path.join(self.dir, "data.json")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(man, f)
        return p

    def test_ok(self):
        rows, _ = data.load(self.manifest())
        self.assertEqual([r["text"] for r in rows], ["甲", "乙"])

    def test_changed_file(self):
        p = self.manifest()
        with open(self.path, "a", encoding="utf-8") as f:
            f.write('{"text": "丙"}\n')
        with self.assertRaises(SystemExit):
            data.load(p)

    def test_wrong_row_count(self):
        with self.assertRaises(SystemExit):
            data.load(self.manifest(rows=3))


if __name__ == "__main__":
    unittest.main()
