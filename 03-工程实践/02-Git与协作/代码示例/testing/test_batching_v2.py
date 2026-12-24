"""第二版测试：补上边界情况，再用大量随机组合检查两个函数之间的关系。"""
import random
import unittest

from batching import batches, num_batches


class TestBatching(unittest.TestCase):
    def test_even(self):
        self.assertEqual(batches([1, 2, 3, 4], 2), [[1, 2], [3, 4]])

    def test_uneven_keeps_last(self):
        self.assertEqual(batches([1, 2, 3, 4, 5], 2), [[1, 2], [3, 4], [5]])

    def test_uneven_drop_last(self):
        got = batches([1, 2, 3, 4, 5], 2, drop_last=True)
        self.assertEqual(got, [[1, 2], [3, 4]])

    def test_empty(self):
        self.assertEqual(batches([], 3), [])
        self.assertEqual(num_batches(0, 3), 0)

    def test_bad_size(self):
        for size in (0, -1):
            with self.assertRaisesRegex(ValueError, "size"):
                batches([1, 2], size)

    def test_count(self):
        self.assertEqual(num_batches(5, 2), 3)
        self.assertEqual(num_batches(5, 2, drop_last=True), 2)

    def test_properties(self):
        """性质测试：随机试 500 组参数，检查无论输入是什么都必须成立的关系。"""
        rng = random.Random(0)
        for _ in range(500):
            n, size = rng.randint(0, 40), rng.randint(1, 9)
            drop = rng.random() < 0.5
            items = list(range(n))
            got = batches(items, size, drop)
            # 两个函数的说法一致
            self.assertEqual(len(got), num_batches(n, size, drop))
            # 除了最后一批，每批都是满的
            self.assertTrue(all(len(b) == size for b in got[:-1]))
            # 顺序不变、不重复、不遗漏
            flat = [x for b in got for x in b]
            self.assertEqual(flat, items[:len(flat)])
            if not drop:
                self.assertEqual(flat, items)


if __name__ == "__main__":
    unittest.main()
