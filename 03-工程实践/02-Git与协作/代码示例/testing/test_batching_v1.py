"""第一版测试：只试了一个“正好整除”的例子。"""
import unittest

from batching import batches, num_batches


class TestBatching(unittest.TestCase):
    def test_even(self):
        self.assertEqual(batches([1, 2, 3, 4], 2), [[1, 2], [3, 4]])

    def test_count(self):
        self.assertEqual(num_batches(4, 2), 2)


if __name__ == "__main__":
    unittest.main()
