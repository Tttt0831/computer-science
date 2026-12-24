"""“马虎”的测试：每一行代码都跑到了，但几乎不检查结果。"""
import unittest

from batching import batches, num_batches


class TestBatching(unittest.TestCase):
    def test_runs_everything(self):
        batches([1, 2, 3], 2)                     # 只是调用，不看结果对不对
        batches([1, 2, 3], 2, drop_last=True)
        num_batches(3, 2, drop_last=True)
        with self.assertRaises(ValueError):
            batches([1], 0)
        self.assertEqual(num_batches(4, 2), 2)


if __name__ == "__main__":
    unittest.main()
