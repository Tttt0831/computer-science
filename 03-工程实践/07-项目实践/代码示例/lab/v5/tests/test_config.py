"""配置的测试：能覆盖，键名、类型、取值写错了要报错。"""
import os
import unittest

from clf import config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(ROOT, "config.json")


class Config(unittest.TestCase):
    def test_defaults(self):
        cfg = config.load(PATH)
        self.assertEqual(cfg["split"], "chapter")
        self.assertTrue(os.path.isabs(cfg["data"]))

    def test_override(self):
        cfg = config.load(PATH, ["train.py", "--set", "alpha=1", "ngram=[1,3]"])
        self.assertEqual((cfg["alpha"], cfg["ngram"]), (1, [1, 3]))

    def test_unknown_key(self):
        with self.assertRaises(SystemExit):
            config.load(PATH, ["--set", "aplha=1"])

    def test_wrong_type(self):
        with self.assertRaises(SystemExit):
            config.load(PATH, ["--set", "alpha=x"])

    def test_bad_choice(self):
        with self.assertRaises(SystemExit):
            config.load(PATH, ["--set", "split=time"])


if __name__ == "__main__":
    unittest.main()
