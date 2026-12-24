import unittest

def valid_mean(scores):
    valid = [score for score in scores if 0 <= score <= 100]
    if not valid:
        raise ValueError("no valid scores")
    return sum(valid) / len(valid)

class MeanTests(unittest.TestCase):
    def test_regular(self):
        self.assertEqual(valid_mean([80, 100]), 90)
    def test_filter_and_boundaries(self):
        self.assertEqual(valid_mean([-1, 0, 100, 101]), 50)
    def test_single(self):
        self.assertEqual(valid_mean([60]), 60)
    def test_empty_and_invalid(self):
        for scores in ([], [-1, 101]):
            with self.assertRaises(ValueError):
                valid_mean(scores)

if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(MeanTests)
    result = unittest.TestResult()
    suite.run(result)
    if not result.wasSuccessful():
        raise AssertionError(result.errors + result.failures)
    print(f"{result.testsRun} tests passed")
