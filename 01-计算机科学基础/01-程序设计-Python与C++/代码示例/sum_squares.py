from statistics import median
from time import perf_counter
def sum_squares(limit):
    total = 0
    for value in range(limit):
        total += value * value
    return total
expected = 333283335000
assert sum_squares(10000) == expected
durations = []
for _ in range(9):
    start = perf_counter()
    result = sum_squares(10000)
    durations.append(perf_counter() - start)
assert result == expected
print("result:", result)
print("median_seconds:", median(durations))
