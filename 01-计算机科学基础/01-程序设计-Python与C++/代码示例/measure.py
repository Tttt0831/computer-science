from time import perf_counter
from statistics import median

def loop_total(values):
    total = 0
    for value in values:
        total += value
    return total

values = list(range(10000))
assert loop_total(values) == sum(values)
durations = []
for _ in range(7):
    start = perf_counter()
    result = loop_total(values)
    durations.append(perf_counter() - start)
assert result == 49995000
print("correct:", result)
print("median_seconds:", median(durations))
