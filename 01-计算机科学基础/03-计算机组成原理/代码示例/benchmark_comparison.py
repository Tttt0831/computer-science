from statistics import median
from time import perf_counter_ns

def loop_sum(values):
    total = 0
    for value in values:
        total += value
    return total

values = list(range(100_000))
expected = len(values) * (len(values) - 1) // 2
functions = {"A_loop": loop_sum, "B_builtin": sum}
samples = {name: [] for name in functions}
for _ in range(2):
    for function in functions.values():
        assert function(values) == expected

for trial in range(7):
    order = list(functions)
    if trial % 2:
        order.reverse()
    for name in order:
        start = perf_counter_ns()
        result = functions[name](values)
        elapsed_ns = perf_counter_ns() - start
        assert result == expected
        samples[name].append(elapsed_ns / 1_000_000)

for name, times in samples.items():
    print(name, "median_ms:", round(median(times), 4),
          "range_ms:", round(min(times), 4), round(max(times), 4))
print("checksum:", expected)
