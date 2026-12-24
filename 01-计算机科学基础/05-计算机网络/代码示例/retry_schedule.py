import random
rng = random.Random(7)
caps = [min(0.1 * (2 ** attempt), 1.0) for attempt in range(5)]
delays = [rng.uniform(0, cap) for cap in caps]
assert all(0 <= delay <= cap for delay, cap in zip(delays, caps))
print('caps:', caps)
print('jitter bounded:', all(0 <= d <= c for d, c in zip(delays, caps)))
