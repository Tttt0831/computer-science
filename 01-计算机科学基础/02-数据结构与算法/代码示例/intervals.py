def select(intervals):
    chosen = []
    finish = float('-inf')
    for start, end in sorted(intervals, key=lambda item: item[1]):
        if end <= start:
            raise ValueError('interval must have positive length')
        if start >= finish:
            chosen.append((start, end))
            finish = end
    return chosen

result = select([(0, 4), (1, 2), (2, 3), (3, 5)])
assert result == [(1, 2), (2, 3), (3, 5)]
print(result)
