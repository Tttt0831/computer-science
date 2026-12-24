def batches(values, size):
    if size <= 0:
        raise ValueError('positive batch size required')
    batch = []
    for value in values:
        batch.append(value)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch

result = list(batches(range(7), 3))
assert result == [[0, 1, 2], [3, 4, 5], [6]]
assert list(batches([], 2)) == []
print(result)
