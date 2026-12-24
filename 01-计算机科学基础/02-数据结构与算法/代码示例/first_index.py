def first_index(values, target):
    for index, value in enumerate(values):
        if value == target:
            return index
    return -1

assert first_index([], 4) == -1
assert first_index([4, 2, 4], 4) == 0
assert first_index([4, 2, 4], 9) == -1
print(first_index([7, 3, 8], 3))
