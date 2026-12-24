def pair(values, target):
    left, right = 0, len(values) - 1
    while left < right:
        total = values[left] + values[right]
        if total == target:
            return left, right
        if total < target:
            left += 1
        else:
            right -= 1
    return None

assert pair([], 5) is None
assert pair([2], 4) is None
assert pair([1, 2, 4, 7], 9) == (1, 3)
print(pair([1, 2, 4, 7], 9))
