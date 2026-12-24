from bisect import bisect_left
def lower_bound(values, target):
    left, right = 0, len(values)
    while left < right:
        middle = (left + right) // 2
        if values[middle] < target:
            left = middle + 1
        else:
            right = middle
    return left

values = [1, 2, 2, 4]
for target in range(6):
    assert lower_bound(values, target) == bisect_left(values, target)
assert lower_bound([], 1) == 0
print(lower_bound(values, 2), lower_bound(values, 3))
