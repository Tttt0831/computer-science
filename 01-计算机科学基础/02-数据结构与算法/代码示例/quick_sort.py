def quick_sort(values):
    if len(values) <= 1:
        return list(values)
    pivot = values[len(values) // 2]
    smaller = [x for x in values if x < pivot]
    equal = [x for x in values if x == pivot]
    larger = [x for x in values if x > pivot]
    return quick_sort(smaller) + equal + quick_sort(larger)
for values in ([], [2], [3, 1, 3, 2], [4, 3, 2, 1]):
    assert quick_sort(values) == sorted(values)
print(quick_sort([3, 1, 3, 2]))
