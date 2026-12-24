from collections import Counter
def insertion_sort(values):
    result = list(values)
    for i in range(1, len(result)):
        current = result[i]
        j = i - 1
        while j >= 0 and result[j] > current:
            result[j + 1] = result[j]
            j -= 1
        result[j + 1] = current
    return result

for values in ([], [1], [3, 1, 2, 1], [4, 3, 2, 1]):
    result = insertion_sort(values)
    assert result == sorted(values)
    assert Counter(result) == Counter(values)
print(insertion_sort([3, 1, 2, 1]))
