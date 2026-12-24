from bisect import bisect_left
entries = sorted([(80, 1), (95, 2), (60, 3), (95, 4)])
left = bisect_left(entries, (80, -1))
right = bisect_left(entries, (96, -1))
found = entries[left:right]
assert found == [(80, 1), (95, 2), (95, 4)]
print(found)
