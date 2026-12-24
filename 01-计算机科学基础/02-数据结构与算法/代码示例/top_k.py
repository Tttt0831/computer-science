import heapq
def largest(values, k):
    if k < 0:
        raise ValueError('negative k')
    heap = []
    if k == 0:
        return heap
    for value in values:
        if len(heap) < k:
            heapq.heappush(heap, value)
        elif value > heap[0]:
            heapq.heapreplace(heap, value)
    return sorted(heap, reverse=True)

values = [3, 9, 1, 9, 5]
assert largest(iter(values), 3) == [9, 9, 5]
assert largest(values, 0) == []
assert largest([], 3) == []
print(largest(iter(values), 3))
