from collections import OrderedDict
def faults(requests, capacity, lru):
    frames = OrderedDict()
    count = 0
    for page in requests:
        if page in frames:
            if lru:
                frames.move_to_end(page)
            continue
        count += 1
        if len(frames) == capacity:
            frames.popitem(last=False)
        frames[page] = None
    return count

requests = [1, 2, 3, 1, 4, 1]
assert faults(requests, 3, False) == 5
assert faults(requests, 3, True) == 4
print('FIFO:', faults(requests, 3, False), 'LRU:', faults(requests, 3, True))
