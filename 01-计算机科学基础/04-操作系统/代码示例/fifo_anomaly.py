from collections import deque
def fifo(requests, capacity):
    frames = deque()
    misses = 0
    for page in requests:
        if page not in frames:
            misses += 1
            if len(frames) == capacity:
                frames.popleft()
            frames.append(page)
    return misses
requests = [1, 2, 3, 4, 1, 2, 5, 1, 2, 3, 4, 5]
assert fifo(requests, 3) == 9
assert fifo(requests, 4) == 10
print(fifo(requests, 3), fifo(requests, 4))
