from collections import deque
queue = deque([('A', 5), ('B', 2), ('C', 1)])
clock = 0
completed = {}
trace = []
while queue:
    name, remaining = queue.popleft()
    used = min(2, remaining)
    trace.append(f'{name}:{clock}-{clock + used}')
    clock += used
    remaining -= used
    if remaining:
        queue.append((name, remaining))
    else:
        completed[name] = clock
assert completed == {'B': 4, 'C': 5, 'A': 8}
print(' '.join(trace))
print(sorted(completed.items()))
