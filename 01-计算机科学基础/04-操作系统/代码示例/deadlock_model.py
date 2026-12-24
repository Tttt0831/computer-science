def has_cycle(waiting):
    for start in waiting:
        path = set()
        current = start
        while current in waiting:
            if current in path:
                return True
            path.add(current)
            current = waiting[current]
    return False
assert has_cycle({'A': 'B', 'B': 'A'})
assert not has_cycle({'A': 'B', 'B': 'C'})
print(has_cycle({'A': 'B', 'B': 'A'}))
