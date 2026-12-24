from collections import deque
def distances(graph, start):
    distance = {start: 0}
    queue = deque([start])
    while queue:
        current = queue.popleft()
        for neighbor in graph[current]:
            if neighbor not in distance:
                distance[neighbor] = distance[current] + 1
                queue.append(neighbor)
    return distance

graph = {'A': ['B', 'C'], 'B': ['A', 'D'], 'C': ['A'], 'D': ['B'], 'E': []}
result = distances(graph, 'A')
assert result == {'A': 0, 'B': 1, 'C': 1, 'D': 2}
assert 'E' not in result
print(sorted(result.items()))
