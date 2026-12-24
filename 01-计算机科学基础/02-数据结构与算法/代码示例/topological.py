from collections import deque
def topological(graph):
    degree = {node: 0 for node in graph}
    for edges in graph.values():
        for neighbor in edges:
            degree[neighbor] += 1
    queue = deque(node for node in graph if degree[node] == 0)
    result = []
    while queue:
        node = queue.popleft()
        result.append(node)
        for neighbor in graph[node]:
            degree[neighbor] -= 1
            if degree[neighbor] == 0:
                queue.append(neighbor)
    if len(result) != len(graph):
        raise ValueError('cycle')
    return result

graph = {'prepare': ['train'], 'train': ['evaluate'], 'evaluate': []}
assert topological(graph) == ['prepare', 'train', 'evaluate']
try:
    topological({'A': ['B'], 'B': ['A']})
except ValueError:
    print('cycle rejected')
else:
    raise AssertionError('cycle accepted')
print(topological(graph))
