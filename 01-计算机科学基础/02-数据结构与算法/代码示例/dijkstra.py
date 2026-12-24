import heapq
def dijkstra(graph, start):
    if any(weight < 0 for edges in graph.values() for _, weight in edges):
        raise ValueError('negative edge')
    distance = {start: 0}
    queue = [(0, start)]
    while queue:
        current_distance, current = heapq.heappop(queue)
        if current_distance != distance[current]:
            continue
        for neighbor, weight in graph[current]:
            candidate = current_distance + weight
            if candidate < distance.get(neighbor, float('inf')):
                distance[neighbor] = candidate
                heapq.heappush(queue, (candidate, neighbor))
    return distance

graph = {'A': [('B', 4), ('C', 1)], 'B': [], 'C': [('B', 2)]}
result = dijkstra(graph, 'A')
assert result['B'] == 3
print(sorted(result.items()))
