def kruskal(nodes, edges):
    parent = {node: node for node in nodes}
    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node
    chosen = []
    for weight, left, right in sorted(edges):
        a, b = find(left), find(right)
        if a != b:
            parent[a] = b
            chosen.append((weight, left, right))
    if nodes and len(chosen) != len(nodes) - 1:
        raise ValueError('disconnected graph')
    return chosen
edges = [(4, 'A', 'C'), (1, 'A', 'B'), (2, 'B', 'C')]
chosen = kruskal(['A', 'B', 'C'], edges)
assert sum(weight for weight, _, _ in chosen) == 3
print(chosen)
