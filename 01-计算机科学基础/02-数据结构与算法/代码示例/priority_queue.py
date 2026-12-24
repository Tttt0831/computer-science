import heapq
tasks = [(3, 'render'), (1, 'urgent'), (2, 'load')]
heapq.heapify(tasks)
heapq.heappush(tasks, (1, 'backup'))
order = [heapq.heappop(tasks)[1] for _ in range(len(tasks))]
assert order == ['backup', 'urgent', 'load', 'render']
print(order)
