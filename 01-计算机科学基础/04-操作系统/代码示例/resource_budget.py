budget = 1000
reserve = 200
base_per_worker = 120
batch = 30
prefetch = 2
per_worker = base_per_worker + prefetch * batch
workers = (budget - reserve) // per_worker
estimated = reserve + workers * per_worker
assert workers == 4 and estimated == 920
print('workers:', workers, 'estimated_MiB:', estimated)
