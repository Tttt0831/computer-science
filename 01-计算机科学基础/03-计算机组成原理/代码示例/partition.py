values = list(range(10))
workers = 3
chunks = [values[len(values) * i // workers:len(values) * (i + 1) // workers]
          for i in range(workers)]
partials = [sum(chunk) for chunk in chunks]
assert [x for chunk in chunks for x in chunk] == values
assert sum(partials) == sum(values) == 45
print([len(chunk) for chunk in chunks], partials, sum(partials))
