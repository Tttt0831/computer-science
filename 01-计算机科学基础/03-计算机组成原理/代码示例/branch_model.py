outcomes = [True, True, False, False, True]
prediction = True
misses = 0
for actual in outcomes:
    misses += prediction != actual
    prediction = actual
base_cycles = len(outcomes)
cycles = base_cycles + misses * 3
assert misses == 2 and cycles == 11
print('misses:', misses, 'model_cycles:', cycles)
