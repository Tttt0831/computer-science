import math
value = 0.1 + 0.2
print(value)
print(value == 0.3, math.isclose(value, 0.3, rel_tol=1e-12))
values = [1e16, 1.0, -1e16]
naive = 0.0
for item in values:
    naive += item
print(naive, math.fsum(values))
assert math.fsum(values) == 1.0
assert math.isnan(float('nan'))
