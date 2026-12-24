from copy import deepcopy
original = [[1], [2]]
alias = original
shallow = original.copy()
deep = deepcopy(original)
original[0].append(9)
original[1] = [8]
print(alias)
print(shallow)
print(deep)
bad = [[0] * 3] * 2
bad[0][0] = 7
good = [[0] * 3 for _ in range(2)]
good[0][0] = 7
print(bad)
print(good)
