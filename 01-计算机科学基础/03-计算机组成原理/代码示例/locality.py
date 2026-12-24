def misses(addresses):
    cache = [None] * 2
    count = 0
    for address in addresses:
        line = address // 4
        slot = line % 2
        if cache[slot] != line:
            count += 1
            cache[slot] = line
    return count

# 4x4 array, one byte per element in this model.
row_order = [row * 4 + column for row in range(4) for column in range(4)]
column_order = [row * 4 + column for column in range(4) for row in range(4)]
assert misses(row_order) == 4
assert misses(column_order) == 16
print(misses(row_order), misses(column_order))
