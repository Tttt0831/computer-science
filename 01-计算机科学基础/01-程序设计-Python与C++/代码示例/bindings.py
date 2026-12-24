def append_value(items):
    items.append(9)

def replace_local(items):
    items = [0]
    return items

first = [1, 2]
second = first
append_value(second)
print(first, second, first is second)
local = replace_local(second)
print(first, local)
a = 3
b = a
a = a + 1
print(a, b)
