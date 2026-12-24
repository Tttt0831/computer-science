remaining = 3
while remaining > 0:
    print(remaining)
    remaining -= 1
for value in [2, -1, 6, 0, 9]:
    if value < 0:
        continue
    if value == 0:
        break
    print(value)
