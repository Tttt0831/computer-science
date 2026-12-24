counter = 0
first_read = counter
second_read = counter
counter = first_read + 1
counter = second_read + 1
assert counter == 1
print('expected: 2, observed in this schedule:', counter)
