def squares(limit):
    for value in range(limit):
        yield value * value

generator = squares(4)
print(next(generator))
print(list(generator))
print(list(generator))
print(sum(x * x for x in range(4)))
