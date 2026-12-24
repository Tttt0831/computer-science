def is_valid(score):
    return 0 <= score <= 100

def add_bonus(score, bonus=5):
    updated = score + bonus
    return min(updated, 100)

original = 80
result = add_bonus(original)
print(is_valid(original), result, original)
print(add_bonus(98, bonus=10))
