def add8(left, right):
    carry = 0
    output = 0
    for bit in range(8):
        a = (left >> bit) & 1
        b = (right >> bit) & 1
        total = a + b + carry
        output |= (total & 1) << bit
        carry = 1 if total >= 2 else 0
    return output, carry
assert add8(255, 1) == (0, 1)
assert add8(127, 1) == (128, 0)
print(add8(255, 1), add8(127, 1))
