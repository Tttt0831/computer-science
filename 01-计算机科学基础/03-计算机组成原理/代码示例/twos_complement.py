def signed8(bits):
    if not 0 <= bits <= 255:
        raise ValueError('eight-bit pattern required')
    return bits - 256 if bits >= 128 else bits

negative_three = (-3) & 0xFF
assert negative_three == 253
assert signed8(negative_three) == -3
assert signed8(128) == -128
print(format(negative_three, '08b'), signed8(negative_three))
print(signed8((127 + 1) & 0xFF))
