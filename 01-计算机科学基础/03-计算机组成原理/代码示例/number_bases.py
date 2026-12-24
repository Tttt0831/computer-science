def binary(value):
    if value < 0:
        raise ValueError('non-negative integer required')
    if value == 0:
        return '0'
    digits = []
    while value:
        digits.append(str(value % 2))
        value //= 2
    return ''.join(reversed(digits))

assert binary(0) == '0'
assert binary(13) == '1101'
assert 0b1101 == 0xD == 13
print(binary(13), format(13, '04b'), format(13, '02X'))
