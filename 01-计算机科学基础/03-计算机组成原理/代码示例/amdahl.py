def speedup(fraction, factor):
    if not 0 <= fraction <= 1 or factor <= 0:
        raise ValueError('invalid model parameters')
    return 1 / ((1 - fraction) + fraction / factor)
assert abs(speedup(0.8, 4) - 2.5) < 1e-12
print(round(speedup(0.8, 4), 2), round(1 / (1 - 0.8), 2))
