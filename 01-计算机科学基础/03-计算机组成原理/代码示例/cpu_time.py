instructions = 1_000_000_000
cpi = 2.0
frequency = 2_000_000_000
seconds = instructions * cpi / frequency
assert seconds == 1.0
print('seconds:', seconds)
