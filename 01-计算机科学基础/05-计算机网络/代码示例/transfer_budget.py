data_bytes = 100_000_000
useful_Bps = 10_000_000
link_bps = 100_000_000
assert data_bytes / useful_Bps == 10
print('data_seconds:', data_bytes / useful_Bps)
print('ideal_link_MBps:', link_bps / 8 / 1_000_000)
