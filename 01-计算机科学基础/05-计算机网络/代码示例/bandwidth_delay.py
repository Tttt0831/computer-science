bandwidth = 10_000_000
rtt = 0.1
window = 200_000
bdp = bandwidth * rtt
bound = min(bandwidth, window / rtt)
assert bdp == 1_000_000 and bound == 2_000_000
print('BDP_bytes:', int(bdp), 'window_bound_Bps:', int(bound))
