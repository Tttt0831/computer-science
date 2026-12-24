peak_gflops = 1000
bandwidth_gb = 100
for intensity in (0.5, 5, 20):
    upper_bound = min(peak_gflops, bandwidth_gb * intensity)
    print(intensity, upper_bound)
assert min(1000, 100 * 5) == 500
