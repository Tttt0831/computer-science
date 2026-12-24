def simulate(addresses, line_bytes=4, slots=2):
    cache = [None] * slots
    hits = 0
    trace = []
    for address in addresses:
        line = address // line_bytes
        slot = line % slots
        hit = cache[slot] == line
        hits += hit
        cache[slot] = line
        trace.append('H' if hit else 'M')
    return hits, ''.join(trace)

hits, trace = simulate([0, 1, 4, 0, 8, 0])
assert (hits, trace) == (2, 'MHMHMM')
print(hits, trace)
