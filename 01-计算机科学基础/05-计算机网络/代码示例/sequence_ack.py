expected = 100
pending = {}
delivered = bytearray()
acknowledgments = []
for sequence, value in [(101, b'B'), (100, b'A'), (101, b'B'), (102, b'C')]:
    if sequence >= expected:
        pending[sequence] = value
    while expected in pending:
        delivered.extend(pending.pop(expected))
        expected += 1
    acknowledgments.append(expected)
assert delivered == b'ABC'
assert acknowledgments == [100, 102, 102, 103]
print(delivered.decode(), acknowledgments)
