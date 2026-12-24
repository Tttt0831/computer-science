import struct
def encode(message):
    return struct.pack('!H', len(message)) + message
wire = encode(b'cat') + encode(b'x')
buffer = bytearray()
messages = []
for chunk in [wire[:1], wire[1:4], wire[4:6], wire[6:]]:
    buffer.extend(chunk)
    while len(buffer) >= 2:
        size = struct.unpack('!H', buffer[:2])[0]
        if size > 1024:
            raise ValueError('frame too large')
        if len(buffer) < 2 + size:
            break
        messages.append(bytes(buffer[2:2 + size]))
        del buffer[:2 + size]
if buffer:
    raise ValueError('truncated stream')
assert messages == [b'cat', b'x']
print([message.decode() for message in messages])
