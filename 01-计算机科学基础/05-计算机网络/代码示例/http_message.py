body = 'hello'.encode('utf-8')
wire = (b'HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n'
        + f'Content-Length: {len(body)}\r\n\r\n'.encode('ascii') + body)
header, separator, payload = wire.partition(b'\r\n\r\n')
if not separator:
    raise ValueError('incomplete headers')
lines = header.decode('ascii').split('\r\n')
fields = dict(line.split(': ', 1) for line in lines[1:])
assert len(payload) == int(fields['Content-Length'])
print(lines[0], payload.decode('utf-8'))
