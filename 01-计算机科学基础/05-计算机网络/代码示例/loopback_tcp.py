import queue
import socket
import struct
import threading
def read_exact(stream, size):
    result = bytearray()
    while len(result) < size:
        chunk = stream.recv(size - len(result))
        if not chunk:
            raise EOFError('incomplete frame')
        result.extend(chunk)
    return bytes(result)
def read_frame(stream):
    size = struct.unpack('!I', read_exact(stream, 4))[0]
    if size > 1024:
        raise ValueError('frame too large')
    return read_exact(stream, size)
def send_frame(stream, message):
    stream.sendall(struct.pack('!I', len(message)) + message)
errors = queue.Queue()
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
    listener.bind(('127.0.0.1', 0))
    listener.listen(1)
    listener.settimeout(5)
    address = listener.getsockname()
    def serve():
        try:
            connection, _ = listener.accept()
            with connection:
                connection.settimeout(5)
                send_frame(connection, read_frame(connection).upper())
        except Exception as error:
            errors.put(error)
    server = threading.Thread(target=serve, daemon=True)
    server.start()
    try:
        with socket.create_connection(address, timeout=5) as client:
            send_frame(client, b'hello')
            result = read_frame(client)
    finally:
        server.join(timeout=6)
    if server.is_alive():
        raise RuntimeError('server did not stop')
    if not errors.empty():
        raise errors.get()
assert result == b'HELLO'
print(result.decode('ascii'))
