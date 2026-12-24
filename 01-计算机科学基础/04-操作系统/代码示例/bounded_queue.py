from queue import Queue
from threading import Thread
queue = Queue(maxsize=2)
received = []
def consume():
    while True:
        value = queue.get(timeout=5)
        try:
            if value is None:
                return
            received.append(value * value)
        finally:
            queue.task_done()
thread = Thread(target=consume, daemon=True)
thread.start()
for value in range(5):
    queue.put(value, timeout=5)
queue.put(None, timeout=5)
thread.join(timeout=5)
if thread.is_alive():
    raise RuntimeError('consumer did not stop')
assert received == [0, 1, 4, 9, 16]
print(received)
