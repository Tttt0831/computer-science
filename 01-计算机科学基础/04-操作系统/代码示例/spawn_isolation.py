from multiprocessing import get_context
def work(values, connection):
    try:
        values.append(9)
        connection.send(values)
    finally:
        connection.close()
if __name__ == '__main__':
    context = get_context('spawn')
    receiver, sender = context.Pipe(duplex=False)
    original = [1, 2]
    process = context.Process(target=work, args=(original, sender))
    process.start()
    sender.close()
    try:
        if not receiver.poll(5):
            raise RuntimeError('no child result')
        changed = receiver.recv()
    finally:
        receiver.close()
        process.join(timeout=5)
        if process.is_alive():
            process.terminate()
            process.join()
    assert process.exitcode == 0
    assert original == [1, 2] and changed == [1, 2, 9]
    print(original, changed)
