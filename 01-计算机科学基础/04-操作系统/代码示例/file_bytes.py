from pathlib import Path
from tempfile import TemporaryDirectory
with TemporaryDirectory() as directory:
    path = Path(directory) / 'message.txt'
    with path.open('w', encoding='utf-8', newline='\n') as output:
        output.write('hello\n')
    with path.open('rb') as stream:
        data = stream.read()
    assert data == b'hello\n'
    print(data.decode('utf-8').strip(), len(data))
