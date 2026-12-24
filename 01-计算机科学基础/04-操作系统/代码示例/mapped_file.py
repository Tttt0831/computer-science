import mmap
from pathlib import Path
from tempfile import TemporaryDirectory
with TemporaryDirectory() as directory:
    path = Path(directory) / 'mapped.bin'
    path.write_bytes(b'abcd')
    with path.open('r+b') as stream:
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_WRITE) as region:
            region[1:3] = b'XY'
            region.flush()
    result = path.read_bytes()
    assert result == b'aXYd'
    print(result.decode('ascii'))
