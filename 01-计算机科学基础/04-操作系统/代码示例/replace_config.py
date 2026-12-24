import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
with TemporaryDirectory() as directory:
    root = Path(directory)
    target = root / 'config.json'
    pending = root / 'config.pending'
    target.write_text('{"version": 1}', encoding='utf-8')
    with pending.open('w', encoding='utf-8') as stream:
        json.dump({'version': 2}, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, target)
    result = json.loads(target.read_text(encoding='utf-8'))
    assert result == {'version': 2}
    assert not pending.exists()
    print(result['version'])
