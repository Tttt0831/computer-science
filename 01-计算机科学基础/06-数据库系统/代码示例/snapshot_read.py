import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
with TemporaryDirectory() as directory:
    path = Path(directory) / 'snapshot.db'
    with closing(sqlite3.connect(path, isolation_level=None)) as reader,              closing(sqlite3.connect(path, isolation_level=None)) as writer:
        assert reader.execute('PRAGMA journal_mode=WAL').fetchone()[0].lower() == 'wal'
        reader.execute('CREATE TABLE item(value INTEGER)')
        reader.execute('INSERT INTO item VALUES(1)')
        reader.execute('BEGIN')
        old = reader.execute('SELECT value FROM item').fetchone()[0]
        writer.execute('UPDATE item SET value=2')
        still_old = reader.execute('SELECT value FROM item').fetchone()[0]
        reader.execute('COMMIT')
        new = reader.execute('SELECT value FROM item').fetchone()[0]
        assert (old, still_old, new) == (1,1,2)
        print(old, still_old, new)
