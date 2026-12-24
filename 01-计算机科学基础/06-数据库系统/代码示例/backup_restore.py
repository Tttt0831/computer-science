import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
with TemporaryDirectory() as directory:
    path = Path(directory) / 'backup.db'
    with closing(sqlite3.connect(':memory:')) as source:
        source.execute('CREATE TABLE records(id INTEGER PRIMARY KEY, value TEXT)')
        source.execute('INSERT INTO records VALUES(?, ?)', (1, 'saved'))
        source.commit()
        with closing(sqlite3.connect(path)) as destination:
            source.backup(destination)
    with closing(sqlite3.connect(path)) as restored:
        rows = restored.execute('SELECT id,value FROM records ORDER BY id').fetchall()
        integrity = restored.execute('PRAGMA integrity_check').fetchone()[0]
        assert rows == [(1, 'saved')] and integrity == 'ok'
        print(rows, integrity)
