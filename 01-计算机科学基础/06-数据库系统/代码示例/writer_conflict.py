import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
with TemporaryDirectory() as directory:
    path = Path(directory) / 'lock.db'
    with closing(sqlite3.connect(path, isolation_level=None)) as first,              closing(sqlite3.connect(path, isolation_level=None, timeout=0)) as second:
        first.execute('CREATE TABLE item(value INTEGER)')
        first.execute('BEGIN IMMEDIATE')
        try:
            try:
                second.execute('BEGIN IMMEDIATE')
            except sqlite3.OperationalError as error:
                if 'locked' not in str(error).lower():
                    raise
                print('second writer blocked')
            else:
                second.execute('ROLLBACK')
                raise AssertionError('unexpected concurrent writer')
        finally:
            first.execute('ROLLBACK')
