import sqlite3
from contextlib import closing
with closing(sqlite3.connect(':memory:', isolation_level=None)) as db:
    db.executescript("CREATE TABLE runs(id TEXT PRIMARY KEY NOT NULL); INSERT INTO runs VALUES('old');")
    db.execute('BEGIN')
    try:
        db.execute('ALTER TABLE runs ADD COLUMN code_version TEXT')
        db.execute('UPDATE runs SET code_version=? WHERE code_version IS NULL', ('unknown',))
        db.execute('PRAGMA user_version=2')
        db.execute('COMMIT')
    except Exception:
        db.execute('ROLLBACK')
        raise
    rows = db.execute('SELECT id,code_version FROM runs').fetchall()
    version = db.execute('PRAGMA user_version').fetchone()[0]
    assert rows == [('old','unknown')] and version == 2
    print(rows, version)
