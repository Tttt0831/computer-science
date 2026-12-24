import sqlite3
from contextlib import closing
with closing(sqlite3.connect(':memory:')) as db:
    db.execute('CREATE TABLE grades(score INTEGER)')
    db.executemany('INSERT INTO grades VALUES(?)', [(80,), (100,), (None,)])
    result = db.execute('SELECT COUNT(*), COUNT(score), AVG(score) FROM grades').fetchone()
    assert result == (3, 2, 90.0)
    assert db.execute('SELECT COUNT(*) FROM grades WHERE score = NULL').fetchone()[0] == 0
    assert db.execute('SELECT COUNT(*) FROM grades WHERE score IS NULL').fetchone()[0] == 1
    print(result)
