import sqlite3
from contextlib import closing
with closing(sqlite3.connect(':memory:')) as db:
    db.execute('CREATE TABLE students(id INTEGER PRIMARY KEY, name TEXT NOT NULL)')
    db.executemany('INSERT INTO students(id, name) VALUES (?, ?)',
                   [(1, 'Lin'), (2, 'Mei'), (3, 'Bo')])
    db.commit()
    rows = db.execute('SELECT id, name FROM students ORDER BY id').fetchall()
    assert rows == [(1, 'Lin'), (2, 'Mei'), (3, 'Bo')]
    print(rows)
