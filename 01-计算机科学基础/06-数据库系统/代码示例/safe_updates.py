import sqlite3
from contextlib import closing
with closing(sqlite3.connect(':memory:')) as db:
    db.execute('CREATE TABLE students(id INTEGER PRIMARY KEY, name TEXT)')
    db.executemany('INSERT INTO students VALUES(?, ?)', [(1, 'Lin'), (2, 'Mei')])
    suspicious = "Lin' OR 1=1 --"
    assert db.execute('SELECT id FROM students WHERE name=?', (suspicious,)).fetchall() == []
    db.execute('UPDATE students SET name=? WHERE id=?', ('Bo', 2))
    db.execute('DELETE FROM students WHERE id=?', (1,))
    db.commit()
    rows = db.execute('SELECT id, name FROM students ORDER BY id').fetchall()
    assert rows == [(2, 'Bo')]
    print(rows)
