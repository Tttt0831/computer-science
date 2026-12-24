import sqlite3
from contextlib import closing
with closing(sqlite3.connect(':memory:')) as db:
    db.execute('PRAGMA foreign_keys=ON')
    db.executescript('''
      CREATE TABLE students(id INTEGER PRIMARY KEY, name TEXT NOT NULL);
      CREATE TABLE grades(student_id INTEGER REFERENCES students(id),
                          score INTEGER NOT NULL CHECK(score BETWEEN 0 AND 100));
      INSERT INTO students VALUES(1, 'Lin');
    ''')
    db.execute('INSERT INTO grades VALUES(?, ?)', (1, 90))
    db.commit()
    for row in [(1, 101), (99, 80)]:
        try:
            db.execute('INSERT INTO grades VALUES(?, ?)', row)
        except sqlite3.IntegrityError:
            db.rollback()
        else:
            raise AssertionError('invalid grade accepted')
    rows = db.execute('SELECT student_id, score FROM grades').fetchall()
    assert rows == [(1, 90)]
    print(rows)
