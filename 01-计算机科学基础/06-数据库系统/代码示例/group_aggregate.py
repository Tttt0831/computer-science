import sqlite3
from contextlib import closing
with closing(sqlite3.connect(':memory:')) as db:
    db.execute('CREATE TABLE grades(course TEXT, score INTEGER)')
    db.executemany('INSERT INTO grades VALUES(?, ?)',
                   [('Python', 80), ('Python', 100), ('SQL', 50), ('SQL', 70)])
    rows = db.execute('''
      SELECT course, COUNT(*), AVG(score) FROM grades
      GROUP BY course HAVING AVG(score) >= 80 ORDER BY course
    ''').fetchall()
    assert rows == [('Python', 2, 90.0)]
    print(rows)
