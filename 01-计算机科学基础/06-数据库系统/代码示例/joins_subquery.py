import sqlite3
from contextlib import closing
with closing(sqlite3.connect(':memory:')) as db:
    db.executescript('''
      CREATE TABLE students(id INTEGER PRIMARY KEY, name TEXT);
      CREATE TABLE grades(student_id INTEGER, score INTEGER);
      INSERT INTO students VALUES(1,'Lin'),(2,'Mei'),(3,'Bo');
      INSERT INTO grades VALUES(1,80),(1,90),(2,95);
    ''')
    rows = db.execute('''
      SELECT s.name, COUNT(g.score) FROM students AS s
      LEFT JOIN grades AS g ON s.id=g.student_id
      GROUP BY s.id, s.name ORDER BY s.id
    ''').fetchall()
    assert rows == [('Lin', 2), ('Mei', 1), ('Bo', 0)]
    missing = db.execute('''
      SELECT name FROM students AS s
      WHERE NOT EXISTS(SELECT 1 FROM grades AS g WHERE g.student_id=s.id)
      ORDER BY s.id
    ''').fetchall()
    assert missing == [('Bo',)]
    print(rows)
    print(missing)
