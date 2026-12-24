import sqlite3
from contextlib import closing
with closing(sqlite3.connect(':memory:')) as db:
    db.execute('CREATE TABLE grades(id INTEGER PRIMARY KEY, name TEXT, score INTEGER)')
    db.executemany('INSERT INTO grades VALUES(?, ?, ?)',
                   [(1, 'Lin', 80), (2, 'Mei', 95), (3, 'Bo', 95), (4, 'Yu', 40)])
    rows = db.execute('''
      SELECT name, score FROM grades WHERE score >= ?
      ORDER BY score DESC, id ASC LIMIT 2
    ''', (60,)).fetchall()
    assert rows == [('Mei', 95), ('Bo', 95)]
    print(rows)
