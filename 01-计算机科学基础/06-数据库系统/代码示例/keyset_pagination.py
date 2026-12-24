import sqlite3
from contextlib import closing
with closing(sqlite3.connect(':memory:')) as db:
    db.execute('CREATE TABLE events(id INTEGER PRIMARY KEY, stamp INTEGER)')
    db.executemany('INSERT INTO events VALUES(?, ?)', [(1,10),(2,10),(3,11),(4,12)])
    first = db.execute('SELECT stamp,id FROM events ORDER BY stamp,id LIMIT 2').fetchall()
    stamp, event_id = first[-1]
    second = db.execute('''
      SELECT stamp,id FROM events
      WHERE stamp>? OR (stamp=? AND id>?)
      ORDER BY stamp,id LIMIT 2
    ''', (stamp, stamp, event_id)).fetchall()
    assert first + second == [(10,1),(10,2),(11,3),(12,4)]
    print(first, second)
