import sqlite3
from contextlib import closing
with closing(sqlite3.connect(':memory:')) as db:
    db.execute('CREATE TABLE samples(id TEXT PRIMARY KEY NOT NULL, entity_id TEXT, split TEXT)')
    db.executemany('INSERT INTO samples VALUES(?, ?, ?)',
                   [('s1','person-A','train'), ('s2','person-A','test'),
                    ('s3','person-B','train')])
    leaking = db.execute('''
      SELECT entity_id FROM samples GROUP BY entity_id
      HAVING COUNT(DISTINCT split)>1 ORDER BY entity_id
    ''').fetchall()
    assert leaking == [('person-A',)]
    print(leaking)
