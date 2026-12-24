import sqlite3
from contextlib import closing
with closing(sqlite3.connect(':memory:')) as db:
    db.execute('CREATE TABLE records(id INTEGER PRIMARY KEY, category TEXT, value INTEGER)')
    db.executemany('INSERT INTO records VALUES(?, ?, ?)',
                   [(i, 'A' if i % 2 == 0 else 'B', i) for i in range(100)])
    db.execute('CREATE INDEX records_category_value ON records(category, value)')
    sql = 'SELECT id FROM records WHERE category=? AND value>=? ORDER BY value'
    rows = db.execute(sql, ('A', 94)).fetchall()
    plan = db.execute('EXPLAIN QUERY PLAN ' + sql, ('A', 94)).fetchall()
    assert rows == [(94,), (96,), (98,)]
    assert plan
    print(rows, 'plan available:', bool(plan))
