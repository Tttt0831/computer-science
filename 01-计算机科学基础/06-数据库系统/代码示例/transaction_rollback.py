import sqlite3
from contextlib import closing
with closing(sqlite3.connect(':memory:', isolation_level=None)) as db:
    db.execute('CREATE TABLE accounts(id INTEGER PRIMARY KEY, balance INTEGER CHECK(balance>=0))')
    db.executemany('INSERT INTO accounts VALUES(?, ?)', [(1,100),(2,20)])
    try:
        db.execute('BEGIN IMMEDIATE')
        db.execute('UPDATE accounts SET balance=balance-30 WHERE id=1')
        db.execute('UPDATE accounts SET balance=-1 WHERE id=2')
        db.execute('COMMIT')
    except sqlite3.IntegrityError:
        db.execute('ROLLBACK')
    rows = db.execute('SELECT id,balance FROM accounts ORDER BY id').fetchall()
    assert rows == [(1,100),(2,20)]
    db.execute('BEGIN IMMEDIATE')
    db.execute('UPDATE accounts SET balance=balance-30 WHERE id=1')
    db.execute('UPDATE accounts SET balance=balance+30 WHERE id=2')
    db.execute('COMMIT')
    result = db.execute('SELECT balance FROM accounts ORDER BY id').fetchall()
    assert result == [(70,),(50,)]
    print(rows, result)
