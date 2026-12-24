import math
import sqlite3
class Registry:
    def __init__(self):
        self.db = sqlite3.connect(':memory:', isolation_level=None)
        self.db.execute('PRAGMA foreign_keys=ON')
        self.db.executescript('''
          CREATE TABLE datasets(id TEXT PRIMARY KEY NOT NULL);
          CREATE TABLE runs(
            id TEXT PRIMARY KEY NOT NULL,
            dataset_id TEXT NOT NULL REFERENCES datasets(id),
            code_version TEXT NOT NULL,
            seed INTEGER NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('running','succeeded')),
            metric REAL,
            CHECK((status='running' AND metric IS NULL)
               OR (status='succeeded' AND metric IS NOT NULL AND metric BETWEEN 0 AND 1)));
        ''')
    def register(self, run_id, dataset_id, code_version, seed):
        self.db.execute('INSERT INTO runs VALUES(?,?,?,?,?,NULL)',
                        (run_id, dataset_id, code_version, seed, 'running'))
    def finish(self, run_id, metric):
        if not math.isfinite(metric) or not 0 <= metric <= 1:
            raise ValueError('invalid metric')
        self.db.execute('BEGIN IMMEDIATE')
        try:
            cursor = self.db.execute('''
              UPDATE runs SET status='succeeded',metric=?
              WHERE id=? AND status='running'
            ''', (metric, run_id))
            if cursor.rowcount != 1:
                raise ValueError('missing run or illegal transition')
            self.db.execute('COMMIT')
        except Exception:
            self.db.execute('ROLLBACK')
            raise
    def best(self, dataset_id):
        return self.db.execute('''
          SELECT id,metric FROM runs WHERE dataset_id=? AND status='succeeded'
          ORDER BY metric DESC,id
        ''', (dataset_id,)).fetchall()
    def close(self):
        self.db.close()
registry = Registry()
try:
    registry.db.execute('INSERT INTO datasets VALUES(?)', ('data-v1',))
    registry.register('r1', 'data-v1', 'code-v1', 7)
    registry.register('r2', 'data-v1', 'code-v1', 8)
    registry.finish('r1', 0.8)
    for run_id, metric in [('r1', 0.9), ('r2', float('nan'))]:
        try:
            registry.finish(run_id, metric)
        except ValueError:
            pass
        else:
            raise AssertionError('invalid transition accepted')
    assert registry.best('data-v1') == [('r1',0.8)]
    assert registry.db.execute("SELECT status FROM runs WHERE id='r2'").fetchone()[0] == 'running'
    print(registry.best('data-v1'))
finally:
    registry.close()
