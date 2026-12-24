"""第 2 章第 5 节：新旧版本同时在线。
滚动发布的那几分钟里，老代码和新代码同时在跑，读写同一个数据库。
要把 users 表的 name 列改名成 display_name：
1) 一步到位：先改表再发布（或者反过来），总有一边的代码在报错
2) 扩展-收缩：加新列 → 双写 → 回填 → 只用新列 → 删旧列，每一步新旧代码都能跑
3) 收缩之后，就不能再回滚到老版本了
4) 接口也一样：新版本的响应多了一个字段、少了一个字段，老客户端会怎样
数据库是临时目录里真实的 SQLite 文件，每个“请求”都真的执行 SQL。"""
import json
import random
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

# 每个版本的代码：写一个用户、读一个用户
CODE = {
    "v1": ("INSERT INTO users(name) VALUES(?)",
           "SELECT name FROM users WHERE id=?"),
    "v1.5": ("INSERT INTO users(name, display_name) VALUES(?, ?)",   # 双写
             "SELECT COALESCE(display_name, name) FROM users WHERE id=?"),
    "v2": ("INSERT INTO users(display_name) VALUES(?)",
           "SELECT display_name FROM users WHERE id=?"),
}


def pad(s, w):
    """按显示宽度补空格：汉字占两格。"""
    return s + " " * (w - sum(2 if ord(c) > 0x2E80 else 1 for c in s))


def request(db, version, rng):
    """一半请求写一个新用户，一半读一个已有的用户。返回是否成功。"""
    ins, sel = CODE[version]
    try:
        if rng.random() < 0.5:
            name = f"user{rng.randrange(10 ** 6)}"
            args = (name, name) if ins.count("?") == 2 else (name,)
            db.execute(ins, args)
        else:
            n = db.execute("SELECT MAX(id) FROM users").fetchone()[0] or 1
            row = db.execute(sel, (rng.randint(1, n),)).fetchone()
            if row is not None and row[0] is None:
                return False                         # 读到了空名字
        return True
    except sqlite3.OperationalError:
        return False


def rollout(db, old, new, rng, per_step=200):
    """4 个实例逐个从 old 换成 new；每一步按当时的版本分布发 per_step 个请求。"""
    fails = []
    for k in range(5):                               # k 个实例已经是新版本
        versions = [new] * k + [old] * (4 - k)
        f = sum(not request(db, rng.choice(versions), rng) for _ in range(per_step))
        fails.append(f)
    return fails


def fresh(path):
    path.unlink(missing_ok=True)
    db = sqlite3.connect(path, isolation_level=None)
    db.execute("CREATE TABLE users(id INTEGER PRIMARY KEY, name TEXT)")
    rng = random.Random(0)
    for _ in range(100):
        request(db, "v1", rng)
    return db


def main():
    out = {}
    tmp = Path(tempfile.mkdtemp())             # 数据库放在临时目录里，最后删掉
    path = tmp / "app.db"
    print(f"SQLite {sqlite3.sqlite_version}；4 个实例，每换一个实例发 200 个请求")

    print("\n1) 一步到位")
    for order in ["先改表，再发布 v2", "先发布 v2，再改表"]:
        db, rng = fresh(path), random.Random(1)
        if order.startswith("先改表"):
            db.execute("ALTER TABLE users RENAME COLUMN name TO display_name")
            fails = rollout(db, "v1", "v2", rng)
        else:
            fails = rollout(db, "v1", "v2", rng)
            db.execute("ALTER TABLE users RENAME COLUMN name TO display_name")
        print(f"   {order}：每一步失败的请求 {fails}，共 {sum(fails)} 个")
        out[order] = fails
        db.close()

    print("\n2) 扩展-收缩")
    db, rng = fresh(path), random.Random(1)
    steps = []

    def phase(name, fails):
        steps.append([name, fails])
        each = f"  {fails}" if isinstance(fails, list) else ""
        total = sum(fails) if isinstance(fails, list) else fails
        print(f"   {pad(name, 40)}失败 {total}{each}")

    db.execute("ALTER TABLE users ADD COLUMN display_name TEXT")
    phase("扩展：加一列 display_name", sum(not request(db, "v1", rng)
                                         for _ in range(200)))
    phase("发布 v1.5：双写，读新列（没有就读旧列）", rollout(db, "v1", "v1.5", rng))
    done = db.execute("UPDATE users SET display_name = name "
                      "WHERE display_name IS NULL").rowcount
    phase(f"回填：补上 {done} 行老数据的新列", 0)
    phase("发布 v2：只读写新列", rollout(db, "v1.5", "v2", rng))
    db.execute("ALTER TABLE users DROP COLUMN name")
    phase("收缩：删掉旧列 name", sum(not request(db, "v2", rng)
                                   for _ in range(200)))
    bad = db.execute("SELECT COUNT(*) FROM users WHERE display_name IS NULL"
                     ).fetchone()[0]
    total = db.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    print(f"   最后：{total} 个用户，名字为空的 {bad} 个")
    out["expand"] = steps

    print("\n3) 收缩之后发现 v2 有问题，想回滚到 v1.5")
    fails = rollout(db, "v2", "v1.5", rng)
    print(f"   每一步失败的请求 {fails}：v1.5 还要写旧列 name，可它已经删掉了")
    print("   所以“删旧列”要等新版本稳定一段时间、确定不会再回滚以后再做")
    out["rollback"] = fails
    db.close()

    print("\n4) 接口：v2 把响应里的 score 改名成 confidence，还多了 model 字段")
    old_resp = {"label": "甲", "score": 0.91}
    new_resp = {"label": "甲", "confidence": 0.91, "model": "v2"}

    def strict(resp):                  # 严格的客户端：不认识的字段一律拒绝
        unknown = sorted(set(resp) - {"label", "score"})
        if unknown:
            raise ValueError("未知字段 " + ",".join(unknown))
        return resp["label"], resp["score"]

    def tolerant(resp):                # 宽容的客户端：只取自己要的字段
        return resp["label"], resp.get("score")

    for name, fn in [("严格的老客户端", strict), ("宽容的老客户端", tolerant)]:
        for tag, resp in [("老响应", old_resp), ("新响应", new_resp)]:
            try:
                r = fn(resp)
                print(f"   {name} 读{tag}：{r}")
            except (ValueError, KeyError) as e:
                print(f"   {name} 读{tag}：出错 {type(e).__name__} {e}")
    print("   宽容的客户端不怕多出来的字段，但去掉的字段它也拿不到"
          "（score 变成 None）：\n   字段只能加、不能删改；"
          "要删，也要先让所有客户端都不再用它")
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
