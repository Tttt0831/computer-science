"""第 1 章第 5 节：配置与密钥。
1) 三层配置：代码里的默认值 < 配置文件 < 环境变量，每一项都知道自己从哪来
2) 同一份制品，开发、预发布、生产三个环境只差环境变量
3) 密钥扫描：关键字规则 + 信息熵，以及误报
4) Git 记得一切：删掉密钥的提交之后，历史里还能找到它
所有文件都在临时目录里，运行完删除。"""
import math
import os
import random
import re
import shutil
import string
import subprocess
import tempfile
import tomllib
from collections import Counter
from pathlib import Path

DEFAULTS = {"port": 8000, "workers": 2, "log_level": "info", "debug": False,
            "model_path": "models/latest", "db_url": "sqlite:///dev.db",
            "timeout_s": 2.0}


class ConfigError(Exception):
    pass


def parse(value, like):
    """环境变量都是字符串：按默认值的类型转换。"""
    if isinstance(like, bool):
        if value.lower() not in ("true", "false", "1", "0"):
            raise ConfigError(f"应该是 true/false，得到 {value!r}")
        return value.lower() in ("true", "1")
    try:
        return type(like)(value)
    except ValueError:
        raise ConfigError(f"应该是 {type(like).__name__}，得到 {value!r}")


def load_config(path=None, env=None, prefix="APP_"):
    """返回 (配置, 每一项的来源)。未知的键和类型错误直接报错。"""
    env = os.environ if env is None else env
    cfg, src = dict(DEFAULTS), {k: "默认值" for k in DEFAULTS}
    if path and Path(path).exists():
        for k, v in tomllib.loads(Path(path).read_text(encoding="utf-8")).items():
            if k not in DEFAULTS:
                raise ConfigError(f"配置文件里有未知的键 {k!r}")
            cfg[k], src[k] = v, "配置文件"
    for k, v in env.items():
        if k.startswith(prefix):
            key = k[len(prefix):].lower()
            if key not in DEFAULTS:
                raise ConfigError(f"未知的环境变量 {k}")
            cfg[key], src[key] = parse(v, DEFAULTS[key]), "环境变量"
    return cfg, src


def pad(s, w):
    """按显示宽度补空格：汉字占两格。"""
    return s + " " * (w - sum(2 if ord(c) > 0x2E80 else 1 for c in s))


def entropy(s):
    """每个字符的香农熵（比特）：越接近随机，越高。"""
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


RULES = [
    ("私钥", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("口令赋值", re.compile(r"(?i)(password|passwd|secret|token|api_?key)"
                         r"\s*[=:]\s*[\"']([^\"']{6,})[\"']")),
]
HEX = re.compile(r"\b[0-9a-f]{20,}\b")
B64 = re.compile(r"[A-Za-z0-9+/_\-]{20,}")


def scan(root, allow=()):
    """逐行扫描。命中规则的报告；没命中规则的，再找 20 个字符以上的长串：
    十六进制串熵超过 3.0、其他串熵超过 4.0 的也报告（十六进制只有 16 种
    字符，熵最多 4）。allow 里的文件名模式不做熵检查。"""
    found = []
    for p in sorted(Path(root).rglob("*")):
        if not p.is_file() or ".git" in p.parts:
            continue
        rel = p.relative_to(root).as_posix()
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            hit = [name for name, rx in RULES if rx.search(line)]
            for name in hit:
                found.append((rel, i, name, line.strip()))
            if hit or any(re.fullmatch(a, rel) for a in allow):
                continue
            toks = [(t, 3.0) for t in HEX.findall(line)]
            toks += [(t, 4.0) for t in B64.findall(line) if not HEX.fullmatch(t)]
            for tok, limit in toks:
                if entropy(tok) > limit:
                    found.append((rel, i, f"高熵 {entropy(tok):.2f}", tok))
    return found


def put(path, text):
    Path(path).write_text(text, encoding="utf-8")


def git(repo, *args):
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull,
           "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_AUTHOR_NAME": "Demo", "GIT_AUTHOR_EMAIL": "demo@example.com",
           "GIT_COMMITTER_NAME": "Demo", "GIT_COMMITTER_EMAIL": "demo@example.com",
           "GIT_AUTHOR_DATE": "2026-03-02T10:00:00+08:00",
           "GIT_COMMITTER_DATE": "2026-03-02T10:00:00+08:00"}
    return subprocess.run(["git", *args], cwd=repo, env=env, capture_output=True,
                          text=True, encoding="utf-8", check=True).stdout


def main():
    tmp = Path(tempfile.mkdtemp())
    rng = random.Random(7)
    chars = string.ascii_letters + string.digits
    fake = "".join(rng.choice(chars) for _ in range(40))       # 一个假的密钥

    print("1) 三层配置：默认值 < 配置文件 < 环境变量")
    put(tmp / "app.toml", 'workers = 4\nlog_level = "warning"\n'
                                  'model_path = "models/v12"\n')
    env = {"APP_PORT": "9090", "APP_DEBUG": "true", "PATH": "…"}
    cfg, src = load_config(tmp / "app.toml", env)
    for k in DEFAULTS:
        print(f"   {k:<11} = {str(cfg[k]):<18} 来自{src[k]}")
    for bad in [{"APP_PORTT": "1"}, {"APP_DEBUG": "yes"}, {"APP_WORKERS": "四"}]:
        try:
            load_config(None, bad)
        except ConfigError as e:
            k, v = list(bad.items())[0]
            print(f"   {k}={v} → 报错：{e}")

    print("\n2) 同一份制品，三个环境")
    envs = {"开发": {"APP_DEBUG": "true", "APP_LOG_LEVEL": "debug"},
            "预发布": {"APP_WORKERS": "4", "APP_DB_URL": "postgres://stg/app"},
            "生产": {"APP_WORKERS": "16", "APP_DB_URL": "postgres://prod/app",
                   "APP_TIMEOUT_S": "0.5"}}
    keys = {"workers": 9, "debug": 7, "log_level": 11, "db_url": 21,
            "timeout_s": 9}
    print("   " + pad("环境", 8) + "".join(k.ljust(w) for k, w in keys.items()))
    for name, e in envs.items():
        c, _ = load_config(None, e)
        print("   " + pad(name, 8) + "".join(
            str(c[k]).ljust(w) for k, w in keys.items()))

    print("\n3) 扫描一个项目目录里的密钥")
    proj = tmp / "proj"
    proj.mkdir()
    put(proj / "settings.py",
        f'DEBUG = False\nAPI_KEY = "{fake}"\nTIMEOUT = 30\n')
    put(proj / "app.toml", 'db_user = "app"\npassword = "hunter2go"\n')
    put(proj / "deploy.pem", "-----BEGIN RSA PRIVATE KEY-----\n（略）\n")
    token = "".join(rng.choice(chars) for _ in range(32))
    put(proj / "deploy.sh", f'curl -H "Authorization: Bearer {token}" $URL\n')
    digest = "".join(rng.choice("0123456789abcdef") for _ in range(64))
    put(proj / "requirements.lock", f"numpy==2.2.6 --hash=sha256:{digest}\n")
    put(proj / "README.md", "运行：python serve.py --port 8000\n"
        "日志在 logs/app-2026-03-02.jsonl\n")
    for allow in [(), (r".*\.lock",)]:
        found = scan(proj, allow)
        tag = "不设白名单" if not allow else "锁文件不做熵检查"
        print(f"   {tag}：发现 {len(found)} 处")
        for rel, i, name, text in found:
            show = text if len(text) <= 36 else text[:33] + "…"
            print(f"     {pad(f'{rel}:{i}', 22)}{pad(name, 11)}{show}")
    words = ["hunter2go", "logs/app-2026-03-02.jsonl", digest, fake]
    print("   几个字符串的熵（比特/字符）：")
    for w in words:
        print(f"     {w[:24] + ('…' if len(w) > 24 else ''):<26}{entropy(w):.2f}")

    print("\n4) 提交了密钥，下一次提交删掉它")
    repo = tmp / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    shutil.copy(proj / "settings.py", repo / "settings.py")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "加上 API 调用")
    put(repo / "settings.py", 
        'import os\nDEBUG = False\nAPI_KEY = os.environ["API_KEY"]\nTIMEOUT = 30\n')
    git(repo, "commit", "-q", "-am", "密钥改从环境变量读")
    now = (repo / "settings.py").read_text(encoding="utf-8")
    print(f"   现在的 settings.py 里还有密钥吗？{'有' if fake in now else '没有'}")
    log = git(repo, "log", "--format=%h %s", "-S", fake)
    print("   git log -S 密钥 找到的提交：")
    for line in log.strip().splitlines():
        print("     " + line)
    old = git(repo, "show", "HEAD~1:settings.py")
    print(f"   git show HEAD~1:settings.py 里：{old.splitlines()[1][:22]}…")
    print("   任何拿到这个仓库的人都能看到它：唯一的补救是作废这个密钥、换一个新的")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
