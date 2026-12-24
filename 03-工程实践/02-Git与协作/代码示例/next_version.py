"""根据上一个版本标签以来的提交说明，算出下一个语义化版本号，并生成更新日志。
提交说明按约定写前缀：feat: 新功能，fix: 修复，类型后面加 ! 表示不兼容的改动。
在仓库目录里运行：python next_version.py
"""
import re
import subprocess


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True,
                          encoding="utf-8", check=True).stdout.strip()


def bump(version, subjects):
    """不兼容的改动 → 主版本号加一、后面归零；新功能 → 次版本号加一、修订号归零；
    只有修复 → 修订号加一；别的（文档、重构）→ 版本号不变。"""
    major, minor, patch = map(int, version.lstrip("v").split("."))
    kinds = [re.match(r"(\w+)(!?):", s) for s in subjects]
    if any(k and k.group(2) for k in kinds):
        return f"v{major + 1}.0.0", "主版本号"
    if any(k and k.group(1) == "feat" for k in kinds):
        return f"v{major}.{minor + 1}.0", "次版本号"
    if any(k and k.group(1) == "fix" for k in kinds):
        return f"v{major}.{minor}.{patch + 1}", "修订号"
    return version, "不变"


def changelog(subjects):
    groups = {"不兼容的改动": [], "新功能": [], "修复": [], "其他": []}
    for s in subjects:
        m = re.match(r"(\w+)(!?):\s*(.*)", s)
        if not m:
            groups["其他"].append(s)
        elif m.group(2):
            groups["不兼容的改动"].append(m.group(3))
        else:
            key = {"feat": "新功能", "fix": "修复"}.get(m.group(1), "其他")
            groups[key].append(m.group(3) if key != "其他" else s)
    return "\n".join(f"{name}：\n" + "\n".join(f"  - {x}" for x in items)
                     for name, items in groups.items() if items)


if __name__ == "__main__":
    last = git("describe", "--tags", "--abbrev=0")
    subjects = git("log", f"{last}..HEAD", "--format=%s").splitlines()[::-1]
    new, part = bump(last, subjects)
    print(f"上一个版本 {last}，之后 {len(subjects)} 个提交 → {part}变化 → {new}")
    print(changelog(subjects))
