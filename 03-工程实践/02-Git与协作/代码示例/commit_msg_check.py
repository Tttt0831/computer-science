"""检查提交说明。可以单独运行，也可以当作 git 的 commit-msg 钩子。
运行：python commit_msg_check.py 说明文件      不合格时打印原因，退出码为 1
"""
import sys

VAGUE = {"fix", "update", "wip", "修改", "更新", "改了一下", "修复", "提交"}


def width(s):
    """显示宽度：一个汉字占两格。"""
    return sum(2 if ord(c) > 0x2E7F else 1 for c in s)


def problems(message):
    lines = [ln for ln in message.splitlines() if not ln.startswith("#")]
    subject = lines[0].strip() if lines else ""
    found = []
    if not subject:
        found.append("第一行（标题）是空的")
    elif subject.lower().rstrip(".。") in VAGUE:
        found.append(f"“{subject}”没有说明改了什么")
    if width(subject) > 50:
        found.append(f"标题太长：{width(subject)} 格，最多 50 格（约 25 个汉字）")
    if subject.endswith((".", "。")):
        found.append("标题末尾不要句号")
    if len(lines) > 1 and lines[1].strip():
        found.append("标题和正文之间要空一行")
    return found


if __name__ == "__main__":
    found = problems(open(sys.argv[1], encoding="utf-8").read())
    for p in found:
        print("提交说明不合格：" + p, file=sys.stderr)
    sys.exit(1 if found else 0)
