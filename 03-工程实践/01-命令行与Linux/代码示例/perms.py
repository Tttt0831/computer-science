"""权限位：八进制数字和 rwx 字母的对应。Linux 上用 chmod 设置，用 ls -l 查看。"""
import stat

MODES = [(0o644, "普通文件的默认值"), (0o600, "私钥、密码文件"), (0o755, "脚本、程序、普通目录"),
         (0o700, "只有自己能进的目录"), (0o750, "同组的人可以读、可以进入"), (0o777, "谁都能改：几乎总是错的")]

print("八进制  作为文件     作为目录     常见用途")
for m, use in MODES:
    print(f"{m:o}     {stat.filemode(stat.S_IFREG | m)}   {stat.filemode(stat.S_IFDIR | m)}   {use}")
print()
m = 0o754
bits = [(m >> s) & 7 for s in (6, 3, 0)]
print(f"拆开看 {m:o}：" + "，".join(f"{who} {b} = {'+'.join(str(v) for v in (4, 2, 1) if b & v) or '0'}"
                                    for who, b in zip(("所有者", "同组", "其他人"), bits)))
print("其中 4 = r（读），2 = w（写），1 = x（执行；对目录是“进入”）")
