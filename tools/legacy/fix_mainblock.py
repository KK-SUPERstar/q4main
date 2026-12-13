p = "acceptance/perfsim/launch_targets.py"
s = open(p, encoding="utf-8").read()
old = 'if __name__ == "__main__":\n    closure()\n    main()\n'
assert s.count(old) == 1
s = s.replace(old, "", 1)               # 摘掉中间的主块
s = s.rstrip("\n") + "\n\n" + old.strip("\n") + "\n"   # 挪到文件尾
open(p, "w", encoding="utf-8").write(s)
print("moved")
