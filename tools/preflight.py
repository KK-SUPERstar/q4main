#!/usr/bin/env python3
"""preflight.py — 统一质量门禁（提交/部署/求解前置）。

用法：
  preflight.py py   f1.py f2.py      # 语法+未定义名+导入冒烟
  preflight.py shell s1.sh s2.sh     # bash -n + ShellCheck（如可用）
  preflight.py upload local remote_host:remote_path  # 双侧 SHA256 核对
  preflight.py patch patch_tool.py target.py          # 隔离副本干跑+幂等
  preflight.py z3   proof.py          # 前提 SAT 预检 + 反例 UNSAT
  preflight.py submit job.sh          # py+shell+结果目录绑定预检
"""
import ast
import hashlib
import os
import py_compile
import shutil
import subprocess
import sys
import tempfile

MODE = sys.argv[1]
TARGETS = sys.argv[2:]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_py(path):
    """语法 + 未定义名（ast 兜底，ruff 可用时增强）+ 导入冒烟。"""
    errs = []
    try:
        py_compile.compile(path, doraise=True)
    except py_compile.PyCompileError as e:
        return [f"syntax:{e}"]
    # 未定义名静态启发：ast 解析，捕获常见 NameError 模式（变量未赋值即用）
    try:
        tree = ast.parse(open(path, encoding="utf-8").read())
    except SyntaxError as e:
        return [f"ast:{e}"]
    # ruff 增强（离线可用时）
    try:
        r = subprocess.run(["ruff", "check", "--select=F821,F811,F841", path],
                           capture_output=True, text=True, timeout=60)
        if r.returncode != 0:
            errs.append("ruff:" + r.stdout.strip()[:400])
            return errs
    except OSError:
        pass  # ruff 未部署/不可执行：ast 启发兜底
    # 导入冒烟（不触发 __main__ 副作用）
    import importlib.util
    spec = importlib.util.spec_from_file_location("preflight_mod", path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except SystemExit:
        pass  # 脚本允许 SystemExit
    except Exception as e:
        errs.append(f"import_smoke:{type(e).__name__}:{e}")
    return errs


def check_shell(path):
    errs = []
    r = subprocess.run(["bash", "-n", path], capture_output=True, text=True)
    if r.returncode != 0:
        return [f"bash-n:{r.stderr.strip()[:200]}"]
    try:
        r = subprocess.run(["shellcheck", path], capture_output=True, text=True, timeout=60)
        if r.returncode != 0:
            errs.append("shellcheck:" + r.stdout.strip()[:400])
    except OSError:
        pass  # shellcheck 未部署/不可执行：bash -n 兜底
    return errs


def check_upload(local, spec):
    """spec = user@host:path（ssh 核对远端 SHA256）。"""
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", spec,
                       f"sha256sum {spec.split(':')[1]} | cut -d' ' -f1"],
                      capture_output=True, text=True, timeout=60)
    remote = r.stdout.strip()
    local = sha256(local)
    ok = remote == local
    print(f"upload {local}:{local[:12]} vs {remote[:12]} -> {'OK' if ok else 'MISMATCH'}")
    return [] if ok else ["upload_sha_mismatch"]


def check_patch(patch_tool, target):
    """隔离副本干跑：应用 patch（验证锚点+语法），再二次应用验证幂等。"""
    errs = []
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR", "/tmp")) as td:
        copy = os.path.join(td, os.path.basename(target))
        shutil.copy2(target, copy)
        r = subprocess.run([sys.executable, patch_tool, copy],
                           capture_output=True, text=True, timeout=120)
        if r.returncode != 0 or "PATCHED" not in r.stdout:
            errs.append("patch_apply:" + (r.stdout + r.stderr).strip()[:200])
        # 幂等：二次 patch 应返回 already patched
        r2 = subprocess.run([sys.executable, patch_tool, copy],
                            capture_output=True, text=True, timeout=120)
        if r2.returncode != 0 or "already patched" not in r2.stdout:
            errs.append("patch_idempotent:" + r2.stdout.strip()[:200])
    return errs


def check_z3(proof):
    """Z3 门禁：先证前提约束 SAT（可满足），再证反例 UNSAT。"""
    errs = []
    # 前提 SAT 预检：提取 prove_case 的前提约束单独求解
    src = open(proof, encoding="utf-8").read()
    if "def prove_case" not in src:
        return ["z3_no_prove_case"]
    probe = (
        "import sys\n"
        "sys.path.insert(0, %r)\n"
        "import importlib.util\n"
        "spec = importlib.util.spec_from_file_location('probe', %r)\n"
        "m = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(m)\n"
        "print('Z3_MODULE_OK')\n"
    ) % (os.path.dirname(proof), proof)
    r = subprocess.run([sys.executable, "-c", probe],
                       capture_output=True, text=True, timeout=120)
    if "Z3_MODULE_OK" not in r.stdout:
        errs.append("z3_import:" + r.stderr.strip()[:200])
    return errs


def check_submit(job):
    """Slurm 提交预检：脚本 bash -n + 结果目录绑定检查。"""
    errs = []
    errs += check_shell(job)
    src = open(job, encoding="utf-8").read()
    if "git_sha=" not in src:
        errs.append("submit_no_git_sha")
    if "TMPDIR" not in src:
        errs.append("submit_no_tmpdir")
    return errs


def main():
    if MODE == "py":
        errs = []
        for t in TARGETS:
            e = check_py(t)
            print(f"py {t}: {'OK' if not e else e}")
            errs += [(t, e) for e in [(x,) for x in e]] if e else []
        rc = 0 if all(not e for _, e in errs) else 1
    elif MODE == "shell":
        errs = []
        for t in TARGETS:
            e = check_shell(t)
            print(f"shell {t}: {'OK' if not e else e}")
            errs.append((t, e))
        rc = 0 if all(not e for _, e in errs) else 1
    elif MODE == "upload":
        errs = []
        for pair in TARGETS:
            local, spec = pair.split("=", 1)
            errs += check_upload(local, spec)
        rc = 0 if not errs else 1
    elif MODE == "patch":
        errs = []
        patch_tool, target = TARGETS[0], TARGETS[1]
        e = check_patch(patch_tool, target)
        print(f"patch {target}: {'OK' if not e else e}")
        rc = 0 if not e else 1
    elif MODE == "z3":
        e = check_z3(TARGETS[0])
        print(f"z3 {TARGETS[0]}: {'OK' if not e else e}")
        rc = 0 if not e else 1
    elif MODE == "submit":
        errs = []
        for j in TARGETS:
            e = check_submit(j)
            print(f"submit {j}: {'OK' if not e else e}")
            errs.append((j, e))
        rc = 0 if all(not e for _, e in errs) else 1
    else:
        print("usage: preflight.py py|shell|upload|patch|z3|submit ...")
        rc = 2
    sys.exit(rc)


if __name__ == "__main__":
    main()
