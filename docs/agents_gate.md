
## 9. 代码质量门禁（2026-12-11 用户补充，强制自动化）

### 9.1 根因（同类错误≥2次的自动化防护依据）
- Z3/Python 脚本多变量定义遗漏（NameError×2）→ 提交前必须语法+导入+冒烟检查；
- PowerShell→ssh→bash 三层嵌套引号（×4）→ 源码修改一律上传脚本文件执行，禁止内联复杂引号；
- 多文件上传内容错乱（×1）→ 上传后必须 SHA256 双侧核对；
- 测试参数顺序/签名错误（×3）→ 生产 Patch 必须隔离副本干跑 + 接口冒烟。

### 9.2 统一入口 tools/preflight.py
所有 Python/Shell 变更、Slurm 提交、生产部署、Z3 证明前必须通过：
`$Q4PY tools/preflight.py <mode> [targets...]`
模式：py（语法+未定义名+导入冒烟）、shell（bash -n+ShellCheck）、
upload（本地/远端 SHA256 核对）、patch（隔离副本干跑+锚点唯一性+幂等）、
z3（先证前提 SAT 再证反例 UNSAT）、submit（py+shell+结果目录绑定预检）。

### 9.3 工具链
Ruff（未定义名/语法/轻量 lint）与 ShellCheck 离线部署 vendor/wheels；
Pyright/clang-tidy 按 DTK 环境可用性启用；不可用项用 py_compile+ast 兜底并如实记录。

### 9.4 结果目录
每个作业结果目录绑定 JobID + git_sha + 输入文件 SHA256，禁止旧 JSON 冒充本轮结果。

### 9.5 纪律
同类错误连续两次：必须根因分析 + 自动化防护，禁止无限试错。
数学驱动研发、R01～R11、30 项整改、历史任务全部继续有效。
