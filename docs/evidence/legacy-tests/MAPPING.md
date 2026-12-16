# 遗留测试归档与覆盖映射

归档位置：`/public/home/scnlt6gwid/archive/legacy-tests-0121-20261211`（工作树外，逐字节复制，SHA256 已核对）
生成时间：2026-12-11 08:07

`checks/` 声称取代遗留目录，本表逐函数核对这个声称是否成立。
缺失的函数会被列出并计入未解决问题，不会随目录一起消失。

| 遗留文件 | 遗留断言数 | 现行文件 | 现行断言数 | 覆盖 | 现行缺失的断言 |
|---|---:|---|---:|---|---|
| `test_cleanup_safety.py` | 11 | `test_cleanup_safety.py` | 11 | 是 | — |
| `test_crash_guard.py` | 7 | `test_crash_guard.py` | 7 | 是 | — |
| `test_fake_enginecore.py` | 8 | `test_fake_enginecore.py` | 8 | 是 | — |
| `test_gpu_gate.py` | 12 | `test_gpu_gate.py` | 12 | 是 | — |
| `test_proc_guard.py` | 10 | `test_proc_guard.py` | 11 | 是 | — |
| `test_proc_registry.py` | 10 | `test_proc_registry.py` | 10 | 是 | — |
| `test_proc_supervisor.py` | 12 | `test_proc_supervisor.py` | 12 | 是 | — |

未覆盖断言合计：**0** 条。

## 工作树移除状态

未移除：PermissionError: [Errno 13] Permission denied: 'test_cleanup_safety.py'

该目录仍由 root 拥有，已列入 `.gitignore` 排除；其断言覆盖情况见上表，归档副本已逐字节保存在工作树外。
