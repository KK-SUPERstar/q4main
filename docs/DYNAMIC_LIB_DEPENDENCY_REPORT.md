# 动态库依赖报告（2026-12-12，CPU 侧实测）

> 全部结论来自集群 CPU 计算节点上的真实 `ldd` / 导入实验（Slurm 1408050、1408176），
> 不是推理、不是仿真。GPU/DCU 申请数 = 0。

## 一、结论

`vllm_fl._C` 在**冻结容器 + 固定 libstdc++ + 真实 libglog.so.1** 下已可正常导入：
triton / xgrammar / llguidance / torch / vllm / vllm_fl / vllm_fl._C **7/7 OK**。
对照组（仅从 `LD_LIBRARY_PATH` 抽掉 glog 目录）精确复现 `ImportError: libglog.so.1`，
证明这条依赖链的唯一缺口就是 glog，且已由真实构建补齐（非软链伪造）。

## 二、冻结运行库（ABI_FREEZE 恢复结果）

| 组件 | 取值 | 校验 | 来源 |
|---|---|---|---|
| 容器镜像 | `ai4s-af3_dtk25042.sif` | 4,809,699,328 B | `/public/software/VersionHub/af3/` |
| sandbox | `q4sandbox`（已解包，复用） | 存在 | ABI_FREEZE 原口径 |
| libstdc++ | `libs/gcc13/libstdc++.so.6.0.32` | sha256 `6f727fd9…9861`（与冻结清单一致） | 冻结件 |
| **libglog.so.1** | `libs/glog1/lib64/libglog.so.1` | SONAME = `libglog.so.1`；GLIBCXX ≤ 3.4.21；GLIBC ≤ 2.14 | **glog v0.6.0 源码构建**（tar sha256 `8a83bf98…bad6`，Slurm 1408024，gcc 8.5） |
| **libmsgpackc.so.2** | `vendor/src/msgpack/lib/libmsgpackc.so.2` | SONAME = `libmsgpackc.so.2` | msgpack-c 3.3.0 conda-forge 包解包（pkg sha256 `6f0b78bd…2801`） |
| DTK | `/public/software/compiler/dtk-26.04` | env.sh 库目录 11 个 | 冻结 DTK 口径 |

`libglog.so.1` 是**上游构建系统产出的真实库**，soname 由 CMake 写入，不是改名的软链。
此前 `libs/alias/libglog.so.1 → torch/libglog-<hash>.so.0.0.0` 属于伪造（实体 soname 为 `libglog.so.0`），已删除并加门禁禁止复发。

## 三、`vllm_fl._C` 依赖解析（实测）

| `DT_NEEDED` | 解析结果 | 状态 |
|---|---|---|
| `libtorch.so` / `libc10.so` / `libtorch_cpu.so` / `libtorch_hip.so` | `<sp>/torch/lib/*`（RUNPATH 内的构建机绝对路径不可用，靠 LD_LIBRARY_PATH 前置） | OK |
| `libglog.so.1` | `libs/glog1/lib64/libglog.so.1` | OK（新） |
| `libstdc++.so.6` | `libs/gcc13/libstdc++.so.6` → GLIBCXX 3.4.32 | OK |
| `libgalaxyhip.so.5` / `libMIOpen.so.1` / `libhipblas.so.2` / `librccl.so.1` / `librocblas.so.4` … | `<DTK>/lib` 等 11 个子目录 | OK |
| `librocm_smi64.so.2` | `<DTK>/.hyhal/rocm_smi/lib` | OK（env.sh 提供） |
| `libmsgpackc.so.2`（由 `librocblas.so.4` 引入） | `vendor/src/msgpack/lib` | OK（新，集群 DTK 未随带） |

关键事实：`_C` 对 glog **没有任何未定义符号需求**（`readelf --dyn-syms` 中 0 个 google 符号），
`libglog.so.1` 纯粹是 `DT_NEEDED` 的 soname 解析要求——这也是为什么早期"指向 torch 旧 glog 的别名"能骗过加载器，
但按 SONAME 语义属于伪造，已被禁止。

## 四、自研内核库依赖

4 个生产库静态审计仍缺 `libgalaxyhip.so.5`，由 `<DTK>/lib` 提供（真机实测 `libq4gdncs.so`、
`libq4gemv_bf16_nt.so` 已成功 dlopen）。因此 `libq4moe_bf16.so`、`libq4hc_gemv.so`
未加载**不是依赖问题，是接线/守卫问题**（本轮已修复 MoE 侧接线，见集成整改报告）。

## 五、启动前置（强制）

`ops/launch/start_hygon.sh` 现在按固定顺序构造 `LD_LIBRARY_PATH`，并在 `exec` 前强制运行
`tools/audit/abi_preflight.py`：

1. `libs/glog1/lib64` → 2. `libs/gcc13` → 3. `vendor/src/msgpack/lib` →
4. `<sp>/torch/lib`、`<sp>/torch.libs` → 5. DTK 11 个子库目录

预检 A1（冻结件哈希/SONAME）、A2（`ldd` 无 `not found`）、A3（禁止同名软链）、A4（安装态 `.so` 哈希）
任一失败即 `exit 3`，**正式优化验收模式不允许静默回退**。

## 六、复现命令

```bash
# 依赖解析 + 导入（CPU 节点，容器内）
sbatch acceptance/slurm/abi_load_probe2.sbatch

# 启动前 ABI 预检
$Q4PY tools/audit/abi_preflight.py --repo . --installed <site-packages>
```

证据文件：`acceptance/reports/abiload2-1408176.out`、`abiload-1408050.out`、
`acceptance/reports/evidence/abi-load2-1408176/`、`evidence/abi-glog-1408024/`。
