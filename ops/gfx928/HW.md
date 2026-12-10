# gfx928 硬件与工具链事实（实测，2026-12-10）

本文件取代此前全部 gfx936 假设。凡与本文件冲突的旧结论一律作废。

## 设备

| 项 | 实测值 | 取得方式 |
|---|---|---|
| 架构 | **gfx928** (`gfx928:sramecc+:xnack-`) | `rocminfo` / `torch.cuda.get_device_properties().gcnArchName` |
| 型号 | **K500SM_AI** | `rocm-smi` / `rocminfo` Marketing Name |
| 卡数 | 2 | `rocm-smi` HCU[0..1] |
| 每卡显存 | 65520 MiB = 63.98 GiB | `rocm-smi --showmeminfo vram` |
| CU/卡 | 120 | `compute_processor_count` |
| Wavefront | 64 | `rocminfo` |
| 平台标识 | `hygon-k500sm-ai` | flag_gems 日志 |

## 软件

| 项 | 值 |
|---|---|
| DTK | 26.04（`/opt/dtk-26.04`，`/opt/dtk` 软链） |
| dcc | 25.10.0 |
| clang | 17.0.0 |
| torch | 2.10.0 |
| vllm | 0.32.0+flagos |
| flash_attn | 2.8.3+das185.dtk2604.torch2100 |

## 编译目标

所有自定义算子必须用 `--offload-arch=gfx928`。gfx906 / gfx936 产物在
本机不可加载，且**不得删除**——它们作为另一架构的历史证据独立保留：

    ops/gfx906/    gfx906 研发期源码与产物
    ops/gfx936/    上机前为 gfx936 准备的源码与清单（未在真机验证）
    ops/gfx928/    本文件所在，gfx928 唯一有效目标

核对二进制架构：

    strings lib/libq4gemv.so | grep -o 'gfx9[0-9a-f]*' | sort -u
    # 必须只出现 gfx928

## 已验证的 gfx928 冒烟（dlopen，同进程三库）

    {"dlopen":{"gemv":1,"gdn":1,"moe":1}}
    gemv lm_head  N=248320 K=2048   2.1018 ms  483.9 GB/s   err 7.041e-07
    gdn  blk=128 (v3 split=4)       0.0524 ms   81.02 GB/s  err 1.863e-08
    gdn  blk=256 (v2)               0.1036 ms   40.96 GB/s  err 1.490e-08
    moe  E=4 N=1024 K=2048 M=1      0.0412 ms  406.8 GB/s   err 2.565e-06

数值全部正确。但**性能全面低于 gfx906**（lv_head 1.33→2.10 ms，GDN 29.3→52.4 µs），
而本卡 CU 数是 gfx906 的近 2 倍。这不是卡慢，是这些 kernel 的 grid/分块
按 64 CU 与 gfx906 的 L2 尺寸调的，120 CU 上并行度与访存模式都不匹配。
所有分派阈值、split、ROWS 必须在本卡重扫。

## 启动环境的一个硬事实

`vllm._C` / `vllm._rocm_C` / `vllm._C_stable_libtorch` **均不存在**，这是
`0.32.0+flagos` 的正常形态（核心算子走 `vllm_fl`）。日志里这些
`Failed to import from vllm._C` 是 WARNING 而非错误，不要当成故障。

真正挡住启动的是 `vllm.model_executor.layers.rotary_embedding.common:223`
引用了 `vllm.vllm_flash_attn.layers.rotary`，而该包的 `__init__.py` 在
ROCm 上因 `_vllm_fa2_C` 缺失直接 `raise ImportError`，导致
`vllm.vllm_flash_attn` 不是可导入的包 → 一旦有任何 token 前向就崩。
已改为 `from flash_attn.layers.rotary import apply_rotary_emb`（签名一致，
`(x, cos, sin, interleaved=False, inplace=False, seqlen_offsets=0, cu_seqlens=None)`），
原文件备份在 `common.py.bak_q4`。
