# gfx936 真机环境核验（2026-12-10 18:0x）

机器：`crdnotebook-2130966537216475138-ac9nhstknb-33666`
通道：`ssh -p 58222 ac9nhstknb.2130966537216475138@ssh.zzai.scnet.cn`
仓库/权重：`/root/private_data/qwen4_vllm`，与上一台容器共享同一 private_data，
git HEAD `db64998`，9 个 tag 全在。代码与产物无需重传。

---

## 1. 架构确认（第 1 步，已完成）

`rocminfo` 在本容器不可用（见第 3 节），架构从 KFD 拓扑直读：

    /sys/class/kfd/kfd/topology/nodes/13/properties
    /sys/class/kfd/kfd/topology/nodes/14/properties
    gfx_target_version 90306      -> gfx936
    simd_count 320
    max_waves_per_simd 10
    num_sdma_engines 2, num_sdma_xgmi_engines 7
    vendor_id 7572 (0x1D94, Hygon)

**架构 = gfx936，两卡。** 与用户指令一致，不是上一轮的 gfx928。

`rocm-smi --showhw`：

    HCU  DID   SSID  VBIOS                 BUS
    0    6320  6330  6.314.002400Q.998011  0000:b5:00.0
    1    6320  6330  6.314.002400Q.998011  0000:d5:00.0
    每卡 vram 65520 MiB = 63.98 GiB

设备节点：`/dev/kfd`（major 501）、`/dev/dri/card6,card7`、`renderD133,renderD134`。
驱动 `hycu`，日志 `C-3000 hycu module is loaded`。

**未取到**：CU 数（`rocminfo` 的 `Compute Unit` 字段拿不到）。除 320 SIMD 外没有可信数字，
本文件不猜。

## 2. 软件栈（第 1 步，已完成）

| 项 | 值 |
|---|---|
| DTK | 26.04（`/opt/dtk` -> `/opt/dtk-26.04`） |
| torch | 2.10.0 |
| vllm | 0.32.0+flagos |
| 权重 | 33 shard 齐全 |

**修了一处环境缺陷**：`venv310/bin/` 里 72 个文件、**0 个 python 可执行**，
`pyvenv.cfg` 里 `base-executable = /usr/bin/python3.10` 存在但链接丢了。
已补：

    ln -sf /usr/bin/python3.10 venv310/bin/python3
    ln -sf python3 venv310/bin/python

补后 `./venv310/bin/python -V` = Python 3.10.12，torch 可导入。

## 3. 阻断项：GPU 运行时不可用（第 2 步起全部阻塞）

    torch.cuda.is_available() -> False
    torch.cuda.device_count()  -> 0
    torch.cuda.init()          -> RuntimeError: No HIP GPUs are available

`rocminfo` 原文：

    C-3000 hycu module is loaded
    hsa api call failure at .../rocminfo.cc:1230
    Call returned HSA_STATUS_ERROR_OUT_OF_RESOURCES:
    The runtime failed to allocate the necessary resources.
    This error may also occur when the core runtime library needs to
    spawn threads or create internal OS-specific events.

**根因锁定**：

    /proc/self/limits
    Max locked memory   65536   65536   bytes      <- hard limit，改不动

    ulimit -l unlimited  ->  Operation not permitted

HSA 初始化需要 mlock 远大于 64 KB 的内存，被容器 hard limit 卡死。
这是容器启动参数问题，不是代码或驱动问题：同一平台上一台容器
（`-70487`）memlock 正常，`rocminfo` 能正常列出设备。

**已尝试且全部无效的 workaround**：

| 变量 | 结果 |
|---|---|
| `HSA_ENABLE_INTERRUPT=0` | 仍 OUT_OF_RESOURCES |
| `HSA_USE_SVM=0` | 同上 |
| `HSA_ENABLE_SDMA=0` | 同上 |
| 三者组合 | 同上 |
| `HSA_NO_SCRATCH_RECLAIM=1` | 同上 |
| `ulimit -l unlimited` | Operation not permitted（hard limit 锁死） |

**需要平台侧动作**（任一即可）：

1. 重启容器时加 `--ulimit memlock=-1:-1`（首选）
2. 或加 `--cap-add IPC_LOCK`
3. 或确认本容器是否本来就该挂卡（当前能读到 VBIOS/VRAM，说明设备树在，
   但 HSA 用户态起不来）

在这个限制解除前，第 2 步（算子加载执行与数值验证）及之后全部无法开始，
**不是"没做"，是做不了**。

## 4. 已完成的可控部分：gfx936 编译链验证

不依赖 GPU，`hipcc --offload-arch=gfx936` 三库全部编出：

    gemv 24800 B  arch=gfx936
    gdn  44544 B  arch=gfx936
    moe  52448 B  arch=gfx936

产物 `strings` 只含 gfx936，无 gfx906/gfx928 残留。
**只证明能编译，没有任何一次在 gfx936 上的加载或执行**，不得当作已验证。

---

# 更正（同日）：memlock 不是根因，真死点是 /dev/kfd 的 ioctl EBADF

上一版把 `Max locked memory 65536` 判为根因。**该结论错误，此处撤回。**

## 证伪 memlock

raw `mmap(MAP_LOCKED)` 实测：

    4 MiB   x3 -> OK
    64 MiB  x3 -> OK
    256 MiB x3 -> OK

首次单发 1 MiB 返回 EAGAIN 属瞬时内存压力，不是限额。`RLIMIT_MEMLOCK` 并不挡这条路。

其余排除项：

| 假设 | 实测 | 结论 |
|---|---|---|
| cgroup 内存不够 | `memory.max` 126 GB，`current` 0.7 GB | 排除 |
| spawn 线程失败 | 300 线程全部创建成功 | 排除 |
| 事件对象创建失败 | eventfd / timerfd_create / epoll_create1 / memfd_create 全 OK | 排除 |
| 设备权限不足 | `/dev/kfd`、`/dev/dri/renderD133` 均可 open | 排除 |
| 可自行抬限制 | `CapEff=0xa80425fb`，无 CAP_SYS_RESOURCE(24)、CAP_IPC_LOCK(14)、CAP_SYS_ADMIN(21)，`CapBnd` 同样没有；`prlimit` 实测 Operation not permitted | 容器内不可能 |

## 真死点

用 LD_PRELOAD 拦 `ioctl` 抓失败调用：

    [iosh] FAIL fd=3(/dev/kfd) req=0xc0044ba4 -> Bad file descriptor

解码：`dir=3(RW) size=4 type='K'(0x4b) nr=0xa4`。该号不在
`/usr/include/linux/kfd_ioctl.h` 中，属 hycu 私有扩展。

设备节点 `crw-rw-rw- root:kvm 501,0`；KFD 拓扑可读（node 13/14，`name=beimeizhou`）；
但驱动在 ioctl 层直接以 EBADF 拒绝，HSA 随即报 `OUT_OF_RESOURCES` 并放弃初始化。

**为什么 rocm-smi 还能工作**：它走 sysfs + `/dev/dri`，不经 `/dev/kfd` 的计算 ioctl。
所以「能读到 VBIOS / VRAM」不能证明 HSA 可用。

## 结论

容器内无解，卡在 GPU 直通/驱动层，不在代码里。同平台容器 `-70487` 的 `rocminfo`
可正常列出设备，可作对照。需平台侧确认本容器的 `/dev/kfd` 是否完整可用。

验收标准：`rocminfo` 列出 2 个 gfx936 agent，且 `torch.cuda.device_count() == 2`。
