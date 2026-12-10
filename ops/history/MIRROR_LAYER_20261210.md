# 镜像层超限处理（2026-12-10，重启开双卡前）

## 现象
关机弹窗报「当前镜像层大小 16.8 GB，超过平台 15 GB 限额」，提示迁移文件后再保存镜像。

## 定位
`du -xhd1 /`（`-x` 不跨挂载点，`/root/private_data` 是独立挂载的 ks_p300s_public，自动跳过）：

    43G  /            清理前合计
    20G  /root        其中 19.1G 是历史残留
    18G  /opt         dtk-26.04 17G，基础镜像，不可动
   5.9G  /usr         系统，不可动

`/root` 明细：

    6.1G  /root/venv310_build3      158 包，早期正式环境的构建源
    5.3G  /root/venv310_build2        8 包
    5.3G  /root/venv310_build        7 包
    2.6G  /root/.cache              pip/torch/hf 缓存
    139M  /root/.triton             运行时编译缓存，保留

这 19.1 GiB 正是落在容器可写层（即镜像层）里的部分，与平台报的 16.8 GB 量级吻合
（差值是未被计入的重复层与白化文件）。

**关键区分**：正式运行环境 `/root/private_data/qwen4_vllm/venv310` 是
`ks_p300s_public` 挂载上的**真实目录**（不是指向 /root/venv310_build3 的软链），
本来就不在镜像层内，因此未被清理、也不占 16.8 GB。106 GiB 权重同理。

## 处置
1. 先把三个旧 venv 的 `pip freeze` 存到 `ops/history/venv_{build,build2,build3}_freeze.txt`，
   共 7 / 8 / 158 包，日后需要可据此重建。
2. 删除三个旧 venv 与缓存：
   `rm -rf /root/venv310_build{,2,3}`、`rm -rf /root/.cache/{pip,torch,uv,triton,huggingface}`、
   `rm -rf /tmp/{pip-*,torchinductor_*,tmp*}`
3. 未动 `/opt/dtk-26.04`、`/opt/hyhal`、`/usr`、`/root/.triton`、`/root/private_data` 下任何内容。

## 结果
    / 合计      43G -> 24G
    /root       20G -> 158M
    overlay 已用 748G -> 731G（释放 17G）

完好性核对：`venv310` 335 个包、`python 3.10.12`；`model_qwen4_exp` 33 个 shard 齐全；
`venv310` 内 `torch` / `vllm` / `q4_opt` 均在。

## 注意
- `/opt/dtk-26.04` 是 17G 且不可删——它是基础镜像的一部分。若清到 15 GB 以下仍不够，
  说明基础镜像本身已接近限额，只能申请调额或换更小的基础镜像，不要再往系统目录动。
- 本次清理只影响容器可写层；重启后 `/root/private_data` 挂回，权重、venv、代码、`.so` 都在。
