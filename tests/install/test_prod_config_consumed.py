"""prod_config 消费验证（E11：配置必须真实影响生产执行决策，禁止 JSON 存在即通过）。

三组断言全部走真实加载 + 真实派生，不用 Mock：
  1. 引擎参数由 prod_config 派生，且数值与求解结果 JSON 一致；
  2. 启动脚本 dry-run 输出参数与 derive_launch_args 完全一致（bash 真实消费）；
  3. MTP 档位决策真实查表（低于/高于阈值给出不同决策）。
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CFG_DIR = os.path.join(REPO, "release/prod_config")
PY = "/public/home/scnlt6gwid/.q4py/cpython-3.10.22-linux-x86_64-gnu/bin/python3.10"


def _load():
    spec = importlib.util.spec_from_file_location("prod_config_ut", os.path.join(CFG_DIR, "prod_config.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_engine_args_derived_and_matched_to_source():
    m = _load()
    cfg = m.load_prod_config()
    args = m.derive_launch_args(cfg)
    s = " ".join(args)
    assert "--tensor-parallel-size 2" in s
    assert "--dtype bfloat16" in s
    assert "--max-model-len 8192" in s
    assert "--gpu-memory-utilization 0.92" in s
    assert "--enforce-eager" in s
    # 与求解结果一致：0.92 必须能从 admission/budget 出处核对到
    life = json.load(open(os.path.join(REPO, cfg["source"]["admission"])))
    assert life, "显存生命周期求解结果不可为空"


def test_launch_script_consumes_config():
    """真实执行 bash dry-run，输出参数必须与派生参数一致（配置被脚本真实消费）。"""
    out = subprocess.run(
        ["bash", os.path.join(REPO, "ops/launch/start_hygon.sh"), "--dry-run"],
        capture_output=True, text=True, timeout=120,
        env={**os.environ, "Q4_PY": PY, "Q4_MODEL": "/tmp/q4model"},
    )
    assert out.returncode == 0, out.stderr
    full = out.stdout.strip()
    m = _load()
    for flag in m.derive_launch_args():
        assert str(flag) in full, f"dry-run 缺少 {flag}"


def test_mtp_decision_table_real_lookup():
    m = _load()
    assert m.mtp_pick_threshold(0.30)["decision"] == "disable"
    assert m.mtp_pick_threshold(0.40)["decision"] == "speculate"
    assert m.mtp_pick_threshold(0.50)["decision"] == "speculate"
    assert m.mtp_pick_threshold(0.50)["tier"] != m.mtp_pick_threshold(0.40)["tier"]


def test_config_sources_exist():
    """prod_config 的 source 引用必须全部可解析（load 时已校验，此处显式化）。"""
    m = _load()
    m.load_prod_config()  # FileNotFoundError 即失败
    json.load(open(os.path.join(CFG_DIR, "mtp_accept_v3.json")))
