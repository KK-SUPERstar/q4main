# Qwen4-35B-A3B on Hygon DCU (gfx936) — BF16 TP2 Inference Stack (`q4main`)

English overview · [中文版 README](README.md) · [Documentation Index](docs/README.md) · [Changelog](CHANGELOG.md)

`q4main` is an inference optimization repository targeting **Qwen4-35B-A3B** on **Hygon DCU gfx936** accelerators. It covers vLLM / FlagOS production call-chain adaptations, custom HIP kernels (MoE, GEMV, HC, GDN, QSA, Head), runtime controls, FULL Graph capture, MTP speculative decoding, bit-exactness acceptance gates, and an independent candidate runtime, **Mono Runtime**.

> This is a source, patch, build-script and evidence repository — **not** a model-weight repository or a turnkey prebuilt Docker image. Model weights and certain binary dependencies must be provisioned externally (see [Quickstart](docs/QUICKSTART.md)).

## Performance Status (as of 2026-12-26)

| Status | Single-stream throughput | Configuration & metric definition | Notes |
| --- | --- | --- | --- |
| **Official production baseline** | **127.683 tok/s** (TPOT **7.832 ms/token**) | BF16 · TP2 · MTP K=2 · decode-only (excludes TTFT) · concurrency=1 | Formal external baseline (same-window A/B/A controls: 127.381 / 127.377 tok/s) |
| **Verified candidate** (not enabled by default) | **132.179 tok/s** (B2 repeat **132.148**) | Dense GEMV `mode=4` · `reference_exact=true` · `repeat_exact=true` | Net **+4.77 TPS (+3.76%)** in full-model A/B/A; all correctness/isolation gates passed |
| **Next R&D target** | **200 tok/s** (target TPOT 5.000 ms/token) | Keep BF16 (no INT8/FP8 quantization) | **Not reached**: needs **+56.64%** throughput or **-2.832 ms/token** TPOT vs baseline |

**Metric discipline:**
- `tok/s` above is **decode-only throughput** (`(n - first_token_cum_tokens) / (t_last - t_first)`), excluding TTFT. The corresponding **end-to-end throughput including TTFT (`e2e_tps`) was ~102–116 tok/s** in the same runs. Single-stream decode numbers do **not** represent multi-user concurrent throughput or long-context throughput.
- Older figures such as `111.472 tok/s` (2026-12-20 snapshot) and `20.5 tok/s` (early v0.1 48-token test) are **historical snapshots only**.
- Full statistical protocol (including why `tps_median` excludes the trailing repeat row) and raw JSON links: [docs/BENCHMARK.md](docs/BENCHMARK.md).

## Mono Runtime v1 Pre-release (`v0.1.0-rc.1`)

- **Tag**: [`v0.1.0-rc.1`](https://github.com/KK-SUPERstar/q4main/tree/v0.1.0-rc.1) — annotated tag object `a1ef5270` pointing to original commit `99dd54bc`.
- **GitHub Pre-release**: https://github.com/KK-SUPERstar/q4main/releases/tag/v0.1.0-rc.1 (explicitly marked **Pre-release**, not a production-stable release).
- **Package**: `q4_mono_runtime_v1_20261226.tar.gz` (351,596 B, SHA256 `f178ff69b867ad942a11facf4519960e10fb14344030c6890fe66b749dcd04f2`) — a **Mono Runtime overlay package**, without model weights or a full vLLM environment.
- **What `0.7775 ms` actually means**: in the standalone 40-layer runtime test (30 GDN + 10 QSA, BF16, TP2), a 40-layer Graph step ran at **11.68 ms/step with Host AR vs 12.46 ms/step with RCCL** — a **net time saving (recovery) of ~0.78 ms/step (0.7775 ms)**, bit-identical (`neq=0`) to RCCL. **It is NOT the total execution time of 40 layers**, nor the end-to-end production step gain. On the full model, layer-entry candidates delivered only ~0.8% and remain **disabled by default** (`Q4_MONO_RUNTIME=0`).

## Architecture (Target Schematic)

```text
OpenAI-Compatible API (/v1/completions, /v1/chat/completions)
        │
vLLM / FlagOS — Scheduler · Model Runner · MTP speculative decoding
        │
Q4 Mono Runtime (integration candidate — DEFAULT OFF in production)
  zero-copy weight binding · Graph lifecycle · shape dispatch · Host AR / RCCL + timeout guard
        │
  HC │ MoE │ GEMV │ GDN │ QSA │ Head   (custom HIP kernels & overlays)
        │
gfx936 Rank 0 / gfx936 Rank 1 (TP2, BF16, DTK 26.04)
```

Schematic of target architecture — not all Mono Runtime modules are enabled by default in production. Production default path uses vLLM/FlagOS + Q4 operator overlays.

## Verified Environment & Boundaries

- **Hardware**: 2× Hygon HCU gfx936 (65,520 MiB HBM per card), TP2, NUMA-aware CPU pinning.
- **Software**: DTK 26.04 (HIP 6.3.26113), Python 3.10.22, PyTorch 2.10.0, vLLM `0.32.0+flagos`, vllm-plugin-FL `0.5.0.dev0+g4856534`, FlagGems `5.4.0`.
- **Precision & weights**: BF16 weights (105.84 GiB, 33 safetensors) + FP32 GDN recurrent states; **no INT8/FP8 quantization** required for this route.
- **Acceptance gates**: `reference_exact=true` (token-by-token equality with frozen reference), `repeat_exact=true`, cross-request isolation / slot-reuse checks. `performance_pass` is a **speed-only threshold flag** and does not prove numerical equality.
- **Private DCU deployment**: supports offline / private deployment on Hygon DCU with OpenAI-compatible endpoints and rollback switches. Validated performance is single-stream; multi-concurrency throughput and long-context SLAs must be validated per customer workload (strict token parity currently relies on `--max-num-seqs 1`).
- **Commercial / technical support**: contact maintainer [@KK-SUPERstar](https://github.com/KK-SUPERstar) via GitHub Issues on this repository.

## Core Documentation

- [ARCHITECTURE.md](docs/ARCHITECTURE.md) — vLLM/FlagOS, Mono Runtime and kernel/communication structure
- [BENCHMARK.md](docs/BENCHMARK.md) — unified metrics, exact statistical protocol and raw evidence
- [QUICKSTART.md](docs/QUICKSTART.md) — environment preparation and OpenAI-compatible API startup
- [FEATURE_MATRIX.md](docs/FEATURE_MATRIX.md) — enabled-by-default, verified candidate, default-off and frozen/disproven features
- [ROADMAP.md](docs/ROADMAP.md) — path toward 150 and 200 TPS
- [KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md) — unsupported scenarios, concurrency limits, failed experiments and risks
- [Release Notes](packaging/RELEASE_NOTES.md) · [Docs Index](docs/README.md)

## License

Project-original code is licensed under the [Apache License 2.0](LICENSE), subject to third-party and upstream notices detailed in [NOTICE](NOTICE) and [docs/UPSTREAM_PROVENANCE.md](docs/UPSTREAM_PROVENANCE.md). External Hygon DTK SDK and model weights are governed by their own licenses.
