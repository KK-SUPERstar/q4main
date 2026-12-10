# BoltOPs Vendor Note

## Upstream

- Repository: <https://github.com/HYGON-AI/BoltOPs>
- Upstream commit: `8b2a68f5cc28900fdaae729904d3406429989b8f`
  (short: `8b2a68f`, committed 2026-12-10 16:58:23 +0800, author guochenyang)
- Upstream package version: `0.1.0` (`boltops/_version.py`)
- License: MIT — see [`LICENSE`](LICENSE) (Copyright 2026 Hygon Information
  Technology Co., Ltd.). This vendor copy keeps the upstream LICENSE and all
  source copyright/notices unchanged.

## Vendor record

- Vendored into: `third_party/boltops/` (this repository, `q4main`)
- Vendor date: 2026-12-11 (cluster time, CST)
- Vendor tarball sha256: `5d63329f3d271c0e24ea5e516f9de6ffde407976f81dd752d04f037524a9c69f`
- Staged / in-repo copy file count: **1094 files**
- Staged / in-repo copy total size: **9,658,534 bytes** (~9.22 MiB)

## Excluded before vendoring

The following were removed (VCS metadata, caches, build outputs, and local
artifacts). No source file was edited.

- `.git/` (VCS metadata), `.github/` kept, `.gitlab-ci.yml` / `.gitattributes`
  / `.gitignore` kept for auditability
- `__pycache__/`, `*.py[cod]`, `*.egg-info/`, `.eggs/`, `dist/`, `build/`
- `.pytest_cache/`, `.coverage`, `htmlcov/`, `.mypy_cache/`, `.ruff_cache/`
- `.triton/`, `*.ptx`, `*.cubin`, `*.hsaco`
- `*.log`, `*.lock`, `*.writer-lock/`, `.DS_Store`
- `optest_results/`, `m5out/`

## Difference from upstream

**None.** Vendor policy: do not modify internal implementation. The only
difference versus the upstream tree at commit `8b2a68f` is the exclusion of
the VCS/cache/build artifacts listed above. Any local change must live outside
this directory and be recorded in the q4main acceptance reports.

## Layout note

- Python package: `boltops/`
- Fused MoE: `boltops/fused_moe/` (public entry `boltops.fused_experts`)
- GDN recurrent: `boltops/fla/gdn/`
- Docs: `docs/` (including `docs/ops/fused_moe/` performance reports)
- Upstream tests: `test/` (not executed in this repo's CPU acceptance)
