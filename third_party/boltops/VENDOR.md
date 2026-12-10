# BoltOPs vendor record
- upstream: https://github.com/HYGON-AI/BoltOPs
- pinned commit: 8b2a68f5cc28900fdaae729904d3406429989b8f (ci: gate HCU tests on the ready-hcu label (#51))
- license: MIT (LICENSE file included verbatim)
- vendored: 2026-12-11, source tar from cloud-host shallow clone, .git excluded
- gfx936 evidence used for B01/B12: docs/ops/fused_moe/performance_report_qwen35_20260919.md,
  docs/ops/fla/gdn.md, docs/ops/generic/hc_combine_norm.md (1.35 TB/s ceiling)
- policy: read-only vendor. Any local patch goes to third_party/boltops-patches/ with upstream sha.
