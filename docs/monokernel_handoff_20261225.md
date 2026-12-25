# Qwen4 Monokernel l15 handoff — 2026-12-25

## Frozen state

- Correctness baseline tag: `exp-mono-l15` (`4824363656cd3b1253b0e85791dc629edabcbae4`)
- Frozen exact baseline tag: `exp-mono-exact-l5` (`276f04df90fd455e77a40191a0b2e2ee53a85fae`)
- Experimental fast tag (reference_exact FAIL, not deliverable): `exp-mono-prod-117tok` (`07ec1f1`)
- l15 production benchmark: **111.577 tok/s**, TPOT **8.962 ms**, E[tokens]=2.125 (base1220: 100.909 tok/s)
- l15 lib SHA256: `5883654cc5a2347da9aa67591052837f054fe86550e912132ec9ff739cf9d216`
- exact_l5 lib SHA256: `17119e10f1781ead882a70ac9dd23f98021aca20ed276099f43ab5a33591fc32`

## Preservation

- Local full archive (repo + frozen l5/l15 libs + reports + profiling evidence): `q4mono_handoff_full_20261225.tar.gz`, SHA256 `4b6ef5d3cc50d0a7a10e6e801fd9e40ee84d2cc16489b8e1cbb1e6e469a8fd95`
- CDN tar.gz: https://aka.doubaocdn.com/s/KUS8Mq0CnX
- CDN SHA256: https://aka.doubaocdn.com/s/UUVn2H4VrA
- Full git bundle / bare remote on [REDACTED_HOST]: `ssh://[REDACTED_USER]@[REDACTED_HOST]:[REDACTED_PORT]/public/home/[REDACTED_USER]/q4mono.git` (branch `master`, tags `exp-mono-*`); working copy `/public/home/[REDACTED_USER]/q4mono`

## Notes

- The libaibai2 GPU container stopped accepting SSH authentication before final remote cleanup; frozen l5/l15 `.so` files and all synced source/reports were already pulled into local evidence tarballs and are included in the full archive above.
- Base1220 8117 was confirmed health=200 before the outage; current remote state could not be rechecked.
- If GPU access is restored: keep base1220 8117 stable, use exp_mono_prod 8118 for experiments, preserve BF16 + reference_exact/repeat_exact/cross-request isolation/token gates.