"""1218 → 1038 发射次数的逐层台账（不重算、只对账）。

来源：
  * 原始普查：QSA 10 层 ×31 + GDN 30 层 ×30 + head 8 = 1218
  * 融合项（gap_attribution.json）：C1 20 + C4 80 + C5 40 + C6 40 = 180
本脚本把 180 次按家族分摊到层，并断言三层账目闭合；
不重新推导融合是否成立，只保证“数字对得上、每层可追溯”。
"""
from __future__ import annotations
import json
from pathlib import Path

GDN, QSA, HEAD = 30, 10, 8
PRE_GDN, PRE_QSA = 30, 31
FUSION = {"C1": 20, "C4": 80, "C5": 40, "C6": 40}
# 融合归属：C1 只作用于 QSA 层（10 层 ×2），C4/C5/C6 作用于全部 40 层
# C4 80/40=2 每层；C5 40/40=1；C6 40/40=1
PER_LAYER = {"C4": 2, "C5": 1, "C6": 1}


def main():
    assert PRE_QSA * QSA + PRE_GDN * GDN + HEAD == 1218
    rows, tot_pre, tot_post = [], 0, 0
    for L in range(GDN + QSA):
        gdn = L < GDN
        pre = PRE_GDN if gdn else PRE_QSA
        cut = PER_LAYER["C4"] + PER_LAYER["C5"] + PER_LAYER["C6"] + (2 if not gdn else 0)
        post = pre - cut
        rows.append({"layer": L, "type": "gdn" if gdn else "qsa",
                     "pre": pre, "fused": cut, "post": post})
        tot_pre += pre
        tot_post += post
    fused_c1 = 2 * QSA
    assert fused_c1 == FUSION["C1"]
    assert sum(FUSION.values()) == 180
    total_post = tot_post + HEAD
    assert tot_pre + HEAD == 1218, tot_pre
    assert total_post == 1038, total_post
    out = {"schema": "launch-census-v1", "pre_total": tot_pre + HEAD,
           "fused_total": sum(FUSION.values()), "post_total": total_post,
           "fusion_breakdown": FUSION,
           "per_layer_rule": {"gdn": {"pre": PRE_GDN, "fused": 4, "post": PRE_GDN - 4},
                              "qsa": {"pre": PRE_QSA, "fused": 6, "post": PRE_QSA - 6},
                              "head": HEAD},
           "rows": rows}
    Path("acceptance/perfsim/launch_census.json").write_text(json.dumps(out, indent=1))
    print(f"pre={out['pre_total']} fused={out['fused_total']} post={out['post_total']}")
    print(f"gdn {PRE_GDN}->{PRE_GDN-4}/层 ×{GDN}; qsa {PRE_QSA}->{PRE_QSA-6}/层 ×{QSA}; head {HEAD}")


if __name__ == "__main__":
    main()
