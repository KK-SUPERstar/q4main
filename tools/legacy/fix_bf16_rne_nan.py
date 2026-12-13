#!/usr/bin/env python3
"""fix_bf16_rne_nan.py — 修正生产内核 bf16 RNE 转换的 NaN/Inf 缺陷（幂等）。

缺陷：from_f 用朴素 (u + 0x7FFF + lsb) >> 16。
  对尾数全 1 的 NaN（如 0x7FFFFFFF），加 0x8000 进位越过尾数打进符号位，
  得到 0x8000 = -0，NaN 被静默转成零。RNE 边界测试 test_bf16_rne_bounds.py 捕获。
修法：指数全 1 时直通高位并保证 NaN 尾数非 0；其余走原 RNE。

影响文件：ops/gfx936/lib/q4_moe_bf16_grouped.hip、q4_hc_gemv.hip
"""
import re
import sys

OLD = """__device__ __forceinline__ uint16_t from_f(float f) {
  uint32_t u = __float_as_uint(f);
  uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);{tail}
  return static_cast<uint16_t>(r >> 16);
}"""

NEW = """__device__ __forceinline__ uint16_t from_f(float f) {
  uint32_t u = __float_as_uint(f);
  // Inf/NaN 必须单独处理：朴素进位会让尾数全 1 的 NaN 溢出到符号位变成 -0
  if ((u & 0x7F800000u) == 0x7F800000u) {
    uint32_t hi = ((u >> 16) & 0x7FFFu) | ((u >> 31) << 15);
    if ((u & 0x7FFFFFu) != 0u && (hi & 0x7Fu) == 0u) hi |= 1u;  // NaN 尾数保非 0
    return static_cast<uint16_t>(hi);
  }
  uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);  // RNE
  return static_cast<uint16_t>(r >> 16);
}"""

PAT = re.compile(
    r"__device__ __forceinline__ uint16_t from_f\(float f\) \{\n"
    r"  uint32_t u = __float_as_uint\(f\);\n"
    r"  uint32_t r = u \+ 0x7FFFu \+ \(\(u >> 16\) & 1u\);[^\n]*\n"
    r"  return static_cast<uint16_t>\(r >> 16\);\n\}"
)


def main(paths):
    rc = 0
    for p in paths:
        src = open(p, encoding="utf-8").read()
        if "0x7F800000u" in src and "NaN 尾数保非 0" in src:
            print(f"{p}: already fixed")
            continue
        n = len(PAT.findall(src))
        if n != 1:
            print(f"{p}: FAIL pattern count={n}")
            rc = 1
            continue
        src = PAT.sub(lambda m: NEW, src, count=1)
        open(p, "w", encoding="utf-8").write(src)
        print(f"{p}: fixed")
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
