# 自动化反例数据库（R11 交付项，2026-12-11 启用）

规则：
1. 每个反例一个 JSON，编号 4 位递增；文件名 = 编号_主题.json。
2. 必须包含：发现方式、复现输入/条件、错误行为、修正 commit、回归测试路径。
3. 由 `tools/record_counterexample.py` 生成模板，禁止手改编号。
4. 每个反例必须有一条能再次捕获该缺陷的自动化测试，防止回退。

当前收录：
- 0001 bf16 RNE 朴素进位把 payload NaN 转成 -0（已修 b938ad8，回归 test_bf16_rne_bounds.py）
- 0002 GDN conv+scan v1 每线程整行 128 float 导致 VGPR 256 打满 + private 溢出（已修 17361e2，回归 as 审计 grep scratch 计数）
