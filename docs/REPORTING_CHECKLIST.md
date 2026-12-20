# 富集与 holdout 报告规范（Enrichment Reporting Checklist, v1.0）

> 用途：任何报告「EF / hits@N / holdout 命中率 / 富集倍数」的论文、补充材料或内部决策卡，
> 投稿前逐条打勾。每一条都对应一个**已被实测证明会导致数字改变**的变量，不是格式要求。
> 机检入口：`python scripts/enrichment_report_check.py --report <file>`（本清单第 1–7 条可自动核对）。

## 七条

| # | 必须声明 | 不声明的后果（实测） | 机检字段 |
|---|---|---|---|
| 1 | **池构造**：decoy 来源、与阳性的相似度分布（中位数 + P90），以及是否做物性匹配 | 同一打分规则、三个池 → hits@10 = 4/10、8/10、10/10（§4.s） | `pool_construction.decoy_rule`, `.decoy_sim_median` |
| 2 | **n_pos 与 topn**，以及二者的比值 | `n_pos ≤ topn` 时命中率被算术上限顶住，跨池不可比 | `n_pos`, `topn` |
| 3 | **ceiling = min(1, topn / N_pos_present)** | 不报 ceiling 的 holdout 数字无法判断是排序能力还是槽位容量 | `ceiling` |
| 4 | **归一化效率 = 观测 / ceiling**（而不是原始 holdout） | 原始 holdout 在池间可差 3 倍，效率差 0.35 vs 1.13 | `efficiency` |
| 5 | **不确定度**：n ≥ 30 用 block bootstrap 并报**覆盖率**，否则报**划分极差**；覆盖率 < 0.95 时不得把区间用于决策 | 20 块 bootstrap 在 DPP4 上覆盖 0.606，朴素 0.601 | `ci_method`, `ci_coverage` |
| 6 | **自匹配是否排除**（参考分子是否与自身比） | 不排除时 `Tanimoto(x,x)=1.0` 钉死槽位：Top8 恒 1.000、Top5 恒 0.000 | `self_match_handling` |
| 7 | **打分层是否包含对接 pose**（2D 相似度 / 3D 形状 / 物理打分），若含 pose 则声明引擎、版本、种子数 | 三家族方向一致但幅度不同：相似度类 4.5×→2.3×，物理打分器 1.1–3.9×→≈1× | `scorer_family`, `engine` |

## 两条禁忌

1. **不得跨池比较原始 holdout 速率**（必须换成效率）；也不得把 `holdout = 1.000` 解读为排序能力。
2. **不得由「方向一致」推出「幅度可迁移」**：三个打分器家族方向一致（τ 全为负），
   但幅度从 4.6× 降到 2.8×，且物理打分器在相似 decoy 箱上掉到随机水平（比值 0.56–1.43）。

## 一句可引用的表述（写进 Methods）

> Enrichment is reported as an efficiency against the slot ceiling `min(1, topn/N_pos)`,
> with the pool construction (decoy source and decoy–positive similarity distribution)
> stated explicitly, the reference self-match excluded from scoring, and uncertainty given
> as a partition range (or a block-bootstrap interval only where its coverage was verified
> at ≥ 0.95).

## 版本

- v1.0（2026-12-08）：基于 v5.49/v5.50 的实测（自匹配伪影、三池不可比、三打分器家族、LIT-PCBA 九靶点）建立。
- 变更规则：任何一条的增删必须同时给出「不遵守时数字会变成什么」的实测证据。
