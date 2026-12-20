# PAPER_VERSION v5.54.0 —— 论文数字的冻结版本

**冻结时间**：2026-12-09
**用途**：投稿期间，论文中的每个数字都必须能在本版本上复算出来。
任何后续修改走 v5.51+，并在 revision 记录中标注「改了什么、为什么、影响哪些数字」。

## 1. 版本绑定

| 项 | 值 |
|---|---|
| Skill 版本 | `5.54.0` |
| 归档包 | `tcm-docking-methods-v1.1.0-methods.tar.gz`（33 脚本 + 167 数据文件，994,498 B，SHA-256 `ad9ef6ab…` 见 `ARCHIVE_META.json`） |
| 归档 DOI | **分析管线 10.5281/zenodo.24982154**（v1.1.3-methods，33 脚本/167 数据文件，994,498 B，sha256 ad9ef6ab…）；CLI 仍为 10.5281/zenodo.24939278（v1.0.2） |
| 复现入口 | 归档内 `Makefile`（`make tables cross figures audit`）；覆盖率由 `zenodo_audit.py` 验证（14/14 方法学脚本在场，`new_doi_required=false`） |

## 2. 论文引用的数字 → 产物文件

| 论文位置 | 数字 | 产物 |
|---|---|---|
| Table V | holdout 0.350/0.500/0.750；主导骨架 0.700/0.909/1.000；非主导 0.000/0.000/0.231 | `holdout_validation.json` |
| Table U | DUD-E holdout 0.450/0.400；效率 1.13/1.00；非主导 0.405/0.333 | `blind_test_dude.json` |
| Table U2 | 三池 0.350/1.000/0.450，效率 0.35/1.00/1.13 | `tcm_dude_style_pool.json` + `holdout_validation.json` |
| Table U3 | TopN 收窄 0.625/0.775/0.850 | `tcm_dude_style_pool.json` |
| Table U4 | 反向检验 A=1.000，B 效率 0.96–1.15 | `ceiling_reverse_test.json` |
| Table U5 | 梯度 τ₉=−0.861/−0.750/−0.750；bootstrap CI；脚注 ⁂（最高箱 15→9 个 decoy，命中 1/10→4/10） | `decoy_similarity_gradient_absolute.json` + `gradient_multi_target.json` |
| Table U5b | 六靶点 τ：−0.762/−0.571/−0.571/−0.857/−0.810/−0.893；中位 −0.786，CI [−0.875,−0.571]；6/6 负 | `gradient_multi_target.json` |
| §4.s.3a | τ₉ / τ₅ / τ(满箱) 三套口径（EGFR −0.861 / −0.700 / −0.762） | 同上 + `cross_scorer_gradient.json` |
| §4.s.5 第三次失败 | 结构描述符 MAE 0.436（5/13）、structure-only 0.427（3/13）、cohesion 基准 0.276（6/13） | `descriptor_validation.json` + `descriptor_prereg.json` |
| Table U6 | LIT-PCBA 九靶点效率中位 0.938/0.312/0.187；**去泄漏后排序 9/9 不变、decoy 侧污染中位 0.0%** | `lit_pcba_multi_pool.json` + `lit_pcba_leakage_control.json` |
| §4.s.4 机制 | 最高相似箱非阳性 Top-10 槽位 83% 为骨架类似物 | `top10_slot_mechanism.json` |
| Figure 1 | 三列 | `fig1_gradient_and_efficiency.png` |
| Figure 2 | 跨打分器 τ 与富集倍数 | `fig2_cross_scorer.png` |
| Supplementary | 自匹配审计、撤回记录、legacy 口径、报告规范、**P90 预注册验证（负结果）** | `audit_selfmatch_all.json`、`CHANGELOG_v5.46_v5.48_retracted_claims.md`、`enrichment_report_bundle.json` |

## 3. 投稿前必须完成（不完成则不得声称）

1. ~~归档上传并取得新 DOI~~ 已完成：分析管线 DOI **10.5281/zenodo.24982154**（v1.1.3-methods，14/14 方法学脚本在场），Data Availability 已拆两条。
2. 图 Figure 1/2 由 `make_paper_figures.py` 重生成后与稿件版本号一致。
3. `legacy_caliber_scan.py` rc=0（正文无旧口径数字）；P90 诊断在正文中必须标为事后假设。
4. `enrichment_report_check.py` rc=0（七条报告规范齐备）。
5. `audit_selfmatch_all.py` rc=0（自比 0 次、无未判定调用点）。
6. `p90_validation.json` 的结论（P90 不可预测）已写进正文，摘要含"不提出新协议"的定位句。
7. 效率的任何输出都带「未校准（中位误差 0.361）」——`pool_diagnostic.py` 已强制。
8. 全文 τ 必须带下标（τ₉ / τ₅ / τ 满箱），不得平均或跨表比较；六靶点只用于「方向」结论。
9. 效率预测线已永久关闭（三次预注册失败）；正文不得出现「效率可预测/可校准」的表述。

## 4. 数字变更纪律

- 同一数字只允许有一个「正字」；旧值只能出现在 `legacy_self_match` 字段与撤回记录里。
- 任何跨池比较必须写成效率（观测/ceiling），不得写原始 holdout。
- 任何「方向可外推」的表述必须同时给出幅度（见 §4.s.3 三打分器家族）。
