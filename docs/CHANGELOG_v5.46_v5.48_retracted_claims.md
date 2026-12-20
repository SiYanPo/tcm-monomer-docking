# 撤回记录：v5.46–v5.48 中被自匹配伪影污染的结论

**性质**：可随论文 Supplementary 公开的更正记录（审稿人可据此复算）。
**触发**：v5.49（2026-12-08）在补做「反向 ceiling 检验」时复现 v5.48 的 TopN 收窄结果，
发现 `1.000 → 0.000` 的阶跃点恰在 `n_pos`（8）处，与 `min(1, topn/n_pos)` 的 ceiling 预测不符，
根因是 `run_holdout` 让参考分子以 `Tanimoto(x,x)=1.0` 参与排序。
**范围**：只影响 holdout 路径；`null_calibration._ranking`、零分布、EF5_div 一直排除自匹配，未受影响。

---

## 1. 机制（一句话）

`n_pos − k_holdout` 个参考阳性被钉在 1.0 分，占据排序最前面的槽位；留出阳性只能排在其后。
阈值恰等于 `n_pos` 时表现为「全中」，低于它时表现为「全不中」。

## 2. 逐条撤回

| # | 被撤回的结论 | 出处 | 旧数字 | 更正后 |
|---|---|---|---|---|
| R1 | 「DUD-E 的样本内富集在 holdout 下不复现」 | v5.46 报告、`blind_test_dude.json` 的 `IN_SAMPLE_ENRICHMENT_NOT_REPRODUCED_UNDER_HOLDOUT` | holdout 0.050 / 0.025 | **0.450 / 0.400**（ceiling 0.40 → 效率 1.13 / 1.00）；标签改为 `SCAFFOLD_NULL_UNUSABLE_USE_HOLDOUT_ONLY` |
| R2 | 「非主导骨架的 holdout 命中率为 0」 | v5.46 报告、Table U | 0.000 / 0.000 | **0.405 / 0.333** |
| R3 | 「Top5=0.000 证明 1.000 是 ceiling 效应」 | v5.48 报告、论文表 U3 | Top5 0.000 / 0.000 / 0.500 | **0.625 / 0.775 / 0.850**（ceiling 0.625 / 0.714 / 0.833，效率 ≈1.00） |
| R4 | 「holdout 由 0.325 升到 1.00，故崩塌不可复现」 | v5.47/v5.48 报告 | 0.325 → 1.000 | 0.350 → 1.000（方向不变，但旧值含伪影；P0 的「崩塌说」已由 R1 撤回） |
| R5 | 「TCM 三靶点非主导骨架 Top10 = 0.00/0.00/0.077」 | SKILL.md v5.46 条、Table V | 0.000/0.000/0.077 | **0.000/0.000/0.231** |
| R6 | 「LOO 百分位 0.856/0.909/0.941、LOO-EF5 EGFR=2.40」 | `signal_navigation.json`（v5.50 才修） | 0.856/0.909/0.941；EF5 2.40 | **0.876/0.927/0.956；EF5 9.60**（决策档位不变：EGFR `RELATIVE_RANKING_ONLY`，VEGFR2/CDK2 `BUY_TOP5_3SCAFFOLD_PROBE`） |

## 3. 未撤回（复核后仍成立）

- 结构性上限 `ceiling = min(1, topn / N_pos_present)` 的定义与必要性；
- 「同一打分规则在不同池上给出 4/10、8/10、10/10」这一事实（样本内 hits@10 不受本次伪影影响，
  因为它走 `_ranking`）；
- 「holdout 命中率不能跨池按大小比较」——更正后**更成立**：0.350 / 1.000 / 0.450 分别度量
  排序能力 / 槽位容量 / 槽位饱和下的排序能力；
- 聚类稳健区间覆盖率不足（DPP4 0.921 < 0.95）→ 主表不放任何区间。

## 4. 为什么必须公开而不是悄悄修好

1. 审稿人复算时会先看到旧 JSON 与旧报告的 0.050；不交代来源，等于让「数字变好」无法解释。
2. 伪影的形状（阈值 = n_pos 处阶跃）与 ceiling 的形状**完全一致**，任何人重做都可能踩同一个坑；
   把它写出来，等于给领域一个可识别的特征（见 `audit_selfmatch_all.py` 的静态/动态双层审计）。
3. 更正后结论方向不变、幅度变化，属于「口径更正」而非「结果反转」——这类更正最适合公开，
   因为它证明的是流程能自纠，而不是结果好看。

## 5. 复算入口

```bash
P=C:/Users/DELL/miniconda3/envs/chem/python.exe
S=C:/Users/DELL/.workbuddy/skills/tcm-monomer-docking/scripts
$P $S/audit_selfmatch_all.py          # 静态 77 处 + 动态 375 次比对，自比 0
$P $S/holdout_validation.py           # 输出 self_match_handling 与 legacy_self_match
$P $S/benchmark_blind_test.py         # DUD-E，legacy 值单独留痕
$P $S/tcm_dude_style_pool.py          # TopN 收窄（已修正）
$P tests/test_holdout_selfmatch.py    # 4/4 回归锁
```
