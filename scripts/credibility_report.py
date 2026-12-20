#!/usr/bin/env python
"""统一可信度报告（评审升级 2 + 升级 3）：泄漏审计 + 可筛性 + 概率化决策。

输入：已有的 leak_audit JSON、signal_navigation JSON、power_analysis JSON、ef5 JSON。
输出：一页报告，包含：
  1. 泄漏审计结论（LEAK / NEAR / NO_NEIGHBOR 计数）
  2. 前置信号（cohesion 点估计 + CI，明确「组内不显著」边界）
  3. LOO 排序质量 + CI
  4. EF5_div 点估计 + CI 与 bootstrap P(承诺)
  5. 概率化决策：在 50% / 80% 两档风险偏好下的购买建议

用法：
  python credibility_report.py --target EGFR --leak-report leak_audit.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DATA = Path("G:/Work Buddy/本地文件/2026-11-16-21-31-31/datasets")


def load(p, default=None):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="EGFR")
    ap.add_argument("--leak-report", default="")
    a = ap.parse_args()

    nav = load(DATA / "signal_navigation.json", {})
    pw = load(DATA / "power_analysis.json", {})
    ef = load(DATA / "ef5_with_diversity.json", {})
    th = load(DATA / "threshold_sensitivity.json", {})
    null = load(DATA / "null_calibration.json", {})
    nt = null.get("targets", {}).get(a.target, {})
    ho = (load(DATA / "holdout_validation.json", {}).get("targets", {}).get(a.target, {}))
    blind = load(DATA / "blind_test_dude.json", {})
    dude_style = load(DATA / "tcm_dude_style_pool.json", {})
    power = load(DATA / "null_power.json", {})
    leak = load(a.leak_report) if a.leak_report else None

    cfg = next((r for r in nav.get("configs", [])
                if r["config"] == f"TCM/{a.target}"), {})
    co = cfg.get("cohesion", {})
    loo_lo = (cfg.get("loo_ci95") or [None, None])[0]
    amb = bool(cfg.get("cohesion_ambiguous"))

    # EF5_div 实测
    ef_d = (ef.get("targets", {}).get(a.target, {})
            .get("signals", {}).get("ECFP4", {}))
    ef5 = ef_d.get("ef5_div")
    ef_ci = ef_d.get("ef5_div_ci95", [None, None])

    # bootstrap P(承诺)：取功效分析 optimistic 情景里最接近实际阳性数的档
    n_pos = cfg.get("n_pos", 8)
    scen_opt = pw.get("scenarios", {}).get("optimistic", {})
    scen_pes = pw.get("scenarios", {}).get("pessimistic", {})
    closest = min(scen_opt, key=lambda k: abs(int(k) - n_pos)) if scen_opt else None
    p_opt = scen_opt.get(closest, {}).get("p_promise") if closest else None
    p_pes = scen_pes.get(closest, {}).get("p_promise") if closest else None
    p_promise = p_opt

    lines = [f"[统一可信度报告] 靶点 {a.target}", ""]

    # ---- 硬规则（评审七寸二 / R2 / E）------------------------------------
    # ci_usable=false 时，报告文本中不得出现任何「命中率区间」数字。
    # 只输出点估计与划分极差；覆盖率诊断数字只进 JSON 的 diagnostics 块。
    # 这条规则的理由：DPP4 的聚类稳健区间覆盖率只有 0.921（名义 0.95），
    # 在低事件率下把区间写在括号里，读者会把它当成可用的置信声明。
    ci_ok = bool(ho.get("ci_usable"))
    cr = ((ho.get("cluster_robust_ci") or {}).get("ci95"))
    blk = ho.get("top10_hit_rate_ci95_block")
    cov = (ho.get("hitrate_coverage") or {})
    ci_withheld = "未报告（ci_usable=false：区间覆盖率低于名义 0.95，见补充材料）"

    # 反向检验摘要（评审 R1）：固定 TopN、收窄 n_pos，只列槽位足够的格
    rev = ((dude_style.get("targets", {}).get(a.target, {}) or {})
           .get("ceiling_mechanism_test_reverse"))
    if rev:
        cells = [c for c in (rev.get("cells") or [])
                 if c["design"] == "pool_restricted" and c["k"] <= c["topn"]]
        reverse_line = ("   反向检验（固定 TopN、收窄 n_pos；效率=观测/ceiling）："
                        + "；".join(
                            f"k={c['k']}/TopN={c['topn']} 池内阳性={c['n_pos_present']} "
                            f"→ {c['hit_rate']}（效率 {c['efficiency_vs_ceiling']}）"
                            for c in cells)
                        + f" ⇒ {rev.get('verdict')}")
    else:
        reverse_line = "   反向检验：未运行（python ceiling_reverse_test.py --merge）"

    if leak:
        s = leak.get("summary", {})
        lines += [f"1. 泄漏审计：LEAK {s.get('n_leak')} / "
                  f"NEAR {s.get('n_near')} / NO_NEIGHBOR {s.get('n_no_neighbor')}",
                  "   LEAK 是充分证据；NO_NEIGHBOR 只是「未发现 2D 证据」（3D 网格盲区仍在）。",
                  ""]
    else:
        lines += ["1. 泄漏审计：未提供报告（运行 leak_audit.py 后再评估可信度）", ""]

    lines += [
        f"2. 前置信号 cohesion：{co.get('mean')} 95% CI {co.get('ci95')}",
        f"   判定：{'COHESION_AMBIGUOUS（样本不足，只做定性分类）' if amb else '可作分组界判据'}",
        "   统计边界：组内 Spearman 不显著（TCM p=0.333，ChEMBL p=0.233）；"
        "0.25–0.32 均可分开两组，0.30 是经验分组界而非硬门槛。",
        "",
        f"3. LOO 排序质量：{cfg.get('loo_mean_percentile')} 95% CI {cfg.get('loo_ci95')}",
        "   LOO CI 下界 ≥0.8 时可支持相对排序，证据强于 cohesion 点估计。",
        "",
        f"4. 零分布对照（固定真实排序，只置换命中标签）："
        f"标签置换 p={nt.get('null_permutation', {}).get('p_empirical')}；"
        f"骨架匹配 p={nt.get('null_scaffold_matched', {}).get('p_empirical')} "
        f"→ {nt.get('verdict', 'N/A')}",
        "   标签置换 p>0.05 表示 Top10 自我富集不高于随机标签零分布；"
        "骨架匹配 p>0.05 表示未能与骨架频率分离（不是因果归因）。",
        f"   效应量：观测 Top10 命中 {nt.get('effect_size', {}).get('observed_hits10')}/10 "
        f"（零分布 p50={nt.get('effect_size', {}).get('null_perm_p50_hits')}、"
        f"p95={nt.get('effect_size', {}).get('null_perm_p95_hits')} 命中）；"
        f"相对 p95 倍数={nt.get('effect_size', {}).get('ratio_vs_null_p95')}",
        f"   退化诊断：非阳性成员<2 的阳性骨架 "
        f"{len(nt.get('null_scaffold_matched', {}).get('degenerate_scaffolds') or [])} 个"
        f" → {'零分布不可解释，已跳过骨架门禁' if (nt.get('null_scaffold_matched', {}).get('degenerate_scaffolds')) else '零分布可用'}",
        f"   骨架粒度敏感性：{'结论在粒度间翻转（SCAFFOLD_GRANULARITY_DEPENDENT）' if (nt.get('granularity_sensitivity') or {}).get('granularity_dependent') else '三粒度方向一致'}",
        f"   零假设期望：E[hits]={nt.get('null_expectation', {}).get('expected_hits_top10')}，"
        f"E[EF5_div|固定排序]={nt.get('null_expectation', {}).get('expected_ef5_div_fixed_ranking')}，"
        f"E[EF5_div|随机排序]={nt.get('null_expectation', {}).get('expected_ef5_div_random_ranking')}",
        "",
        f"5. EF5_div：{ef5} 95% CI {ef_ci}（hits×scaffolds/10，启发式评分，非推断统计量；Fieller 不适用）",
        f"   标准 EF5 对照：{nt.get('standard_ef5')}（若与 EF5_div 方向不一致，EF5_div 不得单独承担决策）",
        f"   结构性上限：ceiling=min(1,10/n_pos)={ho.get('holdout_ceiling')}；"
        f"归一化效率={ho.get('top10_efficiency_vs_ceiling')}（跨池比较必须用归一化值）",
        f"   命中率：点估计={ho.get('top10_hit_rate')}，划分极差={ho.get('top10_block_range')}；"
        f"区间={cr if ci_ok else ci_withheld}",
        f"   ceiling 机制检验（同池收窄 TopN；点估计，ceiling 见括号）："
        + "；".join(f"Top{r['topn']}: {r['holdout_hit_rate']}（上限 {r['ceiling']}）"
                    for r in ((dude_style.get('targets', {}).get(a.target, {}) or {})
                              .get('ceiling_mechanism_test') or [])),
        reverse_line,
        f"   Holdout 盲测：平均百分位={ho.get('mean_percentile')}"
        f"（区间 {ho.get('ci95_block_bootstrap') if ci_ok else ci_withheld}）；"
        f"Top10 命中率={ho.get('top10_hit_rate')}"
        f"（区间 {blk if ci_ok else ci_withheld}），"
        f"Top5={ho.get('top5_hit_rate')}，"
        f"主导骨架 Top10={(ho.get('by_scaffold') or {}).get('dominant', {}).get('top10_hit_rate')} vs "
        f"非主导骨架 Top10={(ho.get('by_scaffold') or {}).get('non_dominant', {}).get('top10_hit_rate')}",
        f"   自匹配处理：{ho.get('self_match_handling')}；旧口径 Top10 命中率="
        f"{(ho.get('legacy_self_match') or {}).get('top10_hit_rate')}"
        f"（伪影升幅 {(ho.get('legacy_self_match') or {}).get('inflation_of_hit_rate')}）",
        f"   证据等级={ho.get('evidence_level')}；"
        f"证据范围={ho.get('evidence_scope')}（描述性内部划分，不是前瞻性验证）",
        "   DUD-E 盲测（PPARG/DPP4，未参与调参）——定位：**外部基准的偏差结构演示，"
        "不是 TCM 的外部验证**（decoy 刻意拓扑不相似，与 TCM 的库内负样本不同）："
        + "；".join(f"{k}={v.get('contract', {}).get('label')}"
                    for k, v in (blind.get("targets") or {}).items()
                    if isinstance(v, dict) and v.get("contract")),
        f"   TCM 版『DUD-E 式 pool』对照：样本内 hits@10="
        f"{(dude_style.get('targets', {}).get(a.target, {}) or {}).get('in_sample_hits10')}/10、"
        f"holdout="
        f"{(dude_style.get('targets', {}).get(a.target, {}) or {}).get('holdout_top10')}"
        f"（原生池 4/10、holdout {ho.get('top10_hit_rate')}）→ "
        f"{dude_style.get('verdict')}",
        f"5b. 检验功效：n_pos={n_pos} 时 π=0.30 的功效="
        f"{(power.get('power_grid', {}).get(str(n_pos), {}) or {}).get('0.300')}，"
        f"可检出的最小 π="
        f"{(power.get('min_detectable_pi', {}).get(str(n_pos), {}) or {}).get('min_pi_at_80pct_power')}"
        f" → 不显著的解读必须区分「不存在」与「未检出」。",
        f"6. p_bootstrap_lower_ge_1（N≈{closest or n_pos}）："
        f"optimistic={p_opt}，pessimistic={p_pes}",
        "   定义：在固定分析管道与情景参数下，EF5_div 的 bootstrap 下界跨过 1 的重采样频率。"
        "**该量不是「至少 1 个命中」的频率概率**，也不覆盖分析选择不确定性。"
        "optimistic 是上界，pessimistic 是下界。",
        "",
        "7. 概率化决策：",
    ]
    if p_opt is None:
        lines.append("   P(承诺) 缺失，无法给出概率化建议。")
    else:
        lo, hi = min(p_opt, p_pes if p_pes is not None else p_opt), max(p_opt, p_pes or p_opt)
        lines.append(f"   双情景区间：P ∈ [{lo}, {hi}]（pessimistic–optimistic）")
        if hi < 0.5:
            lines.append("   · 80% 风险偏好：NO_BUY")
            lines.append("   · 50% 风险偏好：NO_BUY（两种极端情景都 <0.5）")
        elif lo >= 0.8:
            lines.append("   · 80% 风险偏好：买 Top5+3 骨架（可承诺）")
        elif hi >= 0.5 > lo:
            lines.append("   · 80% 风险偏好：NO_BUY 或先补阳性")
            lines.append("   · 50% 风险偏好：买 Top5 作探针，不承诺命中")

    lines += ["", "边界声明：cohesion 只度量阳性同质性，不等于完整「可筛性」；"
              "完整评估还需口袋可区分性、库覆盖度与计算资源。"]

    out = "\n".join(lines)
    # 机检：ci_usable=false 时正文不得出现任何区间数字（评审七寸二 / E）
    leaked = []
    if not ci_ok:
        for v in (cr or []) + (blk or []) + [cov.get("coverage_block"),
                                             cov.get("coverage_naive"),
                                             cov.get("coverage_cluster_robust")]:
            if v is None:
                continue
            if str(v) in out:
                leaked.append(str(v))
    print(out)
    p = DATA / f"credibility_report_{a.target}.json"
    p.write_text(json.dumps({"target": a.target, "report": out,
                             "text_policy": {
                                 "ci_numbers_in_text": bool(ci_ok),
                                 "rule": ("ci_usable=false → 正文只报点估计与划分极差；"
                                          "任何命中率区间数字进 diagnostics，不进正文"),
                                 "leaked_ci_strings": leaked,
                                 "check_passed": not leaked},
                             "p_optimistic": p_opt, "p_pessimistic": p_pes,
                             "epistemic_status": "NOT_A_PROBABILITY_OF_HIT",
                             "standard_ef5": nt.get("standard_ef5"),
                             "effect_size": nt.get("effect_size"),
                             "null_expectation": nt.get("null_expectation"),
                             "degenerate_scaffolds": (nt.get("null_scaffold_matched") or {})
                             .get("degenerate_scaffolds"),
                             "granularity_sensitivity": nt.get("granularity_sensitivity"),
                             "holdout": ho,
                             "blind_test_dude": blind.get("targets"),
                             "blind_test_scope": blind.get("external_validity_scope"),
                             "tcm_dude_style_pool": dude_style.get("targets"),
                             "ceiling_reverse_test": (dude_style.get("targets", {})
                                                      .get(a.target, {})
                                                      .get("ceiling_mechanism_test_reverse")),
                             "diagnostics": {
                                 "hitrate_coverage": cov,
                                 "cluster_robust_ci": cr,
                                 "block_bootstrap_ci": blk,
                                 "note": ("这些是区间诊断量，按 text_policy 不进正文；"
                                          "DPP4 覆盖率 0.921 < 名义 0.95，"
                                          "低事件率下任何区间都不是精确置信声明。")},
                             "holdout_coverage_simulation": ho.get("coverage_simulation"),
                             "partition_composition": ho.get("partition_composition"),
                             "power": {"n_pos": n_pos,
                                       "grid": power.get("power_grid", {}).get(str(n_pos)),
                                       "min_detectable_pi": (power.get("min_detectable_pi", {})
                                                             .get(str(n_pos)))} ,
                             "null_calibration": nt,
                             "cohesion": co, "loo": cfg,
                             "ef5_div": ef5, "ef5_div_ci95": ef_ci,
                             "p_promise": p_promise,
                             "leak_summary": leak.get("summary") if leak else None},
                            ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[out] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
