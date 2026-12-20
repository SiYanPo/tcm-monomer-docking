#!/usr/bin/env python
"""预留阳性盲测 v2：块 bootstrap CI + 骨架分层（评审 P1.1/P1.2）。

v5.45 的 CI 把 40 次评估当作独立样本（每次只移除 2 个阳性 → 划分间高度重叠），
CI 被系统性缩窄。本版：
  1. 以**重复划分**为块（每块 = 该次预留的 k 个阳性的均值/命中数），
     对 20 个块做 bootstrap → 诚实地反映划分间变异；
  2. 按 Murcko 骨架分层报告 Top10 / Top5 命中率，区分**主导骨架**与**非主导骨架**；
  3. 输出 evidence_scope = DESCRIPTIVE_HOLDOUT_NOT_PROSPECTIVE（P1.3）。

运行：
  python holdout_validation.py            # TCM 三靶点 → holdout_validation.json
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import beta as _beta_dist
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ultimate_pipeline import GEN  # noqa: E402
from tcm_target_enrichment import TARGET_MAP  # noqa: E402

RDLogger.DisableLog("rdApp.*")
DATA = Path("G:/Work Buddy/本地文件/2026-11-16-21-31-31/datasets")
LIB = Path("C:/casf_run/tcm_library/standardized/tcm_library_2d.sdf")
DOCK = Path("C:/casf_run/tcm_dock")
K_HOLD, REPEATS = 2, 20
TOP1, TOP2 = 5, 10


def norm(s):
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", s.strip().lower())).strip("_")


def murcko(m):
    try:
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
    except Exception:
        return ""


def block_bootstrap_ci(block_values, n_boot=5000, seed=7):
    """对块统计量做 bootstrap（重采样块，而不是重采样单个评估）。"""
    arr = np.asarray(block_values, dtype=float)
    if arr.size == 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 4),
            round(float(np.percentile(means, 97.5)), 4)]


def cluster_robust_ci(block_hits, k, z=1.96):
    """以划分为聚类的稳健区间（设计效应校正的 Wilson）。

    动机（评审七寸二 / L3.1）：20 块的块 bootstrap 覆盖率不稳定
    （TCM 0.905–0.915、DPP4 0.629）。命中率是二项比例，但划分间存在过度离散，
    故先由块间方差估出设计效应 DE = 1 + (k-1)·ρ，再用有效样本量做 Wilson 区间。
    与 Beta-Binomial 后验相比，它的中心与点估计一致（不会出现「区间不含均值」）。
    """
    r = np.asarray(block_hits, dtype=float)
    if r.size < 2:
        return None
    m = float(r.mean())
    v = float(r.var(ddof=1))
    p = float(r.sum()) / (r.size * k)
    denom = m * (1 - m)
    rho = 0.0
    if denom > 1e-12 and k > 1:
        rho = min(max((v / denom - 1) / (k - 1), 0.0), 0.999)
    de = 1 + (k - 1) * rho
    n_eff = (r.size * k) / de if de > 0 else float(r.size * k)
    den = 1 + z * z / n_eff
    center = (p + z * z / (2 * n_eff)) / den
    half = z * np.sqrt(p * (1 - p) / n_eff + z * z / (4 * n_eff * n_eff)) / den
    return {"method": "cluster_robust_wilson", "rho": round(rho, 3),
            "design_effect": round(de, 3), "n_eff": round(n_eff, 2),
            "point": round(p, 4),
            "ci95": [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]}


def coverage_hitrate(block_hits, k, n_sim=1000, seed=13):
    """命中率区间的覆盖率模拟：按拟合的过度离散参数生成数据，比较三种区间。"""
    r = np.asarray(block_hits, dtype=float)
    if r.size < 4:
        return None
    m = float(r.mean())
    v = float(r.var(ddof=1))
    denom = m * (1 - m)
    rho = 0.0
    if denom > 1e-12 and k > 1:
        rho = min(max((v / denom - 1) / (k - 1), 0.0), 0.999)
    if rho > 0:
        a, b = m * (1 / rho - 1), (1 - m) * (1 / rho - 1)
    else:
        a = b = 1.0
    rng = np.random.default_rng(seed)
    cov_b = cov_n = cov_c = 0
    for _ in range(n_sim):
        p = rng.beta(a, b, size=r.size) if rho > 0 else np.full(r.size, m)
        hits = rng.binomial(k, p)
        rates = hits / k
        idx = rng.integers(0, rates.size, size=(300, rates.size))
        lo, hi = np.percentile(rates[idx].mean(axis=1), [2.5, 97.5])
        cov_b += bool(lo <= m <= hi)
        ind = rng.binomial(k, m, size=rates.size * k) / k
        nlo, nhi = np.percentile(ind, [2.5, 97.5])
        cov_n += bool(nlo <= m <= nhi)
        cr = cluster_robust_ci(hits, k)
        if cr:
            cov_c += bool(cr["ci95"][0] <= m <= cr["ci95"][1])
    return {"simulator": ("overdispersed Beta-Binomial（rho=" + str(round(rho, 3)) +
                          "）" if rho > 0 else "iid Binomial（rho=0）"),
            "n_sim": n_sim, "population_mean": round(m, 4),
            "coverage_block": round(cov_b / n_sim, 3),
            "coverage_naive": round(cov_n / n_sim, 3),
            "coverage_cluster_robust": round(cov_c / n_sim, 3),
            "note": ("模型内模拟，比较三种区间的相对覆盖表现；"
                     "不构成对真实命中率的置信声明。")}


def coverage_simulation(block_values, individual_values, n_sim=1000,
                        n_boot=400, seed=11):
    """块 bootstrap 与朴素百分位 CI 的覆盖率模拟（评审七寸二 / P0.2）。

    以「40 个个体百分位的经验分布」为总体，重复 n_sim 次：
      抽样 40 个 → 组成 20 对（模拟划分设计）→ 分别算块 CI 与朴素 CI
      → 检查是否覆盖总体均值。
    目的：验证「20 块的块 bootstrap」是否达到名义覆盖率，而不是假设它更准。
    """
    ind = np.asarray(individual_values, dtype=float)
    if ind.size < 4:
        return None
    mu = float(ind.mean())
    rng = np.random.default_rng(seed)
    cov_block = cov_naive = 0
    width_block, width_naive = [], []
    m = block_values.__len__() * 2
    for _ in range(n_sim):
        draw = rng.choice(ind, size=m, replace=True)
        blocks = draw.reshape(-1, 2).mean(axis=1)
        idx = rng.integers(0, blocks.size, size=(n_boot, blocks.size))
        bmeans = blocks[idx].mean(axis=1)
        b_lo, b_hi = np.percentile(bmeans, [2.5, 97.5])
        n_lo, n_hi = np.percentile(draw, [2.5, 97.5])
        cov_block += bool(b_lo <= mu <= b_hi)
        cov_naive += bool(n_lo <= mu <= n_hi)
        width_block.append(b_hi - b_lo)
        width_naive.append(n_hi - n_lo)
    return {
        "population_mean": round(mu, 4),
        "n_sim": n_sim, "n_boot_per_sim": n_boot,
        "coverage_block": round(cov_block / n_sim, 3),
        "coverage_naive": round(cov_naive / n_sim, 3),
        "mean_width_block": round(float(np.mean(width_block)), 4),
        "mean_width_naive": round(float(np.mean(width_naive)), 4),
        "note": ("块 bootstrap 覆盖率若显著低于 0.95，则不能作为主 CI；"
                 "该模拟以个体百分位经验分布为总体，检验的是估计量的覆盖性能，"
                 "不检验靶点层面的真实命中率。"),
    }


def run_holdout(pool, act, fp, scaf_of, seed=2026, topn=TOP2, k=K_HOLD,
                repeats=REPEATS, legacy=True):
    """核心：重复预留 k 个阳性，参考集不含 holdout，记录百分位/命中/骨架。

    **v5.49 修复（自匹配泄漏，P0）**：参考集分子也在池内，旧实现让它们以
    `Tanimoto(x, x) = 1.0` 参与排序 —— 于是 `n_pos - k_hold` 个参考阳性被钉在
    1.0 分，占据最前面的 (n_pos - k) 个槽位，留出阳性永远排在其后。
    症状：EGFR（n_pos=8, hold 2）→ Top-8 恒 1.000、Top-5 恒 0.000；阈值 8 恰好等于
    n_pos，与 `min(1, topn/n_pos)` 的 ceiling 解释完全解耦。这不是 ceiling 效应，
    是自匹配伪影。修复：参考分子只对自己的**同类其它参考**取 max（排除自身）。
    旧口径保留在 `legacy_self_match` 字段，用于量化伪影幅度与复现历史数字。
    """
    act_sorted = sorted(act)
    rng = np.random.default_rng(seed)
    eval_rows = []        # 每个 holdout 分子一行
    block_pcts = []       # 每块（每次重复）的均值百分位
    block_hits10 = []     # 每块的 Top10 命中率
    block_hits5 = []
    block_holds = []         # 每块留出的阳性键（用于事后统计骨架构成）
    legacy_hits10 = []       # 旧（含自匹配）口径的每块 Top10 命中率
    legacy_pcts = []
    for _ in range(repeats):
        hold = list(rng.choice(act_sorted, k, replace=False))
        ref = [a for a in act_sorted if a not in hold]
        # 修复：参考分子不与自己比（a != x），非参考分子与全部参考比
        sc = {x: max([DataStructs.TanimotoSimilarity(fp[x], fp[a]) for a in ref if a != x] or [0.0])
              for x in pool}
        # 旧口径（含自匹配）**只用于审计留痕**；legacy=False 时完全不计算，
        # 这样动态自匹配审计（audit_selfmatch_all.py）可以在干净路径上跑出 0。
        if legacy:
            sc_legacy = {x: max(DataStructs.TanimotoSimilarity(fp[x], fp[a]) for a in ref)
                         for x in pool}
            rank_legacy = sorted(pool, key=lambda x: -sc_legacy[x])
        rank = sorted(pool, key=lambda x: -sc[x])
        pcts_r, h10_r, h5_r = [], 0, 0
        leg_h, leg_p = [], []
        for h in hold:
            idx = rank.index(h)
            pct = 1.0 - idx / (len(rank) - 1)
            is10, is5 = idx < topn, idx < TOP1
            pcts_r.append(pct)
            h10_r += bool(is10)
            h5_r += bool(is5)
            if legacy:
                idx_l = rank_legacy.index(h)
                leg_h.append(bool(idx_l < topn))
                leg_p.append(1.0 - idx_l / (len(rank_legacy) - 1))
            eval_rows.append({"mol": h, "percentile": round(pct, 4),
                              "top10": bool(is10), "top5": bool(is5),
                              "rank": int(idx),
                              "rank_legacy_self_match": (int(idx_l) if legacy else None),
                              "scaffold": scaf_of.get(h, "")})
        block_pcts.append(float(np.mean(pcts_r)))
        block_hits10.append(h10_r / k)
        block_hits5.append(h5_r / k)
        legacy_hits10.append(sum(leg_h) / k)
        legacy_pcts.append(float(np.mean(leg_p)))
        block_holds.append(list(hold))

    # 主导骨架 = 单占成员最多的骨架
    cnt = Counter(scaf_of.get(a, "") for a in act_sorted)
    dom = cnt.most_common(1)[0][0] if cnt else None
    dom_frac = (cnt[dom] / len(act_sorted)) if dom else None
    for r in eval_rows:
        r["is_dominant_scaffold"] = (r["scaffold"] == dom)

    def rate(rows, key):
        return round(sum(1 for r in rows if r[key]) / len(rows), 3) if rows else None

    comp = Counter(sum(1 for h in blk if scaf_of.get(h, "") == dom)
                   for blk in block_holds)
    partition_composition = {
        "n_partitions": len(block_holds),
        "k_per_partition": k,
        "counts_by_dominant_members": {str(n): comp.get(n, 0) for n in range(k + 1)},
        "all_dominant": comp.get(k, 0),
        "mixed": sum(v for n, v in comp.items() if 0 < n < k),
        "none_dominant": comp.get(0, 0),
        "note": ("若 all_dominant 或 none_dominant 占比不可忽略，"
                 "则『块内一高一低负相关』的解释不成立，块 CI 窄化另有原因。"),
    }

    # 结构性上限：Top10 只有 topn 个位置，n_pos 个阳性不可能全部同时出现时，
    # 单个留出阳性的命中率上限是 min(1, topn/n_pos)。跨池比较必须用它归一。
    ceiling = min(1.0, topn / len(act_sorted)) if act_sorted else None
    t10 = (sum(1 for r in eval_rows if r["top10"]) / len(eval_rows)) if eval_rows else None
    t5 = (sum(1 for r in eval_rows if r["top5"]) / len(eval_rows)) if eval_rows else None

    dom_rows = [r for r in eval_rows if r["is_dominant_scaffold"]]
    non_rows = [r for r in eval_rows if not r["is_dominant_scaffold"]]
    all_pct = np.asarray([r["percentile"] for r in eval_rows])

    return {
        "design": {"k_holdout": k, "repeats": repeats, "topn": topn,
                   "n_evaluations": len(eval_rows)},
        "evidence_level": "RETROSPECTIVE_WITH_HOLDOUT",
        "evidence_scope": "DESCRIPTIVE_HOLDOUT_NOT_PROSPECTIVE",
        "self_match_handling": "EXCLUDED_IN_REFERENCE_SCORING",
        "self_match_note": ("参考分子在池内按『对同类其它参考的 max 相似度』计分，"
                            "不再以 Tanimoto(x,x)=1.0 参与排序；"
                            "旧口径见 legacy_self_match（仅供复现历史数字与量化伪影）。"),
        "legacy_self_match": {
            "top10_hit_rate": (round(sum(legacy_hits10) / len(legacy_hits10), 3)
                               if legacy_hits10 else None),
            "mean_percentile": (round(float(np.mean(legacy_pcts)), 4) if legacy_pcts else None),
            "inflation_of_hit_rate": (
                round((sum(legacy_hits10) / len(legacy_hits10))
                      - (sum(block_hits10) / len(block_hits10)), 3) if block_hits10 else None),
            "note": ("旧口径下 n_pos-k 个参考阳性被钉在 1.0 分，占满前面的槽位；"
                     "TopN 恰好等于 n_pos 时命中率恒为 1.000、低于该值恒为 0.000，"
                     "与 ceiling 无关。"),
        },
        "mean_percentile": round(float(all_pct.mean()), 4),
        "ci95_block_bootstrap": block_bootstrap_ci(block_pcts),
        "ci95_naive_percentile": [round(float(np.percentile(all_pct, 2.5)), 4),
                                  round(float(np.percentile(all_pct, 97.5)), 4)],
        "ci_note": ("block_bootstrap 以重复划分为重采样单位（诚实反映划分相关）；"
                    "naive 版本把 40 次评估当独立样本，系统性过窄，仅作对照。"),
        "top10_hit_rate": rate(eval_rows, "top10"),
        "top5_hit_rate": rate(eval_rows, "top5"),
        "cluster_robust_ci": cluster_robust_ci(
            [int(round(x * k)) for x in block_hits10], k),
        "top10_block_range": ([round(min(block_hits10), 3), round(max(block_hits10), 3)]
                              if block_hits10 else None),
        "hitrate_coverage": coverage_hitrate(block_hits10, k),
        "ci_usable": False,
        "ci_usable_reason": ("块 bootstrap 覆盖率 <0.95（TCM 0.905–0.915、DPP4 0.629），"
                             "故任何 CI 均不作为命中率的置信声明；"
                             "主表只报点估计与划分极差，区间放补充材料。"),
        "holdout_ceiling": (round(ceiling, 3) if ceiling is not None else None),
        "top10_efficiency_vs_ceiling": (round(t10 / ceiling, 3)
                                        if ceiling and t10 is not None else None),
        "ceiling_note": ("ceiling = min(1, topn/n_pos)；命中率不能跨 n_pos 直接比较，"
                         "必须除以 ceiling。n_pos<=topn 时 ceiling=1（不构成约束），"
                         "n_pos>topn 时 ceiling=topn/n_pos（槽位饱和）。"),
        "top10_hit_rate_ci95_block": block_bootstrap_ci(block_hits10),
        "top5_hit_rate_ci95_block": block_bootstrap_ci(block_hits5),
        "dominant_scaffold": {"scaffold": dom, "n_pos": cnt.get(dom, 0),
                              "fraction": round(dom_frac, 3) if dom_frac else None},
        "partition_composition": partition_composition,
        "coverage_simulation": coverage_simulation(block_pcts, [r["percentile"] for r in eval_rows]),
        "by_scaffold": {
            "dominant": {"n": len(dom_rows),
                         "top10_hit_rate": rate(dom_rows, "top10"),
                         "top5_hit_rate": rate(dom_rows, "top5"),
                         "mean_percentile": (round(float(np.mean(
                             [r["percentile"] for r in dom_rows])), 4) if dom_rows else None)},
            "non_dominant": {"n": len(non_rows),
                             "top10_hit_rate": rate(non_rows, "top10"),
                             "top5_hit_rate": rate(non_rows, "top5"),
                             "mean_percentile": (round(float(np.mean(
                                 [r["percentile"] for r in non_rows])), 4) if non_rows else None)},
        },
        "evaluations": eval_rows,
    }


def load(t):
    lib = {}
    for m in Chem.SDMolSupplier(str(LIB), removeHs=True, sanitize=True):
        if m is not None and m.HasProp("_Name"):
            lib[norm(m.GetProp("_Name"))] = m
    vina = {}
    with open(DOCK / t / "dock_scores.tsv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r.get("affinity", "").strip():
                vina[norm(r["name"])] = -float(r["affinity"])
    pool = sorted(set(vina) & set(lib))
    act = [norm(x) for x in TARGET_MAP[t]["actives"] if norm(x) in pool]
    return lib, pool, act


def main() -> int:
    out = {"version": "v2_block_bootstrap_scaffold_stratified",
           "evidence_scope": "DESCRIPTIVE_HOLDOUT_NOT_PROSPECTIVE", "targets": {}}
    for t in ("EGFR", "VEGFR2", "CDK2"):
        lib, pool, act = load(t)
        fp = {k: GEN.GetFingerprint(lib[k]) for k in pool}
        scaf_of = {k: murcko(lib[k]) for k in pool}
        r = run_holdout(pool, act, fp, scaf_of)
        out["targets"][t] = r
        print(f"[{t}] mean pct={r['mean_percentile']} "
              f"CI(block)={r['ci95_block_bootstrap']} vs naive={r['ci95_naive_percentile']} | "
              f"top10={r['top10_hit_rate']} top5={r['top5_hit_rate']} | "
              f"dom top10={r['by_scaffold']['dominant']['top10_hit_rate']} "
              f"non-dom top10={r['by_scaffold']['non_dominant']['top10_hit_rate']}")

    DATA.joinpath("holdout_validation.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[out] {DATA / 'holdout_validation.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
