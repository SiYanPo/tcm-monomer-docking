#!/usr/bin/env python
"""零分布标定 v3：固定真实排序 + 退化诊断 + 骨架粒度敏感性 + 效应量。

修订依据（v5.46.0，评审七寸一/二/四）：
  P0.1  骨架匹配零分布输出 n_nonact_per_scaffold / degenerate_scaffolds；
        任一阳性骨架在非阳性中成员 <2 → verdict 降级为 SCAFFOLD_NULL_DEGENERATE_CAVEAT，
        **不得**再输出 ENRICHMENT_ATTRIBUTABLE_TO_SCAFFOLD。
  P0.2  scaffold_granularity_sensitivity()：标准 Murcko / ring-system key / generic Murcko
        三个粒度下重算骨架零分布，方向翻转则标 SCAFFOLD_GRANULARITY_DEPENDENT。
  P0.3  输出 effect_size（Top10 命中率、相对零分布 p95 的倍数、与 p50 的差），
        避免只报 p 值。
  P2.1  EF5_div 零假设期望：E[hits]=topn·n_pos/n_pool，E[scaffolds] 由池骨架分布
        Monte Carlo 估计；fixed-ranking 与 random-ranking 两种期望并排报告。

构造（沿用 v2 修正，评审方案 A/C）：
  1. 用**真实阳性集**算一次排序，Top10 固定；
  2. 标签置换：随机分配 n_pos 个“命中”标签，只数 Top10 命中数；
  3. 骨架匹配：按真实阳性骨架分布，从非阳性中抽 n_pos 个“伪命中”标签。

运行：
  python null_calibration.py                # TCM 三靶点 → null_calibration.json
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ultimate_pipeline import GEN  # noqa: E402
from tcm_target_enrichment import TARGET_MAP  # noqa: E402

RDLogger.DisableLog("rdApp.*")
DATA = Path("G:/Work Buddy/本地文件/2026-11-16-21-31-31/datasets")
LIB = Path("C:/casf_run/tcm_library/standardized/tcm_library_2d.sdf")
DOCK = Path("C:/casf_run/tcm_dock")
K_PERM, K_SCAF = 2000, 1000
TOPN = 10
DEGENERATE_MIN_NONACT = 2      # 评审 P0.1：非阳性成员 <2 视为退化层


def norm(s):
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", s.strip().lower())).strip("_")


# ---------------- 三种骨架粒度（评审 P0.2） ----------------

def murcko(m):
    """标准 Bemis-Murcko 骨架（环系统 + 连接子，剥侧链）。"""
    try:
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
    except Exception:
        return ""


def generic_murcko(m):
    """更粗的粒度：原子类型泛化（C/N/O→A），保留拓扑。"""
    try:
        sc = MurckoScaffold.GetScaffoldForMol(m)
        return Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(sc))
    except Exception:
        return ""


def ring_system_key(m):
    """环系统键：在 Murcko 骨架上断开所有非环键（去掉环系之间的连接子），
    保留环碎片集合的无序拼接。粒度介于标准 Murcko 与“仅最大环系”之间。"""
    try:
        sc = MurckoScaffold.GetScaffoldForMol(m)
        if sc is None or sc.GetNumAtoms() == 0:
            return ""
        rw = Chem.RWMol(sc)
        for b in list(rw.GetBonds()):
            if not b.IsInRing():
                rw.RemoveBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx())
        frag_mol = rw.GetMol()
        frags = Chem.GetMolFrags(frag_mol, asMols=True, sanitize=True)
        keys = sorted(Chem.MolToSmiles(f) for f in frags if f.GetNumAtoms() >= 3)
        return "|".join(keys)
    except Exception:
        return ""


GRANULARITIES = {"murcko": murcko,
                 "ring_system": ring_system_key,
                 "generic_murcko": generic_murcko}


# ---------------- 核心标定 ----------------

def _ranking(pool, act, fp):
    """真实阳性集给出的排序（max Tanimoto），返回排好序的池。"""
    sc = {k: max(DataStructs.TanimotoSimilarity(fp[k], fp[a]) for a in act if a != k)
          for k in pool}
    return sorted(pool, key=lambda k: -sc[k]), sc


def calibrate(pool, act, fp, scaf_of, seed=2026, topn=TOPN,
              k_perm=K_PERM, k_scaf=K_SCAF, gran_name="murcko"):
    """固定真实排序，做标签置换 + 骨架匹配零分布，并给出效应量与零假设期望。"""
    rank, sc = _ranking(pool, act, fp)
    top = rank[:topn]
    top_set = set(top)
    scaf_top = [scaf_of[k] for k in top]
    scaffolds_top = len(set(scaf_top))
    observed_hits = sum(1 for k in top if k in act)
    observed = observed_hits * scaffolds_top / 10.0
    N, K = len(pool), len(act)
    standard_ef5 = (observed_hits / K) / (len(top) / N) if K else None

    rng = np.random.default_rng(seed)

    # (A) 固定排序，随机分配命中标签
    null_a_hits = np.empty(k_perm, dtype=int)
    for i in range(k_perm):
        hits_set = rng.choice(pool, K, replace=False)
        null_a_hits[i] = len(top_set.intersection(hits_set.tolist()))
    null_a = null_a_hits * scaffolds_top / 10.0
    p_perm = float((np.sum(null_a >= observed) + 1) / (k_perm + 1))

    # (C) 固定排序，按真实阳性骨架分布抽伪命中 + 退化诊断（P0.1）
    act_scafs = [scaf_of[a] for a in act]
    by_scaf = {}
    for k in pool:
        if k not in act:
            by_scaf.setdefault(scaf_of[k], []).append(k)
    non_act = [k for k in pool if k not in act]
    per_scaf = {}
    for s, c in Counter(act_scafs).items():
        per_scaf[s] = {"n_pos": int(c), "n_nonact": len(by_scaf.get(s, []))}
    degenerate = sorted(s for s, v in per_scaf.items() if v["n_nonact"] < DEGENERATE_MIN_NONACT)

    null_b_hits = np.empty(k_scaf, dtype=int)
    short_null = False
    for i in range(k_scaf):
        pseudo = []
        for s in act_scafs:
            choices = by_scaf.get(s)
            pseudo.append(str(rng.choice(choices if choices else non_act)))
        pseudo = list(dict.fromkeys(pseudo))
        # v5.54 修复：non_act 少于 K 时原 while 循环永不退出（死循环）。
        # 池太小（decoy 不足）本就无法构造 K 个骨架伪命中，直接截断并标记。
        room = max(0, len(non_act) - len(pseudo))
        need = min(K - len(pseudo), room)
        if need > 0:
            extra = rng.choice(non_act, need, replace=False)
            pseudo.extend(str(x) for x in extra)
        if len(pseudo) < K:
            short_null = True
        null_b_hits[i] = len(top_set.intersection(pseudo[:K]))
    if short_null:
        # 池内非阳性分子不足以支撑 K 个骨架伪命中：骨架零分布偏保守，p 值只能当上界。
        pass
    null_b = null_b_hits * scaffolds_top / 10.0
    p_scaf = float((np.sum(null_b >= observed) + 1) / (k_scaf + 1))
    # 结构性退化：伪命中只能从**非阳性**抽取，若 Top10 全部由阳性占据，
    # 则骨架匹配零分布恒为 0（p50=p95=max=0），p 值不可解释。
    structurally_zero = bool(null_b_hits.max() == 0)
    degenerate_frac = (sum(v["n_pos"] for s_, v in per_scaf.items()
                           if v["n_nonact"] < DEGENERATE_MIN_NONACT) / K) if K else None

    # 效应量（P0.3）
    p95a = float(np.percentile(null_a, 95))
    effect = {
        "observed_top10_hit_rate": round(observed_hits / topn, 3),
        "observed_hits10": int(observed_hits),
        "null_perm_p50_hits": round(float(np.percentile(null_a_hits, 50)), 2),
        "null_perm_p95_hits": round(float(np.percentile(null_a_hits, 95)), 2),
        "delta_vs_null_p50": round(float(observed - np.percentile(null_a, 50)), 3),
        "ratio_vs_null_p95": (round(float(observed / p95a), 2) if p95a > 0 else None),
        "note": ("p 值只说明观测超过零分布最大值；效应量说明超出幅度。"
                 "ratio_vs_null_p95=None 表示零分布 p95=0（极度稀疏），比值无定义。"),
    }

    # 零假设期望（P2.1）
    exp_hits = topn * K / N
    # 随机排序下 Top10 的骨架数期望：Monte Carlo 从池中抽 topn 个
    rng2 = np.random.default_rng(seed + 1)
    exp_scaf_vals = []
    pool_arr = np.array(pool, dtype=object)
    for _ in range(2000):
        pick = rng2.choice(pool_arr, topn, replace=False)
        exp_scaf_vals.append(len({scaf_of[str(x)] for x in pick}))
    exp_scaf = float(np.mean(exp_scaf_vals))
    expectation = {
        "expected_hits_top10": round(exp_hits, 3),
        "expected_scaffolds_top10_random_ranking": round(exp_scaf, 3),
        "expected_ef5_div_fixed_ranking": round(exp_hits * scaffolds_top / 10.0, 3),
        "expected_ef5_div_random_ranking": round(exp_hits * exp_scaf / 10.0, 3),
        "note": ("fixed_ranking = 保留真实排序，只随机化命中标签（与置换零分布一致）；"
                 "random_ranking = 连排序也随机（随机抽 10 个分子）。"),
    }

    # 判定（P0.1 + 评审措辞要求；含结构性退化）
    if p_perm > 0.05:
        verdict = "TOP10_SELF_ENRICHMENT_NOT_ABOVE_RANDOM_LABELS"
        vtext = "观测 Top10 命中数不高于随机标签零分布（验证性弱）。"
    elif structurally_zero:
        verdict = "SCAFFOLD_NULL_STRUCTURALLY_ZERO_UNUSABLE"
        vtext = ("Top10 全部由阳性占据，而伪命中只能从非阳性抽取 → 骨架零分布恒为 0，"
                 "p 值不可解释。该场景应改用标签置换 + holdout，不使用骨架归因。")
    elif p_scaf <= 0.05 and not degenerate:
        verdict = "SELF_ENRICHMENT_ABOVE_SCAFFOLD_NULL"
        vtext = "同时高于标签置换与骨架匹配零分布：富集不能由骨架频率解释。"
    elif p_scaf <= 0.05 and degenerate:
        verdict = "SELF_ENRICHMENT_ABOVE_NARROW_SCAFFOLD_NULL_CAVEAT"
        vtext = ("高于骨架匹配零分布，但存在退化层（非阳性成员<2）使零分布偏窄，"
                 "该显著性只能作保守下界，不能作强证据。")
    elif degenerate:
        verdict = "SCAFFOLD_NULL_DEGENERATE_CAVEAT"
        vtext = ("骨架匹配零分布不显著，但存在退化层（非阳性成员<2），"
                 "该零分布的可抽取空间过窄/过宽，不能解释为「富集可归因于骨架」。")
    else:
        verdict = "SCAFFOLD_MATCHED_NULL_NOT_SIGNIFICANT_WITH_CAVEAT"
        vtext = ("观测未超过骨架匹配零分布 p95；但该零分布的可抽取空间受池中骨架频率约束，"
                 "只能表述为「未能排除骨架频率解释」，不是因果归因。")

    return {
        "granularity": gran_name,
        "n_pool": N, "n_pos": K,
        "observed_ef5_div": round(observed, 3),
        "observed_hits10": int(observed_hits),
        "observed_scaffolds10": scaffolds_top,
        "standard_ef5": (round(standard_ef5, 3) if standard_ef5 is not None else None),
        "loo_mean_percentile": round(float(np.mean(
            [1.0 - rank.index(a) / (len(rank) - 1) for a in act])), 4),
        "null_permutation": {
            "p50": round(float(np.percentile(null_a, 50)), 3),
            "p95": round(p95a, 3),
            "p99": round(float(np.percentile(null_a, 99)), 3),
            "max_simulated": round(float(null_a.max()), 3),
            "p_empirical": round(p_perm, 4),
            "k": k_perm,
        },
        "null_scaffold_matched": {
            "p50": round(float(np.percentile(null_b, 50)), 3),
            "p95": round(float(np.percentile(null_b, 95)), 3),
            "p_empirical": round(p_scaf, 4),
            "k": k_scaf,
            "n_nonact_per_scaffold": per_scaf,
            "degenerate_scaffolds": degenerate,
            "degenerate_min_nonact": DEGENERATE_MIN_NONACT,
            "degenerate_active_fraction": (round(degenerate_frac, 3)
                                           if degenerate_frac is not None else None),
            "structurally_zero": structurally_zero,
            "max_simulated": round(float(null_b.max()), 3),
        },
        "effect_size": effect,
        "null_expectation": expectation,
        "verdict": verdict,
        "verdict_text": vtext,
    }


def scaffold_granularity_sensitivity(pool, act, fp, mol_of, seed=2026,
                                     k_perm=500, k_scaf=300):
    """P0.2：三种骨架粒度下重算骨架零分布，报告方向是否一致。

    mol_of: {key: RDKit mol}，显式传入，避免依赖模块级 LIB_MOLS（外部库盲测时不同）。
    """
    rows = {}
    for name, fn in GRANULARITIES.items():
        scaf_of = {k: fn(mol_of[k]) for k in pool}
        r = calibrate(pool, act, fp, scaf_of, seed=seed,
                      k_perm=k_perm, k_scaf=k_scaf, gran_name=name)
        rows[name] = {
            "observed_scaffolds10": r["observed_scaffolds10"],
            "n_positive_scaffolds": len({scaf_of[a] for a in act}),
            "p_perm": r["null_permutation"]["p_empirical"],
            "p_scaf": r["null_scaffold_matched"]["p_empirical"],
            "degenerate": r["null_scaffold_matched"]["degenerate_scaffolds"],
            "verdict": r["verdict"],
        }
    signs = {name: (v["p_scaf"] > 0.05) for name, v in rows.items()}
    consistent = len(set(signs.values())) == 1
    return {
        "rows": rows,
        "consistent": consistent,
        "granularity_dependent": not consistent,
        "flag": (None if consistent else "SCAFFOLD_GRANULARITY_DEPENDENT"),
    }


# ---------------- TCM 主流程 ----------------

LIB_MOLS = {}


def load_target(t):
    vina = {}
    with open(DOCK / t / "dock_scores.tsv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r.get("affinity", "").strip():
                vina[norm(r["name"])] = -float(r["affinity"])
    pool = sorted(set(vina) & set(LIB_MOLS))
    act = [norm(x) for x in TARGET_MAP[t]["actives"] if norm(x) in pool]
    return pool, act


def main() -> int:
    global LIB_MOLS
    for m in Chem.SDMolSupplier(str(LIB), removeHs=True, sanitize=True):
        if m is not None and m.HasProp("_Name"):
            LIB_MOLS[norm(m.GetProp("_Name"))] = m

    out = {"version": "v3_degeneracy_granularity_effectsize_expectation",
           "definition_note": "EF5_div = hits * scaffolds/10; heuristic, not inferential",
           "semantics": "TOP10_SELF_ENRICHMENT_WITH_SCAFFOLD_NULL_DIAGNOSTICS",
           "null_hypotheses": {
               "label_permutation": "activity labels are randomly assigned across the pool",
               "scaffold_matched": ("given scaffold identity, activity labels are randomly "
                                    "assigned within scaffold"),
               "note": ("两个零假设回答不同问题，不是「严格性层级」。骨架匹配零分布中位数更高"
                        "（阳性骨架在池中常见时更易进 Top10），说明它检验的是更宽松的问题："
                        "骨架本身可携带信号。因此只能并排报告，不能按「通过/不通过」使用。"),
           },
           "K_permutation": K_PERM, "K_scaffold_matched": K_SCAF,
           "degenerate_min_nonact": DEGENERATE_MIN_NONACT,
           "targets": {}}
    for t in ("EGFR", "VEGFR2", "CDK2"):
        pool, act = load_target(t)
        fp = {k: GEN.GetFingerprint(LIB_MOLS[k]) for k in pool}
        scaf_of = {k: murcko(LIB_MOLS[k]) for k in pool}
        r = calibrate(pool, act, fp, scaf_of)
        gs = scaffold_granularity_sensitivity(pool, act, fp, LIB_MOLS)
        r["granularity_sensitivity"] = gs
        out["targets"][t] = r
        print(f"[{t}] obs={r['observed_ef5_div']} (hits {r['observed_hits10']}, "
              f"scaf {r['observed_scaffolds10']}) perm p={r['null_permutation']['p_empirical']} "
              f"scaf p={r['null_scaffold_matched']['p_empirical']} "
              f"degen={len(r['null_scaffold_matched']['degenerate_scaffolds'])} "
              f"gran_dep={gs['granularity_dependent']} → {r['verdict']}")

    DATA.joinpath("null_calibration.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[out] {DATA / 'null_calibration.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
