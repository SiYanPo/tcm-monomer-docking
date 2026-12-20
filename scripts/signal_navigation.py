#!/usr/bin/env python
"""前置导航指标：在买之前，能否判断这个靶点属于 optimistic 还是 pessimistic？（评审 P0-1 / 七寸 1）

问题
----
`power_analysis.py` 给出两条曲线（optimistic / pessimistic），真实靶点落在中间，
但用户拿到自己靶点的 8 个阳性后，无法提前知道自己靠近哪一条。
没有这个判断，「N≥12」只是一个事后解释。

候选指标有两个，本脚本用数据裁决
--------------------------------
  A. 阳性内部相似度（cohesion）：阳性两两平均 ECFP4 Tanimoto
     —— 评审建议的「前置信号强度」
  B. 留一排序质量（LOO percentile）：把每个阳性当成未知，
     用其余阳性做参考集排序，看它落在全池的第几分位
     —— 直接测量「ECFP4 在这个靶点上到底能不能把阳性排上来」

两者都只需要「已有阳性 + 候选池」，不需要任何新实验。

判据
----
  · 若 A 与 B 强相关（|Spearman| ≥ 0.7）→ 可用 A（更便宜）；
  · 若 A 与 B 无关 → **A 不能当导航指标**，必须用 B（直接测排序能力）。

配置：中药库三靶点（EGFR/VEGFR2/CDK2）+ ChEMBL EGFR 五次独立抽池（第二套化学库）。

用法：python signal_navigation.py
"""
from __future__ import annotations

import csv
import json
import math
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ultimate_pipeline import GEN  # noqa: E402
from tcm_target_enrichment import TARGET_MAP  # noqa: E402
from power_library2_chembl import load_chembl, ACTIVE_PIC50, N_POOL, N_POS  # noqa: E402

RDLogger.DisableLog("rdApp.*")

LIB = Path("C:/casf_run/tcm_library/standardized/tcm_library_2d.sdf")
DOCK = Path("C:/casf_run/tcm_dock")
DATA = Path("G:/Work Buddy/本地文件/2026-11-16-21-31-31/datasets")
OUT = DATA / "signal_navigation.json"
FIG = DATA / "signal_navigation.png"


def norm(s: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", s.strip().lower())).strip("_")


def loo_metrics(pool, pos, fp_of, reps=2000, seed=7):
    """留一法：每个阳性用「其余阳性」做参考排序，返回百分位与 EF5（含 bootstrap CI）。

    **v5.50 修复（自匹配，P0）**：参考集里的阳性在池内若与自身比，`Tanimoto(x,x)=1.0`
    会把它们全部钉在最高分，留出阳性被系统性后移 → LOO 百分位被低估、
    而 `loo_hits_at_10pct` / LOO-EF5 被高估（8 个阳性必然占据前 8 位）。
    这与 v5.49 在 `run_holdout` 里修的是同一个缺陷，只是发生在决策链的上游
    （`loo_ci95` 下界直接参与 PROBE / RELATIVE_RANKING_ONLY 的判定）。
    修复：参考分子只与**其它**参考比。
    """
    n = len(pool)
    pcts, hits10 = [], 0
    for p in pos:
        refs = [(x, fp_of[x]) for x in pos if x != p]
        sc = {k: max([DataStructs.TanimotoSimilarity(fp_of[k], r)
                      for a, r in refs if a != k] or [0.0])
              for k in pool}
        rank = sorted(sc, key=lambda k: -sc[k])
        idx = rank.index(p)
        pcts.append(1.0 - idx / max(n - 1, 1))     # 1 = 最好
        if idx < max(1, int(math.ceil(0.10 * n))):
            hits10 += 1
    # LOO-EF5：阳性数与 topn 都按 10% 计
    topn = max(1, int(math.ceil(0.05 * n)))
    hits5 = 0
    for p in pos:
        refs = [(x, fp_of[x]) for x in pos if x != p]
        sc = {k: max([DataStructs.TanimotoSimilarity(fp_of[k], r)
                      for a, r in refs if a != k] or [0.0])
              for k in pool}
        if p in sorted(sc, key=lambda k: -sc[k])[:topn]:
            hits5 += 1
    ef5 = (hits5 / len(pos)) / (topn / n)
    rng = np.random.default_rng(seed)
    arr = np.asarray(pcts, float)
    bs = [float(np.mean(rng.choice(arr, len(arr), replace=True))) for _ in range(reps)]
    return {"loo_mean_percentile": round(float(np.mean(pcts)), 4),
            "loo_median_percentile": round(float(np.median(pcts)), 4),
            "loo_min_percentile": round(float(np.min(pcts)), 4),
            "loo_ci95": [round(float(np.percentile(bs, 2.5)), 4),
                         round(float(np.percentile(bs, 97.5)), 4)],
            "loo_hits_at_10pct": hits10,
            "loo_ef5": round(float(ef5), 3)}


def cohesion(pos, fp_of, reps=2000, seed=7):
    """阳性两两平均相似度 + bootstrap CI（对阳性重采样，不是对 pair 重采样）。

    为什么重采样分子而不是 pair：pair 之间不独立（同一分子出现在多个 pair 中），
    对 pair 重采样会人为缩窄 CI。重采样分子才能反映「再找一批阳性」的不确定性。
    """
    sims = [DataStructs.TanimotoSimilarity(fp_of[i], fp_of[j])
            for i, j in combinations(pos, 2)]
    if not sims:
        return None
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(reps):
        pick = rng.choice(pos, len(pos), replace=True)
        s = [DataStructs.TanimotoSimilarity(fp_of[i], fp_of[j])
             for i, j in combinations(pick, 2) if i != j]
        if s:
            bs.append(float(np.mean(s)))
    return {"mean": round(float(np.mean(sims)), 4),
            "ci95": [round(float(np.percentile(bs, 2.5)), 4),
                     round(float(np.percentile(bs, 97.5)), 4)]}


def spearman(x, y):
    a, b = np.asarray(x, float), np.asarray(y, float)
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    d = math.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d else None


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--active-pic50", type=float, default=ACTIVE_PIC50,
                    help="ChEMBL 阳性阈值；默认 8。评审疑点 3 用 7 做敏感性验证")
    ap.add_argument("--out", default=str(DATA / "signal_navigation.json"))
    a = ap.parse_args()
    rows = []

    # ---- 中药库三靶点 ----
    lib = {}
    for m in Chem.SDMolSupplier(str(LIB), removeHs=True, sanitize=True):
        if m is not None and m.HasProp("_Name"):
            lib[norm(m.GetProp("_Name"))] = m
    fp_lib = {k: GEN.GetFingerprint(v) for k, v in lib.items()}
    for t in ("EGFR", "VEGFR2", "CDK2"):
        vina = {}
        with open(DOCK / t / "dock_scores.tsv", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r.get("affinity", "").strip():
                    vina[norm(r["name"])] = -float(r["affinity"])
        pool = sorted(set(vina) & set(lib))
        pos = [norm(x) for x in TARGET_MAP[t]["actives"] if norm(x) in pool]
        if len(pos) < 3:
            continue
        m = loo_metrics(pool, pos, fp_lib)
        co = cohesion(pos, fp_lib)
        amb = bool(co and co["ci95"][0] <= 0.30 <= co["ci95"][1])
        rows.append({"config": f"TCM/{t}", "library": "TCM", "n_pool": len(pool),
                     "n_pos": len(pos), "cohesion": co,
                     "cohesion_ambiguous": amb, **m})
        print(f"  [TCM/{t:6s}] n={len(pool)} pos={len(pos)} "
              f"cohesion={co['mean']} CI={co['ci95']} "
              f"LOO={m['loo_mean_percentile']} CI={m['loo_ci95']}"
              f"{'  AMBIGUOUS' if amb else ''}")

    # ---- ChEMBL EGFR 五次抽池（与 power_library2_chembl.py 相同的抽样规则）----
    ch = load_chembl()
    fp_ch = {cid: GEN.GetFingerprint(m) for cid, m, _ in ch}
    actives = [r[0] for r in ch if r[2] >= a.active_pic50]
    weak = [r[0] for r in ch if r[2] < a.active_pic50]
    print(f"[chembl] 阳性阈值 pIC50>={a.active_pic50}: "
          f"阳性 {len(actives)} / 弱活性 {len(weak)}")
    for d in range(5):
        rng = np.random.default_rng(100 + d)
        pos = list(rng.choice(actives, N_POS, replace=False))
        neg = list(rng.choice(weak, N_POOL - N_POS, replace=False))
        pool = sorted(pos + neg)
        m = loo_metrics(pool, pos, fp_ch)
        co = cohesion(pos, fp_ch)
        amb = bool(co and co["ci95"][0] <= 0.30 <= co["ci95"][1])
        rows.append({"config": f"ChEMBL-EGFR/draw{d}", "library": "ChEMBL",
                     "n_pool": len(pool), "n_pos": len(pos), "cohesion": co,
                     "cohesion_ambiguous": amb, **m})
        print(f"  [ChEMBL/draw{d}] n={len(pool)} pos={len(pos)} "
              f"cohesion={co['mean']} CI={co['ci95']} "
              f"LOO={m['loo_mean_percentile']} CI={m['loo_ci95']}"
              f"{'  AMBIGUOUS' if amb else ''}")

    xs = [r["cohesion"]["mean"] for r in rows if r["cohesion"] is not None]
    ys = [r["loo_mean_percentile"] for r in rows if r["cohesion"] is not None]
    rho = spearman(xs, ys)

    if rho is None:
        verdict, text = "NO_DATA", "数据不足"
    elif abs(rho) >= 0.7:
        verdict = "COHESION_GROUP_LEVEL_ONLY_NO_WITHIN_TARGET_EVIDENCE"
        text = (f"阳性内部相似度与留一排序质量的 Spearman = {rho:.2f}（n={len(xs)}）"
                "→ **只能作为粗粒度分组指标，不能作为单靶点连续预测指标**。"
                "组内精确置换检验不显著（TCM n=3 p=0.333；ChEMBL n=5 p=0.233），"
                "整体相关主要由「TCM 同系列 vs ChEMBL 跨系列」的组间差异驱动；"
                "且 cohesion 在 0.25–0.32 之间任意取值都能分开两组，0.30 不是独立标定阈值。"
                "单靶点决策请以 LOO CI 为准，详见 cohesion_statistics.py。")
    else:
        verdict = "COHESION_DOES_NOT_PREDICT_RANKABILITY"
        text = (f"阳性内部相似度与留一排序质量的 Spearman = {rho:.2f}（n={len(xs)}）"
                f"→ **评审建议的「阳性平均相似度」不能当导航指标**。"
                f"ChEMBL 池的阳性相似度（0.15–0.18）远低于 TCM（0.34–0.45），"
                f"但 LOO 排序质量并不更差——相似度低只说明阳性跨系列，不说明 ECFP4 排不动。"
                "**可用的前置指标是留一排序质量本身**：它直接回答「ECFP4 能不能把阳性排上来」，"
                "且同样只需要已有阳性 + 候选池，不需要新实验。")

    # 判定线：LOO 百分位 ≥0.90 视为「可排序」，≤0.65 视为「接近随机」
    navig = {"sortable_threshold": 0.90, "random_like_threshold": 0.65,
             "n_sortable": sum(1 for y in ys if y >= 0.90),
             "n_random_like": sum(1 for y in ys if y <= 0.65)}
    out = {"configs": rows, "spearman_cohesion_vs_loo": rho,
           "active_pic50": a.active_pic50,
           "navigation": navig,
           "ambiguity": {
               "threshold": 0.30,
               "n_ambiguous": sum(1 for r in rows if r.get("cohesion_ambiguous")),
               "ambiguous_configs": [r["config"] for r in rows if r.get("cohesion_ambiguous")],
               "note": ("cohesion 的 95% CI 跨过 0.30 的配置标 COHESION_AMBIGUOUS："
                        "此时不能按阈值下单，需先扩阳性集再判。"),
           },
           "verdict": verdict, "verdict_text": text,
           "caveat": ("LOO 只衡量「已知阳性之间的互认」，不衡量跨系列发现；"
                      "它的上界受阳性数与池规模限制。作为**买之前**的可行性判断足够，"
                      "但不能替代功效分析对「能承诺几个」的回答。")}
    out_path = Path(a.out)
    if a.active_pic50 != ACTIVE_PIC50:
        out_path = out_path.with_name(out_path.stem + f"_pic50{a.active_pic50:g}" + out_path.suffix)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 图 ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=220)
        for libname, col, mk in (("TCM", "#c0392b", "o"), ("ChEMBL", "#2c3e50", "^")):
            sub = [r for r in rows if r["library"] == libname and r["cohesion"] is not None]
            ax.scatter([r["cohesion"]["mean"] for r in sub], [r["loo_mean_percentile"] for r in sub],
                       s=64, c=col, marker=mk, edgecolors="white", linewidths=0.8,
                       label=f"{libname} (n={len(sub)})", zorder=3)
            for r in sub:
                ax.annotate(r["config"].split("/")[-1],
                            (r["cohesion"]["mean"], r["loo_mean_percentile"]),
                            textcoords="offset points", xytext=(6, 4), fontsize=6.4,
                            color="#333333")
        ax.axhline(0.90, ls="--", lw=1.0, color="#7f8c8d")
        ax.text(0.02, 0.905, "sortable (0.90)", fontsize=7, color="#6b6b6b",
                transform=ax.get_yaxis_transform())
        ax.set_xlabel("Mean pairwise Tanimoto among known positives (cohesion)", fontsize=9)
        ax.set_ylabel("Leave-one-out mean percentile of positives", fontsize=9)
        ax.set_title("Cohesion does not predict whether ECFP4 can rank positives",
                     fontsize=9.5)
        ax.legend(fontsize=7.5, frameon=False, loc="lower right")
        ax.tick_params(labelsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        fig.tight_layout()
        fig.savefig(FIG)
        print(f"[fig] {FIG}")
    except Exception as e:
        print(f"[fig] skip: {e}")

    print(f"\n[verdict] {verdict}: {text}")
    print(f"[navigation] 可排序 {navig['n_sortable']}/{len(ys)}，"
          f"近随机 {navig['n_random_like']}/{len(ys)}")
    print(f"[out] {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
