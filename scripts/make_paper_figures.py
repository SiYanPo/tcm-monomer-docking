#!/usr/bin/env python
"""论文图件：Figure 1（梯度三联图）与 Figure 2（跨打分器 + 多基准效率）。

Figure 1（评审 T3.4 指定的三列）
  A decoy 相似度 → in-sample hits@10（三靶点，含 LOW_N 空心点）
  B decoy 相似度 → 效率（观测/ceiling），画 1.0 参考线：效率=1 即纯槽位算术
  C 四类池构造的效率对比（TCM 原生 / TCM+不相似 / DUD-E / LIT-PCBA 三档）

Figure 2（跨打分器，v5.50 新增）
  A 三个打分器家族的 τ（方向一致、幅度不同）
  B EGFR 上每个 bin 的富集倍数（相对随机基线），看物理打分器在相似 decoy 箱掉到 ≈1

用法：python make_paper_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DATA = Path("G:/Work Buddy/本地文件/2026-11-16-21-31-31/datasets")


def load(n):
    p = DATA / n
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def fig1():
    g = load("decoy_similarity_gradient_absolute.json").get("targets", {})
    lit = load("lit_pcba_multi_pool.json").get("targets", {})
    ho = load("holdout_validation.json").get("targets", {})
    dstyle = load("tcm_dude_style_pool.json").get("targets", {})

    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))

    # v5.54：主梯度扩到 6 个跨化学空间靶点；旧的 3 靶点文件作 fallback。
    gm = load("gradient_multi_target.json").get("targets", {})
    src = gm if gm else g
    # A: hits@10 vs sim
    for t, v in src.items():
        rows = [b for b in v.get("bins", []) if b.get("status") in ("OK", "LOW_N")
                and b.get("in_sample_hits10") is not None]
        x = [b["decoy_max_sim_median"] for b in rows]
        y = [b["in_sample_hits10"] for b in rows]
        ls = "-" if str(v.get("kind", "TCM_natural_product")).startswith("TCM") else "--"
        ax[0].plot(x, y, "o" + ls, label=t, lw=1.4)
        low = [b for b in rows if b["status"] == "LOW_N"]
        if low:
            ax[0].plot([b["decoy_max_sim_median"] for b in low],
                       [b["in_sample_hits10"] for b in low], "o", mfc="white", mec="k", ms=8)
    ax[0].set(xlabel="decoy max Tanimoto to positives", ylabel="in-sample hits@10 (count)",
              title="A  Pool construction drives enrichment (6 targets)")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)

    # B: efficiency vs sim
    for t, v in src.items():
        rows = [b for b in v.get("bins", []) if b.get("status") in ("OK", "LOW_N")
                and b.get("holdout_efficiency_vs_ceiling") is not None]
        ls = "-" if str(v.get("kind", "TCM_natural_product")).startswith("TCM") else "--"
        ax[1].plot([b["decoy_max_sim_median"] for b in rows],
                   [b["holdout_efficiency_vs_ceiling"] for b in rows], "o" + ls,
                   label=t, lw=1.4)
    ax[1].axhline(1.0, ls="--", c="k", lw=1, label="efficiency = 1 (pure arithmetic)")
    ax[1].set(xlabel="decoy max Tanimoto to positives", ylabel="efficiency = observed / ceiling",
              title="B  Only efficiency is comparable")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)

    # C: four pool families
    labels, vals, errs = [], [], []
    for t in ("EGFR", "VEGFR2", "CDK2"):
        if t in ho:
            labels.append(f"native {t}")
            vals.append(ho[t]["top10_hit_rate"] / ho[t]["holdout_ceiling"]
                        if ho[t].get("holdout_ceiling") else np.nan)
            errs.append(0.0)
    if "EGFR" in dstyle:
        labels.append("TCM dissimilar")
        vals.append(dstyle["EGFR"]["holdout_top10"] / dstyle["EGFR"]["ceiling"])
        errs.append(0.0)
    lbl = load("blind_test_dude.json").get("targets", {})
    for t, v in lbl.items():
        h = v.get("holdout") or {}
        if h.get("holdout_ceiling"):
            labels.append(f"DUD-E {t.upper()}")
            vals.append(h["top10_hit_rate"] / h["holdout_ceiling"])
            errs.append(0.0)
    for key, name in (("LIT_NATIVE", "LIT released"), ("LIT_LOW_TAIL", "LIT low-tail"),
                      ("LIT_HIGH_TAIL", "LIT high-tail")):
        vv = [p["efficiency"] for p in
              [x for t in lit.values() for x in (t.get("pools") or [])] + []
              if p.get("pool") == key]
        if vv:
            labels.append(name)
            vals.append(float(np.median(vv)))
            errs.append(float(np.std(vv) / np.sqrt(len(vv))))
    ax[2].bar(range(len(vals)), vals, yerr=errs, capsize=3,
              color=["#4C72B0"] * 3 + ["#55A868"] + ["#C44E52"] * 2 + ["#8172B2"] * 3)
    ax[2].axhline(1.0, ls="--", c="k", lw=1)
    ax[2].set_xticks(range(len(labels)))
    ax[2].set_xticklabels(labels, fontsize=7, rotation=35, ha="right")
    ax[2].set(ylabel="efficiency (observed / ceiling)",
              title="C  Four pool families, one ceiling-normalised axis")
    ax[2].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    p = DATA / "fig1_gradient_and_efficiency.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


def fig2():
    cs = load("cross_scorer_gradient.json").get("targets", {})
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    targets = list(cs)
    scorers = ["ECFP4", "USRCAT", "VINA"]
    w = 0.26
    for i, s in enumerate(scorers):
        ys = [cs[t]["kendall_tau_sim_vs_fill"].get(s) for t in targets]
        ax[0].bar(np.arange(len(targets)) + (i - 1) * w, ys, w, label=s)
    ax[0].axhline(0, c="k", lw=0.8)
    ax[0].set_xticks(range(len(targets)))
    ax[0].set_xticklabels(targets)
    ax[0].set(ylabel="Kendall τ (decoy similarity vs fill)",
              title="D  Same direction, different magnitude")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3, axis="y")

    if "EGFR" in cs:
        rows = cs["EGFR"]["rows"]
        x = [r["decoy_sim_median"] for r in rows]
        for s in scorers:
            ax[1].plot(x, [r[s]["ratio_vs_chance"] for r in rows], "o-", label=s)
        ax[1].axhline(1.0, ls="--", c="k", lw=1, label="chance")
        ax[1].set(xlabel="decoy max Tanimoto to positives",
                  ylabel="enrichment vs chance", title="E  EGFR: physics scorer falls to chance")
        ax[1].legend(fontsize=8)
        ax[1].grid(alpha=0.3)
    fig.tight_layout()
    p = DATA / "fig2_cross_scorer.png"
    fig.savefig(p, dpi=200)
    plt.close(fig)
    return p


if __name__ == "__main__":
    print(fig1())
    print(fig2())
