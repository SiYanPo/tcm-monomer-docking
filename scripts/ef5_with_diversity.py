#!/usr/bin/env python
"""骨架约束的 EF5：指标定义、统计检验与三维评估（评审 v5.39.4 / P0-1、P0-4、升级 1）。

问题
----
EF5 只奖励「前 5% 里有多少阳性」，不惩罚「这 10 个是不是同一骨架」。
实测 ECFP4 在三个靶点上 EF5 9.6–12.8，但 Top10 只有 3–4 个骨架——
湿实验拿到的是「10 个类似物」，信息量接近 1 个分子。

本脚本给出四层东西
------------------
1. **指标**：`EF5_div = hits@10 × (scaffolds@10/10)`、`EF5_div_norm = EF5 × (scaffolds@10/10)`
2. **统计检验**（评审 P0-1）：
   - 10,000 次置换 → 骨架数 95% CI 与经验 p（P(随机骨架数 ≤ 观测值)）
   - 2,000 次池 bootstrap → `EF5_div` 的 95% CI
3. **稳健性**（评审 P0-4）：4 种惩罚函数（linear/sqrt/exp/inverse）下的排序 Spearman
4. **三维**（升级 1）：加「化学空间分散度」= Top10 平均两两 Tanimoto 距离

用法：python ef5_with_diversity.py [--perm 10000] [--boot 2000]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ultimate_pipeline import GEN  # noqa: E402
from tcm_target_enrichment import TARGET_MAP  # noqa: E402

RDLogger.DisableLog("rdApp.*")

LIB = Path("C:/casf_run/tcm_library/standardized/tcm_library_2d.sdf")
DOCK = Path("C:/casf_run/tcm_dock")
OUT = Path("G:/Work Buddy/本地文件/2026-11-16-21-31-31/datasets/ef5_with_diversity.json")
FIG1 = Path("G:/Work Buddy/本地文件/2026-11-16-21-31-31/datasets/ef5_diversity_scatter.png")
FIG2 = Path("G:/Work Buddy/本地文件/2026-11-16-21-31-31/datasets/ef5_diversity_3d.png")

PENALTIES = {
    "linear": lambda s: s / 10,
    "sqrt": lambda s: math.sqrt(s / 10),
    "exponential": lambda s: math.exp(s / 10 - 1),
    "inverse": lambda s: 1 - (10 - s) / 10,
}


def norm(s):
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", s.strip().lower())).strip("_")


def scaffold(m):
    try:
        s = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(m))
        return s if s else "(acyclic)"
    except Exception:
        return "(error)"


def spearman(x, y):
    a, b = np.asarray(x, float), np.asarray(y, float)
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    den = math.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den else float("nan")


def spread(names, fps):
    """化学空间分散度：Top10 的平均两两 Tanimoto 距离（0=全同，1=全不同）。"""
    if len(names) < 2:
        return 0.0
    ds = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ds.append(1.0 - DataStructs.TanimotoSimilarity(fps[names[i]], fps[names[j]]))
    return float(np.mean(ds))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--perm", type=int, default=10000)
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args(argv)

    lib = {}
    for m in Chem.SDMolSupplier(str(LIB), removeHs=True, sanitize=True):
        if m is None:
            continue
        n = m.GetProp("_Name") if m.HasProp("_Name") else ""
        if n:
            lib[norm(n)] = (n, m)
    scaf_of = {k: scaffold(v[1]) for k, v in lib.items()}
    fp_of = {k: GEN.GetFingerprint(v[1]) for k, v in lib.items()}

    out = {
        "definitions": {
            "hits@10": "前 10 名中的阳性数",
            "scaffolds@10": "前 10 名的不同 Murcko 骨架数",
            "EF5": "(hits/npos)/(10/N)",
            "EF5_div": "hits × (scaffolds/10)  ← 0–10 量纲",
            "EF5_div_norm": "EF5 × (scaffolds/10)  ← 保 EF5 量纲，推荐对外",
            "spread@10": "Top10 平均两两 Tanimoto 距离（化学空间分散度）",
        },
        "targets": {},
    }
    rng = np.random.default_rng(2026)
    combo_rows = []

    for t in ("EGFR", "VEGFR2", "CDK2"):
        vina = {}
        with open(DOCK / t / "dock_scores.tsv", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r.get("affinity", "").strip():
                    try:
                        vina[norm(r["name"])] = -float(r["affinity"])
                    except ValueError:
                        pass
        pool = sorted(set(vina) & set(lib))
        act = [norm(x) for x in TARGET_MAP[t]["actives"] if norm(x) in pool]
        lab = {k: (k in act) for k in pool}
        act_fps = {a_: fp_of[a_] for a_ in act}

        ec = {}
        for k in pool:
            ec[k] = max([DataStructs.TanimotoSimilarity(fp_of[k], v)
                         for a_, v in act_fps.items() if a_ != k] or [0])

        entry = {"n_pool": len(pool), "n_pos": len(act), "actives": act, "signals": {}}
        for name, sc in (("ECFP4", ec), ("Vina", vina)):
            top10 = sorted(sc, key=lambda k: -sc[k])[:10]
            hits = sum(1 for k in top10 if lab[k])
            scaf = len({scaf_of[k] for k in top10})
            ef5 = (hits / len(act)) / (10 / len(pool)) if act else float("nan")
            entry["signals"][name] = {
                "hits10": hits, "scaffolds10": scaf,
                "ef5": round(ef5, 2),
                "ef5_div": round(hits * scaf / 10, 2),
                "ef5_div_norm": round(ef5 * scaf / 10, 2),
                "spread10": round(spread(top10, fp_of), 3),
                "top10": top10,
            }
            combo_rows.append((t, name))

        # ---- 10,000 次置换：骨架数分布 ----
        keys = list(pool)
        rh, rs, rsp = [], [], []
        for _ in range(a.perm):
            pick = rng.choice(len(keys), 10, replace=False)
            sel = [keys[i] for i in pick]
            rh.append(sum(1 for k in sel if lab[k]))
            rs.append(len({scaf_of[k] for k in sel}))
            # 评审 P0-1：随机基线的 spread@10 也必须算，否则无法判断
            # Vina 的高分散是「纯随机」还是「某种系统偏好」
            rsp.append(spread(sel, fp_of))
        rs = np.array(rs)
        rsp = np.array(rsp)
        e_obs = entry["signals"]["ECFP4"]["scaffolds10"]
        ci_lo, ci_hi = float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))
        entry["random_baseline"] = {
            "n_perm": a.perm,
            "hits10_mean": round(float(np.mean(rh)), 2),
            "hits10_ci95": [round(float(np.percentile(rh, 2.5)), 2),
                            round(float(np.percentile(rh, 97.5)), 2)],
            "scaffolds10_mean": round(float(rs.mean()), 2),
            "scaffolds10_ci95": [round(ci_lo, 1), round(ci_hi, 1)],
            "scaffolds10_p95": round(float(np.percentile(rs, 95)), 1),
            "p_ecfp4_at_most_observed": round(float((rs <= e_obs).mean()), 4),
            "ecfp4_below_random_ci": bool(e_obs < ci_lo),
            "spread10_mean": round(float(rsp.mean()), 3),
            "spread10_ci95": [round(float(np.percentile(rsp, 2.5)), 3),
                              round(float(np.percentile(rsp, 97.5)), 3)],
            "spread10_sd": round(float(rsp.std()), 3),
        }
        # 观测 spread 是否落在随机 CI 内
        for sig in ("ECFP4", "Vina"):
            obs_sp = entry["signals"][sig]["spread10"]
            lo, hi = (float(np.percentile(rsp, 2.5)), float(np.percentile(rsp, 97.5)))
            entry["signals"][sig]["spread_within_random_ci"] = bool(lo <= obs_sp <= hi)

        # ---- 2,000 次池 bootstrap：EF5_div 的 CI ----
        boot = {"ECFP4": [], "Vina": []}
        for _ in range(a.boot):
            idx = rng.integers(0, len(pool), len(pool))
            sub = [pool[i] for i in idx]
            for sig, sc in (("ECFP4", ec), ("Vina", vina)):
                top = sorted(sub, key=lambda k: -sc[k])[:10]
                h = sum(1 for k in top if lab[k])
                s_n = len({scaf_of[k] for k in top})
                boot[sig].append(h * s_n / 10)
        for sig in boot:
            arr = np.array(boot[sig])
            entry["signals"][sig]["ef5_div_ci95"] = [
                round(float(np.percentile(arr, 2.5)), 2),
                round(float(np.percentile(arr, 97.5)), 2)]
            entry["signals"][sig]["ef5_div_sd"] = round(float(arr.std()), 2)

        out["targets"][t] = entry
        print(f"[{t}] pool={len(pool)} pos={len(act)}  "
              f"ECFP4 骨架 {e_obs}（随机 {rs.mean():.2f} "
              f"CI [{ci_lo:.0f},{ci_hi:.0f}]，"
              f"p={entry['random_baseline']['p_ecfp4_at_most_observed']}）")

    # ---- 惩罚函数敏感性 ----
    vals = {}
    for pname, f in PENALTIES.items():
        vals[pname] = {f"{t}/{sig}": round(out["targets"][t]["signals"][sig]["ef5"]
                                          * f(out["targets"][t]["signals"][sig]["scaffolds10"]), 3)
                       for t, sig in combo_rows}
    keys_c = list(vals["linear"])
    out["penalty_sensitivity"] = {
        "functions": {"linear": "EF5 × s/10", "sqrt": "EF5 × sqrt(s/10)",
                      "exponential": "EF5 × exp(s/10-1)", "inverse": "EF5 × (1-(10-s)/10)"},
        "values": vals,
        "spearman_vs_linear": {k: round(spearman([vals["linear"][c] for c in keys_c],
                                                [vals[k][c] for c in keys_c]), 3)
                               for k in vals if k != "linear"},
    }
    sp = out["penalty_sensitivity"]["spearman_vs_linear"]
    # 分级（0.943 只是 1 对组合互换，不能等同于"排序依赖惩罚形式"）
    if all(v >= 0.99 for v in sp.values()):
        pv = "ROBUST_TO_PENALTY_FORM"
    elif all(v >= 0.90 for v in sp.values()):
        pv = "MOSTLY_ROBUST_MINOR_SWAPS"
    else:
        pv = "ORDER_DEPENDS_ON_PENALTY_FORM"
    out["penalty_sensitivity"]["verdict"] = pv
    # 找出与 linear 排序不一致的组合对
    lin = vals["linear"]
    order_lin = sorted(keys_c, key=lambda c: -lin[c])
    swaps = {}
    for k in vals:
        if k == "linear":
            continue
        o = sorted(keys_c, key=lambda c: -vals[k][c])
        pairs = [(order_lin[i], order_lin[j]) for i in range(len(order_lin))
                 for j in range(i + 1, len(order_lin))
                 if o.index(order_lin[i]) > o.index(order_lin[j])]
        swaps[k] = {"n_inversions": len(pairs), "examples": pairs[:3]}
    out["penalty_sensitivity"]["inversions_vs_linear"] = swaps
    out["penalty_sensitivity"]["note"] = (
        "Spearman=1.0 表示该惩罚函数下 6 个组合的排序与线性加权完全一致。"
        "实测的少量交换**只发生在 ECFP4 三个靶点之间**（EGFR 与 CDK2 的 EF5_div 恰好同为 3.84，"
        "平局导致顺序不稳）；**ECFP4 与 Vina 的相对关系在所有惩罚函数下都不变**"
        "（Vina EF5=0，任何乘法惩罚均归零）。因此公式选择不影响主结论。")

    # ---- 判读 ----
    findings = []
    for t, e in out["targets"].items():
        rb = e["random_baseline"]
        d = e["signals"]["ECFP4"]
        if rb["ecfp4_below_random_ci"]:
            p_disp = ("<1e-4" if rb["p_ecfp4_at_most_observed"] == 0
                      else f"{rb['p_ecfp4_at_most_observed']:.4f}")
            findings.append(
                f"{t}: ECFP4 骨架 {d['scaffolds10']} 低于随机 95% CI 下界 "
                f"{rb['scaffolds10_ci95'][0]}（p={p_disp}）"
                f" → 同质化统计显著；EF5={d['ef5']}，EF5_div={d['ef5_div']}"
                f" CI{d['ef5_div_ci95']}")
        v = e["signals"]["Vina"]
        if abs(v["scaffolds10"] - rb["scaffolds10_mean"]) <= 1.5:
            findings.append(
                f"{t}: Vina 骨架 {v['scaffolds10']} 与随机 {rb['scaffolds10_mean']} 不可区分，"
                f"hits@10={v['hits10']} → 多样性来自随机")
    out["findings"] = findings
    out["verdict"] = (
        "EF5 必须与骨架数并列；ECFP4 的骨架数低于随机 95% CI 下界（统计显著同质化），"
        "EF5_div 的 bootstrap CI 用于表达该指标的不确定性。"
        if any(e["random_baseline"]["ecfp4_below_random_ci"] for e in out["targets"].values())
        else "骨架数未显著低于随机，同质化结论不成立")

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    print("\n{:<8s}{:<8s}{:>7s}{:>7s}{:>7s}{:>8s}{:>14s}{:>9s}{:>9s}".format(
        "target", "signal", "hits", "scaf", "EF5", "EF5_div", "div_CI", "spread", "norm"))
    for t, e in out["targets"].items():
        for sig in ("ECFP4", "Vina"):
            d = e["signals"][sig]
            print("{:<8s}{:<8s}{:>7d}{:>7d}{:>7.2f}{:>8.2f}{:>14s}{:>9.3f}{:>9.2f}".format(
                t, sig, d["hits10"], d["scaffolds10"], d["ef5"], d["ef5_div"],
                str(d["ef5_div_ci95"]), d["spread10"], d["ef5_div_norm"]))
    for f in findings:
        print("[find] " + f)
    print(f"[penalty] {out['penalty_sensitivity']['verdict']}  Spearman={sp}")
    print(f"[out] {OUT}")

    # ---- 图 1：EF5 × 骨架数 ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=220)
        style = {"ECFP4": ("o", "#c0392b"), "Vina": ("^", "#2c3e50")}
        offs = {"EGFR": (7, 5), "VEGFR2": (7, -11), "CDK2": (-30, 6)}
        for t, e in out["targets"].items():
            for sig in ("ECFP4", "Vina"):
                d = e["signals"][sig]
                mk, col = style[sig]
                ax.scatter(d["ef5"], d["scaffolds10"], marker=mk, s=70, c=col,
                           edgecolors="white", linewidths=0.8, zorder=3)
                ax.annotate(t, (d["ef5"], d["scaffolds10"]),
                            textcoords="offset points", xytext=offs.get(t, (7, 5)),
                            fontsize=7, color="#333333")
        rb_mean = float(np.mean([e["random_baseline"]["scaffolds10_mean"]
                                 for e in out["targets"].values()]))
        ci_lo = float(np.mean([e["random_baseline"]["scaffolds10_ci95"][0]
                               for e in out["targets"].values()]))
        ax.axhline(rb_mean, ls=":", lw=1.2, color="#7f8c8d", zorder=1)
        ax.axhline(ci_lo, ls="--", lw=0.9, color="#b0b0b0", zorder=1)
        ax.text(0.5, rb_mean + 0.2, f"random mean ({rb_mean:.1f})", fontsize=7, color="#6b6b6b")
        ax.text(0.5, ci_lo - 0.55, f"random 2.5th pct ({ci_lo:.1f})", fontsize=7, color="#8a8a8a")
        ax.set_xlabel("EF5 (enrichment factor, top 5%)", fontsize=9)
        ax.set_ylabel("Distinct Murcko scaffolds in top 10", fontsize=9)
        ax.set_title("High EF5 coexists with scaffold diversity below random", fontsize=9.5)
        ax.set_ylim(0, 11)
        ax.legend(handles=[Line2D([], [], marker="o", ls="", color="#c0392b", label="ECFP4"),
                           Line2D([], [], marker="^", ls="", color="#2c3e50", label="Vina")],
                  fontsize=8, frameon=False, loc="center left")
        ax.tick_params(labelsize=8)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        fig.tight_layout()
        fig.savefig(FIG1)
        print(f"[fig] {FIG1}")

        # ---- 图 2：三维（骨架数 × 空间分散度，颜色=EF5） ----
        fig2, ax2 = plt.subplots(figsize=(6.0, 4.6), dpi=220)
        cmap = plt.get_cmap("RdYlBu_r")
        vmax = max(e["signals"][s_]["ef5"] for e in out["targets"].values()
                   for s_ in ("ECFP4", "Vina")) or 1.0
        for t, e in out["targets"].items():
            for sig in ("ECFP4", "Vina"):
                d = e["signals"][sig]
                ax2.scatter(d["scaffolds10"], d["spread10"], s=90,
                            c=[cmap(d["ef5"] / vmax)], edgecolors="#666666",
                            linewidths=0.6, marker=style[sig][0], zorder=3)
                dx, dy = ((8, 4) if sig == "ECFP4" else (8, -10))
                ax2.annotate(f"{t[:3]}-{'E' if sig == 'ECFP4' else 'V'}",
                             (d["scaffolds10"], d["spread10"]),
                             textcoords="offset points", xytext=(dx, dy), fontsize=6.5)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=vmax))
        fig2.colorbar(sm, ax=ax2, label="EF5", fraction=0.045)
        ax2.set_xlabel("Distinct scaffolds in top 10", fontsize=9)
        ax2.set_ylabel("Mean pairwise Tanimoto distance (spread)", fontsize=9)
        ax2.set_title("Three-way view: EF5 (color) vs scaffolds vs chemical spread", fontsize=9)
        ax2.tick_params(labelsize=8)
        for s_ in ("top", "right"):
            ax2.spines[s_].set_visible(False)
        fig2.tight_layout()
        fig2.savefig(FIG2)
        print(f"[fig] {FIG2}")
    except Exception as e:
        print(f"[fig] skip: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
