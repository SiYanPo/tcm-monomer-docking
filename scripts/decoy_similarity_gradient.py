#!/usr/bin/env python
"""decoy 相似度梯度实验（评审 R4 / L3.1–L3.3）。

问题：§4.s 目前只有三个离散池（TCM 原生 / TCM+不相似 / DUD-E），三个点只能说明
「池构造不同，数字不同」。要把它从**观察**升级为**可预测的曲线**，需要固定其它一切、
只连续改变 decoy 与阳性的相似度，看富集数字怎么走。

设计（预注册，跑前冻结）：
  1. 候选 decoy = ChEMBL 药化库全部去重分子；对每个分子算 s = max Tanimoto(decoy, 阳性)。
  2. 按 s 的**分位数十等分**分层（0–10%、10–20%、…、90–100%），每层随机抽
     N_DECOY=167 个（与三池实验同规模、同 seed 规则）。
  3. 每层构造池：全部阳性 + 该层 167 个 decoy；跑 ECFP4 排序 →
     in-sample hits@10 / scaffolds@10 / EF5_div / 标准 EF5 → holdout Top-10。
  4. 主终点：in-sample hits@10 随「层中位 s」的单调性（Kendall τ + 逐层值）。
     次终点：holdout 与 ceiling 归一化效率（观测/ceiling），用于区分
     「算术上限」与「排序能力」。

读法（写进产物，防止事后解释）：
  · 单调下降 → 「池构造决定富集」由三个点升级为一条可预测曲线；
  · 非单调 → decoy 相似度不是唯一驱动因素，需要引入骨架/物性匹配等第二变量；
  · holdout 效率 ≈1 → 该层的 holdout 只是 ceiling 的算术后果，不含排序信息。

产物：datasets/decoy_similarity_gradient.json + decoy_similarity_gradient.png

用法：
  python decoy_similarity_gradient.py --targets EGFR,VEGFR2,CDK2
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ultimate_pipeline import GEN  # noqa: E402
from tcm_target_enrichment import TARGET_MAP  # noqa: E402
from null_calibration import calibrate, murcko  # noqa: E402
from holdout_validation import run_holdout  # noqa: E402

RDLogger.DisableLog("rdApp.*")
DATA = Path("G:/Work Buddy/本地文件/2026-11-16-21-31-31/datasets")
LIB = Path("C:/casf_run/tcm_library/standardized/tcm_library_2d.sdf")
CHEMBL = Path("C:/casf_run/chembl_cache")
N_DECOY = 167
SEED = 2026
N_BINS = 10


def norm(s):
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", s.strip().lower())).strip("_")


def load_tcm():
    lib = {}
    for m in Chem.SDMolSupplier(str(LIB), removeHs=True, sanitize=True):
        if m is not None and m.HasProp("_Name"):
            lib[norm(m.GetProp("_Name"))] = m
    return lib


def chembl_pool():
    seen, out = set(), []
    for f in sorted(CHEMBL.glob("smiles_*.json")) + sorted(CHEMBL.glob("egfr_smiles_*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        for cid, smi in d.items():
            m = Chem.MolFromSmiles(smi)
            if m is None:
                continue
            can = Chem.MolToSmiles(m)
            if can in seen:
                continue
            seen.add(can)
            out.append((cid, GEN.GetFingerprint(m)))
    return out


ABSOLUTE_CUTS = [0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.70, 1.01]


def absolute_bins(ch, lib, act, act_fps):
    """绝对相似度分箱（第二套预注册设计，专为覆盖分位数版本测不到的区间）。

    为什么需要第二套：ChEMBL 药化库与 TCM 黄酮的拓扑距离极远，其 max Tanimoto 的
    90% 分位只有 ~0.14，分位数十等分把整条曲线压进 0.03–0.19 的窄窗，只能看到
    「顶层十分位掉一格」。要覆盖真实工作区间（s 至 0.5+），必须把**同化学空间的
    库内分子**并入候选 decoy 源——它们才是高相似度端的唯一来源。
    切点与「每箱 167 个（不足则全用）」在跑前冻结。
    """
    cand = [(cid, fp) for cid, fp in ch]
    for name, m in lib.items():
        if name in act:
            continue
        cand.append((f"TCM::{name}", GEN.GetFingerprint(m)))
    s = np.array([max(DataStructs.BulkTanimotoSimilarity(fp, act_fps)) for _, fp in cand])
    return cand, s


def wilson(hits, n, z=1.96):
    """二项比例的 Wilson 区间（评审 T1.4）：报告每箱命中率的不确定度。"""
    if not n:
        return None
    p = hits / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return [round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)]


def tau_bootstrap(x, y, n_boot=2000, seed=17):
    """τ 的 bootstrap CI：对**箱**重采样（箱是独立单位，分子不是）。"""
    if len(x) < 3:
        return None
    rng = np.random.default_rng(seed)
    xs, ys = np.asarray(x, float), np.asarray(y, float)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(xs), len(xs))
        if len(set(idx.tolist())) < 2:
            continue
        v = kendall_tau(xs[idx], ys[idx])
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    return {"median": round(float(np.median(vals)), 3),
            "ci95": [round(float(np.percentile(vals, 2.5)), 3),
                     round(float(np.percentile(vals, 97.5)), 3)],
            "n_boot": len(vals)}


def kendall_tau(x, y):
    n = len(x)
    if n < 3:
        return None
    s = 0
    for i in range(n):
        for j in range(i + 1, n):
            s += np.sign((x[i] - x[j]) * (y[i] - y[j]))
    return round(float(s) / (n * (n - 1) / 2), 3)


def run_target_absolute(t, lib, ch):
    act = [norm(x) for x in TARGET_MAP[t]["actives"] if norm(x) in lib]
    act_fps = [GEN.GetFingerprint(lib[a]) for a in act]
    cand, s = absolute_bins(ch, lib, act, act_fps)
    rng = np.random.default_rng(SEED)
    rows = []
    for b in range(len(ABSOLUTE_CUTS) - 1):
        lo, hi = ABSOLUTE_CUTS[b], ABSOLUTE_CUTS[b + 1]
        idx = np.where((s >= lo) & (s < hi))[0]
        if idx.size == 0:
            rows.append({"bin": b, "decoy_max_sim_range": [lo, hi],
                         "n_available": 0, "status": "EMPTY_BIN"})
            continue
        n_use = int(min(N_DECOY, idx.size))
        pick = rng.choice(idx, n_use, replace=False)
        fp = {f"POS_{a}": act_fps[i] for i, a in enumerate(act)}
        scaf = {f"POS_{a}": murcko(lib[a]) for a in act}
        for j, p in enumerate(pick):
            k = f"DEC_{b}_{j}"
            fp[k] = cand[p][1]
            scaf[k] = f"DECOY::{cand[p][0]}"
        pool = sorted(fp)
        r = calibrate(pool, [f"POS_{a}" for a in act], fp, scaf, seed=SEED,
                      k_perm=2000, k_scaf=1000)
        ho = run_holdout(pool, [f"POS_{a}" for a in act], fp, scaf, seed=SEED)
        ceil = ho.get("holdout_ceiling")
        rows.append({
            "bin": b, "decoy_max_sim_range": [lo, hi],
            "decoy_max_sim_median": round(float(np.median(s[pick])), 3),
            "decoy_sim_p90": round(float(np.percentile(s[pick], 90)), 3),
            "n_available": int(idx.size), "n_decoy_actual": n_use,
            "n_from_tcm_library": int(sum(1 for p in pick if str(cand[p][0]).startswith("TCM::"))),
            "in_sample_hits10": r["observed_hits10"],
            "in_sample_scaffolds10": r["observed_scaffolds10"],
            "in_sample_ef5_div": r["observed_ef5_div"],
            "standard_ef5": r["standard_ef5"],
            "holdout_top10": ho["top10_hit_rate"],
            "holdout_ceiling": ceil,
            "holdout_efficiency_vs_ceiling": (
                round(ho["top10_hit_rate"] / ceil, 3)
                if ceil and ho["top10_hit_rate"] is not None else None),
            "status": "OK" if n_use >= 40 else "LOW_N",
        })
    ok = [r for r in rows if r["status"] in ("OK", "LOW_N")]
    tau_hits = kendall_tau([r["decoy_max_sim_median"] for r in ok],
                           [r["in_sample_hits10"] for r in ok])
    tau_ho = kendall_tau([r["decoy_max_sim_median"] for r in ok],
                         [r["holdout_top10"] for r in ok])
    effs = [r["holdout_efficiency_vs_ceiling"] for r in ok
            if r["holdout_efficiency_vs_ceiling"] is not None]
    if tau_hits is None:
        shape = "NOT_ASSESSABLE"
    elif tau_hits <= -0.6:
        shape = "MONOTONE_DECREASING_SUPPORTED"
    elif tau_hits >= 0.6:
        shape = "MONOTONE_INCREASING_UNEXPECTED"
    else:
        shape = "NON_MONOTONE_DECOY_SIMILARITY_NOT_SOLE_DRIVER"
    xsa = [r["decoy_max_sim_median"] for r in ok]
    # 敏感性：去掉 LOW_N 箱（n<40）后 τ 是否变号
    robust = [r for r in ok if r["status"] == "OK"]
    tau_robust = (kendall_tau([r["decoy_max_sim_median"] for r in robust],
                              [r["in_sample_hits10"] for r in robust])
                  if len(robust) >= 3 else None)
    return {"target": t, "binning": "absolute", "n_pos": len(act),
            "cut_points": ABSOLUTE_CUTS,
            "kendall_tau_bootstrap": tau_bootstrap(xsa, [r["in_sample_hits10"] for r in ok]),
            "kendall_tau_excluding_LOW_N": tau_robust,
            "low_n_bins": [r["bin"] for r in ok if r["status"] == "LOW_N"],
            "n_candidate_decoys": len(cand),
            "n_candidate_from_tcm": sum(1 for c, _ in cand if str(c).startswith("TCM::")),
            "bins": rows,
            "kendall_tau_sim_vs_in_sample_hits10": tau_hits,
            "kendall_tau_sim_vs_holdout": tau_ho,
            "holdout_efficiency_range": ([round(min(effs), 3), round(max(effs), 3)]
                                        if effs else None),
            "shape_verdict": shape}


def run_target(t, lib, ch):
    act = [norm(x) for x in TARGET_MAP[t]["actives"] if norm(x) in lib]
    act_fps = [GEN.GetFingerprint(lib[a]) for a in act]
    s = np.array([max(DataStructs.BulkTanimotoSimilarity(fp, act_fps)) for _, fp in ch])

    qs = np.percentile(s, np.linspace(0, 100, N_BINS + 1))
    qs[-1] = np.inf
    rng = np.random.default_rng(SEED)

    rows = []
    for b in range(N_BINS):
        lo, hi = qs[b], qs[b + 1]
        idx = np.where((s >= lo) & (s < hi))[0]
        if idx.size < N_DECOY:
            rows.append({"bin": b, "decoy_max_sim_range": [round(float(lo), 3),
                                                           round(float(min(hi, s.max())), 3)],
                         "n_available": int(idx.size), "status": "INSUFFICIENT_DECOYS"})
            continue
        pick = rng.choice(idx, N_DECOY, replace=False)
        mols = {f"POS_{a}": lib[a] for a in act}
        fp = {f"POS_{a}": act_fps[i] for i, a in enumerate(act)}
        scaf = {f"POS_{a}": murcko(lib[a]) for a in act}
        for j, p in enumerate(pick):
            k = f"DEC_{b}_{j}"
            fp[k] = ch[p][1]
            scaf[k] = f"DECOY::{ch[p][0]}"
        pool = sorted(fp)
        r = calibrate(pool, [f"POS_{a}" for a in act], fp, scaf, seed=SEED,
                      k_perm=2000, k_scaf=1000)
        ho = run_holdout(pool, [f"POS_{a}" for a in act], fp, scaf, seed=SEED)
        ceil = ho.get("holdout_ceiling")
        rows.append({
            "bin": b,
            "decoy_max_sim_range": [round(float(lo), 3),
                                    round(float(min(hi, s.max())), 3)],
            "decoy_max_sim_median": round(float(np.median(s[pick])), 3),
            "n_available": int(idx.size), "n_decoy": N_DECOY,
            "in_sample_hits10": r["observed_hits10"],
            "in_sample_scaffolds10": r["observed_scaffolds10"],
            "in_sample_ef5_div": r["observed_ef5_div"],
            "standard_ef5": r["standard_ef5"],
            "holdout_top10": ho["top10_hit_rate"],
            "holdout_top10_wilson95": wilson(int(round(ho["top10_hit_rate"] * ho["design"]["n_evaluations"])),
                                             ho["design"]["n_evaluations"]),
            "holdout_ceiling": ceil,
            "holdout_efficiency_vs_ceiling": (
                round(ho["top10_hit_rate"] / ceil, 3)
                if ceil and ho["holdout_top10"] is not None else None),
            "status": "OK",
        })

    ok = [r for r in rows if r["status"] == "OK"]
    tau_hits = kendall_tau([r["decoy_max_sim_median"] for r in ok],
                           [r["in_sample_hits10"] for r in ok])
    tau_ho = kendall_tau([r["decoy_max_sim_median"] for r in ok],
                         [r["holdout_top10"] for r in ok])
    effs = [r["holdout_efficiency_vs_ceiling"] for r in ok
            if r["holdout_efficiency_vs_ceiling"] is not None]
    if tau_hits is None:
        shape = "NOT_ASSESSABLE"
    elif tau_hits <= -0.6:
        shape = "MONOTONE_DECREASING_SUPPORTED"
    elif tau_hits >= 0.6:
        shape = "MONOTONE_INCREASING_UNEXPECTED"
    else:
        shape = "NON_MONOTONE_DECOY_SIMILARITY_NOT_SOLE_DRIVER"
    xs = [r["decoy_max_sim_median"] for r in ok]
    return {
        "target": t, "n_pos": len(act), "n_decoy_per_bin": N_DECOY,
        "n_candidate_decoys": len(ch),
        "bins": rows,
        "kendall_tau_sim_vs_in_sample_hits10": tau_hits,
        "kendall_tau_bootstrap": tau_bootstrap(xs, [r["in_sample_hits10"] for r in ok]),
        "kendall_tau_sim_vs_holdout": tau_ho,
        "holdout_efficiency_range": [round(min(effs), 3), round(max(effs), 3)] if effs else None,
        "shape_verdict": shape,
        "reading": {
            "MONOTONE_DECREASING_SUPPORTED":
                "富集数字随 decoy 与阳性的相似度单调下降 → 池构造是把富集数字定量的唯一变量，"
                "§4.s 从三个点升级为一条曲线。",
            "NON_MONOTONE_DECOY_SIMILARITY_NOT_SOLE_DRIVER":
                "非单调 → decoy 相似度不是唯一驱动因素，需引入骨架/物性匹配第二变量；"
                "此时不得声称『富集 = f(decoy 相似度)』。",
            "MONOTONE_INCREASING_UNEXPECTED":
                "方向与机制预期相反（相似 decoy 反而降低竞争）→ 必须先查数据构造再解释。",
        }.get(shape, "数据不足（某些分层 decoy 数量 <167）。"),
    }


def plot(out, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for t, v in out["targets"].items():
        ok = [b for b in v["bins"] if b.get("status") in ("OK", "LOW_N")]
        x = [b["decoy_max_sim_median"] for b in ok]
        axes[0].plot(x, [b["in_sample_hits10"] for b in ok], "o-", label=t)
        axes[1].plot(x, [b["holdout_top10"] for b in ok], "o-", label=t)
        # 低样本箱用空心点标出（n<40）：趋势可信，单点不稳
        low = [b for b in ok if b.get("status") == "LOW_N"]
        if low:
            axes[0].plot([b["decoy_max_sim_median"] for b in low],
                         [b["in_sample_hits10"] for b in low], "o", mfc="white", mec="k", ms=9)
            axes[1].plot([b["decoy_max_sim_median"] for b in low],
                         [b["holdout_top10"] for b in low], "o", mfc="white", mec="k", ms=9)
    axes[0].set(xlabel="decoy max Tanimoto to positives (bin median)",
                ylabel="in-sample hits@10 (count)", title="In-sample enrichment")
    axes[1].set(xlabel="decoy max Tanimoto to positives (bin median)",
                ylabel="holdout Top-10 hit rate", title="Holdout")
    axes[1].plot([], [], "k--", label="ceiling = min(1, 10/n_pos)")
    axes[1].plot([], [], "o", mfc="white", mec="k", label="bin with n<40 (LOW_N)")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return str(path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="EGFR,VEGFR2,CDK2")
    ap.add_argument("--binning", default="quantile", choices=["quantile", "absolute", "both"])
    ap.add_argument("--out", default=str(DATA / "decoy_similarity_gradient.json"))
    ap.add_argument("--png", default=str(DATA / "decoy_similarity_gradient.png"))
    a = ap.parse_args()

    lib = load_tcm()
    ch = chembl_pool()
    print(f"[chembl] 去重候选 decoy {len(ch)}")
    out = {
        "purpose": ("把『池构造决定富集』从三个离散池升级为一条连续曲线："
                    "固定阳性集与 decoy 数量，只按 decoy 与阳性的 max Tanimoto 分层。"),
        "design": {"n_bins": N_BINS, "n_decoy_per_bin": N_DECOY, "seed": SEED,
                   "bins": "max Tanimoto 的分位数十等分（全局分布，非每靶点）",
                   "preregistered_endpoints": {
                       "primary": "in-sample hits@10 随层中位相似度的单调性（Kendall τ）",
                       "secondary": "holdout Top-10 与 ceiling 归一化效率"},
                   "frozen_before_run": True},
        "scope": ("单一化学空间（ChEMBL 药化库）作 decoy 源；"
                  "TCM 库内负样本的骨架分布可能不同，故本曲线不外推到『任何 decoy 源』。"),
        "targets": {},
    }
    for t in [x.strip() for x in a.targets.split(",") if x.strip()]:
        key = t
        if a.binning == "absolute":
            out["targets"][key] = run_target_absolute(t, lib, ch)
            v = out["targets"][key]
            print(f"[{t}/absolute] τ(hits)={v['kendall_tau_sim_vs_in_sample_hits10']} "
                  f"→ {v['shape_verdict']} | efficiency {v['holdout_efficiency_range']}")
            for b in v["bins"]:
                if b["status"] in ("OK", "LOW_N"):
                    print(f"    s∈[{b['decoy_max_sim_range'][0]},{b['decoy_max_sim_range'][1]}) "
                          f"n={b['n_decoy_actual']}(TCM {b['n_from_tcm_library']}) "
                          f"hits@10={b['in_sample_hits10']}/10 holdout={b['holdout_top10']} "
                          f"eff={b['holdout_efficiency_vs_ceiling']}")
            continue
        out["targets"][key] = run_target(t, lib, ch)
        v = out["targets"][t]
        print(f"[{t}] τ(hits)={v['kendall_tau_sim_vs_in_sample_hits10']} "
              f"τ(holdout)={v['kendall_tau_sim_vs_holdout']} → {v['shape_verdict']} "
              f"| efficiency {v['holdout_efficiency_range']}")
        for b in v["bins"]:
            if b["status"] == "OK":
                print(f"    bin{b} s≈{b['decoy_max_sim_median']}: hits@10={b['in_sample_hits10']}/10 "
                      f"holdout={b['holdout_top10']} eff={b['holdout_efficiency_vs_ceiling']}")
    out["figure"] = plot(out, a.png)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[out] {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
