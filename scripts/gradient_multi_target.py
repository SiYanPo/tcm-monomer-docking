#!/usr/bin/env python
"""主梯度的跨化学空间扩展（Kimi 短板一，v5.54）。

问题：主梯度（§4.s.1）只有 3 个 TCM 靶点，且三者共享同一化学空间（天然产物黄酮）
与同一 decoy 来源。审稿人可直接说「这只证明了一个化学空间内的池构造敏感性」。

设计（跑前冻结，写入 `datasets/gradient_multi_prereg.json`）：
  · 阳性集：3 个 TCM 靶点（全部阳性，6–8 个）+ 3 个 ChEMBL 靶点（pIC50 ≥ 7.0，
    以 SEED=2026 随机取 **至多 8 个**）——把 n_pos 钉在 ≤ topn=10，使 ceiling=1，
    于是各靶点的 holdout 效率可直接比较（与主梯度同口径）。
  · decoy 来源：**固定不变**——全部缓存 ChEMBL 分子（去重）+ TCM 库非活性分子；
    只换阳性集，因此「池构造规则」在 6 个靶点上完全一致。
  · 排除：任何与阳性 canonical SMILES 相同的分子不得进入 decoy 候选（含自身）。
  · 分箱：与主梯度相同的 9 个绝对切点，每箱抽 167 个（不足则全用）。
  · 终点：Kendall τ（decoy 中位相似度 vs in-sample hits@10）、τ 的箱级 bootstrap CI、
    跨靶点 τ 的中位数与范围、以及「中位 τ 的靶点级 bootstrap CI 是否跨 0」。

为什么用同一 decoy 来源：若连 decoy 源一起换，就没法把差异归给「阳性化学空间」。
本设计里唯一变化的量是阳性集，这正是要检验的自变量。

用法：
  python gradient_multi_target.py                       # 6 靶点全跑
  python gradient_multi_target.py --targets AChE --quick # 单靶点冒烟
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ultimate_pipeline import GEN  # noqa: E402
from tcm_target_enrichment import TARGET_MAP  # noqa: E402
from null_calibration import _ranking, calibrate, murcko  # noqa: E402
from holdout_validation import run_holdout  # noqa: E402
from decoy_similarity_gradient import (ABSOLUTE_CUTS, kendall_tau,  # noqa: E402
                                       tau_bootstrap, wilson)

RDLogger.DisableLog("rdApp.*")
DATA = Path("G:/Work Buddy/本地文件/2026-11-16-21-31-31/datasets")
LIB = Path("C:/casf_run/tcm_library/standardized/tcm_library_2d.sdf")
CHEMBL = Path("C:/casf_run/chembl_cache")
PREREG = DATA / "gradient_multi_prereg.json"
N_DECOY, SEED, TOPN = 167, 2026, 10
POS_CAP = 8
ACT_PIC50 = 7.0

# 三个 ChEMBL 靶点：与黄酮空间距离远，且彼此机制不同（水解酶 / 肽酶 / 天冬氨酸蛋白酶）
CHEMBL_TARGETS = {
    "CHEMBL220": {"name": "AChE", "protein": "Acetylcholinesterase", "class": "hydrolase"},
    "CHEMBL284": {"name": "DPP4", "protein": "Dipeptidyl peptidase 4", "class": "peptidase"},
    "CHEMBL4822": {"name": "BACE1", "protein": "Beta-secretase 1", "class": "aspartic protease"},
}
TCM_TARGETS = ("EGFR", "VEGFR2", "CDK2")


def norm(s):
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", s.strip().lower())).strip("_")


def constitution_key(m):
    """同构键：InChIKey 第一段（忽略立体/盐/质子化）。

    为什么需要：ECFP4 不看立体化学，一个立体异构体或盐与本体的 Tanimoto 是 1.0，
    在参考集排序里等价于「自己与自己比」——这正是 v5.49 修过的自匹配伪影在池层面的
    变体。剔除同构体，但保留真正的同分异构类似物（它们是梯度要研究的东西）。
    """
    try:
        ik = Chem.MolToInchiKey(m)
        if ik:
            return ik.split("-")[0]
    except Exception:
        pass
    return Chem.MolToSmiles(m)


def sha16(p: Path):
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def load_tcm():
    lib = {}
    for m in Chem.SDMolSupplier(str(LIB), removeHs=True, sanitize=True):
        if m is not None and m.HasProp("_Name"):
            lib[norm(m.GetProp("_Name"))] = m
    return lib


def chembl_library():
    """全部缓存 ChEMBL 分子（按 canonical SMILES 去重），返回 [(cid, mol)]。"""
    smi = {}
    for f in sorted(CHEMBL.glob("smiles_*.json")) + sorted(CHEMBL.glob("egfr_smiles_*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        for k, v in d.items():
            smi.setdefault(k, v)
    seen, out = set(), []
    for cid, s in smi.items():
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        can = Chem.MolToSmiles(m)
        if can in seen:
            continue
        seen.add(can)
        out.append((cid, m))
    return out


def chembl_actives(cid, cap=POS_CAP):
    fs = sorted(CHEMBL.glob(f"{cid}*_ic50.json"))
    if not fs:
        return None, 0
    ic = {}
    for f in fs:
        try:
            for k, v in json.loads(f.read_text(encoding="utf-8")).items():
                ic.setdefault(k, v)
        except Exception:
            continue
    smi = {}
    for f in sorted(CHEMBL.glob("smiles_*.json")) + sorted(CHEMBL.glob("egfr_smiles_*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        for k, v in d.items():
            smi.setdefault(k, v)
    act = []
    for mid, vals in ic.items():
        if mid not in smi or not vals:
            continue
        try:
            v = min(float(x) for x in vals if float(x) > 0)
        except Exception:
            continue
        if 9 - np.log10(v) < ACT_PIC50:
            continue
        m = Chem.MolFromSmiles(smi[mid])
        if m is not None:
            act.append((mid, m))
    n_total = len(act)
    act.sort(key=lambda x: x[0])
    if len(act) > cap:
        rng = np.random.default_rng(SEED)
        idx = rng.choice(len(act), cap, replace=False)
        act = [act[i] for i in sorted(idx)]
    return act, n_total


def run_one(spec, lib, ch_lib, quick=False):
    """spec = {"label","kind","pos":[(id,mol)],"n_pos_total"}"""
    pos_mols = spec["pos"]
    act_fps = [GEN.GetFingerprint(m) for _, m in pos_mols]
    pos_keys = {constitution_key(m) for _, m in pos_mols}
    # decoy 候选：ChEMBL 库 + TCM 库非活性；剔除与阳性**同构**的分子（含立体异构体/盐）
    cand = []
    for cid, m in ch_lib:
        if constitution_key(m) in pos_keys:
            continue
        cand.append((cid, m))
    for name, m in lib.items():
        if constitution_key(m) in pos_keys:
            continue
        cand.append((f"TCM::{name}", m))
    cand_fp = [(c, GEN.GetFingerprint(m)) for c, m in cand]
    s = np.array([max(DataStructs.BulkTanimotoSimilarity(fp, act_fps)) for _, fp in cand_fp])

    rng = np.random.default_rng(SEED)
    rows = []
    for b in range(len(ABSOLUTE_CUTS) - 1):
        lo, hi = ABSOLUTE_CUTS[b], ABSOLUTE_CUTS[b + 1]
        idx = np.where((s >= lo) & (s < hi))[0]
        if idx.size == 0:
            rows.append({"bin": b, "range": [lo, hi], "n_available": 0,
                         "status": "EMPTY_BIN"})
            continue
        n_use = int(min(N_DECOY, idx.size))
        pick = rng.choice(idx, n_use, replace=False)
        fp = {f"POS_{i}": act_fps[i] for i in range(len(pos_mols))}
        scaf = {f"POS_{i}": murcko(pos_mols[i][1]) for i in range(len(pos_mols))}
        for j, p in enumerate(pick):
            k = f"DEC_{b}_{j}"
            fp[k] = cand_fp[p][1]
            scaf[k] = f"DECOY::{cand_fp[p][0]}"
        pool = sorted(fp)
        pos_keys = [f"POS_{i}" for i in range(len(pos_mols))]
        import os as _os
        if _os.environ.get("GMT_DEBUG"):
            print(f"    bin {b}: n={len(pool)}", flush=True)
        # in-sample hits@10 一律用与 null_calibration 完全相同的排序规则
        # （max Tanimoto 到**其它**阳性，排除自身），保证与主梯度同口径。
        rank, _ = _ranking(pool, pos_keys, fp)
        hits10_now = sum(1 for k in rank[:TOPN] if k in pos_keys)
        if quick or n_use < 40:
            # decoy 太少（<40）时：算 hits@10，但不跑零分布/holdout——池内非阳性
            # 不足以构造 K 个伪命中，且 holdout 命中率在该规模下无意义。
            r = {"observed_hits10": hits10_now, "observed_scaffolds10":
                 len({scaf[k] for k in rank[:TOPN]}), "observed_ef5_div": None,
                 "standard_ef5": None}
            ho = {"top10_hit_rate": None, "holdout_ceiling": None,
                  "design": {"n_evaluations": 0}}
        else:
            r = calibrate(pool, pos_keys, fp, scaf, seed=SEED, k_perm=1000, k_scaf=500)
            ho = run_holdout(pool, pos_keys, fp, scaf, seed=SEED, topn=TOPN)
            if r.get("observed_hits10") != hits10_now:
                print(f"    [WARN] bin {b}: calibrate hits10={r.get('observed_hits10')} "
                      f"≠ 直接排序 {hits10_now}", flush=True)
        ceil = ho.get("holdout_ceiling")
        hit = ho.get("top10_hit_rate")
        rows.append({
            "bin": b, "range": [lo, hi],
            "decoy_max_sim_median": round(float(np.median(s[pick])), 3),
            "decoy_sim_p90": round(float(np.percentile(s[pick], 90)), 3),
            "n_available": int(idx.size), "n_decoy_actual": n_use,
            "n_from_tcm_library": int(sum(1 for p in pick
                                          if str(cand_fp[p][0]).startswith("TCM::"))),
            "in_sample_hits10": r.get("observed_hits10"),
            "in_sample_scaffolds10": r.get("observed_scaffolds10"),
            "in_sample_ef5_div": r.get("observed_ef5_div"),
            "holdout_top10": hit,
            "holdout_ceiling": ceil,
            "holdout_efficiency_vs_ceiling": (
                round(hit / ceil, 3) if ceil and hit is not None else None),
            "n_evaluations": (ho.get("design") or {}).get("n_evaluations"),
            "status": "OK" if n_use >= 40 else "LOW_N",
        })
    ok = [r for r in rows if r["status"] in ("OK", "LOW_N")
          and r.get("in_sample_hits10") is not None]
    ok40 = [r for r in ok if r["status"] == "OK"]
    tau = kendall_tau([r["decoy_max_sim_median"] for r in ok],
                      [r["in_sample_hits10"] for r in ok])
    boot = tau_bootstrap([r["decoy_max_sim_median"] for r in ok],
                         [r["in_sample_hits10"] for r in ok]) if ok else None
    # 主口径：只用「装满的箱」（≥40 decoy）。decoy < 40 时 top-10 的槽位算术本身
    # 就主导命中数（例：4 个 decoy + 8 个阳性 = 12 分子，命中数被结构性地顶高），
    # 会把 τ 拉平。这条规则对 6 个靶点完全一致。
    tau_ok = (kendall_tau([r["decoy_max_sim_median"] for r in ok40],
                          [r["in_sample_hits10"] for r in ok40])
              if len(ok40) >= 3 else None)
    boot_ok = (tau_bootstrap([r["decoy_max_sim_median"] for r in ok40],
                             [r["in_sample_hits10"] for r in ok40])
               if len(ok40) >= 3 else None)
    effs = [r["holdout_efficiency_vs_ceiling"] for r in ok
            if r.get("holdout_efficiency_vs_ceiling") is not None]
    return {
        "label": spec["label"], "kind": spec["kind"],
        "protein": spec.get("protein"), "enzyme_class": spec.get("class"),
        "n_pos": len(pos_mols), "n_pos_total_at_threshold": spec.get("n_pos_total"),
        "n_pos_scaffolds": len({scaf for scaf in
                                [murcko(m) for _, m in pos_mols]}),
        "n_candidate_decoys": len(cand_fp),
        "n_candidate_from_tcm": sum(1 for c, _ in cand_fp if str(c).startswith("TCM::")),
        "n_bins_filled": len(ok),
        "kendall_tau_all_filled_bins": tau,
        "kendall_tau_all_filled_bins_bootstrap": boot,
        "kendall_tau_fully_populated_bins": tau_ok,
        "kendall_tau_fully_populated_bins_bootstrap": boot_ok,
        "n_bins_all": len(ok), "n_bins_fully_populated": len(ok40),
        "holdout_efficiency_range": [round(min(effs), 3), round(max(effs), 3)] if effs else None,
        "bins": rows,
    }


def aggregate(results):
    taus = [r["kendall_tau_fully_populated_bins"] for r in results
            if r.get("kendall_tau_fully_populated_bins") is not None]
    if not taus:
        return {"verdict": "NOT_ASSESSABLE"}
    taus_arr = np.array(taus, float)
    rng = np.random.default_rng(SEED)
    meds = [float(np.median(rng.choice(taus_arr, len(taus_arr), replace=True)))
            for _ in range(5000)]
    lo, hi = float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))
    n_neg = int((taus_arr < 0).sum())
    med = float(np.median(taus_arr))
    if hi < 0:
        verdict = "DIRECTION_CONSISTENT_ACROSS_TARGETS"
    elif lo <= 0 <= hi:
        verdict = "MEDIAN_NOT_DISTINGUISHABLE_FROM_ZERO"
    else:
        verdict = "DIRECTION_REVERSED"
    return {
        "n_targets": len(taus), "n_negative": n_neg,
        "statistic": "Kendall tau over fully populated bins (>=40 decoys each)",
        "tau_all_filled_bins_by_target": {
            r["label"]: r.get("kendall_tau_all_filled_bins") for r in results},
        "tau_median": round(med, 3), "tau_range": [round(float(taus_arr.min()), 3),
                                                   round(float(taus_arr.max()), 3)],
        "tau_median_bootstrap_ci95": [round(lo, 3), round(hi, 3)],
        "verdict": verdict,
        "statement": (f"{len(taus)} 个靶点中 {n_neg} 个 τ<0；中位 τ = {round(med, 3)}"
                      f"（靶点级 bootstrap 95% CI [{round(lo, 3)}, {round(hi, 3)}]）"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="", help="逗号分隔；默认 6 靶点全跑")
    ap.add_argument("--quick", action="store_true", help="只做分箱与计数，不跑置换")
    ap.add_argument("--out", default=str(DATA / "gradient_multi_target.json"))
    ap.add_argument("--preregister", action="store_true")
    a = ap.parse_args()

    want = [x.strip() for x in a.targets.split(",") if x.strip()]
    specs = []
    if a.preregister:
        cfg = {
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "purpose": ("把主梯度从 3 个 TCM 靶点扩展到 6 个跨化学空间靶点，"
                        "检验「池构造效应」是否 pool-general"),
            "frozen": True,
            "positives": {
                "tcm": list(TCM_TARGETS),
                "chembl": {k: {"name": v["name"], "threshold": f"pIC50 >= {ACT_PIC50}"}
                           for k, v in CHEMBL_TARGETS.items()},
                "cap": POS_CAP, "seed": SEED,
            },
            "decoys": ("FIXED source across all targets: all cached ChEMBL molecules (deduplicated) "
                       "+ TCM library non-actives; positives removed by canonical SMILES"),
            "bins": {"cut_points": ABSOLUTE_CUTS, "n_per_bin": N_DECOY, "seed": SEED},
            "endpoint": "Kendall tau(bin median decoy max-similarity, in-sample hits@10) over 9 bins",
            "pass_rule": ("6 靶点全部 τ<0（或至少 5/6）且中位 τ 的靶点级 bootstrap CI 不跨 0"),
            "fallback_if_fail": "把「方向一致」收窄为「k/6 靶点方向一致」，如实报告反向靶点",
            "script_sha256_16": sha16(Path(__file__)),
        }
        PREREG.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[prereg] {PREREG}")
        return 0

    lib = load_tcm()
    ch = chembl_library()
    print(f"[pool] ChEMBL 去重 {len(ch)} 个；TCM 库 {len(lib)} 个")

    for t in TCM_TARGETS:
        if want and t not in want:
            continue
        names = [norm(x) for x in TARGET_MAP[t]["actives"] if norm(x) in lib]
        specs.append({"label": t, "kind": "TCM_natural_product",
                      "protein": TARGET_MAP[t].get("protein", t),
                      "class": "TCM flavonoid set",
                      "pos": [(n, lib[n]) for n in names], "n_pos_total": len(names)})
    for cid, meta in CHEMBL_TARGETS.items():
        if want and meta["name"] not in want and cid not in want:
            continue
        act, n_total = chembl_actives(cid)
        if not act:
            print(f"[skip] {cid} 无可用阳性")
            continue
        specs.append({"label": meta["name"], "kind": f"ChEMBL:{cid}",
                      "protein": meta["protein"], "class": meta["class"],
                      "pos": act, "n_pos_total": n_total})

    results = []
    for sp in specs:
        print(f"[run] {sp['label']} ({sp['kind']}) n_pos={len(sp['pos'])}")
        results.append(run_one(sp, lib, ch, quick=a.quick))

    out = {
        "design": {
            "n_targets": len(results), "pos_cap": POS_CAP, "topn": TOPN,
            "cut_points": ABSOLUTE_CUTS, "n_decoy_per_bin": N_DECOY,
            "decoy_source": "fixed: cached ChEMBL (dedup) + TCM library non-actives",
            "positives_removed_from_decoys": ("constitution key (InChIKey block 1): removes identical "
                                              "constitution, stereoisomers and salt forms"),
            "tau_bin_count": 9,
            "note": ("本表 τ 是 9-bin 设计（τ₉），与 §4.s.3 跨打分器的 5-bin τ（τ₅）"
                     "不可互换，见 Methods 'Two gradient designs'"),
        },
        "targets": {r["label"]: r for r in results},
        "aggregate": aggregate(results),
        "prereg": json.loads(PREREG.read_text(encoding="utf-8")) if PREREG.exists() else None,
        "script_sha256_16": sha16(Path(__file__)),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    agg = out["aggregate"]
    print(f"[done] {agg.get('statement')}")
    print(f"[out] {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
