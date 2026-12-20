#!/usr/bin/env python
"""P90 双输入模型的**预注册**验证（评审 N1，v5.52）。

为什么必须预注册：v5.50 的 P90 诊断是在看见 0/5 失败之后才算的（n=5，ρ=−0.90）。
那只能当"下一步的设计依据"。要把它变成结论，必须**先冻结模型与靶点清单**，再跑。

两步执行，顺序由脚本强制（缺 prereg 就拒绝 run）：
  1) --preregister  写 `datasets/p90_prereg.json`：模型形式、训练集、验证靶点、通过标准、
                    时间戳、脚本 SHA-256。此文件一旦写出，run 阶段不得修改模型。
  2) --run          按 prereg 拟合、预测、实测、报误差。

预注册内容（冻结）：
  训练集：TCM 三靶点（EGFR/VEGFR2/CDK2）的绝对相似度分箱（每箱 167 decoy 或全体），
          每个箱给三个数：P90(decoy max-sim)、scaffold_match_fraction、efficiency。
  主模型（primary）：efficiency = a + b · P90        （一参数决定方向，最保守）
  次模型（secondary）：efficiency = a + b · P90 + c · scaf_match
  验证集：8 个**未参与任何调参**的 ChEMBL 靶点（pIC50 口径在 prereg 内冻结）。
  通过标准：主模型 ≥6/8 靶点的 |预测−实测| ≤ 0.20。

用法：
  python p90_prereg_validation.py --preregister
  python p90_prereg_validation.py --run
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
from null_calibration import murcko  # noqa: E402
from holdout_validation import run_holdout  # noqa: E402

RDLogger.DisableLog("rdApp.*")
DATA = Path("G:/Work Buddy/本地文件/2026-11-16-21-31-31/datasets")
LIB = Path("C:/casf_run/tcm_library/standardized/tcm_library_2d.sdf")
CHEMBL = Path("C:/casf_run/chembl_cache")
PREREG = DATA / "p90_prereg.json"
N_POS, N_DECOY, SEED = 25, 167, 2026
ACT_PIC50, DEC_PIC50 = 6.0, 5.0
TRAIN_TARGETS = ("EGFR", "VEGFR2", "CDK2")
VALID_TARGETS = ("CHEMBL1973", "CHEMBL220", "CHEMBL221", "CHEMBL230",
                 "CHEMBL235", "CHEMBL284", "CHEMBL4822", "CHEMBL3833502")
PASS_MIN = 6          # ≥6/8 落在 ±0.20
TOL = 0.20


def norm(s):
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", s.strip().lower())).strip("_")


def sha(p: Path):
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def tcm_points():
    """训练点：TCM 三靶点 × 绝对相似度分箱。

    三个特征必须来自**同一个池**（否则 bin 对不上）：`top10_slot_mechanism.json` 的
    absolute 方案与池构造完全一致（阳性 + 该箱库内 decoy），每箱同时给出
    P90、骨架匹配比例、holdout 效率——这正是模型需要的三列。
    """
    mech = json.loads((DATA / "top10_slot_mechanism.json").read_text(encoding="utf-8"))
    pts = []
    for t, v in mech["targets"].items():
        for b in v.get("rows", []):
            if b.get("holdout_efficiency") is None or b.get("decoy_sim_p90") is None:
                continue
            pts.append({"target": t, "bin": b["bin"], "p90": b["decoy_sim_p90"],
                        "scaf": b["scaffold_same_fraction"], "eff": b["holdout_efficiency"]})
    return pts


def fit(points, dual=False):
    rows = [p for p in points if p["eff"] is not None]
    if dual:
        rows = [p for p in rows if p["p90"] is not None and p["scaf"] is not None]
        X = np.array([[1.0, p["p90"], p["scaf"]] for p in rows])
    else:
        rows = [p for p in rows if p["p90"] is not None]
        X = np.array([[1.0, p["p90"]] for p in rows])
    y = np.array([p["eff"] for p in rows])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ beta
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {"beta": [round(float(b), 4) for b in beta], "n_train": len(rows),
            "r2_train": round(1 - ss_res / ss_tot, 3) if ss_tot else None}


def chembl_pool(cid):
    smi = {}
    for f in sorted(CHEMBL.glob("smiles_*.json")) + sorted(CHEMBL.glob("egfr_smiles_*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        for k, v in d.items():
            smi.setdefault(k, v)
    ics = sorted(CHEMBL.glob(f"{cid}*_ic50.json"))
    if not ics:
        return None
    ic = {}
    for f in ics:                      # 同靶点可能有多个分片，按 id 去重合并
        try:
            for k, v in json.loads(f.read_text(encoding="utf-8")).items():
                ic.setdefault(k, v)
        except Exception:
            continue
    act, dec = [], []
    for mid, vals in ic.items():
        if mid not in smi or not vals:
            continue
        try:
            v = min(float(x) for x in vals if float(x) > 0)
        except Exception:
            continue
        p = 9 - np.log10(v)
        m = Chem.MolFromSmiles(smi[mid])
        if m is None:
            continue
        if p >= ACT_PIC50:
            act.append(m)
        elif p <= DEC_PIC50:
            dec.append(m)
    if len(act) < N_POS or len(dec) < 140:
        return None
    return act, dec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preregister", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--out", default=str(DATA / "p90_validation.json"))
    a = ap.parse_args()

    if a.preregister:
        pts = tcm_points()
        if any(p["p90"] is None for p in pts):
            print("[ERROR] 训练点缺 P90：先跑 decoy_similarity_gradient.py --binning absolute")
            return 2
        cfg = {
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "purpose": ("把 v5.50 的事后 P90 诊断升级为可判定的验证："
                        "先冻结模型与靶点，再跑，避免 HARKing。"),
            "frozen": True,
            "train": {"targets": list(TRAIN_TARGETS), "n_points": len(pts),
                      "source": "decoy_similarity_gradient_absolute.json + top10_slot_mechanism.json"},
            "model": {
                "primary": "efficiency = a + b*P90",
                "secondary": "efficiency = a + b*P90 + c*scaffold_match_fraction",
                "fitting": "OLS on TCM bins; no regularization; no per-target intercept",
            },
            "validation": {
                "targets": list(VALID_TARGETS),
                "positives": f"pIC50 >= {ACT_PIC50}",
                "decoys": f"pIC50 <= {DEC_PIC50}, random {N_DECOY} (or all if fewer)",
                "n_pos_cap": N_POS, "seed": SEED,
                "note": "8 个靶点均未参与 v5.39–v5.51 的任何调参",
            },
            "pass_rule": {"min_within_tol": PASS_MIN, "tol": TOL,
                          "n_required": len(VALID_TARGETS),
                          "statement": f"主模型 ≥{PASS_MIN}/{len(VALID_TARGETS)} 靶点 |Δ| ≤ {TOL}"},
            "fallback_if_fail": ("撤回 §4.s.5 的 P90 假设，效率仅作池内描述统计；"
                                 "在论文中报告二次失败"),
            "script_sha256_16": sha(Path(__file__)),
            "train_points": pts,
        }
        PREREG.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[prereg] {PREREG}（{len(pts)} 个训练点，{len(VALID_TARGETS)} 个验证靶点）")
        return 0

    if not a.run:
        print("用法：--preregister 或 --run")
        return 2
    if not PREREG.exists():
        print(f"[ERROR] 缺预注册文件 {PREREG}；先 --preregister（顺序不可颠倒）")
        return 2
    reg = json.loads(PREREG.read_text(encoding="utf-8"))
    if sha(Path(__file__)) != reg["script_sha256_16"]:
        print("[WARN] 脚本在预注册之后被修改过——结论必须注明这一点")
    pts = reg["train_points"]
    m1 = fit(pts, dual=False)
    m2 = fit(pts, dual=True)

    lib = {}
    for m in Chem.SDMolSupplier(str(LIB), removeHs=True, sanitize=True):
        if m is not None and m.HasProp("_Name"):
            lib[norm(m.GetProp("_Name"))] = m
    _ = lib  # 训练点已离线算好；此处仅保持接口一致

    out = {"prereg": {"created_utc": reg["created_utc"], "pass_rule": reg["pass_rule"]},
           "models": {"primary": m1, "secondary": m2}, "targets": {}}

    for cid in reg["validation"]["targets"]:
        got = chembl_pool(cid)
        if got is None:
            out["targets"][cid] = {"status": "INELIGIBLE"}
            print(f"[{cid}] 不满足入池条件")
            continue
        act, dec = got
        rng = np.random.default_rng(SEED)
        pos_mols = [act[i] for i in rng.choice(len(act), min(N_POS, len(act)), replace=False)]
        dec_mols = [dec[i] for i in rng.choice(len(dec), min(N_DECOY, len(dec)), replace=False)]
        pos_scaf = {murcko(m) for m in pos_mols}
        fp = {f"POS_{i}": GEN.GetFingerprint(m) for i, m in enumerate(pos_mols)}
        scaf = {f"POS_{i}": murcko(m) for i, m in enumerate(pos_mols)}
        pos_fps = list(fp.values())
        sims = []
        for j, m in enumerate(dec_mols):
            k = f"DEC_{j}"
            fp[k] = GEN.GetFingerprint(m)
            scaf[k] = f"DECOY::{j}"
            sims.append(max(DataStructs.BulkTanimotoSimilarity(fp[k], pos_fps)))
        pool = sorted(fp)
        p90 = float(np.percentile(sims, 90))
        # 事后诊断（非预注册）：阳性集内聚力 = 阳性两两平均 Tanimoto
        coh = float(np.mean([DataStructs.TanimotoSimilarity(pos_fps[i], pos_fps[j])
                             for i in range(len(pos_fps)) for j in range(i + 1, len(pos_fps))])
                    ) if len(pos_fps) > 1 else None
        scaf_frac = float(np.mean([murcko(m) in pos_scaf for m in dec_mols]))
        ho = run_holdout(pool, [f"POS_{i}" for i in range(len(pos_mols))], fp, scaf,
                         seed=SEED, legacy=False)
        ceil = ho.get("holdout_ceiling")
        meas = (round(ho["top10_hit_rate"] / ceil, 3) if ceil and ho["top10_hit_rate"] is not None
                else None)
        p1 = max(0.0, float(m1["beta"][0] + m1["beta"][1] * p90))
        p2 = max(0.0, float(m2["beta"][0] + m2["beta"][1] * p90 + m2["beta"][2] * scaf_frac))
        err1 = round(abs(p1 - meas), 3) if meas is not None else None
        err2 = round(abs(p2 - meas), 3) if meas is not None else None
        out["targets"][cid] = {
            "status": "OK", "n_pos": len(pos_mols), "n_decoy": len(dec_mols),
            "p90": round(p90, 3), "scaffold_match_fraction": round(scaf_frac, 3),
            "positive_cohesion": round(coh, 3) if coh is not None else None,
            "predicted_primary": round(p1, 3), "predicted_secondary": round(p2, 3),
            "measured_efficiency": meas, "abs_err_primary": err1, "abs_err_secondary": err2,
            "within_0.20_primary": bool(err1 is not None and err1 <= TOL),
        }
        print(f"[{cid}] P90={p90:.3f} scaf={scaf_frac:.2f} → 预测 {p1:.2f} | 实测 {meas} | err {err1}")

    ok = [v for v in out["targets"].values() if v.get("status") == "OK"]
    n_pass = sum(1 for v in ok if v["within_0.20_primary"])
    out["summary"] = {"n_eligible": len(ok), "n_within_0.20": n_pass,
                      "pass_rule": reg["pass_rule"]["statement"],
                      "passed": n_pass >= PASS_MIN,
                      "median_abs_err_primary": (round(float(np.median(
                          [v["abs_err_primary"] for v in ok])), 3) if ok else None)}
    # 事后诊断（明确标注）：看哪个变量与实测效率相关，供下一轮预注册用
    from scipy.stats import spearmanr
    diag = {}
    for key in ("p90", "scaffold_match_fraction", "positive_cohesion"):
        xs = [v[key] for v in ok if v.get(key) is not None]
        ys = [v["measured_efficiency"] for v in ok if v.get(key) is not None]
        if len(xs) >= 5:
            r, pv = spearmanr(xs, ys)
            diag[key] = {"rho": round(float(r), 2), "p": round(float(pv), 3), "n": len(xs)}
    out["post_hoc_diagnosis"] = {
        "label": "POST HOC：非预注册，不得作为结论，只用于设计下一轮",
        "spearman_vs_measured": diag,
        "reading": ("若 positive_cohesion 的相关明显强于 P90，则下一轮的输入应是"
                    "『阳性集内聚力 + P90』，而不是 P90 单独；这解释了为什么 TCM 上拟合的"
                    "模型在 ChEMBL 上系统性偏高——TCM 阳性是同一化学型的黄酮，"
                    "ChEMBL 阳性跨系列，排序本身的难度不同。"),
    }
    out["verdict"] = ("P90_MODEL_VALIDATED：效率在给定 P90 下可预测（≥6/8 落在 ±0.20），"
                      "可升级为『带校准带的效率』"
                      if out["summary"]["passed"] else
                      "P90_MODEL_FAILED：二次失败 → 撤回 §4.s.5 的 P90 假设，"
                      "效率只作池内描述统计")
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[summary] {out['summary']}")
    print(f"[verdict] {out['verdict']}")
    print(f"[out] {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
