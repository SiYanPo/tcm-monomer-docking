#!/usr/bin/env python
"""cohesion + P90 双输入的**分阶段**预注册验证（v5.53）。

为什么分阶段：v5.52 的 P90 单输入在 8 个未见靶点上失败（3/8，中位误差 0.361），
事后发现唯一有希望的变量是**阳性集内聚力**（ρ=+0.89, n=8）。但那个相关是在同一批
8 靶点上算出来的——直接拿它做"前瞻性验证"等于自证。

因此本脚本把验证拆成两段，**先跑能跑的一段**：
  Stage 1（本脚本）：**留一靶点交叉验证（LOTO-CV）**，11–13 个池，先冻结模型与判据。
      它回答的是："双输入模型是否值得花钱做前瞻性验证？"
      ——**它不能**回答"效率是否可预测"，因为靶点集正是假设的来源（乐观偏倚已知）。
  Stage 2（未执行）：在 ≥8 个**从未使用**的靶点上做前瞻性验证。只有 Stage 2 通过，
      才允许把效率写成"带校准带的预测量"。Stage 1 通过不构成任何对外结论。

预注册（先写文件、后跑；脚本哈希与时间戳入档）：
  特征：cohesion = 阳性两两平均 ECFP4 Tanimoto；p90 = decoy 对阳性的 90 分位相似度
  模型：primary  = a + b·cohesion + c·p90
        comparator_cohesion = a + b·cohesion      （检验"P90 是否多余"）
        comparator_p90      = a + b·p90
  评估：LOTO-CV；误差 = |预测 − 实测效率|
  通过线（Stage 1，仅用于决定要不要做 Stage 2）：MAE ≤ 0.20 且 ≥60% 靶点 |Δ| ≤ 0.20

用法：
  python cohesion_p90_prereg.py --preregister
  python cohesion_p90_prereg.py --run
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
from p90_prereg_validation import chembl_pool, VALID_TARGETS  # noqa: E402

RDLogger.DisableLog("rdApp.*")
DATA = Path("G:/Work Buddy/本地文件/2026-11-16-21-31-31/datasets")
LIB = Path("C:/casf_run/tcm_library/standardized/tcm_library_2d.sdf")
DUDE = Path("C:/casf_run/dude")
PREREG = DATA / "cohesion_prereg.json"
N_POS, N_DECOY, SEED = 25, 167, 2026
TCM_TARGETS = ("EGFR", "VEGFR2", "CDK2")
DUDE_TARGETS = ("pparg", "dpp4")
TOL, MIN_FRAC = 0.20, 0.60


def sha(p: Path):
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def _features(pos_mols, dec_mols):
    """给定阳性与 decoy，返回 (cohesion, p90, efficiency)。"""
    pos_fps = [GEN.GetFingerprint(m) for m in pos_mols]
    pair = [DataStructs.TanimotoSimilarity(pos_fps[i], pos_fps[j])
            for i in range(len(pos_fps)) for j in range(i + 1, len(pos_fps))]
    coh = float(np.mean(pair)) if pair else None
    dec_fps = [GEN.GetFingerprint(m) for m in dec_mols]
    sims = [max(DataStructs.BulkTanimotoSimilarity(f, pos_fps)) for f in dec_fps]
    fp = {f"POS_{i}": pos_fps[i] for i in range(len(pos_fps))}
    scaf = {f"POS_{i}": murcko(pos_mols[i]) for i in range(len(pos_mols))}
    for j, f in enumerate(dec_fps):
        fp[f"DEC_{j}"] = f
        scaf[f"DEC_{j}"] = f"DECOY::{j}"
    pool = sorted(fp)
    ho = run_holdout(pool, [f"POS_{i}" for i in range(len(pos_fps))], fp, scaf,
                     seed=SEED, legacy=False)
    ceil = ho.get("holdout_ceiling")
    eff = (round(ho["top10_hit_rate"] / ceil, 3)
           if ceil and ho["top10_hit_rate"] is not None else None)
    return {"cohesion": round(coh, 3) if coh is not None else None,
            "p90": round(float(np.percentile(sims, 90)), 3),
            "efficiency": eff, "n_pos": len(pos_fps), "n_decoy": len(dec_fps)}


def tcm_point(t, lib):
    pos_keys = [re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", x.strip().lower())).strip("_")
                for x in TARGET_MAP[t]["actives"]]
    pos = [k for k in pos_keys if k in lib]
    dec = [k for k in sorted(lib) if k not in pos]
    return _features([lib[k] for k in pos], [lib[k] for k in dec])


def dude_point(t):
    act, dec = [], []
    for m in Chem.SDMolSupplier(str(DUDE / f"{t}_actives.sdf"), removeHs=True, sanitize=True):
        if m is not None:
            act.append(m)
    n = 0
    for m in Chem.ForwardSDMolSupplier(str(DUDE / f"{t}_decoys.sdf"), removeHs=True, sanitize=True):
        if m is not None:
            dec.append(m)
            n += 1
        if n >= 5000:
            break
    rng = np.random.default_rng(SEED)
    pos_mols = [act[i] for i in rng.choice(len(act), min(N_POS, len(act)), replace=False)]
    dec_mols = [dec[i] for i in rng.choice(len(dec), min(N_DECOY, len(dec)), replace=False)]
    return _features(pos_mols, dec_mols)


def fit(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def loto(points, cols):
    """留一靶点交叉验证：返回每个靶点的预测与误差。"""
    rows = []
    xs = np.array([[1.0] + [p[c] for c in cols] for p in points], float)
    y = np.array([p["efficiency"] for p in points], float)
    for i in range(len(points)):
        mask = np.arange(len(points)) != i
        beta = fit(xs[mask], y[mask])
        pred = float(xs[i] @ beta)
        rows.append({"target": points[i]["target"],
                     "cohesion": points[i]["cohesion"], "p90": points[i]["p90"],
                     "measured": points[i]["efficiency"], "predicted": round(pred, 3),
                     "abs_err": round(abs(pred - y[i]), 3)})
    errs = [r["abs_err"] for r in rows]
    frac = sum(1 for e in errs if e <= TOL) / len(errs)
    return {"rows": rows, "mae": round(float(np.mean(errs)), 3),
            "median_abs_err": round(float(np.median(errs)), 3),
            "frac_within_tol": round(frac, 3),
            "passed": bool(np.mean(errs) <= TOL and frac >= MIN_FRAC)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preregister", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--out", default=str(DATA / "cohesion_p90_validation.json"))
    a = ap.parse_args()

    if a.preregister:
        cfg = {
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "stage": 1,
            "stage1_scope": ("留一靶点交叉验证（LOTO-CV）。靶点集正是 cohesion 假设的来源，"
                             "因此本阶段存在已知的乐观偏倚，**不构成对外结论**；"
                             "它只决定是否值得做 Stage 2 的前瞻性验证。"),
            "stage2_scope": ("在 ≥8 个从未使用的靶点上前瞻性验证；Stage 2 通过前，"
                             "效率不得写成可预测量。"),
            "targets": {"tcm": list(TCM_TARGETS), "chembl": list(VALID_TARGETS),
                        "dude": list(DUDE_TARGETS)},
            "features": {"cohesion": "阳性两两平均 ECFP4 Tanimoto",
                         "p90": "decoy 对阳性的 90 分位最大相似度"},
            "models": {"primary": "a + b*cohesion + c*p90",
                       "comparator_cohesion": "a + b*cohesion",
                       "comparator_p90": "a + b*p90"},
            "evaluation": "LOTO-CV，误差 = |预测 − 实测效率|",
            "pass_rule": {"mae_le": TOL, "frac_within_tol_ge": MIN_FRAC,
                          "statement": f"Stage 1：MAE ≤ {TOL} 且 ≥{int(MIN_FRAC*100)}% 靶点 |Δ| ≤ {TOL}"},
            "interpretation_if_pass": ("仅说明『值得做 Stage 2』；不得写成效率可预测。"),
            "interpretation_if_fail": ("关闭该线：效率只能作池内描述统计，不再尝试预测。"),
            "script_sha256_16": sha(Path(__file__)),
        }
        PREREG.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[prereg] {PREREG}")
        return 0

    if not a.run:
        print("用法：--preregister 或 --run")
        return 2
    if not PREREG.exists():
        print(f"[ERROR] 缺预注册文件 {PREREG}；先 --preregister")
        return 2
    reg = json.loads(PREREG.read_text(encoding="utf-8"))
    if sha(Path(__file__)) != reg["script_sha256_16"]:
        print("[WARN] 脚本在预注册之后被修改——结论必须注明")

    lib = {}
    for m in Chem.SDMolSupplier(str(LIB), removeHs=True, sanitize=True):
        if m is not None and m.HasProp("_Name"):
            lib[re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", m.GetProp("_Name").strip().lower())).strip("_")] = m

    points = []
    for t in TCM_TARGETS:
        f = tcm_point(t, lib)
        f["target"] = f"TCM/{t}"
        if f["efficiency"] is not None:
            points.append(f)
            print(f"[TCM/{t}] cohesion={f['cohesion']} p90={f['p90']} eff={f['efficiency']}")
    for cid in VALID_TARGETS:
        got = chembl_pool(cid)
        if got is None:
            continue
        act, dec = got
        rng = np.random.default_rng(SEED)
        pos_mols = [act[i] for i in rng.choice(len(act), min(N_POS, len(act)), replace=False)]
        dec_mols = [dec[i] for i in rng.choice(len(dec), min(N_DECOY, len(dec)), replace=False)]
        f = _features(pos_mols, dec_mols)
        f["target"] = cid
        if f["efficiency"] is not None:
            points.append(f)
            print(f"[{cid}] cohesion={f['cohesion']} p90={f['p90']} eff={f['efficiency']}")
    for t in DUDE_TARGETS:
        f = dude_point(t)
        f["target"] = f"DUD-E/{t.upper()}"
        if f["efficiency"] is not None:
            points.append(f)
            print(f"[DUD-E/{t}] cohesion={f['cohesion']} p90={f['p90']} eff={f['efficiency']}")

    out = {"prereg": {"created_utc": reg["created_utc"], "pass_rule": reg["pass_rule"]},
           "n_points": len(points), "points": points, "models": {}}
    for name, cols in (("primary", ["cohesion", "p90"]),
                       ("comparator_cohesion", ["cohesion"]),
                       ("comparator_p90", ["p90"])):
        out["models"][name] = loto(points, cols)
        m = out["models"][name]
        print(f"\n[{name}] MAE={m['mae']} 中位={m['median_abs_err']} "
              f"±{TOL} 内={m['frac_within_tol']:.0%} → {'PASS' if m['passed'] else 'FAIL'}")
        for r in m["rows"]:
            print(f"    {r['target']:14s} 实测 {r['measured']:<6} 预测 {r['predicted']:<7} |Δ| {r['abs_err']}")

    p = out["models"]["primary"]["passed"]
    out["verdict"] = {
        "stage1_passed": p,
        "statement": ("Stage 1 通过：双输入在 LOTO-CV 上可行 → **值得**做 Stage 2 前瞻性验证；"
                      "但不得写成『效率可预测』（靶点集正是假设来源，存在乐观偏倚）。"
                      if p else
                      "Stage 1 未通过：连内部 CV 都不过 → 关闭该线，效率只作池内描述统计。"),
        "next": ("Stage 2：≥8 个从未使用的靶点，同一模型、同一判据，预先冻结后执行；"
                 "通过后才允许写『带校准带的效率』。" if p else "无（该线关闭）"),
    }
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[verdict] {out['verdict']['statement']}")
    print(f"[out] {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
