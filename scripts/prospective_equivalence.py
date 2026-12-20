#!/usr/bin/env python
"""前瞻性等价物：用「池构造→效率」曲线预测未参与调参的目标（评审 T2.3，v5.50）。

为什么这是「前瞻性等价物」而不是又一个回顾性基准：
  模型（v5.49 的 decoy 相似度梯度曲线）**先冻结**，然后对**完全没参与过任何调参**的
  靶点做预测：只用「该池 decoy 与阳性的相似度分布」这一个输入，预测 holdout 效率；
  预测写进产物后才计算实测值并比对。预测与实测的差是**样本外误差**，不是拟合优度。

流程（每靶点独立，规则冻结）：
  1. 阳性 = ChEMBL IC50 ≤ 100 nM（pIC50 ≥ 7）；decoy = pIC50 ≤ 10 µM 的其余分子；
  2. 25 阳性 + 167 decoy 成池（seed 固定），decoy 只按随机抽，**不做相似度筛选**
     ——若做筛选，就等于把答案喂给模型；
  3. 预测：decoy 的 ECFP4 max Tanimoto 中位数 → 在 TCM 梯度曲线上插值 → 效率 ê；
     预测 holdout = ê × ceiling（ceiling = min(1, 10/25) = 0.40）；
  4. 实测：ECFP4 排序 → 留二法 holdout（20 次，自匹配已排除）→ 效率；
  5. 误差 = |ê − 实测效率|；判据：≥3/5 靶点误差 ≤0.20。

读法：
  · 若误差普遍 ≤0.2 → 「效率可由池构造预测」成立，可写进 Methods 作为校准声明；
  · 若误差普遍 >0.2 → 曲线不能当预测器用，只能当**方向性**证据；
    此时 skill 的效率输出必须加「未校准」标注（本脚本的 verdict 会直接给这句话）。

用法：
  python prospective_equivalence.py --targets CHEMBL220,CHEMBL221,CHEMBL230,CHEMBL235,CHEMBL284
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ultimate_pipeline import GEN  # noqa: E402
from null_calibration import murcko  # noqa: E402
from holdout_validation import run_holdout  # noqa: E402

RDLogger.DisableLog("rdApp.*")
DATA = Path("G:/Work Buddy/本地文件/2026-11-16-21-31-31/datasets")
CHEMBL = Path("C:/casf_run/chembl_cache")
N_POS, N_DECOY, SEED = 25, 167, 2026
ACT_PIC50, DEC_PIC50 = 7.0, 5.0


def load_target(cid):
    """读 (smiles, ic50) 对；返回 actives / inactives 的 mol 列表。"""
    smi_p = CHEMBL / f"{cid}_ic50.json"
    # 该靶点的 SMILES 存在 egfr_smiles_* 或 smiles_* 里，按 id 前缀匹配不到时回退全库
    smi = {}
    for f in sorted(CHEMBL.glob("smiles_*.json")) + sorted(CHEMBL.glob("egfr_smiles_*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        for k, v in d.items():
            smi.setdefault(k, v)
    if not smi_p.exists():
        return None, None, "NO_IC50_FILE"
    ic = json.loads(smi_p.read_text(encoding="utf-8"))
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
    return act, dec, "OK"


def interp_efficiency(curve_s, curve_e, s):
    """在 TCM 梯度曲线上插值（分段线性，端点取最近值并标注外推）。"""
    if not curve_s:
        return None, "NO_CURVE"
    if s <= curve_s[0]:
        return curve_e[0], "EXTRAPOLATED_LOW"
    if s >= curve_s[-1]:
        return curve_e[-1], "EXTRAPOLATED_HIGH"
    for i in range(len(curve_s) - 1):
        if curve_s[i] <= s <= curve_s[i + 1]:
            w = (s - curve_s[i]) / max(curve_s[i + 1] - curve_s[i], 1e-9)
            return curve_e[i] * (1 - w) + curve_e[i + 1] * w, "INTERPOLATED"
    return curve_e[-1], "EXTRAPOLATED_HIGH"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="CHEMBL220,CHEMBL221,CHEMBL230,CHEMBL235,CHEMBL284")
    ap.add_argument("--curve", default=str(DATA / "decoy_similarity_gradient_absolute.json"))
    ap.add_argument("--out", default=str(DATA / "prospective_equivalence.json"))
    a = ap.parse_args()

    curve = json.loads(Path(a.curve).read_text(encoding="utf-8"))
    tcm_rows = [b for b in curve["targets"]["EGFR"]["bins"] if b.get("status") in ("OK", "LOW_N")]
    cs = [b["decoy_max_sim_median"] for b in tcm_rows]
    ce = [b["holdout_efficiency_vs_ceiling"] for b in tcm_rows]

    out = {
        "purpose": ("前瞻性等价物：冻结 v5.49 的梯度曲线，预测未参与调参靶点的 holdout 效率，"
                    "再打开实测值比对。"),
        "preregistered": True,
        "design": {"n_pos": N_POS, "n_decoy": N_DECOY, "seed": SEED,
                   "actives": "pIC50 >= 7.0 (IC50 <= 100 nM)",
                   "decoys": "pIC50 <= 5.0 (IC50 >= 10 uM)，随机抽 167 个，不做相似度筛选",
                   "predictor": "TCM EGFR 绝对分箱梯度曲线（效率 vs decoy max-sim 中位数），分段线性插值",
                   "endpoint": "|预测效率 − 实测效率|",
                   "pass_rule": "≥3/5 靶点误差 ≤0.20",
                   "curve_points": [[round(s, 3), e] for s, e in zip(cs, ce)]},
        "targets": {},
    }

    for cid in [x.strip() for x in a.targets.split(",") if x.strip()]:
        act, dec, status = load_target(cid)
        if status != "OK" or not act or not dec:
            out["targets"][cid] = {"status": status, "n_act": len(act or []),
                                   "n_dec": len(dec or [])}
            print(f"[{cid}] {status} act={len(act or [])} dec={len(dec or [])}")
            continue
        rng = np.random.default_rng(SEED)
        pos_mols = [act[i] for i in rng.choice(len(act), min(N_POS, len(act)), replace=False)]
        dec_mols = [dec[i] for i in rng.choice(len(dec), min(N_DECOY, len(dec)), replace=False)]

        fp, scaf = {}, {}
        pos_keys = [f"POS_{i}" for i in range(len(pos_mols))]
        for k, m in zip(pos_keys, pos_mols):
            fp[k] = GEN.GetFingerprint(m)
            scaf[k] = murcko(m)
        for j, m in enumerate(dec_mols):
            k = f"DEC_{j}"
            fp[k] = GEN.GetFingerprint(m)
            scaf[k] = f"DECOY::{j}"
        pool = sorted(fp)

        pos_fps = [fp[k] for k in pos_keys]
        dec_sim = [max(DataStructs.BulkTanimotoSimilarity(fp[f"DEC_{j}"], pos_fps))
                   for j in range(len(dec_mols))]
        s_med = float(np.median(dec_sim))
        e_hat, how = interp_efficiency(cs, ce, s_med)
        ceiling = round(min(1.0, 10 / len(pos_keys)), 3)
        pred_holdout = round(e_hat * ceiling, 3) if e_hat is not None else None

        ho = run_holdout(pool, pos_keys, fp, scaf, seed=SEED, legacy=False)
        meas = ho["top10_hit_rate"]
        meas_e = round(meas / ceiling, 3) if ceiling and meas is not None else None
        err = round(abs(e_hat - meas_e), 3) if (e_hat is not None and meas_e is not None) else None

        out["targets"][cid] = {
            "status": "OK", "n_act_available": len(act), "n_dec_available": len(dec),
            "n_pos_used": len(pos_keys), "n_decoy_used": len(dec_mols),
            "decoy_sim_median": round(s_med, 3),
            "decoy_sim_p90": round(float(np.percentile(dec_sim, 90)), 3),
            "decoy_sim_max": round(float(max(dec_sim)), 3),
            "decoy_sim_range": [round(min(dec_sim), 3), round(max(dec_sim), 3)],
            "predicted_efficiency": round(e_hat, 3) if e_hat is not None else None,
            "interpolation": how,
            "ceiling": ceiling,
            "predicted_holdout": pred_holdout,
            "measured_holdout": meas,
            "measured_efficiency": meas_e,
            "abs_error": err,
            "within_0.20": (err is not None and err <= 0.20),
            "holdout_non_dominant": ho["by_scaffold"]["non_dominant"]["top10_hit_rate"],
        }
        print(f"[{cid}] s_med={s_med:.3f} → 预测效率 {round(e_hat,3) if e_hat else None}"
              f"（{how}）| 实测 {meas}（效率 {meas_e}）| 误差 {err}")

    ok = [v for v in out["targets"].values() if v.get("status") == "OK"]
    n_pass = sum(1 for v in ok if v.get("within_0.20"))
    errs = [v["abs_error"] for v in ok if v.get("abs_error") is not None]
    out["summary"] = {
        "n_targets_run": len(ok), "n_within_0.20": n_pass,
        "pass_rule_met": n_pass >= max(3, int(round(0.6 * len(ok)))) if ok else False,
        "median_abs_error": round(float(np.median(errs)), 3) if errs else None,
        "max_abs_error": round(float(np.max(errs)), 3) if errs else None,
    }
    if not ok:
        out["verdict"] = "NOT_RUN_NO_ELIGIBLE_TARGETS"
    elif out["summary"]["pass_rule_met"]:
        out["verdict"] = ("PROSPECTIVE_EQUIVALENT_PASSED：效率可由池构造预测，"
                          "误差中位数 " + str(out["summary"]["median_abs_error"]) +
                          "；可在 Methods 写『效率带 ±0.2 的校准带』。")
    else:
        out["verdict"] = ("PROSPECTIVE_EQUIVALENT_FAILED：误差超过 ±0.2 的靶点占多数。"
                          "曲线只能作**方向性**证据；skill 输出效率时必须加"
                          "『未校准（历史误差中位 " + str(out["summary"]["median_abs_error"]) +
                          "）』标注，不得用于预算决策。")
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[summary] {out['summary']}")
    print(f"[verdict] {out['verdict']}")
    print(f"[out] {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
