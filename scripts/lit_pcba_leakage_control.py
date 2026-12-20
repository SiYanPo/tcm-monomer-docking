#!/usr/bin/env python
"""LIT-PCBA 的泄漏控制敏感性（评审 T1.1，v5.51）。

背景：2025 年的审计（Huang, Knight & Naprienko, arXiv:2507.21404）指出 LIT-PCBA 存在
**2D 完全相同的配体跨划分、类似物广泛重叠、query 集多样性低**，并证明一个无参数的
memorization baseline 就能追平 SOTA。因此本 skill 不能再用 LIT-PCBA 支撑
「池构造效应在新基准上成立」——那会被审稿人判为「基于已污染基准的结论」。

但这个结果仍有一个**更窄且更强**的用途：如果在一个**已知被污染、且报告富集系统性偏高**的
基准上，池构造效应仍然存在，那么它是该效应的**下界**，而不是上界。
本脚本就做这件事——按审计给出的泄漏定义做**去泄漏**，再看排序是否还成立。

泄漏定义（照抄审计口径，不自定义）：
  L1 与任一阳性 2D 完全相同（canonical SMILES 或去立体 SMILES 相同）
  L2 与任一阳性 ECFP4 Tanimoto ≥ 0.6（类似物泄漏）
  L3 在 decoy 集内部 2D 重复
去泄漏池 = 剔除 L1∪L2 后的 decoy；L3 只影响"同一分子被数两次"，去重即可。

读法（写进产物）：
  · 去泄漏后 lowest ≥ released ≥ highest 仍成立 → 该效应不是泄漏的产物（可写"下界"）；
  · 去泄漏后 high-tail 池消失或反转 → 说明 high-tail 的效应主要来自类似物，
    必须收窄为"low-tail vs released 的差异稳健"。

用法：
  python lit_pcba_leakage_control.py --root C:/casf_run/lit_pcba/subset/LITPCBA_9t_subset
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
from lit_pcba_multi_pool import load_lit_mol2  # noqa: E402

RDLogger.DisableLog("rdApp.*")
DATA = Path("G:/Work Buddy/本地文件/2026-11-16-21-31-31/datasets")
N_POS, N_DECOY, SEED = 25, 167, 2026
LEAK_SIM = 0.6


def strip_stereo(m):
    try:
        return Chem.MolToSmiles(m, isomericSmiles=False)
    except Exception:
        return None


def evaluate(pos_mols, dec_mols, label):
    keys = [f"POS_{i}" for i in range(len(pos_mols))]
    fp = {k: GEN.GetFingerprint(m) for k, m in zip(keys, pos_mols)}
    scaf = {k: murcko(m) for k, m in zip(keys, pos_mols)}
    for j, m in enumerate(dec_mols):
        fp[f"DEC_{j}"] = GEN.GetFingerprint(m)
        scaf[f"DEC_{j}"] = f"DECOY::{j}"
    pool = sorted(fp)
    ho = run_holdout(pool, keys, fp, scaf, seed=SEED, legacy=False)
    ceil = ho.get("holdout_ceiling")
    return {"pool": label, "n_decoy": len(dec_mols),
            "holdout_top10": ho["top10_hit_rate"], "ceiling": ceil,
            "efficiency": (round(ho["top10_hit_rate"] / ceil, 3)
                           if ceil and ho["top10_hit_rate"] is not None else None),
            "non_dominant_top10": ho["by_scaffold"]["non_dominant"]["top10_hit_rate"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=str(DATA / "lit_pcba_leakage_control.json"))
    a = ap.parse_args()
    root = Path(a.root)

    out = {"purpose": ("把 LIT-PCBA 从『验证基准』降级为『已知污染基准的应激测试』："
                       "按审计口径去泄漏后，池构造排序是否仍成立。"),
           "leakage_definition": {
               "L1": "与任一阳性 2D 完全相同（canonical 或去立体 SMILES）",
               "L2": f"与任一阳性 ECFP4 Tanimoto ≥ {LEAK_SIM}",
               "L3": "decoy 集内部 2D 重复",
               "source": "Huang, Knight & Naprienko, arXiv:2507.21404"},
           "targets": {}}

    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        mol2 = d / "ligdecs.mol2"
        if not mol2.exists():
            continue
        act, dec = load_lit_mol2(mol2)
        if len(act) < 5 or len(dec) < N_DECOY:
            continue
        rng = np.random.default_rng(SEED)
        pos_idx = rng.choice(len(act), min(N_POS, len(act)), replace=False)
        pos_mols = [act[i][1] for i in pos_idx]
        pos_fps = [GEN.GetFingerprint(m) for m in pos_mols]
        pos_can = {Chem.MolToSmiles(m) for m in pos_mols}
        pos_flat = {strip_stereo(m) for m in pos_mols}

        # 去泄漏
        seen, clean, n_l1 = set(), [], 0
        n_l2 = 0
        for name, m in dec:
            can = Chem.MolToSmiles(m)
            flat = strip_stereo(m)
            if can in pos_can or flat in pos_flat:
                n_l1 += 1
                continue
            fp = GEN.GetFingerprint(m)
            if max(DataStructs.BulkTanimotoSimilarity(fp, pos_fps)) >= LEAK_SIM:
                n_l2 += 1
                continue
            if can in seen:            # L3
                continue
            seen.add(can)
            clean.append((name, m))

        dec_clean = [m for _, m in clean]
        if len(dec_clean) < 2 * N_DECOY:
            out["targets"][d.name] = {"status": "TOO_FEW_CLEAN_DECOYS",
                                      "n_actives": len(act), "n_decoys": len(dec),
                                      "n_clean": len(dec_clean)}
            print(f"[{d.name}] 去泄漏后仅 {len(dec_clean)} 个 decoy → 不足以成池")
            continue

        # 三种池（与 lit_pcba_multi_pool 同规则），在原始与去泄漏两套 decoy 上各跑一次
        def three_pools(cands):
            fps = [GEN.GetFingerprint(m) for _, m in cands]
            maxsim = np.array([max(DataStructs.BulkTanimotoSimilarity(f, pos_fps)) for f in fps])
            order = np.argsort(maxsim)
            r = np.random.default_rng(SEED)
            pick = r.choice(len(cands), N_DECOY, replace=False)
            return {"LIT_NATIVE": [cands[i][1] for i in pick],
                    "LIT_LOW_TAIL": [cands[i][1] for i in order[:N_DECOY]],
                    "LIT_HIGH_TAIL": [cands[i][1] for i in order[-N_DECOY:]]}, maxsim, order

        before, maxsim, order = three_pools(dec)
        after, maxsim_c, order_c = three_pools(clean)

        rows_b = [evaluate(pos_mols, before[k], k) for k in before]
        rows_a = [evaluate(pos_mols, after[k], k) for k in after]
        eff_b = {r["pool"]: r["efficiency"] for r in rows_b}
        eff_a = {r["pool"]: r["efficiency"] for r in rows_a}
        order_ok_b = (eff_b["LIT_LOW_TAIL"] or 0) >= (eff_b["LIT_NATIVE"] or 0) >= (eff_b["LIT_HIGH_TAIL"] or 0)
        order_ok_a = (eff_a["LIT_LOW_TAIL"] or 0) >= (eff_a["LIT_NATIVE"] or 0) >= (eff_a["LIT_HIGH_TAIL"] or 0)
        out["targets"][d.name] = {
            "status": "OK", "n_actives": len(act), "n_decoys": len(dec),
            "n_flag_L1_identical": n_l1, "n_flag_L2_analog": n_l2,
            "n_clean": len(dec_clean),
            "leak_fraction": round((n_l1 + n_l2) / len(dec), 3),
            "before": rows_b, "after": rows_a,
            "ordering_holds_before": bool(order_ok_b),
            "ordering_holds_after": bool(order_ok_a),
            "high_tail_sim_median_before": round(float(np.median(
                maxsim[order[-N_DECOY:]])), 3),
            "high_tail_sim_median_after": round(float(np.median(
                maxsim_c[order_c[-N_DECOY:]])), 3),
        }
        print(f"[{d.name}] 泄漏 decoy {n_l1}+{n_l2}/{len(dec)}（{out['targets'][d.name]['leak_fraction']:.1%}）"
              f" | 排序成立 before={order_ok_b} after={order_ok_a}"
              f" | 效率 before {eff_b} after {eff_a}")

    ok = [v for v in out["targets"].values() if v.get("status") == "OK"]
    n_after = sum(1 for v in ok if v["ordering_holds_after"])
    out["summary"] = {
        "n_targets": len(ok),
        "n_ordering_before": sum(1 for v in ok if v["ordering_holds_before"]),
        "n_ordering_after": n_after,
        "median_leak_fraction": (round(float(np.median([v["leak_fraction"] for v in ok])), 3)
                                 if ok else None),
    }
    out["verdict"] = (
        "ORDERING_SURVIVES_LEAKAGE_CONTROL：去泄漏后三种池的排序仍成立 → "
        "池构造效应可作为『污染基准也不能抹掉的下界』写进论文"
        if ok and n_after == len(ok) else
        "ORDERING_PARTIALLY_SURVIVES：去泄漏后排序只在部分靶点成立 → "
        "只能主张『low-tail vs released 的差异稳健』，high-tail 的效应须收窄")
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[summary] {out['summary']}")
    print(f"[verdict] {out['verdict']}")
    print(f"[out] {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
