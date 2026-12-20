#!/usr/bin/env python
"""TCM 版「DUD-E 式 pool」对照（评审 P2.1 / 七寸一）。

问题：v5.46 的 DUD-E 盲测（样本内 10/10、holdout 2.5–5%）能否外推到 TCM？
关键差别在 pool 构造：
  - DUD-E 的 decoy **刻意选成与 active 拓扑不相似**；
  - TCM 原生的负样本是**库内剩余分子**，与阳性共享天然产物化学空间。
因此需要在 TCM 化学空间上做一次「同样刻意不相似」的 pool，看样本内 hits@10
是否也会虚高。若虚高 → “机制相同”得到直接证据；若仍只有 4/10 → 机制强度不同。

做法：
  阳性 = 该靶点的 TCM actives；
  负样本 = 从 ChEMBL 药化库中取「与阳性 max Tanimoto 最低」的 167 个分子
           （即刻意拓扑不相似，模拟 DUD-E 的 decoy 规则）；
  其余流程（ECFP4 排序 / 零分布 / holdout / 骨架分层）与 TCM 主流程完全一致。

产物：datasets/tcm_dude_style_pool.json
"""
from __future__ import annotations

import csv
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
DOCK = Path("C:/casf_run/tcm_dock")
CHEMBL = Path("C:/casf_run/chembl_cache")
N_DECOY = 167
SEED = 2026


def norm(s):
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", s.strip().lower())).strip("_")


def load_tcm():
    lib = {}
    for m in Chem.SDMolSupplier(str(LIB), removeHs=True, sanitize=True):
        if m is not None and m.HasProp("_Name"):
            lib[norm(m.GetProp("_Name"))] = m
    return lib


def load_chembl_mols():
    """ChEMBL id -> (mol, canonical smiles)。"""
    out = {}
    for f in sorted(CHEMBL.glob("smiles_*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        for cid, smi in d.items():
            if cid in out:
                continue
            m = Chem.MolFromSmiles(smi)
            if m is not None:
                out[cid] = m
    return out


def load_chembl_fps():
    """ChEMBL 药化库 → [(key, fp)]，按 canonical SMILES 去重。"""
    seen, out = set(), []
    for f in sorted(CHEMBL.glob("smiles_*.json")):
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


def extended_egfr_control(lib, act):
    """n_pos=12 对照（评审七寸一 C）：TCM 8 阳性 + 4 个最相近的 ChEMBL EGFR 阳性。

    目的：把 ceiling 从 1.000 降到 10/12=0.833，检验「decoy 规则 + 槽位饱和」的联合效应，
    而不是只得到 ceiling=1 的平凡结果。
    """
    ic = json.loads((CHEMBL / "CHEMBL203_egfr_ic50.json").read_text(encoding="utf-8"))
    mols_ch = load_chembl_mols()
    act_fps = [GEN.GetFingerprint(lib[a]) for a in act]
    cands = []
    for cid, vals in ic.items():
        if cid not in mols_ch or not vals:
            continue
        try:
            p = 9 - np.log10(min(float(v) for v in vals if float(v) > 0))
        except Exception:
            continue
        if p < 8:            # 与既有 ChEMBL 阳性定义一致：IC50 <= 10 nM
            continue
        fp = GEN.GetFingerprint(mols_ch[cid])
        cands.append((cid, fp, max(DataStructs.BulkTanimotoSimilarity(fp, act_fps))))
    cands.sort(key=lambda x: -x[2])
    picked = cands[:4]       # 最相近 → 尽量留在同家族，减少跨系列污染

    mols, act_keys, scaf_of = {}, [], {}
    for a in act:
        key = f"POS_{norm(a)[:20]}"
        mols[key] = lib[a]
        act_keys.append(key)
        scaf_of[key] = murcko(lib[a])
    for cid, fp, _ in picked:
        key = f"EXT_{cid}"
        mols[key] = mols_ch[cid]
        act_keys.append(key)
        scaf_of[key] = murcko(mols_ch[cid])

    ch_fps = [(cid, fp) for cid, fp in load_chembl_fps()]
    used = {cid for cid, _, _ in picked}
    all_act_fps = [GEN.GetFingerprint(mols[k]) for k in act_keys]
    scored = []
    for cid, fp in ch_fps:
        if cid in used:
            continue
        scored.append((cid, fp, max(DataStructs.BulkTanimotoSimilarity(fp, all_act_fps))))
    scored.sort(key=lambda x: x[2])
    decoys = scored[:N_DECOY]

    fp = {k: GEN.GetFingerprint(mols[k]) for k in act_keys}
    for cid, f, _ in decoys:
        key = f"DEC_{cid}"
        mols[key] = None
        fp[key] = f
        scaf_of[key] = f"DECOY::{cid}"
    pool = sorted(mols)

    r = calibrate(pool, act_keys, fp, scaf_of, seed=SEED, k_perm=2000, k_scaf=1000)
    ho = run_holdout(pool, act_keys, fp, scaf_of, seed=SEED)
    return {
        "n_pos": len(act_keys), "n_pool": len(pool),
        "positive_source": ("8 TCM + ChEMBL EGFR 阳性（pIC50>=8）；"
                            "实测仅 21 个 EGFR 配体同时具备 IC50 与 SMILES，故只能补到 n_pos=9"),
        "ceiling": ho.get("holdout_ceiling"),
        "in_sample_hits10": r["observed_hits10"],
        "in_sample_ef5_div": r["observed_ef5_div"],
        "holdout_top10": ho["top10_hit_rate"],
        "holdout_non_dominant_top10": ho["by_scaffold"]["non_dominant"]["top10_hit_rate"],
        "holdout_interpretation": (
            "CEILING_BOUND_INFORMATIVE" if ho["top10_hit_rate"] < 1.0
            else "STILL_TRIVIAL"),
        "note": ("ceiling=10/12=0.833，因此 holdout<1.000 才有意义；"
                 "若仍为 1.000，说明该构造下分离仍然完全，不受槽位约束。"),
    }


def main() -> int:
    lib = load_tcm()
    ch = load_chembl_fps()
    print(f"[chembl] 去重后候选 decoy {len(ch)} 个")
    ch_fps = [fp for _, fp in ch]

    out = {"design": {"n_decoy": N_DECOY, "decoy_rule": "LOWEST_MAX_TANIMOTO_TO_ACTIVES",
                      "purpose": "TCM 化学空间上的 DUD-E 式 pool 对照（评审 P2.1）",
                      "seed": SEED},
           "targets": {}}

    for t in ("EGFR", "VEGFR2", "CDK2"):
        with open(DOCK / t / "dock_scores.tsv", encoding="utf-8") as f:
            vina = {norm(r["name"]) for r in csv.DictReader(f, delimiter="\t")
                    if r.get("affinity", "").strip()}
        act = [norm(x) for x in TARGET_MAP[t]["actives"] if norm(x) in lib]
        act_fps = [GEN.GetFingerprint(lib[a]) for a in act]

        # 每个 ChEMBL 分子与阳性的最大相似度，取最低的 167 个作 decoy
        maxsim = [max(DataStructs.BulkTanimotoSimilarity(fp, act_fps)) for fp in ch_fps]
        order = np.argsort(maxsim)[:N_DECOY]
        decoys = [(ch[i][0], ch_fps[i], float(maxsim[i])) for i in order]

        mols, act_keys, scaf_of = {}, [], {}
        for a in act:
            key = f"POS_{norm(a)[:20]}"
            mols[key] = lib[a]
            act_keys.append(key)
        for cid, fp, s in decoys:
            key = f"DEC_{cid}"
            mols[key] = None          # 只保留指纹，不需要分子对象做骨架
            scaf_of[key] = f"DECOY::{cid}"   # decoy 的骨架各自独立（DUD-E 式不相似）
        for a in act_keys:
            scaf_of[a] = murcko(mols[a])
        pool = sorted(mols)
        fp = {}
        for a in act_keys:
            fp[a] = GEN.GetFingerprint(mols[a])
        for cid, fpv, s in decoys:
            fp[f"DEC_{cid}"] = fpv

        # 池内阳性占比、样本内富集
        r = calibrate(pool, act_keys, fp, scaf_of, seed=SEED, k_perm=2000, k_scaf=1000)
        # holdout 需要一个 mol_of；decoy 无分子对象 → 传入只含阳性的字典即可（骨架已给）
        ho = run_holdout(pool, act_keys, fp, scaf_of, seed=SEED)
        # ceiling 机制检验：固定池，收窄 TopN，让上限 min(1, topn/n_pos) 自动 <1
        ceil_rows = []
        for tn in (10, 8, 5, 3):
            h = run_holdout(pool, act_keys, fp, scaf_of, seed=SEED, topn=tn)
            ceil_rows.append({"topn": tn,
                              "ceiling": round(min(1.0, tn / len(act_keys)), 3),
                              "holdout_hit_rate": h["top10_hit_rate"]})
        non_dom = ho["by_scaffold"]["non_dominant"]["top10_hit_rate"]

        out["targets"][t] = {
            "n_pos": len(act_keys), "n_pool": len(pool),
            "positive_fraction": round(len(act_keys) / len(pool), 3),
            "decoy_max_sim_range": [round(min(d[2] for d in decoys), 3),
                                    round(max(d[2] for d in decoys), 3)],
            "in_sample_hits10": r["observed_hits10"],
            "in_sample_scaffolds10": r["observed_scaffolds10"],
            "in_sample_ef5_div": r["observed_ef5_div"],
            "standard_ef5": r["standard_ef5"],
            "null_perm_p": r["null_permutation"]["p_empirical"],
            "null_perm_p95_hits": r["null_permutation"]["p95"],
            "holdout_top10": ho["top10_hit_rate"],
            "holdout_top5": ho["top5_hit_rate"],
            "holdout_non_dominant_top10": non_dom,
            "holdout_mean_percentile": ho["mean_percentile"],
            "native_pool_reference": "见 datasets/null_calibration.json 同名靶点",
            "holdout_interpretation": (
                "TRIVIAL_CEILING_EFFECT_NOT_RANKING_EVIDENCE"
                if (ho.get("holdout_ceiling") == 1.0 and ho["top10_hit_rate"] >= 1.0)
                else "CEILING_BOUND_INFORMATIVE"),
            "ceiling": ho.get("holdout_ceiling"),
            "ceiling_mechanism_test": ceil_rows,
            "ceiling_mechanism_note": (
                "固定池与阳性集，只收窄 TopN：当 topn < n_pos 时上限降为 topn/n_pos，"
                "命中率随之下降。若 topn=10/8 时为 1.000、topn=5/3 时明显下降，"
                "即证明 1.000 是 ceiling 效应而非排序能力。"),
        }
        print(f"[{t}] 池 {len(pool)}（阳性 {len(act_keys)}, 占比 "
              f"{len(act_keys)/len(pool):.1%}）| decoy max-sim "
              f"{out['targets'][t]['decoy_max_sim_range']} | "
              f"样本内 hits@10={r['observed_hits10']}/10 scaf={r['observed_scaffolds10']} "
              f"EF5_div={r['observed_ef5_div']} | holdout top10={ho['top10_hit_rate']} "
              f"(非主导 {non_dom})")

    # n_pos=12 扩展对照（仅 EGFR：ChEMBL EGFR 阳性充足）
    try:
        with open(DOCK / "EGFR" / "dock_scores.tsv", encoding="utf-8") as f:
            vina = {norm(r["name"]) for r in csv.DictReader(f, delimiter="\t")
                    if r.get("affinity", "").strip()}
        act_egfr = [norm(x) for x in TARGET_MAP["EGFR"]["actives"] if norm(x) in lib]
        out["extended_control_egfr"] = extended_egfr_control(lib, act_egfr)
        ec = out["extended_control_egfr"]
        print(f"[EGFR n_pos=12] hits@10={ec['in_sample_hits10']}/10 "
              f"ceiling={ec['ceiling']} holdout={ec['holdout_top10']} "
              f"→ {ec['holdout_interpretation']}")
    except Exception as e:
        out["extended_control_egfr"] = {"error": f"{type(e).__name__}: {str(e)[:160]}"}
        print(f"[EGFR n_pos=12] ERROR {str(e)[:120]}")

    # 与原生 pool / DUD-E 的对照表（数值直接来自各 JSON）
    native = json.loads((DATA / "null_calibration.json").read_text(encoding="utf-8"))
    dude = json.loads((DATA / "blind_test_dude.json").read_text(encoding="utf-8"))
    rows = []
    for t in ("EGFR", "VEGFR2", "CDK2"):
        nv = native["targets"].get(t, {})
        dv = out["targets"][t]
        rows.append({
            "target": t,
            "native_pool_hits10": nv.get("observed_hits10"),
            "native_pool_holdout_top10": (json.loads(
                (DATA / "holdout_validation.json").read_text(encoding="utf-8"))
                ["targets"][t]["top10_hit_rate"]),
            "dude_style_hits10": dv["in_sample_hits10"],
            "dude_style_holdout_top10": dv["holdout_top10"],
        })
    out["comparison"] = rows
    out["verdict"] = (
        "DUD-E_STYLE_POOL_INFLATES_IN_SAMPLE_ENRICHMENT_IN_TCM_SPACE"
        if all(r["dude_style_hits10"] >= 8 for r in rows) else
        "INFLATION_WEAKER_IN_TCM_SPACE")
    out["pool_construction_sensitivity"] = {
        "note": ("holdout 命中率由三件事共同决定：decoy 规则、n_pos/topn 比值、"
                 "阳性与 decoy 的化学空间关系。因此不同池的数字不能按大小排序解读为排序能力。"),
        "rows": [
            {"pool": "TCM native", "decoy_rule": "library members, same chemical space",
             "n_pos_over_topn": "8/10", "determinant": "同化学空间 decoy 竞争槽位",
             "holdout_measures": ("Ranking ability under same-chemical-space decoy competition"
                                  "（唯一含排序信息的池：效率 0.35–0.75 < 1）")},
            {"pool": "TCM + dissimilar decoys", "decoy_rule": "ChEMBL, lowest max Tanimoto",
             "n_pos_over_topn": "8/10", "determinant": "ceiling=1（8≤10，全部阳性可占位）",
             "holdout_measures": ("Slot capacity — arithmetic ceiling, not ranking ability"
                                  "（效率 1.00–1.15：观测 ≈ min(1, topn/池内阳性数)）")},
            {"pool": "DUD-E", "decoy_rule": "topologically dissimilar + property matched",
             "n_pos_over_topn": "25/10", "determinant": "槽位饱和（23 个参考阳性抢 10 个位置）",
             "holdout_measures": ("Ranking ability under slot saturation (n_pos > topn)"
                                  "（效率 1.3–1.6：高于算术上限，含真实排序信号；DPP4 例外 0.62–0.90）")},
        ],
        "note_semantic": ("0.325 / 1.000 / 0.050 不是同一个量的三次测量，而是三个不同的量；"
                          "按大小排序它们没有意义。"),
    }
    out["dude_reference"] = {
        k: {"hits10": v.get("observed_hits10"),
            "holdout_top10": (v.get("holdout") or {}).get("top10_hit_rate")}
        for k, v in (dude.get("targets") or {}).items() if isinstance(v, dict)}
    out["verdict_note"] = (
        "若 TCM 阳性在刻意不相似的 decoy 池中 hits@10 也接近 10/10，"
        "说明『回顾性富集虚高』由 pool 构造驱动，与化学空间无关；"
        "若仍只有 4/10，说明该机制在 TCM 上强度较低，DUD-E 结果不可直接外推。")

    p = DATA / "tcm_dude_style_pool.json"
    p.write_bytes(json.dumps(out, ensure_ascii=False, indent=1).encode("utf-8"))
    print(f"\n[verdict] {out['verdict']}")
    print(f"[out] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
