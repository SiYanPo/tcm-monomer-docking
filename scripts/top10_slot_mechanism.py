#!/usr/bin/env python
"""Top-10 槽位的机制检验：谁在占据非阳性位置？（评审 T2.1，v5.51）

现象：hits@10 在 decoy 相似度 0.25–0.50 出现平台（5/10 不再下降），
而骨架/取代基分解显示平台段 decoy 与阳性骨架重叠 0.52–0.66、取代基 0.31–0.41。
但"重叠更高"还不是机制。机制要回答：**是谁占住了非阳性槽位，以及为什么它们挤不掉阳性。**

本脚本直接把 Top-10 的槽位拆开：
  · 每个 bin 单独成池（阳性 + 该 bin decoy），按 ECFP4 最大 Tanimoto 排序；
  · 取 Top-10，统计非阳性占用者的数量与身份：
      scaffold_same  = 其 Murcko 骨架与**任一阳性**相同
      scaffold_diff  = 骨架与所有阳性都不同
  · 报告 scaffold_same 占比随 decoy 相似度的变化。

预期（写进产物，避免事后编故事）：
  · 若 scaffold_same 占比随相似度上升、并在 hits@10 平台的同一区间**先升后平**，
    则"骨架互认是头部判别的主通道"得到机制级支持；
    可检验预测：不控骨架的 Top-5 采购，假阳性应主要是**骨架类似物**，而不是骨架无关分子。
  · 若 scaffold_same 始终很低，则平台另有原因（如骨架多样性本身不足），
    此时必须撤回"骨架互认"这一解释。

用法：
  python top10_slot_mechanism.py --targets EGFR,VEGFR2,CDK2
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
from null_calibration import murcko  # noqa: E402
from holdout_validation import run_holdout  # noqa: E402

RDLogger.DisableLog("rdApp.*")
DATA = Path("G:/Work Buddy/本地文件/2026-11-16-21-31-31/datasets")
LIB = Path("C:/casf_run/tcm_library/standardized/tcm_library_2d.sdf")
N_BINS, TOPN = 5, 10


def norm(s):
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", s.strip().lower())).strip("_")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="EGFR,VEGFR2,CDK2")
    ap.add_argument("--scheme", default="quantile", choices=["quantile", "absolute"],
                    help="分箱方案：quantile=5 等份；absolute=与梯度相同的绝对切点（9 箱）")
    ap.add_argument("--out", default=str(DATA / "top10_slot_mechanism.json"))
    a = ap.parse_args()

    lib = {}
    for m in Chem.SDMolSupplier(str(LIB), removeHs=True, sanitize=True):
        if m is not None and m.HasProp("_Name"):
            lib[norm(m.GetProp("_Name"))] = m

    out = {"purpose": ("Top-10 非阳性槽位的身份分解：骨架类似物 vs 骨架无关分子，"
                       "用来把『骨架互认』从重叠比例升级为机制陈述。"),
           "design": {"n_bins": N_BINS, "topn": TOPN,
                      "binning": "非阳性按 ECFP4 与阳性的 max Tanimoto 分位分箱",
                      "scaffold_rule": "Murcko 骨架与任一阳性完全相同 = scaffold_same"},
           "targets": {}}

    for t in [x.strip() for x in a.targets.split(",") if x.strip()]:
        pos = [norm(x) for x in TARGET_MAP[t]["actives"] if norm(x) in lib]
        pool_all = sorted(lib)
        decoys = [k for k in pool_all if k not in pos]
        fp = {k: GEN.GetFingerprint(lib[k]) for k in pool_all}
        scaf = {k: murcko(lib[k]) for k in pool_all}
        pos_scaf = {scaf[p] for p in pos}
        pos_fps = [fp[p] for p in pos]
        sim = {k: max(DataStructs.BulkTanimotoSimilarity(fp[k], pos_fps)) for k in decoys}
        order = sorted(decoys, key=lambda k: sim[k])
        if a.scheme == "absolute":
            from decoy_similarity_gradient import ABSOLUTE_CUTS
            bins = []
            for b in range(len(ABSOLUTE_CUTS) - 1):
                lo, hi = ABSOLUTE_CUTS[b], ABSOLUTE_CUTS[b + 1]
                grp = [k for k in order if lo <= sim[k] < hi]
                if grp:
                    bins.append(grp)
        else:
            bins = list(np.array_split(order, N_BINS))

        rows = []
        for b, members in enumerate(bins, 1):
            pool = sorted(pos + list(members))
            # 排除自匹配：阳性只与其它阳性比
            sc = {}
            for k in pool:
                refs = [p for p in pos if p != k]
                sc[k] = max([DataStructs.TanimotoSimilarity(fp[k], fp[p]) for p in refs] or [0.0])
            top = sorted(pool, key=lambda k: -sc[k])[:TOPN]
            nonpos = [k for k in top if k not in pos]
            same = [k for k in nonpos if scaf[k] in pos_scaf]
            # 与梯度同口径的标签：该箱 decoy 相似度的 P90 与 holdout 效率
            sims_bin = [sim[k] for k in members]
            ho = run_holdout(pool, pos, fp, scaf, seed=2026, legacy=False)
            ceil = ho.get("holdout_ceiling")
            eff = (round(ho["top10_hit_rate"] / ceil, 3)
                   if ceil and ho["top10_hit_rate"] is not None else None)
            rows.append({
                "bin": b, "n_decoy": len(members),
                "decoy_sim_median": round(float(np.median([sim[k] for k in members])), 3),
                "decoy_sim_p90": round(float(np.percentile(sims_bin, 90)), 3),
                "holdout_efficiency": eff,
                "hits10": sum(1 for k in top if k in pos),
                "nonpos_slots": len(nonpos),
                "scaffold_same_slots": len(same),
                "scaffold_same_fraction": (round(len(same) / len(nonpos), 3) if nonpos else None),
                "scaffold_same_names": [lib[k].GetProp("_Name") for k in same][:6],
            })
        fr = [r["scaffold_same_fraction"] for r in rows if r["scaffold_same_fraction"] is not None]
        peak = max(range(len(fr)), key=lambda i: fr[i]) if fr else None
        rising = bool(len(fr) >= 3 and fr[-1] >= fr[0] + 0.15)
        out["targets"][t] = {
            "n_pos": len(pos), "n_decoy": len(decoys), "rows": rows,
            "frac_same_first": fr[0] if fr else None,
            "frac_same_last": fr[-1] if fr else None,
            "peak_bin": (peak + 1) if peak is not None else None,
            "rises_with_similarity": rising,
            "mechanism_supported": bool(rising and (fr[-1] or 0) >= 0.3),
            "testable_prediction": (
                "不按骨架控制的 Top-5 采购中，假阳性应主要是**骨架类似物**"
                "（与已知阳性同 Murcko 骨架），而非骨架无关分子；"
                "因此『强制覆盖 ≥3 骨架』应显著降低假阳性率。"
                if rising else
                "平台段非阳性槽位并非骨架类似物主导 → 『骨架互认』解释不成立，须撤回。"),
        }
        print(f"[{t}] 骨架类似物占非阳性槽位：{fr} → 峰值 bin {out['targets'][t]['peak_bin']} "
              f"| 机制支持={out['targets'][t]['mechanism_supported']}")

    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[out] {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
