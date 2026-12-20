#!/usr/bin/env python
"""池诊断：一个富集数字在什么条件下可信（实战模块 M1，v5.52）。

定位：skill 从「买不买」改为「你看到的数字是否携带可迁移信息」。
本模块不预测命中率，只回答三件事：

  1. 这个池的 decoy 与阳性有多像（中位数 + **P90** + 最大值）；
  2. 槽位上限 ceiling 与归一化效率（观测/ceiling）；
  3. **校准状态**：效率在跨靶点上是否可预测——预注册验证的结论是**不可**
     （8 个未参与调参的靶点，3/8 落在 ±0.20，中位误差 0.361；P90 与实测效率
     的 Spearman ρ = −0.02）。因此任何效率输出都必须带这句标注。

同时给出一个**比效率更稳**的替代指标：阳性集内聚力（两两平均 Tanimoto）。
事后诊断显示它与实测效率的 ρ = +0.89（n=8）——它回答的是"这个靶点适不适合
基于相似度的排序"，而不是"能中几个"。前者可跨靶点比较，后者不可。

用法：
  python pool_diagnostic.py --library C:/casf_run/tcm_library/standardized/tcm_library_2d.sdf \
      --actives quercetin,luteolin,apigenin,kaempferol,genistein,emodin,resveratrol,egcg \
      --topn 10
  python pool_diagnostic.py --pool-json <已有的 pool 结果.json>   # 只做汇总诊断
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
from null_calibration import murcko  # noqa: E402
from holdout_validation import run_holdout  # noqa: E402

RDLogger.DisableLog("rdApp.*")
DATA = Path("G:/Work Buddy/本地文件/2026-11-16-21-31-31/datasets")

# 预注册验证（v5.52，8 靶点）的结论，硬编码进输出，防止有人把效率当预测用
CALIBRATION = {
    "status": "UNCALIBRATED",
    "evidence": "p90_validation.json：8 个未参与调参靶点，3/8 落在 ±0.20，中位误差 0.361",
    "median_abs_error": 0.361,
    "label": "未校准（中位误差 0.361）——不得用于预算决策或新靶点命中率预测",
}


def norm(s):
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", s.strip().lower())).strip("_")


def load_lib(path: Path):
    lib = {}
    if path.suffix.lower() in (".sdf", ".sd"):
        for m in Chem.SDMolSupplier(str(path), removeHs=True, sanitize=True):
            if m is not None and m.HasProp("_Name"):
                lib[norm(m.GetProp("_Name"))] = m
    else:
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            tok = line.split()
            m = Chem.MolFromSmiles(tok[0])
            if m is not None:
                lib[norm(tok[1] if len(tok) > 1 else f"mol{len(lib)}")] = m
    return lib


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", default="")
    ap.add_argument("--actives", default="", help="逗号分隔的阳性名（按库内命名归一化）")
    ap.add_argument("--topn", type=int, default=10)
    ap.add_argument("--out", default=str(DATA / "pool_diagnostic.json"))
    a = ap.parse_args()
    if not a.library or not a.actives:
        print("[ERROR] 需要 --library 与 --actives")
        return 2

    lib = load_lib(Path(a.library))
    pos = [norm(x) for x in a.actives.split(",") if norm(x) in lib]
    missing = [x for x in a.actives.split(",") if norm(x) not in lib]
    if len(pos) < 3:
        print(f"[ERROR] 命中的阳性只有 {len(pos)} 个（缺失：{missing[:5]}）")
        return 2

    pool = sorted(lib)
    decoys = [k for k in pool if k not in pos]
    fp = {k: GEN.GetFingerprint(lib[k]) for k in pool}
    scaf = {k: murcko(lib[k]) for k in pool}
    pos_fps = [fp[p] for p in pos]

    sims = np.array([max(DataStructs.BulkTanimotoSimilarity(fp[k], pos_fps)) for k in decoys])
    pair = [DataStructs.TanimotoSimilarity(pos_fps[i], pos_fps[j])
            for i in range(len(pos_fps)) for j in range(i + 1, len(pos_fps))]
    cohesion = float(np.mean(pair)) if pair else None
    pos_scaf = {scaf[p] for p in pos}
    scaf_frac = float(np.mean([scaf[k] in pos_scaf for k in decoys]))

    ho = run_holdout(pool, pos, fp, scaf, seed=2026, legacy=False)
    ceil = ho.get("holdout_ceiling")
    eff = (round(ho["top10_hit_rate"] / ceil, 3)
           if ceil and ho["top10_hit_rate"] is not None else None)

    # 判读
    warnings = [CALIBRATION["label"]]
    if cohesion is not None and cohesion < 0.15:
        warnings.append("阳性集内聚力 <0.15（跨系列）→ 基于相似度的排序预期很弱，"
                        "效率会接近 0；这不是池构造的问题，是靶点本身不适合 2D 相似度排序")
    if len(pos) <= a.topn:
        warnings.append(
            f"n_pos={len(pos)} ≤ topn={a.topn} → ceiling=1（上限不构成约束）；"
            "若 decoy 又都在远处（P90<0.2），命中率会被算术顶到 1.000，"
            "此时该数字不含排序信息——这正是 v5.49 那次误判的形状")
    if float(np.percentile(sims, 90)) >= 0.5:
        warnings.append("decoy P90 ≥0.5 → decoy 中有近邻类似物，Top-N 会被骨架类似物占据"
                        "（机制见 top10_slot_mechanism.json）")

    out = {
        "pool": {"n_pos": len(pos), "n_pool": len(pool), "n_decoy": len(decoys),
                 "missing_actives": missing},
        "decoy_similarity": {"median": round(float(np.median(sims)), 3),
                             "p90": round(float(np.percentile(sims, 90)), 3),
                             "max": round(float(sims.max()), 3),
                             "min": round(float(sims.min()), 3)},
        "ceiling": ceil,
        "efficiency": eff,
        "holdout_top10": ho["top10_hit_rate"],
        "holdout_partition_range": ho.get("top10_block_range"),
        "positive_cohesion": round(cohesion, 3) if cohesion is not None else None,
        "decoy_scaffold_match_fraction": round(scaf_frac, 3),
        "calibration": CALIBRATION,
        "warnings": warnings,
        "what_this_can_and_cannot_say": {
            "can": ["这个池的富集数字在哪个槽位上限下产生（ceiling）",
                    "decoy 上尾是否足以让 Top-N 被类似物占据",
                    "阳性集是否具备可排序的结构基础（cohesion）"],
            "cannot": ["预测新靶点的命中数（未校准）",
                       "跨池比较原始 holdout（必须换算成效率）",
                       "替代湿实验（效率不是命中率）"],
        },
        "reading_rule": ("若 cohesion ≥0.22 且 efficiency ≥0.5 → 该靶点具备相对排序基础，"
                         "可买探针；若 cohesion <0.15 → 换 3D/形状方法或不买；"
                         "其余情况只报池诊断，不给购买建议。"),
    }
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"池 {len(pool)}（阳性 {len(pos)}，decoy {len(decoys)}）| "
          f"decoy 相似度 中位 {out['decoy_similarity']['median']} P90 {out['decoy_similarity']['p90']} | "
          f"cohesion {out['positive_cohesion']} | ceiling {ceil} | 效率 {eff}")
    for w in warnings:
        print(f"  ⚠ {w}")
    print(f"[out] {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
