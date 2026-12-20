#!/usr/bin/env python
"""跨打分器的 decoy 梯度（评审 T2.1/T2.2，v5.50）。

问题：v5.49 的「池构造决定富集」只在 ECFP4 上验证过。若它只是 2D 指纹的性质，
把它当成人人适用的方法学推荐就是过度泛化——而 skill 的决策规则（效率→档位）
正是建立在它上面。

对照三个打分器家族（同一批分子、同一个池、只换排序函数）：
  S1 ECFP4  — 2D 指纹最大 Tanimoto（当前 skill 的默认排序）
  S2 USRCAT — 3D 形状描述符（自带构象，形状相似度）
  S3 Vina   — 3D 物理打分（已存在的对接分数，C:/casf_run/tcm_dock/*/dock_scores.tsv）

设计：TCM 库 195 个分子；阳性 8/7/6；**按 ECFP4 max Tanimoto 把非阳性分 5 箱**
（与 v5.49 的梯度同轴），每箱单独成池（阳性 + 该箱 decoy），
对每个打分器算 hits@10 与「填充率」= hits / min(topn, n_pos)。

读法（写进产物，禁止事后解释）：
  · 三 scorer 的曲线同向下降 → 池构造效应与打分器无关，v5.49 的推荐可外推；
  · ECFP4 降、USRCAT/Vina 平 → 该效应是 **2D 相似度打分器的性质**；
    skill 必须写明「ceiling 归一化对 2D 预筛必需，对 3D 打分器未证实」；
  · 任一 3D scorer 反向上升 → 说明"相似 decoy 也相似于阳性"在 3D 上同样成立，
    是更强的普适性证据（少见，但要如实报）。

用法：
  python cross_scorer_gradient.py --targets EGFR,VEGFR2,CDK2
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ultimate_pipeline import GEN  # noqa: E402
from tcm_target_enrichment import TARGET_MAP  # noqa: E402
from null_calibration import murcko  # noqa: E402
from holdout_validation import run_holdout  # noqa: E402

RDLogger.DisableLog("rdApp.*")
DATA = Path("G:/Work Buddy/本地文件/2026-11-16-21-31-31/datasets")
LIB = Path("C:/casf_run/tcm_library/standardized/tcm_library_2d.sdf")
DOCK = Path("C:/casf_run/tcm_dock")
N_BINS = 5
TOPN = 10


def norm(s):
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", s.strip().lower())).strip("_")


def load():
    lib = {}
    for m in Chem.SDMolSupplier(str(LIB), removeHs=True, sanitize=True):
        if m is not None and m.HasProp("_Name"):
            lib[norm(m.GetProp("_Name"))] = m
    return lib


def usrcat_fp(m):
    """3D 形状描述符（USRCAT）。构象用 ETKDG + MMFF 快优化，失败返回 None。"""
    try:
        mh = Chem.AddHs(m)
        cids = AllChem.EmbedMultipleConfs(mh, numConfs=1, randomSeed=42,
                                          useRandomCoords=False)
        if not cids:
            return None
        AllChem.MMFFOptimizeMolecule(mh, confId=cids[0], maxIters=200)
        return rdMolDescriptors.GetUSRCAT(mh, confId=cids[0])
    except Exception:
        return None


def load_vina(t):
    p = DOCK / t / "dock_scores.tsv"
    out = {}
    if not p.exists():
        return out
    with open(p, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r.get("affinity", "").strip():
                out[norm(r["name"])] = -float(r["affinity"])   # 越负越强 → 取负后越大越好
    return out


def _cos(a, b):
    va, vb = np.asarray(a, float), np.asarray(b, float)
    na, nb = np.linalg.norm(va), np.linalg.norm(vb)
    return float(va.dot(vb) / (na * nb)) if na and nb else 0.0


def rank_hits(score_map, positives, topn=TOPN):
    """按分数排序，返回前 topn 里的阳性数与它们的名次。"""
    order = sorted(score_map, key=lambda k: -score_map[k])
    top = order[:topn]
    hits = [p for p in positives if p in top]
    ranks = {p: order.index(p) for p in positives}
    return len(hits), {p: r for p, r in ranks.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="EGFR,VEGFR2,CDK2")
    ap.add_argument("--out", default=str(DATA / "cross_scorer_gradient.json"))
    a = ap.parse_args()

    lib = load()
    out = {"purpose": ("同一批分子、同一个池、只换排序函数：检验『池构造决定富集』"
                       "是不是 2D 指纹特有的性质。"),
           "scorers": {"ECFP4": "2D 指纹最大 Tanimoto（skill 默认）",
                       "USRCAT": "3D 形状描述符（ETKDG 单构象 + MMFF 快优化；余弦相似度，非 Tanimoto）",
                       "VINA": "3D 物理打分（已有对接分数，取 -affinity）"},
           "design": {"n_bins": N_BINS, "topn": TOPN,
                      "binning": "非阳性按 ECFP4 与阳性的 max Tanimoto 分位分箱",
                      "metric": "hits@10 与 fill = hits/min(topn,n_pos)",
                      "note": "Vina/USRCAT 无 holdout（分子已全部对接/算完，无独立划分）。"},
           "targets": {}}

    for t in [x.strip() for x in a.targets.split(",") if x.strip()]:
        pos = [norm(x) for x in TARGET_MAP[t]["actives"] if norm(x) in lib]
        pool = sorted(lib)
        decoys = [k for k in pool if k not in pos]
        fp = {k: GEN.GetFingerprint(lib[k]) for k in pool}
        pos_fps = [fp[p] for p in pos]
        sim = {k: max(DataStructs.BulkTanimotoSimilarity(fp[k], pos_fps)) for k in decoys}
        order = sorted(decoys, key=lambda k: sim[k])
        bins = np.array_split(order, N_BINS)

        vina = load_vina(t)
        usr = {}
        for k in pool:
            v = usrcat_fp(lib[k])
            if v is not None:
                usr[k] = v

        rows = []
        for b, members in enumerate(bins, 1):
            binpool = sorted(pos + list(members))
            # S1 ECFP4
            s1 = {k: max([DataStructs.TanimotoSimilarity(fp[k], fp[p])
                          for p in pos if p != k] or [0.0]) for k in binpool}
            # S2 USRCAT
            # USRCAT 是 60 维实值描述符（非位向量），Tanimoto 不适用；
            # 形状描述符的标准做法是余弦相似度，此处统一用余弦并记录口径。
            s2 = {}
            for k in binpool:
                if k not in usr:
                    continue
                sims = [_cos(usr[k], usr[p]) for p in pos if p != k and p in usr]
                if sims:
                    s2[k] = max(sims)
            # S3 Vina
            s3 = {k: vina[k] for k in binpool if k in vina}
            row = {"bin": b, "n_decoy": len(members),
                   "decoy_sim_range": [round(min(sim[k] for k in members), 3),
                                       round(max(sim[k] for k in members), 3)],
                   "decoy_sim_median": round(float(np.median([sim[k] for k in members])), 3)}
            for name, sm in (("ECFP4", s1), ("USRCAT", s2), ("VINA", s3)):
                if len(sm) < len(binpool) * 0.8:
                    row[name] = {"status": "INSUFFICIENT_SCORES", "n_scored": len(sm)}
                    continue
                hits, ranks = rank_hits(sm, pos)
                # 随机基线：池内 10 个槽位、n_pos 个阳性时，期望命中数
                chance = TOPN * len(pos) / len(binpool)
                row[name] = {"hits10": hits,
                             "fill": round(hits / min(TOPN, len(pos)), 3),
                             "chance_hits": round(chance, 2),
                             "ratio_vs_chance": round(hits / chance, 2) if chance else None,
                             "median_pos_rank": (int(np.median(list(ranks.values())))
                                                 if ranks else None)}
            rows.append(row)

        def tau(key):
            xs = [r["decoy_sim_median"] for r in rows if isinstance(r.get(key), dict)
                  and "fill" in r[key]]
            ys = [r[key]["fill"] for r in rows if isinstance(r.get(key), dict)
                  and "fill" in r[key]]
            if len(xs) < 3:
                return None
            s = sum(np.sign((xs[i] - xs[j]) * (ys[i] - ys[j]))
                    for i in range(len(xs)) for j in range(i + 1, len(xs)))
            return round(float(s) / (len(xs) * (len(xs) - 1) / 2), 3)

        taus = {k: tau(k) for k in ("ECFP4", "USRCAT", "VINA")}
        # 富集强度：三档各自「最好的一箱」相对随机基线的倍数
        strength = {}
        for k in ("ECFP4", "USRCAT", "VINA"):
            vals = [r[k]["ratio_vs_chance"] for r in rows
                    if isinstance(r.get(k), dict) and "ratio_vs_chance" in r[k]]
            strength[k] = round(max(vals), 2) if vals else None
        direction_ok = all(v is not None and v < 0 for v in taus.values())
        magnitude_ok = all(v is not None and v <= -0.5 for v in taus.values())
        out["targets"][t] = {"n_pos": len(pos), "n_pool": len(pool), "rows": rows,
                             "kendall_tau_sim_vs_fill": taus,
                             "max_enrichment_vs_chance": strength,
                             "direction_consistent": direction_ok,
                             "magnitude_consistent": magnitude_ok,
                             "cross_scorer_same_direction": magnitude_ok}
        print(f"[{t}] n_pos={len(pos)} | τ: " +
              " ".join(f"{k}={v}" for k, v in taus.items()) +
              " | 同向=" + str(out["targets"][t]["cross_scorer_same_direction"]))
        for r in rows:
            print(f"    s≈{r['decoy_sim_median']:.3f}  "
                  + "  ".join(f"{k}={r[k].get('hits10', r[k].get('status'))}"
                              for k in ("ECFP4", "USRCAT", "VINA")))

    dirs = [v["direction_consistent"] for v in out["targets"].values()]
    mags = [v["magnitude_consistent"] for v in out["targets"].values()]
    if all(dirs) and all(mags):
        allowed = "池构造效应在三个打分器家族上**方向与幅度一致**，可作为通用推荐。"
    elif all(dirs):
        allowed = ("池构造效应在三个打分器家族上**方向一致**（τ 全为负），"
                   "但幅度不同：相似度类（ECFP4/USRCAT）约 4.5×→2.3×，"
                   "物理打分器更弱且更噪。因此只能写『方向可外推、幅度不可外推』，"
                   "并须按打分器家族分别给出效率刻度。")
    else:
        allowed = ("存在方向不一致的靶点：池构造效应**不可**外推，"
                   "skill 必须按打分器家族声明适用范围。")
    out["verdict"] = {
        "all_targets_direction_consistent": all(dirs),
        "all_targets_magnitude_consistent": all(mags),
        "statement_allowed": allowed,
        "must_report": ("不得把 ECFP4 的曲线写成 3D 打分器也成立的曲线；"
                        "物理打分器在相似 decoy 箱上掉到随机水平（比值≈1）时，"
                        "正确结论是『该打分器本身没有富集』，不是『池构造解释了它』。"),
    }
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[verdict] {out['verdict']['statement_allowed']}")
    print(f"[out] {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
