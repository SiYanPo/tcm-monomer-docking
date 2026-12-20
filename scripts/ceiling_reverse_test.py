#!/usr/bin/env python
"""Ceiling 机制检验的**反向**版本（评审七寸一 / R1）。

v5.48 的 ceiling 机制检验是单向的：固定阳性集、只收窄 TopN。它能说明「TopN 变小时
命中率跟着掉」，但**不能**区分下面两种解释：

  H1  ceiling 效应：槽位不够，即使排序完美也装不下全部阳性；
  H2  头部排序不稳定：ECFP4 在 Top5 附近的排序质量本身就差，与 ceiling 无关。

区分办法是反过来做：**固定 TopN，收窄 n_pos**。若 k ≤ TopN 时 holdout 回到 1.000，
说明槽位足够时排序是完好的，Top5 的 0.000 只能由 ceiling 解释（H1）；若仍显著低于
ceiling，则 H2 是不可忽略的替代解释，§4.u 的强因果陈述必须收窄。

本脚本实现两种互补设计——它们回答的是两个不同问题，缺一不可：

  设计 A `pool_restricted`（评审原意）
      池 = 抽中的 k 个阳性 + 固定 decoy 集；未抽中的阳性**从池中移除**。
      问：槽位足够、且没有其它阳性竞争时，留出的阳性能否进 Top-N？
      → 若 ≈ ceiling(1.0)，排序在头部是完好的。

  设计 B `competitors_retained`
      池 = 全部阳性 + 固定 decoy 集；但只有 k 个被标为阳性，其余阳性留在池中作
      **未标注竞争者**（不计命中）。
      问：DUD-E 那种「23 个参考阳性抢 10 个槽位」的塌陷，能否在 TCM 尺度上复现？
      → 这是把「槽位饱和」从一个解释性说法变成可测量的机制。

留出方式统一为 leave-one-out（每次留 1 个），因为 k=3 时留 2 个只剩 1 个参考物。

用法：
  python ceiling_reverse_test.py            # 三 TCM 池 + 两 DUD-E 池 → JSON
  python ceiling_reverse_test.py --merge    # 同时写回 tcm_dude_style_pool.json
"""
from __future__ import annotations

import argparse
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

RDLogger.DisableLog("rdApp.*")
DATA = Path("G:/Work Buddy/本地文件/2026-11-16-21-31-31/datasets")
LIB = Path("C:/casf_run/tcm_library/standardized/tcm_library_2d.sdf")
DOCK = Path("C:/casf_run/tcm_dock")
CHEMBL = Path("C:/casf_run/chembl_cache")
DUDE = Path("C:/casf_run/dude")
N_DECOY = 167
SEED = 2026
KS = (3, 4, 5)
TOPNS = (10, 5)
REPEATS = 20


def norm(s):
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", s.strip().lower())).strip("_")


# ---------------------------------------------------------------- 数据加载
def load_tcm():
    lib = {}
    for m in Chem.SDMolSupplier(str(LIB), removeHs=True, sanitize=True):
        if m is not None and m.HasProp("_Name"):
            lib[norm(m.GetProp("_Name"))] = m
    return lib


def chembl_fps():
    """ChEMBL 药化库 → [(key, fp)]，按 canonical SMILES 去重。"""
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


def dude_pool(t, n_pos_used=25, n_decoy_scan=5000):
    """DUD-E 靶点：与盲测同口径的 25 个阳性 + 与其 max Tanimoto 最低的 167 个 decoy。

    两处必须对齐，否则反向检验测的不是同一件事：
      ① 阳性数必须是盲测用的 25（而不是 actives 文件里的全部 723/1079 个——
         从上千个化学上互不相似的阳性里抽 4 个，参考集必然过窄，问题被换掉了）；
      ② decoy 必须按「相对这 25 个阳性的最低 max Tanimoto」重选，否则扫到的
         前 5000 条 decoy 可能对未抽中的 active 相似，污染排序。
    只扫描前 n_decoy_scan 条 decoy 是把加载时间从分钟级压到秒级的唯一手段。
    """
    act = []
    for m in Chem.SDMolSupplier(str(DUDE / f"{t}_actives.sdf"), removeHs=True, sanitize=True):
        if m is not None:
            act.append(m)
    supp = Chem.ForwardSDMolSupplier(str(DUDE / f"{t}_decoys.sdf"), removeHs=True, sanitize=True)
    dec = []
    for m in supp:
        if m is not None:
            dec.append(m)
        if len(dec) >= n_decoy_scan:
            break
    rng = np.random.default_rng(SEED)
    pos_idx = rng.choice(len(act), min(n_pos_used, len(act)), replace=False)
    pos_mols = [act[i] for i in pos_idx]
    pos_fps = [GEN.GetFingerprint(m) for m in pos_mols]
    dec_fps = [GEN.GetFingerprint(m) for m in dec]
    maxsim = [max(DataStructs.BulkTanimotoSimilarity(fp, pos_fps)) for fp in dec_fps]
    order = np.argsort(maxsim)[:N_DECOY]
    return pos_mols, [dec_fps[i] for i in order], {
        "n_actives_available": len(act), "n_pos_used": len(pos_mols),
        "n_decoys_scanned": len(dec), "n_decoys_selected": N_DECOY,
        "decoy_rule": "LOWEST_MAX_TANIMOTO_TO_THE_25_SAMPLED_ACTIVES",
        "decoy_max_sim_range": [round(float(maxsim[order[0]]), 3),
                                round(float(maxsim[order[-1]]), 3)],
        "decoy_scan_note": f"仅扫描前 {n_decoy_scan} 条 decoy（顺序读，固定）",
        "alignment_note": ("阳性数取 25（与 benchmark_blind_test 同口径）；"
                           "decoy 按相对这 25 个阳性的 max Tanimoto 重选。")}


def tcm_pool(t, lib, ch):
    """TCM 阳性 + 与阳性 max Tanimoto 最低的 167 个 ChEMBL decoy（DUD-E 式不相似）。"""
    act = [norm(x) for x in TARGET_MAP[t]["actives"] if norm(x) in lib]
    act_fps = [GEN.GetFingerprint(lib[a]) for a in act]
    ch_fps = [fp for _, fp in ch]
    maxsim = [max(DataStructs.BulkTanimotoSimilarity(fp, act_fps)) for fp in ch_fps]
    order = np.argsort(maxsim)[:N_DECOY]
    dec = [ch_fps[i] for i in order]
    return [lib[a] for a in act], dec, {"n_actives_loaded": len(act),
                                        "n_decoys_available": len(ch),
                                        "decoy_max_sim_range": [round(float(maxsim[order[0]]), 3),
                                                                round(float(maxsim[order[-1]]), 3)]}


# ---------------------------------------------------------------- 核心检验
def _scored(pool, refs):
    """排序打分：参考分子只与**其它**参考比（排除自匹配 1.0），其余与全部参考比。

    v5.49 修复：旧实现里参考分子以 Tanimoto(x,x)=1.0 参与排序，会把 k-1 个参考
    阳性钉在最高分，留出阳性必然排在其后 —— 于是「k≤topn 时命中率=1.000」是
    恒等式而非实验结果。排除自匹配后，本检验才真正测「槽位足够时排序是否完好」。
    """
    out = []
    for x in pool:
        sims = [DataStructs.TanimotoSimilarity(x, a) for a in refs if a is not x]
        out.append(max(sims) if sims else 0.0)
    return out


def hit_rate(pos_fps, dec_fps, k, topn, design, seed=SEED, repeats=REPEATS):
    """固定 TopN、收窄 n_pos；leave-one-out；返回命中率与每次重复的明细。

    design='pool_restricted'     : 池 = 抽中的 k 阳性 + decoy（其余阳性不在池内）
    design='competitors_retained': 池 = 全部阳性 + decoy，仅 k 个标注为阳性
    """
    n_pos = len(pos_fps)
    rng = np.random.default_rng(seed)
    rates, hits_all, evals_all = [], 0, 0
    n_present = k if design == "pool_restricted" else n_pos
    ceiling = min(1.0, topn / n_present)
    for _ in range(repeats):
        idx = rng.choice(n_pos, k, replace=False)
        labeled = [pos_fps[i] for i in idx]
        hits, evals = 0, 0
        for j in range(k):
            hold = labeled[j]
            refs = [labeled[m] for m in range(k) if m != j]
            if not refs:
                continue
            if design == "pool_restricted":
                pool = refs + [hold] + dec_fps
            else:                                  # 竞争者保留
                others = [pos_fps[i] for i in range(n_pos) if i not in set(idx)]
                pool = refs + [hold] + others + dec_fps
            sc = _scored(pool, refs)
            order = np.argsort(-np.asarray(sc))
            rank = int(np.where(order == len(refs))[0][0])   # hold 位于池中第 len(refs) 位
            hits += int(rank < topn)
            evals += 1
        rates.append(hits / evals if evals else 0.0)
        hits_all += hits
        evals_all += evals
    hr = hits_all / evals_all if evals_all else None
    return {
        "design": design, "k": k, "topn": topn,
        "n_pos_present": n_present,
        "ceiling": round(ceiling, 3),
        "hit_rate": round(hr, 3) if hr is not None else None,
        "efficiency_vs_ceiling": round(hr / ceiling, 3) if (hr is not None and ceiling) else None,
        "block_range": [round(min(rates), 3), round(max(rates), 3)],
        "n_evaluations": evals_all,
        # ceiling 是对「池内阳性数」的算术上限；efficiency≈1 表示该指标不含排序信息
        "interpretation": ("CONSISTENT_WITH_CEILING" if hr is not None and hr >= 0.95 * ceiling
                           else "BELOW_CEILING"),
    }


def competition_sweep(pos_fps, dec_fps, topn=5, k_labeled=3, seed=SEED, repeats=REPEATS):
    """竞争负荷扫描：固定 TopN 与标注阳性数，逐个增加「未标注阳性」竞争者。

    这是把「机制是槽位竞争」从二元判断升级为剂量-反应关系的唯一办法：
    若命中率随竞争者数量单调下降，则塌陷由竞争负荷决定，与打分函数的头部分辨率无关。
    """
    n_pos = len(pos_fps)
    max_c = max(0, n_pos - k_labeled)
    rows = []
    for c in range(0, max_c + 1):
        rng = np.random.default_rng(seed + 31 * c)
        hits = evals = 0
        for _ in range(repeats):
            idx = rng.choice(n_pos, k_labeled, replace=False)
            labeled = [pos_fps[i] for i in idx]
            comp_pool = [pos_fps[i] for i in range(n_pos) if i not in set(idx)]
            comp = list(rng.choice(len(comp_pool), c, replace=False)) if c else []
            comps = [comp_pool[j] for j in comp]
            for j in range(k_labeled):
                refs = [labeled[m] for m in range(k_labeled) if m != j]
                hold = labeled[j]
                pool = refs + [hold] + comps + dec_fps
                sc = _scored(pool, refs)
                order = np.argsort(-np.asarray(sc))
                rank = int(np.where(order == len(refs))[0][0])
                hits += int(rank < topn)
                evals += 1
        rows.append({"n_labeled": k_labeled, "n_competitors": c, "topn": topn,
                     "ceiling": round(min(1.0, topn / k_labeled), 3),
                     "hit_rate": round(hits / evals, 3) if evals else None,
                     "n_evaluations": evals})
    vals = [r["hit_rate"] for r in rows if r["hit_rate"] is not None]
    monotone = all(vals[i] >= vals[i + 1] - 0.02 for i in range(len(vals) - 1)) if len(vals) > 1 else None
    return {"design": f"competition_load_sweep(topn={topn}, k_labeled={k_labeled})",
            "rows": rows,
            "monotone_decreasing": monotone,
            "drop_from_zero_to_max": (round(vals[0] - vals[-1], 3) if len(vals) > 1 else None)}


def run_pool(name, pos_mols, dec_fps, meta):
    pos_fps = [GEN.GetFingerprint(m) for m in pos_mols]
    rows = []
    for design in ("pool_restricted", "competitors_retained"):
        for k in KS:
            for topn in TOPNS:
                if k > len(pos_fps):
                    continue
                rows.append(hit_rate(pos_fps, dec_fps, k, topn, design))
    # 判定：用「效率 = 观测/ceiling」而不是原始命中率——ceiling 随阳性数变化，
    # 原始命中率跨格不可比（这正是 §4.s 的同一批评）。
    a_cells = [r for r in rows if r["design"] == "pool_restricted" and r["k"] <= r["topn"]]
    b_cells = [r for r in rows if r["design"] == "competitors_retained"]
    a_eff = min((r["efficiency_vs_ceiling"] for r in a_cells
                 if r["efficiency_vs_ceiling"] is not None), default=None)
    b_eff = min((r["efficiency_vs_ceiling"] for r in b_cells
                 if r["efficiency_vs_ceiling"] is not None), default=None)
    a_min = min((r["hit_rate"] for r in a_cells), default=None)
    b_min = min((r["hit_rate"] for r in b_cells), default=None)
    if a_eff is None:
        verdict = "INSUFFICIENT"
    elif a_eff >= 0.95 and b_eff is not None and b_eff >= 0.90:
        verdict = "HIT_RATE_IS_SLOT_ARITHMETIC_NO_RANKING_CONTENT"
    elif a_eff >= 0.95:
        verdict = "CEILING_CONFIRMED_HEAD_RANKING_INTACT"
    else:
        verdict = "HEAD_OF_RANKING_INSTABILITY_NOT_EXCLUDED"
    return {"pool": name, "n_pos": len(pos_fps), "n_decoy": len(dec_fps),
            "source": meta, "cells": rows,
            "min_hit_rate_slots_sufficient_pool_restricted": a_min,
            "min_hit_rate_slots_sufficient_competitors_retained": b_min,
            "min_efficiency_pool_restricted": a_eff,
            "min_efficiency_competitors_retained": b_eff,
            "competition_load_sweep": competition_sweep(pos_fps, dec_fps),
            "verdict": verdict}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--skip-dude", action="store_true")
    a = ap.parse_args()

    lib = load_tcm()
    ch = chembl_fps()
    print(f"[chembl] 去重 {len(ch)} 个候选 decoy")

    pools = []
    for t in ("EGFR", "VEGFR2", "CDK2"):
        pos, dec, meta = tcm_pool(t, lib, ch)
        pools.append(run_pool(f"TCM_DISSIMILAR_DECOYS/{t}", pos, dec, meta))
        print(f"[{t}] n_pos={len(pos)} → "
              f"{pools[-1]['verdict']} (A_min={pools[-1]['min_hit_rate_slots_sufficient_pool_restricted']}, "
              f"B_min={pools[-1]['min_hit_rate_slots_sufficient_competitors_retained']})")

    if not a.skip_dude:
        for t in ("pparg", "dpp4"):
            pos, dec_fps, meta = dude_pool(t)
            pools.append(run_pool(f"DUD_E/{t.upper()}", pos, dec_fps, meta))
            print(f"[DUD-E/{t}] n_pos={len(pos)} → {pools[-1]['verdict']} "
                  f"(A_min={pools[-1]['min_hit_rate_slots_sufficient_pool_restricted']}, "
                  f"B_min={pools[-1]['min_hit_rate_slots_sufficient_competitors_retained']})")

    out = {
        "purpose": ("ceiling 机制检验的反向版本：固定 TopN，收窄 n_pos。"
                    "用于区分『ceiling 效应』与『头部排序不稳定』。"),
        "design": {"k_values": list(KS), "topn_values": list(TOPNS),
                   "repeats": REPEATS, "holdout": "leave-one-out",
                   "seed": SEED, "n_decoy": N_DECOY,
                   "designs": {
                       "pool_restricted": "池 = k 阳性 + decoy；未抽中阳性移出池（评审原意）",
                       "competitors_retained": "池 = 全部阳性 + decoy；仅 k 个标注阳性，其余作竞争者"}},
        "reading_rules": [
            "k ≤ topn 时设计 A 的命中率 ≈1.000 → 槽位足够时排序完好，ceiling 解释成立（H1）。",
            "k ≤ topn 时设计 A 仍显著 <1.000 → 头部排序不稳定（H2）不可排除，强因果陈述必须收窄。",
            "设计 B 在设计 A 达 1.000 时仍塌陷 → 塌陷由『未标注阳性占据槽位』驱动，"
            "即 DUD-E 的槽位饱和机制，而非排序质量。",
        ],
        "scope": ("描述性内部划分，不是前瞻性验证；DUD-E 部分只用于机制演示，"
                  "不构成对 TCM 靶点的外部验证。"),
        "pools": pools,
    }
    p = DATA / "ceiling_reverse_test.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[out] {p}")

    if a.merge:
        tp = DATA / "tcm_dude_style_pool.json"
        js = json.loads(tp.read_text(encoding="utf-8"))
        for pool in pools:
            if not pool["pool"].startswith("TCM_DISSIMILAR_DECOYS/"):
                continue
            t = pool["pool"].split("/")[1]
            if t in js.get("targets", {}):
                js["targets"][t]["ceiling_mechanism_test_reverse"] = {
                    "design": out["design"],
                    "cells": pool["cells"],
                    "verdict": pool["verdict"],
                    "note": ("反向检验：固定 TopN、收窄 n_pos。"
                             "k≤topn 时设计 A≈1.0 → ceiling 解释成立；"
                             "设计 B 塌陷 → 塌陷由未标注阳性占据槽位驱动。"),
                }
                # 收窄 v5.48 的强因果陈述
                js["targets"][t]["ceiling_mechanism_note"] = (
                    "固定池与阳性集、只收窄 TopN：topn<n_pos 时上限降为 topn/n_pos，"
                    "命中率随之下降。反向检验（固定 topn、收窄 n_pos）见 "
                    "ceiling_mechanism_test_reverse：若 k≤topn 时回到 1.000，则"
                    "『1.000 度量槽位容量』得到双向确认；否则头部排序不稳定不可排除。")
        tp.write_text(json.dumps(js, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[merged] {tp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
