#!/usr/bin/env python
"""外部盲测：DUD-E 公共基准（评审 P2.2 / P2.3）。

目的：把 v5.46 的“内部一致性”提升为“外部可复现性”。选两个**未参与本轮调参**
的 DUD-E 靶点（默认 pparg / dpp4），冻结当前全部规则与阈值，跑完整管道：

  ECFP4 排序 → 观测 hits@10 / scaffolds@10 / EF5_div / 标准 EF5
  → 标签置换零分布（K=2000）+ 骨架匹配零分布（K=1000，含退化诊断）
  → 三粒度骨架敏感性
  → EF5_div 零假设期望
  → holdout（k=2×20，块 bootstrap，骨架分层）

契约映射（冻结规则，不看结果调整）：
  dim1  null_p < 0.05 ?
  dim2  p_scaf <= 0.05 且 三粒度一致 ?
  dim3  holdout 非主导骨架 Top10 命中率 > 0 ?

产物：blind_test_dude.json
"""
from __future__ import annotations

import gzip
import io
import json
import sys
import urllib.request
import ssl
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ultimate_pipeline import GEN  # noqa: E402
from null_calibration import (calibrate, scaffold_granularity_sensitivity,  # noqa: E402
                              murcko)
from holdout_validation import run_holdout  # noqa: E402

RDLogger.DisableLog("rdApp.*")
DATA = Path("G:/Work Buddy/本地文件/2026-11-16-21-31-31/datasets")
CACHE = Path("C:/casf_run/dude")
N_POOL, N_POS = 192, 25
SEED = 4242
TARGETS = ["pparg", "dpp4"]


def fetch(target, kind):
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{target}_{kind}.sdf"
    if p.exists() and p.stat().st_size > 1000:
        return p
    url = f"https://dude.docking.org/targets/{target}/{kind}_final.sdf.gz"
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    last = None
    for attempt in range(4):
        try:
            buf = io.BytesIO()
            with urllib.request.urlopen(url, timeout=300, context=ctx) as r:
                while True:                      # 分块读，避免 IncompleteRead
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    buf.write(chunk)
            raw = gzip.decompress(buf.getvalue())
            p.write_bytes(raw)
            return p
        except Exception as e:                    # 网络抖动重试
            last = e
            print(f"  [retry {attempt+1}/4] {target}/{kind}: {type(e).__name__}")
    raise RuntimeError(f"download failed: {target}/{kind}: {last}")


def load_sdf(p):
    out = []
    for m in Chem.SDMolSupplier(str(p), removeHs=True, sanitize=True):
        if m is None:
            continue
        smi = Chem.MolToSmiles(m)
        if smi:
            out.append((smi, m))
    # 按 canonical SMILES 去重
    seen, uniq = set(), []
    for smi, m in out:
        if smi in seen:
            continue
        seen.add(smi)
        uniq.append((smi, m))
    return uniq


def contract(null_p, p_scaf, gran_dependent, holdout_non_dom_top10,
             holdout_top10, scaffold_unusable):
    """三维合同：显著性 → holdout 可复现性 → 骨架可分离性。

    顺序按证据强度：标签置换 → holdout（唯一接近“未见过的阳性”的检验）
    → 骨架分离 → 跨骨架迁移。
    """
    if null_p is not None and null_p > 0.05:
        return "NO_EVIDENCE_OF_SELF_ENRICHMENT", \
               "Top10 命中不高于随机标签零分布"
    if holdout_top10 is not None and holdout_top10 < 0.15:
        return "IN_SAMPLE_ENRICHMENT_NOT_REPRODUCED_UNDER_HOLDOUT", \
               (f"holdout Top10 命中率 {holdout_top10:.3f} < 0.15："
                "把阳性留出后无法复现样本内 Top10 富集")
    if gran_dependent:
        return "SCAFFOLD_GRANULARITY_DEPENDENT", \
               "骨架归因在粒度间翻转，无法给出单一结论"
    if scaffold_unusable:
        return "SCAFFOLD_NULL_UNUSABLE_USE_HOLDOUT_ONLY", \
               "骨架零分布结构性退化（伪命中无法进入 Top10），只能依赖 holdout"
    if p_scaf is not None and p_scaf > 0.05:
        return "ENRICHMENT_NOT_SEPARABLE_FROM_SCAFFOLD", \
               "观测未超过骨架匹配零分布 p95：富集未能与骨架频率分离"
    if holdout_non_dom_top10 is not None and holdout_non_dom_top10 <= 0.0:
        return "SCAFFOLD_LEVEL_ONLY_NO_CROSS_SCAFFOLD_TRANSFER", \
               "富集高于骨架零分布，但非主导骨架 holdout 命中率为 0"
    return "CROSS_SCAFFOLD_TRANSFER_SUPPORTED", \
           "同时通过随机标签、holdout 与骨架匹配三道检验"


def run_target(t):
    act_file = fetch(t, "actives")
    dec_file = fetch(t, "decoys")
    actives = load_sdf(act_file)
    decoys = load_sdf(dec_file)
    rng = np.random.default_rng(SEED)
    pos_idx = rng.choice(len(actives), min(N_POS, len(actives)), replace=False)
    neg_idx = rng.choice(len(decoys), N_POOL - len(pos_idx), replace=False)
    mols, act, smiles = {}, [], {}
    for n, i in enumerate(pos_idx):
        smi, m = actives[i]
        key = f"POS_{n:04d}"
        mols[key] = m
        smiles[key] = smi
        act.append(key)
    for n, i in enumerate(neg_idx):
        smi, m = decoys[i]
        key = f"NEG_{n:04d}"
        mols[key] = m
        smiles[key] = smi
    pool = sorted(mols)
    fp = {k: GEN.GetFingerprint(mols[k]) for k in pool}
    scaf_of = {k: murcko(mols[k]) for k in pool}

    r = calibrate(pool, act, fp, scaf_of, seed=SEED)
    gs = scaffold_granularity_sensitivity(pool, act, fp, mols, seed=SEED,
                                          k_perm=500, k_scaf=300)
    ho = run_holdout(pool, act, fp, scaf_of, seed=SEED)
    non_dom = ho["by_scaffold"]["non_dominant"]["top10_hit_rate"]
    unusable = bool(r["null_scaffold_matched"].get("structurally_zero"))
    label, why = contract(r["null_permutation"]["p_empirical"],
                          r["null_scaffold_matched"]["p_empirical"],
                          gs["granularity_dependent"], non_dom,
                          ho["top10_hit_rate"], unusable)
    r["granularity_sensitivity"] = gs
    r["holdout"] = {k: v for k, v in ho.items() if k != "evaluations"}
    r["contract"] = {"label": label, "basis": why,
                     "in_sample_hits10": r["observed_hits10"],
                     "holdout_top10_hit_rate": ho["top10_hit_rate"],
                     "holdout_non_dominant_top10": non_dom,
                     "scaffold_null_unusable": unusable,
                     "frozen_rules": {"null_p_lt": 0.05,
                                      "holdout_top10_ge": 0.15,
                                      "p_scaf_le": 0.05,
                                      "granularity_must_be_consistent": True,
                                      "holdout_non_dominant_top10_gt": 0.0}}
    r["pool_construction"] = {
        "actives": "DUD-E actives_final（实验确认活性）",
        "decoys": "DUD-E decoys_final（**刻意选择与 active 拓扑不相似**、物性匹配）",
        "decoy_selection_rule": "TOPOLOGICALLY_DISSIMILAR_PROPERTY_MATCHED",
        "contrast_with_tcm": ("TCM 的负样本是库内剩余分子，与阳性共享天然产物化学空间；"
                              "两者 pool 构造不同，holdout 数字不可直接比较。"),
    }
    r["external_validity_scope"] = "DEMONSTRATES_REVIEW_BIAS_NOT_TCM_VALIDATION"
    r["data_source"] = {"actives_file": str(act_file), "decoys_file": str(dec_file),
                        "example_smiles": {k: smiles[k] for k in pool[:3]},
                        "n_actives_available": len(actives),
                        "n_decoys_available": len(decoys),
                        "n_pos_used": len(act), "n_pool": len(pool),
                        "seed": SEED,
                        "note": "DUD-E 属于跨系列药化库，与 TCM 天然产物同系列库形成对照。"}
    print(f"[DUD-E/{t}] obs={r['observed_ef5_div']} hits={r['observed_hits10']} "
          f"scaf={r['observed_scaffolds10']} perm_p={r['null_permutation']['p_empirical']} "
          f"scaf_p={r['null_scaffold_matched']['p_empirical']} "
          f"degen={len(r['null_scaffold_matched']['degenerate_scaffolds'])} "
          f"gran_dep={gs['granularity_dependent']} "
          f"holdout_nonDom={non_dom} → {label}")
    return r


def main() -> int:
    out = {"benchmark": "DUD-E", "version": "v2_scope_annotated",
           "external_validity_scope": "DEMONSTRATES_REVIEW_BIAS_NOT_TCM_VALIDATION",
           "scope_note": ("本盲测演示「回顾性富集在特定 pool 构造下可完全虚高」，"
                          "不是对 TCM 靶点的外部验证：DUD-E 的 decoy 刻意拓扑不相似，"
                          "TCM 的负样本来自同一化学空间。"),
           "design": {"n_pool": N_POOL, "n_pos": N_POS, "seed": SEED,
                      "note": "两靶点均未参与 v5.39–v5.46 的任何调参。"},
           "targets": {}}
    for t in TARGETS:
        try:
            out["targets"][t] = run_target(t)
        except Exception as e:
            print(f"[DUD-E/{t}] ERROR {type(e).__name__}: {str(e)[:160]}")
            out["targets"][t] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    p = DATA / "blind_test_dude.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[out] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
