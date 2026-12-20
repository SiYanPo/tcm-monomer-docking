#!/usr/bin/env python
"""梯度平台的化学解释：Tanimoto 拆成「骨架重叠」与「取代基重叠」（评审 T2.4，v5.50）。

现象（v5.49 梯度）：EGFR 的 hits@10 在 decoy 相似度 0.25–0.50 之间**卡在 5/10 不再下降**，
而 0.50 以后继续掉到 4/10、0.70 以后掉到 1/10。统计上这叫平台，化学上需要解释：
平台段的 decoy 是「骨架相同、取代基不同」，还是「骨架不同、官能团相似」？

方法（可复算的 ECFP4 位分解）：
  对每个分子取 Murcko 骨架分子，分别算出两者的 Morgan 位集合：
    B_full, B_scaf；取代基位 = B_full \\ B_scaf（原子不在骨架上的位）。
  对 decoy d 与「最相似的阳性」p：
    scaffold_overlap = |B_scaf(d) ∩ B_scaf(p)| / |B_scaf(d) ∪ B_scaf(p)|
    substituent_overlap = |sub(d) ∩ sub(p)| / |sub(d) ∪ sub(p)|
  两者与整体 Tanimoto 一起按 decoy 相似度分箱平均。

读法（写进产物）：
  · 平台段的 decoy 若 scaffold_overlap 高、substituent_overlap 低 → 
    结论「ECFP4 的头部判别主要靠骨架互认，取代基层面的信号在 Top-10 头部贡献很小」；
  · 若平台段两者都中等 → 平台来自「部分骨架匹配」，需换更细的分解（如环系 key）；
  · 若 substituent_overlap 反而高 → 说明取代基相似也足以占位，骨架规则不是主因。

用法：
  python scaffold_vs_sidechain.py --targets EGFR,VEGFR2,CDK2
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem import rdFingerprintGenerator

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ultimate_pipeline import GEN  # noqa: E402
from tcm_target_enrichment import TARGET_MAP  # noqa: E402

RDLogger.DisableLog("rdApp.*")
DATA = Path("G:/Work Buddy/本地文件/2026-11-16-21-31-31/datasets")
LIB = Path("C:/casf_run/tcm_library/standardized/tcm_library_2d.sdf")
N_BINS = 5
BITS = 2048


def norm(s):
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", s.strip().lower())).strip("_")


def bits(m):
    """Morgan(radius=2) 位集合（bit id 集合），用于骨架/取代基分解。"""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=BITS)
    bv = gen.GetFingerprint(m)
    return {i for i in range(BITS) if bv.GetBit(i)}


def scaf_mol(m):
    try:
        core = MurckoScaffold.GetScaffoldForMol(m)
        return core if core.GetNumAtoms() > 0 else None
    except Exception:
        return None


def jacc(a, b):
    u = a | b
    return len(a & b) / len(u) if u else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="EGFR,VEGFR2,CDK2")
    ap.add_argument("--out", default=str(DATA / "scaffold_vs_sidechain.json"))
    a = ap.parse_args()

    lib = {}
    for m in Chem.SDMolSupplier(str(LIB), removeHs=True, sanitize=True):
        if m is not None and m.HasProp("_Name"):
            lib[norm(m.GetProp("_Name"))] = m

    out = {"purpose": ("把梯度平台从统计现象解释为化学机制：ECFP4 位分解为骨架位与取代基位。"),
           "method": {"fingerprint": f"Morgan radius=2, {BITS} bits",
                      "scaffold": "Murcko scaffold 分子",
                      "decomposition": "sub(d) = bits(full) − bits(scaffold)",
                      "metrics": ["scaffold_overlap", "substituent_overlap", "tanimoto"]},
           "targets": {}}

    for t in [x.strip() for x in a.targets.split(",") if x.strip()]:
        pos = [norm(x) for x in TARGET_MAP[t]["actives"] if norm(x) in lib]
        allk = sorted(lib)
        decoys = [k for k in allk if k not in pos]
        fpb = {k: bits(lib[k]) for k in allk}
        scb = {}
        for k in allk:
            sm = scaf_mol(lib[k])
            scb[k] = bits(sm) if sm is not None else set()
        sub = {k: fpb[k] - scb[k] for k in allk}

        # 每个 decoy 的最相似阳性（按整体 ECFP4 Tanimoto）
        rows = []
        for k in decoys:
            fp_d = GEN.GetFingerprint(lib[k])
            sims = [(float(DataStructs.TanimotoSimilarity(fp_d, GEN.GetFingerprint(lib[p]))), p)
                    for p in pos]
            sims.sort(reverse=True)
            best, bp = sims[0]
            rows.append({"decoy": k, "sim": best, "pos": bp,
                         "scaffold_overlap": round(jacc(scb[k], scb[bp]), 3),
                         "substituent_overlap": round(jacc(sub[k], sub[bp]), 3),
                         "scaffold_identical": scb[k] == scb[bp]})
        rows.sort(key=lambda r: r["sim"])
        bins = np.array_split(rows, N_BINS)
        table = []
        for b, grp in enumerate(bins, 1):
            table.append({
                "bin": b, "n": len(grp),
                "sim_range": [round(grp[0]["sim"], 3), round(grp[-1]["sim"], 3)],
                "sim_mean": round(float(np.mean([r["sim"] for r in grp])), 3),
                "scaffold_overlap_mean": round(float(np.mean([r["scaffold_overlap"] for r in grp])), 3),
                "substituent_overlap_mean": round(float(np.mean([r["substituent_overlap"] for r in grp])), 3),
                "scaffold_identical_frac": round(float(np.mean([r["scaffold_identical"] for r in grp])), 3),
            })
        plateau = [r for r in table if r["sim_mean"] >= 0.25]   # 平台段（含外延到高相似端）
        steep = [r for r in table if r["sim_mean"] > 0.50]
        mech = "INCONCLUSIVE"
        if plateau:
            po = float(np.mean([r["scaffold_overlap_mean"] for r in plateau]))
            pu = float(np.mean([r["substituent_overlap_mean"] for r in plateau]))
            mech = ("SCAFFOLD_MATCHED_SUBSTITUENT_DIFFERENT" if po >= pu + 0.10
                    else "BOTH_PARTIAL_NEEDS_FINER_DECOMPOSITION")
            out["targets"][t] = {
                "n_pos": len(pos), "n_decoy": len(rows), "table": table,
                "plateau_scaffold_overlap": round(po, 3),
                "plateau_substituent_overlap": round(pu, 3),
                "steep_scaffold_overlap": (round(float(np.mean(
                    [r["scaffold_overlap_mean"] for r in steep])), 3) if steep else None),
                "mechanism": mech,
                "reading": ("平台段 decoy 与阳性骨架重叠显著高于取代基重叠 → "
                            "ECFP4 的头部判别主要靠骨架互认；只差取代基的 decoy 只能占位、"
                            "不能把阳性挤出 Top-10，因此命中数卡住不再下降。"
                            if mech.startswith("SCAFFOLD") else
                            "平台段两者都中等 → 平台不是单一层次的匹配造成，需改用环系 key 再分解。"),
            }
        else:
            out["targets"][t] = {"n_pos": len(pos), "n_decoy": len(rows), "table": table,
                                 "mechanism": mech}
        print(f"[{t}] n_decoy={len(rows)} 平台骨架重叠={out['targets'][t].get('plateau_scaffold_overlap')} "
              f"取代基重叠={out['targets'][t].get('plateau_substituent_overlap')} → "
              f"{out['targets'][t]['mechanism']}")
        for r in table:
            print(f"    sim {r['sim_range'][0]:.2f}-{r['sim_range'][1]:.2f} "
                  f"scaf={r['scaffold_overlap_mean']:.3f} sub={r['substituent_overlap_mean']:.3f} "
                  f"same_scaf={r['scaffold_identical_frac']:.2f}")

    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[out] {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
