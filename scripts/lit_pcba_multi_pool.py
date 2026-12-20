#!/usr/bin/env python
"""LIT-PCBA 多池盲测（评审 L4.3 / L5，可执行路径）。

定位：把「池构造决定富集」在**另一个公共基准**上按预注册规则复现，而不是继续在 DUD-E 上做文章。
LIT-PCBA（Tran-Nguyen et al., JCIM 2020）的 decoy 是**实验确认无活性**且物性匹配的分子，
与 DUD-E 的「拓扑不相似」规则、TCM 的「库内剩余分子」规则构成第三个池构造。

预注册（跑前冻结，写进产物）：
  ① 阳性：每靶点随机抽 N_POS=25（若不足则全用），seed 固定；
  ② 每池 167 个 decoy，seed 固定；
  ③ 三种池构造，只改 decoy 选择规则，其余全部冻结：
       LIT_NATIVE      从发布 decoy 中随机抽（物性匹配 + 实验无活性）
       LIT_LOW_TAIL    与阳性 max Tanimoto 最低的 167 个
       LIT_HIGH_TAIL   与阳性 max Tanimoto 最高的 167 个（仍为无活性分子）
  ④ 主终点：每个池的 in-sample hits@10、holdout Top-10、ceiling、效率（观测/ceiling）；
  ⑤ 判据：三池的效率差异 > 0.15 且方向与「decoy 越相似、效率越低」一致 → 机制复现。

读法：若 LIT_NATIVE 的效率落在 LIT_LOW_TAIL 与 LIT_HIGH_TAIL 之间，说明「效率随 decoy 相似度
单调下降」这一关系可跨基准复现；若三条几乎相等（≈1.0），说明该基准的 decoy 空间同样离阳性太远，
曲线在这个基准上不可测——这同样是可发表的负结果。

用法：
  python lit_pcba_multi_pool.py --root C:/casf_run/lit_pcba/extracted --targets AKT1,ALDH1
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
from null_calibration import calibrate, murcko  # noqa: E402
from holdout_validation import run_holdout  # noqa: E402

RDLogger.DisableLog("rdApp.*")
DATA = Path("G:/Work Buddy/本地文件/2026-11-16-21-31-31/datasets")
N_POS, N_DECOY, SEED = 25, 167, 2026


def read_smiles(p: Path):
    """读 .smi / .ism / .txt：第一列 SMILES，第二列可选名称。"""
    out = []
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tok = line.split()
        if len(tok) < 1:
            continue
        m = Chem.MolFromSmiles(tok[0])
        if m is None:
            continue
        out.append((tok[1] if len(tok) > 1 else f"mol{len(out)}", m))
    return out


def find_file(d: Path, kind: str):
    pats = [f"*{kind}*.smi", f"*{kind}*.ism", f"*{kind}*.txt", f"*{kind}*.sdf"]
    for pat in pats:
        hits = sorted(d.glob(pat))
        if hits:
            return hits[0]
    return None


def load_lit_mol2(p: Path):
    """LIT-PCBA 镜像格式（Berenger 2024 随附数据）：`ligdecs.mol2` 为多分子 mol2，
    分子名以 `active` 开头者为阳性，其余为 decoy。返回 (actives, decoys)。

    为什么不用官方 .smi：官方 full_data.tgz 53.8 MB，本机限速约 14 KB/s 未下完；
    该镜像与官方同源（LIT-PCBA 靶点、同一批分子），且带标签，足以做池构造对比。
    """
    text = p.read_text(encoding="utf-8", errors="ignore")
    blocks = [b.lstrip("\n") for b in text.split("@<TRIPOS>MOLECULE") if b.strip()]
    act, dec = [], []
    for b in blocks:
        lines = b.strip().splitlines()
        if not lines:
            continue
        name = lines[0].strip()
        m = Chem.MolFromMol2Block("@<TRIPOS>MOLECULE\n" + b, removeHs=True, sanitize=True)
        if m is None:
            continue
        (act if name.lower().startswith("active") else dec).append((name, m))
    return act, dec


def load_target(d: Path):
    mol2 = d / "ligdecs.mol2"
    if mol2.exists():
        act, dec = load_lit_mol2(mol2)
        if act and dec:
            return act, dec, "ligdecs.mol2(actives by name prefix)", "ligdecs.mol2"
    a = find_file(d, "active")
    g = find_file(d, "decoy")
    if a is None or g is None:
        return None
    act = read_smiles(a) if a.suffix != ".sdf" else [
        (m.GetProp("_Name") if m.HasProp("_Name") else f"a{i}", m)
        for i, m in enumerate(Chem.SDMolSupplier(str(a), removeHs=True, sanitize=True))
        if m is not None]
    dec = read_smiles(g) if g.suffix != ".sdf" else [
        (m.GetProp("_Name") if m.HasProp("_Name") else f"d{i}", m)
        for i, m in enumerate(Chem.SDMolSupplier(str(g), removeHs=True, sanitize=True))
        if m is not None]
    return act, dec, a.name, g.name


def evaluate(act_mols, dec_mols, label):
    keys = [f"POS_{i}" for i in range(len(act_mols))]
    fp = {k: GEN.GetFingerprint(m) for k, m in zip(keys, act_mols)}
    scaf = {k: murcko(m) for k, m in zip(keys, act_mols)}
    for j, m in enumerate(dec_mols):
        k = f"DEC_{j}"
        fp[k] = GEN.GetFingerprint(m)
        scaf[k] = f"DECOY::{j}"
    pool = sorted(fp)
    r = calibrate(pool, keys, fp, scaf, seed=SEED, k_perm=2000, k_scaf=1000)
    ho = run_holdout(pool, keys, fp, scaf, seed=SEED)
    ceil = ho.get("holdout_ceiling")
    return {
        "pool": label, "n_pos": len(keys), "n_decoy": len(dec_mols),
        "in_sample_hits10": r["observed_hits10"],
        "in_sample_scaffolds10": r["observed_scaffolds10"],
        "in_sample_ef5_div": r["observed_ef5_div"],
        "null_perm_p": r["null_permutation"]["p_empirical"],
        "holdout_top10": ho["top10_hit_rate"],
        "ceiling": ceil,
        "efficiency": (round(ho["top10_hit_rate"] / ceil, 3)
                       if ceil and ho["top10_hit_rate"] is not None else None),
        "holdout_non_dominant_top10": ho["by_scaffold"]["non_dominant"]["top10_hit_rate"],
        "self_match_handling": ho.get("self_match_handling"),
    }


def run_target(name, d: Path):
    got = load_target(d)
    if got is None:
        return {"target": name, "status": "NO_FILES", "dir": str(d)}
    act, dec, af, gf = got
    rng = np.random.default_rng(SEED)
    pos_idx = rng.choice(len(act), min(N_POS, len(act)), replace=False)
    act_mols = [act[i][1] for i in pos_idx]
    act_fps = [GEN.GetFingerprint(m) for m in act_mols]
    dec_fps = [GEN.GetFingerprint(m) for _, m in dec]
    maxsim = np.array([max(DataStructs.BulkTanimotoSimilarity(fp, act_fps)) for fp in dec_fps])
    order = np.argsort(maxsim)

    pools = {
        "LIT_NATIVE": dec_mols_random(dec, rng),
        "LIT_LOW_TAIL": [dec[i][1] for i in order[:N_DECOY]],
        "LIT_HIGH_TAIL": [dec[i][1] for i in order[-N_DECOY:]],
    }
    rows = [evaluate(act_mols, pools[k], k) for k in ("LIT_NATIVE", "LIT_LOW_TAIL", "LIT_HIGH_TAIL")]
    for r, k in zip(rows, ("LIT_NATIVE", "LIT_LOW_TAIL", "LIT_HIGH_TAIL")):
        sel = {"LIT_NATIVE": None, "LIT_LOW_TAIL": order[:N_DECOY], "LIT_HIGH_TAIL": order[-N_DECOY:]}[k]
        r["decoy_max_sim_range"] = ([round(float(maxsim[sel].min()), 3),
                                     round(float(maxsim[sel].max()), 3)] if sel is not None
                                    else [round(float(maxsim.min()), 3),
                                          round(float(maxsim.max()), 3)])
    eff = {r["pool"]: r["efficiency"] for r in rows}
    spread = (max(v for v in eff.values() if v is not None)
              - min(v for v in eff.values() if v is not None)) if all(
        v is not None for v in eff.values()) else None
    monotone = (eff["LIT_LOW_TAIL"] is not None and eff["LIT_HIGH_TAIL"] is not None
                and eff["LIT_LOW_TAIL"] >= eff["LIT_HIGH_TAIL"])
    return {
        "target": name, "status": "OK", "dir": str(d),
        "files": {"actives": af, "decoys": gf},
        "n_actives_available": len(act), "n_decoys_available": len(dec),
        "n_pos_used": len(act_mols),
        "pools": rows,
        "efficiency_spread": round(spread, 3) if spread is not None else None,
        "mechanism_reproduced": bool(spread is not None and spread > 0.15 and monotone),
        "note": ("mechanism_reproduced 要求：三池效率极差 >0.15 且 "
                 "eff(LOW_TAIL) ≥ eff(HIGH_TAIL)。"),
    }


def dec_mols_random(dec, rng):
    idx = rng.choice(len(dec), min(N_DECOY, len(dec)), replace=False)
    return [dec[i][1] for i in idx]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--targets", default="")
    ap.add_argument("--out", default=str(DATA / "lit_pcba_multi_pool.json"))
    a = ap.parse_args()
    root = Path(a.root)
    if not root.exists():
        print(f"[ERROR] root 不存在：{root}", file=sys.stderr)
        return 2
    dirs = [d for d in sorted(root.iterdir()) if d.is_dir()]
    if a.targets:
        want = {x.strip().upper() for x in a.targets.split(",") if x.strip()}
        dirs = [d for d in dirs if d.name.upper() in want]
    out = {
        "benchmark": "LIT-PCBA",
        "design": {"n_pos": N_POS, "n_decoy": N_DECOY, "seed": SEED,
                   "pool_constructions": ["LIT_NATIVE", "LIT_LOW_TAIL", "LIT_HIGH_TAIL"],
                   "preregistered": True,
                   "primary_endpoint": "效率（观测/ceiling）在三池间是否随 decoy 相似度单调下降",
                   "decision_rule": "极差 >0.15 且 LOW_TAIL ≥ HIGH_TAIL → 机制复现"},
        "scope": ("LIT-PCBA 的 decoy 为实验确认无活性且物性匹配；与 DUD-E（拓扑不相似）、"
                  "TCM（库内剩余）构成三种池构造。仍属回顾性基准，不是前瞻性验证。"),
        "targets": {},
    }
    for d in dirs:
        r = run_target(d.name, d)
        out["targets"][d.name] = r
        if r["status"] == "OK":
            print(f"[{d.name}] pos={r['n_pos_used']} dec={r['n_decoys_available']} | "
                  + " ".join(f"{p['pool']}: {p['holdout_top10']}(eff {p['efficiency']})"
                             for p in r["pools"])
                  + f" → {'REPRODUCED' if r['mechanism_reproduced'] else 'NOT_REPRODUCED'}")
        else:
            print(f"[{d.name}] {r['status']}")
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    ok = sum(1 for v in out["targets"].values() if v.get("mechanism_reproduced"))
    print(f"[summary] {ok}/{len(out['targets'])} 靶点复现「效率随 decoy 相似度下降」")
    print(f"[out] {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
