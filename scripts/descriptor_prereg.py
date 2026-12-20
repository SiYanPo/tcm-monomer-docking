#!/usr/bin/env python
"""用**结构化化学描述符**替代指纹内聚力，重做一次预注册验证（v5.54，评审后续项）。

背景：v5.53 的 `cohesion + P90` 双输入在 LOTO-CV 上失败（MAE 0.276、46% 在 ±0.20）。
事后诊断给出的唯一线索是「阳性集内聚力」（ρ=+0.89），但它是**指纹相似度**，两种可能的
解释无法区分：
  (a) 真实的化学结构原因——阳性集是同一化学型，所以参考集排序有效；
  (b) 指纹相似度只是「同一化学型」的一个带噪代理，且与效率共享同一套 ECFP4 度量，
      即相关有一部分是「同义反复」。
本脚本把 (a) 写成可判定的形式：**不用指纹相似度**，改用三个结构描述符。

三个特征（全部来自 2D 结构，不含 ECFP4 两两相似度）：
  1. `scaffold_entropy`：阳性集 Murcko 骨架分布的归一化 Shannon 熵（0=全同骨架，1=全不同）
  2. `descriptor_spread`：阳性集在 7 维标准化物性空间的平均两两欧氏距离
     （MW / MolLogP / TPSA / HBD / HBA / RotB / 芳环数；每维除以**冻结的全局 SD**，
      因此单位是「总体 SD」，可跨靶点比较）
  3. `fg_entropy`：12 类官能团在阳性集中的分布熵（归一化）
外加 v5.53 的 decoy 侧 `p90`，构成双轴模型。

预注册（先冻结后跑）：
  primary   = a + b·scaffold_entropy + c·descriptor_spread + d·fg_entropy + e·p90
  comparator_structure = 同上但去掉 p90（纯正性集结构）
  comparator_cohesion  = a + b·cohesion + c·p90        （v5.53 的失败模型，作基准）
通过线（比 v5.53 更严）：MAE ≤ 0.20、≥60% 在 ±0.20，**且** primary 的 MAE 必须
低于 comparator_cohesion——否则「换成结构描述符更好」不成立。

靶点池与 v5.53 完全一致（3 TCM + 8 ChEMBL + 2 DUD-E，共 13 个），因此两次结果可直接比较；
也正因如此，本阶段仍属**乐观偏倚**的内部检验，通过也只算「值得做前瞻性 Stage 2」。

用法：
  python descriptor_prereg.py --preregister    # 冻结 SD 与模型
  python descriptor_prereg.py --run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, Lipinski

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ultimate_pipeline import GEN  # noqa: E402
from tcm_target_enrichment import TARGET_MAP  # noqa: E402
from null_calibration import murcko  # noqa: E402
from holdout_validation import run_holdout  # noqa: E402
from p90_prereg_validation import chembl_pool, VALID_TARGETS  # noqa: E402

RDLogger.DisableLog("rdApp.*")
DATA = Path("G:/Work Buddy/本地文件/2026-11-16-21-31-31/datasets")
LIB = Path("C:/casf_run/tcm_library/standardized/tcm_library_2d.sdf")
CHEMBL = Path("C:/casf_run/chembl_cache")
DUDE = Path("C:/casf_run/dude")
PREREG = DATA / "descriptor_prereg.json"
N_POS, N_DECOY, SEED = 25, 167, 2026
TCM_TARGETS = ("EGFR", "VEGFR2", "CDK2")
DUDE_TARGETS = ("pparg", "dpp4")
TOL, MIN_FRAC = 0.20, 0.60

DESCRIPTORS = ("MW", "MolLogP", "TPSA", "HBD", "HBA", "RotB", "AromRings")

# 12 类官能团（SMARTS 全部为子结构匹配，不看指纹）
FG_SMARTS = {
    "alcohol": "[OX2H]",
    "ketone": "[#6][CX3](=[OX1])[#6]",
    "ester": "[#6][CX3](=[OX1])[OX2][#6]",
    "acid": "[CX3](=[OX1])[OX2H1]",
    "amide": "[NX3][CX3](=[OX1])",
    "amine": "[NX3;H2,H1;!$(NC=O)]",
    "ether": "[OD2]([#6])[#6]",
    "arom_ring": "a1aaaaa1",
    "halogen": "[F,Cl,Br,I]",
    "nitrile": "[NX1]#[CX2]",
    "sulfonamide": "[SX4](=[OX1])(=[OX1])[NX3]",
    "phenol": "[OX2H]c1ccccc1",
}
_FG_PATTERNS = {k: Chem.MolFromSmarts(v) for k, v in FG_SMARTS.items()}


def sha(p: Path):
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def norm(s):
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", s.strip().lower())).strip("_")


def phys_vec(m):
    return np.array([Descriptors.MolWt(m), Descriptors.MolLogP(m), Descriptors.TPSA(m),
                     Lipinski.NumHDonors(m), Lipinski.NumHAcceptors(m),
                     Lipinski.NumRotatableBonds(m),
                     Descriptors.NumAromaticRings(m)], float)


def global_sd():
    """全局 SD：在缓存 ChEMBL 去重池 + TCM 库上算，一次冻结。"""
    seen, vals = set(), []
    for f in sorted(CHEMBL.glob("smiles_*.json")) + sorted(CHEMBL.glob("egfr_smiles_*.json")):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        for _, s in d.items():
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            can = Chem.MolToSmiles(m)
            if can in seen:
                continue
            seen.add(can)
            vals.append(phys_vec(m))
    for m in Chem.SDMolSupplier(str(LIB), removeHs=True, sanitize=True):
        if m is not None:
            vals.append(phys_vec(m))
    arr = np.array(vals, float)
    sd = arr.std(axis=0, ddof=1)
    sd[sd == 0] = 1.0
    return {"n_molecules": len(arr), "sd": [round(float(x), 4) for x in sd],
            "columns": list(DESCRIPTORS)}


def entropy_norm(counts, k):
    """归一化 Shannon 熵（0..1）；k 为可能类别数的对数底。"""
    tot = sum(counts.values())
    if tot <= 1 or k <= 1:
        return 0.0
    h = -sum((c / tot) * np.log(c / tot) for c in counts.values() if c > 0)
    return round(float(h / np.log(k)), 3)


def structure_features(pos_mols, sds):
    n = len(pos_mols)
    scaf = [murcko(m) for m in pos_mols]
    cnt = {}
    for s in scaf:
        cnt[s] = cnt.get(s, 0) + 1
    scaffold_entropy = entropy_norm(cnt, n)
    dominant_share = round(max(cnt.values()) / n, 3)

    vecs = np.array([phys_vec(m) for m in pos_mols]) / np.array(sds)
    if n > 1:
        d = []
        for i in range(n):
            for j in range(i + 1, n):
                d.append(float(np.linalg.norm(vecs[i] - vecs[j])))
        spread = round(float(np.mean(d)), 3)
    else:
        spread = None

    fg_counts = {}
    for m in pos_mols:
        for name, patt in _FG_PATTERNS.items():
            if patt is not None and m.HasSubstructMatch(patt):
                fg_counts[name] = fg_counts.get(name, 0) + 1
    fg_entropy = entropy_norm(fg_counts, len(FG_SMARTS))
    return {"scaffold_entropy": scaffold_entropy, "dominant_scaffold_share": dominant_share,
            "descriptor_spread": spread, "fg_entropy": fg_entropy,
            "n_scaffolds": len(cnt), "n_pos": n}


def pool_metrics(pos_mols, dec_mols, sds):
    """结构特征 + cohesion（对照）+ p90（decoy 侧）+ 实测效率。"""
    f = structure_features(pos_mols, sds)
    pos_fps = [GEN.GetFingerprint(m) for m in pos_mols]
    pair = [DataStructs.TanimotoSimilarity(pos_fps[i], pos_fps[j])
            for i in range(len(pos_fps)) for j in range(i + 1, len(pos_fps))]
    f["cohesion"] = round(float(np.mean(pair)), 3) if pair else None
    dec_fps = [GEN.GetFingerprint(m) for m in dec_mols]
    sims = [max(DataStructs.BulkTanimotoSimilarity(fp, pos_fps)) for fp in dec_fps]
    f["p90"] = round(float(np.percentile(sims, 90)), 3)

    fp = {f"POS_{i}": pos_fps[i] for i in range(len(pos_fps))}
    scaf = {f"POS_{i}": murcko(pos_mols[i]) for i in range(len(pos_mols))}
    for j, d in enumerate(dec_fps):
        fp[f"DEC_{j}"] = d
        scaf[f"DEC_{j}"] = f"DECOY::{j}"
    pool = sorted(fp)
    ho = run_holdout(pool, [f"POS_{i}" for i in range(len(pos_fps))], fp, scaf,
                     seed=SEED, legacy=False)
    ceil = ho.get("holdout_ceiling")
    f["efficiency"] = (round(ho["top10_hit_rate"] / ceil, 3)
                       if ceil and ho["top10_hit_rate"] is not None else None)
    f["n_decoy"] = len(dec_mols)
    return f


def build_points(sds):
    lib = {}
    for m in Chem.SDMolSupplier(str(LIB), removeHs=True, sanitize=True):
        if m is not None and m.HasProp("_Name"):
            lib[norm(m.GetProp("_Name"))] = m
    points = []
    for t in TCM_TARGETS:
        pos = [norm(x) for x in TARGET_MAP[t]["actives"] if norm(x) in lib]
        dec = [k for k in sorted(lib) if k not in set(pos)]
        f = pool_metrics([lib[k] for k in pos], [lib[k] for k in dec], sds)
        f["target"] = f"TCM/{t}"
        points.append(f)
    for cid in VALID_TARGETS:
        got = chembl_pool(cid)
        if got is None:
            continue
        act, dec = got
        rng = np.random.default_rng(SEED)
        pos_mols = [act[i] for i in rng.choice(len(act), min(N_POS, len(act)), replace=False)]
        dec_mols = [dec[i] for i in rng.choice(len(dec), min(N_DECOY, len(dec)), replace=False)]
        f = pool_metrics(pos_mols, dec_mols, sds)
        f["target"] = cid
        points.append(f)
    for t in DUDE_TARGETS:
        act, dec = [], []
        for m in Chem.SDMolSupplier(str(DUDE / f"{t}_actives.sdf"), removeHs=True, sanitize=True):
            if m is not None:
                act.append(m)
        n = 0
        for m in Chem.ForwardSDMolSupplier(str(DUDE / f"{t}_decoys.sdf"), removeHs=True):
            if m is not None:
                dec.append(m)
                n += 1
            if n >= 5000:
                break
        rng = np.random.default_rng(SEED)
        pos_mols = [act[i] for i in rng.choice(len(act), min(N_POS, len(act)), replace=False)]
        dec_mols = [dec[i] for i in rng.choice(len(dec), min(N_DECOY, len(dec)), replace=False)]
        f = pool_metrics(pos_mols, dec_mols, sds)
        f["target"] = f"DUD-E/{t.upper()}"
        points.append(f)
    return points


def loto(points, cols):
    xs = np.array([[1.0] + [p[c] for c in cols] for p in points], float)
    y = np.array([p["efficiency"] for p in points], float)
    rows = []
    for i in range(len(points)):
        mask = np.arange(len(points)) != i
        beta, *_ = np.linalg.lstsq(xs[mask], y[mask], rcond=None)
        pred = float(xs[i] @ beta)
        rows.append({"target": points[i]["target"], "measured": points[i]["efficiency"],
                     "predicted": round(pred, 3), "abs_err": round(abs(pred - y[i]), 3)})
    errs = [r["abs_err"] for r in rows]
    frac = sum(1 for e in errs if e <= TOL) / len(errs)
    return {"columns": cols, "rows": rows,
            "mae": round(float(np.mean(errs)), 3),
            "median_abs_err": round(float(np.median(errs)), 3),
            "frac_within_tol": round(frac, 3),
            "n_within_tol": sum(1 for e in errs if e <= TOL),
            "passed_basic": bool(np.mean(errs) <= TOL and frac >= MIN_FRAC),
            "pred_range": [round(min(r["predicted"] for r in rows), 3),
                           round(max(r["predicted"] for r in rows), 3)]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preregister", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--out", default=str(DATA / "descriptor_validation.json"))
    a = ap.parse_args()

    if a.preregister:
        cfg = {
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "purpose": ("检验 v5.53 的 cohesion 线索是否为『同一化学型』的真实结构效应，"
                        "而不是 ECFP4 度量与效率之间的同义反复：改用不含指纹两两相似度的"
                        "结构描述符重做预注册验证。"),
            "features": {
                "scaffold_entropy": "Murcko 骨架分布的归一化 Shannon 熵",
                "descriptor_spread": ("阳性集在 7 维标准化物性空间的平均两两欧氏距离；"
                                      "每维除以冻结的全局 SD"),
                "fg_entropy": "12 类官能团分布的归一化 Shannon 熵",
                "dominant_scaffold_share": "最常见骨架占阳性的比例（诊断用，不进模型）",
                "p90": "decoy 对阳性的 90 分位最大 ECFP4 相似度（decoy 侧轴，沿用）",
                "cohesion": "阳性两两平均 ECFP4 Tanimoto（仅作对照模型，不进 primary）",
            },
            "descriptor_columns": list(DESCRIPTORS),
            "global_sd": global_sd(),
            "targets": {"tcm": list(TCM_TARGETS), "chembl": list(VALID_TARGETS),
                        "dude": list(DUDE_TARGETS),
                        "n_pools": 13,
                        "note": "与 v5.53 完全相同的 13 个池；n_pos≤25、decoy=167、seed=2026"},
            "models": {
                "primary": "a + b*scaffold_entropy + c*descriptor_spread + d*fg_entropy + e*p90",
                "comparator_structure_only": ("a + b*scaffold_entropy + c*descriptor_spread "
                                              "+ d*fg_entropy"),
                "comparator_cohesion": "a + b*cohesion + c*p90",
            },
            "pass_rule": {
                "mae_le": TOL, "frac_within_tol_ge": MIN_FRAC,
                "must_beat": "primary MAE 严格小于 comparator_cohesion MAE",
                "statement": (f"MAE ≤ {TOL} 且 ≥{int(MIN_FRAC * 100)}% 在 ±{TOL}，"
                              "且优于 v5.53 的 cohesion 模型"),
            },
            "optimism_caveat": ("靶点池与 v5.53 相同，属乐观偏倚的内部检验；通过只表示"
                                "『值得做前瞻性 Stage 2』，不表示效率可预测。"),
            "script_sha256_16": sha(Path(__file__)),
        }
        PREREG.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[prereg] {PREREG}")
        print(f"[prereg] global SD = {cfg['global_sd']['sd']}（{cfg['global_sd']['n_molecules']} 分子）")
        return 0

    if not a.run:
        print("用法：--preregister 或 --run")
        return 2
    if not PREREG.exists():
        print(f"[ERROR] 缺预注册文件 {PREREG}；先 --preregister")
        return 2
    reg = json.loads(PREREG.read_text(encoding="utf-8"))
    if sha(Path(__file__)) != reg["script_sha256_16"]:
        print("[WARN] 脚本在预注册之后被修改——结论必须注明这一点")
    sds = reg["global_sd"]["sd"]

    points = build_points(sds)
    points = [p for p in points if p.get("efficiency") is not None]
    out = {"prereg_created_utc": reg["created_utc"],
           "pass_rule": reg["pass_rule"], "n_points": len(points),
           "points": points, "models": {}}
    for name, cols in (
        ("primary", ["scaffold_entropy", "descriptor_spread", "fg_entropy", "p90"]),
        ("comparator_structure_only", ["scaffold_entropy", "descriptor_spread", "fg_entropy"]),
        ("comparator_cohesion", ["cohesion", "p90"]),
    ):
        m = loto(points, cols)
        out["models"][name] = m
        print(f"[{name}] MAE={m['mae']} 中位={m['median_abs_err']} "
              f"±{TOL} 内={m['n_within_tol']}/{len(m['rows'])} "
              f"→ {'basic pass' if m['passed_basic'] else 'FAIL'}")

    prim = out["models"]["primary"]
    base = out["models"]["comparator_cohesion"]
    beats = prim["mae"] < base["mae"]
    passed = bool(prim["passed_basic"] and beats)
    out["verdict"] = {
        "stage1_passed": passed,
        "beats_cohesion_baseline": beats,
        "primary_mae": prim["mae"], "cohesion_baseline_mae": base["mae"],
        "statement": (
            "Stage 1 通过：结构描述符优于指纹内聚力且达到判据 → 值得做 Stage 2 前瞻性验证；"
            "仍不得写成『效率可预测』（同批靶点，乐观偏倚）。" if passed else
            "Stage 1 未通过：换成不含指纹相似度的结构描述符后仍未达到判据 → "
            "『同一化学型』这一结构解释不成立，效率预测线永久关闭。"),
        "next": ("Stage 2：≥8 个未使用靶点、同一模型与判据，预先冻结后执行。" if passed
                 else "无（该线关闭；效率只作池内描述统计）"),
    }
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[verdict] {out['verdict']['statement']}")
    print(f"[out] {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
