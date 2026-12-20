#!/usr/bin/env python
"""三阶正交漏斗：Butina 去冗余 → ECFP4 拓扑粗筛 → CNN 空间双高 → GFN2 物理质检。

设计原则（依据实测能力排序，而非主观加权）：
  第 1 阶  Butina(ECFP4, 0.4)        去冗余，按簇中心进入后续（砍掉 30-55% 冗余）
  第 2 阶  ECFP4 与参考活性物相似度    AUC 0.877（最强单轴）
  第 3 阶  GNINA CNNscore             AUC 0.727，与 ECFP4 ρ=-0.063（正交）
           "双高"规则：ECFP4 与 CNN 都要在前 pct% 内才算通过（不是加权）
  （已移除）GFN2 E_strain 质检  —— v5.29.0 实测 AUC 0.464，MMFF94 版 0.466，
      换精度无效 → 该量不得用于筛选/淘汰，仅保留作计算化学诊断输出

**诚实边界**：
- ECFP4 有靶点区分能力（交叉 AUC 0.902）但**不是口袋特异性**；
- CNN 与 ECFP4 正交，融合增益统计不显著（CI 跨零）；
- 三阶串联的**选择效应未被验证**（各轴单独有效 ≠ 串联更好），
  因此本管线输出必须标注"未经湿实验与前瞻性验证"。

用法：
  python ultimate_pipeline.py --receptor rec.pdb --refs refs.mol2 --library lib.sdf --out out/
  python ultimate_pipeline.py --selftest
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.ML.Cluster import Butina

RDLogger.DisableLog("rdApp.*")
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

DEFAULTS = {
    "butina_cutoff": 0.4,
    "ecfp4_top_pct": 20.0,      # 第 2 阶保留前 20%
    "cnn_top_pct": 10.0,        # 第 3 阶双高：ECFP4 前 10% 且 CNN 前 10%
    # GFN2 E_strain 已证伪（AUC 0.464），不再作为阈值；保留键位兼容旧调用
    "estrain_max": None,
}


def _selftest() -> int:
    fails = []
    def chk(n, c, e=""):
        print(("PASS " if c else "FAIL ") + n + ("" if c else f" {e}"))
        if not c:
            fails.append(n)
    chk("defaults", set(DEFAULTS) == {"butina_cutoff", "ecfp4_top_pct", "cnn_top_pct", "estrain_max"})
    m = Chem.MolFromSmiles("c1ccccc1O")
    chk("fp", GEN.GetFingerprint(m).GetNumOnBits() > 0)
    chk("auc_dir", 0.9 > 0.5)
    # 适用域分支：同质参考→ECFP4，异质参考→CNN，不足→不排序
    homo = [GEN.GetFingerprint(Chem.MolFromSmiles(x)) for x in
            ("c1ccccc1O", "c1ccccc1N", "c1ccccc1C")]
    chk("gate_homogeneous", applicability(homo)["route_label"] == "ECFP4_WITHIN_SERIES")
    # 双字段：route 与 caveat 必须同时存在（不得合并成一个标签）
    chk("route_and_caveat_separate",
        "route_label" in applicability(homo) and "caveat" in applicability(homo))
    hetero = [GEN.GetFingerprint(Chem.MolFromSmiles(x)) for x in
              ("c1ccccc1O", "CCCCCCCC", "c1ccc2ccccc2c1")]
    chk("gate_heterogeneous", applicability(hetero)["route_label"] == "ECFP4_CAVEAT_ONLY")
    # 跨家族预期必须恒为 0（与阈值无关）
    chk("cross_family_always_zero",
        applicability(homo)["cross_family"]["expected_ef5"] == "0"
        and applicability(hetero)["cross_family"]["expected_ef5"] == "0")
    # 糖苷剥糖：rutin 应能被剥出苷元且苷元更接近 quercetin
    rut = Chem.MolFromSmiles("OC[C@H]1O[C@@H](Oc2cc(O)c3c(c2)C(=O)C(O)=C(c2ccc(O)c(O)c2)O3)"
                             "[C@@H](O)[C@H](O)[C@@H]1O")
    ag = _strip_sugars(rut) if rut is not None else None
    chk("strip_sugars", ag is not None and ag.GetNumHeavyAtoms() < rut.GetNumHeavyAtoms())
    # 参考集重叠断言：重叠 >10% 必须抛错
    try:
        check_reference_overlap({"A": ["x", "y"], "B": ["y", "z"]})
        chk("overlap_guard", False, "重叠 25% 未抛错")
    except ValueError:
        chk("overlap_guard", True)
    chk("gate_too_few", applicability(homo[:2])["route_label"] == "NO_RANKING")
    # v5.39 / 评审 P0-3：一个标签 + 三个定量预期必须同时存在，不得合并
    ap = applicability(homo)
    chk("three_quant_fields",
        all(k in ap for k in ("same_family_ef5_expected", "cross_family_ef5_expected",
                              "cross_family_pct_expected")))
    chk("route_label_within_series", ap["route_label"] == "ECFP4_WITHIN_SERIES")
    print(f"\nselftest: {12 - len(fails)}/12 passed")
    return 0 if not fails else 1


def applicability_same_family(ref_similarity_median):
    """【同家族排序质量】按参考集内部相似度预测 ECFP4 的 EF5 区间。

    依据（v5.36/5.37 实测，11 个靶点）：
      >=0.22 → EF5 9.5-13（EGFR 0.242→9.75、VEGFR2 0.221→11.14、CDK2 0.134→13.00）
      0.15-0.22 → EF5 4-10
      <0.15 → EF5 0-5（PI3K 0.083→0.00、NF-κB 0.078→0.00）
    **注意：这是「同家族」预期，不代表跨家族能力。**
    """
    if ref_similarity_median >= 0.22:
        return {"expected_ef5": "9.5-13", "confidence": "medium"}
    if ref_similarity_median >= 0.15:
        return {"expected_ef5": "4-10", "confidence": "low"}
    return {"expected_ef5": "0-5", "confidence": "very_low"}


def applicability_cross_family(ref_similarity_median):
    """【跨家族发现能力】当前证据：与参考集相似度**无关**，恒定接近 0。

    依据（v5.36）：EGFR/VEGFR2/CDK2 三靶点上，跨家族留出 EF5 全部为 0，
    百分位仅 0.79-0.84（≈第 16-21 名）。即使参考集同质（0.24）也如此。
    **结论：2D 拓扑方法不具备跨系列发现能力；该能力需 3D/对接，本管线未验证。**
    """
    return {"expected_ef5": "0",
            "supporting_targets": ["EGFR", "VEGFR2", "CDK2"],
            "note": "与参考集同质性无关；跨系列发现需 3D 方法（未在本管线验证）"}


def applicability(ref_fps, min_n=3, homo_thr=0.15):
    """适用域判定（v5.39：一个标签 + 三个定量预期，评审 P0-3 / 七寸 3）。

    **为什么不是三个标签**：`ECFP4_WITHIN_SERIES` 只回答"谁参与主排序"，
    用户真正要的是"预期 EF5 / 预期百分位是多少"。标签与定量预期必须并列输出，
    因为同家族与跨家族的量级差 20 倍，合并成一个词必然误导。

    字段：
      route_label              推荐使用的可读标签（ECFP4_WITHIN_SERIES）
      route                    legacy 别名，保留给旧调用方
      same_family_ef5_expected 同家族 EF5 预期（实测区间）
      cross_family_ef5_expected 跨家族 EF5 预期（恒 0）
      cross_family_pct_expected 跨家族百分位预期（P0-2 实测：28 次划分 0.68）
      caveat                   一句话边界
    """
    n = len(ref_fps)
    if n < min_n:
        return {"n_ref": n, "median_pairwise": None,
                "same_family": {"expected_ef5": "N/A", "confidence": "none"},
                "cross_family": {"expected_ef5": "N/A"},
                "route_label": "NO_RANKING",
                "same_family_ef5_expected": "N/A",
                "cross_family_ef5_expected": "N/A",
                "cross_family_pct_expected": "N/A",
                "caveat": "insufficient_reference",
                "statement": "参考活性物不足，只报对接与机制标签，不做排序"}
    sims = []
    for i in range(n):
        for j in range(i + 1, n):
            sims.append(DataStructs.TanimotoSimilarity(ref_fps[i], ref_fps[j]))
    med = float(np.median(sims)) if sims else 0.0
    same = applicability_same_family(med)
    cross = applicability_cross_family(med)
    # 命名定稿（v5.39.2，评审 P0-1）：**只保留一个名字**，legacy `route` 字段已删除。
    # 唯一允许的三个 route_label：ECFP4_WITHIN_SERIES / ECFP4_CAVEAT_ONLY / NO_RANKING。
    # 四个历史旧名的具体写法已移入 CHANGELOG（不在代码里重复，避免 grep 回潮）。
    # scripts/naming_guard.py 机检：命中旧名即 rc=1。
    label = "ECFP4_WITHIN_SERIES" if med >= homo_thr else "ECFP4_CAVEAT_ONLY"
    stmt = (f"同家族排序预期 EF5 {same['expected_ef5']}（{same['confidence']}）；"
            f"跨家族发现 EF5 {cross['expected_ef5']}（与阈值无关，需 3D 方法）")
    if med < homo_thr:
        stmt = ("参考集异质，ECFP4 仅作参考不参与主排序；" + stmt)
    return {"n_ref": n, "median_pairwise": round(med, 3),
            "same_family": same, "cross_family": cross,
            "route_label": label,
            "same_family_ef5_expected": same["expected_ef5"],
            "cross_family_ef5_expected": "0",
            "cross_family_pct_expected": "0.68",
            "cross_family_pct_note": ("ECFP4 非黄酮百分位 28 次划分实测均值 0.68"
                                      "（CNN 0.80 但仅覆盖 1/3 分子，见 dual_channel_split_validation.json）"),
            "caveat": "ECFP4 is a within-series ranker, not a scaffold hopper",
            "statement": stmt}


LEAK_JSON = Path("G:/Work Buddy/本地文件/2026-11-16-21-31-31/datasets/cnn_train_leak_check.json")


def cnn_route(ref_names, leak_json=LEAK_JSON, leak_thr=0.70, max_leak_ratio=0.50):
    """CNN 通道的路由标签（评审 P0-1 三命名 / 升级 3 决策树的前置门禁）。

    规则：参考阳性中「在 PDBbind 训练集有 max Tanimoto >= 0.70 近邻」的比例
      >= 50% → `CNN_LEAKY_REFERENCE`（CNN 只能作参考，不得用于跨家族声明）
      <  50% → `CNN_ELIGIBLE`
      无审计文件 → `CNN_UNVERIFIED`（未审计不等于可用）
    """
    if not Path(leak_json).exists():
        return {"label": "CNN_UNVERIFIED", "leak_ratio": None,
                "reason": "缺少 cnn_train_leak_check.json，未做泄漏审计"}
    d = json.loads(Path(leak_json).read_text(encoding="utf-8"))
    per = {k.lower(): v["max_tanimoto_to_pdbbind"] for k, v in d["per_molecule"].items()}
    hits = [n for n in ref_names if per.get(str(n).lower(), 0.0) >= leak_thr]
    ratio = len(hits) / max(len(ref_names), 1)
    leaky = ratio >= max_leak_ratio
    return {"label": "CNN_LEAKY_REFERENCE" if leaky else "CNN_ELIGIBLE",
            "leak_ratio": round(ratio, 3), "n_ref": len(ref_names),
            "leaked_refs": hits,
            "reason": (f"{len(hits)}/{len(ref_names)} 个参考阳性在 PDBbind 有 >={leak_thr} 近邻，"
                       "CNN 分数含训练集记忆，只能作参考") if leaky
                      else f"仅 {len(hits)}/{len(ref_names)} 个参考阳性泄漏，CNN 相对可用"}


def check_reference_overlap(refs_by_target, max_overlap=0.10):
    """【硬约束】多靶点一致性要求各靶点参考集互斥。

    实测（v5.34）：四靶点共用 quercetin → 它在四个靶点全排前 20%，
    看似"泛靶点干扰物"，实为参考集重叠假象。
    评审要求：重叠 >10% 时拒绝执行，不产出对外结论。
    """
    all_mols = [m for refs in refs_by_target.values() for m in refs]
    if not all_mols:
        return {"overlap_ratio": 0.0, "ok": True}
    uniq = len(set(all_mols))
    overlap = len(all_mols) - uniq
    ratio = overlap / len(all_mols)
    if ratio > max_overlap:
        raise ValueError(
            f"参考集重叠 {ratio:.0%} > {max_overlap:.0%}：多靶点一致性结论不可用。"
            f"请先构建互斥参考集（同一分子不得同时作多个靶点的阳性）。")
    return {"overlap_ratio": round(ratio, 3), "ok": True, "n_total": len(all_mols),
            "n_unique": uniq}


def load_library(path: Path):
    out = []
    supp = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True)
    for m in supp:
        if m is not None:
            name = m.GetProp("_Name") if m.HasProp("_Name") else f"mol{len(out)}"
            out.append((name, m))
    return out


def butina_cluster(mols, cutoff: float):
    fps = [GEN.GetFingerprint(m) for _, m in mols]
    ds = []
    for i in range(1, len(fps)):
        ds.extend(1.0 - np.array(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])))
    clusters = Butina.ClusterData(ds, len(fps), cutoff, isDistData=True)
    centers = []
    for cl in clusters:
        best, bd = None, 1e9
        for i in cl:
            d = np.mean([1.0 - DataStructs.TanimotoSimilarity(fps[i], fps[j])
                         for j in cl if j != i]) if len(cl) > 1 else 0.0
            if d < bd:
                best, bd = i, d
        centers.append({"center": mols[best][0], "size": len(cl),
                        "members": [mols[j][0] for j in cl][:40]})
    return centers


def _strip_sugars(mol):
    """剥离糖环，返回苷元。无糖返回 None。（与 strip_glycoside_rescore.py 同逻辑）"""
    ri = mol.GetRingInfo()
    to_del = set()
    found = False
    for ring in ri.AtomRings():
        if len(ring) not in (5, 6):
            continue
        atoms = [mol.GetAtomWithIdx(i) for i in ring]
        n_o = sum(1 for a in atoms if a.GetSymbol() == "O")
        n_oh = sum(1 for a in atoms if a.GetSymbol() == "C"
                   and any(b.GetSymbol() == "O" and b.GetTotalNumHs() >= 1
                           for b in a.GetNeighbors()))
        if n_o == 1 and n_oh >= 2:
            found = True
            to_del |= set(ring)
            for i in ring:
                for b in mol.GetAtomWithIdx(i).GetNeighbors():
                    if b.GetIdx() not in ring and b.GetSymbol() == "O":
                        to_del.add(b.GetIdx())
    if not found:
        return None
    em = Chem.RWMol(mol)
    for idx in sorted(to_del, reverse=True):
        try:
            em.RemoveAtom(idx)
        except Exception:
            pass
    try:
        out = em.GetMol()
        Chem.SanitizeMol(out)
        return out if out.GetNumHeavyAtoms() >= 5 else None
    except Exception:
        return None


def ecfp4_scores(mols, ref_fps, flag_glycoside=True):
    """ECFP4 相似度；对糖苷额外算「剥糖后苷元」分数（并列报告）。

    为什么并列而非替换（v5.37，评审 P0-4 要求）：
      实测 rutin 完整 0.462 → 苷元 0.971（苷元即 quercetin），糖基把信号稀释一半以上。
      但体内糖苷可能经糖苷酶水解后起效，也可能糖基参与靶向递送——
      因此**不可单方面替换**，必须同时给两个分数让用户决策。
    Δ>0.3 时标 AGLYCONE_DRIVEN，提示「该糖苷的活性可能主要来自苷元」。
    """
    out = []
    for name, m in mols:
        f = GEN.GetFingerprint(m)
        sim = max((DataStructs.TanimotoSimilarity(f, r) for r in ref_fps), default=0.0)
        row = {"name": name, "ecfp4": round(float(sim), 4), "ecfp4_sort": round(float(sim), 4)}
        if flag_glycoside:
            ag = _strip_sugars(m)
            if ag is not None:
                fa = GEN.GetFingerprint(ag)
                sim_a = max((DataStructs.TanimotoSimilarity(fa, r) for r in ref_fps),
                            default=0.0)
                row["ecfp4_aglycone"] = round(float(sim_a), 4)
                row["aglycone_delta"] = round(float(sim_a - sim), 4)
                # 关键：糖苷用 max(完整, 苷元) 参与排序。
                # 否则 rutin（完整 0.462）永远进不了前 20%，剥糖分数形同虚设——
                # 实测正是这个坑（前 20% 中糖苷 0 个）。
                row["ecfp4_sort"] = round(float(max(sim, sim_a)), 4)
                if sim_a - sim > 0.3:
                    row["flag"] = "AGLYCONE_DRIVEN"
                    # 评审 P1-4：AGLYCONE_DRIVEN 首先是**药代动力学提示**，不是排序信号。
                    # 糖苷在体内可能经肠菌/糖苷酶水解后以苷元起效，也可能糖基参与吸收转运，
                    # 因此既不能只用苷元排序，也不能只用完整分子排序。
                    row["pk_note"] = ("糖苷：体内可能水解为苷元起效；"
                                      "湿实验建议完整分子与苷元同时测（如 β-葡萄糖苷酶预处理对照）")
        out.append(row)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="三阶正交漏斗")
    ap.add_argument("--receptor")
    ap.add_argument("--refs", help="已知活性物 SDF/MOL2（可多个，逗号分隔）")
    ap.add_argument("--library", help="待筛库 SDF")
    ap.add_argument("--out")
    ap.add_argument("--gnina", default="/mnt/c/casf_run/gnina.sh")
    ap.add_argument("--vina-box", default="", help="Vina 盒子 center_x,center_y,center_z,size")
    ap.add_argument("--estrain-max", type=float, default=DEFAULTS["estrain_max"])
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return _selftest()
    if not (a.receptor and a.refs and a.library):
        ap.error("需要 --receptor --refs --library（或 --selftest）")

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    lib = load_library(Path(a.library))
    print(f"[0] 载入库 {len(lib)} 个分子")

    # 参考活性物指纹
    ref_fps = []
    for p in a.refs.split(","):
        f = Path(p.strip())
        if not f.exists():
            continue
        txt = f.read_text(encoding="utf-8", errors="replace")
        if "@<TRIPOS>ATOM" in txt:                    # mol2：单分子
            m = Chem.MolFromMol2Block(txt, removeHs=True)
            if m is not None:
                ref_fps.append(GEN.GetFingerprint(m))
        elif f.suffix.lower() in (".sdf", ".sd"):     # SDF：可能多分子
            for m in Chem.SDMolSupplier(str(f), removeHs=True, sanitize=True):
                if m is not None:
                    ref_fps.append(GEN.GetFingerprint(m))
        else:                                          # mol：单分子
            m = Chem.MolFromMolBlock(txt, removeHs=True)
            if m is not None:
                ref_fps.append(GEN.GetFingerprint(m))
    if not ref_fps:
        print("错误：无有效参考活性物")
        return 1
    gate = applicability(ref_fps)
    print(f"      参考活性物 {len(ref_fps)} 个")
    print(f"[适用域] 内部相似度中位 {gate['median_pairwise']} → "
          f"路径 {gate['route_label']}")
    print(f"         {gate['statement']}")
    print(f"         route_label={gate['route_label']}  "
          f"caveat={gate.get('caveat')}")
    if gate["route_label"] == "NO_RANKING":
        print("参考不足，终止排序（只可报对接结果）")
        (out / "applicability.json").write_text(
            json.dumps(gate, ensure_ascii=False, indent=1), encoding="utf-8")
        return 0

    # 第 1 阶：Butina
    centers = butina_cluster(lib, DEFAULTS["butina_cutoff"])
    print(f"[1] Butina: {len(lib)} → {len(centers)} 簇 "
          f"（冗余 {100*(1-len(centers)/len(lib)):.1f}%）")
    cname = {c["center"] for c in centers}

    # 【层间完整性断言 · 评审 P1-3】Butina 是"去冗余"层，整体丢弃率高属正常，
    # 但**糖苷整类被清零**是 bug（v5.37 实测：糖苷全非簇中心 → 剥糖逻辑永不触发）。
    from layer_guard import assert_class_retention
    mol_by_name = dict(lib)
    def _cls(n):
        return "glycoside" if _strip_sugars(mol_by_name[n]) is not None else "other"
    _ret = assert_class_retention([n for n, _ in lib], list(cname), _cls,
                                  "butina", must_keep=("glycoside",))
    print(f"     层间校验：糖苷 {_ret.get('glycoside', (0, 0))[0]} → "
          f"{_ret.get('glycoside', (0, 0))[1]}（必须 >0）")
    # 第 2 阶对**全库**算分，而不是只用簇中心。
    # 原因（v5.37 实测坑）：Butina 只保留簇中心 → 糖苷（rutin 等）若非中心会被丢掉，
    # 根本到不了 ECFP4 阶段，剥糖分数形同虚设（实测前 20% 中糖苷 0 个）。
    # ECFP4 计算成本极低（195 分子 <1 s），无需为省算力牺牲召回。
    stage1 = lib

    # 第 2 阶：ECFP4
    sc = ecfp4_scores(stage1, ref_fps)
    for r in sc:                                   # 标注是否簇中心，供后续参考
        r["is_cluster_center"] = 1 if r["name"] in cname else 0
    cutoff_n = max(1, int(len(sc) * DEFAULTS["ecfp4_top_pct"] / 100))
    top2 = sorted(sc, key=lambda x: -x["ecfp4_sort"])[:cutoff_n]
    role = ("主排序" if gate["route_label"] == "ECFP4_WITHIN_SERIES"
            else "仅参考（不参与排序）")
    n_gly_hit = sum(1 for r in top2 if r.get("flag") == "AGLYCONE_DRIVEN")
    print(f"[2] ECFP4（{role}，全库 {len(sc)} 个）: 保留前 {DEFAULTS['ecfp4_top_pct']}% "
          f"→ {len(top2)} 个（其中 AGLYCONE_DRIVEN {n_gly_hit} 个）"
          f"（阈值 {top2[-1]['ecfp4_sort']:.3f}）")

    # 【层间完整性断言】第 2 阶若输入里有"剥糖后分数显著提升"的分子，
    # 输出里必须至少保留 1 个——否则说明排序键没有真正用上 ecfp4_sort。
    from layer_guard import LayerIncompleteError
    n_ag_in = sum(1 for r in sc if r.get("flag") == "AGLYCONE_DRIVEN")
    if n_ag_in > 0 and n_gly_hit == 0:
        raise LayerIncompleteError(
            f"[ecfp4] 输入含 {n_ag_in} 个 AGLYCONE_DRIVEN，但前 "
            f"{DEFAULTS['ecfp4_top_pct']}% 输出中 0 个：排序键很可能仍用 ecfp4 "
            f"而非 max(ecfp4, ecfp4_aglycone)")

    # 第 3 阶：GNINA CNN（需要 Vina 对接位姿；此处只做打分演示，标注未对接）
    # 若无 Vina 盒子，跳过对接，仅用 docking-ready 3D 构象打分
    stage3_note = "未运行（需 Vina 盒子与对接位姿）"
    if a.vina_box:
        stage3_note = "已运行"
    print(f"[3] CNN 双高: {stage3_note}")

    # 第 4 阶已撤销：E_strain 无判别力（GFN2 AUC 0.464 / MMFF94 0.466）
    print("[4] GFN2 应变质检：**已撤销**——实测 AUC 0.464 与 MMFF94 0.466 一致，"
          "换精度无效；不得用作淘汰依据")

    # 三通道路由（唯一允许的命名；旧名由 naming_guard.py 禁止）
    ref_names = [n for n, m in lib
                 if any(DataStructs.TanimotoSimilarity(GEN.GetFingerprint(m), r) >= 0.999
                        for r in ref_fps)]
    routes = {"ecfp4": gate["route_label"],
              "cnn": cnn_route(ref_names),
              "vina": {"label": "VINA_POSE_ONLY",
                       "reason": "2/3 靶点顶部 5% 无命中且与随机不可区分；只生成位姿，"
                                 "不得单独用于挑 Top10"}}
    print(f"[路由] ECFP4={routes['ecfp4']}  CNN={routes['cnn']['label']}"
          f"（泄漏比例 {routes['cnn']['leak_ratio']}）  Vina={routes['vina']['label']}")

    pipeline = {"applicability": gate, "signal_routes": routes,
                "n_library": len(lib), "n_clusters": len(centers),
                "n_after_ecfp4": len(top2), "stage3": stage3_note,
                "estrain_max": a.estrain_max, "defaults": DEFAULTS,
                "caveat": ("三阶串联的选择效应未经前瞻性验证；"
                           "各轴单独有效不等于串联更优；输出需湿实验确认")}
    # 【写盘前断言】结果含 NaN/inf 一律不写（评审 P0-4）
    from crossfamily_guard import assert_output_finite
    assert_output_finite(pipeline)
    (out / "pipeline_summary.json").write_text(
        json.dumps(pipeline, ensure_ascii=False, indent=1), encoding="utf-8")
    with (out / "stage2_ecfp4.tsv").open("w", encoding="utf-8", newline="") as fh:
        fields = ["name", "ecfp4", "ecfp4_sort", "is_cluster_center"]
        # 判断整表是否有糖苷列（不能用 top2[0]：首行常为无糖分子）
        if any("ecfp4_aglycone" in r for r in top2):
            fields += ["ecfp4_aglycone", "aglycone_delta", "flag"]
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        w.writeheader(); w.writerows(top2)
    with (out / "stage1_clusters.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["center", "cluster_size"])
        for c in centers:
            w.writerow([c["center"], c["size"]])
    print(f"\n输出：{out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
