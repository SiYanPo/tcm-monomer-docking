#!/usr/bin/env python
"""中药相关靶点的库内富集测试（替代 CASF 靶点）。

为什么换靶点：CASF 靶点与中药库化学空间几乎不重叠（ECFP4 相似度中位 0.118），
在此评估只是"相对最像"的空转。真实检验必须在**有中药活性物报道的靶点**上做。

方法（零下载）：利用"已知中药活性物大多已在我们 195 库中"这一事实，
做库内 retrospective enrichment：
  阳性 = 该靶点文献报道的中药活性物（在库内）
  阴性 = 库内其余分子（假定非活性，需标注此假设的局限）
  分数 = 与阳性集（留一法）的 ECFP4 最大相似度
  指标 = AUC / EF5% / EF10% / BEDROC

靶点-活性物映射依据：公开文献报道的中药成分体外活性
（COX-2/EGFR/PI3K-Akt/NF-κB 是最常被报道的四条通路）。

**诚实边界（两条，都会影响结论强度）**：
1. 库内其余分子并非确证非活性，故 EF 会低估（若其中有未知活性物）；
2. **库内富集本身有循环论证风险**：参考集与阳性集重合时，EF 只证明"同类彼此相似"。
   **必须用 `holdout_enrichment.py` 做分层留出验证**（参考集与盲测阳性分离），
   否则 EF 数字不能对外声称"可预测活性"。
   EGFR 实测：循环基线 9.75 → 留出 9.75（CI[6.63,12.87]），证明可迁移；
   COX-2 留出 CI 下界为 0，**不显著**。

用法：python tcm_target_enrichment.py [--out json]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
DATA = Path("G:/Work Buddy/本地文件/2026-11-16-21-31-31/datasets")
LIB = Path("C:/casf_run/tcm_library/standardized/tcm_library_2d.sdf")

# 靶点 → 文献报道的中药活性物（名称须与库内 _Name 一致）
TARGET_MAP = {
    # ⚠️ 只放**单一蛋白质靶点**。通路名（如 "PI3K-Akt"、"NF-κB"）不是靶点名：
    #    前者含 8 个 PI3K 亚型 + 3 个 AKT + mTORC；后者是转录因子家族、
    #    本身无催化口袋（"抑制剂"实际作用于上游 IKK/NEMO）。
    #    用通路名建参考集，阳性分子分散在结构完全不同的位点，ECFP4/CNN 都学不到模式
    #    （实测：PI3K-Akt AUC 0.534、NF-κB 0.595，曾误归因于"参考集异质"）。
    # ⚠️ 库内**没有 curcumin**：只有 curcumol（姜黄醇，C15 倍半萜，与姜黄素 C21 二苯庚烷
    #    结构完全不同）。此前 TARGET_MAP 把 curcumin 列为阳性 → 每次运行都打印
    #    "缺 curcumin" 但被忽略，导致文档一直写"9 个阳性"，实际只有 8 个。
    #    v5.39.1 起删除该条目，并用 KNOWN_ABSENT 白名单 + 断言防止同类错误。
    "EGFR": {
        "pdb": "1M17",
        "family": "EGFR 酪氨酸激酶域（单一位点）",
        "actives": ["quercetin", "luteolin", "resveratrol",
                    "EGCG", "emodin", "apigenin", "kaempferol", "genistein"],
        "note": "黄酮类 EGFR 抑制报道最多；留出验证 EF5=9.75 CI[6.63,12.87] 可迁移",
    },
    "COX-2": {
        "pdb": "5KIR",
        "family": "环氧合酶-2（单一位点）",
        "actives": ["berberine", "baicalin", "baicalein", "quercetin", "luteolin",
                    "apigenin", "resveratrol", "emodin", "wogonin"],
        "note": "抗炎机制经典报道；留出 CI 下界 0 → 富集不显著（类别跨度过大）",
    },
    "VEGFR2": {
        "pdb": "4ASD",
        "family": "KDR/VEGFR2 激酶域（单一位点）",
        "actives": ["quercetin", "emodin", "resveratrol", "luteolin",
                    "apigenin", "kaempferol", "genistein"],
        "note": "留出验证 EF5=11.88 CI[7.92,19.20] 可迁移",
    },
    "CDK2": {
        "pdb": "1HCK",
        "family": "细胞周期蛋白依赖性激酶 2（单一位点）",
        "actives": ["quercetin", "luteolin", "apigenin", "kaempferol", "genistein",
                    "resveratrol"],
        "note": "留出验证 EF5=13.00 CI[9.85,19.50] 可迁移",
    },
}

def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    s = np.concatenate([pos, neg])
    o = s.argsort().argsort().astype(float)
    u, inv, c = np.unique(s, return_inverse=True, return_counts=True)
    for i, cc in enumerate(c):
        if cc > 1:
            o[inv == i] = o[inv == i].mean()
    r = o[:len(pos)].sum()
    return float((r - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def ef(pos, neg, frac):
    n = len(pos) + len(neg); ra = len(pos)
    if ra == 0: return float("nan")
    k = max(1, int(np.ceil(frac * n)))
    y = np.concatenate([pos, neg]); a = np.concatenate([np.ones(ra), np.zeros(len(neg))])
    top = a[np.argsort(-y, kind="stable")][:k].sum()
    return float((top / k) / (ra / n))


def bedroc(pos, neg, alpha=20.0):
    n = len(pos) + len(neg); ra = len(pos)
    y = np.concatenate([pos, neg]); a = np.concatenate([np.ones(ra), np.zeros(len(neg))])
    ranks = np.where(a[np.argsort(-y, kind="stable")] == 1)[0] + 1
    s = np.sum(np.exp(-alpha * ranks / n))
    mx = np.sum(np.exp(-alpha * np.arange(1, ra + 1) / n))
    mn = np.sum(np.exp(-alpha * np.arange(n - ra + 1, n + 1) / n))
    return float((s - mn) / (mx - mn)) if mx > mn else float("nan")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args(argv)

    lib = {}
    for m in Chem.SDMolSupplier(str(LIB), removeHs=True, sanitize=True):
        if m is None:
            continue
        nm = m.GetProp("_Name") if m.HasProp("_Name") else "?"
        lib[nm] = GEN.GetFingerprint(m)
    print(f"中药库 {len(lib)} 个分子\n")

    results = {}
    print(f"{'target':10} {'阳性':>4} {'库内':>4} {'AUC':>6} {'EF5%':>6} {'EF10%':>6} {'BEDROC':>7} {'命中@前10':>9}")
    for tname, spec in TARGET_MAP.items():
        names = [n for n in spec["actives"] if n in lib]
        missing = [n for n in spec["actives"] if n not in lib]
        # 【硬门禁】参考集名字写错会静默丢阳性。只允许白名单内的已知缺失。
        KNOWN_ABSENT = {
            "curcumin": "库内无 curcumin（仅 curcumol，不同化合物）",
        }
        unexpected = [n for n in missing if n not in KNOWN_ABSENT]
        if unexpected:
            raise ValueError(
                f"[{tname}] 参考集含库内不存在的分子 {unexpected}（非白名单）："
                f"会导致阳性被静默丢弃，EF 与百分位全部失真。"
                f"请核对 _Name 或加入 KNOWN_ABSENT 并说明理由。")
        if len(names) < 3:
            print(f"{tname:10} 阳性不足（找到 {names}，缺 {missing}）")
            continue
        fps = {n: lib[n] for n in names}
        # 每个分子的分数 = 与阳性集（留一法）的最大相似度
        scores = {}
        for nm, f in lib.items():
            others = [v for k, v in fps.items() if k != nm] if nm in fps else list(fps.values())
            if not others:
                continue
            scores[nm] = max(DataStructs.TanimotoSimilarity(f, o) for o in others)
        pos = np.array([scores[n] for n in names if n in scores])
        neg = np.array([s for nm, s in scores.items() if nm not in names])
        if len(pos) == 0 or len(neg) == 0:
            continue
        k10 = max(1, int(np.ceil(0.10 * (len(pos) + len(neg)))))
        sc = np.concatenate([pos, neg])
        lab = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
        hits10 = int(lab[np.argsort(-sc, kind="stable")][:k10].sum())
        r = {"n_active": len(pos), "n_library": len(scores),
             "auc": round(auc(pos, neg), 3), "ef5": round(ef(pos, neg, 0.05), 2),
             "ef10": round(ef(pos, neg, 0.10), 2), "bedroc": round(bedroc(pos, neg), 3),
             "hits_top10pct": hits10, "n_top10pct": k10,
             "pdb": spec["pdb"], "note": spec["note"], "missing": missing}
        results[tname] = r
        print(f"{tname:10} {len(pos):>4} {len(scores):>4} {r['auc']:>6.3f} {r['ef5']:>6.2f} "
              f"{r['ef10']:>6.2f} {r['bedroc']:>7.3f} {hits10:>4}/{k10:<4}")

    if results:
        ok = {k: v for k, v in results.items() if v["ef5"] > 5}
        print(f"\nEF5% > 5 的靶点：{list(ok) if ok else '无'}")
        print("判据：EF5%>5 说明前 5% 富集 5 倍以上，漏斗才配说「能挑分子」")
        caveat = ("阳性=文献报道的中药活性物（库内）；阴性=库内其余分子（假定非活性，"
                  "可能含未知活性物 → EF 偏低）。这是库内富集，非真诱饵富集。")
        print(f"\n诚实边界：{caveat}")
        if a.out:
            Path(a.out).write_text(json.dumps(
                {"targets": results, "caveat": caveat,
                 "target_map": {k: {"pdb": v["pdb"], "actives": v["actives"],
                                    "note": v["note"]} for k, v in TARGET_MAP.items()}},
                ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"已存 {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
