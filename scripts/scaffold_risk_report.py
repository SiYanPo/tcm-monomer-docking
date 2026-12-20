#!/usr/bin/env python
"""骨架风险报告（实战模块 M3，v5.52）。

用途：把 §4.s.4 的机制（头部假阳性主要是**同骨架、异取代基**的类似物）变成用户可自查的诊断。
两条输出：① 你的阳性集骨架集中度；② 若买了 Top-N 且不控骨架，预期的假阳性构成。
可选：喂入实验结果（真/假阳性标签），检验"假阳性是否主要是骨架类似物"这条预测。

输入：
  --library   库文件（sdf 或 smi）
  --actives   阳性名（逗号分隔）
  --topn      采购规模（默认 5）
  --feedback  可选：实验结果 JSON，形如
              {"purchased": ["name1","name2",...],
               "actives_confirmed": ["name1", ...]}
              给出后本脚本会算"假阳性中骨架类似物的比例"，用于证伪/支持机制。

判据（写死，避免事后改口径）：
  · 若假阳性 ≥2 个且其中骨架类似物占比 ≥2/3 → 预测得到支持；
  · 若假阳性中骨架类似物占比 <1/3 → 预测被证伪，skill 的"强制覆盖骨架"规则失去依据；
  · 其余 → 样本不足，不下结论。

用法：
  python scaffold_risk_report.py --library <sdf> --actives a,b,c --topn 5
  python scaffold_risk_report.py ... --feedback feedback.json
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

RDLogger.DisableLog("rdApp.*")
DATA = Path("G:/Work Buddy/本地文件/2026-11-16-21-31-31/datasets")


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
            if line.strip() and not line.startswith("#"):
                tok = line.split()
                m = Chem.MolFromSmiles(tok[0])
                if m is not None:
                    lib[norm(tok[1] if len(tok) > 1 else f"mol{len(lib)}")] = m
    return lib


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", required=True)
    ap.add_argument("--actives", required=True)
    ap.add_argument("--topn", type=int, default=5)
    ap.add_argument("--feedback", default="")
    ap.add_argument("--out", default=str(DATA / "scaffold_risk_report.json"))
    a = ap.parse_args()

    lib = load_lib(Path(a.library))
    pos = [norm(x) for x in a.actives.split(",") if norm(x) in lib]
    if len(pos) < 3:
        print(f"[ERROR] 阳性仅 {len(pos)} 个")
        return 2
    pool = sorted(lib)
    fp = {k: GEN.GetFingerprint(lib[k]) for k in pool}
    scaf = {k: murcko(lib[k]) for k in pool}
    pos_scaf = {scaf[p] for p in pos}
    pos_fps = [fp[p] for p in pos]

    from collections import Counter
    cnt = Counter(scaf[p] for p in pos)
    dom, dom_n = cnt.most_common(1)[0]
    conc = round(dom_n / len(pos), 3)

    # Top-N（排除自匹配）
    sc = {}
    for k in pool:
        refs = [p for p in pos if p != k]
        sc[k] = max([DataStructs.TanimotoSimilarity(fp[k], fp[p]) for p in refs] or [0.0])
    top = sorted(pool, key=lambda k: -sc[k])[:a.topn]
    rows = []
    for k in top:
        rows.append({"name": lib[k].GetProp("_Name"),
                     "is_active": k in pos,
                     "scaffold": scaf[k],
                     "scaffold_shared_with_positive": scaf[k] in pos_scaf,
                     "max_sim_to_positive": round(sc[k], 3)})

    nonpos = [r for r in rows if not r["is_active"]]
    pred = ("如果不控骨架，Top-%d 中的非阳性槽位预计以**骨架类似物**为主"
            "（机制：最高相似箱非阳性槽位 83%% 为骨架类似物）；"
            "按骨架覆盖 ≥3 采购应降低假阳性率" % a.topn)

    out = {
        "positive_set": {"n_pos": len(pos), "dominant_scaffold": dom,
                         "dominant_fraction": conc,
                         "n_distinct_scaffolds": len(pos_scaf),
                         "verdict": ("HOMOGENEOUS_SINGLE_SERIES" if conc >= 0.5 else
                                     "MIXED_SCAFFOLDS" if conc < 0.3 else "PARTIALLY_CLUSTERED")},
        "topn_preview": rows,
        "nonpos_slots": len(nonpos),
        "nonpos_scaffold_shared": sum(1 for r in nonpos if r["scaffold_shared_with_positive"]),
        "prediction": pred,
        "why_it_matters": ("骨架集中度高 → Top-N 的非阳性槽位会被同骨架类似物占据，"
                           "采购清单的化学多样性被稀释；这是 ECFP4 头部判别的结构性质，"
                           "不是打分函数调参能消除的。"),
        "testable_in_experiment": ("买 Top-5 后测活性：若假阳性中骨架类似物占多数 → 机制成立；"
                                   "若假阳性为骨架无关分子 → 机制被证伪，"
                                   "'强制覆盖 ≥3 骨架'规则需撤回。"),
    }

    if a.feedback:
        fb = json.loads(Path(a.feedback).read_text(encoding="utf-8"))
        bought = [norm(x) for x in fb.get("purchased", [])]
        conf = {norm(x) for x in fb.get("actives_confirmed", [])}
        fpos = [b for b in bought if b not in conf and b in lib]
        fpos_scaf = [b for b in fpos if scaf[b] in pos_scaf]
        frac = round(len(fpos_scaf) / len(fpos), 3) if fpos else None
        verdict = ("PREDICTION_SUPPORTED" if (len(fpos) >= 2 and frac is not None and frac >= 2 / 3)
                   else "PREDICTION_FALSIFIED" if (len(fpos) >= 2 and frac is not None and frac < 1 / 3)
                   else "INSUFFICIENT_EVIDENCE")
        out["feedback_test"] = {"n_bought": len(bought), "n_false_positive": len(fpos),
                                "n_fp_scaffold_shared": len(fpos_scaf),
                                "fp_scaffold_shared_fraction": frac, "verdict": verdict}
        print(f"[feedback] 假阳性 {len(fpos)} 个，其中骨架类似物 {len(fpos_scaf)} 个 → {verdict}")

    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"阳性 {len(pos)} | 主导骨架占 {conc:.0%}（{out['positive_set']['verdict']}）| "
          f"Top-{a.topn} 非阳性槽位 {len(nonpos)} 个，其中骨架类似物 "
          f"{out['nonpos_scaffold_shared']} 个")
    print(f"[out] {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
