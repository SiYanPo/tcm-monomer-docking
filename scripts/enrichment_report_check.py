#!/usr/bin/env python
"""报告规范机检（REPORTING_CHECKLIST.md 的 1–7 条）。

两种用法：
  --build  从现有产物组装一份「富集报告束」（enrichment_report_bundle.json）
  校验     对报告束逐条检查，缺项即 rc=1

为什么需要「束」而不是直接扫论文：清单的每一条都对应一个**具体产物字段**，
把字段从一个地方抽出来组成束，才能保证「论文里写的」与「脚本算的」是同一个值。

用法：
  python enrichment_report_check.py --build --target EGFR
  python enrichment_report_check.py --bundle datasets/enrichment_report_bundle.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DATA = Path("G:/Work Buddy/本地文件/2026-11-16-21-31-31/datasets")

REQUIRED = [
    ("1 池构造", ["pool_construction"]),
    ("2 n_pos/topn", ["n_pos", "topn"]),
    ("3 ceiling", ["ceiling"]),
    ("4 归一化效率", ["efficiency"]),
    ("5 不确定度", ["uncertainty"]),
    ("6 自匹配口径", ["self_match_handling"]),
    ("7 打分层", ["scorer_family"]),
]


def load(name, default=None):
    p = DATA / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def build(target="EGFR"):
    ho = (load("holdout_validation.json", {}) or {}).get("targets", {}).get(target, {})
    dp = (load("tcm_dude_style_pool.json", {}) or {}).get("targets", {}).get(target, {})
    cs = (load("cross_scorer_gradient.json", {}) or {}).get("targets", {}).get(target, {})
    gr = (load("decoy_similarity_gradient_absolute.json", {}) or {}).get("targets", {}).get(target, {})
    rows = [b for b in (gr.get("bins") or []) if b.get("status") in ("OK", "LOW_N")]
    sims = [b["decoy_max_sim_median"] for b in rows]

    bundle = {
        "target": target,
        "pool_construction": {
            "decoy_rule": "library members (same chemical space) for the native pool; "
                          "ChEMBL lowest-max-Tanimoto for the matched control",
            "decoy_sim_median": round(float(sorted(sims)[len(sims) // 2]), 3) if sims else None,
            "decoy_sim_p90": round(float(sorted(sims)[int(len(sims) * 0.9)]), 3) if sims else None,
            "source": "tcm_dude_style_pool.json / decoy_similarity_gradient_absolute.json",
        },
        "n_pos": ho.get("design", {}).get("k_holdout") and dp.get("n_pos") or dp.get("n_pos"),
        "topn": (ho.get("design") or {}).get("topn"),
        "ceiling": ho.get("holdout_ceiling"),
        "efficiency": ho.get("top10_efficiency_vs_ceiling"),
        "uncertainty": {
            "method": "partition range" if not ho.get("ci_usable") else "block bootstrap",
            "partition_range": ho.get("top10_block_range"),
            "ci_usable": ho.get("ci_usable"),
            "coverage_cluster_robust": ((ho.get("hitrate_coverage") or {})
                                        .get("coverage_cluster_robust")),
            "coverage_block": (ho.get("hitrate_coverage") or {}).get("coverage_block"),
        },
        "self_match_handling": ho.get("self_match_handling"),
        "scorer_family": {
            "primary": "ECFP4 (2D fingerprint, max Tanimoto)",
            "cross_scorer": cs.get("kendall_tau_sim_vs_fill"),
            "engine": "RDKit Morgan radius=2, 2048 bit",
        },
        "notes": {
            "holdout_point_estimate": ho.get("top10_hit_rate"),
            "legacy_caliber_recorded": (ho.get("legacy_self_match") or {}).get("top10_hit_rate"),
            "warning": "legacy 值只作更正留痕，不得进正文",
        },
    }
    DATA.joinpath("enrichment_report_bundle.json").write_text(
        json.dumps(bundle, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[build] {DATA / 'enrichment_report_bundle.json'}")
    return bundle


def check(bundle):
    rows = []
    fails = 0
    for label, keys in REQUIRED:
        missing = [k for k in keys if bundle.get(k) in (None, {}, "")]
        ok = not missing
        fails += 0 if ok else 1
        rows.append({"item": label, "ok": ok, "missing": missing})
        print(f"  {'✓' if ok else '✗'} {label}" + ("" if ok else f"  缺：{missing}"))
    # 附加规则：ci_usable=false 时不确定度不得报成区间
    unc = bundle.get("uncertainty") or {}
    extra_ok, extra_msg = True, ""
    if unc.get("ci_usable") is False and unc.get("method", "").startswith("block"):
        extra_ok, extra_msg = False, "ci_usable=false 却声明用 block bootstrap"
        fails += 1
    if (unc.get("coverage_cluster_robust") or 1) < 0.95 and unc.get("ci_usable") is not False:
        extra_ok, extra_msg = False, "覆盖率 <0.95 却标 ci_usable=true"
        fails += 1
    print(f"  {'✓' if extra_ok else '✗'} 附加规则（区间使用与覆盖率一致）" +
          ("" if extra_ok else f"  {extra_msg}"))
    self_ok = bundle.get("self_match_handling") == "EXCLUDED_IN_REFERENCE_SCORING"
    print(f"  {'✓' if self_ok else '✗'} 附加规则（自匹配必须显式排除）")
    fails += 0 if self_ok else 1
    print(f"[verdict] rc={1 if fails else 0}（{len(REQUIRED) + 2 - fails}/{len(REQUIRED) + 2} 通过）")
    return 0 if not fails else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--target", default="EGFR")
    ap.add_argument("--bundle", default="")
    a = ap.parse_args()
    if a.build:
        b = build(a.target)
        return check(b)
    path = Path(a.bundle) if a.bundle else DATA / "enrichment_report_bundle.json"
    if not path.exists():
        print(f"[ERROR] 缺报告束：{path}（先跑 --build）")
        return 2
    return check(json.loads(path.read_text(encoding="utf-8")))


if __name__ == "__main__":
    raise SystemExit(main())
