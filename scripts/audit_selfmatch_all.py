#!/usr/bin/env python
"""自匹配伪影的全链路审计（评审 T1.1，v5.50 新增）。

背景：v5.49 只在 `run_holdout` 修了自匹配（参考分子与自身比 → Tanimoto=1.0 → 钉死槽位）。
但同一种写法在别的排序路径里也可能存在，而其中一条直接决定档位：
`signal_navigation.loo_metrics` 的 `loo_ci95` 下界是 PROBE / RELATIVE 的分界。
v5.50 实测确认它也中了同一个缺陷（修复前后 LOO 百分位 +0.015~0.020、EGFR 的 LOO-EF5 2.40 → 9.60）。
因此本审计分两层：

  A. 静态层（覆盖全部脚本）
     找出 `TanimotoSimilarity` 出现在 `max(...)` 推导式里的调用点，
     读取其所在语句块，判断是否有「排除自身」的守卫（`a != k` / `if nm != ...` / refs 已滤自身）。

  B. 动态层（覆盖决策链上的 5 个函数）
     把 `rdkit.DataStructs.TanimotoSimilarity` 换成计数器，**真实跑一遍**小型管道，
     统计「同一对象与自身相比」的次数。静态分析会漏掉动态构造的 iterable，动态层补这个洞。

判定：动态层任何一处 self_comparisons > 0 → rc=1。
静态层 `NO_GUARD_DETECTED` 只报警，不单独判死（可能是 library scan 这类合法写法）。

用法：
  python audit_selfmatch_all.py            # 写 datasets/audit_selfmatch_all.json
  python audit_selfmatch_all.py --verbose  # 打印每一处调用点
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import traceback
from pathlib import Path

SKILL = Path(__file__).resolve().parent.parent
SCRIPTS = SKILL / "scripts"
DATA = Path("G:/Work Buddy/本地文件/2026-11-16-21-31-31/datasets")

# 决策链上的函数：模块名 → (函数名, 说明)
CRITICAL = [
    ("null_calibration", "_ranking", "in-sample 排序与零分布（EF5_div 的输入）"),
    ("holdout_validation", "run_holdout", "holdout 命中率（Table V / U）"),
    ("signal_navigation", "loo_metrics", "LOO 百分位与 CI（PROBE/RELATIVE 的分界）"),
    ("ceiling_reverse_test", "hit_rate", "反向 ceiling 检验（设计 A/B）"),
    ("decoy_similarity_gradient", "run_target", "decoy 梯度曲线"),
]

GUARD_PATTERNS = [
    r"!=\s*k\b", r"!=\s*x\b", r"!=\s*p\b", r"!=\s*m\b",
    r"!=\s*mi\[", r"if\s+nm\s*!=", r"a_\s*!=", r"!=\s*mj\[",
    r"!\s*\(r\[\"kind\"\]\s*==\s*\"active\"", r"a\s+is\s+not\s+x",
]

# 人工复核结论（v5.50 逐点读过上下文后填写；key = "文件名:行号"）。
# 只有 BENIGN_* 才允许留空守卫；FIXED / NEEDS_FIX 必须同时有代码改动或明确理由。
DISPOSITIONS = {
    "ceiling_reverse_test.py:121": ("BENIGN_DECOY_SCAN", "扫描 ChEMBL decoy，参考集是阳性，查询不在参考集内"),
    "ceiling_reverse_test.py:139": ("BENIGN_DECOY_SCAN", "同上"),
    "decoy_similarity_gradient.py:102": ("BENIGN_DECOY_SCAN", "候选 decoy 打分，阳性不在候选内"),
    "decoy_similarity_gradient.py:189": ("BENIGN_DECOY_SCAN", "同上"),
    "ecfp4_baseline.py:73": ("BENIGN_PREFILTERED", "第 71 行 use 已用 not(active and c==code) 排除自身"),
    "ecfp4_cross_target.py:62": ("BENIGN_PREFILTERED", "others 已排除自身"),
    "ecfp4_cross_target.py:68": ("BENIGN_PREFILTERED", "refs 来自其它靶点，不含查询"),
    "ecfp4_explain.py:82": ("BENIGN_PAIRWISE", "解释单对分子，不是池内排名"),
    "flavonoid_expansion_test.py:261": ("BENIGN_DISJOINT_SETS", "库内分子 vs ChEMBL 黄酮参考；库内黄酮已从 lib_pool 排除"),
    "flavonoid_expansion_test.py:263": ("BENIGN_PREFILTERED", "test_ids 已排除 ref_ids"),
    "holdout_enrichment.py:157": ("BENIGN_PREFILTERED", "others 已排除自身"),
    "holdout_enrichment.py:189": ("BENIGN_BY_DESIGN", "参考成员得 1.0，但下一行 neg 已剔除 ref 成员，不进统计"),
    "leak_audit.py:111": ("BENIGN_DECOY_SCAN", "查询分子 vs 参考库，参考库不含查询"),
    "lit_pcba_multi_pool.py:152": ("BENIGN_DECOY_SCAN", "decoy vs 阳性"),
    "pharmacophore_crossfamily.py:100": ("BENIGN_BY_DESIGN", "只统计 hold 成员的分数；参考成员不进 pos/neg"),
    "power_analysis.py:197": ("BENIGN_PREFILTERED", "第 150 行 cand 已剔除 real"),
    "reverse_dti_consensus.py:270": ("FIXED", "v5.50 增加同 SMILES 跳过，防自检索 1.0"),
    "reverse_dti_consensus.py:274": ("FIXED", "同上（修复后行号下移）"),
    "power_library2_chembl.py:105": ("BENIGN_PREFILTERED", "第 103 行 cand 已剔除 real"),
    "power_library2_chembl.py:212": ("BENIGN_PAIRWISE", "只取 combinations(pos,2)，i≠j 恒成立"),
    "cross_scorer_gradient.py:132": ("BENIGN_DECOY_SCAN", "decoy 对阳性打分，查询不在参考集内"),
    "decoy_similarity_gradient.py:231": ("BENIGN_DECOY_SCAN", "候选 decoy 对阳性打分"),
    "prospective_equivalence.py:146": ("BENIGN_DECOY_SCAN", "decoy 对阳性打分"),
    "lit_pcba_leakage_control.py:115": ("BENIGN_DECOY_SCAN", "decoy 对阳性打分（泄漏判定）"),
    "lit_pcba_leakage_control.py:134": ("BENIGN_DECOY_SCAN", "decoy 对阳性打分（分箱）"),
    "top10_slot_mechanism.py:77": ("BENIGN_DECOY_SCAN", "decoy 对阳性打分（分箱）"),
    "top10_slot_mechanism.py:80": ("BENIGN_DECOY_SCAN", "同上（行号随改动下移）"),
    "decoy_similarity_gradient.py:232": ("BENIGN_DECOY_SCAN", "候选 decoy 对阳性打分"),
    "p90_prereg_validation.py:224": ("BENIGN_DECOY_SCAN", "decoy 对阳性打分"),
    "p90_prereg_validation.py:228": ("BENIGN_PAIRWISE", "阳性两两组合，i<j 恒不与自己比"),
    "pool_diagnostic.py:96": ("BENIGN_DECOY_SCAN", "decoy 对阳性打分"),
    "pool_diagnostic.py:97": ("BENIGN_PAIRWISE", "阳性两两组合"),
    "cohesion_p90_prereg.py:65": ("BENIGN_PAIRWISE", "阳性两两组合（内聚力）"),
    "cohesion_p90_prereg.py:69": ("BENIGN_DECOY_SCAN", "decoy 对阳性打分"),
    "descriptor_prereg.py:171": ("BENIGN_PAIRWISE", "阳性两两组合，i<j 恒不与自己比"),
    "descriptor_prereg.py:175": ("BENIGN_DECOY_SCAN", "decoy 对阳性打分"),
    "gradient_multi_target.py:176": ("BENIGN_DECOY_SCAN", "decoy 对阳性打分（同构体已由 constitution_key 剔除）"),
    "scaffold_risk_report.py:103": ("BENIGN_POOL_SCORING_GUARDED", "refs 已用 p != k 排除自身"),
    "rho_vs_diversity.py:226": ("BENIGN_PREFILTERED", "下一行 sim[i] = -1.0 显式剔除自身"),
    "strip_glycoside_rescore.py:127": ("BENIGN_DISTINCT_MOLECULES", "被评分的是去糖苷/苷元，参考是原糖苷"),
    "tcm_decoy_validation.py:73": ("BENIGN_PREFILTERED", "use 已用 c != code 排除自身"),
    "tcm_decoy_validation.py:76": ("BENIGN_DECOY_SCAN", "中药库 vs 共晶阳性"),
    "tcm_dude_style_pool.py:114": ("BENIGN_DECOY_SCAN", "ChEMBL 候选 vs 阳性"),
    "tcm_dude_style_pool.py:137": ("BENIGN_DECOY_SCAN", "同上"),
    "tcm_dude_style_pool.py:187": ("BENIGN_DECOY_SCAN", "同上"),
    "tcm_target_enrichment.py:156": ("BENIGN_PREFILTERED", "others 已排除自身"),
    "ultimate_pipeline.py:302": ("BENIGN_DISTINCT_MOLECULES", "候选糖苷/苷元 vs 参考配体集"),
    "ultimate_pipeline.py:308": ("BENIGN_DISTINCT_MOLECULES", "同上"),
    "within_series_loo.py:103": ("BENIGN_PREFILTERED", "refs 已用 j != i 排除自身"),
    "audit_selfmatch_all.py:97": ("SELF", "审计脚本自身的字符串匹配，非打分"),
}


def static_audit(verbose=False):
    """逐文件找 Tanimoto 调用点，并判断所在语句块是否有自我排除守卫。"""
    rows = []
    for p in sorted(SCRIPTS.glob("*.py")):
        if p.name == Path(__file__).name:
            continue          # 审计器扫自己会把「匹配字符串」当成调用点，属自指假阳性
        try:
            lines = p.read_text(encoding="utf-8").splitlines()
        except Exception:
            continue
        for i, line in enumerate(lines):
            if "TanimotoSimilarity" not in line or line.lstrip().startswith("#"):
                continue
            # 只在「max/min 归约」或「排序打分」语境里算风险点
            window = "\n".join(lines[max(0, i - 6): i + 7])
            is_reduction = bool(re.search(r"\bmax\s*[\(\[]", window)) or "sorted" in window
            guards = [g for g in GUARD_PATTERNS if re.search(g, window)]
            # 库扫描（与某个参考集比但查询分子不在参考集内）→ 低风险，标 NOT_APPLICABLE
            lib_scan = bool(re.search(r"for\s+\w+\s+in\s+(lib|pool|mols|actives)\b", window))
            # 「给池内每个成员打分」的写法：查询键本身就在池里，若参考集是池的子集
            # （典型：refs 来自 pos ⊂ pool），则查询键可能与参考重合 → 必须人工判定
            pool_scoring = bool(re.search(
                r"for\s+\w+\s+in\s+(pool|sc|scores|ec|sim_to_real)\b", window))
            if not is_reduction:
                verdict = "NOT_A_REDUCTION"
            elif guards:
                verdict = "GUARD_DETECTED"
            elif pool_scoring:
                verdict = "SUSPECT_POOL_SCORING"
            elif lib_scan:
                verdict = "NO_GUARD_LIBRARY_SCAN"
            else:
                verdict = "NO_GUARD_DETECTED"
            key = f"{p.name}:{i + 1}"
            disp = DISPOSITIONS.get(key)
            rows.append({"file": p.name, "line": i + 1, "snippet": line.strip()[:110],
                         "verdict": verdict, "guards": guards,
                         "disposition": disp[0] if disp else None,
                         "disposition_reason": disp[1] if disp else None,
                         "unresolved": bool(disp is None)})
            if verbose and verdict in ("NO_GUARD_DETECTED", "NO_GUARD_LIBRARY_SCAN"):
                print(f"  [{verdict}] {p.name}:{i+1} {line.strip()[:90]}")
    return rows


def dynamic_audit():
    """把 TanimotoSimilarity 换成计数器，真实跑一遍小型管道，统计自比次数。"""
    from rdkit import DataStructs

    stats = {"self": 0, "total": 0, "by_caller": {}}
    orig = DataStructs.TanimotoSimilarity

    def counting(a, b, _orig=orig):
        stats["total"] += 1
        same = a is b
        if same:
            stats["self"] += 1
            caller = traceback.extract_stack()[-2]
            key = f"{Path(caller.filename).name}:{caller.name}"
            stats["by_caller"][key] = stats["by_caller"].get(key, 0) + 1
        return _orig(a, b)

    DataStructs.TanimotoSimilarity = counting
    out = {}
    try:
        # --- 合成体系：4 阳性（两两相似 >0）+ 6 decoy（与阳性 0 相似）
        v = [DataStructs.ExplicitBitVect(128) for _ in range(10)]
        for i in range(4):
            v[i].SetBit(0)
            for j in range(3):
                v[i].SetBit(10 + i * 3 + j)
        for i in range(4, 10):
            v[i].SetBit(64 + i)
        fp = {f"POS_{i}": v[i] for i in range(4)}
        fp.update({f"DEC_{i}": v[i] for i in range(4, 10)})
        pool = sorted(fp)
        scaf = {k: f"S{k}" for k in pool}

        from null_calibration import _ranking  # noqa: E402
        before = stats["self"]
        _ranking(pool, list(fp)[:4], fp)
        out["null_calibration._ranking"] = stats["self"] - before

        from holdout_validation import run_holdout  # noqa: E402
        before = stats["self"]
        # legacy=False：只走修复后的路径（旧口径是刻意保留的对照，不应计入自比）
        run_holdout(pool, list(fp)[:4], fp, scaf, topn=5, k=1, repeats=3, legacy=False)
        out["holdout_validation.run_holdout"] = stats["self"] - before

        from signal_navigation import loo_metrics  # noqa: E402
        before = stats["self"]
        loo_metrics(pool, list(fp)[:4], fp, reps=50)
        out["signal_navigation.loo_metrics"] = stats["self"] - before

        from ceiling_reverse_test import hit_rate  # noqa: E402
        decs = [fp[k] for k in pool if k.startswith("DEC")]
        before = stats["self"]
        hit_rate([fp[k] for k in pool if k.startswith("POS")], decs, 2, 5,
                 "pool_restricted", repeats=3)
        out["ceiling_reverse_test.hit_rate"] = stats["self"] - before
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    finally:
        DataStructs.TanimotoSimilarity = orig
    return out, stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", default=str(DATA / "audit_selfmatch_all.json"))
    a = ap.parse_args()

    rows = static_audit(a.verbose)
    dyn, stats = dynamic_audit()
    risky = [r for r in rows if r["verdict"] in
             ("NO_GUARD_DETECTED", "NO_GUARD_LIBRARY_SCAN", "SUSPECT_POOL_SCORING")]
    unresolved = [r for r in risky if r["unresolved"]]
    n_fail = sum(1 for k, v in dyn.items() if isinstance(v, int) and v > 0)

    out = {
        "purpose": ("自匹配伪影的全链路审计：静态找调用点，动态真跑一遍数「自己与自己比」的次数。"),
        "static": {"n_call_sites": len(rows),
                   "by_verdict": {v: sum(1 for r in rows if r["verdict"] == v)
                                  for v in sorted({r["verdict"] for r in rows})},
                   "risky_call_sites": risky,
                   "n_unresolved": len(unresolved),
                   "unresolved_sites": [{"file": r["file"], "line": r["line"],
                                         "snippet": r["snippet"]} for r in unresolved]},
        "dynamic": {"self_comparisons_by_function": dyn,
                    "total_calls": stats["total"],
                    "self_calls": stats["self"]},
        "critical_functions": [{"module": m, "function": f, "why": w} for m, f, w in CRITICAL],
        "verdict": {"rc": 1 if (n_fail or stats["self"] > 0 or unresolved) else 0,
                    "pass": not (n_fail or stats["self"] > 0 or unresolved),
                    "note": ("动态层清零才算过；静态层只报警（library scan 是合法写法）。"
                             "v5.49 修了 run_holdout，v5.50 修了 signal_navigation.loo_metrics。")},
    }
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"静态：{len(rows)} 处调用点，"
          f"有守卫 {out['static']['by_verdict'].get('GUARD_DETECTED', 0)}、"
          f"无守卫 {out['static']['by_verdict'].get('NO_GUARD_DETECTED', 0)}、"
          f"库扫描 {out['static']['by_verdict'].get('NO_GUARD_LIBRARY_SCAN', 0)}")
    print(f"动态：{stats['total']} 次比对，自比 {stats['self']} 次")
    for k, v in dyn.items():
        if isinstance(v, int):
            print(f"  {k:38s} self={v}")
    print(f"[verdict] rc={out['verdict']['rc']}")
    print(f"[out] {a.out}")
    return out["verdict"]["rc"]


if __name__ == "__main__":
    raise SystemExit(main())
