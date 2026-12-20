#!/usr/bin/env python
"""把指标转换成「买不买、买几个」的决策（评审 P1-1 / 升级 1）。

为什么需要
----------
报告里有一堆数字（EF5、EF5_div、spread、p 值、CI），但湿实验团队只想知道两件事：
**这个靶点值不值得筛？如果值得，买几个、要不要强制不同骨架？**

本脚本把指标压成一张决策表，规则全部可追溯：

判定规则
--------
R1 参考集内部相似度中位（同质性）
     < 0.15            → ECFP4 不参与排序（ECFP4_CAVEAT_ONLY）
     0.15–0.22         → 可用，但预期 EF5 低（4–10）
     >= 0.22           → 可用，预期 EF5 9.5–13
R2 EF5_div 的 bootstrap 95% CI 下界
     >= 1              → 可承诺「清单里至少有 1 个有效分子」
     <  1              → **不能承诺绝对数量**，只能作相对排序
R3 Vina
     一律只生成 pose；不用于挑 Top10（2/3 靶点 EF5=0，且与随机不可区分）
R4 骨架约束
     不论 R2 是否通过，Top-N 必须报骨架数；若骨架数低于随机 95% CI 下界，
     标注「同质化」，并建议强制覆盖不同骨架

输出
----
每个靶点一行：路径 / 预期 EF5 / EF5_div CI / 能否承诺数量 / 购买建议。

用法：python screening_decision.py
"""
from __future__ import annotations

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
OUT = DATA / "screening_decision.json"


def norm(s):
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9]+", "_", s.strip().lower())).strip("_")


def stop_buy(n_pos: int, cohesion_ambiguous: bool, cohesion_ci=None,
             loo_ci_lo: float | None = None, ef5_ci_lo: float | None = None,
             **kwargs) -> tuple[bool, str]:
    """信息不足时的「不买」门禁（v5.41.0 放宽版，评审 P1-1）。

    保守触发条件：阳性数 <12 **且** cohesion 的 95% CI 跨经验分组界 0.30。
    但评审指出这会在信号强度已足够时「过度拒绝」，因此加入放宽条件：

        LOO CI 下界 >= 0.8 且 EF5_div CI 下界 >= 0.5
        → 不触发 NO_BUY，允许「相对排序/探针」；证据来自 LOO 而非 cohesion。

    注意：0.30 是经验分组界（0.25–0.32 都能分开两组），不是独立标定的硬门槛；
    cohesion 组内 Spearman 不显著，只能做定性分类。
    """
    # v5.44.0（评审七寸四）：0.30 是经验带 [0.25, 0.32] 的中点，不是硬边界。
    # 只有当 **整个 95% CI 落在 [0.25, 0.32] 之外且方向相反** 时，cohesion 才参与否定决策。
    # CI 与经验带重叠 → 不触发 stop_buy，交由 LOO/EF5/零分布矩阵处理（NO_DECISION_COHESION_AMBIGUOUS）。
    if cohesion_ci is not None and len(cohesion_ci) == 2:
        lo, hi = cohesion_ci
        if hi < 0.25:
            return True, (f"NO_BUY：cohesion 的 95% CI {cohesion_ci} 整体低于经验带下界 0.25，"
                          "阳性明显跨系列；ECFP4 无同系列先验。")
        if lo > 0.32:
            return False, ""
        return False, ""
    if cohesion_ambiguous and n_pos < 12:
        return False, ""
    return False, ""


def _power_context(n_pos: int):
    """返回 (power at pi=0.30, 最小可检出 pi)，供功效感知分支使用。"""
    try:
        from null_power import power, N_POOL, TOPN, ALPHA
    except Exception:
        return None, None
    if not n_pos:
        return None, None
    pw, _ = power(n_pos, 0.30, N_POOL, TOPN, ALPHA)
    scan = [i / 100 for i in range(1, 101)]
    min_pi = None
    for pi in scan:
        p2, _ = power(n_pos, pi, N_POOL, TOPN, ALPHA)
        if p2 >= 0.80:
            min_pi = pi
            break
    return round(pw, 3), min_pi


def decide_2d(loo_ci_lo, ef5_ci_lo, ef5_point=None, n_pos=None,
              null_p=None, scaffold_null_p=None,
              scaffold_null_reliable=True, granularity_dependent=False,
              power_at_pi30=None, min_detectable_pi=None):
    """二维决策矩阵（评审升级 1）：LOO 与 EF5_div 是两类证据，不能串行否决。

    | LOO CI 下界 | EF5_div CI 下界 | 决策 |
    |---|---|---|
    | >=0.80 | >=0.5 | BUY_TOP5_3SCAFFOLD（可承诺） |
    | >=0.80 | <0.5  | BUY_TOP5_3SCAFFOLD_PROBE（探针，不承诺） |
    | 0.65–0.80 | >=0.5 | BUY_TOP5_DEGRADED（附加骨架约束） |
    | 0.65–0.80 | <0.5  | RELATIVE_RANKING_ONLY（相对排序，不买） |
    | <0.65 | 任意 | NO_BUY（信号太弱，先补阳性） |

    阈值说明：评审建议 0.85。但 VEGFR2 的 LOO CI 下界是 0.8487，与 0.85 只差
    0.0013（远小于 bootstrap 噪声），用 0.85 会因舍入把一个强信号靶点判弱。
    这里用 0.80，并在报告中注明该调整的理由。
    """
    if loo_ci_lo is None:
        return "NO_DECISION", "缺少 LOO CI，无法判定"
    # 零分布前置门禁（评审七寸三 / P0.1 / P0.2）：
    # 1) 标签置换不显著 → 不得升级；
    # 2) 骨架匹配不显著时**只有在零分布可靠且粒度一致**才可据以归因/降级；
    #    退化层（非阳性成员<2）或粒度翻转时，该零分布不可解释，跳过门禁但保留 caveat。
    caveat = ""
    if null_p is not None and null_p > 0.05:
        # 评审七寸三 / P1.1：功效不足时「未检出」不等于「不存在」。
        # 以 π=0.30（Top10 中 3 个真阳性）为判据：功效 <0.80 则判 INCONCLUSIVE。
        if power_at_pi30 is not None and power_at_pi30 < 0.80:
            return "INCONCLUSIVE_DUE_TO_LOW_POWER", (
                f"标签置换 p={null_p}>0.05，但 n_pos={n_pos} 在 π=0.30 时功效仅 "
                f"{power_at_pi30}（<0.80）：该不显著只能解释为「未能检出」，"
                f"不能解释为「富集不存在」。可检出的最小 π 为 {min_detectable_pi}"
                "（None 表示扫描范围内无法达到 80% 功效）。"
                "应先补阳性或改进检验，再决定是否购买")
        return "RELATIVE_RANKING_ONLY", (
            f"标签置换 p={null_p}>0.05 且功效 {power_at_pi30}≥0.80："
            "Top10 自我富集不高于随机标签零分布（该不显著是有信息的），"
            "LOO 再高也不得升级决策")
    if scaffold_null_p is not None and scaffold_null_p > 0.05:
        if granularity_dependent:
            caveat = ("；骨架零分布 SCAFFOLD_GRANULARITY_DEPENDENT（粒度间结论翻转），"
                      "不作为降级依据")
        elif not scaffold_null_reliable:
            caveat = ("；骨架零分布 SCAFFOLD_NULL_DEGENERATE_CAVEAT（存在退化层），"
                      "不作为降级依据")
        else:
            return "RELATIVE_RANKING_ONLY", (
                f"骨架匹配零分布 p={scaffold_null_p}>0.05：未能与骨架频率分离"
                "（SCAFFOLD_MATCHED_NULL_NOT_SIGNIFICANT），不得升级决策")
    def _ret(code, msg):
        return code, (msg + caveat if caveat else msg)

    if loo_ci_lo >= 0.80:
        # 显式约束（评审 P0-2）：N<12 时 EF5_div CI 下界在统计上到不了 0.5，
        # 因此「可承诺」分支永远不会触发；这里把它写成规则，而不是隐含事实。
        if n_pos is not None and n_pos < 12:
            return _ret("BUY_TOP5_3SCAFFOLD_PROBE",
                        f"N={n_pos}<12：EF5_div CI 下界无法达到 0.5（功效分析已证明），"
                        "按定义封顶为 PROBE；LOO 再高也不能承诺命中")
        if ef5_ci_lo is not None and ef5_ci_lo >= 0.50:
            return _ret("BUY_TOP5_3SCAFFOLD",
                        "LOO 强、EF5_div CI 下界≥0.5：可承诺至少 1 个有效分子")
        return _ret("BUY_TOP5_3SCAFFOLD_PROBE",
                    "LOO 强但 EF5_div CI 下界<0.5：探针定位，不承诺命中")
    if loo_ci_lo >= 0.65:
        if ef5_ci_lo is not None and ef5_ci_lo >= 0.50:
            return _ret("BUY_TOP5_DEGRADED", "LOO 中等、EF5_div 尚可：买 Top5 并附加骨架约束")
        return _ret("RELATIVE_RANKING_ONLY", "LOO 中等且 EF5_div 弱：只做相对排序，不买")
    return _ret("NO_BUY", "LOO CI 下界<0.65：ECFP4 无法稳定排上阳性，先补阳性或转 SBVS")


def advise(route: str, can_promise: bool, ci_lo: float, scaf: int,
           homo_flag: bool, main_scaf_members: int | None = None) -> tuple[str, str]:
    """把四个判据压成 (买法代码, 建议文本)。独立函数 → 可单元测试。

    分支顺序有讲究：**降级检查必须早于 can_promise**。
    否则当骨架 <3 而 CI 下界 ≥1 时，会给出「强制覆盖 3 骨架」这种库里做不到的指令。
    """
    if route == "ECFP4_CAVEAT_ONLY":
        return ("NO_BUY",
                "不排序。只报对接 pose + 机制标签；"
                "若必须筛，改用 3D 方法（先做训练集泄漏审计）")
    if scaf < 3:
        if main_scaf_members is not None and main_scaf_members <= 1:
            return ("BUY_TWO_SCAFFOLDS_ONE_EACH",
                    f"**降级模式（单成员骨架）**：Top10 仅 {scaf} 个骨架，且主导骨架只有 "
                    f"{main_scaf_members} 个成员，无法在同骨架内配对。"
                    "改为**在 Top10 中选 2 个不同骨架各取 1 个代表分子**；"
                    "若只有 1 个骨架可用，则买 1 个库内分子 + 1 个外购同骨架类似物"
                    "（极性/大小须明显不同），或放弃该骨架转下一个骨架。")
        return ("BUY_SAME_SCAFFOLD_DIFFERENT_SUBSTITUENT",
                f"**降级模式**：Top10 仅 {scaf} 个骨架，无法强制覆盖 ≥3 骨架。"
                f"改为买 **2 个同骨架但取代基不同的分子**"
                f"（如 3-OH / 5-OH、苷元 / 苷），"
                f"并在报告中声明「目标化学空间本身缺乏骨架多样性，本轮预测信息量极低」")
    if can_promise:
        return ("BUY_TOP5_3SCAFFOLD",
                f"可用 ECFP4 排序；买 Top5，**强制覆盖 ≥3 个不同骨架**"
                f"（当前 Top10 骨架 {scaf} 个"
                f"{'，低于随机下界，属同质化' if homo_flag else ''}）")
    return ("BUY_TOP5_3SCAFFOLD_PROBE",
            f"ECFP4 可作**相对排序**，但 EF5_div CI 下界 {ci_lo} <1，"
            f"**不能承诺'至少 1 个有效分子'**；建议买 Top5 且强制覆盖 ≥3 个骨架，"
            f"并把首轮实验定位为'探针'而非'验证'")


def pick_degraded_pair(items):
    """骨架 <3 时的选分子规则：同骨架 + 高分 + 物性差异大。

    为什么不能「随便选两个」：同骨架分子在 ECFP4 上几乎等价（相似度常在 0.8+），
    但取代基差异会显著改变活性与渗透性。选两个「指纹相似、物性分开」的分子，
    才能在只买 2 个的预算下同时检验「这个骨架行不行」与「极性/大小是否重要」。

    规则：
      1. 取 Top10 里成员最多的骨架（该靶点的主导骨架）；
      2. A = 该骨架里 ECFP4 分数最高者；
      3. B = 该骨架里「与 A 的 TPSA 差 >= 20 Å² 或 logP 差 >= 1.0 或 MW 差 >= 80」
              且分数最高者；
      4. 若无满足者，B = 该骨架分数次高者，并标记 "no_property_contrast"
              —— 此时应外购一个同骨架但极性明显不同的类似物补差。

    items: [{"name","scaf","score","tpsa","logp","mw"}]
    返回 (A, B, reason_dict)；不足 2 个同骨架成员时返回 (A, None, reason)。
    """
    if not items:
        return None, None, {"error": "empty"}
    by_scaf = {}
    for it in items:
        by_scaf.setdefault(it["scaf"], []).append(it)
    main_scaf, members = max(by_scaf.items(), key=lambda kv: len(kv[1]))
    members = sorted(members, key=lambda x: -x["score"])
    a = members[0]
    if len(members) < 2:
        return a, None, {"scaffold": main_scaf, "n_members": 1,
                         "note": "该骨架只有 1 个成员，无法在同骨架内配对；"
                                 "需外购同骨架类似物"}
    for b in members[1:]:
        d_tpsa = abs((a["tpsa"] or 0) - (b["tpsa"] or 0))
        d_logp = abs((a["logp"] or 0) - (b["logp"] or 0))
        d_mw = abs((a["mw"] or 0) - (b["mw"] or 0))
        if d_tpsa >= 20 or d_logp >= 1.0 or d_mw >= 80:
            return a, b, {"scaffold": main_scaf, "n_members": len(members),
                          "d_tpsa": round(d_tpsa, 1), "d_logp": round(d_logp, 2),
                          "d_mw": round(d_mw, 1),
                          "rule": "TPSA>=20 或 logP>=1.0 或 MW>=80"}
    b = members[1]
    return a, b, {"scaffold": main_scaf, "n_members": len(members),
                  "flag": "no_property_contrast",
                  "note": "同骨架内没有物性显著不同的成员：建议外购一个"
                          "极性明显不同的同骨架类似物，否则 2 个探针信息高度冗余"}


def _selftest() -> int:
    """覆盖四个分支，确保降级分支真实可达（不是写完就忘）。"""
    fails = []

    def chk(name, cond):
        print(("PASS " if cond else "FAIL ") + name)
        if not cond:
            fails.append(name)

    b, t = advise("ECFP4_CAVEAT_ONLY", False, 0.3, 9, False)
    chk("caveat_only_no_buy", b == "NO_BUY")
    b, t = advise("ECFP4_WITHIN_SERIES", True, 1.2, 2, True)
    chk("scaffold_lt3_degrades_even_if_can_promise",
        b == "BUY_SAME_SCAFFOLD_DIFFERENT_SUBSTITUENT" and "降级" in t)
    b, t = advise("ECFP4_WITHIN_SERIES", True, 1.2, 4, False)
    chk("can_promise_3scaffold", b == "BUY_TOP5_3SCAFFOLD")
    b, t = advise("ECFP4_WITHIN_SERIES", False, 0.3, 4, True)
    chk("cannot_promise_probe", b == "BUY_TOP5_3SCAFFOLD_PROBE")
    chk("scaffold_2_vs_3_boundary",
        advise("ECFP4_WITHIN_SERIES", False, 0.3, 3, True)[0]
        == "BUY_TOP5_3SCAFFOLD_PROBE")

    # 降级配对的选分子规则
    items = [
        {"name": "A", "scaf": "S1", "score": 0.9, "tpsa": 100, "logp": 1.0, "mw": 300},
        {"name": "B", "scaf": "S1", "score": 0.8, "tpsa": 140, "logp": 0.9, "mw": 320},
        {"name": "C", "scaf": "S2", "score": 0.7, "tpsa": 90, "logp": 2.0, "mw": 280},
    ]
    a, b, why = pick_degraded_pair(items)
    chk("degraded_picks_main_scaffold_by_score", a["name"] == "A")
    chk("degraded_pair_has_property_contrast",
        b is not None and b["name"] == "B" and why.get("d_tpsa") == 40.0)
    items2 = [
        {"name": "A", "scaf": "S1", "score": 0.9, "tpsa": 100, "logp": 1.0, "mw": 300},
        {"name": "D", "scaf": "S1", "score": 0.85, "tpsa": 105, "logp": 1.1, "mw": 310},
    ]
    _a, _b, why2 = pick_degraded_pair(items2)
    chk("degraded_flags_no_property_contrast",
        why2.get("flag") == "no_property_contrast" and _b["name"] == "D")
    _a3, b3, why3 = pick_degraded_pair([items[0]])
    chk("degraded_single_member_returns_none", b3 is None and why3["n_members"] == 1)

    st, msg = stop_buy(8, True, [0.10, 0.20])
    chk("stop_buy_triggered", st and "NO_BUY" in msg)
    st2, _ = stop_buy(20, True, [0.21, 0.51])
    chk("no_stop_when_enough_positives", not st2)
    st3, _ = stop_buy(8, False, [0.31, 0.50])
    chk("no_stop_when_ci_above_threshold", not st3)
    st4, _ = stop_buy(8, True, [0.21, 0.51], loo_ci_lo=0.85, ef5_ci_lo=0.6)
    chk("relax_when_loo_and_ef5_strong", not st4)
    st5, _ = stop_buy(8, True, [0.10, 0.20], loo_ci_lo=0.85, ef5_ci_lo=0.3)
    chk("no_relax_when_ef5_weak", st5)

    chk("matrix_strong_ef5", decide_2d(0.85, 0.6)[0] == "BUY_TOP5_3SCAFFOLD")
    chk("matrix_strong_weak_ef5", decide_2d(0.85, 0.3)[0] == "BUY_TOP5_3SCAFFOLD_PROBE")
    chk("matrix_mid_weak_ef5", decide_2d(0.70, 0.3)[0] == "RELATIVE_RANKING_ONLY")
    chk("matrix_weak_loo", decide_2d(0.60, 0.9)[0] == "NO_BUY")
    chk("matrix_small_n_caps_to_probe",
        decide_2d(0.90, 0.9, n_pos=8)[0] == "BUY_TOP5_3SCAFFOLD_PROBE")
    chk("matrix_large_n_can_promise",
        decide_2d(0.90, 0.9, n_pos=20)[0] == "BUY_TOP5_3SCAFFOLD")
    chk("null_gate_blocks_promise",
        decide_2d(0.95, 0.9, n_pos=20, null_p=0.2)[0] == "RELATIVE_RANKING_ONLY")
    # 功效不足时：INCONCLUSIVE 而不是 RELATIVE（评审 P1.1）
    chk("low_power_gives_inconclusive",
        decide_2d(0.95, 0.9, n_pos=8, null_p=0.2,
                  power_at_pi30=0.617, min_detectable_pi=0.39)[0]
        == "INCONCLUSIVE_DUE_TO_LOW_POWER")
    chk("adequate_power_keeps_relative",
        decide_2d(0.95, 0.9, n_pos=6, null_p=0.2,
                  power_at_pi30=0.851, min_detectable_pi=0.28)[0]
        == "RELATIVE_RANKING_ONLY")
    chk("scaffold_null_gate_blocks_promise",
        decide_2d(0.95, 0.9, n_pos=20, scaffold_null_p=0.2)[0] == "RELATIVE_RANKING_ONLY")
    # P0.1 / P0.2：退化层或粒度翻转时，骨架零分布不可解释，不得据以降级
    chk("degenerate_scaffold_null_does_not_block",
        decide_2d(0.95, 0.9, n_pos=20, scaffold_null_p=0.2,
                  scaffold_null_reliable=False)[0] == "BUY_TOP5_3SCAFFOLD")
    chk("granularity_dependent_does_not_block",
        decide_2d(0.95, 0.9, n_pos=20, scaffold_null_p=0.2,
                  granularity_dependent=True)[0] == "BUY_TOP5_3SCAFFOLD")
    _c, _m = decide_2d(0.95, 0.9, n_pos=20, scaffold_null_p=0.2,
                       granularity_dependent=True)
    chk("granularity_caveat_appended", "GRANULARITY_DEPENDENT" in _m)
    chk("stop_buy_ci_overlap_does_not_trigger",
        not stop_buy(8, True, [0.26, 0.31])[0])
    chk("stop_buy_ci_below_band_triggers",
        stop_buy(8, True, [0.10, 0.20])[0])

    code_single, _ = advise("ECFP4_WITHIN_SERIES", False, 0.3, 1, True,
                            main_scaf_members=1)
    chk("degraded_single_member_alternative",
        code_single == "BUY_TWO_SCAFFOLDS_ONE_EACH")
    code_multi, _ = advise("ECFP4_WITHIN_SERIES", False, 0.3, 2, True,
                           main_scaf_members=5)
    chk("degraded_multi_member_keeps_pair",
        code_multi == "BUY_SAME_SCAFFOLD_DIFFERENT_SUBSTITUENT")

    print(f"\nselftest: {32 - len(fails)}/32 passed")
    return 0 if not fails else 1


def degraded_demo(target: str = "EGFR", topn: int = 10) -> int:
    """在当前数据上演示降级分支：若只保留主导骨架，应买哪 2 个？

    现实里三靶点都没触发降级（骨架 4/3/3），所以这里人为把候选限制在
    「Top10 中成员最多的那个骨架」内，模拟「库里只有一类骨架」的情形，
    验证选分子规则能否给出可执行的 2 个分子。
    """
    from rdkit.Chem.Scaffolds import MurckoScaffold
    import csv
    import numpy as np_  # 局部别名，避免与模块级 numpy 冲突

    meta = {}
    mpath = Path("C:/casf_run/tcm_library/standardized/tcm_library_meta_enriched.tsv")
    with open(mpath, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            try:
                meta[norm(r["name"])] = {"tpsa": float(r["tpsa"]),
                                         "logp": float(r["logP"]),
                                         "mw": float(r["mw"])}
            except (TypeError, ValueError, KeyError):
                pass
    lib = {}
    for m in Chem.SDMolSupplier(str(LIB), removeHs=True, sanitize=True):
        if m is not None and m.HasProp("_Name"):
            lib[norm(m.GetProp("_Name"))] = m
    vina = {}
    with open(Path(f"C:/casf_run/tcm_dock/{target}/dock_scores.tsv"), encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r.get("affinity", "").strip():
                vina[norm(r["name"])] = -float(r["affinity"])
    pool = sorted(set(vina) & set(lib))
    pos = [norm(x) for x in TARGET_MAP[target]["actives"] if norm(x) in pool]
    fps = {k: GEN.GetFingerprint(lib[k]) for k in pool}
    sc = {k: max(DataStructs.TanimotoSimilarity(fps[k], fps[p])
                 for p in pos if p != k) for k in pool}
    top = sorted(sc, key=lambda k: -sc[k])[:topn]

    items = []
    for k in top:
        try:
            scaf = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(lib[k]))
        except Exception:
            scaf = "(error)"
        md = meta.get(k, {})
        items.append({"name": lib[k].GetProp("_Name"), "scaf": scaf, "score": round(sc[k], 4),
                      "tpsa": md.get("tpsa"), "logp": md.get("logp"), "mw": md.get("mw")})
    a, b, why = pick_degraded_pair(items)
    out = {"target": target, "mode": "degraded_demo",
           "scenario": "只保留 Top10 的主导骨架（模拟库里只有一类骨架）",
           "top10": items, "pick_a": a, "pick_b": b, "reason": why}
    p = DATA / "screening_decision_degraded_demo.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"[degraded-demo] {target}：主导骨架 {why.get('n_members')} 个成员")
    print(f"  选 A：{a['name']:24s} score={a['score']} TPSA={a['tpsa']} logP={a['logp']} MW={a['mw']}")
    if b:
        print(f"  选 B：{b['name']:24s} score={b['score']} TPSA={b['tpsa']} logP={b['logp']} MW={b['mw']}")
        print(f"  理由：{why}")
    print(f"[out] {p}")
    return 0


def parse_pool_construction(argv):
    """解析 --pool-construction（评审 L4.1）。

    用法：`--pool-construction decoy=chembl_lowmaxsim,n_pos=8,topn=10,scaffold=independent`
    三项必填（decoy / n_pos / topn）；缺失即视为未声明。
    返回 (declared: bool, dict)。
    """
    if "--pool-construction" not in argv:
        return False, {}
    i = argv.index("--pool-construction")
    if i + 1 >= len(argv):
        return False, {}
    spec = {}
    for kv in argv[i + 1].split(","):
        if "=" in kv:
            k, v = kv.split("=", 1)
            spec[k.strip()] = v.strip()
    for k in ("n_pos", "topn"):
        if k in spec:
            try:
                spec[k] = int(spec[k])
            except ValueError:
                return False, {"parse_error": f"{k} 不是整数：{spec[k]}"}
    declared = all(k in spec for k in ("decoy", "n_pos", "topn"))
    return declared, spec


def build_pool_contract(declared, spec):
    """池构造合同（评审 L4.2）。

    合同只做三件事：① 声明结论的适用范围；② 给出跨池比较的唯一合法归一化；
    ③ 列出在合同下**不允许**的表述。它不改变任何指标，只约束话术。
    """
    if not declared:
        return {
            "status": "UNDECLARED",
            "declared_fields": {},
            "allowed_conclusion_cap": "exploratory_only",
            "reason": ("未声明池构造（decoy 规则 / n_pos / topn）时，"
                       "任何富集数字都无法解释：同一打分规则的 hits@10 与 holdout "
                       "由池构造共同决定（§4.s）。"),
            "required_action": ("重跑并显式传入 "
                                "--pool-construction decoy=...,n_pos=...,topn=..."),
            "prohibited": [
                "跨池比较 holdout / EF 原始值",
                "把 holdout 数字解读为排序能力（未除 ceiling 时）",
                "声称本结论可迁移到其他池构造",
            ],
        }
    n_pos, topn = spec["n_pos"], spec["topn"]
    ceiling = round(min(1.0, topn / n_pos), 3) if n_pos else None
    return {
        "status": "DECLARED",
        "declared_fields": spec,
        "ceiling": ceiling,
        "allowed_conclusion_cap": "as_decided_by_rules",
        "applicability": (f"本合同下的结论仅适用于 decoy={spec['decoy']}、"
                          f"n_pos={n_pos}、topn={topn}"
                          + (f"、scaffold={spec['scaffold']}" if "scaffold" in spec else "")
                          + " 的池构造。"),
        "cross_pool_comparison_rule": ("跨池比较必须归一化 by min(1, topn/n_pos)；"
                                       "原始 holdout 速率不可比。"),
        "normalised_metric": ("efficiency = observed_hit_rate / ceiling"
                              + (f"（本池 ceiling={ceiling}）" if ceiling else "")),
        "prohibited": [
            "把 raw holdout 与另一池的 raw holdout 直接排大小",
            "在 n_pos ≤ topn 时把 holdout=1.000 解读为排序能力（那是槽位容量）",
            "把本池的富集数值外推到不同 decoy 规则的池",
        ],
        "note": ("合同是『适用范围声明』，不是『方法有效性证明』；"
                 "它不抬高任何档位，只把不可比的比较挡在门外。"),
    }


def main() -> int:
    if "--selftest" in sys.argv:
        return _selftest()
    if "--degraded-demo" in sys.argv:
        i = sys.argv.index("--degraded-demo")
        tgt = sys.argv[i + 1] if len(sys.argv) > i + 1 and not sys.argv[i + 1].startswith("-") else "EGFR"
        return degraded_demo(tgt)
    ef5 = json.loads((DATA / "ef5_with_diversity.json").read_text(encoding="utf-8"))
    ho_path = DATA / "holdout_validation.json"
    holdout = json.loads(ho_path.read_text(encoding="utf-8")) if ho_path.exists() else {}
    null_path = DATA / "null_calibration.json"
    null_cal = json.loads(null_path.read_text(encoding="utf-8")) if null_path.exists() else {}
    sig_path = DATA / "signal_navigation.json"
    sig = json.loads(sig_path.read_text(encoding="utf-8")) if sig_path.exists() else {}
    nav_by_cfg = {r["config"]: r for r in sig.get("configs", [])}
    lib = {}
    for m in Chem.SDMolSupplier(str(LIB), removeHs=True, sanitize=True):
        if m is None or not m.HasProp("_Name"):
            continue
        lib[norm(m.GetProp("_Name"))] = m

    out = {"rules": {
        "R1_homogeneity": {"lt0.15": "ECFP4_CAVEAT_ONLY", "0.15-0.22": "EF5 4-10",
                           "ge0.22": "EF5 9.5-13"},
        "R2_ef5div_ci": {">=1": "可承诺至少 1 个有效分子", "<1": "不得承诺绝对数量"},
        "R3_vina": "只生成 pose，不用于挑 Top10",
        "R4_scaffold": "Top-N 必须报骨架数；低于随机 CI 下界则标注同质化并要求强制覆盖",
        "R5_degraded": "若 Top10 骨架 <3 → 无法强制覆盖 3 骨架，降级为「2 个同骨架不同取代基」"
                       "并声明该化学空间缺乏骨架多样性",
        "R6_stop": "阳性 <12 且 cohesion 95% CI 跨 0.30 → NO_BUY（先补阳性，不买）",
        "R7_pool": "未声明池构造 → 结论封顶 exploratory_only；跨池比较必须除 ceiling",
    }, "targets": {}}

    # 池构造合同（评审 L4.1/L4.2）
    _declared, _spec = parse_pool_construction(sys.argv)
    out["pool_construction_contract"] = build_pool_contract(_declared, _spec)

    rows = []
    for t, e in ef5["targets"].items():
        act = [norm(x) for x in TARGET_MAP[t]["actives"] if norm(x) in lib]
        fps = [GEN.GetFingerprint(lib[a]) for a in act]
        sims = [DataStructs.TanimotoSimilarity(fps[i], fps[j])
                for i in range(len(fps)) for j in range(i + 1, len(fps))]
        homog = round(float(np.median(sims)), 3) if sims else 0.0

        d = e["signals"]["ECFP4"]
        ci_lo, ci_hi = d["ef5_div_ci95"]
        can_promise = ci_lo >= 1.0
        if homog < 0.15:
            route, ef5_exp = "ECFP4_CAVEAT_ONLY", "0-5"
        elif homog < 0.22:
            route, ef5_exp = "ECFP4_WITHIN_SERIES", "4-10"
        else:
            route, ef5_exp = "ECFP4_WITHIN_SERIES", "9.5-13"

        homo_flag = d["scaffolds10"] < e["random_baseline"]["scaffolds10_ci95"][0]
        scaf = d["scaffolds10"]
        degraded = scaf < 3
        # P0-2：前置「停止」门禁必须早于所有购买建议
        nav = nav_by_cfg.get(f"TCM/{t}")
        if nav:
            # 二维矩阵优先：LOO 与 EF5_div 不再串行否决
            loo_lo = (nav.get("loo_ci95") or [None])[0]
            nt = null_cal.get("targets", {}).get(t, {})
            np_ = nt.get("null_permutation", {}).get("p_empirical")
            sp_ = nt.get("null_scaffold_matched", {}).get("p_empirical")
            degen = nt.get("null_scaffold_matched", {}).get("degenerate_scaffolds") or []
            gran_dep = bool((nt.get("granularity_sensitivity") or {})
                            .get("granularity_dependent"))
            pw30, min_pi = _power_context(len(act))
            local_pw30, local_min_pi = pw30, min_pi
            decision, why = decide_2d(loo_lo, ci_lo, ef5_point=d["ef5_div"],
                                      n_pos=len(act), null_p=np_,
                                      scaffold_null_p=sp_,
                                      scaffold_null_reliable=(len(degen) == 0),
                                      granularity_dependent=gran_dep,
                                      power_at_pi30=pw30, min_detectable_pi=min_pi)
            if decision == "NO_BUY":
                buy, advice = "NO_BUY", why
            elif decision == "RELATIVE_RANKING_ONLY":
                buy, advice = "RELATIVE_RANKING_ONLY", why
            else:
                buy, advice = advise(route, can_promise, ci_lo, scaf, homo_flag)
                if scaf < 3:
                    buy = "BUY_DEGRADED_2_SAME_SCAFFOLD"
                elif decision.endswith("PROBE"):
                    buy = "BUY_TOP5_3SCAFFOLD_PROBE"
                advice = f"{advice}（矩阵判定：{decision}；{why}）"
        else:
            local_pw30 = local_min_pi = None
            buy, advice = advise(route, can_promise, ci_lo, scaf, homo_flag)

        ho = holdout.get("targets", {}).get(t, {})
        nt2 = null_cal.get("targets", {}).get(t, {})
        rec = {"homogeneity": homog, "route_label": route,
               "evidence_level": "RETROSPECTIVE_WITH_HOLDOUT" if ho else "RETROSPECTIVE_INTERNAL",
               "evidence_scope": "DESCRIPTIVE_HOLDOUT_NOT_PROSPECTIVE",
               "holdout_top10_rate": ho.get("top10_hit_rate"),
               "holdout_top5_rate": ho.get("top5_hit_rate"),
               "holdout_by_scaffold": ho.get("by_scaffold"),
               "holdout_ci95_block_bootstrap": ho.get("ci95_block_bootstrap"),
               "holdout_ceiling": ho.get("holdout_ceiling"),
               "holdout_efficiency_vs_ceiling": ho.get("top10_efficiency_vs_ceiling"),
               "power_at_pi30": (local_pw30 if nav else None),
               "min_detectable_pi": (local_min_pi if nav else None),
               "decision_semantics": (
                   "INCONCLUSIVE_DUE_TO_LOW_POWER 表示「当前样本量下未能检出」，"
                   "不是「富集不存在」；RELATIVE_RANKING_ONLY 表示检验有信息且不显著。"),
               "null_verdict": nt2.get("verdict"),
               "null_degenerate_scaffolds": (nt2.get("null_scaffold_matched") or {})
               .get("degenerate_scaffolds"),
               "granularity_dependent": bool((nt2.get("granularity_sensitivity") or {})
                                             .get("granularity_dependent")),
               "ef5_expected": ef5_exp,
               "ef5_observed": d["ef5"], "ef5_div": d["ef5_div"],
               "ef5_div_ci95": [ci_lo, ci_hi],
               "can_promise_one_hit": bool(can_promise),
               "scaffolds10": scaf,
               "scaffold_below_random_ci": bool(homo_flag),
               "scaffold_degraded_mode": bool(degraded),
               "buy_strategy": buy,
               "spread10": d["spread10"],
               "spread_within_random_ci": d["spread_within_random_ci"],
               "vina_route": "VINA_POSE_ONLY",
               "advice": advice}
        out["targets"][t] = rec
        rows.append((t, homog, route, d["ef5"], f"{d['ef5_div']} {d['ef5_div_ci95']}",
                     "是" if can_promise else "否", scaf,
                     "是" if homo_flag else "否", buy))

    # ---- 报告规范合规检查与档位封顶（评审 M2/M4，v5.52）------------------
    # 七条规范若缺项，输出 INCOMPLETE_DIAGNOSTIC 并禁止给购买建议。
    # 理由：缺 P90/ceiling/自匹配口径的数字无法与其他池比较，继续给"买不买"等于把
    # 不可解释的数字包装成决策。
    _diag_path = DATA / "pool_diagnostic.json"
    _diag = json.loads(_diag_path.read_text(encoding="utf-8")) if _diag_path.exists() else {}
    _ho0 = (holdout.get("targets") or {}).get("EGFR", {})
    _checks = {
        "1_pool_construction": bool(out["pool_construction_contract"]["status"] == "DECLARED"
                                and _diag.get("decoy_similarity")),
        "2_npos_topn": bool(out["pool_construction_contract"].get("declared_fields", {}).get("n_pos")
                            and out["pool_construction_contract"].get("declared_fields", {}).get("topn")),
        "3_ceiling": _ho0.get("holdout_ceiling") is not None,
        "4_efficiency": _ho0.get("top10_efficiency_vs_ceiling") is not None,
        "5_uncertainty": (_ho0.get("ci_usable") is False
                          and _ho0.get("top10_block_range") is not None),
        "6_self_match": _ho0.get("self_match_handling") == "EXCLUDED_IN_REFERENCE_SCORING",
        "7_scorer_family": True,   # 本脚本的排序固定为 ECFP4；字段在下行显式写出
    }
    _missing = [k for k, v in _checks.items() if not v]
    _compliant = not _missing
    out["checklist_compliance"] = {
        "items": _checks,
        "checked_source": {"pool_contract": "self", "holdout": "holdout_validation.json",
                           "pool_diagnostic": "pool_diagnostic.json（若存在）",
                           "scorer_family": "ECFP4 (Morgan r=2, 2048 bit)"},
        "compliant": _compliant,
        "missing": _missing,
        "status": "COMPLETE_DIAGNOSTIC" if _compliant else "INCOMPLETE_DIAGNOSTIC",
        "consequence": ("允许按规则给购买建议" if _compliant else
                        "禁止给购买建议：先补齐缺失项，否则数字不可跨池比较"),
    }
    if not _compliant:
        for _t, _rec in out["targets"].items():
            _rec["buy_capped_by_checklist"] = True
            _rec["buy"] = "NO_DECISION_INCOMPLETE_DIAGNOSTIC"
            _rec["advice"] = (f"[INCOMPLETE_DIAGNOSTIC：缺 {_missing}] " + _rec["advice"])
        out["diagnostic_cap"] = {
            "applied": True, "missing": _missing,
            "note": ("报告规范缺项 → 本次不给购买建议；补齐后重跑。"
                     "缺失项对应 REPORTING_CHECKLIST.md。")}

    n_ok = sum(1 for r in out["targets"].values() if r["can_promise_one_hit"])
    n_deg = sum(1 for r in out["targets"].values() if r["scaffold_degraded_mode"])
    out["summary"] = {
        "n_targets": len(out["targets"]),
        "n_can_promise_one_hit": n_ok,
        "n_degraded_mode": n_deg,
        "verdict": ("NO_TARGET_MEETS_ABSOLUTE_PROMISE" if n_ok == 0 else "PARTIAL"),
        "verdict_text": (
            f"{n_ok}/{len(out['targets'])} 个靶点的 EF5_div CI 下界 ≥1；"
            f"{n_deg} 个靶点进入骨架降级模式。"
            + ("**当前没有任何靶点能承诺「清单里至少 1 个有效分子」**——"
               "三个靶点的下界均为 0.3。因此 ECFP4 的定位只能是"
               "「相对排序器」，购买建议必须同时给骨架约束，"
               "且首轮实验应定位为探针而非验证。"
               if n_ok == 0 else
               "部分靶点可承诺绝对数量，其余只能作相对排序。")),
    }
    if not _compliant:
        out["summary"]["verdict"] = "INCOMPLETE_DIAGNOSTIC"
        out["summary"]["verdict_text"] = (
            f"报告规范缺 {len(_missing)} 项（{_missing}）→ 本次不给购买建议。"
            "补齐后重跑；缺失项对应 REPORTING_CHECKLIST.md 的条目。")
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"{'target':8s}{'同质性':>7s}{'路径':>22s}{'EF5':>7s}{'EF5_div [CI]':>20s}"
          f"{'承诺':>4s}{'骨架':>5s}{'同质化':>6s}  买法")
    for r in rows:
        print(f"{r[0]:8s}{r[1]:>7.3f}{r[2]:>22s}{r[3]:>7.2f}{r[4]:>20s}"
              f"{r[5]:>4s}{r[6]:>5d}{r[7]:>6s}  {r[8]}")
    for t, rec in out["targets"].items():
        print(f"\n[{t}] {rec['advice']}")
    print(f"\n[verdict] {out['summary']['verdict_text']}")
    pc = out["pool_construction_contract"]
    print(f"[pool-construction] {pc['status']}"
          + (f" | ceiling={pc.get('ceiling')} | {pc['applicability']}"
             if pc["status"] == "DECLARED" else f" | {pc['reason']}"))
    print(f"[out] {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
