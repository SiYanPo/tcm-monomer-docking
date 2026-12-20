#!/usr/bin/env python
"""零分布检验的功效分析（评审 P2 后续项）：精确超几何 + 二项混合。

背景：`null_calibration` 的标签置换统计量是 EF5_div = hits × scaffolds/10，
在固定排序下对 hits 单调，因此置换检验等价于「Top-n 中的命中数」的单侧超几何检验。
于是功效可以精确计算，无需 Monte Carlo：

  零假设   X ~ Hypergeom(N=n_pool, K=n_pos, n=topn)
  临界值   c = min{c : P(X >= c) <= alpha}
  备择     h ~ Binomial(topn, pi)，pi = Top10 中阳性占比的期望
  功效     1 - P(Bin(h; topn, pi) <= c - 1)

同时给出在给定 pi 下达成功效 0.8 所需的最小 n_pos（跨靶点规划用）。

运行：python null_power.py
产物：datasets/null_power.json
"""
from __future__ import annotations

import json
from math import comb
from pathlib import Path

DATA = Path("G:/Work Buddy/本地文件/2026-11-16-21-31-31/datasets")
N_POOL, TOPN, ALPHA = 192, 10, 0.05
K_GRID = [6, 7, 8, 10, 12, 15, 20, 25, 30]
PI_GRID = [0.042, 0.10, 0.20, 0.30, 0.40]


def hypergeom_sf(k, N, K, n):
    """P(X >= k)，X ~ Hypergeom(总体 N, 成功 K, 抽样 n)。"""
    lo = max(0, n - (N - K))
    hi = min(n, K)
    if k <= lo:
        return 1.0
    if k > hi:
        return 0.0
    tot = comb(N, n)
    return sum(comb(K, x) * comb(N - K, n - x) for x in range(k, hi + 1)) / tot


def critical_value(N, K, n, alpha):
    for c in range(1, n + 1):
        if hypergeom_sf(c, N, K, n) <= alpha:
            return c
    return None


def binom_cdf(k, n, p):
    if k < 0:
        return 0.0
    return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, min(k, n) + 1))


def power(K, pi, N=N_POOL, n=TOPN, alpha=ALPHA):
    c = critical_value(N, K, n, alpha)
    if c is None:
        return 0.0, None
    return 1.0 - binom_cdf(c - 1, n, pi), c


def min_k_for_power(pi, target=0.80, N=N_POOL, n=TOPN, alpha=ALPHA, kmax=120):
    for K in range(3, kmax + 1):
        p, _ = power(K, pi, N, n, alpha)
        if p >= target:
            return K
    return None


def main() -> int:
    out = {"design": {"n_pool": N_POOL, "topn": TOPN, "alpha": ALPHA,
                      "null": "Hypergeometric(N, n_pos, topn)",
                      "alternative": "Binomial(topn, pi)",
                      "note": ("固定排序下 EF5_div 对 hits 单调，故置换检验等价于"
                               "Top-n 命中数的单侧超几何检验；功效可精确计算。")},
           "critical_values": {}, "power_grid": {}, "min_n_pos_for_80pct": {},
           "min_detectable_pi": {}}

    for K in K_GRID:
        c = critical_value(N_POOL, K, TOPN, ALPHA)
        out["critical_values"][str(K)] = {
            "critical_hits": c,
            "type_I_at_critical": (round(hypergeom_sf(c, N_POOL, K, TOPN), 4)
                                   if c else None),
            "expected_hits_null": round(TOPN * K / N_POOL, 3),
        }

    pi_scan = [i / 100 for i in range(1, 101)]
    for K in K_GRID:
        hit = None
        for pi in pi_scan:
            pw, _ = power(K, pi)
            if pw >= 0.80:
                hit = pi
                break
        out["min_detectable_pi"][str(K)] = {
            "min_pi_at_80pct_power": hit,
            "no_pi_achieves_80pct": hit is None,
            "critical_hits": critical_value(N_POOL, K, TOPN, ALPHA),
            "note": ("alpha=0.05、N_pool=192、Top10 下，要 80% 功效需 Top10 阳性占比 >= min_pi；"
                     "None 表示扫描范围内任何 pi 都达不到 80%。"),
        }
        print(f"  n_pos={K:3d} -> min_pi@80% = {hit}"
              + ("  [NO_PI_ACHIEVES_80PCT_POWER]" if hit is None else ""))

    print("n_pos  crit  E[h|null]  " + "  ".join(f"pi={pi:.3f}" for pi in PI_GRID))
    for K in K_GRID:
        row = {}
        cells = []
        for pi in PI_GRID:
            pw, _ = power(K, pi)
            row[f"{pi:.3f}"] = round(pw, 3)
            cells.append(f"{pw:7.3f}")
        out["power_grid"][str(K)] = row
        cv = out["critical_values"][str(K)]
        print(f"{K:5d}  {str(cv['critical_hits']):>4s}  {cv['expected_hits_null']:8.3f}  "
              + "  ".join(cells))

    print("\n达成功效 0.80 所需最小阳性数：")
    for pi in PI_GRID:
        k = min_k_for_power(pi)
        out["min_n_pos_for_80pct"][f"{pi:.3f}"] = k
        print(f"  pi={pi:.3f} → n_pos >= {k}")

    # 本项目的两个现实点位
    out["project_points"] = {
        "TCM_N8_pi_0.40": round(power(8, 0.40)[0], 3),
        "TCM_N8_pi_0.20": round(power(8, 0.20)[0], 3),
        "TCM_N12_pi_0.20": round(power(12, 0.20)[0], 3),
        "DUD_E_N25_pi_1.00": round(power(25, 1.00)[0], 3),
    }
    print("\n项目点位功效：" + json.dumps(out["project_points"], ensure_ascii=False))

    DATA.joinpath("null_power.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[out] {DATA / 'null_power.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
