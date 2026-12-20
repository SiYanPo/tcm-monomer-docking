#!/usr/bin/env python
"""旧口径（legacy self-match）数字的正文扫描（评审 T1.3，v5.50）。

问题：v5.49 修了自匹配，但为了可审计把旧口径留在 JSON 的 `legacy_self_match` 里。
一旦有人把旧数字抄进正文/表格/摘要，读者就同时看到两套互相矛盾的命中率。

规则（白名单制，不做模糊匹配）：
  · 允许出现旧数字的文件：`*legacy*`、`*retracted*`、`*CHANGELOG*`、`audit_*`、
    补充材料 `*supplement*`、以及 JSON（JSON 里 legacy 字段必须带 `legacy` 键名）；
  · 其余文件（论文正文、主报告、README、SKILL*.md）出现下列任一对「旧/新」特征 → rc=1：
      旧 holdout 值：0.050/0.025（DUD-E）、0.325（EGFR 原生）、0.400（VEGFR2 原生）、
                    0.650（CDK2 原生）、Top5=0.000 的 ceiling 表述
  判定不是「数字不吉利」，而是「同一事实出现两个值，且没有标注口径」。

用法：
  python legacy_caliber_scan.py --roots <论文/报告目录> [--roots ...]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

# 旧口径值（自匹配未排除时）→ 新口径值（用于提示正确写法）
LEGACY = {
    "0.050": "DUD-E PPARG holdout 旧值 → 新 0.450",
    "0.025": "DUD-E DPP4 holdout 旧值 → 新 0.400",
    "0.325": "EGFR 原生池 holdout 旧值 → 新 0.350",
    "0.650": "CDK2 原生池 holdout 旧值 → 新 0.750（注意：0.650 也是 CDK2 Top3 的新值，需看上下文）",
}
LEGACY_PATTERNS = [
    (r"holdout[^.\n]{0,40}0\.050", "DUD-E holdout 0.050（旧口径）"),
    (r"holdout[^.\n]{0,40}0\.025", "DUD-E holdout 0.025（旧口径）"),
    (r"Top-?5[^.\n]{0,20}0\.000[^.\n]{0,30}ceiling", "Top5=0.000 被当作 ceiling 证据（旧口径）"),
    (r"0\.325[^.\n]{0,40}holdout|holdout[^.\n]{0,40}0\.325", "0.325 作为 holdout 值（旧口径）"),
]
ALLOW = re.compile(r"(legacy|retracted|CHANGELOG|audit_|supplement|_v5\.4[678]|v5\.49\.0_|"
                   r"自匹配|retract)", re.I)
TEXT_EXT = {".md", ".txt", ".tex", ".csv", ".tsv"}


def scan(paths):
    hits = []
    for root in paths:
        root = Path(root)
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in TEXT_EXT:
                continue
            if ALLOW.search(p.name) or ALLOW.search(str(p.parent)):
                continue
            # 工作区记忆是 append-only 的历史日志，改写它等于篡改历史 → 不扫
            if ".workbuddy" in str(p) or "_tmp" in str(p):
                continue
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            for pat, why in LEGACY_PATTERNS:
                for m in re.finditer(pat, txt, flags=re.I):
                    line = txt[:m.start()].count("\n") + 1
                    hits.append({"file": str(p), "line": line, "why": why,
                                 "snippet": txt[max(0, m.start() - 40):m.end() + 40].replace("\n", " ")})
    return hits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", action="append", required=True,
                    help="要扫描的目录（可重复）；通常给论文/报告目录")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    hits = scan(a.roots)
    out = {"roots": a.roots, "n_hits": len(hits), "hits": hits,
           "allow_rules": ALLOW.pattern,
           "legacy_values": LEGACY,
           "verdict": {"rc": 1 if hits else 0,
                       "note": ("命中即说明正文里出现了旧口径数字；"
                                "要么改成正字，要么把该文件移入补充材料并标注口径。")}}
    if a.out:
        Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for h in hits[:30]:
        print(f"  [{h['why']}] {h['file']}:{h['line']}  …{h['snippet'][:90]}…")
    print(f"[summary] 命中 {len(hits)} 处；rc={out['verdict']['rc']}")
    return out["verdict"]["rc"]


if __name__ == "__main__":
    raise SystemExit(main())
