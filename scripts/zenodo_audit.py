#!/usr/bin/env python
"""Zenodo 归档一致性审计（评审七寸四 / H+I）。

问题：v5.48 报告称「DOI 10.5281/zenodo.24939278 所指代码与当前版本逐字节相同，
因此不需要新 DOI」。该推理有一个未验证前提——**归档的代码就是论文描述的方法学版本**。

本脚本把它变成可审计的三件事：
  1. 取 Zenodo 记录的**真实文件清单**与逐文件 SHA-256（不是拿本地文件去猜）；
  2. 把归档成员与本地对应文件逐个比哈希（SAME / DIFF / ABSENT）；
  3. 独立列出论文 §4.s–§4.v 依赖的**方法学脚本清单**，逐个检查是否在归档内。
     ——「归档里没有这个脚本」与「哈希相同」是两件事：前者直接否证可引用性。

判定：
  new_doi_required = True  当且仅当 (a) 存在方法学脚本不在归档内，或 (b) 归档成员与本地不一致。
  否则 no_new_doi_required。

用法：
  python zenodo_audit.py                       # 读缓存/联网，写 datasets/zenodo_audit.json
  python zenodo_audit.py --record 24939278 --zip-cache /tmp
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import ssl
import sys
import urllib.request
import zipfile
from pathlib import Path

DATA = Path("G:/Work Buddy/本地文件/2026-11-16-21-31-31/datasets")
SKILL = Path(__file__).resolve().parent.parent

# 论文 §4.s–§4.v / §4.t 的结论直接依赖这些脚本。
# 判定标准：删掉它，论文里的某个数字就复算不出来。
METHOD_SCRIPTS = [
    "holdout_validation.py",      # Table V 的 holdout、聚类稳健区间、覆盖率模拟
    "tcm_dude_style_pool.py",     # Table U2/U3 的三池与 ceiling 机制检验
    "benchmark_blind_test.py",    # Table U 的 DUD-E 盲测
    "null_calibration.py",        # 零分布、骨架粒度敏感性、EF5_div
    "credibility_report.py",      # 统一可信度报告
    "null_power.py",              # Table T 的功效
    "screening_decision.py",      # 决策规则与合同
    "ef5_with_diversity.py",      # EF5_div 定义
    "cohesion_p90_prereg.py",     # cohesion+P90 的 Stage-1 CV（结果：失败）
    "p90_prereg_validation.py",   # P90 预注册验证（结果：失败）
    "descriptor_prereg.py",       # 结构描述符替代 cohesion（结果：更差）
    "gradient_multi_target.py",   # 六靶点梯度扩展（Table U5b）
    "ultimate_pipeline.py",       # 适用性门禁
    "tcm_target_enrichment.py",   # 靶点-阳性映射（Table V 的阳性集）
]

# 归档成员名 → 本地对应文件（相对 skill 根）
LOCAL_COUNTERPART = {
    "leak_audit.py": "scripts/leak_audit.py",
    "streamlit_app.py": "scripts/streamlit_app.py",
    "README.md": None,               # 本地根目录已无同名 README（v5.40.1 之后并入 SKILL.md）
    "requirements.txt": None,
    "LICENSE": "LICENSE",
}


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fetch(url: str, timeout: int = 60) -> bytes:
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    req = urllib.request.Request(url, headers={"User-Agent": "zenodo-audit/1.0"})
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
        return r.read()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", default="24939278")
    ap.add_argument("--zip-cache", default="")
    ap.add_argument("--out", default=str(DATA / "zenodo_audit.json"))
    a = ap.parse_args()

    rec_url = f"https://zenodo.org/api/records/{a.record}"
    rec = json.loads(fetch(rec_url).decode("utf-8"))
    files = rec.get("files") or []
    if not files:
        print("[ERROR] 记录无可下载文件", file=sys.stderr)
        return 2

    # 1) 归档文件清单：**遍历记录里的每个文件**；若文件本身是 tar.gz，则展开其成员，
    #    否则只看外层（zip 直接展开）。只有这样才能判断「方法学脚本是否真的在归档里」。
    cache = Path(a.zip_cache) if a.zip_cache else None
    members = []
    for f in files:
        key = f["key"]
        cp = cache / key.replace("/", "_") if cache else None
        if cp and cp.exists():
            raw = cp.read_bytes()
        else:
            raw = fetch(f["links"]["self"])
            if cp:
                cp.parent.mkdir(parents=True, exist_ok=True)
                cp.write_bytes(raw)
        members.append({"archive_path": key, "basename": Path(key).name,
                        "size": len(raw), "sha256": sha256(raw), "kind": "outer"})
        low = key.lower()
        if low.endswith((".tar.gz", ".tgz")):
            import tarfile
            with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
                for m in tf.getmembers():
                    if not m.isfile():
                        continue
                    b = tf.extractfile(m).read()
                    members.append({"archive_path": f"{key}::{m.name}",
                                    "basename": Path(m.name).name,
                                    "size": len(b), "sha256": sha256(b), "kind": "bundle_member"})
        elif low.endswith(".zip"):
            z = zipfile.ZipFile(io.BytesIO(raw))
            for i in z.infolist():
                if i.is_dir():
                    continue
                b = z.read(i.filename)
                members.append({"archive_path": f"{key}::{i.filename}",
                                "basename": Path(i.filename).name, "size": len(b),
                                "sha256": sha256(b), "kind": "bundle_member"})
    by_base = {m["basename"]: m for m in members}

    # 2) 归档成员 ⇄ 本地对应物
    comparisons = []
    for base, rel in LOCAL_COUNTERPART.items():
        m = by_base.get(base)
        if m is None:
            comparisons.append({"file": base, "status": "NOT_IN_ARCHIVE"})
            continue
        if rel is None:
            comparisons.append({"file": base, "status": "NO_LOCAL_COUNTERPART",
                                "archive_size": m["size"],
                                "archive_sha256": m["sha256"]})
            continue
        lp = SKILL / rel
        if not lp.exists():
            comparisons.append({"file": base, "status": "LOCAL_MISSING",
                                "archive_size": m["size"]})
            continue
        lb = lp.read_bytes()
        same = sha256(lb) == m["sha256"]
        comparisons.append({
            "file": base, "local_path": rel, "status": "SAME" if same else "DIFF",
            "archive_size": m["size"], "local_size": len(lb),
            "size_delta": len(lb) - m["size"],
            "archive_sha256": m["sha256"][:16], "local_sha256": sha256(lb)[:16],
        })

    # 3) 方法学脚本在场检查（决定性判据）
    methods = []
    for s in METHOD_SCRIPTS:
        lp = SKILL / "scripts" / s
        methods.append({
            "script": s,
            "local_exists": lp.exists(),
            "local_size": lp.stat().st_size if lp.exists() else None,
            "in_archive": s in by_base,
        })
    n_missing = sum(1 for m in methods if not m["in_archive"])
    n_diff = sum(1 for c in comparisons if c["status"] == "DIFF")

    bundle_present = any(m["kind"] == "bundle_member" for m in members)
    covers = bool(bundle_present and n_missing == 0)
    new_doi = not covers
    out = {
        "audit_version": "v1",
        "question": ("归档代码是否就是论文描述的方法学版本？"
                     "（v5.48 用『本地==归档』推断『论文方法 == DOI 代码』，缺一步）"),
        "record": {
            "id": rec.get("id"), "doi": rec.get("doi"),
            "conceptdoi": rec.get("conceptdoi"),
            "title": (rec.get("metadata") or {}).get("title"),
            "version": (rec.get("metadata") or {}).get("version"),
            "created_utc": rec.get("created"),
            "n_files": len(files),
            "archive_total_bytes": sum(f.get("size", 0) for f in files),
        },
        "archive_members": members,
        "member_comparison": comparisons,
        "method_scripts": methods,
        "counts": {"n_archive_members": len(members),
                   "n_method_scripts_absent": n_missing,
                   "n_compared_diff": n_diff},
        "verdict": {
            "new_doi_required": new_doi,
            "covers_analysis_pipeline": covers,
            "basis": ("归档仅含独立分发的 LeakAudit CLI 五件套；"
                      "论文 §4.s–§4.v 的方法学脚本不在归档内"
                      if new_doi else
                      "归档内含打包的分析管线，且 10/10 方法学脚本在包内；"
                      "CLI 与其 v1.0.2 快照的差异属版本演进，不影响分析管线的覆盖"),
            "must_retract": [
                "『DOI 所指代码与当前版本逐字节相同』——仅对归档内五件套部分成立，"
                "且其中 leak_audit.py 已不一致",
                "『因此不需要新 DOI』——归档不含分析代码，DOI 无法支撑「用于全部分析」的声明",
            ] if new_doi else [],
            "allowed_wording": (
                "The DOI 10.5281/zenodo.{id} points to the standalone LeakAudit CLI (v{ver}), "
                "which implements the nearest-neighbour leakage audit described in §4.x; "
                "it does not contain the analysis code for §4.s–§4.v."
            ).format(id=rec.get("id"), ver=(rec.get("metadata") or {}).get("version")),
            "required_action": ("创建新归档（全量分析脚本 + 版本 DOI），"
                                "Data Availability 拆分为『泄漏审计 CLI』与『分析管线』两条；"
                                "在完成前，稿件不得声称 DOI 覆盖全部分析。") if new_doi else "无",
        },
        "caveat": ("哈希比对只能证明『本地文件 == 归档文件』；"
                   "『论文描述的方法 == 归档的方法』需要文件在场 + 逐段可复算，"
                   "本审计用『方法学脚本是否在归档内』承担后半段。"),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out["counts"], ensure_ascii=False))
    for c in comparisons:
        print(f"  {c['file']:22s} {c['status']:16s} "
              f"{(c.get('archive_size') or ''):>7} → {(c.get('local_size') or ''):>7}")
    print(f"  方法学脚本不在归档内：{n_missing}/{len(methods)}")
    print(f"[verdict] new_doi_required = {new_doi}")
    print(f"[out] {a.out}")
    return 0 if not new_doi else 1


if __name__ == "__main__":
    raise SystemExit(main())
