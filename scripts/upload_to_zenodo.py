#!/usr/bin/env python
"""把分析管线归档发布为 Zenodo 新版本（评审 N2，v5.52）。

为什么需要它：现有 DOI 10.5281/zenodo.24939278 只含 LeakAudit CLI 五件套（0/10 分析脚本在场），
旗舰刊的 Data Availability 会判不合规。本脚本把 `tcm-docking-methods-*.tar.gz` 作为
**同一概念 DOI 的新版本**上传并发布，取得覆盖分析管线的 DOI。

安全设计（重要）：
  · **默认 --dry-run**：只打印将发送的元数据与文件清单，不产生任何写操作；
  · 真正上传需要显式 `--publish`，且必须存在环境变量 `ZENODO_TOKEN`（带 deposit:write）；
  · token 只从环境变量读，不落盘、不打印、不进日志。

用法：
  # 1) 先干跑，核对标题/版本/文件
  ZENODO_TOKEN=xxx python upload_to_zenodo.py --tarball <path> --version v1.1.0-methods
  # 2) 确认后发布
  ZENODO_TOKEN=xxx python upload_to_zenodo.py --tarball <path> --version v1.1.0-methods --publish
"""
from __future__ import annotations

import argparse
import json
import os
import ssl
import sys
import urllib.error
import urllib.request
from pathlib import Path

API = "https://zenodo.org/api"
CONCEPT_RECID = "24939277"          # 现有 DOI 的概念记录（所有版本共享）
DATA = Path("G:/Work Buddy/本地文件/2026-11-16-21-31-31/datasets")

TITLE = "tcm-monomer-docking: leakage-audit CLI and analysis pipeline (methods release)"
DESCRIPTION = """Analysis pipeline accompanying the manuscript on pool-construction effects in
virtual-screening enrichment. Contains the scripts, frozen result JSONs and figure sources for
the holdout evaluation, ceiling and reverse-ceiling tests, decoy-similarity gradient,
cross-scorer comparison, scaffold/substituent decomposition, LIT-PCBA leakage-controlled
sensitivity, the pre-registered P90 validation (negative result), the reporting checklist and
the self-match audit.

Scope note: this deposit covers the analysis code. The standalone leakage-audit CLI is archived
separately under the same concept DOI (v1.0.2)."""


def req(url, token=None, method="GET", data=None, headers=None, timeout=180):
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    h = {"User-Agent": "tcm-skill-publisher/1.0"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    if headers:
        h.update(headers)
    r = urllib.request.Request(url, data=data, headers=h, method=method)
    with urllib.request.urlopen(r, timeout=timeout, context=ctx) as resp:
        body = resp.read()
    return json.loads(body.decode("utf-8")) if body else {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tarball", required=True)
    ap.add_argument("--version", default="v1.1.0-methods")
    ap.add_argument("--publish", action="store_true")
    ap.add_argument("--out", default=str(DATA / "zenodo_deposit.json"))
    a = ap.parse_args()

    tb = Path(a.tarball)
    if not tb.exists():
        print(f"[ERROR] 找不到归档包：{tb}")
        return 2
    token = os.environ.get("ZENODO_TOKEN", "").strip()

    meta = {
        "metadata": {
            "title": TITLE,
            "version": a.version,
            "upload_type": "software",
            "description": DESCRIPTION,
            "creators": [{"name": "Si, Yanpo", "affiliation": "Henan University of Chinese Medicine"}],
            "license": "MIT",
            "keywords": ["virtual screening", "enrichment factor", "benchmark bias",
                         "decoy similarity", "holdout", "molecular docking"],
            "related_identifiers": [
                {"identifier": "10.1038/s42256-026-01331-8",
                 "relation": "isSupplementTo", "resource_type": "publication-article"},
                {"identifier": "10.48550/arXiv.2507.21404",
                 "relation": "cites", "resource_type": "publication-article"},
            ],
        }
    }

    print(f"[plan] 概念记录 {CONCEPT_RECID} → 新版本 {a.version}")
    print(f"[plan] 文件：{tb.name}（{tb.stat().st_size} bytes）")
    print(f"[plan] 标题：{TITLE}")
    print(f"[plan] 许可：MIT；类型：software")

    if not token:
        print("\n[BLOCKED] 未检测到 ZENODO_TOKEN。")
        print("  取 token：zenodo.org → 头像 → Applications → Personal access tokens →")
        print("  New token，勾选 deposit:write + deposit:actions。")
        print("  然后：ZENODO_TOKEN=xxx python upload_to_zenodo.py --tarball <path> --publish")
        return 3

    if not a.publish:
        # 干跑：只验证 token 与概念记录可读，不写
        try:
            rec = req(f"{API}/records/{CONCEPT_RECID}", token=token)
            print(f"[dry-run] token 可用，概念记录标题：{rec.get('metadata', {}).get('title')}")
        except urllib.error.HTTPError as e:
            print(f"[dry-run][ERROR] {e.code} {e.reason}")
            return 4
        print("[dry-run] 未发送任何写请求。确认无误后加 --publish。")
        return 0

    # 1) 基于最新版本创建新版本
    rec = req(f"{API}/records/{CONCEPT_RECID}/versions/latest", token=token)
    latest = rec.get("id")
    print(f"[1/4] 最新版本 id={latest}")
    try:
        dep = req(f"{API}/deposit/depositions/{latest}/actions/newversion", token=token, method="POST")
        draft_url = dep.get("links", {}).get("latest_draft")
    except urllib.error.HTTPError as e:
        # 上一次发布失败可能已留下草稿：Zenodo 会拒绝再开新版本（400）。
        # 此时复用已有草稿，而不是新建——否则会产生多份草稿互相冲突。
        print(f"[warn] newversion 返回 {e.code}，尝试复用已存在的草稿")
        draft_url = None
    if not draft_url:
        rec2 = req(f"{API}/records/{latest}", token=token)
        draft_url = (rec2.get("links") or {}).get("latest_draft")
    if not draft_url:
        print("[ERROR] 未拿到 draft 链接")
        return 5
    draft = req(draft_url, token=token)
    dep_id = draft.get("id")
    bucket = draft.get("links", {}).get("bucket")
    print(f"[2/4] 草稿 id={dep_id}")

    # 2) **保留**继承的 CLI 文件（v1.0.2 的 zip），使新版本同时含 CLI 与分析管线；
    #    这样概念 DOI 的任何一个版本都自洽，审稿人不必在两个 DOI 之间跳。
    kept = [f.get("filename") for f in draft.get("files", [])]
    print(f"[3/4] 保留继承文件：{kept}")

    # 3) 上传归档包（同名文件已存在时先删，避免 400）
    name = tb.name
    for f in draft.get("files", []):
        if f.get("filename") == name or f.get("key") == name:
            req(f"{API}/deposit/depositions/{dep_id}/files/{f['id']}", token=token, method="DELETE")
            print(f"[3/4] 已删除同名旧文件 {name}")
    up = urllib.request.Request(f"{bucket}/{name}", data=tb.read_bytes(), method="PUT",
                                headers={"Authorization": f"Bearer {token}",
                                         "Content-Type": "application/octet-stream",
                                         "User-Agent": "tcm-skill-publisher/1.0"})
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    with urllib.request.urlopen(up, timeout=600, context=ctx) as r:
        print(f"[3/4] 上传完成：{r.status}")

    # 4) 元数据 + 发布
    body = json.dumps(meta).encode("utf-8")
    req(f"{API}/deposit/depositions/{dep_id}", token=token, method="PUT", data=body,
        headers={"Content-Type": "application/json"})
    pub = req(f"{API}/deposit/depositions/{dep_id}/actions/publish", token=token, method="POST")
    out = {"deposition_id": dep_id, "doi": pub.get("doi"), "doi_url": pub.get("doi_url"),
           "conceptdoi": pub.get("conceptdoi"), "version": a.version,
           "files": [f.get("filename") for f in pub.get("files", [])],
           "tarball_bytes": tb.stat().st_size}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[4/4] 已发布：{out['doi']}")
    print(f"[out] {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
