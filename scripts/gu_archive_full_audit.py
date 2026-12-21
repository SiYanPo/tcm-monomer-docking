#!/usr/bin/env python3
"""gu_archive_full_audit.py - full-collection byte audit of the Gu et al. 2025 deposit.

Extends gu_archive_audit.json from four targets to all targets: hashes every
inactives.sdf and active_decoys.smi in DTEBV-D, DRSM-D and checks identity of the
68 shared targets. Writes an added `full_collection_audit` block into the frozen
JSON (existing fields kept) and updates post_deposit_files sha16.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

BASE = Path("C:/casf_run/gu/extracted/VSDS_VD")
DATA = Path("G:/Work Buddy/本地文件/2026-11-16-21-31-31/datasets")
OUT = DATA / "gu_archive_audit.json"
FILES = ["inactives.sdf", "active_decoys.smi"]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    sets = {c: {x.name for x in (BASE / c).iterdir() if x.is_dir()}
            for c in ["DTEBV-D", "DRSM-D", "DLSCL-D"]}
    common = sorted(sets["DTEBV-D"] & sets["DRSM-D"])
    rows = []
    identical = 0
    differing = []
    for t in common:
        for fn in FILES:
            a = BASE / "DTEBV-D" / t / fn
            b = BASE / "DRSM-D" / t / fn
            if not (a.exists() and b.exists()):
                differing.append({"target": t, "file": fn, "reason": "missing"})
                continue
            ha, hb = sha(a), sha(b)
            same = ha == hb
            identical += int(same)
            if not same:
                differing.append({"target": t, "file": fn, "sha_dtebv": ha[:16], "sha_drsm": hb[:16]})
    block = {
        "checked_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "method": "SHA-256 over full bytes of inactives.sdf and active_decoys.smi for every shared target",
        "targets": {"DTEBV-D": len(sets["DTEBV-D"]), "DRSM-D": len(sets["DRSM-D"]), "DLSCL-D": len(sets["DLSCL-D"])},
        "shared_targets": len(common),
        "files_compared": len(common) * len(FILES),
        "identical_files": identical,
        "differing_files": differing,
        "drsm_subset_of_dtebv": sets["DRSM-D"] <= sets["DTEBV-D"],
        "verdict": ("DTEBV-D and DRSM-D are byte-identical on every shared target; DRSM-D is a strict subset of DTEBV-D"
                    if identical == len(common) * len(FILES) and sets["DRSM-D"] <= sets["DTEBV-D"] else "differences found"),
    }
    d = json.loads(OUT.read_text(encoding="utf-8"))
    d["full_collection_audit"] = block
    OUT.write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    pj = DATA / "post_deposit_files.json"
    inv = json.loads(pj.read_text(encoding="utf-8"))
    for f in inv["files"]:
        if f["file"] == "gu_archive_audit.json":
            f["sha16"] = hashlib.sha256(OUT.read_bytes()).hexdigest()[:16]
    pj.write_text(json.dumps(inv, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(block)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
