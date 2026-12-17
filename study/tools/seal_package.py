#!/usr/bin/env python3
"""Maintainer packaging helper. Never use this to bypass a failed server checksum."""
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import study_common as c


def main():
    c.require(c.parent.verify_release(c.FROZEN) == c.PARENT_SHA, "Parent differs; do not seal")
    c.read_plan()
    files = {}
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT).as_posix()
        if rel in ("STUDY_MANIFEST.json", "SHA256SUMS") or "__pycache__" in path.parts:
            continue
        c.require(not path.is_symlink(), "Package contains a symlink")
        files[rel] = {"sha256": c.sha(path), "bytes": path.stat().st_size}
    c.write(ROOT / "STUDY_MANIFEST.json", {
        "schema": "orbital_moe_paper10_extension_source_v1", "campaign": c.CAMPAIGN,
        "parent_source_sha256": c.PARENT_SHA, "parent_plan_sha256": c.PARENT_PLAN_SHA,
        "files_sha256": c.digest(files), "files": files,
        "meaning": "Study runner, experiment plan, fixed inputs and reference result catalog"})
    paths = [ROOT / name for name in files] + [ROOT / "STUDY_MANIFEST.json"]
    (ROOT / "SHA256SUMS").write_text("".join(c.sha(p) + "  " + p.relative_to(ROOT).as_posix() + "\n"
                                            for p in sorted(paths)), encoding="utf8")
    print(c.verify_release())


if __name__ == "__main__":
    main()
