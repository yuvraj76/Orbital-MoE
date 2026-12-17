#!/usr/bin/env python3
"""Verify the source archive and its simulator manifest without running experiments."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import subprocess


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="Reject every extra file except Git metadata")
    args = parser.parse_args()
    if sys.flags.optimize or sys.version_info < (3, 10) or not sys.platform.startswith("linux"):
        raise ValueError("Use Linux and Python 3.10 or newer without -O")
    manifest_path = root / "MANIFEST_SHA256.json"
    if manifest_path.is_symlink():
        raise ValueError("Manifest must be a regular file")
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    if manifest.get("schema") != "orbital_moe_source_package_v1":
        raise ValueError("Unexpected package manifest schema")
    files = manifest["files"]
    if args.strict:
        def entries(folder):
            for p in folder.iterdir():
                if p == root / ".git":
                    continue
                if p.is_symlink():
                    raise ValueError("Unexpected symbolic link: " + str(p))
                if p.is_dir():
                    yield from entries(p)
                else:
                    yield p.relative_to(root).as_posix()
        extras = set(entries(root)) - set(files) - {manifest_path.name}
        if extras:
            raise ValueError(f"Files outside the release manifest: {sorted(extras)[:5]}")
    for relative, entry in files.items():
        rel = Path(relative)
        path = root / rel
        if rel.is_absolute() or ".." in rel.parts or path.is_symlink() or root not in path.resolve().parents:
            raise ValueError("Unsafe manifest path: " + relative)
        if not path.is_file():
            raise ValueError("Missing package file: " + relative)
        data = path.read_bytes()
        if len(data) != entry["bytes"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError("Package file differs: " + relative)
    actual_python = {str(p.relative_to(root)) for p in root.rglob("*.py") if ".git" not in p.parts}
    if not actual_python <= set(files):
        raise ValueError("Unmanifested Python source. Keep virtual environments outside the checkout. "
                         + str(sorted(actual_python - set(files))[:3]))
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root / "simulator"))
    import common
    import policies
    common.verify_release()
    plan = common.read_plan()
    policies.verify_sources()
    print(f"Verified {len(files)} package files and {len(plan['tasks'])} planned full-stream tasks.")
    subprocess.run([sys.executable, "-B", str(root / "study/verify_study.py")], check=True)


if __name__ == "__main__":
    main()
