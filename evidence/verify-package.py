#!/usr/bin/env python3
"""Verify packaged evidence: every member of each *.tar.xz and every plain file listed in a
*.files.tsv must match its packaged SHA-256 and size. Standard library only.

Usage: python evidence/verify-package.py [EVIDENCE_DIR]
"""

import hashlib
import sys
import tarfile
from pathlib import Path

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
problems = checked = 0
for listing in sorted(root.rglob("*.files.tsv")):
    expected = {}
    for line in listing.read_text(encoding="utf-8").splitlines()[1:]:
        if line.strip():
            _original, packaged, size, path = line.split("\t", 3)
            expected[path] = (packaged, int(size))
    stem = listing.name[: -len(".files.tsv")]
    archive = listing.with_name(stem + ".tar.xz")
    found = {}
    if archive.exists():
        with tarfile.open(archive, "r:xz") as tar:
            for member in tar:
                if member.isfile():
                    data = tar.extractfile(member).read()
                    found[member.name] = (hashlib.sha256(data).hexdigest(), len(data))
    else:  # analysis directories are stored as plain files next to the listing
        base = listing.parent / "analysis"
        for path in expected:
            file = base / path
            if file.is_file():
                data = file.read_bytes()
                found[path] = (hashlib.sha256(data).hexdigest(), len(data))
    for path, value in expected.items():
        checked += 1
        if found.get(path) != value:
            problems += 1
            print(f"MISMATCH {listing.relative_to(root)}: {path}")
    for path in sorted(set(found) - set(expected)):
        problems += 1
        print(f"UNLISTED {listing.relative_to(root)}: {path}")
print(f"{checked} listed files checked, {problems} problems")
sys.exit(1 if problems else 0)
