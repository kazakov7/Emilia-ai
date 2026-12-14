"""Verify hashes recorded in a release manifest before any model loads."""
import argparse
import hashlib
import json
from pathlib import Path
import re


def verify_files(root, files):
    root = root.resolve()
    if not isinstance(files, dict) or not files:
        raise ValueError("Manifest must declare at least one file hash")
    for name, expected in files.items():
        candidate = (root / name).resolve()
        if Path(name).is_absolute() or not candidate.is_relative_to(root) or not candidate.is_file():
            raise ValueError(f"Invalid or missing artifact: {name}")
        if not isinstance(expected, str) or not re.fullmatch(r"[a-f0-9]{64}", expected):
            raise ValueError(f"Invalid SHA-256: {name}")
        with candidate.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Artifact checksum mismatch: {name}")
    return len(files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    print(f"Verified {verify_files(args.manifest.parent, manifest['files'])} release files")
