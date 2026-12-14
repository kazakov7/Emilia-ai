"""Archive project-related notebooks and list small public-to-the-workspace metadata."""
import concurrent.futures
import json
from pathlib import Path
import re
import shutil
import subprocess

from progress import ROOT, WORK, atomic_json, digest

ARCHIVE = WORK / "archive"
KAGGLE = ROOT / ".venv/bin/kaggle"
CANDIDATES = (
    "emilia-gemma-teaching-check", "emilia-korean-teacher-search", "emilia-salom",
    "gemma-rag-v3-40", "gemma-quality-v2-100", "emilia-quality-v2-100",
    "emilia-multicorpus-training", "emilia-translation-stage-2", "emilia-translation-pilot",
    "gemma-qlora-v3", "gemma4-qlora-kaggle", "gemma4-korean-tutor-demo",
    "emilia-kgiu-quality-comparison-v1", "emilia-kgiu-uzbek-training-v1",
    "emilia-ai-2-0-model-test", "notebook38e5438bf7",
)


def capture(*args):
    return subprocess.run([KAGGLE, "kernels", *args], capture_output=True, text=True,
                          timeout=35, check=False)


def inspect(slug):
    folder = ARCHIVE / slug
    folder.mkdir(exist_ok=True)
    ref = "kevindev03/" + slug
    pull = capture("pull", ref, "-m", "-p", folder) if not list(folder.glob("*.ipynb")) else None
    listing = capture("files", ref, "--csv", "--page-size", "200")
    if listing.returncode == 0:
        (folder / "output-files.csv").write_text(listing.stdout)
    notebooks = []
    for path in folder.glob("*.ipynb"):
        doc = json.loads(path.read_text())
        code = "\n".join("".join(cell["source"]) for cell in doc["cells"]
                         if cell["cell_type"] == "code")
        ids = sorted(set(re.findall(r"""["']((?:Qwen|google|unsloth|FINGU-AI|Soyoung97)/[a-zA-Z0-9_.-]+)["']""", code)))
        notebooks.append({"path": str(path.relative_to(ROOT)), "sha256": digest(path),
                          "cells": len(doc["cells"]), "model_ids": ids})
    metadata = folder / "kernel-metadata.json"
    meta = json.loads(metadata.read_text()) if metadata.exists() else {}
    return {"ref": ref, "notebooks": notebooks, "private": meta.get("is_private"),
            "dataset_sources": meta.get("dataset_sources"), "kernel_sources": meta.get("kernel_sources"),
            "pull_exit": pull.returncode if pull else 0, "files_exit": listing.returncode}


if __name__ == "__main__":
    home = Path.home()
    local = [*home.joinpath("Downloads").glob("*[Ee][Mm][Ii][Ll][Ii][Aa]*"),
             *home.joinpath("Documents/Codex").rglob("*[Ee][Mm][Ii][Ll][Ii][Aa]*.ipynb")]
    backups = {}
    for path in local:
        if path.suffix not in {".zip", ".ipynb"} or not path.is_file():
            continue
        checksum = digest(path)
        backup = ARCHIVE / f"{checksum[:12]}-{path.name}"
        if not backup.exists():
            shutil.copy2(path, backup)
        assert digest(backup) == checksum
        backups[str(path)] = {"path": str(backup.relative_to(ROOT)), "sha256": checksum}
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as worker:
        remote = list(worker.map(inspect, CANDIDATES))
    atomic_json(ARCHIVE / "inventory.json", {"remote": remote, "local": backups})
    for row in remote:
        print(row)
