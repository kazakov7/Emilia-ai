"""Build a dedicated, private version with a job manifest embedded as data."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

from build_notebook import BASE_FILES, ROOT, build
from jobs import begin
from progress import WORK, atomic_json, digest

REF = "kevindev03/emilia-ai-2-0-codex"
IMAGE = ("gcr.io/kaggle-private-byod/python@sha256:"
         "fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf")


def stage(mode, run_id, cpu=False):
    folder = WORK / "jobs" / run_id
    staging = folder / "staging"
    staging.mkdir(parents=True, exist_ok=False)
    files = list(BASE_FILES)
    extras = {}
    if mode in {"baseline", "evaluate_dev", "methods"}:
        files.append("emilia/baseline.py")
        if mode == "evaluate_dev":
            files.append("emilia/diagnostics.py")
        rows = json.loads((ROOT / "data/dev.json").read_text())
        extras["job-prompts.json"] = [{k: r[k] for k in ("question_id", "question", "task")}
                                       for r in rows]
    if mode == "methods":
        files.extend(["emilia/methods.py", "emilia/tutor.py", "emilia/morphology.py",
                      "emilia/particles.py", "emilia/routing.py", "emilia/retrieval.py",
                      "data/verified_grammar.json"])
        with (ROOT / "data/preparation/correction_controls.tsv").open() as stream:
            extras["job-prompts.json"].extend(
                {"question_id": r["id"], "question": r["input_ko"] + " Gapni tekshir va sababini ayt.", "task": "C"}
                for r in csv.DictReader(stream, delimiter="\t"))
    contents = {name: digest(ROOT / name) for name in
                (*files, "scripts/stage_kaggle.py", "scripts/build_notebook.py")}
    contents.update({name: hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
                     for name, value in extras.items()})
    metadata = {
        "id": REF, "title": "Emilia AI 2.0 Codex", "code_file": "EMILIA_AI_2_0.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": mode in {"baseline", "evaluate_dev", "methods"}, "enable_internet": mode in {"baseline", "evaluate_dev", "methods"},
        "dataset_sources": [], "competition_sources": [],
        "kernel_sources": ["kevindev03/emilia-kgiu-uzbek-training-v1",
                           "kevindev03/emilia-multicorpus-training",
                           "kevindev03/emilia-translation-stage-2",
                           "kevindev03/gemma4-qlora-kaggle"] if mode in {"baseline", "evaluate_dev", "methods"} else [],
        "model_sources": ["google/gemma-4/Transformers/gemma-4-12b-it/2"] if mode in {"baseline", "evaluate_dev", "methods"} else [],
        "docker_image": IMAGE,
        "machine_shape": "NvidiaTeslaT4" if mode in {"baseline", "evaluate_dev", "methods"} else "",
    }
    if mode == "evaluate_dev":
        metadata["kernel_sources"] = ["kevindev03/gemma4-qlora-kaggle"]
    if mode == "methods":
        metadata.update(kernel_sources=[], model_sources=[])
    if cpu:
        metadata.update(enable_gpu=False, machine_shape="")
    fingerprint = hashlib.sha256(json.dumps({"inputs": contents, "mode": mode, "kernel": metadata},
                                            sort_keys=True).encode()).hexdigest()
    job = {"run_id": run_id, "input_fingerprint": fingerprint, "mode": mode, "device": "cpu" if cpu else "default"}
    extras["job-spec.json"] = job
    atomic_json(staging / "kernel-metadata.json", metadata)
    atomic_json(folder / "job-spec.json", job)
    build(mode, files, staging / metadata["code_file"], extra_files=extras)
    return fingerprint, staging


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("smoke", "baseline", "evaluate_dev", "methods"))
    parser.add_argument("run_id")
    args = parser.parse_args()
    fingerprint, staging = stage(args.mode, args.run_id)
    if not begin(WORK, "S08" if args.mode == "methods" else "S05" if args.mode == "evaluate_dev" else "S04", args.run_id, fingerprint, REF):
        sys.exit("An active job already owns this step")
    print(staging)
