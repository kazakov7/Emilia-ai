"""Build a dedicated, private version with a job manifest embedded as data."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

from build_notebook import BASE_FILES, ROOT, build
from jobs import begin
from progress import WORK, atomic_json, digest, locked_state

REF = "kevindev03/emilia-ai-2-0-codex"
IMAGE = ("gcr.io/kaggle-private-byod/python@sha256:"
         "fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf")
BASE_MODEL_SOURCE = "google/gemma-4/Transformers/gemma-4-12b-it/2"
ALTERNATE_MODELS = {
    "google/gemma-4/Transformers/gemma-4-26b-a4b-it/1",
    "google/gemma-4/Transformers/gemma-4-31b-it/1",
}
STAGES = {"smoke": "S04", "baseline": "S04", "evaluate_dev": "S05",
          "methods": "S08", "integration": "S09", "train_smoke": "S11", "train": "S11",
          "compare": "S11", "candidate": "S12", "regression": "S09"}


def retired_prompts():
    with locked_state() as state:
        if state["step"] != "S09":
            raise ValueError("Retired evaluations are only available during regression")
        selections = state.get("regression_holdouts")
        if not selections:
            selection = state.get("regression_holdout")
            if not selection:
                from seal_eval import HOLDOUT

                retired = json.loads((ROOT / state["final_evaluation"]["retired_set"]).read_text())
                selection = {"path": HOLDOUT, "sha256": retired["heldout_sha256"],
                             "criteria_path": state["grading_criteria"]["path"],
                             "criteria_sha256": state["grading_criteria"]["sha256"]}
            selections = [selection]
        sealed = (state.get("evaluation_holdout") or {}).get("sha256")
        rows, sources, tasks = [], [], {}
        for selection in selections:
            holdout = ROOT / selection["path"]
            criteria_path = ROOT / selection["criteria_path"]
            holdout_sha, criteria_sha = selection["sha256"], selection["criteria_sha256"]
            if digest(holdout) != holdout_sha or digest(criteria_path) != criteria_sha or holdout_sha == sealed:
                raise ValueError("Only the explicitly retired evaluation sets can be used for regression")
            assessment = json.loads(criteria_path.read_text())
            criteria = assessment.get("criteria", assessment)
            prompts = [json.loads(line) for line in holdout.read_text().splitlines()]
            if (len(prompts) != 30 or len(criteria) != 30 or {row["id"] for row in prompts} != set(criteria)
                    or set(criteria).intersection(tasks)):
                raise ValueError("Retired evaluation IDs must be unique and match the grading criteria")
            new_tasks = {identifier: item["task"] for identifier, item in criteria.items()}
            rows.extend({"question_id": row["id"], "question": row["question"], "task": new_tasks[row["id"]]}
                        for row in prompts)
            sources.append({"prompt_sha256": holdout_sha, "criteria_sha256": criteria_sha})
            tasks.update(new_tasks)
    metadata = sources[0] if len(sources) == 1 else {"sources": sources}
    return rows, {**metadata, "tasks": tasks}


def stage(mode, run_id, cpu=False, trained_artifact=None, review_answers=False, model_source=None, thinking=False,
          structured_correction=False, task=None):
    if review_answers and mode not in {"candidate", "regression"}:
        raise ValueError("Answer review is available for tutor evaluations")
    if model_source and (model_source not in ALTERNATE_MODELS or trained_artifact or cpu
                         or mode not in {"candidate", "regression"}):
        raise ValueError("Alternate models require a supported GPU tutor evaluation with matching weights")
    if thinking and not model_source:
        raise ValueError("This thinking experiment requires an unadapted model")
    if structured_correction and not review_answers:
        raise ValueError("Structured correction requires answer review")
    if task and (mode not in {"candidate", "regression"} or task not in {"G", "KU", "UK", "C"}):
        raise ValueError("Task filtering is available for tutor evaluations")
    adapter_modes = {"compare", "candidate", "regression"}
    if mode in adapter_modes and not model_source:
        if not trained_artifact or not re.fullmatch(r"[\w-]+/[\w-]+", trained_artifact["dataset"]):
            raise ValueError("A private adapter dataset reference is required")
        for key in ("weights_sha256", "config_sha256"):
            if not re.fullmatch(r"[0-9a-f]{64}", trained_artifact[key]):
                raise ValueError(f"Invalid adapter fingerprint: {key}")
    folder = WORK / "jobs" / run_id
    staging = folder / "staging"
    staging.mkdir(parents=True, exist_ok=False)
    files = list(BASE_FILES)
    extras = {}
    model_run = mode != "smoke"
    if model_run:
        files.append("emilia/baseline.py")
        if mode == "evaluate_dev":
            files.append("emilia/diagnostics.py")
        rows = json.loads((ROOT / "data/dev.json").read_text())
        extras["job-prompts.json"] = [{k: r[k] for k in ("question_id", "question", "task")}
                                       for r in rows]
    if mode in {"methods", "integration", "train_smoke", "train", *adapter_modes}:
        files.extend(["emilia/tutor.py", "emilia/correction.py", "emilia/morphology.py", "emilia/particles.py",
                      "emilia/routing.py", "emilia/retrieval.py",
                      "data/verified_grammar.json"])
        if mode in {"train_smoke", "train"}:
            files.extend(["emilia/training.py", "emilia/training_data.py",
                          "data/training/targeted-cases.tsv"])
        elif mode not in {"candidate", "regression"}:
            files.append(f"emilia/{mode}.py")
        if mode in adapter_modes:
            files.extend(["emilia/integration.py", "emilia/adapters.py"])
    if mode == "methods":
        with (ROOT / "data/preparation/correction_controls.tsv").open() as stream:
            extras["job-prompts.json"].extend(
                {"question_id": r["id"], "question": r["input_ko"] + " Gapni tekshir va sababini ayt.", "task": "C"}
                for r in csv.DictReader(stream, delimiter="\t"))
    regression = None
    if mode == "regression":
        prompts, regression = retired_prompts()
        dev_ids = {row["question_id"] for row in extras["job-prompts.json"]}
        if dev_ids.intersection(row["question_id"] for row in prompts):
            raise ValueError("A retired evaluation ID collides with a development ID")
        extras["job-prompts.json"].extend(prompts)
    if task:
        extras["job-prompts.json"] = [row for row in extras["job-prompts.json"] if row["task"] == task]
    contents = {name: digest(ROOT / name) for name in
                (*files, "scripts/stage_kaggle.py", "scripts/build_notebook.py")}
    contents.update({name: hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
                     for name, value in extras.items()})
    metadata = {
        "id": REF, "title": "Emilia AI 2.0 Codex", "code_file": "EMILIA_AI_2_0.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": model_run, "enable_internet": model_run,
        "dataset_sources": [], "competition_sources": [],
        "kernel_sources": ["kevindev03/emilia-kgiu-uzbek-training-v1",
                           "kevindev03/emilia-multicorpus-training",
                           "kevindev03/emilia-translation-stage-2",
                           "kevindev03/gemma4-qlora-kaggle"] if model_run else [],
        "model_sources": [model_source or BASE_MODEL_SOURCE] if model_run else [],
        "docker_image": IMAGE,
        "machine_shape": "NvidiaTeslaT4" if model_run else "",
    }
    if mode in {"evaluate_dev", "integration", "train_smoke", "train", *adapter_modes}:
        metadata["kernel_sources"] = ["kevindev03/gemma4-qlora-kaggle"]
    if mode in adapter_modes and not model_source:
        metadata["dataset_sources"] = [trained_artifact["dataset"]]
        contents["trained_artifact"] = hashlib.sha256(
            json.dumps(trained_artifact, sort_keys=True).encode()
        ).hexdigest()
    if mode == "methods":
        metadata.update(kernel_sources=[], model_sources=[])
    if model_source:
        metadata["kernel_sources"] = []
        model_spec = {"model_id": f"/kaggle/input/models/{model_source.lower()}", "revision": None,
                      "gemma": True, "max_new_tokens": 768 if thinking else 320, "thinking": thinking}
    else:
        model_spec = None
    if cpu:
        metadata.update(enable_gpu=False, machine_shape="")
    fingerprint = hashlib.sha256(json.dumps({"inputs": contents, "mode": mode, "kernel": metadata,
                                            "review_answers": review_answers, "model_spec": model_spec,
                                            "structured_correction": structured_correction, "task_filter": task},
                                            sort_keys=True).encode()).hexdigest()
    job = {"run_id": run_id, "input_fingerprint": fingerprint, "mode": mode, "device": "cpu" if cpu else "default"}
    if mode in adapter_modes and not model_source:
        job["trained_artifact"] = trained_artifact
    if model_source:
        job.update(model_spec=model_spec, model_source=model_source)
    if regression:
        job["retired_regression"] = regression
    if review_answers:
        job["review_answers"] = True
    if structured_correction:
        job["structured_correction"] = True
    if task:
        job["task_filter"] = task
    extras["job-spec.json"] = job
    atomic_json(staging / "kernel-metadata.json", metadata)
    atomic_json(folder / "job-spec.json", job)
    output = staging / metadata["code_file"]
    build(mode, files, output, extra_files=extras)
    if regression:
        output.chmod(0o600)
    return fingerprint, staging


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=STAGES)
    parser.add_argument("run_id")
    parser.add_argument("--trained-artifact", type=Path)
    parser.add_argument("--review-answers", action="store_true")
    parser.add_argument("--model-source", choices=sorted(ALTERNATE_MODELS))
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--structured-correction", action="store_true")
    parser.add_argument("--task", choices=("G", "KU", "UK", "C"))
    args = parser.parse_args()
    artifact = json.loads(args.trained_artifact.read_text()) if args.trained_artifact else None
    fingerprint, staging = stage(args.mode, args.run_id, trained_artifact=artifact, review_answers=args.review_answers,
                                 model_source=args.model_source, thinking=args.thinking,
                                 structured_correction=args.structured_correction, task=args.task)
    if not begin(WORK, STAGES[args.mode], args.run_id, fingerprint, REF):
        sys.exit("An active job already owns this step")
    print(staging)
