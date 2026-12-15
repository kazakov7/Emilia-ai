"""Run an already frozen tutor on private evaluation prompts."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

from .baseline import checksum, sync_row
from .runtime import environment


def evaluate(tutor, prompts, stream):
    for index, row in enumerate(prompts, start=1):
        start = monotonic()
        answer, error = "", None
        try:
            answer = tutor(row["question"], history=[])
        except (RuntimeError, ValueError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        sync_row(stream, {"id": row["id"], "answer": answer, "error": error,
                          "seconds": monotonic() - start})
        if index % 10 == 0 or index == len(prompts):
            print(f"EMILIA evaluation progress {index}/{len(prompts)}", flush=True)


def run_final(root):
    from .notebook import run

    job = json.loads((root / "job-spec.json").read_text(encoding="utf-8"))
    if root.parent != Path("/kaggle/working/emilia") or checksum(Path(__file__)) != job["evaluator_sha256"]:
        raise ValueError("Unexpected final evaluation output directory or evaluator checksum")
    path = root / "candidate_manifest.json"
    if checksum(path) != job["candidate_sha256"]:
        raise ValueError("Frozen candidate manifest checksum mismatch")
    candidate = json.loads(path.read_text(encoding="utf-8"))
    for name, expected in candidate["product_files"].items():
        if checksum(root / name) != expected:
            raise ValueError(f"Frozen product file changed: {name}")
    source = json.loads((root / "blind-prompts.json").read_text(encoding="utf-8"))
    if hashlib.sha256(source.encode()).hexdigest() != job["holdout_sha256"]:
        raise ValueError("Evaluation prompt checksum mismatch")
    prompts = [json.loads(line) for line in source.splitlines()]
    if (len(prompts) != 30 or len({row["id"] for row in prompts}) != 30
            or any(set(row) != {"id", "question"} for row in prompts)
            or ("evaluation_ids" in job and sorted(r["id"] for r in prompts) != job["evaluation_ids"])):
        raise ValueError("Invalid private evaluation prompts")

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *candidate["packages"]],
                   check=True, timeout=480)
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the frozen Gemma candidate")
    torch.manual_seed(candidate["seed"])
    expected_path = Path("/kaggle/input/models") / candidate["model_source"].lower()
    if Path(candidate["model_spec"]["model_id"]) != expected_path or not expected_path.is_dir():
        raise ValueError("The frozen model version is not mounted")
    original_files = candidate.get("original_adapter_files", {})
    if original_files:
        original_path = Path(candidate["model_spec"]["adapter"])
        for name, expected in original_files.items():
            if checksum(original_path / name) != expected:
                raise ValueError(f"Original adapter checksum mismatch: {name}")
    tutor = run({"root": root, "mode": "chat", "manifest": candidate})
    output = root.parent / "final-answers.jsonl"
    with output.open("x", encoding="utf-8") as stream:
        evaluate(tutor, prompts, stream)
    report = {**job, "rows": len(prompts), "answers_sha256": checksum(output),
              "environment": environment(root)}
    (root.parent / "run-manifest.json").write_text(json.dumps(report), encoding="utf-8")
    return report
