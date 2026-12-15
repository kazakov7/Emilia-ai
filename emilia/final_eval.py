"""Run an already frozen tutor on private evaluation prompts."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

from .baseline import checksum, spec_for, sync_row
from .runtime import environment


def evaluate(tutor, prompts, stream):
    for row in prompts:
        start = monotonic()
        answer, error = "", None
        try:
            answer = tutor(row["question"], history=[])
        except (RuntimeError, ValueError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        sync_row(stream, {"id": row["id"], "answer": answer, "error": error,
                          "seconds": monotonic() - start})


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
    original = spec_for("gemma-tutor")
    for key in ("model_id", "revision", "adapter", "gemma", "quantize", "max_new_tokens",
                "no_repeat_ngram_size", "cpu_nf4", "cuda_fp32_compute"):
        if getattr(original, key) != candidate["model_spec"][key]:
            raise ValueError(f"Mounted model setting differs from the frozen configuration: {key}")
    original_path = Path(original.adapter)
    for name, expected in candidate.get("original_adapter_files", {}).items():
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
