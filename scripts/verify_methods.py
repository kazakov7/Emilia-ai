"""Verify exact-version S08 and S09 outputs before semantic grading."""
from base64 import b64decode
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

from progress import ROOT, WORK, atomic_json

def output_format(spec):
    if spec.get("mode") in {"integration", "candidate", "regression"}:
        return "integration-answers.jsonl", "EMILIA_INTEGRATION_OUTPUT "
    if spec.get("mode") == "compare":
        return "comparison-answers.jsonl", "EMILIA_COMPARISON_OUTPUT "
    return "method-answers.jsonl", "EMILIA_METHODS_OUTPUT "


def verify(job: Path):
    spec = json.loads((job / "job-spec.json").read_text())
    filename, _ = output_format(spec)
    out = job / "output/emilia"
    manifest = json.loads((out / "run-manifest.json").read_text())
    return verify_answers(job, manifest, (out / filename).read_bytes())


def verify_answers(job, manifest, answers):
    spec = json.loads((job / "job-spec.json").read_text())
    if any(manifest.get(k) != v for k, v in spec.items()) or spec["run_id"] != job.name:
        raise ValueError("Manifest and local job specification differ")
    checksum = hashlib.sha256(answers).hexdigest()
    if checksum != manifest["answers_sha256"]:
        raise ValueError("Answer checksum mismatch")
    cases = json.loads((ROOT / "data/dev.json").read_text())
    integrated = spec.get("mode") in {"integration", "candidate", "regression"}
    compared = spec.get("mode") == "compare"
    expected = {}
    for case in cases:
        task = case["task"]
        if compared:
            variants = ("base", "base_rag", "original_rag", "trained_rag")
        elif integrated:
            variants = ("D",)
        else:
            variants = {"G": ("card", "generated"), "C": ("generated",),
                        "UK": ("plain", "glossary"), "KU": ("plain", "glossary")}[task]
        for variant in variants:
            expected[case["question_id"], variant] = task
    if spec.get("mode") == "regression":
        expected.update({(key, "D"): task for key, task in spec["retired_regression"]["tasks"].items()})
    if not (integrated or compared):
        with (ROOT / "data/preparation/correction_controls.tsv").open() as f:
            for case in csv.DictReader(f, delimiter="\t"):
                expected[case["id"], "generated"] = "C"
    if spec.get("task_filter"):
        expected = {key: task for key, task in expected.items() if task == spec["task_filter"]}
    rows = [json.loads(line) for line in answers.splitlines()]
    if len(rows) != manifest["rows"] or len(rows) != len(expected):
        raise ValueError("Unexpected output count")
    if {(r["id"], r["variant"]): r["task"] for r in rows} != expected:
        raise ValueError("Unexpected or duplicate task/variant")
    durations = {}
    for row in rows:
        if "seconds" in row:
            durations.setdefault((row["task"], row["variant"]), []).append(row["seconds"])
    return {"rows": len(rows), "errors": [(r["id"], r["variant"]) for r in rows
            if r["error"] or not r["answer"].strip()], "answers_sha256": checksum,
            "peak_gpu_bytes": manifest.get("peak_gpu_bytes"),
            "latencies": [
                {"task": task, "variant": variant, "count": len(seconds),
                 "median_seconds": median(seconds), "total_seconds": sum(seconds)}
                for (task, variant), seconds in sorted(durations.items())
            ]}


def recover_from_notebook(job, notebook):
    spec = json.loads((job / "job-spec.json").read_text())
    filename, prefix = output_format(spec)
    executed = json.loads(notebook.read_text())
    matches = [
        line.removeprefix(prefix)
        for cell in executed["cells"]
        for output in cell.get("outputs", [])
        if output.get("output_type") == "stream" and output.get("name") == "stdout"
        for line in "".join(output["text"]).splitlines()
        if line.startswith(prefix)
    ]
    if len(matches) != 1:
        raise ValueError("Expected one evaluation backup in the executed notebook")
    backup = json.loads(gzip.decompress(b64decode(matches[0], validate=True)))
    answers = backup["answers"].encode("utf-8")
    result = verify_answers(job, backup["manifest"], answers)
    out = job / "output/emilia"
    out.mkdir(parents=True, exist_ok=True)
    answer_path = out / filename
    if answer_path.exists() and answer_path.read_bytes() != answers:
        raise ValueError("Recovered answers differ from the saved answer file")
    manifest_path = out / "run-manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != backup["manifest"]:
        raise ValueError("Recovered manifest differs from the saved manifest")
    answer_path.write_bytes(answers)
    atomic_json(manifest_path, backup["manifest"])
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    parser.add_argument("--executed-notebook", type=Path)
    args = parser.parse_args()
    job = WORK / "jobs" / args.run_id
    result = recover_from_notebook(job, args.executed_notebook) if args.executed_notebook else verify(job)
    print(json.dumps(result))
