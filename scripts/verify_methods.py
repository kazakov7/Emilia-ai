"""Verify the exact S08 output before semantic grading."""
import json
from pathlib import Path

from progress import ROOT, WORK, digest
import csv


def verify(job: Path):
    spec = json.loads((job / "job-spec.json").read_text())
    out = job / "output/emilia"
    manifest = json.loads((out / "run-manifest.json").read_text())
    if any(manifest.get(k) != v for k, v in spec.items()) or spec["run_id"] != job.name:
        raise ValueError("Manifest and local job specification differ")
    answers = out / "method-answers.jsonl"
    if digest(answers) != manifest["answers_sha256"]:
        raise ValueError("Answer checksum mismatch")
    expected = {}
    for case in json.loads((ROOT / "data/dev.json").read_text()):
        task = case["task"]
        variants = {"G": ("card", "generated"), "C": ("generated",),
                    "UK": ("plain", "glossary"), "KU": ("plain", "glossary")}[task]
        for variant in variants:
            expected[case["question_id"], variant] = task
    with (ROOT / "data/preparation/correction_controls.tsv").open() as f:
        for case in csv.DictReader(f, delimiter="\t"):
            expected[case["id"], "generated"] = "C"
    rows = [json.loads(line) for line in answers.read_text().splitlines()]
    if len(rows) != manifest["rows"] or len(rows) != len(expected) or len(rows) != 62:
        raise ValueError("Unexpected output count")
    if {(r["id"], r["variant"]): r["task"] for r in rows} != expected:
        raise ValueError("Unexpected or duplicate task/variant")
    return {"rows": len(rows), "errors": [(r["id"], r["variant"]) for r in rows
            if r["error"] or not r["answer"].strip()], "answers_sha256": digest(answers)}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    print(json.dumps(verify(WORK / "jobs" / parser.parse_args().run_id)))
