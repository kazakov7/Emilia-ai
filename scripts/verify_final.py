"""Verify the private final output before preparing a grading packet."""
import argparse
import json
from random import Random

from progress import WORK, atomic_json, digest


def verify(job):
    spec = json.loads((job / "job-spec.json").read_text(encoding="utf-8"))
    output = job / "output/emilia"
    manifest = json.loads((output / "run-manifest.json").read_text(encoding="utf-8"))
    if spec.get("mode") != "evaluate_final" or spec["run_id"] != job.name:
        raise ValueError("Unexpected final evaluation job")
    if any(manifest.get(key) != value for key, value in spec.items()):
        raise ValueError("Final run manifest does not match its job specification")
    path = output / "final-answers.jsonl"
    if digest(path) != manifest["answers_sha256"]:
        raise ValueError("Final answer checksum mismatch")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    expected = set(spec.get("evaluation_ids", [f"E{i:02}" for i in range(1, 31)]))
    if len(expected) != 30 or len(rows) != manifest["rows"] or len(rows) != 30 or {r["id"] for r in rows} != expected:
        raise ValueError("Final output must contain all 30 unique evaluation IDs")
    return rows


def prepare_grading(job):
    rows = verify(job)
    packet = [{"id": row["id"], "answer": row["answer"], "error": row["error"]} for row in rows]
    Random(42).shuffle(packet)
    target = job / "grading-packet.json"
    atomic_json(target, packet)
    return {"rows": len(packet), "technical_errors": sum(bool(row["error"]) for row in packet),
            "blank_answers": sum(not row["answer"].strip() for row in packet),
            "grading_packet_sha256": digest(target)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    args = parser.parse_args()
    print(json.dumps(prepare_grading(WORK / "jobs" / args.run_id)))
