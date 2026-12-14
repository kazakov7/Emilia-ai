"""Prepare split hashes without exposing private evaluation prompts."""
import base64
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import unicodedata

from progress import ROOT, WORK, atomic_json, digest

EXPECTED = "c164652498349864ff14d62b3586a0eacc97d5a13eeccb3af479418469cb6d8a"
HOLDOUT = WORK / "holdout" / "EMILIA_blind30.jsonl"
DEV = ROOT / "data/dev.tsv"


def normalized(text):
    return re.sub(r"[^\w]", "", unicodedata.normalize("NFKC", text).casefold())


def seal():
    doc = (ROOT / "EMILIA_CODEX_MASTER.md").read_text()
    marker = "\x60" * 3
    opening = marker + "emilia-blind30-gzip-base64\n"
    if doc.count(opening) != 1:
        raise ValueError("Expected one sealed block")
    encoded = "".join(doc.split(opening, 1)[1].split(marker, 1)[0].split())
    if not 0 < len(encoded) <= 8000:
        raise ValueError("Invalid sealed block length")
    packed = base64.b64decode(encoded, validate=True)
    with gzip.GzipFile(fileobj=io.BytesIO(packed), mode="rb") as stream:
        payload = stream.read(4747)
    if len(payload) != 4746 or hashlib.sha256(payload).hexdigest() != EXPECTED:
        raise ValueError("Holdout checksum mismatch")
    rows = [json.loads(line) for line in payload.splitlines()]
    if (len(rows) != 30 or {r["id"] for r in rows} != {f"E{i:02}" for i in range(1, 31)}
            or any(set(r) != {"id", "question"} or not isinstance(r["question"], str)
                   or not r["question"].strip() for r in rows)
            or len({r["question"] for r in rows}) != 30):
        raise ValueError("Invalid holdout schema")
    HOLDOUT.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        with HOLDOUT.open("xb") as stream:
            stream.write(payload)
        HOLDOUT.chmod(0o600)
    except FileExistsError:
        if digest(HOLDOUT) != EXPECTED:
            raise ValueError("Existing holdout differs")
    return rows


def read_dev():
    with DEV.open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    for i, row in enumerate(rows, 1):
        row.update(question_id=f"D{i:02}", source="Original EMILIA development examples",
                   split="dev")
    counts = {task: sum(row["task"] == task for row in rows) for task in ("G", "KU", "UK", "C")}
    if counts != {"G": 10, "KU": 5, "UK": 5, "C": 10} or len(rows) != sum(counts.values()):
        raise ValueError("Unexpected development split counts")
    if any(not value.strip() for row in rows for value in row.values()):
        raise ValueError("Empty development field")
    if len({r["family_id"] for r in rows}) != len(rows):
        raise ValueError("Development family collision")
    return rows, counts


def check_overlap(holdout, records):
    queries = {normalized(r["question"]) for r in records}
    return [r["id"] for r in holdout if normalized(r["question"]) in queries]


if __name__ == "__main__":
    holdout = seal()
    dev, counts = read_dev()
    collisions = check_overlap(holdout, dev)
    if collisions:
        raise ValueError(f"Holdout overlap IDs: {collisions}")
    assert check_overlap([{"id": "fixture", "question": "안녕, 친구야!"}],
                         [{"question": "안녕 친구야"}]) == ["fixture"]
    atomic_json(ROOT / "data/dev.json", dev)
    atomic_json(WORK / "splits.json", {
        "dev": {"sha256": digest(ROOT / "data/dev.json"), "counts": counts},
        "holdout": {"sha256": digest(HOLDOUT), "rows": len(holdout)},
        "legacy30": {"verified": False},
        "training_inputs": [], "retrieval_inputs": [],
        "normalized_prompt_collisions": collisions,
    })
    print(f"Dev: {counts}; Holdout: {len(holdout)}; exact collisions: {len(collisions)}")
