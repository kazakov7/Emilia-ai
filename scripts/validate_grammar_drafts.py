"""Validate original, opt-in grammar drafts and report blind matches by ID only."""
import csv
import json
import re

from progress import ROOT, WORK, atomic_json, digest
from seal_eval import HOLDOUT, EXPECTED, normalized

SOURCE = ROOT / "data/preparation/grammar_cards.psv"
HANGUL = re.compile(r"[가-힣]")


def read_cards(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream, delimiter="|"))
    ids = {r["id"] for r in rows}
    if len(ids) != len(rows) or not 30 <= len(rows) <= 50:
        raise ValueError("Invalid corpus size or duplicate card IDs")
    cards = []
    for row in rows:
        if any(not isinstance(v, str) or not v.strip() for v in row.values()):
            raise ValueError(f"Invalid fields: {row['id']}")
        if row["compare"] not in ids or row["compare"] == row["id"]:
            raise ValueError(f"Invalid comparison: {row['id']}")
        for field in ("ko1", "ko2", "error", "fix"):
            if not HANGUL.search(row[field]):
                raise ValueError(f"Missing Hangul: {row['id']}/{field}")
        if row["error"] == row["fix"] or row["ko1"] == row["ko2"]:
            raise ValueError(f"Repeated content: {row['id']}")
        cards.append({
            "id": row["id"], "forms": row["forms"].split(";"), "meaning": row["meaning"],
            "attach_uz": row["attach_uz"], "rule_uz": row["rule_uz"],
            "contrast_uz": row["contrast_uz"], "limits_uz": row["limits_uz"],
            "examples": [{"ko": row[f"ko{i}"], "uz": row[f"uz{i}"]} for i in (1, 2)],
            "mistake": {"ko": row["error"], "fix": row["fix"], "why_uz": row["why_uz"]},
            "compare": [row["compare"]], "review": "draft",
            "source": {"reference_id": "nikl-grammar", "entry_verified": False,
                       "examples": "Original EMILIA examples"},
        })
    return cards


def main():
    cards = read_cards(SOURCE)
    if digest(HOLDOUT) != EXPECTED:
        raise ValueError("Blind set does not match its reference checksum")
    candidate_sentences = {normalized(text) for row in cards for text in (
        *(example["ko"] for example in row["examples"]), row["mistake"]["ko"],
        row["mistake"]["fix"])}
    dataset = [json.loads(line) for line in HOLDOUT.read_text().splitlines()]
    matches = sorted(row["id"] for row in dataset if any(
        len(sentence) >= 8 and sentence in normalized(row["question"])
        for sentence in candidate_sentences))
    output = ROOT / "data/preparation/grammar_cards.json"
    atomic_json(output, cards)
    evidence = WORK / "evidence/S06/preparation/original-grammar-drafts.json"
    atomic_json(evidence, {"source_sha256": digest(SOURCE), "artifact_sha256": digest(output),
                           "cards": len(cards), "examples": len(cards) * 2,
                           "blind_sentence_match_ids": matches, "review": "draft",
                           "inference_allowlisted": False, "training_allowlisted": False})
    print(f"{len(cards)} draft cards, {len(matches)} blind sentence matches")
    if matches:
        raise SystemExit("Drafts remain quarantined pending overlap review")


if __name__ == "__main__":
    main()
