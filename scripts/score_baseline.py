"""Apply the recorded Codex semantic review to S04 development outputs."""
from collections import Counter
import json

from progress import ROOT, WORK, atomic_json, digest

RUN = "s04-baseline-20261214-02"
OUT = WORK / "jobs" / RUN / "output/emilia"
# Per-variant accepted IDs, checked against data/dev.json and data/rubric.md.
ACCEPTED = {
    "qwen-kgiu": {10, 17},
    "qwen-base": set(),
    "qwen-multicorpus": {16, 17, 18},
    "qwen-translation": {2, 17, 18},
    "gemma-tutor": {2, 3, 5, 8, 9, 10, 12, 13, 14, 16, 17, 18, 19, 20, 21, 23, 24, 26, 28, 29, 30},
    "gemma-base": {1, 2, 3, 4, 5, 6, 7, 11, 13, 14, 18, 20, 21, 23, 25, 26, 28, 30},
    "qwen-kgiu-ngram3": {17},
}
GEMMA_ERRORS = {
    1: "Elapsed-time meaning correct. New example absent.",
    4: "Concessive meaning correct. New example absent.",
    6: "Degree relation correct. New example only in Uzbek.",
    7: "Immediate sequence correct. New Korean example absent.",
    11: "Postcards changed to letters.",
    15: "Strong wind changed to noise.",
    22: "Correction is right, reason wrongly claims 신발 lacks a final consonant and is in Korean.",
    25: "Action location fixed, but 오늘은 was unnecessarily changed to 오늘.",
    27: "Correction is right. Repetition replaces the requested particle explanation.",
}


def failure(row, case):
    if row["variant"] == "gemma-tutor":
        return GEMMA_ERRORS[int(row["id"][1:])]
    answer = row["answer"]
    words = answer.split()
    if words and Counter(words).most_common(1)[0][1] >= 12:
        return "Repeated output fails the requested content or explanation."
    if row["task"] in {"KU", "UK"}:
        return "Meaning, requested language or required register/format differs: " + case["required_facts"]
    if row["task"] == "C":
        return "The correction, validation or reason does not fulfill: " + case["required_facts"]
    return "The rule, its application or a requested example does not fulfill: " + case["required_facts"]


def main():
    manifest = json.loads((OUT / "run-manifest.json").read_text())
    predictions = OUT / "baseline-answers.jsonl"
    assert digest(predictions) == manifest["answers_sha256"]
    rows = [json.loads(s) for s in predictions.read_text().splitlines()]
    cases = {r["question_id"]: r for r in json.loads((ROOT / "data/dev.json").read_text())}
    ratings = []
    totals = {}
    for name, accepted in ACCEPTED.items():
        selected = [r for r in rows if r["variant"] == name]
        assert len(selected) == 30 and {r["id"] for r in selected} == set(cases)
        scores = Counter({k: 0 for k in ("G", "KU", "UK", "C")})
        for row in selected:
            case = cases[row["id"]]
            point = int(not row["error"] and int(row["id"][1:]) in accepted)
            scores[case["task"]] += point
            ratings.append({"variant": name, "id": row["id"], "task": case["task"], "score": point,
                            "reason": ("Meets: " + case["required_facts"]) if point else failure(row, case)})
        totals[name] = {**scores, "total": sum(scores.values())}
    report = {"grader": "Codex semantic review; no human review", "dataset": "dev30",
              "manifest_sha256": digest(OUT / "run-manifest.json"),
              "predictions_sha256": digest(predictions), "totals": totals, "ratings": ratings}
    path = WORK / "evidence/S04" / RUN / "semantic-review.json"
    atomic_json(path, report)
    print(json.dumps(totals, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
