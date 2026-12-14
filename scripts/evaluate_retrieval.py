"""Repeat the labeled open-dev retrieval measurement without passing labels to the tutor."""
import json

from progress import ROOT, WORK, atomic_json, locked_state
from emilia.routing import route
from emilia.tutor import emilia


def main():
    directory = WORK / "evidence/S07/preparation"
    previous = json.loads((directory / "dev-retrieval-30.json").read_text())
    labels = {row["id"]: row for row in previous["rows"]}
    questions = json.loads((ROOT / "data/dev.json").read_text())
    assert len(questions) == len(labels) == 30
    rows = []
    for question in questions:
        prior = labels[question["question_id"]]
        expected = prior["expected"]
        cards = emilia.index.search(route(question["question"]))
        found = [card["id"] for card in cards]
        rows.append(dict(id=prior["id"], expected=expected, found=found,
                         previous_match=prior["match"],
                         match=expected in found if expected else not found))
    path = directory / "dev-retrieval-expanded.json"
    with locked_state() as state:
        atomic_json(path, {"scope": previous["scope"], "rows": rows})
        state["independent_work_evidence"] = str(path.relative_to(ROOT))
    print(sum(row["match"] for row in rows), "of", len(rows))
    for row in rows:
        if not row["match"]:
            print(row["id"], row["expected"], row["found"])


if __name__ == "__main__":
    main()
