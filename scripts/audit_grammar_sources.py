"""Inventory existing grammar material without exposing questions or answers."""
import ast
from collections import Counter
import json
from zipfile import ZipFile

from progress import WORK, atomic_json, digest


def main():
    archive = WORK / "archive"
    dataset, = archive.glob("*-emilia_kgiu_dataset.zip")
    prior = archive / "gemma-rag-v3-40/gemma-rag-v3-40.py"
    tree = ast.parse(prior.read_text())
    prompts, = (ast.literal_eval(node.value) for node in tree.body
                if isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "PROMPTS" for t in node.targets))
    with ZipFile(dataset) as bundle:
        manifest = json.loads(bundle.read("source_manifest.json"))
        cards = [json.loads(line) for line in bundle.read("grammar_cards_uz.jsonl").splitlines()]
        splits = {name: [json.loads(line) for line in bundle.read(f"{name}.jsonl").splitlines()]
                  for name in ("train", "validation", "test")}
    families = {name: {row["grammar_family_id"] for row in rows} for name, rows in splits.items()}
    pair_overlap = {f"{a}/{b}": len(families[a] & families[b])
                    for i, a in enumerate(splits) for b in tuple(splits)[i + 1:]}
    report = {
        "archive_sha256": digest(dataset), "prior_notebook_source_sha256": digest(prior),
        "prior_evaluation_rows": len(prompts),
        "prior_card_ids": sorted({card for row in prompts for card in row["cards"]}),
        "grammar_cards": len(cards), "grammar_families": len({r["grammar_family_id"] for r in cards}),
        "review_status": dict(Counter(str(r["review_status"]) for r in cards)),
        "legacy_split_rows": {name: len(rows) for name, rows in splits.items()},
        "legacy_family_overlap": pair_overlap,
        "source_project": manifest["source_project"],
        "usage_status": "archive only; third-party rights and individual cards require review",
    }
    assert len({card["grammar_id"] for card in cards}) == len(cards)
    path = WORK / "evidence/S06/preparation/legacy-grammar-audit.json"
    atomic_json(path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
