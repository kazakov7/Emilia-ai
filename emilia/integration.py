"""Measure the normal tutor entry point on open development questions."""
from base64 import b64encode
from dataclasses import asdict
import gzip
import json
import subprocess
import sys
from time import monotonic

from .baseline import checksum, spec_for, sync_row
from .runtime import ModelSpec, environment


def measure_product(prompts, tutor, stream, variant="D"):
    for index, row in enumerate(prompts, start=1):
        start = monotonic()
        result = {}
        error = None
        try:
            result = tutor(row["question"], history=[], debug=True)
        except (RuntimeError, ValueError) as exc:
            error = f"{type(exc).__name__}: {exc}"
        sync_row(stream, {
            "id": row["question_id"],
            "task": row["task"],
            "variant": variant,
            "answer": result.get("answer", ""),
            "error": error,
            "card_ids": result.get("card_ids", []),
            "routed_tasks": result.get("tasks", ()),
            "direction": result.get("direction"),
            "validation": result.get("validation"),
            "seconds": monotonic() - start,
        })
        if index % 10 == 0 or index == len(prompts):
            print(f"EMILIA evaluation progress {index}/{len(prompts)}", flush=True)


def cold_start_checks(tutor):
    checks = [
        ("grammar", "친구를 만나러 가요 gapini tushuntir", [], None),
        ("translation", "Men hozir darsdaman. Koreyschaga o‘gir.", [], None),
        ("correction", "저는 빵를 사요. Gapni tekshir va sababini ayt.", [], None),
        ("mixed", "카페에서 차를 마셨어요. Gapni tekshir va o‘zbekchaga tarjima qil.", [], None),
        ("follow_up", "Nega bu yerda -에 ishlatilgan?",
         [{"role": "user", "content": "내일 시장에 가요."},
          {"role": "assistant", "content": "Ertaga bozorga boraman."}], None),
        ("missing_context", "Nega bu yerda -에 ishlatilgan?", [], None),
        ("blank", "", [], None),
        ("explicit_lesson", "Qoidani tushuntir.", [], "object"),
        ("no_matching_card", "에어컨 nimani anglatadi?", [], None),
    ]
    results = [{"id": key, **tutor(question, history=history, lesson_id=lesson, debug=True)}
               for key, question, history, lesson in checks]
    indexed = {row["id"]: row for row in results}
    assert all(indexed[key]["validation"] == "clarification" for key in ("blank", "missing_context"))
    assert indexed["follow_up"]["validation"] != "clarification"
    assert indexed["explicit_lesson"]["validation"] == "verified_lesson"
    assert not indexed["no_matching_card"]["card_ids"]
    return results


def run_integration(root):
    from .notebook import run

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.27.1",
                    "kiwipiepy==0.26.0", "peft==0.21.2", "bitsandbytes==0.51.0",
                    "accelerate==1.15.0"], check=True, timeout=480)
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")
    torch.manual_seed(42)
    manifest = json.loads((root / "job-spec.json").read_text())
    settings = manifest.get("model_spec")
    spec = asdict(ModelSpec(**settings) if settings else spec_for("gemma-tutor"))
    tutor = run({"root": root, "mode": "chat", "manifest": {**manifest, "model_spec": spec}})
    prompts = json.loads((root / "job-prompts.json").read_text())
    path = root.parent / "integration-answers.jsonl"
    with path.open("x", encoding="utf-8") as stream:
        measure_product(prompts, tutor, stream)
    if manifest["mode"] in {"candidate", "regression"}:
        manifest["cold_start_checks"] = cold_start_checks(tutor)
    manifest.update(rows=len(prompts), answers_sha256=checksum(path), spec=spec, seed=42,
                    peak_gpu_bytes=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())],
                    environment=environment(root))
    (root.parent / "run-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    payload = json.dumps({"manifest": manifest, "answers": path.read_text(encoding="utf-8")},
                         ensure_ascii=False).encode("utf-8")
    print("EMILIA_INTEGRATION_OUTPUT " + b64encode(gzip.compress(payload)).decode("ascii"), flush=True)
    return manifest
