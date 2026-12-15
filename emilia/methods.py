"""Paired S08 methods on open development prompts and correction controls."""
from base64 import b64encode
from dataclasses import asdict
import gzip
import json
import subprocess
import sys
import time

from .baseline import checksum, infer, spec_for, sync_row
from .runtime import Generator, environment
from .routing import normalize, route
from .tutor import Tutor, load_default_cards, SYSTEM

# Term-level original glosses; query matching never uses evaluation IDs.
LEXICON = (
    ("엽서", "pochta kartochkasi"), ("장", "yassi buyumlar sanoq birligi"),
    ("누나", "erkakning opasi"), ("사진", "surat"), ("주무", "hurmat bilan uxlamoq"),
    ("아직", "hali"), ("미루", "keyinga surmoq"), ("미리", "oldindan"),
    ("바람", "shamol"), ("창문", "deraza"), ("chipta", "표"), ("band qil", "예매하다"),
    ("muzey", "박물관"), ("dushanba", "월요일"), ("o‘tir", "앉다"),
    ("akam", "형 (erkak gapiruvchi)"), ("polni", "바닥을"), ("eshik", "문"),
    ("taqillat", "두드리다"),
)


def measure(root, generator, stream):
    tutor = Tutor(generator, load_default_cards())
    prompts = json.loads((root / "job-prompts.json").read_text())
    count = 0
    for row in prompts:
        q = row["question"]
        task = row["task"]
        variants = ("card", "generated") if task == "G" else (
            ("plain", "glossary") if task in {"UK", "KU"} else ("generated",))
        for variant in variants:
            start = time.monotonic()
            error = None
            answer = ""
            ids = []
            try:
                if variant == "card":
                    cards = tutor.index.search(route(q))
                    ids = [c["id"] for c in cards[:1]]
                    if ids:
                        answer = tutor("Qoidani tushuntir", lesson_id=ids[0])
                elif variant == "generated":
                    result = tutor(q, debug=True)
                    answer, ids = result["answer"], result["card_ids"]
                else:
                    system = SYSTEM
                    if variant == "glossary":
                        terms = [f"{a} — {b}" for a, b in LEXICON if normalize(a) in normalize(q)]
                        system += "\nLug‘at: " + "; ".join(terms)
                    answer = infer(generator, q, system)
                if not answer.strip():
                    error = "empty_answer"
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            sync_row(stream, dict(id=row["question_id"], variant=variant, task=task,
                                  answer=answer, error=error, card_ids=ids,
                                  seconds=time.monotonic()-start))
            count += 1
    return count


def run_methods(root):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.27.1",
                    "kiwipiepy==0.26.0", "bitsandbytes>=0.48", "accelerate>=1.10"],
                   check=True, timeout=480)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("GPU required")
    torch.manual_seed(42)
    spec = spec_for("qwen-base")
    generator = Generator(spec)
    generator.load()
    path = root.parent / "method-answers.jsonl"
    with path.open("x") as stream:
        count = measure(root, generator, stream)
    manifest = json.loads((root / "job-spec.json").read_text())
    manifest.update(rows=count, answers_sha256=checksum(path), spec=asdict(spec),
                    peak_gpu_bytes=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())],
                    environment=environment(root))
    (root.parent / "run-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    # Kaggle can retain the executed notebook even when its file bundle is absent.
    backup = json.dumps({"manifest": manifest, "answers": path.read_text(encoding="utf-8")},
                        ensure_ascii=False).encode()
    print("EMILIA_METHODS_OUTPUT " + b64encode(gzip.compress(backup)).decode("ascii"), flush=True)
    return manifest
