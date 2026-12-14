"""Paired development inference for existing EMILIA models and adapters."""
from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .runtime import Generator, ModelSpec, environment

QWEN = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
GEMMA_BASE = Path("/kaggle/input/models/google/gemma-4/transformers/gemma-4-12b-it/2")
QWEN_SYSTEM = ("Siz Emilia, koreys tilini o‘zbek tilida tushuntiradigan yordamchisiz. "
               "Tabiiy, aniq va tushunarli o‘zbekcha javob bering. Koreyscha misollarning "
               "yozilishi va ma’nosini saqlang. Kontekst yetishmasa, buni ochiq ayting.")
GEMMA_SYSTEM = ("Sen o‘zbekzabonlar uchun koreys tili o‘qituvchisisan. Tarjima so‘ralganda "
                "so‘ralgan tilda va uslubda (muloyim -요, rasmiy -습니다 yoki do‘stona) aniq, "
                "tabiiy javob ber. Grammatika so‘ralganda bevosita, sodda o‘zbekchada 4 qisqa "
                "gapgacha tushuntir; misollarni Hangulda yoz va o‘zbekcha ma’nosini ber. "
                "Kirish so‘zi, romanizatsiya va takrorlardan saqlan. Agar grammatika "
                "kartalari berilgan bo‘lsa, ularning savolga mos qoidalariga tayan.")
ADAPTERS = {
    "qwen-kgiu": ("emilia-kgiu-uzbek-training-v1", "emilia_adapter",
                  "384f6cd3568bf0b202d85c804046fee7007d20713605fcec5eaa8976629dbbcc"),
    "qwen-multicorpus": ("emilia-multicorpus-training", "emilia_adapter",
                         "acd42f8db5b5587dc133a95c4a7ede109f20da1033c31d23d6f04c595cc4e2b5"),
    "qwen-translation": ("emilia-translation-stage-2", "emilia_adapter",
                         "da3bbb1e54790056c4058496294ff6f1760c0ed6a9641ec692c88da712379189"),
    "gemma-tutor": ("gemma4-qlora-kaggle", "gemma4-12b-korean-tutor-lora",
                   "ee72069c80e0c80989329a47eb05d93b9e5bc60246ebe81be74dec9fee72896a"),
}


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def resolve_adapter(name, root=Path("/kaggle/input")):
    slug, directory, expected = ADAPTERS[name]
    parents = (root / "notebooks" / "kevindev03" / slug, root / slug)
    files = sorted({p for parent in parents for p in parent.rglob("adapter_model.safetensors")
                    if p.parent.name == directory})
    matches = [p.parent for p in files if checksum(p) == expected]
    if len(matches) != 1:
        raise ValueError(f"Expected one pinned adapter for {slug}, found {len(matches)}")
    return str(matches[0])


def spec_for(name):
    gemma = name.startswith("gemma")
    model = str(GEMMA_BASE) if gemma else QWEN
    revision = None if gemma else REVISION
    use_ngram = name == "qwen-kgiu-ngram3"
    adapter_name = "qwen-kgiu" if use_ngram else name
    adapter = resolve_adapter(adapter_name) if adapter_name in ADAPTERS else None
    return ModelSpec(model, revision, adapter=adapter, gemma=gemma,
                     max_new_tokens=220 if gemma else 192,
                     no_repeat_ngram_size=3 if use_ngram else 0)


def infer(generator, question, system):
    return generator([{"role": "system", "content": system},
                      {"role": "user", "content": question}])


def sync_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def run_baseline(root):
    job = json.loads((root / "job-spec.json").read_text())
    prompts = json.loads((root / "job-prompts.json").read_text())
    assert len(prompts) == len({r["question_id"] for r in prompts}) == 30
    smoke = {"D01", "D11", "D16", "D21"}
    prompts.sort(key=lambda row: (row["question_id"] not in smoke, row["question_id"]))
    out = root.parent
    output = out / "baseline-answers.jsonl"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.27.1",
                    "peft>=0.19", "bitsandbytes>=0.48", "accelerate>=1.10"],
                   check=True, timeout=480)
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for the paired Kaggle baseline")
    torch.manual_seed(42)
    specs = {}
    variants = ("qwen-kgiu", "qwen-base", "qwen-multicorpus", "qwen-translation",
                "gemma-tutor", "gemma-base", "qwen-kgiu-ngram3")
    with output.open("x", encoding="utf-8") as stream:
        for variant in variants:
            generator = None
            for index in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(index)
            load_error = None
            system = GEMMA_SYSTEM if variant.startswith("gemma") else QWEN_SYSTEM
            try:
                spec = spec_for(variant)
                specs[variant] = {**asdict(spec), "system_prompt_sha256":
                                  hashlib.sha256(system.encode()).hexdigest()}
                generator = Generator(spec)
                generator.load()
            except Exception as error:
                load_error = f"{type(error).__name__}: {error}"
                specs.setdefault(variant, {})["load_error"] = load_error
            print(f"Variant: {variant}, loaded: {load_error is None}", flush=True)
            for row in prompts:
                start = time.monotonic()
                answer, error = "", load_error
                if error is None:
                    try:
                        answer = infer(generator, row["question"], system)
                        error = None if answer else "empty_answer"
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"
                sync_row(stream, {"id": row["question_id"], "task": row["task"],
                                  "variant": variant, "answer": answer, "error": error,
                                  "seconds": round(time.monotonic() - start, 3),
                                  "prompt_sha256": hashlib.sha256(row["question"].encode()).hexdigest()})
                if row["question_id"] in smoke:
                    print(row["question_id"], "OK" if error is None else "ERROR", flush=True)
            specs[variant]["peak_cuda_bytes"] = [
                torch.cuda.max_memory_allocated(index) for index in range(torch.cuda.device_count())
            ]
            del generator
            gc.collect()
            torch.cuda.empty_cache()
    report = {**job, "environment": environment(root), "variants": specs, "seed": 42,
              "rows": len(variants) * len(prompts), "answers_sha256": checksum(output)}
    (out / "run-manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report
