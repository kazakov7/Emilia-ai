"""Score mounted Gemma adapters on the same open development prompts."""
from base64 import b64encode
from dataclasses import asdict, replace
import gzip
import json
import subprocess
import sys

from .baseline import checksum, spec_for
from .adapters import locate_trained_adapter
from .integration import measure_product
from .runtime import Generator, environment
from .tutor import Tutor, load_default_cards

VARIANTS = ("base", "base_rag", "original_rag", "trained_rag")


def run_comparison(root):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.27.1",
                    "kiwipiepy==0.26.0", "peft==0.21.2", "bitsandbytes==0.51.0",
                    "accelerate==1.15.0"], check=True, timeout=480)
    import torch
    from peft import PeftModel

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to compare the Gemma configurations")
    torch.manual_seed(42)
    job = json.loads((root / "job-spec.json").read_text())
    trained = locate_trained_adapter(job["trained_artifact"])
    prompts = json.loads((root / "job-prompts.json").read_text())
    original = spec_for("gemma-tutor")
    generator = Generator(replace(original, adapter=None))
    generator.load()
    cards = load_default_cards()
    path = root.parent / "comparison-answers.jsonl"
    with path.open("x", encoding="utf-8") as stream:
        for variant in VARIANTS:
            if variant == "original_rag":
                generator.model = PeftModel.from_pretrained(generator.model, original.adapter,
                                                            is_trainable=False).eval()
            elif variant == "trained_rag":
                base = generator.model.unload()
                generator.model = PeftModel.from_pretrained(base, trained, is_trainable=False).eval()
            tutor = Tutor(generator, () if variant == "base" else cards)
            measure_product(prompts, tutor, stream, variant=variant)
            print("Completed", variant, flush=True)
    manifest = {**job, "rows": len(prompts) * len(VARIANTS), "answers_sha256": checksum(path),
                "spec": asdict(original), "seed": 42, "trained_adapter_mount": str(trained),
                "peak_gpu_bytes": [torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())],
                "environment": environment(root)}
    (root.parent / "run-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    payload = json.dumps({"manifest": manifest, "answers": path.read_text(encoding="utf-8")},
                         ensure_ascii=False).encode("utf-8")
    print("EMILIA_COMPARISON_OUTPUT " + b64encode(gzip.compress(payload)).decode("ascii"), flush=True)
    return manifest
