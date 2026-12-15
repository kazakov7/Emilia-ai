"""Explicit notebook mode dispatch shared with command-line execution."""
from pathlib import Path
import json
import os

from .runtime import environment

MODES = ("smoke", "methods", "integration", "compare", "candidate", "regression", "baseline", "evaluate_dev", "train_smoke",
         "train", "resume", "evaluate_final",
         "chat", "verify_release")


def configure(root, mode=None):
    root = Path(root).resolve()
    mode = mode or os.environ.get("EMILIA_MODE", "smoke")
    if mode not in MODES:
        raise ValueError(f"Unknown EMILIA_MODE: {mode}")
    manifest = root / "candidate_manifest.json"
    if manifest.exists():
        config = json.loads(manifest.read_text())
    else:
        config = {}
    return {"root": root, "mode": mode, "manifest": config, "environment": environment(root)}


def run(config):
    mode = config["mode"]
    if mode == "smoke":
        result = {"mode": mode, "environment": config["environment"]}
        root = config["root"]
        job = root / "job-spec.json"
        if root == Path("/kaggle/working/emilia/source") and job.is_file():
            result.update(json.loads(job.read_text()))
            (root.parent / "run-manifest.json").write_text(json.dumps(result, indent=2))
        return result
    if mode == "chat":
        from dataclasses import replace
        from .tutor import Tutor, load_default_cards
        from .runtime import Generator, ModelSpec

        def generate(messages):
            nonlocal backend
            if backend is None:
                settings = config["manifest"].get("model_spec")
                if settings:
                    spec = ModelSpec(**settings)
                else:
                    from .baseline import spec_for
                    spec = spec_for("gemma-tutor")
                artifact = config["manifest"].get("trained_artifact")
                if artifact:
                    from .adapters import TaskAdapters, locate_trained_adapter
                    backend = TaskAdapters(Generator(replace(spec, adapter=None)), spec.adapter,
                                           locate_trained_adapter(artifact))
                else:
                    backend = Generator(spec)
            return backend(messages)

        backend = None
        return Tutor(generate, load_default_cards(),
                     review_answers=config["manifest"].get("review_answers", False),
                     structured_correction=config["manifest"].get("structured_correction", False))
    if mode == "methods":
        from .methods import run_methods
        return run_methods(config["root"])
    if mode in {"integration", "candidate", "regression"}:
        from .integration import run_integration
        return run_integration(config["root"])
    if mode == "compare":
        from .compare import run_comparison
        return run_comparison(config["root"])
    if mode == "evaluate_final":
        from .final_eval import run_final
        return run_final(config["root"])
    if mode in {"train_smoke", "train"}:
        from .training import run_training
        return run_training(config["root"], smoke=mode == "train_smoke")
    if mode == "baseline":
        from .baseline import run_baseline
        return run_baseline(config["root"])
    if mode == "evaluate_dev":
        from .diagnostics import run_diagnostic
        return run_diagnostic(config["root"])
    raise RuntimeError(f"{mode} is unavailable until its stage is verified")
