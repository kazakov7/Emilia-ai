"""Prepare the S05 comparison for a Colab notebook with a verified adapter."""
from pathlib import Path
import hashlib
import json

from build_notebook import BASE_FILES, ROOT, build
from progress import WORK, atomic_json, digest

REVISION = "43c9d014b231474fa7212dbb48a762566c2b255d"
ADAPTER = "ee72069c80e0c80989329a47eb05d93b9e5bc60246ebe81be74dec9fee72896a"
RUN = "s05-colab-20261215-01"


def main():
    folder = WORK / "jobs" / RUN
    folder.mkdir(parents=True, exist_ok=True)
    files = (*BASE_FILES, "emilia/baseline.py", "emilia/diagnostics.py")
    rows = json.loads((ROOT / "data/dev.json").read_text())
    extras = {"job-prompts.json": [{k: row[k] for k in ("question_id", "question", "task")}
                                   for row in rows]}
    inputs = {name: digest(ROOT / name) for name in (*files, "scripts/stage_colab_s05.py",
                                                     "scripts/build_notebook.py", "data/dev.json")}
    config = {"model_id": "google/gemma-4-12B-it", "revision": REVISION, "adapter_sha256": ADAPTER}
    fingerprint = hashlib.sha256(json.dumps([inputs, config], sort_keys=True).encode()).hexdigest()
    job = {"run_id": RUN, "input_fingerprint": fingerprint, "mode": "evaluate_dev",
           "colab_model": config}
    extras["job-spec.json"] = job
    atomic_json(folder / "job-spec.json", job)
    build("evaluate_dev", files, folder / "EMILIA_AI_2_0.ipynb", extra_files=extras)
    print(folder)


if __name__ == "__main__":
    main()
