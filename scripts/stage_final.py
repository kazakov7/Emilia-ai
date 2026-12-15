"""Stage private final evaluation after a positively reviewed cold start."""
import argparse
import ast
import base64
import hashlib
import json

from build_notebook import build
from jobs import begin
from progress import ROOT, WORK, atomic_json, digest, locked_state, now
from seal_eval import EXPECTED, HOLDOUT
from stage_kaggle import BASE_MODEL_SOURCE, IMAGE, REF

PRODUCT_FILES = (
    "emilia/__init__.py", "emilia/runtime.py", "emilia/notebook.py", "emilia/baseline.py",
    "emilia/adapters.py", "emilia/tutor.py", "emilia/correction.py", "emilia/morphology.py", "emilia/particles.py",
    "emilia/routing.py", "emilia/retrieval.py", "data/verified_grammar.json",
)


def _chat_branch(source):
    tree = ast.parse(source)
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run")
    return next(ast.dump(node) for node in function.body if isinstance(node, ast.If)
                and ast.unparse(node.test) == "mode == 'chat'")


def freeze(run_id):
    job = WORK / "jobs" / run_id
    report_path = WORK / "evidence/S12" / run_id / "semantic-review.json"
    review = json.loads(report_path.read_text())
    if review.get("ready_to_freeze") is not True:
        raise ValueError("Cold-start semantic review has not cleared the release candidate")
    result_path = job / "output/emilia/run-manifest.json"
    result = json.loads(result_path.read_text())
    if result["run_id"] != run_id or len(result["cold_start_checks"]) != 9:
        raise ValueError("Cold-start result does not identify the reviewed run")
    if result.get("task_filter"):
        raise ValueError("A task-only experiment cannot freeze a release candidate")
    notebook = json.loads((job / "staging/EMILIA_AI_2_0.ipynb").read_text())
    source = "".join(notebook["cells"][4]["source"])
    bundle_line = next(line for line in source.splitlines() if line.startswith("BUNDLE = "))
    assignment = ast.parse(bundle_line).body[0]
    bundle = json.loads(ast.literal_eval(assignment.value.args[0]))
    hashes = {}
    for name in PRODUCT_FILES:
        current = (ROOT / name).read_bytes()
        tested = base64.b64decode(bundle[name]["base64"], validate=True)
        if current != tested:
            if name != "emilia/notebook.py" or _chat_branch(current) != _chat_branch(tested):
                raise ValueError(f"Product changed after the cold-start test: {name}")
        hashes[name] = hashlib.sha256(current).hexdigest()
    with locked_state() as state:
        if (state["step"] != "S12" or state["run_id"] != run_id
                or state["active_job"]["version"] != review["version"]
                or state["active_job"]["status"] != "COMPLETE"
                or state["input_fingerprint"] != result["input_fingerprint"]):
            raise ValueError("Unexpected state for freezing")
        candidate = {"frozen_at_utc": now(), "cold_start_run": run_id,
                     "version": review["version"], "product_files": hashes,
                     "cold_start_manifest_sha256": digest(result_path),
                     "model_spec": result["spec"], "trained_artifact": result.get("trained_artifact"),
                     "seed": result["seed"], "rubric_sha256": digest(ROOT/"data/rubric.md"),
                     "packages": ["transformers==5.27.1", "kiwipiepy==0.26.0", "peft==0.21.2",
                                  "bitsandbytes==0.51.0", "accelerate==1.15.0"],
                     "image": IMAGE, "model_source": result.get("model_source", BASE_MODEL_SOURCE)}
        for option in ("review_answers", "structured_correction"):
            if result.get(option):
                candidate[option] = True
        released = state.get("release_candidate")
        if released:
            released_path = ROOT / released["path"]
            if digest(released_path) != released["sha256"]:
                raise ValueError("Previous release manifest changed")
            previous = json.loads(released_path.read_text())
            if previous["model_spec"]["adapter"] == candidate["model_spec"]["adapter"]:
                for key in ("original_adapter_source", "original_adapter_files"):
                    if key in previous:
                        candidate[key] = previous[key]
        path = WORK / "frozen" / run_id / "candidate_manifest.json"
        atomic_json(path, candidate)
        frozen = {"path": str(path.relative_to(ROOT)), "sha256": digest(path)}
        freeze_report = report_path.with_name("freeze.json")
        atomic_json(freeze_report, {"frozen_candidate": frozen, "semantic_review_sha256": digest(report_path),
                                    "cold_start_version": review["version"], "frozen_at_utc": now()})
        evidence = str(freeze_report.relative_to(ROOT))
        state["passed"].append({"step": "S12", "evidence": evidence})
        state.update(step="S13", phase="READY", run_id=None, input_fingerprint=None, active_job=None,
                     attempt=0, last_evidence=evidence, frozen_candidate=frozen,
                     next_action="Prepare the private final evaluation and grading criteria")
    return path


def stage(run_id):
    with locked_state() as state:
        if state["step"] != "S13" or state["active_job"] is not None:
            raise ValueError("Private prompts can only be staged for the frozen S13 candidate")
        frozen = state["frozen_candidate"]
        candidate_path = ROOT / frozen["path"]
        if digest(candidate_path) != frozen["sha256"]:
            raise ValueError("Frozen candidate changed")
        criteria = state.get("evaluation_criteria") or state["grading_criteria"]
        criteria_path = ROOT / criteria["path"]
        if digest(criteria_path) != criteria["sha256"]:
            raise ValueError("Predeclared grading criteria changed")
        criteria_meta = json.loads(criteria_path.read_text())
        registered_holdout = state.get("evaluation_holdout")
        holdout_path = ROOT / registered_holdout["path"] if registered_holdout else HOLDOUT
        holdout_hash = registered_holdout["sha256"] if registered_holdout else EXPECTED
        if (criteria_meta["candidate_sha256"] != frozen["sha256"]
                or criteria_meta["holdout_sha256"] != holdout_hash):
            raise ValueError("Grading criteria do not identify this candidate and prompt set")
        candidate = json.loads(candidate_path.read_text())
        for name, expected in candidate["product_files"].items():
            if digest(ROOT / name) != expected:
                raise ValueError(f"Frozen product file changed: {name}")
        if digest(ROOT/"data/rubric.md") != candidate["rubric_sha256"]:
            raise ValueError("Frozen rubric changed")
        if digest(holdout_path) != holdout_hash:
            raise ValueError("Private evaluation prompt checksum mismatch")
        source = holdout_path.read_text(encoding="utf-8")
        rows = [json.loads(line) for line in source.splitlines()]
        ids = sorted(row["id"] for row in rows)
        if len(ids) != 30 or len(set(ids)) != 30 or set(ids) != set(criteria_meta["criteria"]):
            raise ValueError("Private evaluation IDs must match the sealed criteria")
        artifact = candidate["trained_artifact"]
        folder = WORK / "jobs" / run_id
        staging = folder / "staging"
        staging.mkdir(mode=0o700, parents=True, exist_ok=False)
        metadata = {"id": REF, "title": "Emilia AI 2.0 Codex", "code_file": "EMILIA_AI_2_0.ipynb",
                    "language": "python", "kernel_type": "notebook", "is_private": True,
                    "enable_gpu": True, "enable_internet": True, "competition_sources": [],
                    "dataset_sources": [artifact["dataset"]] if artifact else [],
                    "kernel_sources": ["kevindev03/gemma4-qlora-kaggle"] if candidate["model_spec"]["adapter"] else [],
                    "model_sources": [candidate["model_source"]], "docker_image": candidate["image"],
                    "machine_shape": "NvidiaTeslaT4"}
        candidate_bundle_sha256 = hashlib.sha256(json.dumps(candidate, ensure_ascii=False).encode()).hexdigest()
        inputs = {"candidate_sha256": candidate_bundle_sha256, "holdout_sha256": holdout_hash,
                  "grading_criteria_sha256": criteria["sha256"],
                  "evaluation_ids": ids,
                  "evaluator_sha256": digest(ROOT/"emilia/final_eval.py")}
        fingerprint = hashlib.sha256(json.dumps({"inputs": inputs, "metadata": metadata},
                                                  sort_keys=True).encode()).hexdigest()
        spec = {"run_id": run_id, "mode": "evaluate_final", "input_fingerprint": fingerprint, **inputs}
        atomic_json(folder / "job-spec.json", spec)
        atomic_json(staging / "kernel-metadata.json", metadata)
        output = staging / metadata["code_file"]
        build("evaluate_final", (*candidate["product_files"], "emilia/final_eval.py"), output,
              {"candidate_manifest.json": candidate, "blind-prompts.json": source, "job-spec.json": spec})
        output.chmod(0o600)
    if not begin(WORK, "S13", run_id, fingerprint, REF):
        raise ValueError("Another final evaluation owns S13")
    return staging


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "stage"))
    parser.add_argument("run_id")
    args = parser.parse_args()
    print((freeze if args.action == "freeze" else stage)(args.run_id))
