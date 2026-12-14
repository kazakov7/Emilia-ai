"""Durable project state and per-stage evidence."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".emilia"
STATE = WORK / "state.json"
INITIAL = {
    "schema_version": 1, "project": "emilia-ai-2", "step": "S01",
    "phase": "READY", "passed": [], "skipped": {}, "attempt": 0,
    "run_id": None, "input_fingerprint": None, "active_job": None, "schedule": None,
    "last_checkpoint": None, "last_evidence": None, "next_action": "Inventory",
    "updated_at_utc": None, "blocker": None,
}


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix="." + path.name)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(temporary).unlink(missing_ok=True)


@contextmanager
def locked_state(work=WORK):
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (work / "state.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = work / STATE.name
        previous = json.loads(state_path.read_text()) if state_path.exists() else None
        state = json.loads(json.dumps(previous if previous else INITIAL))
        yield state
        if previous == state:
            return
        state["updated_at_utc"] = now()
        if previous is not None:
            atomic_json(work / "state.previous.json", previous)
        atomic_json(state_path, state)
        with (work / "events.jsonl").open("a") as events:
            event = {k: state[k] for k in ("updated_at_utc", "step", "phase", "run_id",
                                           "last_evidence", "next_action")}
            print(json.dumps(event), file=events, flush=True)
            os.fsync(events.fileno())


def record(step, evidence, next_action, phase="READY", **fields):
    with locked_state() as state:
        if state["step"] != step:
            raise ValueError(f"Expected {state['step']}, received {step}")
        files = evidence.get("inputs", {})
        run_id = state["run_id"] or uuid4().hex
        path = WORK / "evidence" / step / run_id / f"{uuid4().hex[:12]}.json"
        relative = str(path.relative_to(ROOT))
        fingerprint = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        atomic_json(path, {**evidence, "recorded_at_utc": now(), "run_id": run_id,
                           "input_fingerprint": fingerprint})
        state.update(phase=phase, last_evidence=relative, next_action=next_action,
                     blocker=fields.pop("blocker", None), **fields)
        if phase == "READY":
            state["passed"].append({"step": step, "evidence": relative})
            state["step"] = f"S{int(step[1:]) + 1:02}"
            state.update(run_id=None, input_fingerprint=None, attempt=0)
        else:
            state.update(run_id=run_id, input_fingerprint=fingerprint)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    if not STATE.exists():
        with locked_state() as state:
            state["next_action"] = "Inspect and protect existing EMILIA artifacts"
    print(json.dumps(json.loads(STATE.read_text()), indent=2))
