"""State transitions for one remote job. Reconcile an ambiguous submit by ID."""
from progress import locked_state, now


def begin(work, step, run_id, fingerprint, ref):
    with locked_state(work) as state:
        if state["step"] != step or state["active_job"] is not None:
            return False
        if state["phase"] not in {"READY", "REPAIR", "BLOCKED"}:
            return False
        state.update(phase="SUBMITTING", run_id=run_id, input_fingerprint=fingerprint,
                     active_job={"ref": ref, "version": None, "submitted_at_utc": now(),
                                 "provider": "Kaggle", "status": "SUBMITTING",
                                 "fingerprint": fingerprint}, blocker=None,
                     next_action="Reconcile submission before any retry")
        return True


def reconcile(work, run_id, status, version=None):
    with locked_state(work) as state:
        job = state["active_job"]
        if job is None or state["run_id"] != run_id:
            return "STALE"
        if version is not None and job["version"] not in {None, version}:
            return "VERSION_MISMATCH"
        if status == "UNKNOWN" or version is None:
            job["last_poll_utc"] = now()
            job["poll_error_count"] = job.get("poll_error_count", 0) + 1
            return "UNKNOWN"
        phases = {"QUEUED": "WAITING_REMOTE", "RUNNING": "WAITING_REMOTE",
                  "COMPLETE": "VERIFYING", "FAILED": "REPAIR", "CANCELLED": "REPAIR"}
        if state["phase"] in {"VERIFYING", "REPAIR"}:
            return state["phase"]
        job.update(status=status, version=version, poll_error_count=0,
                   last_poll_utc=now(), url=f"https://www.kaggle.com/code/{job['ref']}/versions")
        state["phase"] = phases[status]
        state["next_action"] = {
            "WAITING_REMOTE": "Check the same Kaggle version",
            "VERIFYING": "Download and verify manifest before marking complete",
            "REPAIR": "Inspect the same version log before retrying",
        }[state["phase"]]
        return state["phase"]
