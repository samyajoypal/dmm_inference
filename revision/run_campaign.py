"""Prepare frozen simulation runs, execute resumable workers, and show status.

Execution is suitable for a user systemd service. Only progress/status files are
atomically replaced; designs, replicate records and report generations are
exclusive. Resumption never silently retries a failed statistical replicate.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import shlex
import signal
import subprocess
import sys
import time
from uuid import uuid4

from .campaign_design import SETTINGS, configuration, make_tasks, validate_task
from .records import REPOSITORY, _json_default, create_run, write_json


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def service_command(output):
    output = Path(output).resolve()
    return ["systemd-run", "--user", f"--unit=dmm-{output.name}", "--collect", "--service-type=exec",
            f"--working-directory={output / 'source'}", "--property=Nice=5",
            "--property=MemoryMax=8G", "--property=CPUQuota=400%",
            f"--property=StandardOutput=append:{output / 'worker.log'}", "--property=StandardError=inherit",
            "--setenv=OPENBLAS_NUM_THREADS=1", "--setenv=OMP_NUM_THREADS=1",
            "--setenv=PYTHONDONTWRITEBYTECODE=1", f"--setenv=PYTHONPATH={output / 'source'}",
            f"--setenv=MPLCONFIGDIR={output / 'mpl-cache'}", sys.executable, "-B", "-m",
            "revision.run_campaign", "run", "--directory", str(output)]


def live_json(path, value):
    """Atomic replacement only for explicitly live metadata in this new run."""
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    write_json(temporary, value)
    os.replace(temporary, path)


def exclusive_record(path, value):
    """Publish a complete replicate atomically without replacing an old file."""
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        write_json(temporary, value)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.link(temporary, path)  # Atomic and fails if the target already exists.
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def prepare(*, profile, run_id=None, workers=4, include_null_centred=True):
    tasks = make_tasks(profile=profile, include_null_centred=include_null_centred)
    config = configuration(tasks, profile=profile, workers=workers)
    if profile == "full":
        state = subprocess.check_output(["git", "-C", str(REPOSITORY), "status", "--porcelain"], text=True)
        if state.strip():
            raise ValueError("Commit the reviewed campaign code before freezing a full run")
    output = create_run("campaign", run_id)
    write_json(output / "configuration.json", config)
    write_json(output / "tasks.json", tasks)
    command = service_command(output)
    write_json(output / "service.json", {"unit": f"dmm-{output.name}.service", "command": command})
    with (output / "launch_service.sh").open("x") as script:
        script.write("#!/bin/sh\nset -eu\nexec " + shlex.join(command) + "\n")
    source = output / "source"
    source.mkdir()
    for folder in ("revision", "sim_dmm"):
        for path in sorted((REPOSITORY / folder).rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            target = source / path.relative_to(REPOSITORY)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    for name in ("submission_manifest.json", "historical_runtime.json"):
        target = source / "revision/provenance" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPOSITORY / "revision/provenance" / name, target)
    baseline = json.loads((REPOSITORY / "revision/provenance/submission_manifest.json").read_text())
    historical = baseline["historical_source"]
    for name, metadata in historical["files"].items():
        if not name.startswith("fmvmm/"):
            continue
        path = Path(historical["root"]) / name
        if digest(path) != metadata["sha256"]:
            raise ValueError(f"Historical library changed: {name}")
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    inputs = output / "inputs"
    for path in sorted((REPOSITORY.parent / "sim_dmm/out").rglob("*.csv")):
        target = inputs / path.relative_to(REPOSITORY.parent)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    for path in sorted((REPOSITORY.parent / "sim_dmm").glob("*.py")):
        target = inputs / path.relative_to(REPOSITORY.parent)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    paths = [output / name for name in ("configuration.json", "tasks.json", "service.json", "launch_service.sh")]
    paths += [p for folder in (source, inputs) for p in folder.rglob("*") if p.is_file()]
    write_json(output / "frozen_manifest.json", {
        "created_utc": utc(), "sha256": {str(p.relative_to(output)): digest(p) for p in sorted(paths)}})
    (output / "replicates").mkdir()
    write_json(output / "status.json", {"status": "prepared", "total": len(tasks),
                                       "completed": 0, "created_utc": utc()})
    print(output, flush=True)
    return output


def verify_frozen(output):
    manifest = json.loads((output / "frozen_manifest.json").read_text())
    for name, expected in manifest["sha256"].items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe frozen manifest path")
        if digest(output / relative) != expected:
            raise ValueError(f"Frozen campaign input or source changed: {name}")


class CampaignDeadline(BaseException):
    pass


@contextmanager
def task_deadline(seconds):
    previous = signal.getsignal(signal.SIGALRM)

    def expired(_signum, _frame):
        raise CampaignDeadline(f"Per-dataset wall-time cap of {seconds} seconds exceeded")

    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _execute_and_save(task, settings, output):
    from .campaign_worker import execute_task
    started = time.perf_counter()
    try:
        validate_task(task)
        with task_deadline(settings["task_timeout_seconds"]):
            record = execute_task(task, settings)
        # Validate serialization before opening any replicate record.
        json.dumps(record, default=_json_default, allow_nan=False)
    except BaseException as exc:
        reason = f"{type(exc).__name__}: {exc}"
        record = {"task": task, "error": reason, "elapsed_seconds": time.perf_counter()-started,
                  "tests": {name: {"valid": False, "reason": "task_timeout" if isinstance(exc, CampaignDeadline)
                                    else "task_exception", "detail": reason}
                            for name in ("score", "wald", "lrt")} if task["hypothesis"] else {}}
    path = Path(output) / "replicates" / (task["id"] + ".json")
    exclusive_record(path, record)
    return {"id": task["id"], "error": record.get("error"), "seconds": time.perf_counter()-started}


def run(output):
    output = Path(output).resolve()
    with (output / ".supervisor.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("This campaign already has an active supervisor") from exc
        verify_frozen(output)
        if Path(__file__).resolve().parents[1] != output / "source":
            raise ValueError("Run from the frozen source directory, not the mutable working tree")
        config = json.loads((output / "configuration.json").read_text())
        tasks = json.loads((output / "tasks.json").read_text())
        for task in tasks:
            validate_task(task)
        task_by_id = {task["id"]: task for task in tasks}
        if len(task_by_id) != len(tasks):
            raise ValueError("Duplicate task identifiers")
        existing = set()
        execution_errors = 0
        for path in sorted((output / "replicates").glob("*.json")):
            record = json.loads(path.read_text())
            if record["task"] != task_by_id.get(path.stem):
                raise ValueError(f"Replicate does not match frozen plan: {path.name}")
            existing.add(path.stem)
            execution_errors += bool(record.get("error"))
        previous = json.loads((output / "status.json").read_text())
        if previous["status"] == "completed":
            if existing != set(task_by_id):
                raise ValueError("Completed campaign is missing replicate records")
            print("Campaign already completed; existing outputs retained.", flush=True)
            return
        remaining = iter(task for task in tasks if task["id"] not in existing)
        completed = len(existing)
        started = time.perf_counter()
        start_completed = completed
        state = {"status": "running", "pid": os.getpid(), "total": len(tasks),
                 "completed": completed, "execution_errors": execution_errors,
                 "started_utc": utc(), "workers": config["workers"], "output": str(output)}
        live_json(output / "status.json", state)
        print(json.dumps(state), flush=True)
        try:
            context = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=config["workers"], mp_context=context) as pool:
                pending = {}

                def fill():
                    while len(pending) < config["workers"] * 2:
                        task = next(remaining, None)
                        if task is None:
                            break
                        future = pool.submit(_execute_and_save, task, config["settings"], str(output))
                        pending[future] = task["id"]

                fill()
                while pending:
                    done, _ = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
                    for future in done:
                        result = future.result()
                        pending.pop(future)
                        completed += 1
                        execution_errors += bool(result["error"])
                    fill()
                    elapsed = time.perf_counter()-started
                    state.update({"completed": completed, "execution_errors": execution_errors,
                                  "updated_utc": utc(), "elapsed_this_session_seconds": elapsed,
                                  "active_or_queued": list(pending.values()),
                                  "estimated_remaining_seconds": ((len(tasks)-completed)*elapsed/(completed-start_completed)
                                                                  if completed > start_completed else None)})
                    live_json(output / "status.json", state)
                    if done and (completed % 20 == 0 or completed == len(tasks)):
                        print(f"Recorded {completed}/{len(tasks)} datasets; execution errors {execution_errors}", flush=True)
            state.update({"status": "summarising", "updated_utc": utc()})
            live_json(output / "status.json", state)
            record_paths = sorted((output / "replicates").glob("*.json"))
            records = (json.loads(path.read_text()) for path in record_paths)
            from .campaign_summary import export_campaign
            reports = output / "reports" / ("final-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8])
            reports.mkdir(parents=True, exist_ok=False)
            export_campaign(records, reports, output / "inputs")
            write_json(reports / "replicate_manifest.json", {
                path.name: digest(path) for path in sorted((output / "replicates").glob("*.json"))})
            verify_frozen(output)
            state.update({"status": "completed", "completed": len(record_paths), "updated_utc": utc(),
                          "report_directory": str(reports), "elapsed_this_session_seconds": time.perf_counter()-started})
            live_json(output / "status.json", state)
            print(json.dumps(state), flush=True)
        except BaseException as exc:
            state.update({"status": "failed", "updated_utc": utc(), "error": f"{type(exc).__name__}: {exc}"})
            live_json(output / "status.json", state)
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--profile", choices=("preflight", "full"), required=True)
    prep.add_argument("--run-id")
    prep.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=4)
    prep.add_argument("--original-only", action="store_true")
    execute = sub.add_parser("run")
    execute.add_argument("--directory", type=Path, required=True)
    status = sub.add_parser("status")
    status.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        prepare(profile=args.profile, run_id=args.run_id, workers=args.workers,
                include_null_centred=not args.original_only)
    elif args.command == "run":
        run(args.directory)
    else:
        print((args.directory / "status.json").read_text())


if __name__ == "__main__":
    main()
