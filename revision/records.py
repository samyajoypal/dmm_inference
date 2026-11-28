"""Exclusive, provenance-bearing output directories for revision diagnostics."""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np


REPOSITORY = Path(__file__).resolve().parents[1]


def _json_default(value):
    if dataclasses.is_dataclass(value):
        return dataclasses.asdict(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def write_json(path: Path, record) -> None:
    """Refuse overwrites and nonfinite numbers; never turn a failure into zero."""
    contents = json.dumps(record, default=_json_default, indent=2, sort_keys=True,
                          allow_nan=False) + "\n"
    with Path(path).open("x", encoding="utf-8") as handle:
        handle.write(contents)


def environment_record() -> dict:
    def git(*args):
        result = subprocess.run(["git", "-C", str(REPOSITORY), *args],
                                capture_output=True, text=True, check=False,
                                env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})
        return result.stdout.strip() if result.returncode == 0 else None

    versions = {}
    for name in ("numpy", "scipy", "pandas", "scikit-learn", "fmvmm"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    sources = {}
    source_paths = list((REPOSITORY / "revision").rglob("*.py"))
    source_paths.extend((REPOSITORY / "sim_dmm").glob("*.py"))
    for path in sorted(source_paths):
        sources[str(path.relative_to(REPOSITORY))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"created_utc": datetime.now(timezone.utc).isoformat(),
            "python_executable": sys.executable, "python_version": platform.python_version(),
            "platform": platform.platform(), "package_versions": versions,
            "git_commit": git("rev-parse", "HEAD"),
            "git_branch": git("branch", "--show-current"),
            "git_status": git("status", "--porcelain"), "source_sha256": sources}


def create_run(kind: str, run_id: str | None = None) -> Path:
    """Create a new directory strictly inside this repo's revision_runs folder."""
    for label in (kind, run_id):
        if label is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", label):
            raise ValueError("Run names must contain only letters, digits, '_' and '-'.")
    root = REPOSITORY / "revision_runs"
    if root.is_symlink() or root.resolve().parent != REPOSITORY:
        raise ValueError("revision_runs must be a local directory, not a redirected path.")
    root.mkdir(exist_ok=True)
    identifier = run_id or (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                            + "-" + uuid4().hex[:8])
    output = root / f"{kind}-{identifier}"
    output.mkdir(exist_ok=False)
    write_json(output / "environment.json", environment_record())
    return output
