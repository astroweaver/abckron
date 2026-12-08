"""Versioned run directories with a MANIFEST, a resolved config, a README stub and a log.

Every command that produces products writes into a new directory `<runs>/<stage>/vNN` (never reused,
never overwritten). `MANIFEST.json` records the command line, the date, the config hash, the SHA-256
of every input and output file, the software versions (with the abckron git commit) and the
command's parameters (seeds, counts).
"""
from __future__ import annotations

import contextlib
import json
import logging
import platform
import re
import subprocess
from collections.abc import Iterator
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from abckron.config import Config, dump_toml
from abckron.io import file_sha256

log = logging.getLogger(__name__)

PACKAGES = ("numpy", "scipy", "astropy", "sep", "abckron")


def next_version_dir(root: str | Path) -> Path:
    """Create and return `root/vNN`, NN one above the highest existing version (v01 first)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    found = [int(m.group(1)) for p in root.iterdir() if (m := re.fullmatch(r"v(\d+)", p.name))]
    run_dir = root / f"v{max(found, default=0) + 1:02d}"
    run_dir.mkdir()
    return run_dir


def git_commit() -> dict[str, Any]:
    """Commit and dirty state of the abckron source tree (None if it is not a git checkout with commits)."""
    src = Path(__file__).resolve().parent

    def git(*args: str) -> str | None:
        try:
            r = subprocess.run(["git", "-C", str(src), *args], capture_output=True, text=True, timeout=10, check=False)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return r.stdout.strip() if r.returncode == 0 else None

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--", str(src))
    return {"commit": commit, "dirty": bool(status) if status is not None else None}


def software_versions() -> dict[str, Any]:
    """Python, platform, the numerical packages and abckron (with its git state)."""
    out: dict[str, Any] = {"python": platform.python_version(), "platform": platform.platform()}
    for p in PACKAGES:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = None
    out["abckron_git"] = git_commit()
    return out


def file_record(path: str | Path) -> dict[str, Any]:
    """Absolute path, size and SHA-256 of a file."""
    path = Path(path).resolve()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": file_sha256(path)}


def write_manifest(run_dir: Path, command: str, cfg: Config, inputs: dict[str, Path], outputs: dict[str, Path],
                   params: dict[str, Any]) -> Path:
    """Write `run_dir/MANIFEST.json` (inputs and outputs hashed now) and `config.resolved.toml`.

    Args:
        run_dir: the run directory.
        command: the command line as typed.
        cfg: the resolved configuration.
        inputs: name -> input file.
        outputs: name -> output file (inside run_dir).
        params: command parameters to record (seeds, counts, timings).
    """
    cfg_path = run_dir / "config.resolved.toml"
    cfg_path.write_text(dump_toml(cfg))
    manifest = {
        "command": command,
        "date_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "config_sha256": cfg.sha256(),
        "config_base_dir": str(cfg.base_dir),
        "config_paths": cfg.paths(),
        "inputs": {k: file_record(p) for k, p in inputs.items()},
        "outputs": {k: file_record(p) for k, p in {**outputs, "config_resolved": cfg_path}.items()},
        "versions": software_versions(),
        "params": params,
    }
    path = run_dir / "MANIFEST.json"
    path.write_text(json.dumps(manifest, indent=1, default=str))
    return path


def write_readme(run_dir: Path, title: str, command: str, cfg: Config, products: dict[str, str],
                 results: list[str] | None = None) -> Path:
    """README stub of a run: what it is, how it was made, what it holds (and headline results, if given); the
    purpose is left to fill in."""
    lines = [f"# {title}: {run_dir.name}", "",
             f"- date (UTC): {datetime.now(UTC).isoformat(timespec='seconds')}",
             f"- command: `{command}`",
             f"- field: {cfg.field.name}, method {cfg.field.method_version}, config sha256 {cfg.sha256()}",
             "- inputs, checksums and software versions: MANIFEST.json; full configuration: config.resolved.toml",
             "", "## Products", ""]
    lines += [f"- `{k}`: {v}" for k, v in products.items()]
    if results:
        lines += ["", "## Results", "", "```", *results, "```"]
    lines += ["", "## Purpose and changes from the previous version", "", "(fill in)", ""]
    path = run_dir / "README.md"
    path.write_text("\n".join(lines))
    return path


def mark_failed(run_dir: Path, name: str, error: BaseException) -> Path:
    """Note a failed run in its README (created or appended; nothing is deleted)."""
    path = run_dir / "README.md"
    note = [f"# abckron {name}: {run_dir.name} FAILED" if not path.exists() else "\n## FAILED", "",
            f"- date (UTC): {datetime.now(UTC).isoformat(timespec='seconds')}",
            f"- error: {type(error).__name__}: {error}", f"- log: {name}.log",
            "- the products of this directory are incomplete and must not be used", ""]
    with open(path, "a") as f:
        f.write("\n".join(note))
    return path


@contextlib.contextmanager
def run_log(run_dir: Path, name: str) -> Iterator[Path]:
    """Copy the `abckron` log records (INFO and above) to `run_dir/<name>.log` while the block runs.

    If the block raises, the error is written to the log and the README marks the run as FAILED
    (`mark_failed`) before the exception propagates.
    """
    path = run_dir / f"{name}.log"
    handler = logging.FileHandler(path)
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
    logger = logging.getLogger("abckron")
    old_level = logger.level
    if logger.getEffectiveLevel() > logging.INFO:
        logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        yield path
    except BaseException as e:
        logger.error("%s FAILED: %s: %s", name, type(e).__name__, e)
        mark_failed(run_dir, name, e)
        raise
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
        handler.close()
