"""Table and file helpers."""
from __future__ import annotations

import hashlib
from pathlib import Path

from astropy.table import Table


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file, read in 1 MB blocks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_table(path: str | Path) -> Table:
    """Read a measured table (FITS, ECSV or any format astropy recognizes from the extension)."""
    return Table.read(Path(path))


def write_table(table: Table, path: str | Path) -> Path:
    """Write a table; never overwrites an existing file."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists; refusing to overwrite (choose a new versioned name)")
    path.parent.mkdir(parents=True, exist_ok=True)
    table.write(path)
    return path
