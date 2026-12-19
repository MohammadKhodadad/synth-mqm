"""Export a dataset folder as a deterministic zip + sha256 sidecar (and verify it).

Usage: python scripts/export_dataset.py data/datasets/<name> [--out-dir data/exports] [--name <zip-stem>]

The zip contains every regular file of the dataset folder recursively (including `subsets/` when present;
sorted by relative posix path, fixed timestamp, deflated) and the sidecar line is `<sha256>  <zip filename>`
matching the actual zip name.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

FIXED_DT = (2020, 1, 1, 0, 0, 0)


def dataset_files(dataset_dir: Path) -> list[Path]:
    """All regular files under dataset_dir (recursive, e.g. `subsets/*.jsonl`), sorted by relative posix path."""
    dataset_dir = Path(dataset_dir)
    return sorted(
        (p for p in dataset_dir.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(dataset_dir).as_posix(),
    )


def export_zip(dataset_dir: Path, out_dir: Path | None = None, name: str | None = None) -> tuple[Path, str]:
    dataset_dir = Path(dataset_dir)
    if not (dataset_dir / "manifest.json").exists():
        raise SystemExit(f"error: not a dataset folder (manifest.json missing): {dataset_dir}")
    out_dir = Path(out_dir) if out_dir else dataset_dir.parents[1] / "exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = name or dataset_dir.name
    zip_path = out_dir / f"{stem}.zip"
    files = dataset_files(dataset_dir)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p in files:
            arcname = p.relative_to(dataset_dir).as_posix()
            zi = zipfile.ZipInfo(arcname, date_time=FIXED_DT)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zf.writestr(zi, p.read_bytes())
    sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    sidecar = out_dir / f"{stem}.zip.sha256"
    sidecar.write_text(f"{sha}  {zip_path.name}\n", encoding="ascii")
    return zip_path, sha


def verify_zip(dataset_dir: Path, zip_path: Path) -> list[str]:
    """Return a list of mismatches between a dataset folder and an exported zip (empty = OK)."""
    problems: list[str] = []
    dataset_dir = Path(dataset_dir)
    with zipfile.ZipFile(zip_path) as zf:
        names = sorted(zf.namelist())
        expected = sorted(p.relative_to(dataset_dir).as_posix() for p in dataset_files(dataset_dir))
        if names != expected:
            problems.append(f"zip entries {names} != dataset files {expected}")
        for name in names:
            p = dataset_dir / name
            if name in expected and zf.read(name) != p.read_bytes():
                problems.append(f"zip entry differs from dataset file: {name}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset_dir")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    dataset_dir = Path(args.dataset_dir)
    zip_path, sha = export_zip(dataset_dir, Path(args.out_dir) if args.out_dir else None, args.name)
    problems = verify_zip(dataset_dir, zip_path)
    if problems:
        for p in problems:
            print(f"[verify] {p}", file=sys.stderr)
        return 1
    print(f"{zip_path}  sha256={sha}  bytes={zip_path.stat().st_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
