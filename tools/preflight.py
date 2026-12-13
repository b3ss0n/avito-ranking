"""Check the frozen release before starting an expensive prediction run."""

import argparse
import hashlib
import json
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    if path.suffix == ".json":
        return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(data=None, include_train=False):
    errors = []
    if sys.version_info[:2] != (3, 12):
        errors.append("Use Python 3.12 to match the tested environment")
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        name, expected = line.split("==")
        try:
            actual = version(name)
        except PackageNotFoundError:
            errors.append(f"Missing package: {name}")
            continue
        if actual.split("+")[0] != expected:
            errors.append(f"{name}: expected {expected}, found {actual}")
    reference = json.loads(
        (ROOT / "reports" / "inputs.json").read_text(encoding="utf-8")
    )
    folders = [(ROOT / "weights", reference["weights"])]
    if data is not None:
        files = reference["data"].copy()
        if not include_train:
            files.pop("train.csv.gz")
        folders.append((data, files))
    for folder, files in folders:
        for name, expected in files.items():
            path = folder / name
            if not path.is_file():
                errors.append(f"Missing file: {path}")
            elif digest(path) != expected:
                errors.append(f"File differs from the original release: {path}")
    if errors:
        raise SystemExit("\n".join(errors))
    print("Environment and release weights match.")
    if data is not None:
        print("Input files match the original distribution.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, help="Directory with the unmodified competition files"
    )
    parser.add_argument("--train", action="store_true", help="Also check train.csv.gz")
    args = parser.parse_args()
    if args.train and not args.data:
        parser.error("--train requires --data")
    check(args.data, args.train)
