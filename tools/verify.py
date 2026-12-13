"""Compare the actual Stepik payload with the archived result across line endings."""

import argparse
import base64
import hashlib
import json
import zlib
from pathlib import Path


def verify(file, version):
    metadata = (
        Path(__file__).resolve().parents[1] / "reports" / version / "verification.json"
    )
    reference = json.loads(metadata.read_text(encoding="utf-8"))
    lines = file.read_text(encoding="ascii").splitlines()
    if len(lines) != 3 or lines[:2] != ["BOOTCAMP-TOP10-1", reference["fingerprint"]]:
        raise ValueError("Unexpected submission format or test fingerprint")
    packed = zlib.decompress(base64.b64decode(lines[2], validate=True))
    if len(packed) != reference["packed_indices"]:
        raise ValueError("Unexpected number of top-10 positions")
    # Reference hashes were recorded on Windows.
    canonical = ("\r\n".join(lines) + "\r\n").encode("ascii")
    expected = reference["sha256"][f"submission-top10-{version}.txt"]
    if hashlib.sha256(canonical).hexdigest() != expected:
        raise ValueError(f"The top-10 rankings differ from {version}")
    print(
        f"{version}: {reference['searches']} searches, {len(packed)} positions, exact match"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--version", choices=("v3", "v4"), default="v3")
    args = p.parse_args()
    verify(args.file, args.version)
