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
    # Compressed bytes can differ between zlib implementations.
    # The positions and the candidate fingerprint determine the ranking.
    return verify_indices(lines[2], reference, version)


def verify_indices(encoded, reference, version):
    decompressor = zlib.decompressobj()
    try:
        packed = decompressor.decompress(
            base64.b64decode(encoded, validate=True), reference["packed_indices"] + 1
        )
    except (ValueError, zlib.error) as error:
        raise ValueError("Invalid compressed submission") from error
    if not decompressor.eof or decompressor.unused_data or decompressor.unconsumed_tail:
        raise ValueError("Incomplete or trailing compressed data")
    if len(packed) != reference["packed_indices"]:
        raise ValueError("Unexpected number of top-10 positions")
    if hashlib.sha256(packed).hexdigest() != reference["indices_sha256"]:
        raise ValueError(f"The top-10 rankings differ from {version}")
    print(
        f"{version}: {reference['searches']} searches, {len(packed)} positions, exact ranking match"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--version", choices=("v3", "v4"), default="v3")
    args = p.parse_args()
    verify(args.file, args.version)
