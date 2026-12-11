"""Build the four HW4 digit arrays from the official Canvas HW3 archive."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

ARCHIVE_SHA256 = "dfafb66b18f2f1d1814c499e920e9129c37a358c6d4ef08ec0b196a2add2bc05"


def prepare_digits(source, destination):
    # Verify the specific course release before deserializing its writer records.
    with Path(source).open("rb") as archive_file:
        if hashlib.file_digest(archive_file, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Expected the original Canvas Assignment3-data.zip.")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source) as archive:
        for split in ("train", "test"):
            with archive.open(f"Assignment3-data/{split}_data.npy") as stream:
                records = np.load(stream, allow_pickle=True)
            images, labels = [], []
            for writer in records:
                y = np.asarray(writer["labels"])
                digit = (y >= 0) & (y <= 9)
                images.append(np.asarray(writer["images"])[digit])
                labels.append(y[digit])
            x, y = np.concatenate(images), np.concatenate(labels)
            np.save(destination / f"{split}_X.npy", x, allow_pickle=False)
            np.save(destination / f"{split}_y.npy", y, allow_pickle=False)
            print(f"{split}: {len(y):,} digit images")
    provenance = {"dataset": "Canvas Assignment3-data.zip", "sha256": ARCHIVE_SHA256}
    (destination / "source.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Canvas Assignment3-data.zip")
    parser.add_argument("destination", type=Path, help="Directory for four digit arrays")
    args = parser.parse_args()
    prepare_digits(args.source, args.destination)
