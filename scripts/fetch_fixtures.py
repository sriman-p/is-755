"""Fetch only the two public official test fixtures and verify frozen SHA-256s.

This is not a training-data download or acceptance of WOMD dataset terms.
"""

import argparse
import hashlib
from pathlib import Path
import urllib.request


FIXTURES = {
    "motion_data_one_scenario.tfrecord": "953f907b38e009ed5dfd34f8d33c3bfec3f815ddc66e68ac37eda6fec6510be3",
    "womd_scenario_input.tfrecord": "a0a714e107038c20054b3d37655bb635da4bd8b542f61439db1de31aea7d4f3b",
}
BASE = "https://raw.githubusercontent.com/waymo-research/waymo-open-dataset/master/src/waymo_open_dataset/utils/testdata/"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, expected in FIXTURES.items():
        path = args.output / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
            print(f"Verified existing {name}")
            continue
        with urllib.request.urlopen(BASE + name, timeout=60) as response:
            data = response.read(8 * 1024 * 1024 + 1)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"{name}: source changed or download corrupt; refusing an unverified fixture")
        temporary = path.with_suffix(".download")
        temporary.write_bytes(data)
        temporary.replace(path)
        print(f"Downloaded and verified {name}")


if __name__ == "__main__":
    main()
