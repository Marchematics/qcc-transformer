"""Check release integrity without importing ML frameworks or executing benchmarks."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    for folder in ("qcc_transformer", "benchmarks", "tests", "tools"):
        for path in (ROOT / folder).glob("*.py"):
            compile(path.read_bytes(), str(path), "exec")

    results = ROOT / "results"
    records = sorted(results.glob("*.json"))
    if not records:
        raise ValueError("No result records found")
    lines = []
    for path in records:
        data = path.read_bytes()
        json.loads(data)
        lines.append(f"{hashlib.sha256(data).hexdigest()}  {path.name}\n")
    if "".join(lines) != (results / "SHA256SUMS").read_text():
        raise ValueError("Result files do not match results/SHA256SUMS")
    print(f"Source compilation and {len(lines)} result checksums passed.")


if __name__ == "__main__":
    main()
