from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Assignment 3 checksums per matrix size.")
    parser.add_argument("--a3-csv", type=Path,
                        default=PROJECT_ROOT.parent / "assignment_3" / "results" / "raw_data_detailed.csv")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data" / "a3_checksums.json")
    args = parser.parse_args()

    if not args.a3_csv.exists():
        sys.exit(f"ERROR: {args.a3_csv} not found.")

    found: dict[int, set[tuple[int, int]]] = {}
    with args.a3_csv.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("Status") != "OK":
                continue
            try:
                n = int(row["Size"])
                trace = float(row["ChecksumTrace"])
                total = float(row["ChecksumFull"])
            except (KeyError, ValueError):
                continue
            if trace != int(trace) or total != int(total):
                sys.exit(f"ERROR: non-integer checksum for n={n}: {trace}, {total}")
            found.setdefault(n, set()).add((int(trace), int(total)))

    if not found:
        sys.exit("ERROR: no valid rows found in the A3 CSV.")
    out = {}
    for n, values in sorted(found.items()):
        if len(values) != 1:
            sys.exit(f"ERROR: A3 has {len(values)} different checksums for n={n}: {sorted(values)}")
        out[str(n)] = list(next(iter(values)))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {args.output} with sizes {sorted(int(k) for k in out)}")


if __name__ == "__main__":
    main()