"""Recreate the 14 public CSVs from a fresh run and compare each aggregate row.

Only allowlisted aggregates are read. The reference folder is never modified.
Timing is shown separately because its values depend on hardware and system load.
"""

import argparse
from collections import Counter
import csv
from pathlib import Path

from verify import check

REFERENCE = Path(__file__).resolve().parent / "summary"
TABLES = (
    "datasets",
    "cleaning",
    "profile",
    "training",
    "rankings",
    "policies",
    "contrasts",
    "routes",
    "strata",
    "audit",
    "probe",
    "switches",
    "ablation",
    "timing",
)


def selected(name, row):
    primary = row.get("seed") == "1729"
    if name == "rankings":
        return primary
    if name == "policies":
        equal = row["price_L"] == row["price_S"] == "0.005"
        main = row["method"] in {
            "H",
            "L",
            "S",
            "Both",
            "Commit",
            "Agent",
            "Matched",
            "Blind",
            "Fixed",
        }
        sweep = not row["dataset"].endswith("2") and row["method"] in {"Commit", "Agent"}
        return primary and ((equal and main) or sweep)
    if name == "contrasts":
        return row["method"] == "Agent" and (
            row["base"] == "Commit" or (primary and row["base"] in {"Both", "Matched", "Blind"})
        )
    if name == "audit":
        return row["first"] == "policy" and row["contrast"] in {"area", "unblind", "quota"}
    return True


def read(path):
    with path.open(encoding="utf-8", newline="") as src:
        reader = csv.DictReader(src)
        return reader.fieldnames, list(reader)


def compare(source, export=None):
    check(source)
    datasets = {r["dataset"] for r in read(source / "datasets.csv")[1]}
    if export is not None:
        export.mkdir(parents=True, exist_ok=False)
    total = differences = 0
    for name in TABLES:
        filename = name + ".csv"
        header, reference = read(REFERENCE / filename)
        fields, rows = read(source / filename)
        if fields != header:
            raise ValueError(f"Column mismatch in {filename}")
        actual = [row for row in rows if selected(name, row)]
        expected = [row for row in reference if row["dataset"] in datasets]
        if export is not None:
            with (export / filename).open("w", encoding="utf-8", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=header, lineterminator="\n")
                writer.writeheader()
                writer.writerows(actual)
        if name == "timing":
            for row in actual:
                print(
                    f"{row['dataset']:7} {row['method']:7} mean / p95 (ms) "
                    f"{float(row['mean_us']) / 1000:.3f} / {float(row['p95_us']) / 1000:.3f}, "
                    f"route / top10 mismatches {row['route_mismatch']} / {row['top10_mismatch']}"
                )
            continue

        # A multiset is insensitive to ordering but preserves duplicate counts.
        def bag(records):
            return Counter(tuple(r[k] for k in header) for r in records)

        left, right = bag(expected), bag(actual)
        missing, extra = left - right, right - left
        total += len(expected)
        differences += sum(missing.values()) + sum(extra.values())
        print(
            f"{name:12} {len(expected):4} rows, "
            f"{sum(missing.values())} missing, {sum(extra.values())} extra"
        )
        for tag, delta in (("reference", missing), ("rerun", extra)):
            if delta:
                print(f"  {tag}: {dict(zip(header, next(iter(delta))))}")
    if differences:
        raise SystemExit(
            "Some non-timing rows differ. Check the device, libraries and numerical precision."
        )
    print(f"Exact match for all {total} non-timing aggregate rows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "tables", type=Path, help="The agent_paper/tables directory of a training run"
    )
    parser.add_argument(
        "--export", type=Path, help="Optional new directory for the selected aggregates"
    )
    options = parser.parse_args()
    compare(options.tables, options.export)
