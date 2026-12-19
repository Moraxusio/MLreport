"""Compare two local training runs without exporting any individual predictions."""

import argparse
from pathlib import Path

import numpy as np

from memory import query


def compare(left, right, datasets):
    total = 0
    for name in datasets:
        for ds in (name, name + "2"):
            with (
                np.load(left / "data" / f"{ds}.npz") as x,
                np.load(right / "data" / f"{ds}.npz") as y,
            ):
                # Same split, same request order and same ground truth.
                for key in ("q", "split", "active", "t", "u", "off", "items", "cuts"):
                    np.testing.assert_array_equal(x[key], y[key], err_msg=f"{ds} {key}")
                n = int((x["split"][query(x)] == 3).sum())
            total += n
            for seed in [1729] if ds.endswith("2") else [1729, 2027, 4099]:
                tag = f"{ds}-{seed}"
                with (
                    np.load(left / f"trace-{tag}.npz") as x,
                    np.load(right / f"trace-{tag}.npz") as y,
                ):
                    assert len(x["Agent"]) == n
                    for key in ("Agent", "Commit", "Both", "Blind", "Stop"):
                        np.testing.assert_array_equal(x[key], y[key], err_msg=f"{tag} {key}")
                with np.load(left / f"{tag}.npz") as x, np.load(right / f"{tag}.npz") as y:
                    for action in ("0", "1", "2", "3"):
                        for prefix in ("", "y", "r"):
                            key = prefix + action
                            assert len(x[key]) >= n
                            np.testing.assert_array_equal(
                                x[key][-n:], y[key][-n:], err_msg=f"{tag} {key}"
                            )
                print(ds, seed, n, "routes, 4 x (top-10, NDCG, recall) match", flush=True)
    print(total, "test requests across", 2 * len(datasets), "cohorts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path, help="First training directory containing private/agent")
    parser.add_argument(
        "right", type=Path, help="Second training directory containing private/agent"
    )
    parser.add_argument(
        "--junyi", action="store_true", help="Compare only Junyi and its second cohort"
    )
    args = parser.parse_args()
    compare(
        args.left / "private/agent",
        args.right / "private/agent",
        ["junyi"] if args.junyi else ["mooc", "junyi", "ednet"],
    )
