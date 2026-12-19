"""Measure the effect of replacing batched sequence results by one-at-a-time CPU results.

Hold the route, graph lists and ranking models fixed. Use exactly the 2,000 measured
requests per platform in benchmark.py. Only aggregate counts go to stdout.
"""

import argparse
import csv
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
from memory import K, query
from rank import outcomes, top, union

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from sequence import Encoder, Inputs  # noqa: E402

METHODS = ("Both", "Commit", "Agent")


@torch.inference_mode()
def check(run, ds):
    work = run / "private/agent"
    with np.load(work / f"data/{ds}.npz") as data:
        d = dict(data)
    q = query(d)
    split = d["split"][q]
    test = np.flatnonzero(split == 3)
    sample = np.random.default_rng(1729).choice(len(test), 2100, replace=False)[100:]
    ix = test[sample]
    offset = (split == 2).sum()
    with np.load(work / f"{ds}.npz") as data:
        graphs = {k: data[k][ix] for k in ("x", "h", "hm", "l", "lm", "age", "extra")}
    with np.load(work / f"trace-{ds}-1729.npz") as traces:
        actions = {m: traces[m][sample] for m in METHODS}
    with np.load(work / f"{ds}-1729.npz") as results:
        reference = {b: results[str(b)][offset + sample] for b in range(4)}

    size = len(d["pop"])
    pop = np.zeros(d["items"].max() + 1, dtype="f")
    pop[:size] = d["pop"]
    inp = Inputs(d, "cpu", False)
    net = Encoder(size)
    net.align = True
    net.load_state_dict(
        torch.load(work / f"private/{ds}_align_1729.pt", weights_only=True, map_location="cpu")
    )
    net.eval()
    saved = np.load(work / f"private/{ds}_align_1729.npy", mmap_mode="r")[ix, :K]
    cpu = np.empty_like(saved)
    for j, position in enumerate(ix):
        logits, _ = inp.batch(torch.tensor([position]), net)
        cpu[j] = logits[0, :size].topk(K).indices.numpy()
    changed_s = (saved != cpu).any(1)
    changed_set = (np.sort(saved, axis=1) != np.sort(cpu, axis=1)).any(1)

    # Reproduce the batch output before changing any input to the ranker.
    alternative = reference.copy()
    for b in (2, 3):
        model = lgb.Booster(model_file=str(work / f"{ds}-1729-{b}.txt"))

        def rank(candidates):
            rows, ids, _, x = union(dict(graphs, s=candidates), np.arange(len(ix)), b, pop)
            return top(rows, ids, model.predict(x, num_threads=1), len(ix))

        np.testing.assert_array_equal(rank(saved), reference[b])
        alternative[b] = rank(cpu)
    with (work / f"timing_{ds}-1729.csv").open(encoding="utf8") as src:
        timing = {r["method"]: r for r in csv.DictReader(src)}
    changed = np.zeros(len(ix), dtype=bool)
    results = []
    for method, a in actions.items():
        original = np.stack([reference[b] for b in range(4)])[a, np.arange(len(a))]
        updated = np.stack([alternative[b] for b in range(4)])[a, np.arange(len(a))]
        different = (original != updated).any(1)
        changed |= different
        assert not np.any(different & ~changed_s)
        nd, rec = outcomes(d, q[ix], original)
        nd_cpu, rec_cpu = outcomes(d, q[ix], updated)
        results.append(
            dict(
                dataset=ds,
                method=method,
                n=len(a),
                sequence_order_or_set=int(changed_s.sum()),
                sequence_set=int(changed_set.sum()),
                route_mismatch=int(timing[method]["route_mismatch"]),
                observed_top10=int(timing[method]["top10_mismatch"]),
                replay_top10=int(different.sum()),
                top10_set=int((np.sort(original, axis=1) != np.sort(updated, axis=1)).any(1).sum()),
                ndcg_changes=int((nd != nd_cpu).sum()),
                recall_changes=int((rec != rec_cpu).sum()),
            )
        )
    for row in results:
        yield dict(row, distinct_top10_across_policies=int(changed.sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Training directory containing private/agent")
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = []
    with (args.run / "agent_paper/tables/timing.csv").open(encoding="utf8") as f:
        datasets = list(dict.fromkeys(r["dataset"] for r in csv.DictReader(f)))
    for ds in datasets:
        rows.extend(check(args.run, ds))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
