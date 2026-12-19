"""Validate aggregate accounting, print effect sizes. No ML libraries required."""

from pathlib import Path
from math import isclose, isfinite
import csv
import sys


def near(a, b):
    assert isclose(float(a), float(b), abs_tol=1e-10), (a, b)


def check(folder):
    if not __debug__:
        raise RuntimeError("Please run Python without -O so all assertions are active.")
    tables = {}
    for path in folder.glob("*.csv"):
        with path.open(encoding="utf8") as src:
            tables[path.stem] = list(csv.DictReader(src))
    required = set(
        "datasets rankings policies contrasts routes switches audit training timing "
        "probe profile cleaning strata ablation".split()
    )
    assert required <= set(tables), ("missing tables", required - tables.keys())
    cohorts = {row["dataset"] for row in tables["datasets"]}
    main = {"mooc", "junyi", "ednet"}
    full = main | {ds + "2" for ds in main}
    assert cohorts == full or cohorts == {"junyi", "junyi2"}, cohorts
    assert len(tables["datasets"]) == len(cohorts)
    if folder.resolve() == (Path(__file__).resolve().parent / "summary").resolve():
        assert cohorts == full
    for t in required:
        expected = cohorts
        if t in {"timing", "probe", "cleaning"}:
            expected = cohorts & main
            if t == "cleaning":
                expected = expected - {"ednet"}
        assert {r["dataset"] for r in tables[t]} == expected, t
    counts = {r["dataset"]: r for r in tables["datasets"]}

    def rows(table, **filters):
        return [
            r
            for r in tables[table]
            if r["dataset"] == ds and all(r[k] == str(v) for k, v in filters.items())
        ]

    def one(name, **kw):
        (r,) = rows(name, **kw)
        return r

    def primary(method):
        return one("policies", method=method, price_L=0.005, price_S=0.005, seed=1729)

    print("cohort     requests  saved%    Agent-Both  Agent-Commit  Ridge-Commit  Agent-Blind")
    for d in tables["datasets"]:
        ds = d["dataset"]
        n, resolved = int(d["requests"]), int(d["resolved"])
        near(n - resolved, d["test_users"])
        near(n, d["b3"])
        near(resolved, d["a3"])
        p = resolved / n
        for row in rows("policies"):
            r, value, k, live, seq, cl, cs = [
                float(row[f])
                for f in ("reward", "utility", "calls", "L", "S", "price_L", "price_S")
            ]
            near(r, p * float(row["ndcg"]))
            near(k, live + seq)
            near(value, r - cl * live - cs * seq)

        def u(method):
            return float(primary(method)["utility"])

        for base in ("Both", "Commit", "Matched", "Blind"):
            near(
                u("Agent") - u(base),
                one("contrasts", seed=1729, method="Agent", base=base)["delta"],
            )
        for row in rows("ablation"):
            near(row["utility"], p * float(row["ndcg"]) - 0.005 * float(row["calls"]))
            near(row["delta"], u("Commit") - float(row["utility"]))
        for key in ("utility", "ndcg", "recall", "calls"):
            near(primary("Commit")[key], one("ablation", method="Commit")[key])
        sw = rows("switches")
        assert len(sw) == 2
        for row in sw:
            near(row["gain"], float(row["positive"]) + float(row["negative"]))
        obs = one("audit", seed=1729, first="policy", contrast="unblind")
        near(sum(int(r["changed"]) for r in sw), obs["changed"])
        near(sum(float(r["gain"]) for r in sw), obs["gain"])
        near(u("Agent") - u("Blind"), obs["gain"])
        near(
            sum(float(r["contribution"]) for r in rows("strata") if r["group"] in ("cold", "warm")),
            float(primary("Both")["ndcg"])
            - float(one("rankings", method="closed", seed=1729)["ndcg"]),
        )
        near(sum(int(r["n"]) for r in rows("routes")), n)
        # Reconstruct expected calls from first-tool frequencies and continuations.
        calls = sum(int(r["second"]) for r in rows("routes"))
        calls += n - int(one("routes", first=0)["n"])
        near(calls / n, primary("Agent")["calls"])
        near(sum(float(r["vs_blind"]) for r in rows("routes")), obs["gain"])
        near(sum(float(r["vs_matched"]) for r in rows("routes")), u("Agent") - u("Matched"))
        for r in rows("routes"):
            assert 0 <= int(r["second"]) <= int(r["n"])
            if int(r["second"]) > 0:
                near(r["vs_stop"], int(r["second"]) / n * (float(r["gain_called"]) - 0.005))
        assert sorted(int(r["epoch"]) for r in rows("training")) == list(range(1, 17))
        assert all(0 < float(r["ce"]) < float("inf") for r in rows("training"))
        assert {r["method"] for r in rows("ablation")} == {
            "Ridge",
            "RawRidge",
            "Context4",
            "Graph6",
            "Commit",
        }
        assert len(rows("ablation")) == 5
        for seed in [1729] if ds.endswith("2") else [1729, 2027, 4099]:
            one("contrasts", seed=seed, method="Agent", base="Commit")
        # Check both main baselines and all auxiliary intervals, including nested bounds.
        for table, columns in [
            ("contrasts", ("lo_adj", "lo95", "hi95", "hi_adj")),
            ("contrasts", ("day_lo", "day_hi")),
            ("audit", ("lo3", "lo", "hi", "hi3")),
            ("ablation", ("lo95", "hi95")),
            ("probe", ("lo", "hi")),
        ]:
            for diff in rows(table):
                limits = [float(diff[k]) for k in columns]
                assert all(map(isfinite, limits)) and limits == sorted(limits), (ds, table, limits)
        profile = one("profile")
        assert 0 <= int(profile["multi_target"]) <= resolved
        assert 0.1 <= float(profile["top10_share"]) <= 1
        assert [int(d["t" + str(i)]) for i in range(4)] == sorted(
            {int(d["t" + str(i)]) for i in range(4)}
        )
        if ds.endswith("2"):
            assert all(d[f"t{i}"] == counts[ds[:-1]][f"t{i}"] for i in range(4))
        else:
            if ds != "ednet":
                raw = one("cleaning")
                assert int(raw["raw"]) >= int(raw["removed"]) + int(raw["first"])
            for method in ("Both", "Commit", "Agent"):
                timing = one("timing", method=method)
                assert int(timing["n"]) == 2000 and float(timing["mean_us"]) > 0
                assert 0 < float(timing["median_us"]) <= float(timing["p95_us"])
            for kind in ("unblind", "area"):
                one("probe", contrast=kind)
            for cost in (0.0, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.04):
                one("policies", method="Agent", price_L=cost, price_S=cost, seed=1729)
        gain = -float(one("ablation", method="Ridge")["delta"])
        print(
            f"{ds:9} {n:9,} {100 - 50 * float(primary('Agent')['calls']):7.1f} "
            f"{u('Agent') - u('Both'):+13.6f} {u('Agent') - u('Commit'):+13.6f} "
            f"{gain:+13.6f} {float(obs['gain']):+12.6f}"
        )
    totals = tuple(sum(int(r[k]) for r in tables["datasets"]) for k in ("requests", "resolved"))
    assert totals == ((269165, 259250) if cohorts == full else (31372, 26595)), totals
    print(
        "Verified",
        totals[0],
        "test requests,",
        totals[1],
        "with a target,",
        totals[0] - totals[1],
        "terminal requests",
    )


if __name__ == "__main__":
    check(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "summary")
