"""Write native TeX figures and unscaled booktabs tables from released aggregates."""

import argparse
import csv
from pathlib import Path

D = ["mooc", "junyi", "ednet"]
N = ["MOOCCube", "Junyi", "EdNet"]
HERE = Path(__file__).resolve().parent
DEFAULT = HERE / "summary" if (HERE / "summary").is_dir() else HERE.parent / "summary"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--tables", type=Path, default=DEFAULT, help="Folder with all 14 CSV summaries")
parser.add_argument(
    "--rerun",
    type=Path,
    default=DEFAULT.resolve().parent / "checks/full_rerun.csv",
    help="Timing CSV from a second, independent run for Table 8",
)
parser.add_argument("--out", type=Path, default=HERE / "figures")
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
data = {}
for path in sorted(args.tables.glob("*.csv")):
    with path.open(encoding="utf-8", newline="") as source:
        data[path.stem] = list(csv.DictReader(source))
if not data.get("datasets") or len(data["datasets"]) != 6:
    raise SystemExit("Please supply aggregates for all six cohorts, including the new users.")
with args.rerun.open(encoding="utf-8", newline="") as source:
    data["rerun"] = list(csv.DictReader(source))


def get(t, ds, **km):
    (r,) = [
        r for r in data[t] if r["dataset"] == ds and all((r[k] == str(v) for k, v in km.items()))
    ]
    return r


def pol(ds, key, c=0.005):
    return get("policies", ds, method=key, price_L=c, price_S=c, seed=1729)


def emit(key, text):
    (args.out / f"zh-{key}.tex").write_text(text.strip() + "%\n", encoding="utf-8")


def point(x, y):
    return f"({x:.2f},{y:.2f})"


class Picture:
    def __init__(self, h, w=236):
        self.lines = [
            "\\begingroup\\small\\sffamily\\mdseries\\setlength{\\unitlength}{1pt}\\begin{picture}"
            + point(w, h)
        ]

    def draw(self, s, c):
        self.lines.append("{\\color{" + c + "}" + s + "}")

    def line(self, x, y, a, b, c="guide", v=0.45):
        self.draw("\\linethickness{" + str(v) + "pt}\\Line" + point(x, y) + point(a, b), c)

    def label(self, x, y, t, align="", c="ink"):
        self.draw("\\put" + point(x, y) + "{\\makebox(0,0)[" + align + "]{" + t + "}}", c)

    def mark(self, x, y, j, c, r=2.6):
        if j == 0:
            self.draw("\\put" + point(x, y) + "{\\circle*{" + str(r * 2) + "}}", c)
        elif j == 1:
            self.draw(
                "\\polygon*"
                + "".join(
                    (point(x + i * r, y + k * r) for i, k in [(1, 1), (-1, 1), (-1, -1), (1, -1)])
                ),
                c,
            )
        else:
            self.draw(
                "\\polygon*"
                + "".join(
                    (point(x + i * r, y + k * r) for i, k in [(0, 1.3), (-1.22, -1), (1.22, -1)])
                ),
                c,
            )

    def save(self, key):
        emit(key, "%\n".join(self.lines + ["\\end{picture}\\endgroup"]))


def effect(ridge=False):
    """Use matched-user intervals. Ridge uses the reverse of the logged contrast."""
    p = Picture(134)
    labels = ("主样本", "新用户组重训") if ridge else ("两步选择 − 两种都查", "两步选择 − 提前选择")
    low, high = (-1.12, 2.56) if ridge else (-1.27, 6.18)

    def x(v):
        return 60 + (v - low) / (high - low) * 139

    for tick in [-1, 0, 1, 2] if ridge else [-1, 0, 1, 2, 3, 4, 5, 6]:
        p.line(
            x(tick), 26, x(tick), 113, "slate" if not tick else "guide", 0.65 if not tick else 0.38
        )
        p.label(x(tick), 18, str(tick).replace("-", "−"))
    for j, c in enumerate(["sea", "fire"]):
        xx = 5 + j * 116
        p.mark(xx, 127, j, c)
        p.label(xx + 7, 127, labels[j], "l")
        for i, d in enumerate(D):
            y = 107 - i * 31 - j * 12
            if j == 0:
                p.label(0, y - 6, N[i], "l")
            if ridge:
                row = get("ablation", d + ("2" if j else ""), method="Ridge")
                v, a, b = [-1000 * float(row[f]) for f in ["delta", "hi95", "lo95"]]
            else:
                row = get("contrasts", d, seed=1729, method="Agent", base=["Both", "Commit"][j])
                v, a, b = [1000 * float(row[f]) for f in ["delta", "lo_adj", "hi_adj"]]
            assert low < a <= v <= b < high
            p.line(x(a), y, x(b), y, c, 1.15)
            for t in (a, b):
                p.line(x(t), y - 2.4, x(t), y + 2.4, c, 0.85)
            p.mark(x(v), y, j, c)
            p.label(235, y, f"{v:+.3f}".replace("-", "−"), "r", c)
    p.label(124, 5, "平均效用差" + " ($\\times 10^{-3}$)")
    p.save("ridge" if ridge else "main")


def curve(price=False):
    """Use equally spaced price categories or all 16 training epochs."""
    p = Picture(140)
    for i, (ds, c) in enumerate(zip(D, ["sea", "fire", "ink"])):
        k = [20, 107, 177][i]
        p.mark(k, 133, i, c)
        p.label(k + 7, 133, N[i], "l")
    p.label(2, 116, "平均调用次数" if price else "训练交叉熵", "l")

    def x(i):
        return 19 + i * (201 / (6 if price else 15))

    def y(v):
        return 29 + v * (77 / (2 if price else 8))

    for t in [0, 0.5, 1, 1.5, 2] if price else [0, 2, 4, 6, 8]:
        p.label(13, y(t), str(t), "r")
        p.line(18, y(t), 225, y(t), "slate" if t == 0 else "guide")
    costs = [0.0, 0.001, 0.0025, 0.005, 0.01, 0.02, 0.04]
    if price:
        for j in range(13):
            p.line(x(3), 29 + 6 * j, x(3), 32 + 6 * j, "slate", 0.7)
    for i in range(7) if price else [0, 3, 7, 11, 15]:
        p.label(x(i), 18, f"{costs[i] * 1000:g}" if price else str(i + 1))
    p.label(122, 5, "单次调用成本" + " ($\\times 10^{-3}$)" if price else "训练轮次")
    for j, (ds, c) in enumerate(zip(D, ["sea", "fire", "ink"])):
        vals = (
            [float(pol(ds, "Agent", cost)["calls"]) for cost in costs]
            if price
            else [float(get("training", ds, epoch=e)["ce"]) for e in range(1, 17)]
        )
        for i, (a, b) in enumerate(zip(vals, vals[1:])):
            p.line(x(i), y(a), x(i + 1), y(b), c, 1)
        for i, t in enumerate(vals):
            if price or i in [0, 3, 7, 11, 15]:
                p.mark(x(i), y(t), j, c, 2.25)
    p.save("price" if price else "training")


def flow():
    p = Picture(111, 496)

    def box(a, b, w, t, desc, c):
        p.draw(
            "\\polygon*"
            + "".join(
                (
                    point(i, j)
                    for i, j in [(a, b - 17), (a + w, b - 17), (a + w, b + 17), (a, b + 17)]
                )
            ),
            "pale",
        )
        p.line(a, b + 17, a + w, b + 17, c, 1.25)
        p.label(a + w / 2, b + 6, t, "", c)
        p.label(a + w / 2, b - 7, desc)

    def arrow(x, y, b):
        p.line(x, y, b - 4, y, "slate", 0.9)
        p.draw("\\polygon*" + point(b - 4, y - 2.5) + point(b, y) + point(b - 4, y + 2.5), "slate")

    box(1, 54, 94, "当前学习记录", "历史图 H 与上下文", "ink")
    box(125, 89, 243, "提前选择", "先决定用哪些工具，再取回结果", "sea")
    box(125, 21, 98, "两步选择", "停止或先选 L / S", "fire")
    box(255, 21, 113, "查看已取回的候选", "停止或调用另一工具", "fire")
    box(398, 54, 97, "共用排序模型", "输出前十项", "ink")
    p.line(95, 54, 110, 54, "slate", 0.9)
    p.line(110, 21, 110, 89, "slate", 0.9)
    for y0 in [89, 21]:
        arrow(110, y0, 124)
        p.line(368, y0, 383, y0, "slate", 0.9)
    p.line(383, 21, 383, 89, "slate", 0.9)
    arrow(383, 54, 397)
    arrow(223, 21, 254)
    p.line(174, 38, 174, 54, "slate", 0.85)
    p.line(174, 54, 383, 54, "slate", 0.85)
    p.label(280, 62, "若立即停止，只用 H")
    p.save("flow")


def figures():
    effect()
    effect(True)
    curve()
    curve(True)
    flow()


def table(key, head, rows, mid=(), group=None, align="", bold=()):
    nc = len(head)
    align = align or "l" + "r" * (nc - 1)
    out = [
        "\\small\\setlength{\\tabcolsep}{0pt}",
        "\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}" + align + "@{}}",
        "\\toprule",
    ]
    if group:
        count, labels = group
        out += [
            " & "
            + " & ".join(("\\multicolumn{" + str(count) + "}{c}{" + s + "}" for s in labels))
            + " \\\\",
            "".join(
                (
                    "\\cmidrule(lr){" + str(2 + i * count) + "-" + str(1 + (i + 1) * count) + "}"
                    for i in range(len(labels))
                )
            ),
        ]
    out += [" & ".join(head) + " \\\\", "\\midrule"]
    for i, row in enumerate(rows):
        row = row.copy()
        if i in mid:
            out.append("\\midrule")
        assert len(row) == nc
        for col in bold:
            if float(row[col]) == max((float(t[col]) for t in rows)):
                row[col] = "\\textbf{" + row[col] + "}"
        out.append(" & ".join(row) + " \\\\")
    out.extend(["\\bottomrule", "\\end{tabular*}"])
    emit(key, "\n".join(out))


def samples():
    rr = []
    for field, z in [
        ("users", "全期用户"),
        ("contacts", "首次接触"),
        ("catalog", "训练目录大小"),
        ("a0", "序列训练对"),
        ("a1", "排序训练对"),
        ("b2", "决策训练请求"),
        ("requests", "测试请求"),
        ("resolved", "有目标的请求"),
        ("test_users", "测试用户"),
        ("multi", "含多项的目标占比"),
        ("cold", "含新内容的目标占比"),
        ("share", "最活跃一成的请求占比"),
    ]:
        vals = []
        for d in D:
            r = get("datasets", d)
            p = get("profile", d)
            per = {
                "cold": float(r["cold_query"]),
                "multi": int(p["multi_target"]) / int(r["resolved"]),
                "share": float(p["top10_share"]),
            }
            vals.append(f"{100 * per[field]:.2f}\\%" if field in per else f"{int(r[field]):,}")
        rr.append([z] + vals)
    table("stats", ["指标", *N], rr, [3, 6, 9])


def performance():
    rr = []
    for k, z in [
        ("H", "仅历史图"),
        ("L", "加实时图"),
        ("S", "加序列模型"),
        ("Both", "两种都查"),
        ("Commit", "提前选择"),
        ("Agent", "两步选择"),
    ]:
        row = [z]
        for d in D:
            x = pol(d, k)
            row += [
                f"{float(x[f]):.{prec}f}"
                for f, prec in [("ndcg", 4), ("recall", 4), ("calls", 3), ("utility", 5)]
            ]
        rr.append(row)
    table(
        "policy",
        ["策略"] + ["得分", "召回率", "次数", "效用"] * 3,
        rr,
        [4],
        (4, N),
        bold=(4, 8, 12),
    )


def coverage():
    rr = []
    for k, z in [
        ("h", "历史图原榜"),
        ("s", "序列模型原榜"),
        ("pool", "累计图"),
        ("closed", "删去目录外物品"),
        ("3", "三路联合排序"),
        ("idealhs", "历史图与序列上界"),
        ("ideal", "三路上界"),
    ]:
        rr.append(
            [z] + [f"{float(get('rankings', d, method=k, seed=1729)['ndcg']):.5f}" for d in D]
        )
    table("coverage", ["候选与排序", *N], rr, [3, 5])


def fmt(v):
    return "$" + f"{1000 * float(v):+.3f}" + "$"


def audit():
    rr = []
    for i, d in enumerate(D):
        vals = [get("contrasts", d, method="Agent", base="Matched", seed=1729)["delta"]]
        vals.extend(
            (
                get("audit", d, first="policy", contrast=k, seed=1729)["gain"]
                for k in ["unblind", "quota"]
            )
        )
        vals.append(get("probe", d, contrast="unblind")["gain"])
        rr.append([N[i]] + [fmt(v) for v in vals])
    table("audit", ["平台", "随机", "隐藏", "等额", "扩展"], rr)


def ablate():
    rr = []
    for k, z in [
        ("RawRidge", "岭回归"),
        ("Ridge", "对数岭回归"),
        ("Context4", "树模型，仅行为"),
        ("Graph6", "树模型，仅图"),
        ("Commit", "树模型，全部"),
    ]:
        row = [z]
        for d in D:
            r = get("ablation", d, method=k)
            row += [
                f"{float(r[k]):.{n}f}"
                for k, n in [("mse", 5), ("ndcg", 5), ("calls", 3), ("utility", 5)]
            ]
        rr.append(row)
    table(
        "ablation",
        ["提前选择模型"] + ["MSE", "NDCG", "次数", "效用"] * 3,
        rr,
        [2],
        (4, N),
        bold=(4, 8, 12),
    )


def check():
    rr = []
    for d, name in zip(D, N):
        v = [
            fmt(get("contrasts", key, seed=seed, base="Commit", method="Agent")["delta"])
            for key, seed in [(d, 1729), (d, 2027), (d, 4099), (d + "2", 1729)]
        ]
        rr.append([name, *v, f"{int(get('datasets', d + '2')['requests']):,}"])
    table("repeat", ["平台", "1729", "2027", "4099", "1729*", "请求"], rr)
    rr = []
    for d, name in zip(D, N):
        for metric, label in [("mean_us", "均值"), ("p95_us", "P95")]:
            row = [name if metric == "mean_us" else "", label]
            for method in ("Both", "Commit", "Agent"):
                pair = [get(t, d, seed=1729, method=method) for t in ("timing", "rerun")]
                assert all(int(r["n"]) == 2000 for r in pair)
                row.append(" / ".join(f"{float(r[metric]) / 1000:.2f}" for r in pair))
            rr.append(row)
    table("time", ["平台", "统计量", "两种都查", "提前选择", "两步选择"], rr, [2, 4], align="lcrrr")


def tables():
    samples()
    performance()
    coverage()
    audit()
    ablate()
    check()


def routes():
    rowset = []
    for name, d in zip(N, D):
        for b in [1, 2]:
            v = get("routes", d, first=b, seed=1729)
            rowset.append(
                [
                    name if b == 1 else "",
                    "L" if b == 1 else "S",
                    f"{int(v['n']):,}",
                    f"{int(v['second']):,}",
                    fmt(v["gain_called"]),
                    fmt(v["gain_skipped"]),
                ]
            )
    table(
        "routes",
        ["平台", "首选", "请求数", "追加数", "追加组", "停止组"],
        rowset,
        [2, 4],
        align="lcrrrr",
    )


if __name__ == "__main__":
    figures()
    tables()
    routes()
    print(f"5 figures and 8 tables written to {args.out}")
