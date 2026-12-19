"""Check the Chinese report or its figure appendix against freshly generated tables.

Requires PyMuPDF, pdffonts and Ghostscript. No network or student data needed.
"""

import argparse
import re
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf

HERE = Path(__file__).resolve().parent
REPO = "https://github.com/Moraxusio/MLreport"
TABLES = ("stats", "policy", "coverage", "routes", "audit", "ablation", "repeat", "time")
TEMPLATE = {
    "cvpr.sty": "2602473285d1a7df2a445ac89b76e1afa0acab78e056f0369d19770245190153",
    "ieeenat_fullname.bst": "e38e6166bd7b1e6d23a1b79dcdb55c656e4fcdbe91bdf6b50d827e6b5d1aacfc",
}


def compact(text):
    return "".join(text.split()).replace("−", "-")


def check_tables(doc, assets):
    pages = [compact(page.get_text()) for page in doc]
    count = 0
    for idx, key in enumerate(TABLES, 1):
        # One caption and the full ordered row must be on the same page.
        (page,) = (text for text in pages if f"表{idx}." in text)
        start = page.index(f"表{idx}.")
        lines = (assets / f"zh-{key}.tex").read_text(encoding="utf8").splitlines()
        for line in lines:
            if " & " not in line or "multicolumn" in line:
                continue
            row = compact(line.replace(r"\textbf", "").translate(str.maketrans("", "", r"\&{}$")))
            pos = page.find(row, start)
            assert pos != -1, f"Table {idx}: missing or out-of-order row {line}"
            start = pos + len(row)
            count += 1
    for idx in range(1, 6):
        assert sum(t.count(f"图{idx}.") for t in pages) == 1, f"Figure {idx}"
    for idx, key in [(1, "main"), (4, "ridge")]:
        (page,) = (text for text in pages if f"图{idx}." in text)
        source = (assets / f"zh-{key}.tex").read_text(encoding="utf8")
        effects = re.findall(r"\[r\]\{([+−]\d+\.\d+)\}", source)
        assert len(effects) == 6 and all(compact(v) in page for v in effects)
    print(f"Matched 8 tables ({count} rows including headers), 5 captions and 12 effect labels.")


def check_print(path, n):
    fonts = subprocess.check_output(["pdffonts", path], text=True).splitlines()[2:]
    assert fonts and all("Type 3" not in f and f.split()[-5:-2] == ["yes"] * 3 for f in fonts)
    proc = subprocess.run(
        ["gs", "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=bbox", path],
        capture_output=True,
        text=True,
        check=True,
    )
    boxes = [
        list(map(float, line.split()[1:]))
        for line in proc.stderr.splitlines()
        if line.startswith("%%HiResBoundingBox:")
    ]
    assert len(boxes) == n
    for x0, y0, x1, y1 in boxes:
        # Measure the ink rather than the empty half-width of CJK punctuation.
        assert 56.9 < x0 and x1 < 555.1 and y0 > 75.5 and y1 < 720.5, (x0, y0, x1, y1)
    print(f"{n} Letter pages within print bounds, {len(fonts)} embedded font subsets.")


def check(path):
    if not __debug__:
        raise RuntimeError("Run without -O to keep PDF checks active.")
    for filename, digest in TEMPLATE.items():
        assert sha256((HERE / filename).read_bytes()).hexdigest() == digest, filename
    with pymupdf.open(path) as doc:
        n = len(doc)
        assert n in (3, 6) and doc.metadata["subject"] == "机器学习课程报告"
        assert all(p.rect == pymupdf.Rect(0, 0, 612, 792) and not p.rotation for p in doc)
        assert all(not p.get_images() and p.get_drawings() for p in doc)
        links = [(page.number, link) for page in doc for link in page.get_links()]
        assert all(0 <= link["page"] < n for _, link in links if "page" in link)
        uris = [(i, link["uri"]) for i, link in links if "uri" in link]
        assert uris[0] == (0, REPO) and len(uris) == 2, uris
        idx, commit = uris[1]
        assert idx == (n - 1 if n == 6 else 0) and re.fullmatch(
            REPO + r"/commit/[0-9a-f]{40}", commit
        )
        rev = commit.split("/")[-1]
        text = compact("".join(p.get_text() for p in doc))
        assert REPO in text and rev[:8] in text and "??" not in text and "\ufffd" not in text
        if n == 6:
            assert len(doc.get_toc()) >= 7 and "摘要" in text and "参考文献" in text
            assert all(f"({i})" in text for i in range(1, 7))
            assert all(f"[{i}]" in text for i in range(1, 10))
            assert all(s in text for s in ["129,544", "139,621", "269,165", "259,250", "9,915"])
        print(f"Verified both GitHub links, revision {rev[:8]}.")
        with TemporaryDirectory() as folder:
            subprocess.run(
                [sys.executable, HERE / "assets.py", "--out", folder],
                check=True,
                capture_output=True,
            )
            check_tables(doc, Path(folder))
    check_print(path, n)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", nargs="?", type=Path, default=HERE / "gallery.pdf")
    check(parser.parse_args().pdf.resolve())
