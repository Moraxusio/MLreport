"""Validate a locally supplied manuscript and export just its PDF and editable sources."""

import argparse
import re
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from check_pdf import HERE, check

DATA = (HERE / "summary" if (HERE / "summary").is_dir() else HERE.parent / "summary").resolve()
SOURCES = (
    "README.md report_zh.tex gallery.tex setup.tex cvpr.sty ieeenat_fullname.bst references.bib "
    "version.tex assets.py fonts.py check_pdf.py package.py run.sh"
).split()
SUMMARIES = (
    "ablation audit cleaning contrasts datasets policies probe profile rankings routes strata "
    "switches timing training"
).split()


def check_manuscript():
    src = (HERE / "report_zh.tex").read_text(encoding="utf-8")
    log = (HERE / "report_zh.log").read_text(encoding="utf-8")
    aux = (HERE / "report_zh.aux").read_text(encoding="utf-8")
    assert r"\documentclass[10pt,twocolumn,letterpaper]{article}" in src
    assert not re.search(
        r"Overfull|Underfull|Warning:|^!|^Missing character|undefined references", log, re.M
    )
    assert (HERE / "report_zh.bbl").read_text(encoding="utf8").count(r"\bibitem") == 9
    for kind, count in [("fig", 5), ("tab", 8), ("eq", 6)]:
        labels = re.findall(r"\\newlabel\{" + kind + r":\w+\}\{\{(\d+)\}", aux)
        assert sorted(map(int, labels)) == list(range(1, count + 1)), (kind, labels)
    for kind in ("figure", "table"):
        blocks = re.findall(r"\\begin\{" + kind + r"\*?\}(.*?)\\end\{" + kind + r"\*?\}", src, re.S)
        for block in blocks:
            assert (block.index(r"\caption") < block.index(r"\asset")) == (kind == "table")
    check(HERE / "report_zh.pdf")


def package(dest):
    check_manuscript()
    out = dest / "BB" / "机器学习课程报告_视频和习题推荐.pdf"
    out.parent.mkdir(exist_ok=True, parents=True)
    if set(out.parent.iterdir()) - {out}:
        raise ValueError("Use a destination with an empty BB folder or just the submission PDF.")
    files = {name: HERE / name for name in SOURCES}
    for name in SUMMARIES:
        files[f"summary/{name}.csv"] = DATA / f"{name}.csv"
    files["checks/full_rerun.csv"] = DATA.parent / "checks/full_rerun.csv"
    figures = sorted((HERE / "figures").glob("zh-*.tex"))
    assert len(figures) == 13
    files.update({f"figures/{file.name}": file for file in figures})
    archive = dest / "cvpr-source.zip"
    tmp = archive.with_suffix(".tmp")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as z:
        for name, file in files.items():
            z.writestr(name, file.read_bytes())
    with ZipFile(tmp) as z:
        assert z.testzip() is None and set(z.namelist()) == set(files)
        assert all(z.read(name) == file.read_bytes() for name, file in files.items())
    tmp.replace(archive)
    for target in (out, dest / "report.pdf"):
        shutil.copyfile(HERE / "report_zh.pdf", target)
        assert target.read_bytes() == (HERE / "report_zh.pdf").read_bytes()
    print(f"Checked {len(files)} source files and exported {out}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Local delivery folder, separate from the source")
    package(parser.parse_args().output.resolve())
