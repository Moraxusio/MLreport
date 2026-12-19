"""Make the Simplified Chinese face explicit for TeX engines that ignore TTC indices."""

from pathlib import Path
from subprocess import check_output

from fontTools.ttLib import TTFont

dest = Path("build/fonts")
dest.mkdir(parents=True, exist_ok=True)
for family in [
    "Noto Serif CJK SC",
    "Noto Sans CJK SC",
    "Nimbus Roman",
    "Nimbus Sans",
    "Nimbus Mono PS",
]:
    for style in (
        ["Regular", "Bold", "Italic", "Bold Italic"]
        if family == "Nimbus Roman"
        else ["Regular", "Bold"]
    ):
        name = family.replace(" ", "") + "-" + style.replace(" ", "") + ".otf"
        out = dest / name
        if out.exists():
            continue
        filename, idx = check_output(
            ["fc-match", "-f", "%{file}|%{index}", family + ":style=" + style], text=True
        ).split("|")
        if family.startswith("Noto"):
            f = TTFont(filename, fontNumber=int(idx), recalcTimestamp=False)
            assert "CJKsc" in f["name"].getDebugName(6)
            f.save(out)
        else:
            assert filename.endswith(name), filename
            out.symlink_to(filename)
