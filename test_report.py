"""Offline checks for the released results. Run with python3 -m unittest -v."""

import csv
import io
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import compare
import verify

ROOT = Path(__file__).resolve().parent


class ReportChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.data = self.work / "summary"
        shutil.copytree(ROOT / "summary", self.data)
        self.log = io.StringIO()
        capture = redirect_stdout(self.log)
        capture.__enter__()
        self.addCleanup(capture.__exit__, None, None, None)

    def change(self, name, column, new):
        path = self.data / (name + ".csv")
        fields, rows = compare.read(path)
        rows[0][column] = str(new)
        with path.open("w", encoding="utf-8", newline="") as output:
            w = csv.DictWriter(output, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    def test_published_tables(self):
        compare.compare(self.data)
        self.assertIn("269165 test requests", self.log.getvalue())
        self.assertIn("452 non-timing aggregate rows", self.log.getvalue())

    def test_terminal_cost_accounting(self):
        self.change("datasets", "resolved", 53742)
        with self.assertRaises(AssertionError):
            verify.check(self.data)

    def test_unscored_requests_still_consume_calls(self):
        self.change("policies", "unresolved_calls", 0)
        with self.assertRaises(AssertionError):
            verify.check(self.data)

    def test_partition_contributions(self):
        self.change("strata", "vs_full", 0)
        with self.assertRaises(AssertionError):
            verify.check(self.data)

    def test_report_mismatch_includes_source_rows(self):
        self.change("training", "ce", 1.75)
        with self.assertRaises(SystemExit):
            compare.compare(self.data)
        output = self.log.getvalue()
        self.assertIn("1 missing, 1 extra", output)
        self.assertIn("'ce': '1.75'", output)
        self.assertIn("'epoch': '1'", output)

    def test_only_export_aggregate_files(self):
        (self.data / "other.csv").write_text("ignored\n")
        new = self.work / "export"
        compare.compare(self.data, export=new)
        self.assertEqual({f.stem for f in new.iterdir()}, set(verify.TABLES))
        with self.assertRaises(FileExistsError):
            compare.compare(self.data, export=new)

    def test_wrong_second_call_count(self):
        self.change("routes", "second", 1)
        with self.assertRaises(AssertionError):
            verify.check(self.data)

    def test_invalid_intervals(self):
        self.change("contrasts", "hi_adj", -2)
        with self.assertRaises(AssertionError):
            verify.check(self.data)

    def test_extra_duplicate_fails_exact_comparison(self):
        file = self.data / "cleaning.csv"
        first_data_row = file.read_text().splitlines()[1]
        with file.open("a") as output:
            output.write(first_data_row + "\n")
        with self.assertRaises((SystemExit, ValueError, AssertionError)):
            compare.compare(self.data)

    def test_timing_is_reported_separately(self):
        self.change("timing", "mean_us", 3000)
        compare.compare(self.data)
        self.assertIn("3.000 /", self.log.getvalue())

    def test_chinese_figures_and_tables(self):
        out = self.work / "figures"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "report/assets.py"),
                "--tables",
                str(self.data),
                "--out",
                str(out),
            ],
            check=True,
            stdout=subprocess.PIPE,
        )
        assets = {f.stem: f.read_text(encoding="utf8") for f in out.glob("*.tex")}
        self.assertEqual(len(assets), 13)
        self.assertEqual(sum(r"\begin{picture}" in t for t in assets.values()), 5)
        self.assertEqual(sum(r"\begin{tabular*}" in t for t in assets.values()), 8)
        self.assertIn("+22.993", assets["zh-routes"])
        self.assertIn("+3.757", assets["zh-routes"])
        self.assertIn("−0.265", assets["zh-main"])
        self.assertIn("+1.580", assets["zh-ridge"])
        self.assertIn("2.66 / 2.10", assets["zh-time"])
        self.assertIn("3.41 / 2.52", assets["zh-time"])
        self.assertEqual(assets["zh-time"].count("P95"), 3)


if __name__ == "__main__":
    unittest.main()
