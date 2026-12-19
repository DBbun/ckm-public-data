"""Tests for the NHANES download manifest. No network: fetch() is replaced by a stub that writes a SYNTHETIC file
with an XPT header (not NHANES data).

AI disclosure: written by Claude Code (Anthropic), model claude-opus-5-5.
"""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ckm_public_data.nhanes import download


def fake_fetch(url, dest, tries=3):
    Path(dest).write_bytes(download.XPT_MAGIC + url.encode())


class ManifestTest(unittest.TestCase):
    def rows(self, raw):
        lines = (Path(raw) / "MANIFEST.tsv").read_text(encoding="utf-8").splitlines()
        self.assertEqual(tuple(lines[0].split("\t")), download.MANIFEST_HEADER)
        return {(p[0], p[2]): p for p in (line.split("\t") for line in lines[1:])}

    def test_runs_merge(self):
        with tempfile.TemporaryDirectory() as raw, mock.patch.object(download, "fetch", fake_fetch):
            download.download(raw, components=("DEMO", "GHB"), cycles=("2021-2023",))
            download.download(raw, components=("DEMO",), cycles=("2017-2020",))
            m = self.rows(raw)
            self.assertEqual(set(m), {("2021-2023", "DEMO_L"), ("2021-2023", "GHB_L"), ("2017-2020", "P_DEMO")})

    def test_rerun_replaces_row(self):
        with tempfile.TemporaryDirectory() as raw, mock.patch.object(download, "fetch", fake_fetch):
            download.download(raw, components=("DEMO",), cycles=("2021-2023",))
            f = Path(raw) / "2021-2023" / "DEMO_L.xpt"
            f.write_bytes(download.XPT_MAGIC + b"changed")
            download.download(raw, components=("DEMO",), cycles=("2021-2023",), check=True)
            m = self.rows(raw)
            self.assertEqual(len(m), 1)
            self.assertEqual(m[("2021-2023", "DEMO_L")][4], download.sha256(f))


if __name__ == "__main__":
    unittest.main()
