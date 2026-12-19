"""Download NHANES public-use XPT files into a local cache and write a manifest with size and SHA-256.

Files only: nothing is read, printed or summarized. The cache is outside git (default: ./data/nhanes/raw, or the
CKM_DATA_DIR environment variable). Each file is checked to be a SAS transport (XPT) file, and MANIFEST.tsv lets a later
run be compared with this one.

Usage:
  python -m ckm_public_data.nhanes.download                       # all CKM components, all cycles
  python -m ckm_public_data.nhanes.download --components LUX FSQ  # only some components
  python -m ckm_public_data.nhanes.download --cycles 2021-2023
  python -m ckm_public_data.nhanes.download --check               # verify files already downloaded
  python -m ckm_public_data.nhanes.download --force               # download again even if present

Ported from DBbun/kidneyx-nhanes (tools/download_nhanes.py, commit e57f484bf414) on 2026-12-16. Changes: component and
cycle lists come from nhanes.files and can be chosen on the command line; the cache directory is configurable.
The manifest is merged across runs (2026-12-19): a run for some cycles or components no longer drops other rows.

AI disclosure: written by Claude Code (Anthropic), models claude-sonnet-5-5 (original) and claude-opus-5-5 (port).
"""
import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import requests

from ckm_public_data.nhanes import files

XPT_MAGIC = b"HEADER RECORD*******LIBRARY HEADER RECORD"


def default_raw_dir():
    root = os.environ.get("CKM_DATA_DIR")
    return Path(root) / "nhanes" / "raw" if root else Path("data") / "nhanes" / "raw"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_xpt(path):
    with open(path, "rb") as f:
        return f.read(len(XPT_MAGIC)) == XPT_MAGIC


def fetch(url, dest, tries=3):
    for k in range(tries):
        try:
            r = requests.get(url, timeout=120, stream=True)
            r.raise_for_status()
            tmp = dest.with_suffix(".part")
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
            tmp.replace(dest)
            return
        except requests.RequestException as e:
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))
            print(f"  retry after: {e}")


def download(raw_dir=None, components=files.CKM_COMPONENTS, cycles=files.ALL_CYCLES, force=False, check=False):
    """Download (or with check=True only verify) the requested files. Returns (manifest rows, problems)."""
    raw = Path(raw_dir) if raw_dir else default_raw_dir()
    raw.mkdir(parents=True, exist_ok=True)
    rows, bad = [], []
    for cycle, comp, name, url in files.wanted(components, cycles):
        d = raw / cycle
        d.mkdir(exist_ok=True)
        dest = d / f"{name}.xpt"
        if not dest.exists() or force:
            if check:
                bad.append(f"{cycle}/{name}: missing")
                continue
            print(f"downloading {cycle}/{name}")
            try:
                fetch(url, dest)
            except requests.RequestException as e:
                bad.append(f"{cycle}/{name}: download failed ({e})")
                continue
        if not is_xpt(dest):
            bad.append(f"{cycle}/{name}: not an XPT file (size {dest.stat().st_size})")
            continue
        rows.append((cycle, comp, name, dest.stat().st_size, sha256(dest), url))
    write_manifest(raw, rows)
    return rows, bad


MANIFEST_HEADER = ("cycle", "component", "file", "bytes", "sha256", "url")


def write_manifest(raw, rows):
    """Merge rows into raw/MANIFEST.tsv: rows for files in this run replace earlier rows for the same cycle and file;
    rows for other files (an earlier run with other cycles or components) are kept. Sorted by cycle and file."""
    path = Path(raw) / "MANIFEST.tsv"
    merged = {}
    if path.exists():
        lines = path.read_text(encoding="utf-8").splitlines()
        if lines and tuple(lines[0].split("\t")) == MANIFEST_HEADER:
            for line in lines[1:]:
                parts = line.split("\t")
                if len(parts) == len(MANIFEST_HEADER):
                    merged[(parts[0], parts[2])] = parts
    for r in rows:
        merged[(r[0], r[2])] = [str(x) for x in r]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(MANIFEST_HEADER) + "\n")
        for k in sorted(merged):
            f.write("\t".join(merged[k]) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw-dir", help="cache directory (default: $CKM_DATA_DIR/nhanes/raw or ./data/nhanes/raw)")
    ap.add_argument("--components", nargs="+", default=list(files.CKM_COMPONENTS))
    ap.add_argument("--cycles", nargs="+", default=list(files.ALL_CYCLES), choices=list(files.ALL_CYCLES))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--check", action="store_true", help="verify existing files only; download nothing")
    a = ap.parse_args(argv)
    rows, bad = download(a.raw_dir, a.components, a.cycles, a.force, a.check)
    print(f"\n{len(rows)} files verified as XPT; manifest written next to them (MANIFEST.tsv)")
    if bad:
        print("PROBLEMS:")
        for b in bad:
            print("  ", b)
        sys.exit(1)


if __name__ == "__main__":
    main()
