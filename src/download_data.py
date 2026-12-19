"""Download the UCI Online Retail II dataset.

Source: UCI Machine Learning Repository, dataset 502.
https://archive.ics.uci.edu/dataset/502/online+retail+ii
Licence: Creative Commons Attribution 4.0 International (CC BY 4.0).

The raw file is written to data/raw/ (git-ignored) and is not redistributed
in this repository.
"""

from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
ZIP_PATH = RAW_DIR / "online_retail_ii.zip"
XLSX_PATH = RAW_DIR / "online_retail_II.xlsx"


def download(force: bool = False) -> Path:
    """Download and extract the dataset if it is not already present."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if XLSX_PATH.exists() and not force:
        print(f"Already present: {XLSX_PATH} ({XLSX_PATH.stat().st_size / 1e6:.1f} MB)")
        return XLSX_PATH

    print(f"Downloading {URL} ...")
    request = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        ZIP_PATH.write_bytes(response.read())
    print(f"Downloaded {ZIP_PATH.stat().st_size / 1e6:.1f} MB")

    with zipfile.ZipFile(ZIP_PATH) as archive:
        names = archive.namelist()
        print(f"Archive contents: {names}")
        xlsx_names = [n for n in names if n.lower().endswith(".xlsx")]
        if not xlsx_names:
            raise RuntimeError(f"No .xlsx file found in archive: {names}")
        # Extract only the workbook, under a stable filename.
        with archive.open(xlsx_names[0]) as src:
            XLSX_PATH.write_bytes(src.read())
    print(f"Extracted: {XLSX_PATH} ({XLSX_PATH.stat().st_size / 1e6:.1f} MB)")
    return XLSX_PATH


if __name__ == "__main__":
    download()
