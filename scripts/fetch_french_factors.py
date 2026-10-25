#!/usr/bin/env python
"""Download the Fama-French daily factors (public, Kenneth R. French data library) for the allocation experiments (X4).

Writes data_public/french/ff_daily.csv with columns date, mkt_rf, rf (daily, decimals; mkt_rf is the market's return
in excess of the one-month T-bill). data_public/ is git-ignored; results that use it commit aggregates only.

Usage:  python -I scripts/fetch_french_factors.py
"""
from __future__ import annotations

import csv
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip"
OUT = Path(__file__).resolve().parents[1] / "data_public" / "french"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = urllib.request.urlopen(URL, timeout=60).read()
    (OUT / "F-F_Research_Data_Factors_daily_CSV.zip").write_bytes(raw)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        text = z.read(z.namelist()[0]).decode("latin-1")
    rows = []
    for rec in csv.reader(io.StringIO(text)):
        if len(rec) >= 5 and rec[0].strip().isdigit() and len(rec[0].strip()) == 8:
            d = rec[0].strip()
            rows.append((f"{d[:4]}-{d[4:6]}-{d[6:]}", float(rec[1]) / 100, float(rec[4]) / 100))
    with open(OUT / "ff_daily.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "mkt_rf", "rf"])
        w.writerows(rows)
    print(f"{len(rows)} days, {rows[0][0]} to {rows[-1][0]} -> {OUT / 'ff_daily.csv'}")


if __name__ == "__main__":
    main()
