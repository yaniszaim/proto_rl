#!/usr/bin/env python
"""Download AEMO's public monthly price-and-demand files (NEM regional reference price RRP and total demand) into
data_public/aemo/ (git-ignored). Files before October 2021 have 30-minute trading intervals; later ones 5-minute.

Usage:  python scripts/fetch_aemo_prices.py --regions SA1 --start 2019-07 --end 2024-06
"""
from __future__ import annotations

import argparse
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://aemo.com.au/aemo/data/nem/priceanddemand/PRICE_AND_DEMAND_{ym}_{region}.csv"


def months(start: str, end: str) -> list[str]:
    y, m = map(int, start.split("-"))
    y1, m1 = map(int, end.split("-"))
    out = []
    while (y, m) <= (y1, m1):
        out.append(f"{y}{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", nargs="+", default=["SA1"])
    ap.add_argument("--start", required=True, help="YYYY-MM")
    ap.add_argument("--end", required=True, help="YYYY-MM")
    args = ap.parse_args()
    out = ROOT / "data_public" / "aemo"
    out.mkdir(parents=True, exist_ok=True)
    for region in args.regions:
        for ym in months(args.start, args.end):
            path = out / f"PRICE_AND_DEMAND_{ym}_{region}.csv"
            if path.exists() and path.stat().st_size > 1000:
                continue
            req = urllib.request.Request(URL.format(ym=ym, region=region), headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                path.write_bytes(r.read())
            print(path.name, path.stat().st_size, flush=True)
            time.sleep(0.5)


if __name__ == "__main__":
    main()
