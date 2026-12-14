#!/usr/bin/env python3
"""
fetch_goes_abi.py - Part B deliverable (iv) groundwork: pull GOES-East ABI L2
products for the Kentucky study window from the NOAA open-data S3 archive.

Products (CLI-selectable, defaults cover the three Part B roles):
  DSRC   Downward Shortwave Radiation, CONUS   hourly, 0.25 deg lat/lon, DAYTIME ONLY
  LSTC   Land Surface Temperature, CONUS       hourly, 2 km fixed grid
  ACMC   Clear Sky Mask, CONUS                 5-min, 2 km  (top-of-hour scan kept)
  CODC   Cloud Optical Depth, CONUS            5-min, 2 km, daytime  (top-of-hour kept)

SATELLITE TRANSITION (must be handled, and disclosed in the paper): GOES-19 was
declared the operational GOES-East satellite at 2025-04-04 15:00 UTC, and GOES-16
data distribution stopped shortly after. Hours before the transition come from
noaa-goes16; hours at/after come from noaa-goes19; if the primary bucket has no
files for an hour, the other bucket is tried before recording a miss.

Design (fetch_hrrr.py mold):
  * anonymous S3 via plain HTTPS (list-type=2 REST listing; no boto3, no creds)
  * one file kept per (product, hour): the scan whose START time is closest to
    the top of the hour (hourly products have one file; 5-min products have ~12)
  * resumable: existing complete files are skipped (size checked vs S3 listing)
  * atomic: download to .part in the same directory, then os.replace
  * smoke gate: --limit N processes only the first N hours (run this FIRST)
  * per-run manifest CSV (hour, product, key, bytes, status) written atomically
  * daytime-only products at night are recorded as 'no_file', not errors

Volume: 4 CONUS products x 2 years hourly is O(100-200 GB). Trivial vs 65 TB.

Smoke:
    python scripts/fetch_goes_abi.py --limit 3 --workers 1
Full window (Part A study window: 2024 training + 2025 evaluation), tmux'd:
    python scripts/fetch_goes_abi.py --start 2024-01-01 --end 2026-01-01 --workers 8
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
import tempfile
import time
import urllib.request
import urllib.error
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

# GOES-19 declared operational GOES-East 2025-04-04 15:00 UTC (NOAA NODD notice);
# GOES-16 distribution stopped shortly after. Hard cutover with cross-bucket fallback.
G19_TRANSITION = datetime(2025, 4, 4, 15, 0, tzinfo=timezone.utc)
BUCKETS = {"G16": "noaa-goes16", "G19": "noaa-goes19"}
S3_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
FNAME_RE = re.compile(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{3})_")  # sYYYYDDDHHMMSSs

DEFAULT_PRODUCTS = ["DSRC", "LSTC", "ACMC", "CODC"]
RETRIES = 4
RETRY_SLEEP = 5.0


def http_get(url: str, timeout: float = 60.0) -> bytes:
    last = None
    for attempt in range(RETRIES):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read()
        except (urllib.error.URLError, urllib.error.HTTPError, OSError) as e:
            last = e
            if isinstance(e, urllib.error.HTTPError) and e.code == 404:
                raise
            time.sleep(RETRY_SLEEP * (attempt + 1))
    raise RuntimeError(f"GET failed after {RETRIES} tries: {url} ({last})")


def list_hour(bucket: str, product: str, t: datetime) -> list[tuple[str, int]]:
    """List (key, size) under ABI-L2-<product>/<YYYY>/<DDD>/<HH>/ via the S3
    REST API (anonymous). Returns [] if the prefix is empty."""
    doy = t.timetuple().tm_yday
    prefix = f"ABI-L2-{product}/{t.year}/{doy:03d}/{t.hour:02d}/"
    url = (f"https://{bucket}.s3.amazonaws.com/?list-type=2"
           f"&prefix={urllib.parse.quote(prefix)}&max-keys=1000")
    out, token = [], None
    while True:
        u = url + (f"&continuation-token={urllib.parse.quote(token)}" if token else "")
        root = ET.fromstring(http_get(u))
        for c in root.findall(f"{S3_NS}Contents"):
            key = c.find(f"{S3_NS}Key").text
            size = int(c.find(f"{S3_NS}Size").text)
            if key.endswith(".nc"):
                out.append((key, size))
        trunc = root.find(f"{S3_NS}IsTruncated")
        if trunc is not None and trunc.text == "true":
            token = root.find(f"{S3_NS}NextContinuationToken").text
        else:
            return out


def scan_start_minutes(key: str) -> float | None:
    """Minutes past the hour of the scan START time encoded in the filename."""
    m = FNAME_RE.search(key)
    if not m:
        return None
    return int(m.group(4)) + int(m.group(5)) / 600.0


def pick_top_of_hour(keys: list[tuple[str, int]]) -> tuple[str, int] | None:
    """Keep the scan starting closest to minute 0 (hourly products have one
    file anyway; 5-min products collapse to the top-of-hour scan)."""
    best, best_d = None, 1e9
    for key, size in keys:
        mm = scan_start_minutes(key)
        if mm is None:
            continue
        d = min(mm, 60.0 - mm)  # distance to the nearest top of hour boundary
        if d < best_d:
            best, best_d = (key, size), d
    return best


def bucket_order(t: datetime) -> list[str]:
    primary = BUCKETS["G16"] if t < G19_TRANSITION else BUCKETS["G19"]
    other = BUCKETS["G19"] if primary == BUCKETS["G16"] else BUCKETS["G16"]
    return [primary, other]


def download(bucket: str, key: str, size: int, dest: Path) -> str:
    """Atomic download; skip if a complete file already exists."""
    if dest.exists() and dest.stat().st_size == size:
        return "exists"
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://{bucket}.s3.amazonaws.com/{urllib.parse.quote(key)}"
    data = http_get(url, timeout=300.0)
    if len(data) != size:
        raise RuntimeError(f"size mismatch for {key}: got {len(data)}, expected {size}")
    fd, tmp = tempfile.mkstemp(dir=str(dest.parent), suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, dest)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return "downloaded"


def task(t: datetime, product: str, outdir: Path) -> dict:
    rec = {"hour": t.strftime("%Y-%m-%dT%H"), "product": product,
           "bucket": "", "key": "", "bytes": 0, "status": ""}
    try:
        for bucket in bucket_order(t):
            keys = list_hour(bucket, product, t)
            chosen = pick_top_of_hour(keys) if keys else None
            if chosen:
                key, size = chosen
                doy = t.timetuple().tm_yday
                dest = outdir / product / f"{t.year}" / f"{doy:03d}" / Path(key).name
                rec.update(bucket=bucket, key=key, bytes=size,
                           status=download(bucket, key, size, dest))
                return rec
        rec["status"] = "no_file"   # normal at night for DSRC / CODC
        return rec
    except Exception as e:  # noqa: BLE001 - record and continue; the manifest is the audit
        rec["status"] = f"error: {e}"
        return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2024-01-01", help="first day (UTC, inclusive)")
    ap.add_argument("--end", default="2026-01-01", help="end day (UTC, exclusive)")
    ap.add_argument("--products", default=",".join(DEFAULT_PRODUCTS),
                    help="comma list of ABI L2 CONUS product codes (no ABI-L2- prefix)")
    ap.add_argument("--outdir", default="data/raw/goes")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0,
                    help="smoke gate: process only the first N hours (0 = all)")
    ap.add_argument("--stride", type=int, default=1,
                    help="fetch every Nth hour (1 = every hour)")
    args = ap.parse_args()

    t0 = datetime.fromisoformat(args.start).replace(tzinfo=timezone.utc)
    t1 = datetime.fromisoformat(args.end).replace(tzinfo=timezone.utc)
    products = [p.strip().upper() for p in args.products.split(",") if p.strip()]
    outdir = Path(args.outdir)

    hours = []
    t = t0
    while t < t1:
        hours.append(t)
        t += timedelta(hours=args.stride)
    if args.limit > 0:
        hours = hours[:args.limit]
        print(f"[SMOKE] limited to first {len(hours)} hour(s)")

    n_g16 = sum(1 for h in hours if h < G19_TRANSITION)
    print(f"window {args.start} .. {args.end} (stride {args.stride}): "
          f"{len(hours)} hours x {len(products)} products = {len(hours)*len(products)} tasks")
    print(f"satellite split at {G19_TRANSITION.isoformat()}: "
          f"{n_g16} hours GOES-16, {len(hours)-n_g16} hours GOES-19")

    jobs = [(h, p) for h in hours for p in products]
    stats = {"downloaded": 0, "exists": 0, "no_file": 0, "error": 0}
    records = []
    t_start = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(task, h, p, outdir): (h, p) for h, p in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            records.append(rec)
            key = rec["status"].split(":")[0] if rec["status"].startswith("error") \
                else rec["status"]
            stats[key] = stats.get(key, 0) + 1
            if rec["status"].startswith("error"):
                print(f"  ERROR {rec['hour']} {rec['product']}: {rec['status']}",
                      file=sys.stderr)
            if i % 200 == 0 or i == len(jobs):
                el = time.time() - t_start
                print(f"  {i}/{len(jobs)} ({100*i/len(jobs):.1f}%) "
                      f"dl={stats.get('downloaded',0)} skip={stats.get('exists',0)} "
                      f"nofile={stats.get('no_file',0)} err={stats.get('error',0)} "
                      f"[{el:.0f}s, {i/max(el,1e-9):.1f} tasks/s]")

    # atomic per-run manifest
    outdir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    man = outdir / f"manifest_{stamp}.csv"
    fd, tmp = tempfile.mkstemp(dir=str(outdir), suffix=".csv.tmp")
    with os.fdopen(fd, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["hour", "product", "bucket", "key",
                                          "bytes", "status"])
        w.writeheader()
        for r in sorted(records, key=lambda r: (r["hour"], r["product"])):
            w.writerow(r)
    os.replace(tmp, man)

    gb = sum(r["bytes"] for r in records
             if r["status"] in ("downloaded", "exists")) / 1e9
    print(f"\ndone: {stats} | on-disk selection ~{gb:.1f} GB | manifest -> {man}")
    if stats.get("error", 0) > 0:
        print("errors occurred; re-running the same command retries only the gaps "
              "(existing complete files are skipped).", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
