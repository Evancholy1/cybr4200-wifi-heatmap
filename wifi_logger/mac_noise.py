#!/usr/bin/env python3
"""
mac_noise.py - record the noise floor on a Mac, then merge it into the Dell's data.

The Dell's Intel card doesn't report noise, so SNR is blank in point_summary.csv.
macOS does report noise (for the channel it is connected on), so:

  1) RECORD on the Mac, standing at the same points (sudo needed for wdutil):
       sudo python3 mac_noise.py record --session walk1
     Type the point ID (or Enter for the next one); it reads `wdutil info`
     10 times, 1 s apart, and appends to data/<session>/mac_noise.csv

  2) MERGE (on either laptop, after copying mac_noise.csv next to the Dell's data):
       python3 mac_noise.py merge --session walk1
     Writes data/<session>/point_summary_with_noise.csv with noise_dbm and
     snr_db filled in for 5 GHz rows, plus noise_source saying where each value came from.

Standard library only.
"""

import argparse
import csv
import datetime as dt
import os
import re
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = ["session", "point_id", "timestamp", "sample", "noise_dbm", "rssi_dbm", "channel", "band", "width_mhz"]


def read_wdutil():
    txt = subprocess.run(["wdutil", "info"], capture_output=True, text=True).stdout
    noise = re.search(r"Noise\s*:\s*(-?\d+)\s*dBm", txt)
    rssi = re.search(r"RSSI\s*:\s*(-?\d+)\s*dBm", txt)
    ch = re.search(r"Channel\s*:\s*(\d)g(\d+)/(\d+)", txt)       # e.g. 5g157/20
    return dict(noise_dbm=int(noise.group(1)) if noise else None,
                rssi_dbm=int(rssi.group(1)) if rssi else None,
                band="2.4" if ch and ch.group(1) == "2" else ("5" if ch and ch.group(1) == "5" else ""),
                channel=int(ch.group(2)) if ch else None,
                width_mhz=int(ch.group(3)) if ch else None)


def point_ids():
    path = os.path.join(HERE, "wifi_grid_points_floor2_v2.csv")
    with open(path, newline="") as fh:
        return [r["point_id"] for r in csv.DictReader(fh)]


def record(args):
    if sys.platform != "darwin":
        sys.exit("record mode runs on the Mac (it uses wdutil)")
    if os.geteuid() != 0:
        sys.exit("run with sudo: sudo python3 mac_noise.py record --session " + args.session)
    folder = os.path.join(HERE, "data", args.session)
    os.makedirs(folder, exist_ok=True)
    out = os.path.join(folder, "mac_noise.csv")
    done = set()
    if os.path.exists(out):
        with open(out, newline="") as fh:
            done = {r["point_id"] for r in csv.DictReader(fh)}
    ids = point_ids()
    test = read_wdutil()
    print(f"Mac connected on {test['band']} GHz channel {test['channel']}, noise {test['noise_dbm']} dBm")
    if test["band"] != "5":
        print("!! The Mac is not on 5 GHz. Noise is only reported for the connected channel, so")
        print("   reconnect until it lands on 5 GHz (forget/rejoin CU Secure, or move closer to an AP).")
    seen_values = []
    while True:
        nxt = next((p for p in ids if p not in done), None)
        cmd = input(f"\n[{len(done)} recorded] point id (Enter = {nxt}), 'quit': ").strip().upper()
        if cmd in ("Q", "QUIT"):
            break
        pid = cmd or nxt
        if pid not in ids:
            print("   not in the points file")
            continue
        input(f"   {pid}: hold the Mac at about 1 m, press Enter...")
        rows = []
        for k in range(args.samples):
            r = read_wdutil()
            rows.append(dict(session=args.session, point_id=pid,
                             timestamp=dt.datetime.now().isoformat(timespec="seconds"), sample=k + 1, **r))
            time.sleep(1)
        new = not os.path.exists(out)
        with open(out, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerows(rows)
        vals = [r["noise_dbm"] for r in rows if r["noise_dbm"] is not None]
        seen_values += vals
        done.add(pid)
        print(f"   noise median {statistics.median(vals) if vals else '-'} dBm "
              f"(range {min(vals) if vals else '-'} to {max(vals) if vals else '-'}), "
              f"ch {rows[-1]['channel']}  saved")
        if len(seen_values) >= 30 and len(set(seen_values)) == 1:
            print(f"   note: every reading so far is exactly {seen_values[0]} dBm - macOS may be reporting a")
            print("   fixed estimate, not a measurement. Worth mentioning in the report.")


def merge(args):
    folder = os.path.join(HERE, "data", args.session)
    summ = os.path.join(folder, "point_summary.csv")
    mac = args.mac_file or os.path.join(folder, "mac_noise.csv")
    for f in (summ, mac):
        if not os.path.exists(f):
            sys.exit(f"missing {f}")
    by_point, all_vals = {}, []
    with open(mac, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["noise_dbm"] and r["band"] == "5":
                v = float(r["noise_dbm"])
                by_point.setdefault(r["point_id"], []).append(v)
                all_vals.append(v)
    if not all_vals:
        sys.exit("no 5 GHz noise readings in " + mac)
    overall = round(statistics.median(all_vals), 1)
    with open(summ, newline="") as fh:
        rows = list(csv.DictReader(fh))
        fields = list(rows[0].keys())
    n_point = n_overall = 0
    for r in rows:
        if r["band"] != "5" or r.get("noise_source") == "survey":
            continue
        vals = by_point.get(r["point_id"])
        if vals:
            nz, src = round(statistics.median(vals), 1), "mac-same-point"
            n_point += 1
        else:
            nz, src = overall, "mac-floor-median"
            n_overall += 1
        r["noise_dbm"], r["noise_source"] = nz, src
        if r["rssi_median_dbm"]:
            r["snr_db"] = round(float(r["rssi_median_dbm"]) - nz, 1)
    out = os.path.join(folder, "point_summary_with_noise.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Mac noise: {len(all_vals)} readings at {len(by_point)} points, median {overall} dBm, "
          f"range {min(all_vals)} to {max(all_vals)} dBm")
    if len(set(all_vals)) == 1:
        print("note: all Mac readings are identical - likely a fixed estimate from macOS, not a measurement")
    print(f"filled {n_point} rows from the same point, {n_overall} rows from the floor-wide median")
    print(f"wrote {out}")


def main():
    p = argparse.ArgumentParser(description="Record noise floor on a Mac and merge it into the Dell's data")
    sub = p.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("record", help="on the Mac: record noise at each point")
    r.add_argument("--session", required=True)
    r.add_argument("--samples", type=int, default=10)
    m = sub.add_parser("merge", help="fill noise and SNR into point_summary.csv")
    m.add_argument("--session", required=True)
    m.add_argument("--mac-file", default=None, help="path to mac_noise.csv if not in data/<session>/")
    args = p.parse_args()
    record(args) if args.mode == "record" else merge(args)


if __name__ == "__main__":
    main()
