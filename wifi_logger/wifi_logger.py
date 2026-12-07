#!/usr/bin/env python3
"""
wifi_logger.py - point-by-point Wi-Fi measurement logger for the
1135 Broadway floor-2 heat-map project (CYBR 4200).

You type the point you are standing at (e.g. P07 or R0), press Enter, and the
script:
  1. runs 3 passive scans  -> RSSI, channel and width of every radio it hears
  2. samples the link for 30 s -> RSSI, TX/RX PHY rate, MCS, spatial streams
  3. reads the noise floor per channel (iw survey dump)
  4. runs one short throughput test (speedtest or iperf3)
  5. groups BSSIDs into physical radios (last 3 bytes of the MAC),
     takes medians, works out SNR and the 3D distance to every mapped AP,
     and appends everything to CSV files you can analyse later.

Linux only (uses `iw`). Run with sudo so scans are allowed.
Standard library only - no pip installs needed for the logger itself.

Quick start
    sudo python3 wifi_logger.py --session walk1
    sudo python3 wifi_logger.py --session test --simulate      # no hardware needed

Inputs (same folder by default)
    wifi_grid_points_floor2_v2.csv   point_id, x_m, y_m, ... (optional walls_AP1..walls_AP10)
    wifi_access_points_floor2.csv    ap_id, x_m, y_m, radio_id_last3bytes, ...

Outputs (data/<session>/)
    point_summary.csv   one row per point x radio  <- the main analysis table
    raw_scans.csv       every BSSID reading from every scan
    link_samples.csv    every 1-second link sample
    throughput.csv      one row per throughput test
    session_log.txt     what happened, with timestamps
"""

import argparse
import csv
import datetime as dt
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import time

CAMPUS_SSIDS = {"CU Secure", "eduroam", "CU Guest"}

# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------

def now():
    return dt.datetime.now().isoformat(timespec="seconds")


def freq_to_channel(freq):
    f = int(round(float(freq)))
    if 2412 <= f <= 2472:
        return (f - 2407) // 5
    if f == 2484:
        return 14
    if 5000 <= f <= 5900:
        return (f - 5000) // 5
    if 5955 <= f <= 7115:
        return (f - 5950) // 5
    return None


def band_of(freq):
    f = float(freq)
    if f < 3000:
        return "2.4"
    if f < 5925:
        return "5"
    return "6"


def radio_id(bssid):
    """Physical radio key: last 3 bytes of the MAC (e.g. 'e2:5c:91')."""
    return bssid.lower()[-8:]


def med(values):
    v = [x for x in values if x is not None]
    return round(statistics.median(v), 1) if v else None


def fmt(v, unit=""):
    return "-" if v is None else f"{v}{unit}"


class Out:
    """Appends rows to CSV files, writing the header the first time."""

    def __init__(self, folder):
        self.folder = folder
        os.makedirs(folder, exist_ok=True)

    def append(self, name, fields, rows):
        path = os.path.join(self.folder, name)
        new = not os.path.exists(path) or os.path.getsize(path) == 0
        with open(path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            if new:
                w.writeheader()
            for r in rows:
                w.writerow(r)

    def log(self, msg):
        with open(os.path.join(self.folder, "session_log.txt"), "a") as fh:
            fh.write(f"{now()}  {msg}\n")


# ----------------------------------------------------------------------------
# parsing iw output
# ----------------------------------------------------------------------------

def parse_scan(text):
    """Parse `iw dev X scan` output into a list of dicts, one per BSS."""
    out, cur = [], None
    for line in text.splitlines():
        m = re.match(r"^BSS ([0-9a-fA-F:]{17})", line)
        if m:
            cur = {"bssid": m.group(1).lower(), "ssid": "", "freq": None, "signal": None,
                   "ht_width": None, "vht_width": None, "tpc_dbm": None,
                   "associated": "associated" in line}
            out.append(cur)
            continue
        if cur is None:
            continue
        s = line.strip()
        if s.startswith("freq:"):
            cur["freq"] = float(s.split()[1])
        elif s.startswith("signal:"):
            cur["signal"] = float(s.split()[1])
        elif s.startswith("SSID:"):
            cur["ssid"] = s[5:].strip()
        elif "STA channel width:" in s:
            cur["ht_width"] = s.split("STA channel width:")[1].strip()
        elif re.match(r"\* channel width: \d", s):
            cur["vht_width"] = int(re.search(r"channel width: (\d)", s).group(1))
        elif s.startswith("TPC report"):
            m2 = re.search(r"TX power: (-?\d+)", s)
            if m2:
                cur["tpc_dbm"] = int(m2.group(1))
    for b in out:
        b["width_mhz"] = width_from(b)
    return [b for b in out if b["freq"] is not None and b["signal"] is not None]


def width_from(b):
    vw = b.get("vht_width")
    if vw == 1:
        return 80
    if vw in (2, 3):
        return 160
    hw = (b.get("ht_width") or "").lower()
    if hw.startswith("any"):
        return 40
    if hw.startswith("20"):
        return 20
    return None


def parse_link(text):
    """Parse `iw dev X link` (+ optional station dump) into one sample."""
    if "Not connected" in text or "Connected to" not in text:
        return None
    d = {"bssid": re.search(r"Connected to ([0-9a-fA-F:]{17})", text).group(1).lower()}
    m = re.search(r"freq:\s*([\d.]+)", text)
    d["freq"] = float(m.group(1)) if m else None
    m = re.search(r"signal:\s*(-?\d+)", text)
    d["signal"] = int(m.group(1)) if m else None
    for key in ("tx", "rx"):
        m = re.search(rf"{key} bitrate:\s*([\d.]+) MBit/s(.*)", text)
        rate = mcs = nss = None
        if m:
            rate = float(m.group(1))
            rest = m.group(2)
            mm = re.search(r"(?:VHT-|HE-|EHT-)?MCS (\d+)", rest)
            mcs = int(mm.group(1)) if mm else None
            mn = re.search(r"(?:VHT-|HE-|EHT-)NSS (\d+)", rest)
            if mn:
                nss = int(mn.group(1))
            elif mcs is not None and "VHT" not in rest and "HE" not in rest:
                nss = mcs // 8 + 1          # 802.11n: MCS 0-7 = 1 stream, 8-15 = 2 ...
        d[f"{key}_rate"], d[f"{key}_mcs"], d[f"{key}_nss"] = rate, mcs, nss
    return d


def parse_survey(text):
    """Parse `iw dev X survey dump` -> {freq: noise_dBm}, in_use_freq."""
    noise, in_use, cur = {}, None, None
    for line in text.splitlines():
        m = re.search(r"frequency:\s*(\d+)", line)
        if m:
            cur = int(m.group(1))
            if "in use" in line:
                in_use = cur
            continue
        m = re.search(r"noise:\s*(-?\d+)", line)
        if m and cur is not None:
            noise[cur] = int(m.group(1))
    return noise, in_use


# ----------------------------------------------------------------------------
# radio backends: real hardware and a simulator for testing at home
# ----------------------------------------------------------------------------

class Hardware:
    def __init__(self, iface, tput, iperf_server):
        self.iface, self.tput, self.iperf_server = iface, tput, iperf_server

    def _run(self, args, timeout=40):
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr

    def scan(self):
        for attempt in range(5):
            code, txt = self._run(["iw", "dev", self.iface, "scan", "flush"])
            if code == 0 and "BSS " in txt:
                return txt
            time.sleep(2)                      # 'Device or resource busy' -> retry
        raise RuntimeError(f"scan failed: {txt.strip()[:200]}")

    def link(self):
        return self._run(["iw", "dev", self.iface, "link"])[1]

    def survey(self):
        return self._run(["iw", "dev", self.iface, "survey", "dump"])[1]

    def throughput(self):
        """Returns dict(down_mbps, up_mbps, ping_ms, tool)."""
        if self.tput == "none":
            return None
        if self.tput == "iperf3":
            res = {"tool": f"iperf3 {self.iperf_server}"}
            for direction, flag in (("up_mbps", []), ("down_mbps", ["-R"])):
                code, txt = self._run(["iperf3", "-c", self.iperf_server, "-t", "8", "-J"] + flag, 30)
                try:
                    j = json.loads(txt[txt.index("{"):])
                    bps = j["end"]["sum_received"]["bits_per_second"]
                    res[direction] = round(bps / 1e6, 1)
                except Exception:
                    res[direction] = None
            res["ping_ms"] = None
            return res
        # speedtest: prefer Ookla's official CLI, fall back to speedtest-cli
        if shutil.which("speedtest") and not shutil.which("speedtest-cli"):
            code, txt = self._run(["speedtest", "-f", "json", "--accept-license", "--accept-gdpr"], 90)
            try:
                j = json.loads(txt[txt.index("{"):])
                return {"tool": "ookla speedtest", "down_mbps": round(j["download"]["bandwidth"] * 8 / 1e6, 1),
                        "up_mbps": round(j["upload"]["bandwidth"] * 8 / 1e6, 1), "ping_ms": j["ping"]["latency"]}
            except Exception:
                return {"tool": "ookla speedtest", "down_mbps": None, "up_mbps": None, "ping_ms": None}
        code, txt = self._run(["speedtest-cli", "--json", "--secure"], 90)
        try:
            j = json.loads(txt[txt.index("{"):])
            return {"tool": "speedtest-cli", "down_mbps": round(j["download"] / 1e6, 1),
                    "up_mbps": round(j["upload"] / 1e6, 1), "ping_ms": round(j["ping"], 1)}
        except Exception:
            return {"tool": "speedtest-cli", "down_mbps": None, "up_mbps": None, "ping_ms": None}


class Simulator:
    """Fakes iw output from the AP map with a log-distance model, so the whole
    pipeline (parsing, grouping, distances, CSVs) can be tested anywhere."""

    CH5 = [36, 40, 44, 48, 149, 153, 157, 161, 165, 52]
    CH24 = [1, 6, 11]

    def __init__(self, aps, ap_h, laptop_h, seed=7):
        self.rng = random.Random(seed)
        self.aps = aps
        self.dh = ap_h - laptop_h
        self.pos = (0.0, 0.0)
        self.radios = []
        for i, ap in enumerate(aps):
            rid = ap.get("radio_id") or f"e2:5c:{0x90 + i:02x}"
            self.radios.append(dict(rid=rid, x=ap["x"], y=ap["y"], f5=5000 + 5 * self.CH5[i % 10],
                                    f24=2407 + 5 * self.CH24[i % 3], z=0.0))
        for j in range(5):   # off-floor radios (floor 1): heard weakly through the slab
            self.radios.append(dict(rid=f"e2:5d:{0x40 + j:02x}", x=self.rng.uniform(0, 28),
                                    y=self.rng.uniform(0, 36), f5=5000 + 5 * self.CH5[(j + 3) % 10],
                                    f24=2407 + 5 * self.CH24[j % 3], z=4.2, extra=15))
        self.assoc = None

    def at(self, x, y):
        self.pos = (x, y)

    def _rssi(self, r, band):
        d = math.sqrt((self.pos[0] - r["x"]) ** 2 + (self.pos[1] - r["y"]) ** 2 + (self.dh + r["z"]) ** 2)
        p0 = -38 if band == "5" else -42
        n = 3.0 if band == "5" else 2.7
        return p0 - 10 * n * math.log10(max(d, 1)) - r.get("extra", 0) + self.rng.gauss(0, 3)

    def scan(self):
        lines = []
        best = None
        for r in self.radios:
            for band, f, b3 in (("5", r["f5"], "1b"), ("2.4", r["f24"], "0b")):
                s = self._rssi(r, band)
                if s < -92:
                    continue
                for pre, ssid in (("02", "CU Secure"), ("3e", "eduroam"), ("1a", "CU Guest"), ("12", "")):
                    bss = f"{pre}:3f:{b3}:{r['rid']}"
                    sig = round(s + self.rng.gauss(0, 0.7))
                    lines += [f"BSS {bss}(on sim0)", f"\tfreq: {f}.0", f"\tsignal: {sig}.00 dBm"]
                    if ssid:
                        lines.append(f"\tSSID: {ssid}")
                    lines += ["\tHT operation:", "\t\t * STA channel width: 20 MHz",
                              "\tVHT operation:", "\t\t * channel width: 0 (20 or 40 MHz)"]
                if band == "5" and (best is None or s > best[1]):
                    best = (r, s)
        lines += ["BSS 92:cd:b6:6f:fd:54(on sim0)", "\tfreq: 2437.0", "\tsignal: -60.00 dBm",
                  "\tSSID: DIRECT-54-HP M477 LaserJet"]
        if best:
            self.assoc = best[0]
        return "\n".join(lines)

    def link(self):
        r = self.assoc or self.radios[0]
        s = round(self._rssi(r, "5"))
        mcs = max(0, min(9, int((s + 82) / 3.5)))
        rate = [6.5, 13, 19.5, 26, 39, 52, 58.5, 65, 78, 86.7][mcs] * 2
        return (f"Connected to 02:3f:1b:{r['rid']} (on sim0)\n\tSSID: CU Secure\n\tfreq: {r['f5']}.0\n"
                f"\tsignal: {s} dBm\n\trx bitrate: {rate:.1f} MBit/s VHT-MCS {mcs} short GI VHT-NSS 2\n"
                f"\ttx bitrate: {rate:.1f} MBit/s VHT-MCS {mcs} short GI VHT-NSS 2\n")

    def survey(self):
        r = self.assoc or self.radios[0]
        return (f"Survey data from sim0\n\tfrequency:\t\t\t{r['f5']} MHz [in use]\n"
                f"\tnoise:\t\t\t\t{-93 + self.rng.randint(-2, 2)} dBm\n")

    def throughput(self):
        return {"tool": "simulated", "down_mbps": round(self.rng.uniform(40, 120), 1),
                "up_mbps": round(self.rng.uniform(30, 90), 1), "ping_ms": round(self.rng.uniform(8, 20), 1)}


# ----------------------------------------------------------------------------
# the logger
# ----------------------------------------------------------------------------

SUMMARY_FIELDS = [
    "session", "point_id", "attempt", "timestamp", "x_m", "y_m",
    "radio_id", "ap_id", "on_floor", "band", "channel", "width_mhz", "freq_mhz",
    "rssi_median_dbm", "rssi_min_dbm", "rssi_max_dbm", "n_readings", "ssid_copies", "scans_heard",
    "noise_dbm", "noise_source", "snr_db", "dist_horiz_m", "dist_3d_m", "walls",
    "associated", "link_rssi_median_dbm", "tx_rate_median_mbps", "rx_rate_median_mbps",
    "tx_mcs_median", "tx_nss_median", "link_samples",
    "tput_down_mbps", "tput_up_mbps", "ping_ms", "tpc_tx_power_dbm", "notes"]
RAW_FIELDS = ["session", "point_id", "attempt", "timestamp", "scan_no", "bssid", "radio_id",
              "ssid", "freq_mhz", "channel", "band", "width_mhz", "signal_dbm", "tpc_tx_power_dbm"]
LINK_FIELDS = ["session", "point_id", "attempt", "timestamp", "bssid", "radio_id", "freq_mhz",
               "signal_dbm", "tx_rate_mbps", "tx_mcs", "tx_nss", "rx_rate_mbps", "rx_mcs", "rx_nss"]
TPUT_FIELDS = ["session", "point_id", "attempt", "timestamp", "tool", "down_mbps", "up_mbps", "ping_ms"]


class Logger:
    def __init__(self, args):
        self.a = args
        self.points = self.load_points(args.points)
        self.aps = self.load_aps(args.aps)
        self.out = Out(os.path.join(args.data_dir, args.session))
        self.radio = (Simulator(self.aps, args.ap_height, args.laptop_height) if args.simulate
                      else Hardware(args.iface, args.throughput, args.iperf_server))
        self.done = self.load_done()

    # ---- inputs -----------------------------------------------------------
    def load_points(self, path):
        pts = {}
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                pid = r["point_id"].strip()
                walls = {k.split("_", 1)[1]: r[k] for k in r if k.lower().startswith("walls_") and r[k] != ""}
                pts[pid] = dict(id=pid, x=float(r["x_m"]), y=float(r["y_m"]),
                                loc=r.get("location", ""), type=r.get("type", ""), walls=walls)
        return pts

    def load_aps(self, path):
        aps = []
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                aps.append(dict(id=r["ap_id"].strip(), x=float(r["x_m"]), y=float(r["y_m"]),
                                loc=r.get("location", ""),
                                radio_id=(r.get("radio_id_last3bytes") or "").strip().lower(), row=r))
        return aps

    def save_aps(self):
        # never write simulated radio IDs into the real AP file
        path = os.path.join(self.out.folder, "aps_simulated.csv") if self.a.simulate else self.a.aps
        rows = [ap["row"] for ap in self.aps]
        fields = list(rows[0].keys())
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    def load_done(self):
        path = os.path.join(self.out.folder, "point_summary.csv")
        done = {}
        if os.path.exists(path):
            with open(path, newline="") as fh:
                for r in csv.DictReader(fh):
                    done[r["point_id"]] = max(done.get(r["point_id"], 0), int(r["attempt"]))
        return done

    # ---- measurement steps -------------------------------------------------
    def do_scans(self, pid, attempt, n=3):
        readings = []
        for k in range(1, n + 1):
            print(f"   scan {k}/{n} ...", end="", flush=True)
            bss = parse_scan(self.radio.scan())
            ts = now()
            campus_rids = {radio_id(b["bssid"]) for b in bss if b["ssid"] in CAMPUS_SSIDS}
            rows = []
            for b in bss:
                rid = radio_id(b["bssid"])
                if b["ssid"] not in CAMPUS_SSIDS and not (b["ssid"] == "" and rid in campus_rids):
                    continue        # printers, home routers etc. - not campus radios
                row = dict(session=self.a.session, point_id=pid, attempt=attempt, timestamp=ts,
                           scan_no=k, bssid=b["bssid"], radio_id=rid, ssid=b["ssid"] or "(hidden)",
                           freq_mhz=b["freq"], channel=freq_to_channel(b["freq"]), band=band_of(b["freq"]),
                           width_mhz=b["width_mhz"], signal_dbm=b["signal"], tpc_tx_power_dbm=b["tpc_dbm"])
                rows.append(row)
            readings += rows
            print(f" {len({(r['radio_id'], r['band']) for r in rows})} campus radios")
            if k < n:
                time.sleep(1)
        self.out.append("raw_scans.csv", RAW_FIELDS, readings)
        return readings

    def do_link(self, pid, attempt, seconds):
        samples = []
        print(f"   link stats for {seconds} s ", end="", flush=True)
        for i in range(seconds):
            txt = self.radio.link()
            s = parse_link(txt)
            if s:
                samples.append(dict(session=self.a.session, point_id=pid, attempt=attempt, timestamp=now(),
                                    bssid=s["bssid"], radio_id=radio_id(s["bssid"]), freq_mhz=s["freq"],
                                    signal_dbm=s["signal"], tx_rate_mbps=s["tx_rate"], tx_mcs=s["tx_mcs"],
                                    tx_nss=s["tx_nss"], rx_rate_mbps=s["rx_rate"], rx_mcs=s["rx_mcs"],
                                    rx_nss=s["rx_nss"]))
            if i % 5 == 4:
                print(".", end="", flush=True)
            if not self.a.simulate:
                time.sleep(1)
        print(f" {len(samples)} samples")
        self.out.append("link_samples.csv", LINK_FIELDS, samples)
        return samples

    def do_noise(self):
        noise, in_use = parse_survey(self.radio.survey())
        return noise, in_use

    def do_tput(self, pid, attempt):
        if self.a.throughput == "none" and not self.a.simulate:
            return None
        print("   throughput test ...", end="", flush=True)
        t = self.radio.throughput()
        if t:
            print(f" down {fmt(t['down_mbps'])} / up {fmt(t['up_mbps'])} Mbps")
            self.out.append("throughput.csv", TPUT_FIELDS,
                            [dict(session=self.a.session, point_id=pid, attempt=attempt, timestamp=now(), **t)])
        return t

    # ---- combine everything into the analysis table -----------------------
    def summarise(self, pt, attempt, readings, samples, noise, tput):
        ap_by_rid = {ap["radio_id"]: ap for ap in self.aps if ap["radio_id"]}
        dh = self.a.ap_height - self.a.laptop_height
        assoc_rid = samples[0]["radio_id"] if samples else None
        groups = {}
        for r in readings:
            groups.setdefault((r["radio_id"], r["band"]), []).append(r)
        rows, ts = [], now()
        for (rid, band), rs in sorted(groups.items()):
            sig = [r["signal_dbm"] for r in rs]
            freq = statistics.mode([r["freq_mhz"] for r in rs])
            ap = ap_by_rid.get(rid)
            n_db = noise.get(int(round(freq)))
            src = "survey" if n_db is not None else None
            if n_db is None:
                # most cards only report noise for channels they recently sat on; the
                # thermal floor is about the same across one band, so borrow the band median
                same_band = [v for f, v in noise.items() if band_of(f) == band]
                if same_band:
                    n_db, src = round(statistics.median(same_band), 1), "same-band"
            if n_db is None and self.a.assume_noise is not None:
                n_db, src = self.a.assume_noise, "assumed"
            rssi = med(sig)
            row = dict(session=self.a.session, point_id=pt["id"], attempt=attempt, timestamp=ts,
                       x_m=pt["x"], y_m=pt["y"], radio_id=rid, band=band,
                       ap_id=ap["id"] if ap else "", on_floor="yes" if ap else "unmapped",
                       channel=freq_to_channel(freq), freq_mhz=freq,
                       width_mhz=med([r["width_mhz"] for r in rs]),
                       rssi_median_dbm=rssi, rssi_min_dbm=min(sig), rssi_max_dbm=max(sig),
                       n_readings=len(sig), ssid_copies=len({r["ssid"] for r in rs}),
                       scans_heard=len({r["scan_no"] for r in rs}),
                       noise_dbm=n_db, noise_source=src or "",
                       snr_db=round(rssi - n_db, 1) if (rssi is not None and n_db is not None) else None,
                       tpc_tx_power_dbm=med([r["tpc_tx_power_dbm"] for r in rs]),
                       associated="yes" if (rid == assoc_rid and band == "5") else "")
            if ap:
                h = math.hypot(pt["x"] - ap["x"], pt["y"] - ap["y"])
                row["dist_horiz_m"] = round(h, 2)
                row["dist_3d_m"] = round(math.sqrt(h * h + dh * dh), 2)
                row["walls"] = pt["walls"].get(ap["id"], "")
            if row["associated"]:
                row.update(link_rssi_median_dbm=med([s["signal_dbm"] for s in samples]),
                           tx_rate_median_mbps=med([s["tx_rate_mbps"] for s in samples]),
                           rx_rate_median_mbps=med([s["rx_rate_mbps"] for s in samples]),
                           tx_mcs_median=med([s["tx_mcs"] for s in samples]),
                           tx_nss_median=med([s["tx_nss"] for s in samples]),
                           link_samples=len(samples))
                if tput:
                    row.update(tput_down_mbps=tput["down_mbps"], tput_up_mbps=tput["up_mbps"],
                               ping_ms=tput["ping_ms"])
            row["notes"] = self.a.note_for_point or ""
            rows.append(row)
        self.out.append("point_summary.csv", SUMMARY_FIELDS, rows)
        return rows

    # ---- one full point -----------------------------------------------------
    def measure(self, pid):
        pt = self.points[pid]
        attempt = self.done.get(pid, 0) + 1
        if isinstance(self.radio, Simulator):
            self.radio.at(pt["x"], pt["y"])
        print(f"\n>> {pid}  ({pt['type'] or 'point'}: {pt['loc']})  x={pt['x']} m  y={pt['y']} m  attempt {attempt}")
        input("   Hold the laptop at about 1 m, same orientation as always. Press Enter to start... ")
        t0 = time.time()
        readings = self.do_scans(pid, attempt)
        samples = self.do_link(pid, attempt, self.a.link_seconds)
        noise, in_use = self.do_noise()
        tput = self.do_tput(pid, attempt)
        rows = self.summarise(pt, attempt, readings, samples, noise, tput)
        self.done[pid] = attempt
        self.out.log(f"{pid} attempt {attempt}: {len(rows)} radios, {len(samples)} link samples, "
                     f"{time.time() - t0:.0f} s")
        self.report(rows)

    def report(self, rows):
        five = [r for r in rows if r["band"] == "5"]
        five.sort(key=lambda r: -(r["rssi_median_dbm"] or -999))
        print("   strongest 5 GHz radios here:")
        for r in five[:4]:
            tag = r["ap_id"] or "unmapped"
            d = f"{r['dist_3d_m']} m" if r.get("dist_3d_m") is not None and r.get("dist_3d_m") != "" else "?"
            star = "  <- connected" if r["associated"] else ""
            print(f"     {r['radio_id']}  {tag:<9} ch {r['channel']:<4} {r['rssi_median_dbm']:>6} dBm  "
                  f"SNR {fmt(r['snr_db'], ' dB'):<8} dist {d}{star}")
        a = next((r for r in rows if r["associated"]), None)
        if a:
            print(f"   link: TX {fmt(a.get('tx_rate_median_mbps'))} Mbps, MCS {fmt(a.get('tx_mcs_median'))}, "
                  f"{fmt(a.get('tx_nss_median'))} streams, throughput down {fmt(a.get('tput_down_mbps'))} Mbps")
        print("   saved.")

    # ---- match an AP on the map to its radio ID -----------------------------
    def match_ap(self):
        ids = [ap["id"] for ap in self.aps]
        choice = input(f"   Which AP are you standing under? ({', '.join(ids)}): ").strip().upper()
        ap = next((a for a in self.aps if a["id"].upper() == choice), None)
        if not ap:
            print("   unknown AP id")
            return
        if isinstance(self.radio, Simulator):
            self.radio.at(ap["x"], ap["y"])
        readings = []
        for k in range(3):
            print(f"   scan {k + 1}/3 ...")
            readings += [b for b in parse_scan(self.radio.scan()) if b["freq"] > 5000]
        best = {}
        for b in readings:
            if b["ssid"] in CAMPUS_SSIDS:
                best.setdefault(radio_id(b["bssid"]), []).append((b["signal"], b["freq"]))
        ranked = sorted(((med([s for s, _ in v]), rid, v[0][1]) for rid, v in best.items()), reverse=True)
        print("   strongest 5 GHz radios:")
        for s, rid, f in ranked[:5]:
            print(f"     {rid}  ch {freq_to_channel(f):<4} {s} dBm")
        if not ranked:
            return
        top = ranked[0]
        gap = top[0] - ranked[1][0] if len(ranked) > 1 else 99
        if gap < 6:
            print(f"   warning: only {gap:.0f} dB ahead of the next radio - stand closer and try again if unsure")
        ok = input(f"   Assign {top[1]} to {ap['id']}? [y/N] ").strip().lower()
        if ok == "y":
            for other in self.aps:
                if other["radio_id"] == top[1] and other is not ap:
                    other["radio_id"] = ""
                    other["row"]["radio_id_last3bytes"] = ""
            ap["radio_id"] = top[1]
            ap["row"]["radio_id_last3bytes"] = top[1]
            if "5ghz_channel" in ap["row"]:
                ap["row"]["5ghz_channel"] = freq_to_channel(top[2])
            self.save_aps()
            self.out.log(f"matched {ap['id']} -> {top[1]} ({top[0]} dBm)")
            print(f"   saved ({'simulation copy only' if self.a.simulate else self.a.aps})")

    # ---- interactive loop ---------------------------------------------------
    def preflight(self):
        print(f"=== Wi-Fi heat-map logger | session '{self.a.session}' | output {self.out.folder}")
        if self.a.simulate:
            print("    SIMULATION MODE - fake radio data, for testing only")
        else:
            if os.geteuid() != 0:
                print("!!  Not running as root: scans will fail. Re-run with sudo.")
            if not shutil.which("iw"):
                sys.exit("!!  'iw' not found. Install it: sudo apt install iw")
        link = parse_link(self.radio.link())
        if not link:
            print("!!  Not connected to Wi-Fi. Connect to CU Secure first (link stats need a connection).")
        else:
            b = band_of(link["freq"])
            ok = "OK" if b == "5" else "WARNING: not on 5 GHz - lock the band with nmcli (see notes)"
            print(f"    connected to {radio_id(link['bssid'])} at {link['freq']:.0f} MHz (ch {freq_to_channel(link['freq'])}): {ok}")
        noise, in_use = parse_survey(self.radio.survey())
        if noise:
            print(f"    noise floor available from survey dump ({len(noise)} channels)")
        elif self.a.assume_noise is not None:
            print(f"    noise floor NOT reported by this Wi-Fi card - using assumed {self.a.assume_noise} dBm (marked 'assumed')")
        else:
            print("    noise floor NOT reported by this Wi-Fi card - SNR will be blank (or pass --assume-noise -95)")
        mapped = sum(1 for ap in self.aps if ap["radio_id"])
        print(f"    APs matched to radio IDs: {mapped}/{len(self.aps)}  (type 'match' while standing under an AP)")
        if self.a.throughput == "speedtest" and not self.a.simulate and not (shutil.which("speedtest-cli") or shutil.which("speedtest")):
            print("!!  no speedtest tool found: pip install speedtest-cli  (or use --throughput none)")

    def next_point(self):
        for pid in self.points:
            if pid not in self.done:
                return pid
        return None

    def run(self):
        self.preflight()
        while True:
            nxt = self.next_point()
            print(f"\n[{len(self.done)}/{len(self.points)} points done]  next: {nxt or '(all done)'}")
            cmd = input("point id, Enter = next, 'match', 'list', 'note <text>', 'quit': ").strip()
            self.a.note_for_point = ""
            if cmd.lower() in ("q", "quit", "exit"):
                break
            if cmd.lower() == "list":
                left = [p for p in self.points if p not in self.done]
                print("   remaining:", " ".join(left) if left else "none")
                continue
            if cmd.lower() == "match":
                self.match_ap()
                continue
            if cmd.lower().startswith("note "):
                self.out.log("NOTE " + cmd[5:])
                print("   noted in session_log.txt")
                continue
            pid = (cmd or nxt or "").upper()
            if not pid:
                continue
            if pid not in self.points:
                print(f"   '{pid}' is not in the points file")
                continue
            if pid in self.done and pid != "R0":
                if input(f"   {pid} already measured {self.done[pid]}x - measure again? [y/N] ").strip().lower() != "y":
                    continue
            try:
                self.measure(pid)
            except KeyboardInterrupt:
                print("\n   interrupted - this point was not saved completely; measure it again")
                self.out.log(f"{pid} interrupted")
            except Exception as e:
                print(f"\n   error: {e}")
                self.out.log(f"{pid} error: {e}")
        print(f"\nBye. Data is in {self.out.folder}/ (point_summary.csv is the main table).")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description="Point-by-point Wi-Fi measurement logger")
    p.add_argument("--session", required=True, help="name for this walk, e.g. walk1 or validation")
    p.add_argument("--iface", default="wlp0s20f3", help="Wi-Fi interface (default wlp0s20f3)")
    p.add_argument("--points", default=os.path.join(here, "wifi_grid_points_floor2_v2.csv"))
    p.add_argument("--aps", default=os.path.join(here, "wifi_access_points_floor2.csv"))
    p.add_argument("--data-dir", default=os.path.join(here, "data"))
    p.add_argument("--ap-height", type=float, default=2.7, help="AP mounting height in m (measure the ceiling!)")
    p.add_argument("--laptop-height", type=float, default=1.0, help="laptop height in m")
    p.add_argument("--link-seconds", type=int, default=30)
    p.add_argument("--throughput", choices=["speedtest", "iperf3", "none"], default="speedtest")
    p.add_argument("--iperf-server", default="", help="host for --throughput iperf3")
    p.add_argument("--assume-noise", type=float, default=None,
                   help="noise floor to use if the card doesn't report one, e.g. -95")
    p.add_argument("--simulate", action="store_true", help="fake radio data for testing without hardware")
    args = p.parse_args()
    args.note_for_point = ""
    if args.throughput == "iperf3" and not args.iperf_server:
        p.error("--throughput iperf3 needs --iperf-server")
    Logger(args).run()


if __name__ == "__main__":
    main()
