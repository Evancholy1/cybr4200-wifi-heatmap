#!/usr/bin/env python3
"""
wall_loss.py - estimate the extra loss when the path between a point and an AP
crosses a wall (1135 Broadway floor 2, 5 GHz).

Each measured point and each AP belongs to a space (room or open area). Spaces
with no wall between them share a "zone" (spaces_zones.csv). A point-AP pair is
  LOS  (line of sight)   if the point and the AP are in the same zone
  NLOS (through a wall)  otherwise

Model (shared n for the building, per-AP offset, one wall penalty L):
    RSSI = A_ap - 10 n log10(d) - L * NLOS

Pairs from APs whose readings are all NLOS (APs in closed offices with no
measured point inside) only inform their own offset, so L is effectively
estimated from APs that have readings on both sides of a wall.

Usage:
    python3 wall_loss.py                          # files next to this script
    python3 wall_loss.py --merge "Room 200A" "Room 200"   # e.g. partition open
Needs: numpy, matplotlib. Imports load/ap_key/t_crit from fit_pathloss.py.
"""

import argparse
import csv
import math
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D

from fit_pathloss import load, ap_key, t_crit

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def read_zones(path, merge):
    pt_zone, ap_zone = {}, {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            z = r["zone"].strip()
            if merge and r["space"] in merge:
                z = "MERGED: " + " + ".join(merge)
            for p in r["measured_points_in_space"].split():
                pt_zone[p] = z
            for a in r["aps_in_space"].split():
                ap_zone[a] = z
    return pt_zone, ap_zone


def design(ap_idx, x, nlos, n_aps, wall=True):
    X = np.zeros((len(x), n_aps + 1 + int(wall)))
    X[np.arange(len(x)), ap_idx] = 1.0
    X[:, n_aps] = -10 * x                       # coefficient = n
    if wall:
        X[:, n_aps + 1] = -nlos                 # coefficient = L (dB)
    return X


def fit(X, y):
    present = np.abs(X).sum(axis=0) > 0
    coef = np.zeros(X.shape[1])
    c, *_ = np.linalg.lstsq(X[:, present], y, rcond=None)
    coef[present] = c
    return coef, present


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=os.path.join(here, "point_summary_final.csv"))
    p.add_argument("--zones", default=os.path.join(here, "spaces_zones.csv"))
    p.add_argument("--out", default=os.path.join(here, "results"))
    p.add_argument("--merge", nargs="*", default=None,
                   help="space names to treat as one zone (sensitivity check)")
    p.add_argument("--tag", default="", help="suffix for output file names")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = load(args.csv)
    pt_zone, ap_zone = read_zones(args.zones, args.merge)
    missing = sorted({r["pt"] for r in rows if r["pt"] not in pt_zone} |
                     {r["ap"] for r in rows if r["ap"] not in ap_zone})
    if missing:
        raise SystemExit(f"no zone for: {missing} - add them to {args.zones}")

    aps = sorted({r["ap"] for r in rows}, key=ap_key)
    n_aps = len(aps)
    ap_idx = np.array([aps.index(r["ap"]) for r in rows])
    x = np.log10([r["d"] for r in rows])
    y = np.array([r["rssi"] for r in rows])
    nlos = np.array([0.0 if pt_zone[r["pt"]] == ap_zone[r["ap"]] else 1.0 for r in rows])
    visit = np.array([f'{r["pt"]}#{r["att"]}' for r in rows])

    out = {}
    for name, wall in [("no wall term", False), ("with wall term", True)]:
        X = design(ap_idx, x, nlos, n_aps, wall)
        coef, present = fit(X, y)
        res = y - X @ coef
        dof = len(y) - present.sum()
        sigma = math.sqrt(np.sum(res ** 2) / dof)
        Xp = X[:, present]
        cov = sigma ** 2 * np.linalg.inv(Xp.T @ Xp)
        idx = {j: k for k, j in enumerate(np.where(present)[0])}
        n_ci = t_crit(dof) * math.sqrt(cov[idx[n_aps], idx[n_aps]])
        L = L_ci = None
        if wall:
            L, L_ci = coef[n_aps + 1], t_crit(dof) * math.sqrt(cov[idx[n_aps + 1], idx[n_aps + 1]])
        cv = np.empty_like(y)
        for v in np.unique(visit):
            h = visit == v
            c, _ = fit(X[~h], y[~h])
            cv[h] = y[h] - X[h] @ c
        out[name] = dict(n=coef[n_aps], n_ci=n_ci, L=L, L_ci=L_ci, sigma=sigma,
                         rmse=math.sqrt(np.mean(res ** 2)), cv=math.sqrt(np.mean(cv ** 2)),
                         coef=coef, res=res)

    # per-AP counts and a per-AP wall penalty where both sides have >= 4 readings
    per_ap = []
    n_shared = out["with wall term"]["n"]
    for k, a in enumerate(aps):
        m = ap_idx == k
        n_l, n_n = int((m & (nlos == 0)).sum()), int((m & (nlos == 1)).sum())
        Lk = ""
        if n_l >= 4 and n_n >= 4:
            yy = y[m] + 10 * n_shared * x[m]          # remove distance trend (shared n)
            Lk = f"{yy[nlos[m] == 0].mean() - yy[nlos[m] == 1].mean():.1f}"
        per_ap.append([a, ap_zone[a], n_l, n_n, Lk])

    tag = ("_" + args.tag) if args.tag else ""
    t5 = os.path.join(args.out, f"table5_wall_loss{tag}.csv")
    with open(t5, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "n", "n 95% CI (+/-)", "wall loss L (dB)", "L 95% CI (+/-)",
                    "sigma (dB)", "RMSE (dB)", "CV RMSE (dB)"])
        for name, r in out.items():
            w.writerow([f"Shared n, {name}", f'{r["n"]:.2f}', f'{r["n_ci"]:.2f}',
                        "" if r["L"] is None else f'{r["L"]:.1f}',
                        "" if r["L_ci"] is None else f'{r["L_ci"]:.1f}',
                        f'{r["sigma"]:.2f}', f'{r["rmse"]:.2f}', f'{r["cv"]:.2f}'])
        w.writerow([])
        w.writerow(["AP", "zone", "LOS readings", "through-wall readings",
                    "per-AP wall loss (dB, shared n; needs >= 4 each side)"])
        w.writerows(per_ap)
    print(f"{len(y)} readings: {int((nlos == 0).sum())} LOS, {int(nlos.sum())} through a wall")
    for name, r in out.items():
        Ls = "" if r["L"] is None else f'  L = {r["L"]:.1f} +/- {r["L_ci"]:.1f} dB'
        print(f'  {name:15s} n = {r["n"]:.2f} +/- {r["n_ci"]:.2f}{Ls}  sigma {r["sigma"]:.2f}'
              f'  RMSE {r["rmse"]:.2f}  CV {r["cv"]:.2f}')
    for row in per_ap:
        print("   ", row)
    print("wrote", t5)

    # ---- figure: distance-corrected signal, LOS vs through-wall -------------
    r = out["with wall term"]
    A = r["coef"][:n_aps]
    rel = y - A[ap_idx]                       # signal relative to the AP's 1 m LOS level
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for flag, col, mk in [(0, BLUE, "o"), (1, ORANGE, "s")]:
        m = nlos == flag
        ax.scatter(10 ** x[m], rel[m], s=20, color=col, marker=mk, edgecolor="white",
                   linewidth=0.5, alpha=0.9, zorder=3)
    xx = np.log10(np.geomspace(1.3, 44, 50))
    ax.plot(10 ** xx, -10 * r["n"] * xx, color=BLUE, lw=2, zorder=4)
    ax.plot(10 ** xx, -10 * r["n"] * xx - r["L"], color=ORANGE, lw=2, zorder=4)
    ax.annotate("", xy=(44, -10 * r["n"] * math.log10(44) - r["L"]),
                xytext=(44, -10 * r["n"] * math.log10(44)),
                arrowprops=dict(arrowstyle="<->", color=TEXT, lw=1))
    ax.text(46, -10 * r["n"] * math.log10(44) - r["L"] / 2,
            f'L = {r["L"]:.1f} dB', va="center", fontsize=9, color=TEXT, zorder=6,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([2, 5, 10, 20, 40]))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(["2", "5", "10", "20", "40"]))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlim(1.3, 60)
    ax.set_xlabel("3D distance to AP (m, log scale)")
    ax.set_ylabel("RSSI relative to AP's fitted 1 m level (dB)")
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    nl, nn = int((nlos == 0).sum()), int(nlos.sum())
    ax.legend(handles=[
        Line2D([], [], ls="-", marker="o", color=BLUE, mec="white", ms=6, lw=2,
               label=f"Same room or open area ({nl} readings)"),
        Line2D([], [], ls="-", marker="s", color=ORANGE, mec="white", ms=6, lw=2,
               label=f"Through at least one wall ({nn} readings)")],
        loc="lower left", frameon=False, fontsize=9)
    ax.set_title(f'Shared n = {r["n"]:.2f}, wall loss L = {r["L"]:.1f} ± {r["L_ci"]:.1f} dB',
                 loc="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    f = os.path.join(args.out, f"figure_wall_loss{tag}.png")
    fig.savefig(f, dpi=200, facecolor="white")
    print("wrote", f)


if __name__ == "__main__":
    main()
