#!/usr/bin/env python3
"""
compare_models.py - compare path loss models against the 5 GHz measurements
(1135 Broadway, floor 2). Produces Table 4 and Figure 6 for the report.

Every model has the form  RSSI(d) = A_ap - S * log10(d)  with d in meters:
  free space       S = 20 dB/decade (n = 2), fixed
  ITU-R P.1238     S = 31 dB/decade, fixed (office, 5.2 GHz, same floor)
  shared n         S fitted once for the whole building
  per-AP n         S fitted separately for each AP (as in Table 3)

A_ap is a per-AP offset fitted by least squares for every model, because
the APs' transmit power, antenna gain and the laptop's calibration are unknown.
So the comparison is about the SLOPE (how fast signal falls with distance),
not the absolute level.

Because the fitted models have more parameters, RMSE on the same data always
favors them. We therefore also report leave-one-point-out cross-validated
RMSE: each measurement point (all its AP readings) is held out in turn, the
model is refitted without it, and the error on the held-out readings counts.

Usage:
    python3 compare_models.py                     # reads point_summary_final.csv next to this file
    python3 compare_models.py --csv path/to/point_summary_final.csv --out results/
Needs: numpy, matplotlib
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

from fit_pathloss import load, ap_key

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

MODELS = [  # key, label, fixed slope (dB/decade) or None if fitted, params note
    ("fs", "Free space (n = 2)", 20.0),
    ("itu", "ITU-R P.1238 office (N = 31)", 31.0),
    ("shared", "Log-distance, shared n", None),
    ("perap", "Log-distance, per-AP n", None),
]


def fit(model, ap_idx, x, y, n_aps):
    """Return (offsets per AP index, slope per AP index) fitted on the given readings."""
    if model in ("fs", "itu"):
        S = 20.0 if model == "fs" else 31.0
        A = np.full(n_aps, np.nan)
        for k in range(n_aps):
            m = ap_idx == k
            if m.any():
                A[k] = np.mean(y[m] + S * x[m])        # least-squares offset for a fixed slope
        return A, np.full(n_aps, S)
    if model == "shared":
        X = np.zeros((len(y), n_aps + 1))
        X[np.arange(len(y)), ap_idx] = 1.0
        X[:, -1] = -x
        present = X[:, :n_aps].any(axis=0)
        cols = np.r_[np.where(present)[0], n_aps]
        coef, *_ = np.linalg.lstsq(X[:, cols], y, rcond=None)
        A = np.full(n_aps, np.nan)
        A[cols[:-1]] = coef[:-1]
        return A, np.full(n_aps, coef[-1])
    # per-AP: independent slope and offset
    A, S = np.full(n_aps, np.nan), np.full(n_aps, np.nan)
    for k in range(n_aps):
        m = ap_idx == k
        if m.sum() >= 3:
            B = np.vstack([np.ones(m.sum()), -x[m]]).T
            (a, s), *_ = np.linalg.lstsq(B, y[m], rcond=None)
            A[k], S[k] = a, s
    return A, S


def predict(A, S, ap_idx, x):
    return A[ap_idx] - S[ap_idx] * x


def n_params(model, n_aps):
    return {"fs": n_aps, "itu": n_aps, "shared": n_aps + 1, "perap": 2 * n_aps}[model]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=os.path.join(here, "point_summary_final.csv"))
    p.add_argument("--out", default=os.path.join(here, "results"))
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = load(args.csv)
    aps = sorted({r["ap"] for r in rows}, key=ap_key)
    ap_idx = np.array([aps.index(r["ap"]) for r in rows])
    x = np.log10([r["d"] for r in rows])
    y = np.array([r["rssi"] for r in rows])
    pt = np.array([f'{r["pt"]}#{r["att"]}' for r in rows])
    n_aps = len(aps)
    print(f"{len(rows)} readings, {n_aps} APs, {len(set(pt))} point visits")

    results = {}
    for key, label, _ in MODELS:
        A, S = fit(key, ap_idx, x, y, n_aps)
        res = y - predict(A, S, ap_idx, x)
        # leave-one-point-out cross-validation
        cv_res = np.empty_like(y)
        for v in np.unique(pt):
            hold = pt == v
            Ah, Sh = fit(key, ap_idx[~hold], x[~hold], y[~hold], n_aps)
            cv_res[hold] = y[hold] - predict(Ah, Sh, ap_idx[hold], x[hold])
        per_ap = {a: math.sqrt(np.mean(res[ap_idx == k] ** 2)) for k, a in enumerate(aps)}
        results[key] = dict(label=label, A=A, S=S, rmse=math.sqrt(np.mean(res ** 2)),
                            cv=math.sqrt(np.mean(cv_res ** 2)), mae=float(np.mean(np.abs(res))),
                            per_ap=per_ap, k=n_params(key, n_aps),
                            slope=(S[0] if key != "perap" else None))

    # ---- Table 4 ----------------------------------------------------------
    order = sorted(results, key=lambda k: results[k]["cv"])
    t4 = os.path.join(args.out, "table4_model_comparison.csv")
    with open(t4, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rank (by CV RMSE)", "model", "slope (dB/decade)", "n", "fitted parameters",
                    "RMSE (dB)", "CV RMSE (dB)", "mean abs error (dB)"])
        for i, k in enumerate(order, 1):
            r = results[k]
            slope = (f'{r["slope"]:.1f}' if r["slope"] is not None
                     else f'per AP ({np.nanmin(r["S"]):.1f}-{np.nanmax(r["S"]):.1f})')
            n = f'{r["slope"] / 10:.2f}' if r["slope"] is not None else "per AP"
            w.writerow([i, r["label"], slope, n, r["k"], f'{r["rmse"]:.2f}', f'{r["cv"]:.2f}',
                        f'{r["mae"]:.2f}'])
    t4b = os.path.join(args.out, "table4b_rmse_per_ap.csv")
    with open(t4b, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["AP", "points"] + [results[k]["label"] for k, _, _ in MODELS])
        for kk, a in enumerate(aps):
            w.writerow([a, int((ap_idx == kk).sum())] +
                       [f'{results[k]["per_ap"][a]:.2f}' for k, _, _ in MODELS])
    print("wrote", t4, "and", t4b)
    for k in order:
        r = results[k]
        print(f'  {r["label"]:32s} RMSE {r["rmse"]:.2f}  CV {r["cv"]:.2f}  k={r["k"]}')

    # ---- Figure 6 ---------------------------------------------------------
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, axes = plt.subplots(2, 5, figsize=(13, 6.6), sharex=True, sharey=True)
    xx = np.log10(np.geomspace(1.3, 40, 60))
    lines = [("fs", AQUA, (0, (5, 2.5))), ("itu", YELLOW, (0, (1.5, 1.5))), ("perap", ORANGE, "-")]
    for k, (ax, a) in enumerate(zip(axes.flat, aps)):
        m = ap_idx == k
        ax.scatter(10 ** x[m], y[m], s=22, color=BLUE, edgecolor="white", linewidth=0.6, zorder=3)
        for key, col, ls in lines:
            r = results[key]
            ax.plot(10 ** xx, r["A"][k] - r["S"][k] * xx, color=col, lw=2, ls=ls, zorder=4)
        star = "*" if a in ("AP8", "AP9") else ""
        ax.set_title(a + star, loc="left", fontsize=11, fontweight="bold", color=TEXT)
        txt = "\n".join(f'{lab} {results[key]["per_ap"][a]:.1f} dB'
                        for key, lab in [("fs", "FS"), ("itu", "ITU"), ("perap", "Fit")])
        ax.text(0.97, 0.96, "RMSE\n" + txt, transform=ax.transAxes, ha="right", va="top",
                fontsize=8, color=TEXT, linespacing=1.3,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.85))
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([2, 5, 10, 20, 40]))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(["2", "5", "10", "20", "40"]))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlim(1.3, 45)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("3D distance to AP (m, log scale)")
    for ax in axes[:, 0]:
        ax.set_ylabel("RSSI (dBm)")
    handles = [Line2D([], [], ls="", marker="o", color=BLUE, mec="white", ms=6,
                      label="Measured (median per point)"),
               Line2D([], [], color=AQUA, lw=2, ls=(0, (5, 2.5)), label="Free space, 20 dB/decade"),
               Line2D([], [], color=YELLOW, lw=2, ls=(0, (1.5, 1.5)), label="ITU-R P.1238 office, 31 dB/decade"),
               Line2D([], [], color=ORANGE, lw=2, label="Fitted log-distance (per AP)")]
    fig.legend(handles=handles, loc="upper left", ncol=4, frameon=False, fontsize=9,
               bbox_to_anchor=(0.005, 0.955))
    fig.suptitle("Figure 6. Path loss models vs. measured 5 GHz signal, per AP (each line has its own fitted offset)",
                 x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.text(0.01, 0.006, "* AP8/AP9 radio assignment provisional. Boxes give each model's RMSE for that AP.",
             fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.025, 1, 0.905))
    f6 = os.path.join(args.out, "figure6_model_comparison.png")
    fig.savefig(f6, dpi=200, facecolor="white")
    print("wrote", f6)


if __name__ == "__main__":
    main()
