#!/usr/bin/env python3
"""
fit_pathloss.py - log-distance path loss fits for the 1135 Broadway Wi-Fi project.

    Pr(d) = P0 - 10 n log10(d / d0) - X_sigma,   d0 = 1 m

Steps (matching the report's "Path loss fits" to-do):
  1. keep 5 GHz, on-floor rows of point_summary_final.csv (they have ap_id and dist_3d_m)
  2. per AP: least-squares fit of rssi_median_dbm vs log10(dist_3d_m)
     -> n = -slope/10, P0 = intercept (RSSI at 1 m), sigma, RMSE, R^2, 95% CI on n
  3. pooled fit: one shared n for the building, a separate P0 per AP
  4. Table 3 (CSV) and Figure 5 (PNG small multiples)

Usage:
    python3 fit_pathloss.py                      # reads point_summary_final.csv next to this file
    python3 fit_pathloss.py --csv path/to/point_summary_final.csv --out results/
Needs: numpy, matplotlib  (pip install numpy matplotlib)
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

BLUE, ORANGE = "#257de0", "#f47230"          # data points, fitted line
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
T975 = {}                                     # small t-table for 95% CIs (df -> t)
for df, t in [(10, 2.228), (15, 2.131), (20, 2.086), (25, 2.060), (30, 2.042), (40, 2.021),
              (60, 2.000), (120, 1.980), (100000, 1.960)]:
    T975[df] = t


def t_crit(df):
    for k in sorted(T975):
        if df <= k:
            return T975[k]
    return 1.96


def load(path):
    rows = []
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r["band"] == "5" and r["on_floor"] == "yes" and r["ap_id"] and r["dist_3d_m"]:
                rows.append(dict(ap=r["ap_id"], pt=r["point_id"], att=r["attempt"],
                                 d=float(r["dist_3d_m"]), rssi=float(r["rssi_median_dbm"])))
    return rows


def ap_key(a):
    return int(a[2:])


def fit_one(d, rssi):
    x = np.log10(d)
    A = np.vstack([np.ones_like(x), x]).T
    coef, *_ = np.linalg.lstsq(A, rssi, rcond=None)
    p0, slope = coef
    res = rssi - A @ coef
    n_pts = len(x)
    dof = n_pts - 2
    sigma = math.sqrt(np.sum(res ** 2) / dof)               # shadowing std (unbiased)
    rmse = math.sqrt(np.mean(res ** 2))
    r2 = 1 - np.sum(res ** 2) / np.sum((rssi - rssi.mean()) ** 2)
    se_slope = sigma / math.sqrt(np.sum((x - x.mean()) ** 2))
    n = -slope / 10
    ci = t_crit(dof) * se_slope / 10
    return dict(n=n, n_ci=ci, P0=p0, sigma=sigma, rmse=rmse, r2=r2, pts=n_pts,
                dmin=float(d.min()), dmax=float(d.max()), slope=slope)


def fit_pooled(rows, aps):
    """Shared slope, one intercept (P0) per AP."""
    x = np.log10([r["d"] for r in rows])
    y = np.array([r["rssi"] for r in rows])
    X = np.zeros((len(rows), len(aps) + 1))
    for i, r in enumerate(rows):
        X[i, aps.index(r["ap"])] = 1.0
    X[:, -1] = x
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ coef
    dof = len(y) - X.shape[1]
    sigma = math.sqrt(np.sum(res ** 2) / dof)
    rmse = math.sqrt(np.mean(res ** 2))
    cov = sigma ** 2 * np.linalg.inv(X.T @ X)
    slope = coef[-1]
    return dict(n=-slope / 10, n_ci=t_crit(dof) * math.sqrt(cov[-1, -1]) / 10, sigma=sigma,
                rmse=rmse, pts=len(y), P0={a: coef[i] for i, a in enumerate(aps)}, slope=slope)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(here, "point_summary_final.csv"))
    ap.add_argument("--out", default=os.path.join(here, "results"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows = load(args.csv)
    aps = sorted({r["ap"] for r in rows}, key=ap_key)
    fits = {}
    for a in aps:
        rs = [r for r in rows if r["ap"] == a]
        fits[a] = fit_one(np.array([r["d"] for r in rs]), np.array([r["rssi"] for r in rs]))
    pooled = fit_pooled(rows, aps)

    # ---- Table 3 -----------------------------------------------------------
    provisional = {"AP8", "AP9"}
    t3 = os.path.join(args.out, "table3_pathloss_fits.csv")
    with open(t3, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["AP", "points", "distance range (m)", "n", "n 95% CI (+/-)", "P0 at 1 m (dBm)",
                    "sigma (dB)", "RMSE (dB)", "R^2", "note"])
        for a in aps:
            f = fits[a]
            w.writerow([a, f["pts"], f"{f['dmin']:.1f}-{f['dmax']:.1f}", f"{f['n']:.2f}", f"{f['n_ci']:.2f}",
                        f"{f['P0']:.1f}", f"{f['sigma']:.1f}", f"{f['rmse']:.1f}", f"{f['r2']:.2f}",
                        "provisional AP-radio match" if a in provisional else ""])
        w.writerow(["Pooled (shared n)", pooled["pts"], "", f"{pooled['n']:.2f}", f"{pooled['n_ci']:.2f}",
                    "per AP", f"{pooled['sigma']:.1f}", f"{pooled['rmse']:.1f}", "", "one n, separate P0 per AP"])

    # ---- printout ----------------------------------------------------------
    print(f"{len(rows)} on-floor 5 GHz readings, {len(aps)} APs\n")
    print(f"{'AP':6}{'pts':>5}{'d range m':>12}{'n':>7}{'+/-':>6}{'P0 dBm':>9}{'sigma':>7}{'RMSE':>6}{'R2':>6}")
    for a in aps:
        f = fits[a]
        print(f"{a:6}{f['pts']:>5}{f['dmin']:>6.1f}-{f['dmax']:<5.1f}{f['n']:>7.2f}{f['n_ci']:>6.2f}"
              f"{f['P0']:>9.1f}{f['sigma']:>7.1f}{f['rmse']:>6.1f}{f['r2']:>6.2f}")
    print(f"\nPooled: n = {pooled['n']:.2f} +/- {pooled['n_ci']:.2f} (95% CI), sigma = {pooled['sigma']:.1f} dB, "
          f"RMSE = {pooled['rmse']:.1f} dB over {pooled['pts']} readings")
    print(f"Per-AP n: median {np.median([fits[a]['n'] for a in aps]):.2f}, "
          f"range {min(fits[a]['n'] for a in aps):.2f} to {max(fits[a]['n'] for a in aps):.2f}")

    # ---- Figure 5 ----------------------------------------------------------
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#bdbdbd",
                         "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2})
    ncol = 5
    nrow = math.ceil(len(aps) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 2.9 * nrow + 0.9), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    ymin = min(r["rssi"] for r in rows) - 3
    ymax = max(r["rssi"] for r in rows) + 3
    dgrid = np.logspace(np.log10(1.3), np.log10(45), 100)
    for ax, a in zip(axes, aps):
        rs = [r for r in rows if r["ap"] == a]
        f = fits[a]
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.scatter([r["d"] for r in rs], [r["rssi"] for r in rs], s=22, color=BLUE,
                   edgecolor="white", linewidth=0.8, zorder=3, label="Measured (median per point)")
        ax.plot(dgrid, f["P0"] + f["slope"] * np.log10(dgrid), color=ORANGE, linewidth=2, zorder=2,
                label="Log-distance fit")
        star = "*" if a in provisional else ""
        ax.set_title(f"{a}{star}", color=TEXT, fontsize=10, loc="left", fontweight="bold")
        ax.text(0.97, 0.95, f"n = {f['n']:.2f}\nσ = {f['sigma']:.1f} dB\n{f['pts']} pts",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=TEXT,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.85))
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([2, 5, 10, 20, 40]))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(["2", "5", "10", "20", "40"]))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlim(1.3, 45)
        ax.set_ylim(ymin, ymax)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axes[len(aps):]:
        ax.set_visible(False)
    for ax in axes[(nrow - 1) * ncol:]:
        ax.set_xlabel("3D distance to AP (m, log scale)")
    for i in range(nrow):
        axes[i * ncol].set_ylabel("RSSI (dBm)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.995, 0.995))
    fig.suptitle(f"Figure 5. Received signal vs. distance at 5 GHz, per AP "
                 f"(pooled n = {pooled['n']:.2f} ± {pooled['n_ci']:.2f})",
                 x=0.01, ha="left", fontsize=11.5, color=TEXT, y=0.995)
    fig.text(0.01, 0.005, "* AP8/AP9 radio assignment provisional. Each point is the median of 3 scans "
             "across the radio's network names.", fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.025, 1, 0.965))
    f5 = os.path.join(args.out, "figure5_pathloss_fits.png")
    fig.savefig(f5, dpi=200, facecolor="white")
    print(f"\nwrote {t3}\nwrote {f5}")


if __name__ == "__main__":
    main()
