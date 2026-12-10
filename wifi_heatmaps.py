#!/usr/bin/env python3
"""Generate 5 GHz Wi-Fi survey heat maps for 1135 Broadway, floor 2.

Usage: python wifi_heatmaps.py point_summary_final.csv floorplan.jpg --out heatmaps
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath
from matplotlib.colors import Normalize
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scipy.spatial import cKDTree
from scipy.ndimage import binary_dilation
from PIL import Image

# Calibration fitted using the supplied CSV coordinates and plan marker centers.
# Coordinates below use a 1100 x 1375 reference rendering; scale to image size.
REF_W, REF_H = 1100, 1375
SX, SY = 35.218756, 35.121396  # reference pixels / meter
OX, OY = 43.384491, 33.416304  # reference pixel origin
RADIUS_M = 5.0
GRID_M = 0.10
K_NEIGHBORS = 6
POWER = 2

# Manually traced approximate floor boundary, in reference pixels.
OUTLINE = np.array([
    (38, 29), (480, 29), (480, 288), (630, 288),
    (630, 565), (768, 565), (768, 829), (906, 829),
    (906, 1098), (1058, 1098), (1058, 1355),
    (126, 1355), (38, 1190), (38, 29)
])
# Stairwell / vertical shaft, elevator and northern stairwell:
# no interpolated coverage is displayed inside these areas.
HOLES = [
    [(542, 838), (751, 838), (751, 1025), (542, 1025)],
    [(410, 853), (474, 853), (474, 934), (410, 934)],
    [(92, 30), (262, 30), (262, 81), (92, 81)],
]
AP_PIXELS = {
    "AP1": (350, 271), "AP2": (98, 416), "AP3": (277, 533),
    "AP4": (454, 707), "AP5": (194, 881), "AP6": (466, 1061),
    "AP7": (598, 1134), "AP8": (771, 1137), "AP9": (924, 1146),
    "AP10": (201, 1293),
}
RSSI = "rssi_median_dbm"
SNR = "snr_db"
RX = "rx_rate_median_mbps"
TX = "tx_rate_median_mbps"
DOWN = "tput_down_mbps"
COORDS = ["x_m", "y_m"]


def pixel_to_m(p):
    p = np.asarray(p, dtype=float)
    return (p - [OX, OY]) / [SX, SY]


def load_data(csv_path, exclude_reference=False):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    for col in COORDS + ["band", RSSI, SNR, RX, TX, DOWN]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["point_id"] = df["point_id"].astype(str).str.strip().str.upper()
    df["ap_id"] = df["ap_id"].astype("string").str.strip().str.upper()
    if exclude_reference:
        df = df[df.point_id.ne("R0")]
    # All spatial positions, including points where a specific AP was not heard.
    positions = df.dropna(subset=COORDS).groupby("point_id")[COORDS].median()
    df = df.dropna(subset=COORDS)
    five = df[df.band.eq(5)].copy()
    floor = five[
        five.on_floor.astype(str).str.strip().str.lower().eq("yes")
        & five.ap_id.notna()
    ].copy()

    # One observation per point / AP / visit, then aggregate repeated visits.
    # Missing observations are never filled with zero or a guessed noise floor.
    visit = ["point_id"] + [c for c in ["session", "attempt", "timestamp"]
                            if c in floor.columns]
    per_visit = (floor.dropna(subset=[RSSI])
                 .groupby(visit + ["ap_id"], dropna=False)[[RSSI, SNR]]
                 .median().reset_index())
    per_ap = (per_visit.groupby(["point_id", "ap_id"])[[RSSI, SNR]]
              .median().reset_index().join(positions, on="point_id"))
    # Select strongest AP, preserving the corresponding SNR.
    best = (per_ap.sort_values(RSSI, ascending=False)
            .drop_duplicates("point_id").reset_index(drop=True))
    # Actual active link, even if client associated with an off-floor AP.
    associated = five[five.associated.astype(str).str.strip().str.lower().eq("yes")]
    active = (associated.groupby(visit, dropna=False)[[RX, TX, DOWN]]
              .median().reset_index().groupby("point_id")[[RX, TX, DOWN]]
              .median().join(positions).reset_index())
    return positions.reset_index(), per_ap, best, active


def make_grid():
    # Keep the original image orientation: y increases downward.
    xmin, ymin = pixel_to_m([0, 0])
    xmax, ymax = pixel_to_m([REF_W, REF_H])
    # Use pixel centers consistent with the imshow extent.
    nx = int(np.ceil((xmax-xmin)/GRID_M))
    ny = int(np.ceil((ymax-ymin)/GRID_M))
    x = xmin + (np.arange(nx)+0.5)*(xmax-xmin)/nx
    y = ymin + (np.arange(ny)+0.5)*(ymax-ymin)/ny
    X, Y = np.meshgrid(x, y)
    query = np.column_stack([X.ravel(), Y.ravel()])
    inside = MplPath(pixel_to_m(OUTLINE)).contains_points(query)
    for hole in HOLES:
        inside &= ~MplPath(pixel_to_m(hole)).contains_points(query)
    return query, inside.reshape(X.shape), [xmin, xmax, ymax, ymin]


def idw(table, column, query, inside):
    """IDW using at most six nearby samples; never extrapolate beyond 5 m."""
    t = (table.dropna(subset=COORDS + [column])
         .groupby(COORDS, as_index=False)[column].median())
    if t.empty:
        return np.full(inside.shape, np.nan)
    xy = t[COORDS].to_numpy()
    values = t[column].to_numpy()
    k = min(K_NEIGHBORS, len(t))
    d, indices = cKDTree(xy).query(query, k=k)
    if k == 1:
        d, indices = d[:, None], indices[:, None]
    valid = d <= RADIUS_M
    # Taper to zero at the support radius, to avoid jumps at the 5 m boundary.
    w = np.where(valid, (np.maximum(1-d/RADIUS_M, 0)
                         / np.maximum(d, 1e-10))**POWER, 0.0)
    total = w.sum(axis=1)
    z = np.divide((w*values[indices]).sum(axis=1), total,
                  out=np.full(len(query), np.nan), where=total > 0)
    exact = d[:, 0] < 1e-10
    z[exact] = values[indices[exact, 0]]
    z = z.reshape(inside.shape)
    z[~inside] = np.nan
    return z


def load_plan(path):
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=float)/255
    h, w = rgb.shape[:2]
    if not np.isclose(w/h, REF_W/REF_H, rtol=0.01):
        raise ValueError("Use the supplied uncropped floor-plan image.")
    gray = rgb @ np.array([0.299, 0.587, 0.114])
    # Suppress colored planning annotations (not necessarily measured points).
    colored = np.ptp(rgb, axis=2) > 0.12
    gray[binary_dilation(colored, iterations=2)] = 1.0
    # Remove the original legend; it is outside the floor boundary.
    gray[:int(270/REF_H*h), int(660/REF_W*w):] = 1.0
    return gray


def draw_map(ax, table, column, title, plan, query, inside, extent,
             cmap, norm, all_points=None, ap=None, label_points=False):
    z = idw(table, column, query, inside)
    ax.imshow(plan, cmap="gray", vmin=0, vmax=1, extent=extent,
              origin="upper", interpolation="bilinear")
    # Gray = inside survey footprint, but no nearby measurement for this metric.
    gray = np.zeros((*inside.shape, 4))
    gray[inside & ~np.isfinite(z)] = [0.64, 0.64, 0.64, 0.63]
    ax.imshow(gray, extent=extent, origin="upper", interpolation="nearest")
    ax.imshow(np.ma.masked_invalid(z), extent=extent, origin="upper",
              cmap=cmap, norm=norm, alpha=0.74, interpolation="nearest")
    t = table.dropna(subset=COORDS + [column])
    if all_points is not None:
        missing = all_points[~all_points.point_id.isin(t.point_id)]
        ax.scatter(missing.x_m, missing.y_m, marker="x", c="#555555",
                   s=8, linewidths=0.65, zorder=5)
    ax.scatter(t.x_m, t.y_m, s=11 if ap else 22, c="black",
               edgecolors="white", linewidths=0.5, zorder=6)
    if label_points:
        for row in t.itertuples():
            ax.annotate(row.point_id, (row.x_m, row.y_m),
                        xytext=(3, 3), textcoords="offset points",
                        fontsize=5.5, color="black", zorder=7)
    aps = {ap: AP_PIXELS[ap]} if ap else AP_PIXELS
    for name, px in aps.items():
        x, y = pixel_to_m(px)
        ax.scatter(x, y, marker="^", s=32 if ap else 45, facecolor="white",
                   edgecolor="#9d222b", linewidth=1.1, zorder=8)
        if not ap:
            ax.annotate(name, (x,y), xytext=(4, -4),
                        textcoords="offset points", fontsize=6, color="#8b1a24")
    ax.set_xlim(pixel_to_m([20, 0])[0], pixel_to_m([1075, 0])[0])
    ax.set_ylim(pixel_to_m([0, 1370])[1], pixel_to_m([0, 10])[1])
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax.axis("off")
    return z


def legend_handles(ap=False):
    handles = [
        Line2D([], [], marker="o", color="none", markerfacecolor="black",
               markeredgecolor="white", label="Observed sample"),
        Line2D([], [], marker="^", color="none", markerfacecolor="white",
               markeredgecolor="#9d222b", label="Access point"),
        Patch(facecolor="0.64", label="No nearby valid sample (>5 m)"),
    ]
    if ap:
        handles.append(Line2D([], [], marker="x", color="#555555",
                              linestyle="none", label="AP not detected"))
    return handles


def save_single(out, filename, title, table, column, unit, limits,
                cmap, plan, query, inside, extent, threshold=None):
    norm = Normalize(*limits)
    fig, ax = plt.subplots(figsize=(8, 9), layout="constrained")
    draw_map(ax, table, column, title, plan, query, inside, extent,
             cmap, norm, label_points=True)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap),
                      ax=ax, shrink=0.76, pad=0.025, label=unit)
    if threshold is not None:
        cb.ax.axhline(threshold, color="black", linewidth=1.3, linestyle="--")
        cb.ax.text(1.65, threshold, "−67 target", va="center", fontsize=8,
                   transform=cb.ax.get_yaxis_transform())
    fig.legend(handles=legend_handles(), loc="outside lower center",
               ncol=2, fontsize=8, frameon=False)
    fig.savefig(out/filename, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_aps(out, positions, per_ap, plan, query, inside, extent):
    cmap, norm = "RdYlGn", Normalize(-95, -45)
    fig, axes = plt.subplots(2, 5, figsize=(16, 9), layout="constrained")
    for i, ax in enumerate(axes.flat, start=1):
        ap = f"AP{i}"
        t = per_ap[per_ap.ap_id.eq(ap)]
        draw_map(ax, t, RSSI, f"{ap}  ·  n={len(t)}", plan, query, inside,
                 extent, cmap, norm, all_points=positions, ap=ap)
    fig.suptitle("Figure 3 — Individual 5 GHz AP coverage", fontsize=17,
                 fontweight="bold")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap),
                      ax=axes, shrink=0.75, label="RSSI (dBm)")
    cb.ax.axhline(-67, color="black", linestyle="--", linewidth=1.2)
    fig.legend(handles=legend_handles(ap=True), loc="outside lower center",
               ncol=4, fontsize=9, frameon=False)
    fig.savefig(out/"figure_3_per_ap_rssi.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv")
    p.add_argument("plan")
    p.add_argument("--out", type=Path, default=Path("heatmaps"))
    p.add_argument("--exclude-reference", action="store_true",
                   help="Exclude R0 from all spatial maps")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    positions, per_ap, best, active = load_data(args.csv, args.exclude_reference)
    if best.empty:
        raise ValueError("No valid on-floor 5 GHz RSSI measurements.")
    query, inside, extent = make_grid()
    plan = load_plan(args.plan)
    specs = [
        ("figure_2_best_ap_rssi.png", "Figure 2 — Best-AP RSSI",
         best, RSSI, "RSSI (dBm)", (-80, -45), "RdYlGn", -67),
        ("figure_4_download_throughput.png", "Figure 4 — Download throughput",
         active, DOWN, "Download throughput (Mbps)", (0, max(150, active[DOWN].max())), "viridis", None),
        ("figure_5_best_ap_snr.png", "Figure 5 — Best-AP SNR",
         best, SNR, "SNR (dB)", (0, max(50, best[SNR].max())), "viridis", None),
        ("figure_6_rx_phy_rate.png", "Figure 6 — Receive PHY link rate",
         active, RX, "Receive PHY rate (Mbps)", (0, max(200, active[RX].max())), "viridis", None),
        ("figure_7_tx_phy_rate.png", "Figure 7 — Transmit PHY link rate",
         active, TX, "Transmit PHY rate (Mbps)", (0, max(200, active[TX].max())), "viridis", None),
    ]
    for filename, title, table, col, unit, limits, cmap, threshold in specs:
        save_single(args.out, filename, title, table, col, unit, limits,
                    cmap, plan, query, inside, extent, threshold)
    save_aps(args.out, positions, per_ap, plan, query, inside, extent)
    summary = best.merge(active.drop(columns=COORDS), on="point_id", how="outer")
    summary.to_csv(args.out/"point_metrics.csv", index=False)
    per_ap.to_csv(args.out/"per_ap_metrics.csv", index=False)
    print(f"Survey points: {len(positions)}; best-AP RSSI points: {len(best)}")
    print(summary[[RSSI, SNR, DOWN, RX, TX]].describe().round(2).to_string())
    print(f"RSSI >= -67 dBm: {(best[RSSI] >= -67).sum()}/{len(best)}")
    print("\nWeakest best-AP points:")
    print(best.nsmallest(5, RSSI)[["point_id", "ap_id", RSSI, SNR]].to_string(index=False))
    print("\nLowest download throughput:")
    print(active.nsmallest(5, DOWN)[["point_id", DOWN, RX, TX]].to_string(index=False))


if __name__ == "__main__":
    main()