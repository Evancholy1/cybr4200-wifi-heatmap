#!/usr/bin/env python3
"""
Figure 8: download throughput vs SNR, with Shannon limits for a 20 MHz channel.
Figure 9: MCS index vs link RSSI.

Uses only rows where associated == "yes" (one per point).

Usage:
    python plot_fig8_fig9.py point_summary_final.csv
    python plot_fig8_fig9.py point_summary_final.csv --outdir figs
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BANDWIDTH_HZ = 20e6          # all scans/links in the dataset are 20 MHz wide
SNR_PLOT_RANGE_DB = (20, 52) # x-range of Figure 8 (data sits roughly in 30-50 dB)
STREAM_STYLE = {             # one marker/colour per spatial-stream count
    1: dict(marker="o", color="#d95f02", label="1 spatial stream"),
    2: dict(marker="s", color="#1b9e77", label="2 spatial streams"),
}


# ---------------------------------------------------------------- Shannon ---
def shannon_1ss_mbps(snr_db):
    """C = B log2(1 + SNR), one stream."""
    snr = 10 ** (np.asarray(snr_db, dtype=float) / 10)
    return BANDWIDTH_HZ * np.log2(1 + snr) / 1e6


def shannon_2x2_mbps(snr_db):
    """C ~ 2 B log2(1 + SNR/2): two streams, transmit power split between them."""
    snr = 10 ** (np.asarray(snr_db, dtype=float) / 10)
    return 2 * BANDWIDTH_HZ * np.log2(1 + snr / 2) / 1e6


# ------------------------------------------------------------------- data ---
def load_associated(path):
    df = pd.read_csv(path)
    assoc = df[df["associated"].astype(str).str.strip().str.lower() == "yes"].copy()

    # Expect one associated row per point; keep the first if there are repeats.
    key = [c for c in ("session", "point_id", "attempt") if c in assoc.columns]
    dups = assoc.duplicated(key, keep=False)
    if dups.any():
        print(f"WARNING: {dups.sum()} rows share a (session, point, attempt); keeping first of each.")
        assoc = assoc.drop_duplicates(key, keep="first")

    print(f"{len(assoc)} associated points loaded from {path}")
    return assoc


def label_points(ax, d, x, y):
    for _, r in d.iterrows():
        ax.annotate(r["point_id"], (r[x], r[y]), xytext=(4, 4),
                    textcoords="offset points", fontsize=7, color="0.35")


# --------------------------------------------------------------- figure 8 ---
def figure8(assoc, outdir):
    d = assoc.dropna(subset=["snr_db", "tput_down_mbps"])
    snr_grid = np.linspace(*SNR_PLOT_RANGE_DB, 300)

    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.plot(snr_grid, shannon_2x2_mbps(snr_grid), color="0.15", lw=2,
            label=r"Shannon, 2×2: $2B\log_2(1+\mathrm{SNR}/2)$")
    ax.plot(snr_grid, shannon_1ss_mbps(snr_grid), color="0.5", lw=2, ls="--",
            label=r"Shannon, per stream: $B\log_2(1+\mathrm{SNR})$")

    # Highest PHY rate actually negotiated in the data (e.g. 173.3 Mbps = 20 MHz, 2SS, MCS 8)
    rate_cols = [c for c in ("tx_rate_median_mbps", "rx_rate_median_mbps") if c in assoc]
    if rate_cols:
        top_rate = assoc[rate_cols].max().max()
        ax.axhline(top_rate, color="tab:red", ls=":", lw=1.5,
                   label=f"Highest link rate seen ({top_rate:.1f} Mbps)")

    for nss, style in STREAM_STYLE.items():
        g = d[d["tx_nss_median"] == nss]
        if len(g):
            ax.scatter(g["snr_db"], g["tput_down_mbps"], s=55, edgecolor="k",
                       linewidth=0.6, zorder=3, **style)
    label_points(ax, d, "snr_db", "tput_down_mbps")

    ax.set_xlim(*SNR_PLOT_RANGE_DB)
    ax.set_ylim(0, shannon_2x2_mbps(SNR_PLOT_RANGE_DB[1]) * 1.03)
    ax.set_xlabel("SNR (dB)   [RSSI − fixed −100 dBm noise]")
    ax.set_ylabel("Download throughput (Mbps)")
    ax.set_title("Figure 8. Download throughput vs SNR (20 MHz channel)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    path = Path(outdir) / "figure8_throughput_vs_snr.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)

    # Numbers for the write-up
    t = d[["point_id", "snr_db", "tput_down_mbps"]].copy()
    t["shannon_1ss"] = shannon_1ss_mbps(t["snr_db"])
    t["shannon_2x2"] = shannon_2x2_mbps(t["snr_db"])
    t["pct_of_2x2"] = 100 * t["tput_down_mbps"] / t["shannon_2x2"]
    print("\nFigure 8 summary")
    print(t.sort_values("snr_db").round(1).to_string(index=False))
    print(f"\nThroughput range: {t.tput_down_mbps.min():.1f} to {t.tput_down_mbps.max():.1f} Mbps")
    print(f"Share of 2x2 Shannon limit: {t.pct_of_2x2.min():.0f}% to {t.pct_of_2x2.max():.0f}% "
          f"(median {t.pct_of_2x2.median():.0f}%)")
    print(f"Spearman(SNR, throughput) = "
          f"{d['snr_db'].corr(d['tput_down_mbps'], method='spearman'):.2f}")
    return path


# --------------------------------------------------------------- figure 9 ---
def figure9(assoc, outdir):
    d = assoc.dropna(subset=["link_rssi_median_dbm", "tx_mcs_median"])
    rng = np.random.default_rng(0)  # fixed seed -> reproducible jitter

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for nss, style in STREAM_STYLE.items():
        g = d[d["tx_nss_median"] == nss]
        if len(g):
            jitter = rng.uniform(-0.12, 0.12, len(g))  # separates identical (RSSI, MCS) pairs
            ax.scatter(g["link_rssi_median_dbm"], g["tx_mcs_median"] + jitter, s=60,
                       edgecolor="k", linewidth=0.6, alpha=0.9, zorder=3, **style)

    ax.set_yticks(range(0, 10))
    ax.set_ylim(-0.5, 9.5)
    ax.set_xlabel("Link RSSI, median (dBm)")
    ax.set_ylabel("Median TX MCS index")
    ax.set_title("Figure 9. MCS vs link RSSI")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="center left")
    ax.text(0.99, 0.02, "small vertical jitter added so overlapping points stay visible",
            transform=ax.transAxes, ha="right", fontsize=7, color="0.4")
    fig.tight_layout()
    path = Path(outdir) / "figure9_mcs_vs_rssi.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)

    print("\nFigure 9 summary")
    print(d.groupby(["tx_mcs_median", "tx_nss_median"])["link_rssi_median_dbm"]
            .agg(["count", "min", "max"]).to_string())
    print(f"Spearman(link RSSI, MCS) = "
          f"{d['link_rssi_median_dbm'].corr(d['tx_mcs_median'], method='spearman'):.2f}")
    return path


# ------------------------------------------------------------------- main ---
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="point_summary_final.csv")
    ap.add_argument("--outdir", default=".")
    args = ap.parse_args()

    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    assoc = load_associated(args.csv)
    print("Saved", figure8(assoc, args.outdir))
    print("Saved", figure9(assoc, args.outdir))