# Wi-Fi heat-map logger (1135 Broadway, floor 2)

## Setup (once, on the Linux laptop)

```bash
sudo apt install iw
pip install speedtest-cli          # or use --throughput none
nmcli connection modify "CU Secure" 802-11-wireless.band a   # lock to 5 GHz
nmcli connection up "CU Secure"
```

Keep these three files in the same folder:
`wifi_logger.py`, `wifi_grid_points_floor2_v2.csv`, `wifi_access_points_floor2.csv`

## Practice at home (no Wi-Fi needed)

```bash
python3 wifi_logger.py --session practice --simulate --link-seconds 5
```

## On site

```bash
sudo python3 wifi_logger.py --session walk1 --ap-height 2.7   # use your measured ceiling height
```

At the prompt:

| Type | What happens |
| --- | --- |
| Enter | measure the next point in walking order |
| `P17` | measure a specific point |
| `R0` | drift check under AP6 (do it first and last) |
| `match` | stand under an AP, it finds the strongest radio and saves its ID to the AP file |
| `list` | show points not yet measured |
| `note <text>` | add a note to the session log (door closed, crowd, etc.) |
| `quit` | stop; run the same command again later to resume |

Each point takes about 1.5 minutes: 3 scans, 30 s of link stats, the noise floor, one speed test.

## Output (`data/<session>/`)

- `point_summary.csv`: the main analysis table, one row per point x radio
  (median RSSI, SNR, channel, 3D distance to its AP, link rate, MCS, streams, throughput)
- `raw_scans.csv`: every individual BSSID reading
- `link_samples.csv`: every 1-second link sample
- `throughput.csv`: every speed test
- `session_log.txt`: timeline and notes

Use a new `--session` name for the validation re-measurements on a different day (e.g. `validation`).
