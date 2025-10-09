#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot device telemetry CSVs with voltage traces and event-based zoom windows.

For each CSV:
- Finds 'Success' → 'reset_reason == "None"' pairs within MATCH_WINDOW_MIN.
- Ensures only one plot per unique brownout (even if multiple preceding Successes).
- Skips brownouts where firmware at the time is older than threshold.
- Dynamically expands the window until at least MIN_VOLTAGE_POINTS voltage samples are found.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
from datetime import timedelta

# ========== CONFIG ==========
ROOT_DIR = "csvs/telemetry/survey/GeminiMatter/RadioBoostIssue"
OUTPUT_DIR = "csvs/telemetry/survey/GeminiMatter/RadioBoostIssue/plots/"

MATCH_WINDOW_MIN = 5      # Time (minutes) within which Success → Brownout counts as a pair
PLOT_WINDOW_MIN = 120     # Initial plot window width (minutes)
BROWNOUT_UNIQUE_MIN = 1   # Minutes apart to consider brownouts distinct
WINDOW_EXPAND_STEP = 30   # Minutes to expand per iteration if too few voltage samples
MAX_EXPAND_MIN = 480      # Maximum total expansion (minutes)
MIN_VOLTAGE_POINTS = 3    # Minimum number of voltage entries required in window
# ============================

# Firmware thresholds
FW_THRESHOLD_3 = (3, 3, 0)
FW_THRESHOLD_2 = (2, 3, 0)

os.makedirs(OUTPUT_DIR, exist_ok=True)

EVENT_COLORS = {
    "Success": "green",
    "Timeout": "orange",
    "Stall": "red",
    "brownout": "purple",
}


def parse_fw_version(version_str):
    """Convert a firmware version like '3.29.1' into a tuple (3,29,1)."""
    try:
        parts = version_str.strip().split(".")
        major, minor, patch = (int(p) for p in parts[:3])
        return (major, minor, patch)
    except Exception:
        return None


def is_fw_old(fw_tuple):
    """Return True if firmware is older than threshold."""
    if fw_tuple is None:
        return True
    major, minor, patch = fw_tuple
    if major == 3:
        return (major, minor, patch) < FW_THRESHOLD_3
    elif major == 2:
        return (major, minor, patch) < FW_THRESHOLD_2
    else:
        return False


def get_fw_at_time(df, t_event):
    """Find firmware version at or before the given timestamp."""
    fw_rows = df[df["timestamp"] <= t_event]
    if fw_rows.empty or "firmware_version" not in df.columns:
        return None
    fw_str = fw_rows["firmware_version"].dropna().iloc[-1]
    return parse_fw_version(str(fw_str))


def process_csv(filepath):
    try:
        df = pd.read_csv(filepath, keep_default_na=False, na_values=[""])
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        return

    if "timestamp" not in df.columns:
        print(f"Skipping {filepath}: missing 'timestamp'")
        return

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.sort_values("timestamp")

    serial = df.get("serial_number", pd.Series(dtype=str)).iloc[0] if "serial_number" in df.columns else "Unknown"
    product = df.get("product", pd.Series(dtype=str)).dropna().unique()
    product_str = product[0] if len(product) else "Unknown"

    if "operation_result" not in df.columns or "reset_reason" not in df.columns:
        print(f"Skipping {filepath}: missing event columns")
        return

    successes = df[df["operation_result"] == "Success"][["timestamp"]]
    brownouts = df[df["reset_reason"] == "None"][["timestamp"]]
    if successes.empty or brownouts.empty:
        return

    # Deduplicate brownouts
    brownouts = brownouts.sort_values("timestamp").reset_index(drop=True)
    unique_brownouts = []
    last_b_time = None
    for _, row in brownouts.iterrows():
        b_time = row["timestamp"]
        if last_b_time is None or (b_time - last_b_time) > timedelta(minutes=BROWNOUT_UNIQUE_MIN):
            unique_brownouts.append(b_time)
            last_b_time = b_time
    brownouts = pd.DataFrame(unique_brownouts, columns=["timestamp"])

    pairs = []
    for _, brow_row in brownouts.iterrows():
        b_time = brow_row["timestamp"]
        fw_tuple = get_fw_at_time(df, b_time)
        if is_fw_old(fw_tuple):
            continue

        prev_success = successes[
            (successes["timestamp"] <= b_time)
            & (successes["timestamp"] >= b_time - timedelta(minutes=MATCH_WINDOW_MIN))
        ]
        if not prev_success.empty:
            s_time = prev_success.iloc[-1]["timestamp"]
            pairs.append((s_time, b_time, fw_tuple))

    if not pairs:
        return

    # --- Plot ---
    for i, (s_time, b_time, fw_tuple) in enumerate(pairs, start=1):
        midpoint = s_time + (b_time - s_time) / 2
        half_window = timedelta(minutes=PLOT_WINDOW_MIN / 2)
        t_start = midpoint - half_window
        t_end = midpoint + half_window

        # Expand until we have at least MIN_VOLTAGE_POINTS voltage entries
        expand_attempts = 0
        while True:
            df_window = df[(df["timestamp"] >= t_start) & (df["timestamp"] <= t_end)]
            voltage_count = df_window["voltage"].notna().sum() if "voltage" in df_window.columns else 0
            if voltage_count >= MIN_VOLTAGE_POINTS or (expand_attempts * WINDOW_EXPAND_STEP) >= MAX_EXPAND_MIN:
                break
            expand_attempts += 1
            expand = timedelta(minutes=WINDOW_EXPAND_STEP)
            t_start -= expand / 2
            t_end += expand / 2

        if df_window.empty or voltage_count < MIN_VOLTAGE_POINTS:
            print(f"Skipping {filepath} brownout {i}: only {voltage_count} voltage points (required {MIN_VOLTAGE_POINTS})")
            continue

        fig, ax1 = plt.subplots(figsize=(10, 5))

        # Voltage
        df_valid = df_window[pd.notna(df_window["voltage"])]
        ax1.plot(df_valid["timestamp"], df_valid["voltage"], color="black", label="Voltage (mV)")
        ax1.set_ylabel("Voltage (mV)", color="black")
        ax1.tick_params(axis="y", labelcolor="black")
        ax1.grid(True, linestyle="--", alpha=0.4)

        # Events
        for event in ["Success", "Timeout", "Stall"]:
            subset = df_window[df_window["operation_result"] == event]
            linewidth = 2.0 if event == "Success" else 1.0
            for _, row in subset.iterrows():
                ax1.axvline(
                    x=row["timestamp"],
                    color=EVENT_COLORS[event],
                    linestyle="dashed",
                    linewidth=linewidth,
                    label=event,
                )

        # Brownouts
        brow_in_window = df_window[df_window["reset_reason"] == "None"]
        for _, row in brow_in_window.iterrows():
            ax1.axvline(
                x=row["timestamp"],
                color=EVENT_COLORS["brownout"],
                linestyle="dotted",
                linewidth=1.5,
                label="Brownout",
            )

        # Legend
        handles, labels = ax1.get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        ax1.legend(unique.values(), unique.keys(), loc="best")

        plt.title(f"{product_str} | FW {fw_tuple[0]}.{fw_tuple[1]}.{fw_tuple[2]} | SN {serial} | Brownout {i}")
        plt.xlabel("Timestamp")
        plt.xlim(t_start, t_end)
        plt.tight_layout()

        outname = f"{os.path.splitext(os.path.basename(filepath))[0]}_brownout{i}.png"
        outpath = os.path.join(OUTPUT_DIR, outname)
        plt.savefig(outpath, dpi=150)
        plt.close(fig)
        print(
            f"Saved plot: {outpath} (expanded {expand_attempts * WINDOW_EXPAND_STEP} min, {voltage_count} voltage pts)"
        )


def walk_and_process(root_dir):
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            if fname.lower().endswith(".csv"):
                fpath = os.path.join(dirpath, fname)
                process_csv(fpath)


if __name__ == "__main__":
    walk_and_process(ROOT_DIR)
