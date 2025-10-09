#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot device telemetry CSVs with voltage traces, operation/brownout annotations,
and battery level time series.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

# ========== CONFIG ==========
ROOT_DIR = "csvs/telemetry/survey/GeminiMatter/RadioBoostIssue"  # Folder containing CSVs
OUTPUT_DIR = "csvs/telemetry/survey/GeminiMatter/RadioBoostIssue/plots/"  # Folder for plots
# ============================

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Colors for annotations
EVENT_COLORS = {
    "Success": "green",
    "Timeout": "orange",
    "Stall": "red",
    "brownout": "purple",
}

LEVEL_VALUES = {"Green": 100, "Yellow": 50, "Red": 10}


def process_csv(filepath):
    try:
       df = pd.read_csv(filepath, keep_default_na=False, na_values=[""])
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        return

    if "timestamp" not in df.columns or "voltage" not in df.columns:
        print(f"Skipping {filepath}: missing required columns")
        return

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.sort_values("timestamp")

    # Extract metadata
    product = df["product"].dropna().unique()
    firmware = df["firmware_version"].dropna().unique()
    serial = df["serial_number"].iloc[0] if "serial_number" in df.columns else "Unknown"

    product_str = product[0] if len(product) else "Unknown"
    fw_str = firmware[0] if len(firmware) else "Unknown"

    fig, ax1 = plt.subplots(figsize=(10, 5))

    # ---- Voltage trace ----
    df_valid = df[pd.notna(df["voltage"])]
    ax1.plot(df_valid["timestamp"], df_valid["voltage"], linestyle="-", color="black", label="Voltage (mV)")
    ax1.set_xlabel("Timestamp")
    ax1.set_ylabel("Voltage (mV)", color="black")
    ax1.tick_params(axis="y", labelcolor="black")
    ax1.grid(True, linestyle="--", alpha=0.4)

    # ---- Battery level trace ----
    if "level" in df.columns:
        df_level = df[df["level"].isin(LEVEL_VALUES.keys())].copy()
        if not df_level.empty:
            df_level["level_value"] = df_level["level"].map(LEVEL_VALUES)
            ax2 = ax1.twinx()
            ax2.plot(
                df_level["timestamp"],
                df_level["level_value"],
                linestyle="-",
                color="blue",
                label="Battery Level",
            )
            ax2.set_ylabel("Battery Level", color="blue")
            ax2.tick_params(axis="y", labelcolor="blue")

    # ---- Operation events ----
    for event in ["Success", "Timeout", "Stall"]:
        if "operation_result" in df.columns:
            subset = df[df["operation_result"] == event]
            for _, row in subset.iterrows():
                ax1.axvline(
                    x=row["timestamp"],
                    color=EVENT_COLORS[event],
                    linestyle=":",
                    linewidth=1.5,
                    label=event,
                )

    # ---- Brownout events ----
    if "reset_reason" in df.columns:
        brownouts = df[df["reset_reason"].str.lower() == "none"]
        for _, row in brownouts.iterrows():
            ax1.axvline(
                x=row["timestamp"],
                color=EVENT_COLORS["brownout"],
                linestyle=":",
                linewidth=2.0,
                label="Brownout",
            )

    # ---- Legend (deduplicated) ----
    handles, labels = ax1.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax1.legend(unique.values(), unique.keys(), loc="best")

    plt.title(f"{product_str} | FW {fw_str} | SN {serial}")
    plt.tight_layout()

    outname = os.path.splitext(os.path.basename(filepath))[0] + ".png"
    outpath = os.path.join(OUTPUT_DIR, outname)
    plt.savefig(outpath, dpi=150)
    plt.close(fig)
    print(f"Saved plot: {outpath}")


def walk_and_process(root_dir):
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            if fname.lower().endswith(".csv"):
                fpath = os.path.join(dirpath, fname)
                process_csv(fpath)


if __name__ == "__main__":
    walk_and_process(ROOT_DIR)
