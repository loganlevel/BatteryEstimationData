#!/usr/bin/env python3

import argparse, os, glob
import pandas as pd
import numpy as np
from collections import defaultdict

RR_DAYS=21
NF_DAYS=4

ESTIMATED_LIFE_DAYS = {"Maven": 207, "Gemini": 139, "Apollo": 323}
DAYS_LEFT_TARGETS   = {"Maven": [RR_DAYS, NF_DAYS], "Gemini": [RR_DAYS, NF_DAYS], "Apollo": [RR_DAYS, NF_DAYS]}

TARGET_SOC_POINTS = sorted(set(
    float(np.ceil(100.0 * (days_left / ESTIMATED_LIFE_DAYS[prod])))
    for prod, targets in DAYS_LEFT_TARGETS.items()
    for days_left in targets
))

IGNORE_STARTUP_FRAC = 0.30
MIN_FILES = 3
OUTPUT_CSV = "detectability_thresholds_min.csv"

def find_csvs(root):
    return [p for p in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)
            if os.path.basename(p) != OUTPUT_CSV]

def load_csv(path):
    df = pd.read_csv(path)
    if "faults" in df.columns:
        df["faults"] = pd.to_numeric(df["faults"], errors="coerce").fillna(0).astype(int)
    for c in df.columns:
        if c.startswith("fault_"):
            df[c] = df[c].astype(str).str.lower().map({"true": True, "false": False}).fillna(False)
    return df

def first_fault_index(df, ignore_frac=0.10):
    n = len(df)
    if n == 0: return None
    start = int(np.floor(ignore_frac * n))
    cond = np.zeros(n, dtype=bool)
    if "faults" in df.columns:
        cond |= (df["faults"].values != 0)
    for c in df.columns:
        if c.startswith("fault_"):
            cond |= df[c].astype(bool).values
    rel = np.where(cond[start:])[0]
    if len(rel):
        return start + rel[0]
    else:
        return n - 1

def get_time_hours(df):
    for c in df.columns:
        if c.strip().lower() in ("time elapsed (hours)", "time_elapsed_hours", "elapsed_hours"):
            return pd.to_numeric(df[c], errors="coerce").values
    return None

def compute_custom_metrics(df, fault_idx):
    result = {}
    t = get_time_hours(df)
    if t is None or len(t) == 0:
        return { "Good ST Droop": np.nan,
                 "Avg Bolt Droop (7d after RR)": np.nan,
                 "Avg ST Droop (7d after RR)": np.nan,
                 "Avg Bolt Droop (RR point)": np.nan }

    # --- 1. Good ST Droop (first 10%) ---
    n = len(df)
    end_idx = int(0.1 * n)
    if "soundDroopMag_mV" in df.columns:
        result["Good ST Droop"] = df["soundDroopMag_mV"].iloc[:end_idx].mean()
    else:
        result["Good ST Droop"] = np.nan

    # --- 2–4. RR-based metrics ---
    if fault_idx is None or fault_idx >= n:
        rr_time = np.nan
    else:
        rr_time = t[fault_idx]

    if np.isnan(rr_time):
        for k in ["Avg Bolt Droop (7d after RR)", "Avg ST Droop (7d after RR)", "Avg Bolt Droop (RR point)"]:
            result[k] = np.nan
        return result

    # RR + 7 days window
    t7_hi = rr_time + 24.0 * 7.0

    if "boltDroopMag_mV" in df.columns:
        rr_val = df["boltDroopMag_mV"].iloc[fault_idx]
        avg_after = df.loc[(t >= rr_time) & (t <= t7_hi), "boltDroopMag_mV"].mean()
        result["Avg Bolt Droop (RR point)"] = rr_val
        result["Avg Bolt Droop (7d after RR)"] = avg_after
    else:
        result["Avg Bolt Droop (RR point)"] = np.nan
        result["Avg Bolt Droop (7d after RR)"] = np.nan

    if "soundDroopMag_mV" in df.columns:
        result["Avg ST Droop (7d after RR)"] = df.loc[(t >= rr_time) & (t <= t7_hi), "soundDroopMag_mV"].mean()
    else:
        result["Avg ST Droop (7d after RR)"] = np.nan

    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", help="Root folder for CSV files")
    parser.add_argument("--out", default=OUTPUT_CSV)
    args = parser.parse_args()

    paths = find_csvs(args.root)
    rows = []

    for pth in paths:
        try:
            df = load_csv(pth)
        except Exception as e:
            print(f"[WARN] Could not read {pth}: {e}")
            continue
        if df.empty: continue
        fi = first_fault_index(df, ignore_frac=IGNORE_STARTUP_FRAC)
        metrics = compute_custom_metrics(df, fi)
        product = "Maven" if "Maven" in pth else ("Gemini" if "Gemini" in pth else ("Apollo" if "Apollo" in pth else "Unknown"))
        rows.append({
            "File": os.path.basename(pth),
            "Product": product,
            **metrics
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(f"{args.root}/{args.out}", index=False)
    print(f"Wrote results to {args.root}/{args.out}")
    print(out_df)

if __name__ == "__main__":
    main()
