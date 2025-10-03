#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Aggregate extractor with "Prod Avg" and "Halfway":
# - One row per temp folder.
# - Columns:
#     Temp
#     Dead ST
#     Maven NF ST, Gemini NF ST, Apollo NF ST
#     ST Prod Avg, Halfway ST
#     Maven RR OCV, Gemini RR OCV, Apollo RR OCV
#     OCV Prod Avg, Halfway OCV

import os, glob, math
import numpy as np
import pandas as pd

# =========================
# =======  CONFIG  ========
# =========================

ROOT = "csvs/manufacturers-cross-temp"   # root folder to search recursively for csv
OUTPUT = "avg_metrics_by_temp.csv"       # output CSV file
IGNORE_STARTUP_FRAC = 0.30               # fraction of rows to skip before searching for the first fault

ESTIMATED_LIFE_DAYS = {"Maven": 207, "Gemini": 139, "Apollo": 323}
DAYS_LEFT_TARGETS   = {"Maven": [25, 8], "Gemini": [25, 8], "Apollo": [25, 8]}  # [upper, lower] days-left

OCV_COL_CANDIDATES = ["batt_mV"]
ST_COL_CANDIDATES  = ["soundDroopMag_mV", "soundDroop_mV"]

# =========================
# =======  HELPERS  =======
# =========================

def find_csvs(root):
    return [p for p in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)]

def load_csv(path):
    df = pd.read_csv(path)
    for c in set(OCV_COL_CANDIDATES + ST_COL_CANDIDATES + ["temp"]):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "faults" in df.columns:
        df["faults"] = pd.to_numeric(df["faults"], errors="coerce").fillna(0).astype(int)
    for c in list(df.columns):
        if str(c).startswith("fault_"):
            df[c] = df[c].astype(str).str.lower().map({"true": True, "false": False}).fillna(False)
    return df

def pick_signal_columns(df):
    ocv = next((c for c in OCV_COL_CANDIDATES if c in df.columns), None)
    st  = next((c for c in ST_COL_CANDIDATES  if c in df.columns), None)
    return ocv, st

def first_fault_index(df, ignore_frac):
    n = len(df)
    if n <= 0:
        return None
    start = int(math.floor(ignore_frac * n))
    cond = np.zeros(n, dtype=bool)
    if "faults" in df.columns:
        cond |= (df["faults"].to_numpy() != 0)
    for c in df.columns:
        if str(c).startswith("fault_"):
            cond |= df[c].astype(bool).to_numpy()
    rel = np.where(cond[start:])[0]
    if rel.size > 0:
        return start + int(rel[0])
    return n - 1

def index_for_soc(fault_idx, soc_target):
    if fault_idx is None or fault_idx < 0:
        return None
    frac = 1.0 - (float(soc_target) / 100.0)
    i = int(round(frac * float(fault_idx)))
    return max(0, min(int(fault_idx), i))

def parse_temp_from_path(path):
    parts = os.path.normpath(path).split(os.sep)
    if len(parts) >= 3:
        return parts[-3]  # e.g., "temp-20c"
    return ""

def get_value_safe(arr, idx):
    if arr is None or idx is None:
        return np.nan
    if idx < 0 or idx >= len(arr):
        return np.nan
    return float(arr[idx]) if pd.notna(arr[idx]) else np.nan

# =========================
# ========== MAIN =========
# =========================

def main():
    folder_data = {}

    csvs = find_csvs(ROOT)
    for path in sorted(csvs):
        try:
            df = load_csv(path)
        except Exception:
            continue

        ocv_col, st_col = pick_signal_columns(df)
        if ocv_col is None and st_col is None:
            continue

        fi = first_fault_index(df, IGNORE_STARTUP_FRAC)
        if fi is None or fi < 0 or len(df) == 0:
            continue

        ocv = df[ocv_col].to_numpy(dtype=float) if ocv_col else None
        st  = df[st_col].to_numpy(dtype=float)  if st_col  else None
        temp_str = parse_temp_from_path(path)

        entry = {"Dead ST": get_value_safe(st, fi)}

        for prod in ("Maven", "Gemini", "Apollo"):
            life_days = ESTIMATED_LIFE_DAYS[prod]
            upper_days, lower_days = DAYS_LEFT_TARGETS[prod]

            upper_soc = float(np.ceil(100.0 * (upper_days / life_days)))
            lower_soc = float(np.ceil(100.0 * (lower_days / life_days)))

            rr_idx = index_for_soc(fi, upper_soc)   # for OCV
            nf_idx = index_for_soc(fi, lower_soc)   # for ST

            entry[f"{prod} NF ST"] = get_value_safe(st, nf_idx)
            entry[f"{prod} RR OCV"] = get_value_safe(ocv, rr_idx)

        folder_data.setdefault(temp_str, []).append(entry)

    # Aggregate averages per folder
    rows = []
    for temp, entries in folder_data.items():
        row = {"Temp": temp}

        # Dead ST
        dead_vals = [e["Dead ST"] for e in entries if not pd.isna(e["Dead ST"])]
        row["Dead ST"] = float(np.nanmean(dead_vals)) if dead_vals else np.nan

        # ST NF values
        st_vals = {}
        for prod in ("Maven", "Gemini", "Apollo"):
            vals = [e[f"{prod} NF ST"] for e in entries if not pd.isna(e[f"{prod} NF ST"])]
            st_vals[prod] = float(np.nanmean(vals)) if vals else np.nan
            row[f"{prod} NF ST"] = st_vals[prod]
        nf_values = [v for v in st_vals.values() if not pd.isna(v)]
        row["ST Prod Avg"] = float(np.nanmean(nf_values)) if nf_values else np.nan
        row["Halfway ST"] = (row["Dead ST"] + row["ST Prod Avg"]) / 2 if not pd.isna(row["Dead ST"]) and not pd.isna(row["ST Prod Avg"]) else np.nan

        # OCV RR values
        ocv_vals = {}
        for prod in ("Maven", "Gemini", "Apollo"):
            vals = [e[f"{prod} RR OCV"] for e in entries if not pd.isna(e[f"{prod} RR OCV"])]
            ocv_vals[prod] = float(np.nanmean(vals)) if vals else np.nan
            row[f"{prod} RR OCV"] = ocv_vals[prod]
        rr_values = [v for v in ocv_vals.values() if not pd.isna(v)]
        row["OCV Prod Avg"] = float(np.nanmean(rr_values)) if rr_values else np.nan
        row["Halfway OCV"] = (row["Dead ST"] + row["OCV Prod Avg"]) / 2 if not pd.isna(row["Dead ST"]) and not pd.isna(row["OCV Prod Avg"]) else np.nan

        rows.append(row)

    out_df = pd.DataFrame(rows)
    numeric_cols = [c for c in out_df.columns if c != "Temp" and pd.api.types.is_numeric_dtype(out_df[c])]
    out_df[numeric_cols] = out_df[numeric_cols].round(0).astype("Int64")
    out_df.to_csv(OUTPUT, index=False)
    print(f"Wrote {len(out_df)} rows to {OUTPUT}")

if __name__ == "__main__":
    main()
