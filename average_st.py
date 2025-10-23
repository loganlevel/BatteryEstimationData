#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Wide-format averaged data grouped into product-specific blocks:
# Each block: Temperature + (ST,Bolt,OCV × Full/28d/21d/14d/7d/0d)

import os, glob, math, re
import numpy as np
import pandas as pd

ROOT = "csvs/manufacturers-cross-temp"
OUTPUT = "avg_signal_values_splitblocks.csv"
IGNORE_STARTUP_FRAC = 0.30

ESTIMATED_LIFE_DAYS = {"Apollo": 323, "Maven": 207, "Gemini": 139}

POINTS = ["Full", "28 days", "21 days", "14 days", "7 days", "4 days", "1 days"]
DAYS_LEFT_VALUES = {
    "Full": None,
    "28 days": 28,
    "21 days": 21,
    "14 days": 14,
    "7 days": 7,
    "4 days": 4,
    "1 days": 1,
}

SIGNALS = {"silentone": "soundDroopMag_mV", "bolt": "boltDroopMag_mV", "ocv": "batt_mV"}

# ---------- helpers ----------

def find_csvs(root):
    return [p for p in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)]

def load_csv(path):
    df = pd.read_csv(path)
    for col in list(SIGNALS.values()):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "faults" in df.columns:
        df["faults"] = pd.to_numeric(df["faults"], errors="coerce").fillna(0).astype(int)
    for c in df.columns:
        if str(c).startswith("fault_"):
            df[c] = df[c].astype(str).str.lower().map({"true": True, "false": False}).fillna(False)
    return df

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
    return start + int(rel[0]) if rel.size > 0 else n - 1

def index_for_soc(fault_idx, soc_target):
    if fault_idx is None or soc_target is None:
        return None
    frac = 1.0 - (soc_target / 100.0)
    i = int(round(frac * fault_idx))
    return max(0, min(fault_idx, i))

def parse_temp_from_path(path):
    m = re.search(r"(temp-[^/\\]+)", path, flags=re.I)
    return m.group(1) if m else None

def get_value_safe(arr, idx):
    if arr is None or idx is None or idx >= len(arr) or idx < 0:
        return np.nan
    return float(arr[idx]) if pd.notna(arr[idx]) else np.nan

# ---------- main ----------

def main():
    folder_data = {}
    csvs = find_csvs(ROOT)
    for path in sorted(csvs):
        temp = parse_temp_from_path(path)
        if not temp:
            continue
        try:
            df = load_csv(path)
        except Exception:
            continue
        fi = first_fault_index(df, IGNORE_STARTUP_FRAC)
        if fi is None or fi < 0 or len(df) <= 1:
            continue

        entry = {}
        for sig, col in SIGNALS.items():
            if col not in df.columns:
                continue
            arr = df[col].to_numpy(dtype=float)
            for prod, life in ESTIMATED_LIFE_DAYS.items():
                for point in POINTS:
                    if point == "Full":
                        val = get_value_safe(arr, 1)
                    else:
                        soc = 100.0 * (DAYS_LEFT_VALUES[point] / life)
                        val = get_value_safe(arr, index_for_soc(fi, soc))
                    entry[f"{prod}_{sig}_{point}"] = val
        folder_data.setdefault(temp, []).append(entry)

    # average across csvs per temp
    rows = []
    for temp, entries in folder_data.items():
        row = {"Temperature": temp}
        for prod in ESTIMATED_LIFE_DAYS:
            for sig in SIGNALS:
                for point in POINTS:
                    key = f"{prod}_{sig}_{point}"
                    vals = [e.get(key) for e in entries if key in e]
                    val = np.nanmean(vals) if vals else np.nan
                    row[key] = round(val, 1) if not np.isnan(val) else ""
        rows.append(row)

    df = pd.DataFrame(rows).sort_values("Temperature")

    # ---- create product-separated CSV ----
    with open(OUTPUT, "w") as f:
        for prod in ESTIMATED_LIFE_DAYS:
            header1 = ["", f"{prod}"]
            header2 = ["", "ST", "", "", "", "", "", "Bolt", "", "", "", "", "", "OCV", "", "", "", "", ""]
            header3 = ["Temperature"] + POINTS * 3
            # columns for this product
            cols = ["Temperature"]
            for sig in ("silentone", "bolt", "ocv"):
                for p in POINTS:
                    cols.append(f"{prod}_{sig}_{p}")
            # write headers
            f.write(",".join(header1) + "\n")
            f.write(",".join(header2) + "\n")
            f.write(",".join(header3) + "\n")
            # write data
            sub = df[["Temperature"] + [c for c in cols if c != "Temperature"]]
            sub.to_csv(f, index=False, header=False)

    print(f"Wrote split-block CSV layout to {OUTPUT}")

if __name__ == "__main__":
    main()
