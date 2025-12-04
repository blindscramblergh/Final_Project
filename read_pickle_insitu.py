# read_pickle_to_df.py
import pickle
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
import re

def matlab_datenum_to_datetime(dnums: np.ndarray) -> pd.DatetimeIndex:
    # MATLAB datenum: days since 0000-01-00; Python epoch conversion:
    # dt = datetime.fromordinal(int(d)) + timedelta(days=d%1) - timedelta(days=366)
    ints = np.floor(dnums).astype(int)
    fracs = dnums - ints
    base = pd.to_datetime([datetime.fromordinal(i) for i in ints])
    return base + pd.to_timedelta(fracs, unit="D") - pd.to_timedelta(366, unit="D")

def _extract_units(meta: str, col_names: list[str]) -> dict:
    """Try to extract a single representative unit token from the meta string per column.
    Returns mapping {col: unit} (unit sanitized, no spaces)."""
    units = {}
    if not isinstance(meta, str):
        return units
    # For each column, find first (...) block containing its name
    for col in col_names:
        pattern = rf"\({col}[^\)]*\)"  # (bx ...)
        matches = re.findall(pattern, meta)
        if not matches:
            continue
        block = matches[0]
        # All bracket contents inside that block
        bracket_contents = re.findall(r"\[([^\]]+)\]", block)
        if not bracket_contents:
            continue
        # Heuristic: take first bracket content as unit/context string
        raw = bracket_contents[0].strip()
        # If contains commas, take portion before first comma
        raw = raw.split(',')[0].strip()
        # Remove spaces and replace problematic characters
        sanitized = raw.replace(' ', '')
        # Skip meta descriptions like 'matplotlibformat'
        if sanitized.lower().startswith('matplotlib'):
            continue
        units[col] = sanitized
    return units

def load_p_to_df(path: str, annotate_units: bool = True) -> tuple[pd.DataFrame, dict]:
    with open(path, "rb") as f:
        payload = pickle.load(f)

    arr = payload[0] if isinstance(payload, list) else payload
    meta = (payload[1] if isinstance(payload, list) and len(payload) > 1 else None)

    if not isinstance(arr, np.ndarray) or arr.dtype.names is None:
        raise TypeError("Expected a NumPy structured array with named fields.")

    df = pd.DataFrame.from_records(arr)

    # Convert MATLAB-like 'time' column if present
    if "time" in df.columns and np.issubdtype(df["time"].dtype, np.floating):
        df["time"] = matlab_datenum_to_datetime(df["time"].to_numpy())
        df = df.rename(columns={"time": "time_utc"})

    # Build simple descriptions dict (kept for reference)
    desc = {}
    if isinstance(meta, str):
        # Very lenient parse of label before comma within each (...)
        pairs = re.findall(r"\(([^,\)]+)\s*,", meta)
        if pairs and len(pairs) == len(arr.dtype.names):
            for col, label in zip(arr.dtype.names, pairs):
                desc[col] = label.strip()

    if annotate_units and isinstance(meta, str):
        # Extract units per original dtype names, then map to current df cols (time possibly renamed)
        unit_map = _extract_units(meta, list(arr.dtype.names))
        rename_map = {}
        for original_col, unit in unit_map.items():
            current_col = original_col if original_col != 'time' else 'time_utc'
            if current_col in df.columns and unit:
                new_name = f"{current_col}({unit})"
                # Avoid duplicate renames
                if new_name not in df.columns:
                    rename_map[current_col] = new_name
        if rename_map:
            df = df.rename(columns=rename_map)

    return df, desc

if __name__ == "__main__":
    # --- Single file ---
    file_name = "wind_2007_2021_heeq_ndarray.p"
    file_path = "/Users/syedraza/Desktop/UAH/Classes/Fall2025/CPE586-MachineLearning/Final_Project/12058065/" + file_name 
    df, desc = load_p_to_df(file_path)
    print("Columns with units (where available):", list(df.columns))
    print(df.head(3))

    # Save a CSV for quick inspection
    Path("out").mkdir(exist_ok=True)
    df.to_csv("out/"+file_name+".csv", index=False)