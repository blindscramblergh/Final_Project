# read_pickle_to_df.py
import pickle
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
import os

def matlab_datenum_to_datetime(dnums: np.ndarray) -> pd.DatetimeIndex:
    # MATLAB datenum: days since 0000-01-00; Python epoch conversion:
    # dt = datetime.fromordinal(int(d)) + timedelta(days=d%1) - timedelta(days=366)
    ints = np.floor(dnums).astype(int)
    fracs = dnums - ints
    base = pd.to_datetime([datetime.fromordinal(i) for i in ints])
    return base + pd.to_timedelta(fracs, unit="D") - pd.to_timedelta(366, unit="D")

def load_p_to_df(path: str) -> tuple[pd.DataFrame, dict]:
    if not Path(path).exists():
        raise FileNotFoundError(f"File not found: {path}")
        
    with open(path, "rb") as f:
        payload = pickle.load(f)

    # Debug: Let's see what we actually got
    print(f"Payload type: {type(payload)}")
    if isinstance(payload, list):
        print(f"Payload is list with {len(payload)} items")
        for i, item in enumerate(payload):
            print(f"  Item {i}: type={type(item)}, shape={getattr(item, 'shape', 'no shape')}")
            if hasattr(item, 'dtype'):
                print(f"    dtype: {item.dtype}")
                print(f"    dtype.names: {item.dtype.names}")
    else:
        print(f"Payload shape: {getattr(payload, 'shape', 'no shape')}")
        if hasattr(payload, 'dtype'):
            print(f"Payload dtype: {payload.dtype}")
            print(f"Payload dtype.names: {payload.dtype.names}")
    
    # Many of these files are [structured_array, metadata_str] or [dataframe, metadata_str]
    first_item = payload[0] if isinstance(payload, list) else payload
    meta = (payload[1] if isinstance(payload, list) and len(payload) > 1 else None)

    # Handle different data types
    if isinstance(first_item, pd.DataFrame):
        # Already a DataFrame - use it directly
        print("Using existing pandas DataFrame...")
        df = first_item.copy()
    elif isinstance(first_item, np.ndarray):
        # Numpy array - convert to DataFrame
        if first_item.dtype.names is None:
            # Regular array without field names
            print("Converting regular numpy array to DataFrame...")
            df = pd.DataFrame(first_item)
        else:
            # Structured array with named fields
            print("Converting structured array to DataFrame...")
            df = pd.DataFrame.from_records(first_item)
    else:
        raise TypeError(f"Expected NumPy array or pandas DataFrame, got {type(first_item)}")

    # Convert MATLAB-like 'time' columns if present
    time_columns = [col for col in df.columns if 'time' in col.lower() and np.issubdtype(df[col].dtype, np.floating)]
    for time_col in time_columns:
        print(f"Converting MATLAB datenum to datetime for column: {time_col}")
        df[time_col] = matlab_datenum_to_datetime(df[time_col].to_numpy())
        # Rename to indicate it's now a datetime
        new_name = time_col.replace('time', 'time_utc') if 'utc' not in time_col else time_col
        if new_name != time_col:
            df = df.rename(columns={time_col: new_name})

    # Optional: parse metadata
    desc = {}
    if isinstance(meta, str):
        # very lenient parse: pull things like "(bx" or "bt [nT]" before the comma
        import re
        pairs = re.findall(r"\(([^,\)]+)\s*,", meta)
        # Map in order to the DataFrame columns if counts match
        if pairs and len(pairs) == len(df.columns):
            for col, label in zip(df.columns, pairs):
                desc[col] = label.strip()

    return df, desc

if __name__ == "__main__":
    # List available CME pickle files, excluding the 12058065 directory
    current_dir = Path(".")
    all_pickle_files = list(current_dir.glob("**/*.p"))
    
    # Filter out files from 12058065 directory and focus on CME files
    cme_pickle_files = []
    for pfile in all_pickle_files:
        if "12058065" not in str(pfile) and "CME" in str(pfile):
            cme_pickle_files.append(pfile)
    
    # If no CME files found, look for any .p files outside 12058065
    if not cme_pickle_files:
        cme_pickle_files = [pfile for pfile in all_pickle_files if "12058065" not in str(pfile)]
    
    print("Available CME pickle files:")
    for i, pfile in enumerate(cme_pickle_files):
        print(f"  {i}: {pfile}")
    
    if not cme_pickle_files:
        print("No CME pickle files found outside 12058065 directory.")
        print("Looking for all .p files:")
        for pfile in all_pickle_files:
            print(f"  Found: {pfile}")
        exit(1)
    
    # Try to load the first CME pickle file found
    try:
        print(f"\nAttempting to load: {cme_pickle_files[0]}")
        df, desc = load_p_to_df(str(cme_pickle_files[0]))
        
        print(f"\nSuccessfully loaded DataFrame with shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        print(f"Data types:\n{df.dtypes}")
        
        if desc:
            print(f"\nColumn descriptions: {desc}")
        
        print(f"\nFirst few rows:")
        print(df.head())
        
        # Create output directory if it doesn't exist
        out_dir = Path("out")
        out_dir.mkdir(exist_ok=True)
        
        # Generate output filename based on input pickle file
        input_filename = Path(cme_pickle_files[0]).stem  # Get filename without extension
        output_csv = out_dir / f"{input_filename}.csv"
        
        # Save DataFrame to CSV
        print(f"\nSaving DataFrame to: {output_csv}")
        df.to_csv(output_csv, index=False)
        print(f"Successfully saved {df.shape[0]} rows and {df.shape[1]} columns to {output_csv}")
        
        # Also save column descriptions if available
        if desc:
            desc_file = out_dir / f"{input_filename}_column_descriptions.txt"
            with open(desc_file, 'w') as f:
                f.write("Column Descriptions:\n")
                f.write("===================\n\n")
                for col, description in desc.items():
                    f.write(f"{col}: {description}\n")
            print(f"Column descriptions saved to: {desc_file}")
        
    except Exception as e:
        print(f"Error loading pickle file: {e}")
        print(f"Error type: {type(e).__name__}")
        
        # If first file fails, try others
        if len(cme_pickle_files) > 1:
            print(f"\nTrying other CME pickle files...")
            for pfile in cme_pickle_files[1:]:
                try:
                    print(f"Trying: {pfile}")
                    df, desc = load_p_to_df(str(pfile))
                    print(f"Success! Loaded DataFrame with shape: {df.shape}")
                    
                    # Save this one too
                    out_dir = Path("out")
                    out_dir.mkdir(exist_ok=True)
                    input_filename = Path(pfile).stem
                    output_csv = out_dir / f"{input_filename}.csv"
                    df.to_csv(output_csv, index=False)
                    print(f"Saved to: {output_csv}")
                    break
                except Exception as e2:
                    print(f"  Failed: {e2}")