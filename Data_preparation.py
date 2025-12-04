import numpy as np
import pandas as pd
import polars as pl
import sys 

# Helper functions
# reading in the in-situ data with polars
def read_insitu(path: str, params: list[str]) -> pl.DataFrame:
    """
    Read only time_utc + requested params from the CSV.
    Cast numeric params to Float64; leave time_utc for later datetime parsing.
    """
    needed = ["time_utc"] + list(params)

    # Peek header to avoid requesting missing columns
    header = pl.read_csv(path, n_rows=0)
    present = [c for c in needed if c in header.columns]
    missing = [c for c in needed if c not in header.columns]

    df = pl.read_csv(path, columns=present, null_values=["", "null", "NaN", "nan"])

    numeric_present = [c for c in params if c in df.columns]
    if numeric_present:
        df = df.with_columns(pl.col(numeric_present).cast(pl.Float64, strict=False))

    return df

# string to date time objects
def convert_to_datetime(df: pl.DataFrame, datetime_columns: list) -> pl.DataFrame:
    """
    Converts specified columns in a Polars DataFrame from strings to datetime objects.

    Params:
    - df (pl.DataFrame): The input Polars DataFrame.
    - datetime_columns (list): A list of column names to convert to datetime.

    Returns:
    - pl.DataFrame: The DataFrame with specified columns converted to datetime.
    """
    for col in datetime_columns:
        df = df.with_columns(
            pl.col(col).str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M:%S%.f").alias(col)
        )
    return df

# A function take one CME event and provide arrays for its feature and target
def CME_feature_target_extraction(mo_start: pl.Datetime, mo_end: pl.Datetime, insitu_data: pl.DataFrame, params: list[str], hours: int) -> list:
    """
    This function extracts the feature and target data for a given CME event based on its magnetic obstacle (MO) start and end times.
    Params:
    - mo_start (pl.Datetime): The start time of the magnetic obstacle.
    - mo_end (pl.Datetime): The end time of the magnetic obstacle.
    - insitu_data (pl.DataFrame): The in-situ data DataFrame containing time and plasma parameters.
    - params (list[str]): A list of plasma parameter column names to extract as features.
    - hours (int): The number of hours of data to extract for feature extraction
    """
    # filter the data for both feature extraction and target extraction
    feature_mask = (insitu_data["time_utc"] >= mo_start) & (insitu_data["time_utc"] <= mo_start + pl.duration(hours=hours))
    target_mask = (insitu_data["time_utc"] >= mo_start) & (insitu_data["time_utc"] <= mo_end)
    feature_data = insitu_data.filter(feature_mask).select(['time_utc'] + params)
    target_data = insitu_data.filter(target_mask).select(['time_utc'] + ['bz(nT)', 'bt(nT)'])
    return feature_data, target_data

# making the imputation function
def imputation(df: pl.DataFrame, params: list[str]) -> pl.DataFrame:
    """
    Imputes missing values in the specified columns of a Polars DataFrame using interpolation and mean imputation.
    Params:
    - df (pl.DataFrame): The input Polars DataFrame with potential missing values.
    - params (list[str]): A list of column names to impute missing values for.
    Returns:
    - pl.DataFrame: The DataFrame with missing values imputed. The values in the middle are interpolated, but the ones at the end are filled with means 
    """
    # Interpolate missing values
    df = df.interpolate()

    # Fill any remaining nulls with column means
    df = df.with_columns([
        pl.col(col).fill_null(pl.col(col).mean()) for col in params
    ])
    return df

if __name__ == "__main__":
    # ----------------------------------------------------- DATA ACQUISITION -----------------------------------------------------

    # read the CME data
    CME_data = pl.read_csv("out/HELCATS_ICMECAT_v20_numpy.csv")

    # Clean column names by stripping leading/trailing spaces
    CME_data = CME_data.rename({col: col.strip() for col in CME_data.columns})

    # date columns:
    columns = ['icmecat_id', 'sc_insitu', 'icme_start_time_utc', 'mo_start_time_utc', 'mo_end_time_utc']

    CME_data = CME_data.select(columns)

    # convert important columns to datetime
    CME_data = convert_to_datetime(CME_data, ['icme_start_time_utc', 'mo_start_time_utc', 'mo_end_time_utc'])

    # Remove rows where 'sc_insitu' is 'MAVEN' or 'SolarOrbiter' --> don't have that data
    CME_data = CME_data.filter(
        ~pl.col("sc_insitu").str.strip_chars().is_in(["MAVEN", "SolarOrbiter", "MESSENGER", "VEX", "PSP", "SolarOrbiter", "Ulysses"])
    )

    # Remove CMEs where mo_end_time_utc - mo_start_time_utc < 15 hour
    CME_data = CME_data.filter(
        (pl.col("mo_end_time_utc") - pl.col("mo_start_time_utc")) >= pl.duration(hours=10)
    )

    # Remove CMEs where mo_start_time_utc - icme_start_time_utc < 0 hour
    CME_data = CME_data.filter(
        (pl.col("mo_start_time_utc") - pl.col("icme_start_time_utc")) >= pl.duration(hours=0)
    )

    print("CME data after initial cleaning: ")

    print(CME_data)

    # ----------------------------------------------------- DATA PREPROCESSING ----------------------------------------------------

    # how many hours of MO data is needed?
    hours_features = 4 # for feature extraction

    params = ['bx(nT)', 'by(nT)', 'bz(nT)', 'bt(nT)', 'vt(km/s)', 'np(ccm-3)', 'tp(K)']             # parameters under scrutiny for feature extraction
    feature_list = []          # list to hold all the features

    # read in the entire in-situ data for the spacecrafts using the helper
    stereoa_insitu = read_insitu("out/stereoa_2007_2021_sceq_ndarray.p.csv", params)
    stereob_insitu = read_insitu("out/stereob_2007_2014_sceq_ndarray.p.csv", params)
    psp_insitu     = read_insitu("out/psp_2018_2021_sceq_ndarray.p.csv", params)
    ulysses_insitu = read_insitu("out/ulysses_1990_2009_rtn_ndarray.p.csv", params)
    wind_insitu    = read_insitu("out/wind_2007_2021_heeq_ndarray.p.csv", params)

    # convert the time columns to datetime objects 
    stereoa_insitu = convert_to_datetime(stereoa_insitu, ["time_utc"])
    stereob_insitu = convert_to_datetime(stereob_insitu, ["time_utc"])
    psp_insitu     = convert_to_datetime(psp_insitu, ["time_utc"])
    ulysses_insitu = convert_to_datetime(ulysses_insitu, ["time_utc"])
    wind_insitu    = convert_to_datetime(wind_insitu, ["time_utc"]) 

    # imputate the data using the imputation function
    stereoa_insitu = imputation(stereoa_insitu, params)
    stereob_insitu = imputation(stereob_insitu, params)
    psp_insitu     = imputation(psp_insitu, params)
    ulysses_insitu = imputation(ulysses_insitu, params)
    wind_insitu    = imputation(wind_insitu, params)

    # Map spacecraft names to their corresponding in-situ data
    insitu_data_map = {
        "STEREO-A": stereoa_insitu,
        "STEREO-B": stereob_insitu,
        "PSP": psp_insitu,
        "ULYSSES": ulysses_insitu,
        "WIND": wind_insitu,
    }

    N_raw = CME_data.height

    for i in range(N_raw):
        print(f"Processing event {i+1} of {N_raw}", end="\r)")
        # do the feature target extraction for each CME event
        sc = CME_data[i, "sc_insitu"].strip().upper()
        icme_start_time = CME_data[i, "icme_start_time_utc"]
        mo_end_time = CME_data[i, "mo_end_time_utc"]
        insitu_data = insitu_data_map.get(sc)
        cme_id = CME_data[i, "icmecat_id"]
        
        feature_data, target_data = CME_feature_target_extraction(icme_start_time, mo_end_time, insitu_data, params, hours_features)

        # Now generate the single point features:
        feat = {"icmecat_id": CME_data[i, "icmecat_id"]}
        for col in params:
            arr = feature_data[col].to_numpy()
            # statistical features from the time-series data
            feat[f'{col}_mean'] = np.mean(arr)
            feat[f'{col}_std'] = np.std(arr)
            feat[f'{col}_min'] = np.min(arr)
            feat[f'{col}_max'] = np.max(arr)
            feat[f'{col}_median'] = np.median(arr)
            feat[f'{col}_skewness'] = pd.Series(arr).skew()
            feat[f'{col}_kurtosis'] = pd.Series(arr).kurtosis()

            # Spectral based features 
            fft = np.fft.fft(arr)
            power_spectrum = np.abs(fft)**2
            magnitude_spectrum = np.abs(fft)
            feat[f'{col}_power_mean'] = np.mean(power_spectrum)
            feat[f'{col}_power_std'] = np.std(power_spectrum)
            feat[f'{col}_power_max'] = np.max(power_spectrum)
            feat[f'{col}_magnitude_mean'] = np.mean(magnitude_spectrum)
            feat[f'{col}_magnitude_std'] = np.std(magnitude_spectrum)
            feat[f'{col}_magnitude_max'] = np.max(magnitude_spectrum)

        feature_list.append(feat)

    # join features
    if feature_list:
        features_df = pl.DataFrame(feature_list)
        CME_data = CME_data.join(features_df, on="icmecat_id", how="left")

    # in the CME_data, also put the bz/bt targets as the max/min of the entire MO duration
    bz_targets = []
    bt_targets = []
    for i in range(CME_data.height):
        sc = CME_data[i, "sc_insitu"].strip().upper()
        mo_start_time = CME_data[i, "mo_start_time_utc"]
        mo_end_time = CME_data[i, "mo_end_time_utc"]

        insitu_data = insitu_data_map.get(sc)
        if insitu_data is None:
            continue

        mask_target = (insitu_data["time_utc"] >= mo_start_time) & (insitu_data["time_utc"] <= mo_end_time)
        targets_data = insitu_data.filter(mask_target).select(['time_utc'] + ['bz(nT)', 'bt(nT)'])

        bt = np.max(targets_data['bt(nT)'].to_numpy())
        bz = np.min(targets_data['bz(nT)'].to_numpy())

        bt_targets.append(bt)
        bz_targets.append(bz)

    CME_data = CME_data.with_columns([
        pl.Series("bt_target", bt_targets),
        pl.Series("bz_target", bz_targets)
    ])

    # save the data as a csv file
    CME_data.write_csv("Feature_space/CME_data_features_MO_"+str(hours_features)+".csv")

    print(CME_data)
