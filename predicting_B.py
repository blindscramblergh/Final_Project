import polars as pl
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.ensemble import RandomForestRegressor
from cmeuncerpy.models.LinearRegression import LinearRegression
# from sklearn.linear_model import LinearRegression
import sys 

# make a function to read in the CME csv file with proper dtypes
def read_cme_csv(file_path: str,
                 float_dtype=pl.Float32,
                 str_cols=("icmecat_id", "sc_insitu"),
                 datetime_cols=("icme_start_time_utc", "mo_start_time_utc", "mo_end_time_utc"),
                 infer_schema_length: int = 10000) -> pl.DataFrame:
    # get column names - read only the header without schema inference to avoid
    # parsing errors (some files contain floats that would otherwise be
    # mis-inferred as integers). Setting ``infer_schema_length=0`` prevents
    # Polars from scanning data when reading the header.
    header = pl.read_csv(file_path, n_rows=0, infer_schema_length=0, ignore_errors=True)
    cols = header.columns

    # build schema: two strings, three datetimes, rest floats
    schema_overrides = {}
    for c in cols:
        if c in str_cols:
            schema_overrides[c] = pl.Utf8
        elif c in datetime_cols:
            schema_overrides[c] = pl.Datetime
        else:
            schema_overrides[c] = float_dtype

    try:
        # prefer enforcing schema during parse
        return pl.read_csv(file_path, schema_overrides=schema_overrides, infer_schema_length=infer_schema_length)
    except Exception:
        # fallback: permissive read then cast explicitly
        df = pl.read_csv(file_path, infer_schema_length=0, ignore_errors=True)
        cast_exprs = []
        for c in df.columns:
            if c in str_cols:
                cast_exprs.append(pl.col(c).cast(pl.Utf8).alias(c))
            elif c in datetime_cols:
                cast_exprs.append(pl.col(c).str.strptime(pl.Datetime, fmt=None, strict=False).alias(c))
            else:
                cast_exprs.append(pl.col(c).cast(float_dtype).alias(c))
        return df.with_columns(cast_exprs)

# make a function to scale the features dataframe using standard scalar from polars
def scale_features(feature: pl.DataFrame) -> pl.DataFrame:
    """ Scales the feature columns of the DataFrame using standard scaling (mean=0, std=1). 
    Params:
    - df (pl.DataFrame): The input Polars DataFrame.
    - feature_cols (list[str]): List of column names to scale.
    Returns:
    - pl.DataFrame: The DataFrame with scaled feature columns.
    """
    for col in feature.columns:
        mean = feature[col].mean()
        std = feature[col].std()
        feature = feature.with_columns(
            ((pl.col(col) - mean) / std).alias(col)
        )
    return feature

# make the figure for bz, bt, sheath duration, and mo duration statistics
def plot_cme_statistics(cme_data: pl.DataFrame):
    """
    Plot bt_target, bz_target, sheath duration (hours), and MO duration (hours).
    Legends contain max, min, mean, std (no vertical lines).
    Returns (fig, axs).
    """

    # Convert durations (ns → hours)
    sheath_duration_hours = cme_data.select(
        (
            (pl.col('mo_start_time_utc') - pl.col('icme_start_time_utc'))
            .dt.cast_time_unit('ns')
            .cast(pl.Int64) / 3_600_000_000_000
        ).alias('sheath_hours')
    )['sheath_hours']

    mo_duration_hours = cme_data.select(
        (
            (pl.col('mo_end_time_utc') - pl.col('mo_start_time_utc'))
            .dt.cast_time_unit('ns')
            .cast(pl.Int64) / 3_600_000_000_000
        ).alias('mo_hours')
    )['mo_hours']

    fig, axs = plt.subplots(2, 2, figsize=(12, 10))

    # Small helper to format stats text
    def make_stats_legend(ax, data):
        stats_text = (
            f"Mean: {data.mean():.2f}\n"
            f"Std: {data.std():.2f}\n"
            f"Min: {data.min():.2f}\n"
            f"Max: {data.max():.2f}"
        )
        # Empty plot handle just for the legend text
        ax.legend([plt.Line2D([], [], color='none')], [stats_text], frameon=True)

    # --- (1) bt_target ---
    bt = cme_data['bt_target'].to_numpy()
    axs[0, 0].hist(bt, bins=20, color='blue', alpha=0.7)
    axs[0, 0].set_title('Histogram of bt_target')
    axs[0, 0].set_xlabel('bt_target (nT)')
    axs[0, 0].set_ylabel('Frequency')
    make_stats_legend(axs[0, 0], bt)

    # --- (2) bz_target ---
    bz = cme_data['bz_target'].to_numpy()
    axs[0, 1].hist(bz, bins=20, color='orange', alpha=0.7)
    axs[0, 1].set_title('Histogram of bz_target')
    axs[0, 1].set_xlabel('bz_target (nT)')
    axs[0, 1].set_ylabel('Frequency')
    make_stats_legend(axs[0, 1], bz)

    # --- (3) sheath duration ---
    sh = sheath_duration_hours.to_numpy()
    axs[1, 0].hist(sh, bins=20, color='purple', alpha=0.7)
    axs[1, 0].set_title('Histogram of Sheath Duration')
    axs[1, 0].set_xlabel('Sheath Duration (hours)')
    axs[1, 0].set_ylabel('Frequency')
    make_stats_legend(axs[1, 0], sh)

    # --- (4) MO duration ---
    mo = mo_duration_hours.to_numpy()
    axs[1, 1].hist(mo, bins=20, color='green', alpha=0.7)
    axs[1, 1].set_title('Histogram of MO Duration')
    axs[1, 1].set_xlabel('MO Duration (hours)')
    axs[1, 1].set_ylabel('Frequency')
    make_stats_legend(axs[1, 1], mo)

    fig.tight_layout()
    return fig, axs

# making scatter plots to observe the result of ML predictions
def scatter_plots(predicted, actual, title, xlabel, ylabel):
    """
    After the model predictions, make scatter plots of predicted vs actual values. Also include a y=x line for reference.
    Params:
    - predicted (np.ndarray): The predicted values from the model.
    - actual (np.ndarray): The actual target values.
    - title (str): The title of the plot.
    - xlabel (str): The label for the x-axis.
    - ylabel (str): The label for the y-axis.
    Returns: - the figure for saving or showing later.
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(actual, predicted, alpha=0.6, color='blue', edgecolors='w', s=80)
    ax.plot([actual.min(), actual.max()], [actual.min(), actual.max()], 'r--', lw=2)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True)
    return fig

if __name__ == "__main__":
    # ----------------------------------------------------- IMPORING AND SCALING DATA ----------------------------------------------------
    file_path = "Feature_space/CME_data_features_MO_4.csv"
    cme_data = read_cme_csv(file_path)

    # print max and min in the bt_target and bz_target columns
    print(f"bt_target - Max: {cme_data['bt_target'].max()}, Min: {cme_data['bt_target'].min()}")
    print(f"bz_target - Max: {cme_data['bz_target'].max()}, Min: {cme_data['bz_target'].min()}")

    # make the distribuution plots:
    fig, axs = plot_cme_statistics(cme_data)
    plt.savefig("Figures/CME_statistics.png")
    
    # make a fearure space dataframe. it should include all the columns that are f32 except for bt_target and bz_target
    feature_cols = [col for col in cme_data.columns if cme_data[col].dtype == pl.Float32 and col not in ['bt_target', 'bz_target']]
    X = scale_features(cme_data.select(feature_cols))

    # make the target feature dataframe that are bt_target and bz_target
    y = cme_data.select(['bt_target', 'bz_target'])

    # ----------------------------------------------------- APPLYING MACHINE LEARNING ----------------------------------------------------

    # train test split the data 
    X_train, X_test, y_train, y_test = train_test_split(X.to_numpy(), y.to_numpy(), test_size=0.4, random_state=42)

    # lets make a gradient boosting regressor using sklearn
    gbr_bt = GradientBoostingRegressor(n_estimators=500, learning_rate=0.01, max_depth=5, random_state=42)
    gbr_bz = GradientBoostingRegressor(n_estimators=500, learning_rate=0.01, max_depth=5, random_state=42)   
    gbr_bt.fit(X_train, y_train[:, 0])
    gbr_bz.fit(X_train, y_train[:, 1])

    # lets also make a Random Forest Regressor using sklearn
    rfr_bt = RandomForestRegressor(n_estimators=500, max_depth=5)
    rfr_bz = RandomForestRegressor(n_estimators=500, max_depth=5)
    rfr_bt.fit(X_train, y_train[:, 0])
    rfr_bz.fit(X_train, y_train[:, 1])

    # now lets make a linear regression model
    lr_bt = LinearRegression(no_features=X_train.shape[1], learning_rate=0.01, max_epochs=1000, tolerance=1e-6)
    lr_bz = LinearRegression(no_features=X_train.shape[1], learning_rate=0.01, max_epochs=1000, tolerance=1e-6)
    lr_bt.fit(X_train, y_train[:, 0])
    lr_bz.fit(X_train, y_train[:, 1])

    # making the predictions on the test set 
    bt_pred_gbr = gbr_bt.predict(X_test)
    bz_pred_gbr = gbr_bz.predict(X_test)
    bt_pred_rfr = rfr_bt.predict(X_test)
    bz_pred_rfr = rfr_bz.predict(X_test)
    bt_pred_lr = lr_bt.predict(X_test)
    bz_pred_lr = lr_bz.predict(X_test)

    # calculate the R^2 score using sklearn for each model
    r2_bt_gbr = r2_score(y_test[:, 0], bt_pred_gbr)
    r2_bz_gbr = r2_score(y_test[:, 1], bz_pred_gbr)
    r2_bt_rfr = r2_score(y_test[:, 0], bt_pred_rfr)
    r2_bz_rfr = r2_score(y_test[:, 1], bz_pred_rfr)
    r2_bt_lr = r2_score(y_test[:, 0], bt_pred_lr)
    r2_bz_lr = r2_score(y_test[:, 1], bz_pred_lr)   

    # make print statements
    print(f"Gradient Boosting Regressor R^2 Score for bt: {r2_bt_gbr:.4f}")
    print(f"Gradient Boosting Regressor R^2 Score for bz: {r2_bz_gbr:.4f}")
    print(f"Random Forest Regressor R^2 Score for bt: {r2_bt_rfr:.4f}")
    print(f"Random Forest Regressor R^2 Score for bz: {r2_bz_rfr:.4f}")
    print(f"Linear Regression R^2 Score for bt: {r2_bt_lr:.4f}")
    print(f"Linear Regression R^2 Score for bz: {r2_bz_lr:.4f}")

    # ----------------------------------------------------- EVALUATING THE MODELS ----------------------------------------------------

    # calculate the following statistical metrics for each model: MAE, MSE, RMSE, and PCC

    # for GBR model
    MAE_bt_gbr = np.mean(np.abs(y_test[:, 0] - bt_pred_gbr))
    MSE_bt_gbr = np.mean((y_test[:, 0] - bt_pred_gbr)**2)
    RMSE_bt_gbr = np.sqrt(MSE_bt_gbr)
    PCC_bt_gbr = np.corrcoef(y_test[:, 0], bt_pred_gbr)[0, 1]
    MAE_bz_gbr = np.mean(np.abs(y_test[:, 1] - bz_pred_gbr))
    MSE_bz_gbr = np.mean((y_test[:, 1] - bz_pred_gbr)**2)
    RMSE_bz_gbr = np.sqrt(MSE_bz_gbr)
    PCC_bz_gbr = np.corrcoef(y_test[:, 1], bz_pred_gbr)[0, 1]

    # for RFR model
    MAE_bt_rfr = np.mean(np.abs(y_test[:, 0] - bt_pred_rfr))
    MSE_bt_rfr = np.mean((y_test[:, 0] - bt_pred_rfr)**2)
    RMSE_bt_rfr = np.sqrt(MSE_bt_rfr)
    PCC_bt_rfr = np.corrcoef(y_test[:, 0], bt_pred_rfr)[0, 1]
    MAE_bz_rfr = np.mean(np.abs(y_test[:, 1] - bz_pred_rfr))
    MSE_bz_rfr = np.mean((y_test[:, 1] - bz_pred_rfr)**2)
    RMSE_bz_rfr = np.sqrt(MSE_bz_rfr)
    PCC_bz_rfr = np.corrcoef(y_test[:, 1], bz_pred_rfr)[0, 1]

    # for the LR model
    MAE_bt_lr = np.mean(np.abs(y_test[:, 0] - bt_pred_lr))
    MSE_bt_lr = np.mean((y_test[:, 0] - bt_pred_lr)**2)
    RMSE_bt_lr = np.sqrt(MSE_bt_lr)
    PCC_bt_lr = np.corrcoef(y_test[:, 0], bt_pred_lr)[0, 1]
    MAE_bz_lr = np.mean(np.abs(y_test[:, 1] - bz_pred_lr))
    MSE_bz_lr = np.mean((y_test[:, 1] - bz_pred_lr)**2)
    RMSE_bz_lr = np.sqrt(MSE_bz_lr)
    PCC_bz_lr = np.corrcoef(y_test[:, 1], bz_pred_lr)[0, 1]

    # write them all out to a file called metrics.txt
    with open("Figures/metrics.txt", "w") as f:
        f.write("Gradient Boosting Regressor Metrics:\n")
        f.write(f"bt_target - MAE: {MAE_bt_gbr:.4f}, MSE: {MSE_bt_gbr:.4f}, RMSE: {RMSE_bt_gbr:.4f}, PCC: {PCC_bt_gbr:.4f}\n")
        f.write(f"bz_target - MAE: {MAE_bz_gbr:.4f}, MSE: {MSE_bz_gbr:.4f}, RMSE: {RMSE_bz_gbr:.4f}, PCC: {PCC_bz_gbr:.4f}\n\n")
        f.write("Random Forest Regressor Metrics:\n")
        f.write(f"bt_target - MAE: {MAE_bt_rfr:.4f}, MSE: {MSE_bt_rfr:.4f}, RMSE: {RMSE_bt_rfr:.4f}, PCC: {PCC_bt_rfr:.4f}\n")
        f.write(f"bz_target - MAE: {MAE_bz_rfr:.4f}, MSE: {MSE_bz_rfr:.4f}, RMSE: {RMSE_bz_rfr:.4f}, PCC: {PCC_bz_rfr:.4f}\n\n")
        f.write("Linear Regression Metrics:\n")
        f.write(f"bt_target - MAE: {MAE_bt_lr:.4f}, MSE: {MSE_bt_lr:.4f}, RMSE: {RMSE_bt_lr:.4f}, PCC: {PCC_bt_lr:.4f}\n")
        f.write(f"bz_target - MAE: {MAE_bz_lr:.4f}, MSE: {MSE_bz_lr:.4f}, RMSE: {RMSE_bz_lr:.4f}, PCC: {PCC_bz_lr:.4f}\n")

    print("Metrics saved successfully.")

    # ----------------------------------------------------- MAKING SCATTER PLOTS ----------------------------------------------------

    # scatter plots for each model using the function defined above
    fig_bt_gbr = scatter_plots(bt_pred_gbr, y_test[:, 0], "Gradient Boosting Regressor: Predicted vs Actual bt_target", "Actual bt_target (nT)", "Predicted bt_target (nT)")
    fig_bt_rfr = scatter_plots(bt_pred_rfr, y_test[:, 0], "Random Forest Regressor: Predicted vs Actual bt_target", "Actual bt_target (nT)", "Predicted bt_target (nT)")
    fig_bt_lr = scatter_plots(bt_pred_lr, y_test[:, 0], "Linear Regression: Predicted vs Actual bt_target", "Actual bt_target (nT)", "Predicted bt_target (nT)")
    fig_bz_gbr = scatter_plots(bz_pred_gbr, y_test[:, 1], "Gradient Boosting Regressor: Predicted vs Actual bz_target", "Actual bz_target (nT)", "Predicted bz_target (nT)")
    fig_bz_rfr = scatter_plots(bz_pred_rfr, y_test[:, 1], "Random Forest Regressor: Predicted vs Actual bz_target", "Actual bz_target (nT)", "Predicted bz_target (nT)")
    fig_bz_lr = scatter_plots(bz_pred_lr, y_test[:, 1], "Linear Regression: Predicted vs Actual bz_target", "Actual bz_target (nT)", "Predicted bz_target (nT)")    

    # save the figures
    fig_bt_gbr.savefig("Figures/GBR_bt_scatter.png")
    fig_bt_rfr.savefig("Figures/RFR_bt_scatter.png")
    fig_bt_lr.savefig("Figures/LR_bt_scatter.png")
    fig_bz_gbr.savefig("Figures/GBR_bz_scatter.png")
    fig_bz_rfr.savefig("Figures/RFR_bz_scatter.png")
    fig_bz_lr.savefig("Figures/LR_bz_scatter.png")

    print("Figures saved successfully.")  
