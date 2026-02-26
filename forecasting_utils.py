# -------------------- Standard Library Imports --------------------
import os  # File and path handling

# -------------------- Third-Party Imports --------------------
import numpy as np  # Numerical computations
import optuna  # Hyperparameter optimization
import pandas as pd  # DataFrame handling
import statsmodels.api as sm  # Seasonal-Trend decomposition using Loess (STL)

# Scikit-learn utilities
from sklearn.cluster import KMeans  # Clustering algorithm (used for grouping time series)
from sklearn.ensemble import RandomForestRegressor  # Random Forest model
from sklearn.inspection import permutation_importance  # Permutation feature importance
from sklearn.metrics import silhouette_score  # Metric for clustering quality
from sklearn.preprocessing import StandardScaler  # Feature standardization

# Formatted terminal output
from tabulate import tabulate  # Tabular output formatting

# Forecasting evaluation
import utilsforecast.losses as ufl  # Evaluation metrics
from utilsforecast.preprocessing import fill_gaps  # Time series gap filling

# -------------------- Local Application Imports --------------------
from mlforecast.auto import AutoMLForecast, AutoModel  # AutoML for forecasting
from mlforecast.lag_transforms import RollingMean  # Lag feature transformations


def fill_missing_open_values(df):
    """
    Fills missing 'open' values using the following logic:
    1. Closed on state_holiday ('a', 'b', 'c')
    2. Closed on school_holiday == 1
    3. Open if promo == 1
    4. Otherwise, use weekday pattern of same store
    """
    df = df.copy()
    df["ds"] = pd.to_datetime(df["ds"], errors="coerce")
    df["weekday"] = df["ds"].dt.dayofweek

    for idx, row in df[df["open"].isnull()].iterrows():
        store_id = row["unique_id"]
        weekday = row["weekday"]
        state_holiday = str(row.get("state_holiday")).strip().lower()
        school_holiday = row.get("school_holiday")
        promo = row.get("promo")

        # 1. Closed on state holidays
        if state_holiday in ["a", "b", "c"]:
            df.at[idx, "open"] = 0
            continue

        # 2. Closed on school holidays
        if school_holiday == 1:
            df.at[idx, "open"] = 0
            continue

        # 3. Open if promo
        if promo == 1:
            df.at[idx, "open"] = 1
            continue

        # 4. Use weekday pattern for store
        reference = df[
            (df["unique_id"] == store_id) &
            (df["weekday"] == weekday) &
            (df["open"].notnull())
        ]

        if not reference.empty and reference["open"].mean() >= 0.5:
            df.at[idx, "open"] = 1
        else:
            df.at[idx, "open"] = 0

    df.drop(columns=["weekday"], inplace=True)
    return df


# checks if there is data missing in a dataframe
def report_missing_values(df, name="DataFrame"):
    """Report missing values in a dataframe."""
    total_missing = df.isnull().sum().sum()
    if total_missing > 0:
        print(f"\n🧾 Missing values in {name}:\n")
        print("Number of missing values per column:")
        print(df.isnull().sum())
        print(f"Total number of rows: {df.shape[0]}")


def check_expected_columns(df, expected_columns, name="DataFrame"):
    """Check if the expected columns are in the dataframe."""
    missing_cols = [col for col in expected_columns if col not in df.columns]
    if missing_cols:
        print(
            f"{name} is missing the following required columns: "
            f"{missing_cols}"
        )


# readin function
def readin_data(
    freq,
    sales_path="sales_data.csv",
    future_path="future_values.csv",
    metadata_path="metadata.csv"
):
    # 1. Sales Data
    # error message if the file was not found in the structure
    if not os.path.exists(sales_path):
        raise FileNotFoundError(f"Sales data file not found: {sales_path}")
    else:
        sales_data = pd.read_csv(
            sales_path,
            parse_dates=["date"],
        ).rename(columns={"store_id": "unique_id", "date": "ds", "sales": "y"})

        # Check if the expected columns are in the input csv file
        # otherwise error message
        check_expected_columns(
            sales_data,
            expected_columns=[
                "unique_id", "ds", "y", "customers", "open", "promo",
                "state_holiday", "school_holiday"
            ],
            name="sales_data"
        )
        # date convert
        sales_data["ds"] = pd.to_datetime(sales_data["ds"], errors="coerce")
        # fill gaps in the time series data with 0 since it is a sales
        # data set, but leave other features as NaN
        sales_data = fill_gaps(sales_data, freq=freq)
        # Fill only missing values in the target column 'y'
        sales_data['y'] = sales_data['y'].fillna(0)
        # convert the unique_id to a number (for that we delete "store_")
        sales_data["unique_id"] = (
            sales_data["unique_id"].str.extract(r"store_(\d+)").astype(int)
        )
        # Feature "customers" can't be available in the future
        sales_data = sales_data.drop(columns=["customers"])
        # if an opening time is not set this will automatically be filled
        if sales_data["open"].isnull().any():
            print(
                "Sales data has missing open values. This values are "
                "automatically filled"
            )
            sales_data = fill_missing_open_values(sales_data)
        '''
        Note:Similar mechanisms could also be created for the other columns.
        This is not necessary for the given data set, which is why it is omitted here
        and only output that something is missing. The user would then have to adjust this in the csv
        '''
        report_missing_values(sales_data, "Sales Data")

    # 2. Future Data
    if not os.path.exists(future_path):
        raise FileNotFoundError(f"Future values file not found: {future_path}")
    else:
        future_values = pd.read_csv(
            future_path,
            parse_dates=["date"],
        ).rename(columns={"store_id": "unique_id", "date": "ds"})

        # see above
        check_expected_columns(
            future_values,
            expected_columns=[
                "unique_id", "ds", "open", "promo", "state_holiday",
                "school_holiday", "customers"
            ],
            name="future_values"
        )
        # date-type convert
        future_values["ds"] = pd.to_datetime(future_values["ds"], errors="coerce")
        # fill gaps in the time series data
        future_values = fill_gaps(future_values, freq=freq)
        # unique id convert to number
        future_values["unique_id"] = (
            future_values["unique_id"].str.extract(r"store_(\d+)").astype(int)
        )
        # check for missing values in open
        if future_values["open"].isnull().any():
            print(
                "Future data has missing open values. This values are "
                "automatically filled"
            )
            future_values = fill_missing_open_values(future_values)
        # Feature "customers" can't be available in the future
        future_values = future_values.drop(columns=["customers"])
        # see comment above
        report_missing_values(future_values, "Future Data")

    # 3. Meta Data
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
    else:
        metadata = pd.read_csv(
            metadata_path,
        ).rename(columns={"store_id": "unique_id"})
        metadata["unique_id"] = metadata["unique_id"].str.extract(r"store_(\d+)").astype(int)

        # see comment above
        check_expected_columns(
            metadata,
            expected_columns=[
                "unique_id", "store_type", "assortment",
                "competition_distance"
            ],
            name="metadata"
        )

        # Clean up competition_distance
        # change to numeric value
        metadata["competition_distance"] = pd.to_numeric(
            metadata["competition_distance"], errors="coerce"
        )
        # fill empty/nan values with the median of competition_distance
        metadata["competition_distance"] = metadata["competition_distance"].fillna(
            metadata["competition_distance"].median()
        )
        # see comment above
        report_missing_values(metadata, "Meta Data")

    return sales_data, future_values, metadata


# LOWESS-based detrending
def _detrend(x, lo_frac=0.6, lo_delta=0.01, return_trend=False):
    """Detrend a time series using LOWESS."""
    lowess = sm.nonparametric.lowess
    observed = np.asanyarray(x).squeeze()
    trend = lowess(
        observed,
        np.arange(len(observed)),
        frac=lo_frac,
        delta=lo_delta * len(observed),
        return_sorted=False,
    )
    detrended = observed - trend
    return (detrended, trend) if return_trend else detrended


# Custom STL for seasonality (simplified)
class STL:
    """Custom STL decomposition for time series."""

    def __init__(self, seasonality_period):
        self.seasonality_period = seasonality_period

    def fit(self, series):
        observed = np.asanyarray(series).squeeze()
        if self.seasonality_period > len(observed):
            raise ValueError("Not enough data for given seasonality period.")

        # Detrend with LOWESS
        detrended, trend = _detrend(observed, return_trend=True)

        # Estimate seasonal component using simple averaging
        period = self.seasonality_period
        period_averages = np.array(
            [np.nanmean(detrended[i::period]) for i in range(period)]
        )
        period_averages -= np.mean(period_averages)
        seasonal = np.tile(
            period_averages, len(detrended) // period + 1
        )[:len(detrended)]

        # Residuals
        resid = detrended - seasonal

        return {
            "observed": series,
            "trend": pd.Series(trend, index=series.index),
            "seasonal": pd.Series(seasonal, index=series.index),
            "resid": pd.Series(resid, index=series.index)
        }


# Final TS properties function
def calculate_ts_properties(sales_data, periods=[7, 30, 365]):
    """Calculate time series properties for each store."""
    results = []

    for store_id, group in sales_data.groupby("unique_id"):
        df = group.set_index("ds").sort_index()
        store_result = {"unique_id": store_id}

        y = df["y"]

        # Use LOWESS to compute trend and residual
        try:
            detrended, trend = _detrend(y, return_trend=True)
            residual_var = np.var(y - trend)
            observed_var = np.var(y)
            trend_strength = max(0, 1 - residual_var / observed_var) if observed_var > 0 else 0
        except Exception:
            trend_strength = np.nan
            residual_var = np.nan

        store_result["trend_strength"] = trend_strength
        store_result["residual_variability"] = residual_var

        # Seasonality strength for each period
        for p in periods:
            if len(df) < 2 * p:
                store_result[f"seasonality_strength_p{p}"] = np.nan
                continue

            try:
                decomposer = STL(seasonality_period=p)
                result = decomposer.fit(y)
                detrended = result["observed"] - result["trend"]
                resid = result["resid"]

                detrended_var = np.var(detrended)
                resid_var = np.var(resid)
                seasonality_strength = (
                    max(0, 1 - resid_var / detrended_var)
                    if detrended_var > 0 else 0
                )

                store_result[f"seasonality_strength_p{p}"] = seasonality_strength
            except Exception:
                store_result[f"seasonality_strength_p{p}"] = np.nan

        results.append(store_result)

    return pd.DataFrame(results)


def assign_models_by_cluster(df_all):
    '''
    These three features capture key time series characteristics:
    - seasonality_strength_p7: strength of weekly seasonality
    - trend_strength: degree of trend in the series
    - residual_variability: variability that cannot be explained by trend or seasonality
    '''
    cols = ['seasonality_strength_p7', 'trend_strength', 'residual_variability']

    '''
    1. Split into training (1–99) and the rest
    - We want to perform clustering only on time series with unique_id between 1 and 99, because these are the ones we aim to forecast (df_cluster).
    - Clustering the entire dataset would introduce noise from in our case irrelevant series and could negatively affect the model selection.
    - After clustering, we search for similar time series outside this range (df_rest) to be able to train the RandomForest better
    '''
    df_cluster = df_all[df_all['unique_id'].between(1, 99)].copy()
    df_rest = df_all[~df_all['unique_id'].between(1, 99)].copy()

    '''
    2. Scale clustering subset
    Features are scaled to have zero mean and unit variance using StandardScaler.
    This is important because KMeans clustering is distance-based,
    and features with larger numeric ranges would otherwise dominate the clustering result.
    In our case, this would be the residual variability in particular, which would be weighted too heavily
    Scaling ensures that all features contribute equally to the distance calculation.
    Source: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
    '''
    scaler = StandardScaler()
    scaled_cluster = scaler.fit_transform(df_cluster[cols])

    '''
    3. Clustering
    - 2 clusters are created; rondom_state ensures that the same result always comes out with the same data
    - more clusters were tested, but 2 clusters have the highest "Silhouette Scores"
    - The KMeans algorithm groups data into k clusters by minimizing the within-cluster sum of squares (inertia), aiming for clusters with equal variance.
    Sources: 
    https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html
    https://scikit-learn.org/stable/modules/clustering.html#k-means
    '''
    kmeans = KMeans(n_clusters=2, random_state=42)
    df_cluster['cluster'] = kmeans.fit_predict(scaled_cluster)

    '''
    4. Identify RandomForest cluster
    Previous analyses have shown that there is a cluster with high residual variability and one with moderate residual variability
    - Very high residual variability (noisy and irregular patterns) 
    -- Classical models like ARIMA/ETS fail to capture such noise.
    -- Solution: Use Random Forest via MLForecast to leverage lag features and static exogenous variables.
    - ensemble is assigned to the other cluster
    -- Strong weekly seasonality, low trend, low variability
    -- Use of an Esamble model to capture the various patterns
    '''
    cluster_means = df_cluster.groupby('cluster')['residual_variability'].mean()
    rf_cluster = cluster_means.idxmax()
    cluster_model_map = {
        rf_cluster: 'RandomForest',
        cluster_means.idxmin(): 'Ensemble'
    }
    df_cluster['model_choice'] = df_cluster['cluster'].map(cluster_model_map)

    # 5. Evaluation of the clustering
    # Source:
    # https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html
    score = silhouette_score(scaled_cluster, df_cluster['cluster'])
    print(f"\nSilhouette Score: {score:.3f}")

    cluster_stats = df_cluster.groupby('cluster')[cols].agg(['mean'])
    cluster_stats = cluster_stats.swaplevel(axis=1).sort_index(axis=1)
    print("\nClusterstatistic (mean per Cluster):")
    print(tabulate(
        cluster_stats.round(3), headers="keys", tablefmt="fancy_grid"
    ))

    cluster_sizes = df_cluster['cluster'].value_counts().sort_index()
    print("\nNumber of time series per cluster:")
    print(tabulate(cluster_sizes.reset_index().rename(columns={'index': 'Cluster', 'cluster': 'Number'}), headers='keys',
                 tablefmt='fancy_grid'))

    '''
    6. Find similar to RandomForest (nearest neighbors)
    The RandomForest should receive more data for training in order to be able to make more accurate predictions.
    Therefore, we are now looking for the IDs outside of 1-99 which are similar to the data from RandomForest
    '''
    # again standardization see above
    scaled_rest = scaler.transform(df_rest[cols])

    # Coordinates of cluster center of RandomForest (rf_cluster)
    # e.g. [0.5, -0.3, 1.2]
    # we use this point to find similiar points
    rf_centroid = kmeans.cluster_centers_[rf_cluster]
    # Now we calculate the distance of the other points to this center point
    # square and take the sum of the 3 distances
    # (seasonality, trend, residual variability). This gives us the distance
    distances = ((scaled_rest - rf_centroid) ** 2).sum(axis=1)
    df_rest['distance_to_rf_cluster'] = distances

    # Initialize model_choice
    df_rest['model_choice'] = None

    # Define threshold: closest 15% to the RandomForest cluster centroid
    # 15 %: could of course also be chosen differently seems to us to be a
    # sensible size i.e. the 15 % with the smallest distance
    threshold = df_rest['distance_to_rf_cluster'].quantile(0.15)

    # Assign model based on quantile threshold
    df_rest.loc[
        df_rest['distance_to_rf_cluster'] < threshold, 'model_choice'
    ] = 'RandomForest'

    # Remove time series without model assignment, i.e. that were not
    # similar enough to the random forest
    df_rest = df_rest[df_rest['model_choice'].notna()]

    # Output for control
    print(
        f"\nThreshold (15% Quantile) for RandomForest similarity: "
        f"{threshold:.3f}"
    )
    print(
        f"Number of similar time series assigned to RandomForest in "
        f"df_rest: {(df_rest['model_choice'] == 'RandomForest').sum()}"
    )

    # Combine both parts
    df_combined = pd.concat([df_cluster, df_rest], ignore_index=True)

    return df_combined


# Function to inform user if model wasn't found
def notify_and_retrain_if_missing(model_path, uid=None, cv_results_df=None):
    """
    Return True if retraining is needed due to:
    - model file missing, or
    - ensemble weights/configuration missing (if uid and cv_results_df
      provided)
    """
    # 1. Check if model file exists
    if not os.path.exists(model_path):
        print(
            f"[INFO] Model file not found at '{model_path}'. Retraining "
            f"will be triggered."
        )
        return True

    # 2. Optional: check ensemble configuration
    if uid is not None and cv_results_df is not None:
        match = cv_results_df[
            (cv_results_df['unique_id'] == uid) &
            (cv_results_df['model'] == 'InverseMSE-Best3') &
            (cv_results_df['metric'] == 'mse')
        ]

        if match.empty or match.iloc[0]['ensemble_weights'].strip() == '':
            print(
                f"[INFO] Ensemble weights/config missing for UID {uid}. "
                f"Retraining will be triggered."
            )
            return True

    # No retraining needed
    return False


def rf_config(trial: optuna.Trial):
    """Define RandomForest hyperparameter search space."""
    return {
        'n_estimators':  trial.suggest_int('n_estimators', 500, 800, step=100),
        'max_features': trial.suggest_int('max_features', 3, 5),
        'min_samples_leaf': trial.suggest_int('min_samples_leaf', 8, 12),
        'max_depth': trial.suggest_int('max_depth', 5, 20),
    }


def rf_init_config(trial: optuna.Trial):
    """
    Dynamically determine which input features are used for model training.

    This allows us to test different combinations:
    1. "all_lags" & "all_date_features" defines what is to be tested
    2. "lags" and "date_features" has a loop which randomly determines
       which features are used by true and false
    3. lag transform always used
    4. Return of the currently selected feature
    """
    all_lags = [1, 2, 3, 7, 14, 21, 28, 90, 365]
    lags = [
        lag for lag in all_lags
        if trial.suggest_categorical(f"use_lag_{lag}", [True, False])
    ]

    all_date_features = [
        'dayofweek', 'day', 'week', 'month', 'quarter', 'year',
        'is_month_end', 'is_month_start'
    ]
    date_features = [
        feat for feat in all_date_features
        if trial.suggest_categorical(f"use_date_feature_{feat}", [True, False])
    ]

    lag_transforms = {
        1: [RollingMean(1)],
        3: [RollingMean(3)],
        7: [RollingMean(7)],
        14: [RollingMean(14)],
    }

    return {
        'lags': lags,
        'date_features': date_features,
        'target_transforms': [],
        'lag_transforms': lag_transforms
    }


def mse_trial(df, train_df):
    """
    Objective function for Optuna to optimize a forecasting model.

    It calculates how well or poorly a model performs.
    """
    return ufl.mse(df, models=["model"])["model"].mean()


def rf_fit_config(trial: optuna.Trial):
    """
    Fit config enables static features to be passed in the test.

    Source:
    https://nixtlaverse.nixtla.io/mlforecast/docs/how-to-guides/hyperparameter_optimization.html
    """
    return {
        'static_features': [
            "store_type", "assortment", "competition_distance"
        ]
    }


def optimization_random_forest(rf_data, freq, n_windows, h):
    """
    Optimize RandomForest hyperparameters using Optuna.

    - Test is performed 100 times, which means a long runtime but only
      needs to be performed once with new data
    - Note:
      - This test method tries 100 different things.
      - The results are slightly different each time, as there is no
        fixed scheme for testing.
      - However, the high number of 100 is intended to ensure that the
        result is always almost optimal
    """

    rf_tuned = AutoModel(
        model=RandomForestRegressor(),
        config=rf_config,
    )

    tuned_rf_forecast = AutoMLForecast(
        models={'rf_tuned': rf_tuned},
        freq= freq,
        init_config=rf_init_config,
        fit_config=rf_fit_config
    ).fit(
        df=rf_data,
        id_col='unique_id',
        time_col='ds',
        target_col='y',
        n_windows=n_windows,
        h=h,
        num_samples=100,
        loss=mse_trial
    )

    # -------------------- Output Results --------------------
    study = tuned_rf_forecast.results_['rf_tuned']
    print("\nBest trial:")
    print(study.best_trial)

    print("\nBest params:")
    print(study.best_params)

    # Get lags and date_features for later
    config = study.best_trial.user_attrs['config']

    return (
        config['model_params'],
        config['mlf_init_params']['lags'],
        config['mlf_init_params']['date_features'],
        config['mlf_init_params']['lag_transforms']
    )


def feature_importance(
    rf_data, fcst, best_params, lags, date_features, lag_transforms
):
    """Calculate feature importance for the RandomForest model."""
    # Define the size of the evaluation window
    # (last X rows will be used for validation)
    eval_size = 500
    train_data = rf_data.iloc[:-eval_size].copy()

    # Define static features that don't change over time
    static_features = ["store_type", "assortment", "competition_distance"]

    # Fit the forecasting model
    fcst.fit(train_data, static_features=static_features)

    # Preprocess the full dataset to extract features
    features_data = fcst.preprocess(rf_data, static_features=static_features)

    # Select the last eval_size rows for validation
    eval = features_data.iloc[-eval_size:].copy()

    # Separate features (X) and target (y)
    X = eval.drop(['y', 'ds', 'unique_id'], axis=1)
    y = eval['y']

    model_rf = list(fcst.models_.values())[0]

    # Compute permutation importance on the evaluation data
    # Repeat the permutation 10 times for stability
    perm_importance = permutation_importance(
        model_rf,
        X,
        y,
        scoring='neg_mean_squared_error',
        n_repeats=10,
        random_state=42
    )

    # Sort the features by their importance (descending)
    sorted_idx = perm_importance.importances_mean.argsort()[::-1]
    features = np.array(X.columns)[sorted_idx]
    importances = perm_importance.importances_mean[sorted_idx]

    # Only those with importance > 0
    relevant_features = features[importances > 0]
    print(f"relevant features: {relevant_features}")

    return list(relevant_features)


def aggregate_forecast_to_weekly(
    input_path='combined_forecasts.csv',
    output_path='weekly_forecast.csv'
):
    """Aggregate daily forecasts to weekly forecasts."""
    # Load forecast
    df = pd.read_csv(input_path)
    df['ds'] = pd.to_datetime(df['ds'])

    # Merge forecasts into single column y
    df['y'] = df['RandomForestRegressor'].fillna(df['ensemble'])

    # Remove rows without any forecast
    df = df[['unique_id', 'ds', 'y']].dropna()

    # Assign week number
    df['week'] = ((df['ds'] - df['ds'].min()).dt.days // 7) + 1

    # Aggregate to weekly forecast
    weekly = (
        df.groupby(['unique_id', 'week'])
        .agg({'y': 'sum'})
        .reset_index()
    )

    # Map week number back to first day of that week
    week_start = df.groupby('week')['ds'].min().reset_index().rename(columns={'ds': 'week_start'})
    weekly = weekly.merge(week_start, on='week', how='left')

    # Final Nixtla-format output
    result = weekly[['unique_id', 'week_start', 'y']].rename(
        columns={'week_start': 'ds'}
    )
    result = result.sort_values(['unique_id', 'ds'])

    # Save to CSV
    result.to_csv(output_path, index=False)
    print(f"[INFO] Weekly forecast saved to {output_path}")

    # Compute total forecast for weeks 1–8
    total_next_8_weeks = weekly[weekly['week'] <= 8]['y'].sum()
    print(
        f"[INFO] Total forecasted sales (units) across all stores in the "
        f"next 8 weeks: {total_next_8_weeks:,.0f}"
    )

    return result


def check_all_models_accuracy_degradation(
    cv_results_path="cv_results_summary.csv",
    threshold_path="cv_thresholds.csv",
    delta=0.10
):
    """
    Check all models in the current evaluation file against stored MSE
    thresholds.

    Parameters:
        cv_results_path (str): path to new evaluation results
        threshold_path (str): path to baseline MSE thresholds
        delta (float): relative increase (e.g. 0.10 = 10%) to consider as
                       degradation
    """
    if not os.path.exists(cv_results_path):
        print(
            f"[ERROR] Cannot find current evaluation file at "
            f"'{cv_results_path}'"
        )
        return
    if not os.path.exists(threshold_path):
        print(
            f"[INFO] No threshold file found at '{threshold_path}'. "
            f"Skipping degradation checks."
        )
        return

    # Load current and baseline
    new_df = pd.read_csv(cv_results_path)
    old_df = pd.read_csv(threshold_path)

    # Filter MSE only
    new_mse = new_df[new_df['metric'] == 'mse']
    old_mse = old_df[old_df['mse'].notna()]

    # Check per model
    for model in new_mse['model'].unique():
        new_model = new_mse[new_mse['model'] == model]
        old_model = old_mse[old_mse['model'] == model]

        if old_model.empty:
            print(f"[INFO] No baseline MSE found for model '{model}'. Skipping.")
            continue

        # Merge on unique_id
        merged = new_model.merge(
            old_model[['unique_id', 'mse']],
            on='unique_id',
            how='inner',
            suffixes=('_new', '_old')
        )

        # Calculate % increase
        merged['delta_pct'] = (merged['value'] - merged['mse']) / merged['mse']
        degraded = merged[merged['delta_pct'] > delta]

        # Rename columns for clarity
        degraded = degraded.rename(
            columns={'value': 'MSE-Model', 'mse': 'MSE-Baseline'}
        )

        if not degraded.empty:
            degraded_uids = degraded['unique_id'].tolist()
            print(
                f"\n[Warning] Model: '{model}' — Accuracy drop detected "
                f"for {len(degraded)} series."
            )
            print("Affected unique_ids:", degraded_uids)
            print(
                degraded[[
                    'unique_id', 'MSE-Baseline', 'MSE-Model', 'delta_pct'
                ]].round(4)
            )
            print(
                "Please review the model or consult the data science "
                "team.\n"
            )