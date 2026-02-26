# -------------------- Standard Library Imports --------------------
import os

# -------------------- Third-Party Imports --------------------
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

# Forecasting models and evaluation
from statsforecast import StatsForecast
from statsforecast.models import (
    AutoARIMA,
    AutoETS,
    Naive,
    RandomWalkWithDrift,
    SeasonalNaive,
    SeasonalWindowAverage,
    WindowAverage
)

# Forecast evaluation and metrics
from utilsforecast import losses as ufl
from utilsforecast.evaluation import evaluate
from utilsforecast.losses import mape, mse

# Machine learning forecasting
from mlforecast import MLForecast

# -------------------- Local Application Imports --------------------
from forecasting_utils import (
    readin_data,
    calculate_ts_properties,
    assign_models_by_cluster,
    optimization_random_forest,
    feature_importance,
    notify_and_retrain_if_missing,
    aggregate_forecast_to_weekly,
    check_all_models_accuracy_degradation
)

# ----------- INPUT ---------- #
# Set to False to skip training and reuse saved models (saves time)
RETRAIN_MODELS = False
MODEL_SAVE_PATH = 'saved_models'

# Forecasting parameters
'''
We have decided to forecast daily and only then extrapolate,
as important forecast features such as opening hours, promotions etc.
are diluted by an aggregation on a weekly basis'''

h = 56
step_size = 56
n_windows = 7
freq = 'D'
# --------------------------- #


def main(RETRAIN_MODELS, MODEL_SAVE_PATH, h, step_size, n_windows, freq):
    os.makedirs(MODEL_SAVE_PATH, exist_ok=True)

    # -------------------- Data preperations --------------------
    '''
    Read in data. Default input:
    sales_path="sales_data.csv",
    future_path="future_values.csv",
    metadata_path="metadata.csv"
    But it would also be possible to specify something else in this order
    Note: Formatting, e.g. converting store_id to unique_id, also takes place in the function
    '''
    sales_data, future_values, metadata = readin_data()

    # Calculate for each time series: seasonality, trend, residual reliability
    seasonality_df = calculate_ts_properties(sales_data, periods=[7])
    filtered = seasonality_df.copy()

    ''' 
    Clustering the data
    ** Why do we use clustering? **
    1. In our data analysis, we found that we have very different data.
    This means that we cannot simply apply one model to all time series (this also was already stated in the task).
    2. We wanted to use different models and categorize the time series.
    We decided to form clusters for that so that we don't just randomly determine where to subdivide.
    3. This means that our subdivision is based on a mathematical approach and can also be applied to other time series,
     which makes it possible to reuse the code.
    '''
    filtered = assign_models_by_cluster(filtered)

    # collect results
    results = {}

    # -------------------- Cluster 0: RandomForest --------------------
    cluster0_forecasts = []

    # -- Preparation for forecast --
    # 1. merge of metadata to use it for the forecast
    # exogenous features that can help to better understand the data
    merge_sales_meta = pd.merge(sales_data, metadata, on="unique_id", how="left")

    # 2. Add cluster assignment based on unique_id
    merge_sales_meta = merge_sales_meta.merge(filtered[['unique_id', 'model_choice']], on="unique_id", how="left")

    # 4. Coding categorical variables
    # Conversion of categorical (non-numerical) columns into numerical values
    # in order to be able to use them further on
    for col in ['store_type', 'assortment', 'state_holiday']:
        merge_sales_meta[col] = (
            merge_sales_meta[col].astype('category').cat.codes
        )

    # 5. Filter so that we only have data for RandomForest
    rf_data = (
        merge_sales_meta[merge_sales_meta['model_choice'] == 'RandomForest']
        .copy()
    )

    # 6. remove not necassary columns
    # Remove model selection column so that it is not used as a feature
    rf_data = rf_data.drop(columns=["model_choice"], errors="ignore")

    rf_model_path = os.path.join(MODEL_SAVE_PATH, 'random_forest.pkl')

    '''
    So that it is not necessary to train the Random Forest every time,
    an option is built in here. If RETRAIN_MODELS = True or there is no model yet,
    the randomForest is recreated, optimized and evaluated.
    Otherwise it is also possible to simply use the existing already trained model (RETRAIN_MODELS=False)
    '''
    if RETRAIN_MODELS or notify_and_retrain_if_missing(rf_model_path):
        print("RandomForest Training started")

        # RandomForest optimization
        # (see function in file, there is a detailed describtion)
        model_params, lags, date_features, lag_transforms = (
            optimization_random_forest(rf_data, freq, n_windows, h)
        )

        # training with optimized parameters
        ml_model = RandomForestRegressor(
            **model_params,
            random_state=42
        )

        mlforecast = MLForecast(
            models=[ml_model],
            lags=lags,
            date_features=date_features,
            target_transforms=[],
            lag_transforms=lag_transforms,
            freq='D'
        )

        # Which features are important for the model?
        # Detailed describtion by function
        relevant_features = feature_importance(rf_data, mlforecast, model_params, lags, date_features, lag_transforms)
        ''' we only want to take over the important columns for the training (see function above),
         therefore we only take over these for the final training
         we also have to check if relevant_feature is in rf_data, because
         e.g. an relevant_feature can be lag_1, but that isn't a column in rf_data'''
        cols_to_keep = ['unique_id', 'ds', 'y'] + [f for f in relevant_features if f in rf_data.columns]
        rf_data = rf_data[cols_to_keep]
        '''also future_values should only have the relevant columns.
         We cannot use the same code here as above because future_values
         as different columns than rf_data and otherwise errors may occur'''
        available_cols = [col for col in cols_to_keep if col in future_values.columns]
        future_values_filtered = future_values[available_cols]

        # creation of new models
        # The parameters are not optimized again here
        # (optimization_random_forest), as the expected improvement is
        # minimal and is disproportionate to the runtime
        ml_model = RandomForestRegressor(
            **model_params,
            random_state=42
        )

        mlforecast = MLForecast(
            models=[ml_model],
            lags=lags,
            date_features=date_features,
            target_transforms=[],
            lag_transforms=lag_transforms,
            freq='D'
        )

        mlforecast.fit(
            df=rf_data,
            id_col='unique_id',
            time_col='ds',
            target_col='y',
            static_features=[
                "store_type", "assortment", "competition_distance"
            ],
        )
        '''In addition to the model, it is also important to save the relevant columns here, 
        as these must also be filtered if the model is not retrained'''
        joblib.dump({
            'model': mlforecast,
            'relevant_features': relevant_features
        }, rf_model_path)

        print("RandomForest Training finished")
    else:
        '''if no new training takes place, the model is read out and the relevant features
        from the training (see above and function) and data are prepared accordingly'''
        loaded_obj = joblib.load(rf_model_path)
        mlforecast = loaded_obj['model']
        relevant_features = loaded_obj['relevant_features']
        cols_to_keep = (
            ['unique_id', 'ds', 'y'] +
            [f for f in relevant_features if f in rf_data.columns]
        )
        rf_data = rf_data[cols_to_keep]
        available_cols = [
            col for col in cols_to_keep if col in future_values.columns
        ]
        future_values_filtered = future_values[available_cols]

    # Forecast for RandomForestRegressor
    future_forecast_rf = mlforecast.predict(
        h=h,
        X_df=future_values_filtered,
    )

    # sort out id's above 99, because we don't need them for our forecast.
    # But we had to predict them because we want to train our model with
    # all the data
    cluster0_forecasts = [
        future_forecast_rf[future_forecast_rf["unique_id"].between(1, 99)]
    ]

    # cross-validation only for unique_id 1 to 99
    rf_eval_data = rf_data[rf_data["unique_id"].between(1, 99)]

    # Always evaluate the model on new data, even if it wasn't retrained,
    # to monitor performance degradation over time.
    cv_ml = mlforecast.cross_validation(
        df=rf_eval_data[['unique_id', 'ds', 'y']],
        h=h,
        step_size=step_size,
        n_windows=n_windows
    )

    # Evaluate metrics
    ml_metrics = evaluate(
        df=cv_ml.drop(columns=["cutoff"]),
        metrics=[mape, mse],
    )

    # Add required metadata columns
    rf_metrics = ml_metrics.copy()
    rf_metrics = rf_metrics.melt(
        id_vars=['unique_id', 'metric'],
        var_name='model',
        value_name='value'
    )
    rf_metrics['model_group'] = 'RandomForest'
    rf_metrics['ensemble_models'] = ''
    rf_metrics['ensemble_weights'] = ''

    # Save to results dict
    results['RandomForest'] = rf_metrics

    print("RandomForest Cross Validation finished")

    # Final forecast
    if cluster0_forecasts:
        fcst_cluster0 = pd.concat(cluster0_forecasts, axis=0)
    else:
        fcst_cluster0 = pd.DataFrame(
            columns=['unique_id', 'ds', 'random_forest']
        )

    # -------------------- Cluster 1: InverseMSE-Best3 Ensemble --------------------

    filtered = merge_sales_meta[
        (merge_sales_meta['model_choice'] != 'RandomForest') &
        (merge_sales_meta['unique_id'].between(1, 99))
    ].copy()

    base_models = [
        Naive(),
        WindowAverage(window_size=7),
        RandomWalkWithDrift(),
        AutoARIMA(season_length=7),
        AutoETS(season_length=7),
        SeasonalNaive(season_length=7),
        SeasonalWindowAverage(season_length=7, window_size=3)
    ]

    cluster1_ids = (
        filtered[filtered['model_choice'] == 'Ensemble']['unique_id'].unique()
    )
    cluster1_data = filtered[filtered['unique_id'].isin(cluster1_ids)]

    cluster1_forecasts = []
    ensemble_eval = []
    ensemble_structure = []

    for uid in cluster1_ids:
        df_uid = (
            cluster1_data[cluster1_data['unique_id'] == uid]
            [['unique_id', 'ds', 'y']]
        )

        # --- Step 1: Cross-validate all base models ---
        sf_all = StatsForecast(models=base_models, freq=freq)
        cv_df = sf_all.cross_validation(
            df=df_uid, h=h, step_size=step_size, n_windows=n_windows
        )

        # --- Step 2: Evaluate base models (MSE) ---
        metrics = evaluate(cv_df.drop(columns={'cutoff'}), metrics=[ufl.mse])
        metrics = metrics[metrics.metric == 'mse'].drop('metric', axis=1)
        metrics = metrics.melt(
            id_vars='unique_id', var_name='method', value_name='metric'
        )
        metrics = metrics.sort_values('metric')

        # --- Step 3: Compute InverseMSE-Best3 weights ---
        top_n = min(3, len(metrics))
        inverse = 1.0 / metrics['metric'][:top_n]
        metrics['weight'] = 0.0
        metrics.iloc[
            :top_n, metrics.columns.get_loc('weight')
        ] = inverse / inverse.sum()
        weights_df = metrics[['unique_id', 'method', 'weight']]
        filtered_weights_df = weights_df[weights_df['weight'] > 0]

        # --- Step 4: Forecast using top-N models only ---
        top_methods = filtered_weights_df['method'].tolist()
        top_models = [
            m for m in base_models if m.__class__.__name__ in top_methods
        ]

        sf = StatsForecast(models=top_models, freq=freq)
        fc_df = sf.forecast(df=df_uid, h=h)

        # --- Step 5: Forecasts to long format for CV ---
        forecasts_long = cv_df.melt(
            id_vars=['unique_id', 'ds', 'cutoff'],
            var_name='method',
            value_name='fc'
        )

        # --- Step 6: Weighted ensemble for CV ---
        ensemble_cv = forecasts_long.merge(
            weights_df, on=['unique_id', 'method'], how='left'
        )
        ensemble_cv['weighted_fc'] = ensemble_cv['fc'] * ensemble_cv['weight']
        ensemble_cv = (
            ensemble_cv.groupby(['unique_id', 'ds', 'cutoff'])
            .agg(y_hat=('weighted_fc', 'sum'))
            .reset_index()
        )

        # --- Step 7: Merge with ground truth ---
        truth = cv_df[['unique_id', 'ds', 'cutoff', 'y']]
        joined = truth.merge(ensemble_cv, on=['unique_id', 'ds', 'cutoff'])
        ensemble_eval.append(joined)

        # --- Step 8: Store final weights and models ---
        ensemble_structure.append({
            'unique_id': uid,
            'ensemble_models': ','.join(filtered_weights_df['method']),
            'ensemble_weights': ','.join(
                filtered_weights_df['weight'].round(4).astype(str)
            )
        })

        # --- Step 9: Apply weights to final forecast ---
        fc_long = fc_df.melt(
            id_vars=['unique_id', 'ds'], var_name='method', value_name='fc'
        )
        ensemble_fc = fc_long.merge(
            filtered_weights_df, on=['unique_id', 'method'], how='left'
        )
        ensemble_fc['weighted_fc'] = ensemble_fc['fc'] * ensemble_fc['weight']
        ensemble_fc = (
            ensemble_fc.groupby(['unique_id', 'ds'])
            .agg(ensemble=('weighted_fc', 'sum'))
            .reset_index()
        )
        cluster1_forecasts.append(ensemble_fc)

        print(
            f"[INFO] Ensemble forecast for UID {uid} completed with "
            f"models: {', '.join(top_methods)}"
        )

    # --- Final evaluation ---
    ensemble_eval_df = pd.concat(ensemble_eval).reset_index(drop=True)
    eval_df = ensemble_eval_df.rename(columns={'y_hat': 'value'})

    ensemble_metrics = evaluate(
        df=eval_df.drop(columns=['cutoff']),
        metrics=[ufl.mse, ufl.mape]
    )
    ensemble_metrics['model'] = 'InverseMSE-Best3'
    ensemble_metrics['model_group'] = 'Ensemble'

    # Merge with structure
    ensemble_structure_df = pd.DataFrame(ensemble_structure)
    ensemble_results = ensemble_metrics.merge(
        ensemble_structure_df, on='unique_id', how='left'
    )
    results['Ensemble'] = ensemble_results

    print("[INFO] Ensemble evaluation completed.")

    # --- Final forecast output ---
    if cluster1_forecasts:
        fcst_cluster1 = pd.concat(cluster1_forecasts, axis=0)
    else:
        fcst_cluster1 = pd.DataFrame(columns=['unique_id', 'ds', 'ensemble'])


    # -------------------- Save Results --------------------

    # Cross-validate results
    cv_results_df = pd.concat(results.values(), ignore_index=True)
    cv_results_df[
        ['unique_id', 'metric', 'value', 'model', 'model_group',
         'ensemble_models', 'ensemble_weights']
    ].to_csv("cv_results_summary.csv", index=False)

    # Forecast results
    # Merge all cluster forecasts on unique_id and ds
    forecast_merged = fcst_cluster0.merge(
        fcst_cluster1, on=['unique_id', 'ds'], how='outer'
    )

    # Clip negative forecasts to zero
    forecast_cols = forecast_merged.columns.difference(['unique_id', 'ds'])
    forecast_merged[forecast_cols] = forecast_merged[forecast_cols].clip(lower=0)

    # Save combined forecast
    forecast_merged.to_csv("combined_forecasts.csv", index=False)

    print(
        "[INFO] Forecasting completed. Results saved to "
        "'combined_forecasts.csv' and 'cv_results_summary.csv'."
    )

    aggregate_forecast_to_weekly()

    check_all_models_accuracy_degradation()


if __name__ == "__main__":
    main(RETRAIN_MODELS, MODEL_SAVE_PATH, h, step_size, n_windows, freq)

