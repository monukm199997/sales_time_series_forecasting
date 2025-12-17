# app/models/train_models.py
import os
import re
import joblib
import numpy as np
import pandas as pd
from prophet import Prophet
from tqdm import tqdm

from app.utils.db import fetch_recent_sales
from app.utils.data_cleaning import basic_cleaning, prepare_item
from typing import Dict
import warnings
warnings.filterwarnings("ignore", message="Importing plotly failed")

# Config
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS_DIR = os.path.join(BASE_DIR, "data", "models", "items")
MASTER_MODEL_PATH = os.path.join(BASE_DIR, "data", "master_models.pkl")
os.makedirs(MODELS_DIR, exist_ok=True)


def safe_filename(name: str) -> str:
    return re.sub(r'[\\/*?:"<>| ]+', "_", name).strip("_").lower()


def classify_item_behavior(df: pd.DataFrame, threshold_sparse=0.3) -> pd.DataFrame:
    item_stats = []
    for item, gdf in df.groupby("item_name"):
        gdf = gdf.sort_values("ds")
        days = (gdf["ds"].max() - gdf["ds"].min()).days + 1
        active_days = gdf[gdf["y"] > 0].shape[0]
        density = active_days / days if days > 0 else 0
        monthly_sum = gdf.set_index("ds").resample("M")["y"].sum().fillna(0)
        seasonality_strength = monthly_sum.std() / (monthly_sum.mean() + 1e-9)
        if density < threshold_sparse:
            typ = "sparse"
        elif seasonality_strength > 0.5:
            typ = "seasonal"
        else:
            typ = "stable"
        item_stats.append((item, typ))
    return pd.DataFrame(item_stats, columns=["item_name", "type"])


def croston_forecast(series, alpha=0.1, forecast_horizon=30):
    series = np.array(series)
    if len(series) == 0:
        return np.zeros(forecast_horizon)
    demand_idx = np.where(series > 0)[0]
    if len(demand_idx) == 0:
        return np.zeros(forecast_horizon)
    demand = series[demand_idx]
    intervals = np.diff(demand_idx) if len(demand_idx) > 1 else np.array([1])
    avg_demand = demand.mean()
    avg_interval = intervals.mean() if len(intervals) else 1
    forecast_value = avg_demand / max(avg_interval, 1)
    return np.repeat(forecast_value, forecast_horizon)


def forecast_itemwise(df_raw, periods=30, save_models=True, use_saved=False):
    df = basic_cleaning(df_raw)
    # Add item_category if missing
    if "item_category" not in df.columns:
        df["item_category"] = "unknown"
    company = prepare_item(df)

    os.makedirs(MODELS_DIR, exist_ok=True)
    results = []
    master_dict = {}

    # Step 1. Ensure datetime
    company["ds"] = pd.to_datetime(company["ds"])

    # Step 2. Classify item behavior
    item_types = classify_item_behavior(company)
    company = company.merge(item_types, on="item_name", how="left")

    # Step 3. Loop through each item
    for item, gdf in tqdm(company.groupby("item_name"), desc="Forecasting Items"):
        gdf = gdf.sort_values("ds").copy()
        item_type = gdf["type"].iloc[0]
        if len(gdf) < 3:
            continue

        # --- Spike smoothing ---
        q_low, q_high = gdf["y"].quantile([0.05, 0.95])
        gdf["y"] = gdf["y"].clip(q_low, q_high)
        if item_type != "sparse" and len(gdf) > 7:
            gdf["y"] = gdf["y"].rolling(window=7, center=True, min_periods=1).median()

        # --- Determine frequency based on history ---
        history_days = (gdf["ds"].max() - gdf["ds"].min()).days
        history_months = history_days / 30.44
        if item_type == "sparse":
            model_freq = "W"  # weekly forecast horizon for sparse
        elif item_type == "seasonal":
            if history_months >= 24:
                model_freq = "M"
            elif history_days >= 365:
                model_freq = "W"
            else:
                model_freq = "D"
        else:
            model_freq = "D"

        safe_name = safe_filename(item)
        model_path = os.path.join(MODELS_DIR, f"{safe_name}_{model_freq}.pkl")

        # --- Handle Sparse Items with Croston ---
        if item_type == "sparse":
            weekly = gdf.set_index("ds").resample("W")["y"].sum().reset_index()
            y_forecast = croston_forecast(weekly["y"], forecast_horizon=periods)
            future_dates = pd.date_range(
                weekly["ds"].max() + pd.Timedelta(1, "W"),
                periods=periods,
                freq="W"
            )
            results.append(pd.DataFrame({
                "ds": future_dates,
                "yhat": y_forecast,
                "item_name": item,
                "type": item_type
            }))
            continue

        # --- Aggregate for weekly/monthly models ---
        if model_freq in ["W", "M"]:
            train_df = gdf.set_index("ds").resample(model_freq)["y"].sum().reset_index()
        else:
            train_df = gdf[["ds", "y"]].copy()

        # --- Train Prophet ---
        model = None
        if use_saved and os.path.exists(model_path):
            try:
                model = joblib.load(model_path)
                print(f"Loaded saved model: {item}")
            except Exception:
                model = None

        if model is None:
            train_df["y"] = np.log1p(train_df["y"])
            model = Prophet(
                seasonality_mode="multiplicative",
                changepoint_prior_scale=0.1,
                weekly_seasonality=(model_freq == "D"),
                yearly_seasonality=True
            )
            model.add_seasonality(name="monthly", period=30.5, fourier_order=5)
            if model_freq == "M":
                model.add_seasonality(name="quarterly", period=91.25, fourier_order=7)

            model.fit(train_df)
            if save_models:
                joblib.dump(model, model_path)
                master_dict[item] = {"path": model_path, "safe_name": safe_name}

        # --- Forecast Future ---
        global_last = company["ds"].max()
        if model_freq == "D":
            future = model.make_future_dataframe(periods=periods, freq="D", include_history=False)
        else:
            future_dates = pd.date_range(
                global_last + pd.Timedelta(1, unit=model_freq[0]),
                periods=periods,
                freq=model_freq
            )
            future = pd.DataFrame({"ds": future_dates})

        forecast = model.predict(future)
        forecast["yhat"] = np.expm1(forecast["yhat"]).clip(lower=0)
        forecast["item_name"] = item
        forecast["type"] = item_type
        forecast["freq_used"] = model_freq
        results.append(forecast[["ds", "yhat", "item_name", "type", "freq_used"]])

    # --- Combine All Results ---
    all_results = pd.concat(results, ignore_index=True) if results else pd.DataFrame()

    # --- Save Master Model Index ---
    if save_models and master_dict:
        joblib.dump(master_dict, MASTER_MODEL_PATH)

    # --- Produce aggregated weekly/monthly versions ---
    if not all_results.empty:
        all_results["ds"] = pd.to_datetime(all_results["ds"])
        weekly_forecast = (
            all_results.groupby(["item_name", "type", pd.Grouper(key="ds", freq="W")])["yhat"]
            .sum().reset_index()
        )
        monthly_forecast = (
            all_results.groupby(["item_name", "type", pd.Grouper(key="ds", freq="ME")])["yhat"]
            .sum().reset_index()
        )
    else:
        weekly_forecast = monthly_forecast = pd.DataFrame()

    # Save forecasts to CSV files
    if not all_results.empty:
        all_results.to_csv(os.path.join(BASE_DIR, "data", "daily_forecast.csv"), index=False)
        weekly_forecast.to_csv(os.path.join(BASE_DIR, "data", "weekly_forecast.csv"), index=False)
        monthly_forecast.to_csv(os.path.join(BASE_DIR, "data", "monthly_forecast.csv"), index=False)
        print("Forecasts saved to CSV files.")

    return {
        "daily": all_results,
        "weekly": weekly_forecast,
        "monthly": monthly_forecast
    }


if __name__ == "__main__":
    raw = fetch_recent_sales(years=2)
    out = forecast_itemwise(raw, periods=365, save_models=True, use_saved=False)  # 1 year
    print("Forecast finished. sample:", out["daily"].head())
