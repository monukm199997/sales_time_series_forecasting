#!/usr/bin/env python3
"""
Script to run model training
"""
from app.models.train_models import forecast_itemwise
from app.utils.db import fetch_recent_sales

if __name__ == "__main__":
    print("Fetching recent sales data...")
    raw = fetch_recent_sales(years=2)

    print("Starting model training...")
    out = forecast_itemwise(raw, periods=365, save_models=True, use_saved=False)

    print("Training completed!")
    print(f"Daily forecasts: {len(out['daily'])} records")
    print(f"Weekly forecasts: {len(out['weekly'])} records")
    print(f"Monthly forecasts: {len(out['monthly'])} records")