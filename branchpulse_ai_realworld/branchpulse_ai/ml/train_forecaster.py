"""
ML Wait-Time & Load Forecaster Training Script
Trains an XGBoost (or GradientBoosting fallback) model on historical branch visit logs
and saves the model + feature importances for explainable AI.
"""

import os
import json
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "ml", "artifacts")
os.makedirs(MODEL_DIR, exist_ok=True)


def train():
    visits_path = os.path.join(DATA_DIR, "branch_visits_tokens.csv")
    roster_path = os.path.join(DATA_DIR, "staff_rosters.csv")
    if not os.path.exists(visits_path):
        raise FileNotFoundError("Run ml/generate_data.py first.")

    visits = pd.read_csv(visits_path)
    roster = pd.read_csv(roster_path)

    visits["dt"] = pd.to_datetime(visits["arrival_time"])
    visits["date"] = visits["dt"].dt.strftime("%Y-%m-%d")
    visits["day_of_week"] = visits["dt"].dt.dayofweek
    visits["is_month_start"] = (visits["dt"].dt.day <= 5).astype(int)

    active_staff = (
        roster[roster["status"] == "Active"]
        .groupby(["branch_id", "date"])
        .size()
        .reset_index(name="active_staff")
    )

    hourly = (
        visits.groupby(["branch_id", "date", "hour", "day_of_week", "is_month_start"])
        .agg(
            footfall=("token_id", "count"),
            appt_count=("is_appointment", "sum"),
            digital_share=("is_digitally_resolvable", "mean"),
            avg_wait=("wait_minutes", "mean"),
        )
        .reset_index()
        .merge(active_staff, on=["branch_id", "date"], how="left")
    )
    hourly["active_staff"] = hourly["active_staff"].fillna(4)

    features = ["hour", "day_of_week", "is_month_start", "footfall", "appt_count", "digital_share", "active_staff"]
    X = hourly[features]
    y = hourly["avg_wait"]

    try:
        from xgboost import XGBRegressor
        import joblib
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import mean_absolute_error

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = XGBRegressor(n_estimators=120, max_depth=4, learning_rate=0.08, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mae = round(float(mean_absolute_error(y_test, preds)), 2)

        joblib.dump(model, os.path.join(MODEL_DIR, "wait_forecaster.joblib"))
        importances = dict(zip(features, [round(float(v), 4) for v in model.feature_importances_]))
        metrics = {"model_type": "XGBRegressor", "mae_minutes": mae, "feature_importances": importances}
        with open(os.path.join(MODEL_DIR, "model_metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"Trained XGBRegressor | Test MAE: {mae} min | Saved to {MODEL_DIR}")
    except ImportError as e:
        print(f"Optional ML packages not installed ({e}). Install requirements.txt to train XGBoost.")


if __name__ == "__main__":
    train()
