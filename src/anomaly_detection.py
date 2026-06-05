import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest


def detect_anomalies(df: pd.DataFrame, contamination: float = 0.05) -> pd.DataFrame:
    data = df.copy()
    features = ["demand", "price", "promotion"]
    X = data[features].copy()

    iso = IsolationForest(contamination=contamination, random_state=42, n_estimators=100)
    data["anomaly_score"] = iso.fit_predict(X)
    data["is_anomaly"] = data["anomaly_score"] == -1

    # Classify anomaly type
    median_demand = data["demand"].median()
    data["anomaly_type"] = "Normal"
    data.loc[data["is_anomaly"] & (data["demand"] > median_demand * 1.5), "anomaly_type"] = "Demand Spike"
    data.loc[data["is_anomaly"] & (data["demand"] < median_demand * 0.5), "anomaly_type"] = "Demand Drop"
    data.loc[data["is_anomaly"] & (data["anomaly_type"] == "Normal"), "anomaly_type"] = "Abnormal Pattern"

    return data
