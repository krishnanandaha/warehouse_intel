import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["dayofyear"] = data["date"].dt.dayofyear
    data["month"] = data["date"].dt.month
    data["weekday"] = data["date"].dt.weekday
    data["quarter"] = data["date"].dt.quarter

    le_store = LabelEncoder()
    le_product = LabelEncoder()
    data["store_enc"] = le_store.fit_transform(data["store_id"])
    data["product_enc"] = le_product.fit_transform(data["product_id"])
    return data


def train_and_evaluate(df: pd.DataFrame):
    data = build_features(df)
    feature_cols = ["dayofyear", "month", "weekday", "quarter",
                    "store_enc", "product_enc", "price", "promotion"]
    X = data[feature_cols]
    y = data["demand"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "XGBoost": xgb.XGBRegressor(n_estimators=100, random_state=42, verbosity=0),
    }

    results = {}
    trained = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        results[name] = {
            "RMSE": round(np.sqrt(mean_squared_error(y_test, preds)), 2),
            "MAE": round(mean_absolute_error(y_test, preds), 2),
            "R²": round(r2_score(y_test, preds), 4),
        }
        trained[name] = model

    best_model_name = min(results, key=lambda k: results[k]["RMSE"])
    return results, trained, best_model_name, feature_cols


def forecast_future(trained_models, best_model_name, df, feature_cols, days_ahead=30):
    data = build_features(df)
    last_date = data["date"].max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=days_ahead)

    rows = []
    for store in data["store_id"].unique():
        for product in data["product_id"].unique():
            sample = data[(data["store_id"] == store) & (data["product_id"] == product)].iloc[-1]
            for d in future_dates:
                rows.append({
                    "date": d,
                    "store_id": store,
                    "product_id": product,
                    "dayofyear": d.dayofyear,
                    "month": d.month,
                    "weekday": d.weekday(),
                    "quarter": d.quarter,
                    "store_enc": sample["store_enc"],
                    "product_enc": sample["product_enc"],
                    "price": sample["price"],
                    "promotion": 0,
                })

    future_df = pd.DataFrame(rows)
    model = trained_models[best_model_name]
    future_df["predicted_demand"] = model.predict(future_df[feature_cols]).clip(0)
    return future_df
