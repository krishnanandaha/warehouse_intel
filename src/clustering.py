import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def segment_products(df: pd.DataFrame) -> pd.DataFrame:
    grp = df.groupby("product_id").agg(
        total_demand=("demand", "sum"),
        avg_demand=("demand", "mean"),
        demand_std=("demand", "std"),
        promotion_rate=("promotion", "mean"),
        avg_price=("price", "mean"),
    ).reset_index()

    features = ["total_demand", "avg_demand", "demand_std"]
    scaler = StandardScaler()
    X = scaler.fit_transform(grp[features])

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    grp["cluster"] = kmeans.fit_predict(X)

    # Label clusters by average total demand
    cluster_demand = grp.groupby("cluster")["total_demand"].mean()
    order = cluster_demand.sort_values(ascending=False).index.tolist()
    label_map = {order[0]: "Fast Moving", order[1]: "Medium Moving", order[2]: "Slow Moving"}
    grp["segment"] = grp["cluster"].map(label_map)

    return grp
