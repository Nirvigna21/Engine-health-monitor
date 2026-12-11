"""Time-series feature engineering (per engine, causal: only uses past data)."""
import pandas as pd
from generate_data import SENSORS

WINDOWS = (6, 24)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["engine_id", "hour"]).copy()
    g = df.groupby("engine_id")
    for s in SENSORS:
        for w in WINDOWS:
            df[f"{s}_mean_{w}h"] = g[s].transform(lambda x: x.rolling(w, min_periods=1).mean())
            df[f"{s}_std_{w}h"] = g[s].transform(lambda x: x.rolling(w, min_periods=2).std())
        df[f"{s}_trend_24h"] = g[s].transform(lambda x: x.diff(24))
    return df.dropna().reset_index(drop=True)


def feature_columns(df: pd.DataFrame):
    return [c for c in df.columns if c not in ("engine_id", "hour", "hours_to_failure", "fails_soon")]
