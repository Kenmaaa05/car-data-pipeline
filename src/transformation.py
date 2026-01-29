import pandas as pd
from pathlib import Path

NUMERIC_COLS = [
    "normalized_losses", "bore", "stroke",
    "horsepower", "peak_rpm", "price"
]

FEATURES = [
    "normalized_losses", "wheel_base", "engine_size",
    "bore", "stroke", "compression_ratio",
    "horsepower", "peak_rpm"
]

def clean_data(
    df: pd.DataFrame,
    output_path: str = "data/autos_cleaned.csv"
) -> pd.DataFrame:

    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].mean())

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False)
    return df

def get_features_and_target(df: pd.DataFrame):
    X = df[FEATURES]
    y = df["price"]
    return X, y

