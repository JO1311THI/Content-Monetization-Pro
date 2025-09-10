# src/modelling.py
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def make_ohe():
    """Return a OneHotEncoder compatible with old/new sklearn APIs."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def main():
    root = Path(__file__).resolve().parent

    # possible cleaned filenames (pick whichever exists)
    candidates = [
        root.parent / "data" / "processed" / "youtube_cleaned.csv",
        root.parent / "data" / "processed" / "cleaned_data.csv",
        root.parent / "data" / "processed" / "youtube_cleaned.csv",
    ]
    data_path = next((p for p in candidates if p.exists()), None)
    if data_path is None:
        raise FileNotFoundError(
            "Could not find a cleaned dataset. Expected one of:\n"
            + "\n".join(str(p) for p in candidates)
        )

    df = pd.read_csv(data_path)
    print("Available columns:", list(df.columns))

    # Features that match your Streamlit UI
    features = ["views", "likes", "comments", "video_length_minutes", "category"]

    missing = [c for c in features if c not in df.columns]
    if missing:
        raise KeyError(
            f"Required feature columns are missing from {data_path.name}: {missing}\n"
            "Adjust 'features' to match your dataset column names."
        )

    # Choose target: prefer revenue_per_minute then fall back to ad_revenue_usd
    if "revenue_per_minute" in df.columns:
        target = "revenue_per_minute"
    elif "ad_revenue_usd" in df.columns:
        target = "ad_revenue_usd"
    else:
        raise KeyError("No valid target found. Need 'revenue_per_minute' or 'ad_revenue_usd'.")

    # drop rows where target is missing
    df = df.dropna(subset=[target])

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    numeric_features = ["views", "likes", "comments", "video_length_minutes"]
    categorical_features = ["category"]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", make_ohe())
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop"
    )

    model = LinearRegression()
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])

    # Train
    pipeline.fit(X_train, y_train)

    # Evaluate (RMSE computed via sqrt for compatibility)
    y_pred = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = r2_score(y_test, y_pred)

    print(f"MAE : {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R²  : {r2:.4f}")

    # Save pipeline to both data/processed and models/ so app can find it
    out_paths = [
        root.parent / "data" / "processed" / "pipeline.joblib",
        root.parent / "models" / "pipeline.joblib",
    ]
    for out in out_paths:
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, out)
        print(f"✅ Saved pipeline -> {out}")


if __name__ == "__main__":
    main()
