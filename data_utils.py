import numpy as np
import pandas as pd
from pathlib import Path

# -------------------------------
# Utility functions
# -------------------------------

def winsorize_series(s: pd.Series, lower_q: float = 0.01, upper_q: float = 0.99) -> pd.Series:
    """
    Clip values of a pandas Series to a given quantile range.
    Helps to reduce the influence of extreme outliers.
    """
    lo = s.quantile(lower_q)
    hi = s.quantile(upper_q)
    return s.clip(lo, hi)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform basic cleaning:
    - Remove duplicates
    - Replace negative numeric values with NaN
    - Impute missing values (median for numeric, mode for categorical)
    """
    df = df.copy()

    # Remove duplicates
    df = df.drop_duplicates()

    # Replace impossible negatives with NaN
    num_cols = df.select_dtypes(include=['int64', 'float64']).columns
    for col in num_cols:
        df.loc[df[col] < 0, col] = np.nan

    # Impute numeric columns with median
    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())

    # Impute categorical columns with mode
    cat_cols = df.select_dtypes(include=['object', 'category']).columns
    for col in cat_cols:
        if not df[col].mode().empty:
            df[col] = df[col].fillna(df[col].mode().iloc[0])

    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add engineered features:
    - Winsorize views and likes
    - Engagement rate = (likes + comments) / (views + 1)
    - Log-transformed views
    - Revenue per minute = ad_revenue_usd / (watch_time_minutes + 1)
    """
    df = df.copy()

    # Winsorize heavy-tailed variables
    if 'views' in df.columns:
        df['views'] = winsorize_series(df['views'])
    if 'likes' in df.columns:
        df['likes'] = winsorize_series(df['likes'])

    # Feature engineering
    if set(['likes', 'comments', 'views']).issubset(df.columns):
        df['engagement_rate'] = (df['likes'] + df['comments']) / (df['views'] + 1)

    if 'views' in df.columns:
        df['views_log'] = np.log1p(df['views'])

    if set(['ad_revenue_usd', 'watch_time_minutes']).issubset(df.columns):
        df['revenue_per_minute'] = df['ad_revenue_usd'] / (df['watch_time_minutes'] + 1)

    return df


def load_and_process(path_in: str | Path, path_out: str | Path = None) -> pd.DataFrame:
    """
    Full pipeline:
    1. Load dataset
    2. Clean data
    3. Add engineered features
    4. Save processed dataset if path_out provided
    """
    df = pd.read_csv(path_in, parse_dates=['date'])
    df = clean_data(df)
    df = add_features(df)

    if path_out:
        Path(path_out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path_out, index=False)

    return df


# -------------------------------
# Run standalone (for testing)
# -------------------------------
if __name__ == "__main__":
    raw = Path("../data/youtube_ad_revenue_dataset.csv")
    processed = Path("../data/processed/youtube_cleaned.csv")
    df = load_and_process(raw, processed)
    print("✅ Processed data saved to:", processed)
    print(df.head())
