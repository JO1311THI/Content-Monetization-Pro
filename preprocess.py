import pandas as pd
from pathlib import Path

# Paths
RAW = Path("../data/youtube_ad_revenue_dataset.csv")
PROCESSED = Path("../data/processed/youtube_cleaned.csv")

def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    print(f"🔎 Raw columns: {list(df.columns)}")

    # 1. Drop fully blank / empty columns
    before_cols = len(df.columns)
    df = df.dropna(axis=1, how="all")
    after_cols = len(df.columns)
    if after_cols < before_cols:
        print(f"🧹 Dropped {before_cols - after_cols} empty column(s)")

    # 2. Drop fully blank / empty rows
    before_rows = len(df)
    df = df.dropna(axis=0, how="all")
    after_rows = len(df)
    if after_rows < before_rows:
        print(f"🧹 Dropped {before_rows - after_rows} empty row(s)")

    # 3. Drop 'date' column if it's not a proper calendar date
    if "date" in df.columns and df["date"].astype(str).str.contains(":").all():
        print("⚠️ Dropping 'date' column (invalid calendar date)...")
        df = df.drop(columns=["date"])

    # 4. Convert numeric columns safely
    num_cols = [
        "views", "likes", "comments",
        "watch_time_minutes", "video_length_minutes",
        "subscribers", "ad_revenue_usd"
    ]
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 5. Clean categorical columns
    cat_cols = ["category", "device", "country"]
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    # 6. Drop duplicates + rows missing target
    df = df.drop_duplicates()
    if "ad_revenue_usd" in df.columns:
        df = df.dropna(subset=["ad_revenue_usd"])

    return df

if __name__ == "__main__":
    df = pd.read_csv(RAW)
    df_cleaned = clean_dataset(df)
    df_cleaned.to_csv(PROCESSED, index=False)
    print(f"✅ Cleaned dataset saved: {PROCESSED} (rows: {len(df_cleaned)}, cols: {len(df_cleaned.columns)})")
