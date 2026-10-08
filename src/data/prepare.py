import pandas as pd

RAW_PATH = "data/raw/online_shoppers.csv"
CLEAN_PATH = "data/processed/clean.csv"


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Cleaning that does not learn anything from the data."""
    df = df.drop_duplicates().reset_index(drop=True)
    df["Weekend"] = df["Weekend"].astype(int)
    df["Revenue"] = df["Revenue"].astype(int)
    return df


def main():
    df = pd.read_csv(RAW_PATH)
    print(f"Raw shape: {df.shape}")
    df = clean_data(df)
    df.to_csv(CLEAN_PATH, index=False)
    print(f"Clean shape: {df.shape}")
    print(f"Saved to: {CLEAN_PATH}")


if __name__ == "__main__":
    main()
