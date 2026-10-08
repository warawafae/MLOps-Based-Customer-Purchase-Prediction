import pandas as pd

INPUT_PATH = "data/raw/online_shoppers.csv"
OUTPUT_PATH = "data/processed/online_shoppers.csv"


def main():
    df = pd.read_csv(INPUT_PATH)

    print(f"Original shape: {df.shape}")

    # Convert boolean columns to 0/1
    df["Weekend"] = df["Weekend"].astype(int)
    df["Revenue"] = df["Revenue"].astype(int)

    # One-hot encode categorical columns
    df = pd.get_dummies(
        df,
        columns=["Month", "VisitorType"],
        dtype=int
    )

    # Save processed dataset
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"Processed shape: {df.shape}")
    print(f"Processed dataset saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
