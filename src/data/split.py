import os

import pandas as pd
from sklearn.model_selection import train_test_split


INPUT_PATH = "data/processed/clean.csv"

OUTPUT_DIR = "data/split"
X_TRAIN_PATH = os.path.join(OUTPUT_DIR, "X_train.csv")
X_TEST_PATH = os.path.join(OUTPUT_DIR, "X_test.csv")
Y_TRAIN_PATH = os.path.join(OUTPUT_DIR, "y_train.csv")
Y_TEST_PATH = os.path.join(OUTPUT_DIR, "y_test.csv")

TARGET = "Revenue"

TEST_SIZE = 0.2
RANDOM_STATE = 42


def split_data(df: pd.DataFrame):
    """Split the cleaned dataset into stratified train and test sets."""

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    return X_train, X_test, y_train, y_test


def main():
    df = pd.read_csv(INPUT_PATH)

    print(f"Input shape: {df.shape}")
    print(f"Target distribution:\n{df[TARGET].value_counts(normalize=True)}")

    X_train, X_test, y_train, y_test = split_data(df)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    X_train.to_csv(X_TRAIN_PATH, index=False)
    X_test.to_csv(X_TEST_PATH, index=False)
    y_train.to_csv(Y_TRAIN_PATH, index=False)
    y_test.to_csv(Y_TEST_PATH, index=False)

    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape: {X_test.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"y_test shape: {y_test.shape}")

    print(f"Train positive rate: {y_train.mean():.4f}")
    print(f"Test positive rate: {y_test.mean():.4f}")

    print("Split completed successfully.")


if __name__ == "__main__":
    main()
