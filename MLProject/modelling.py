"""
Modelling untuk MLflow Project CI - Airline Passenger Satisfaction.
Melatih ulang model Scikit-Learn dengan MLflow autolog, tracking ke local file store
(./mlruns) agar dapat berjalan mandiri di GitHub Actions tanpa server eksternal.
"""

import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

DATA_DIR = "namadataset_preprocessing"
TARGET_COL = "satisfaction"


def load_data():
    train_df = pd.read_csv(f"{DATA_DIR}/train.csv")
    test_df = pd.read_csv(f"{DATA_DIR}/test.csv")

    X_train = train_df.drop(columns=[TARGET_COL])
    y_train = train_df[TARGET_COL]
    X_test = test_df.drop(columns=[TARGET_COL])
    y_test = test_df[TARGET_COL]

    return X_train, X_test, y_train, y_test


def main():
    mlflow.autolog()

    X_train, X_test, y_train, y_test = load_data()

    with mlflow.start_run():
        model = RandomForestClassifier(n_estimators=200, random_state=42)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        # Post-training metrics ditangkap otomatis oleh mlflow.autolog()
        accuracy_score(y_test, y_pred)
        precision_score(y_test, y_pred)
        recall_score(y_test, y_pred)
        f1_score(y_test, y_pred)

        print("Retraining CI selesai.")


if __name__ == "__main__":
    main()
