
import argparse
import joblib
import numpy as np
import pandas as pd


def predict_transactions(input_file):
    # Load saved model and preprocessing artifacts
    artifacts = joblib.load("models/fraud_detection_pipeline.pkl")

    model = artifacts["model"]
    scaler = artifacts["scaler"]
    features = artifacts["features"]

    # Load transaction data
    data = pd.read_csv(input_file)

    # Remove target column if present
    data = data.drop(columns=["Class"], errors="ignore")

    # Recreate engineered features if used during training
    if "Hour" in features:
        data["Hour"] = (data["Time"] // 3600) % 24

    if "Log_Amount" in features:
        data["Log_Amount"] = np.log1p(data["Amount"])

    # Apply the same scaling used during training
    data[["Time", "Amount"]] = scaler.transform(
        data[["Time", "Amount"]]
    )

    # Match training feature order
    data = data[features]

    # Predict
    predictions = model.predict(data)

    results = pd.DataFrame({
        "Prediction": predictions,
        "Result": [
            "Fraud" if value == 1 else "Legitimate"
            for value in predictions
        ]
    })

    print("\nPrediction Summary")
    print("------------------")
    print(results["Result"].value_counts())

    print("\nTotal transactions:", len(results))
    print("Fraud detected:", (results["Prediction"] == 1).sum())
    print("Legitimate:", (results["Prediction"] == 0).sum())

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Credit Card Fraud Detection"
    )

    parser.add_argument(
        "input",
        help="Path to transaction CSV file"
    )

    args = parser.parse_args()

    predict_transactions(args.input)
