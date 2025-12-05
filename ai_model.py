"""
Land Cover Classification using Random Forest (Geoinformatics Project)

This script:
1. Loads satellite-based training data from a CSV file.
2. Prepares features (spectral bands / indices) and labels (land cover classes).
3. Splits data into training and testing sets.
4. Trains a Random Forest classifier.
5. Evaluates the model using accuracy and classification report.
6. Saves the trained model to disk for future use.

Expected CSV structure (example columns):
    band_blue, band_green, band_red, band_nir, ndvi, landcover_class

Where:
    - band_*         : reflectance or DN values for given bands
    - ndvi           : (NIR - Red) / (NIR + Red)  [can be precomputed OR computed inside]
    - landcover_class: text label like 'Water', 'Urban', 'Vegetation', etc.
"""

import os
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib


def load_dataset(csv_path: str) -> pd.DataFrame:
    """
    Load the training dataset from a CSV file.

    Parameters
    ----------
    csv_path : str
        Path to the CSV file.

    Returns
    -------
    df : pandas.DataFrame
        Loaded dataset.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found at: {csv_path}")

    df = pd.read_csv(csv_path)

    # Basic check
    if "landcover_class" not in df.columns:
        raise ValueError("CSV must contain a 'landcover_class' column as target label.")

    return df


def maybe_compute_ndvi(df: pd.DataFrame) -> pd.DataFrame:
    """
    If NDVI is not present but 'band_red' and 'band_nir' are available,
    compute NDVI and add it as a new column.

    NDVI = (NIR - Red) / (NIR + Red)
    """
    if "ndvi" not in df.columns:
        if "band_red" in df.columns and "band_nir" in df.columns:
            red = df["band_red"].astype(float)
            nir = df["band_nir"].astype(float)
            denominator = nir + red

            # Avoid division by zero
            ndvi = (nir - red) / denominator.replace(0, float("nan"))
            df["ndvi"] = ndvi.fillna(0.0)
            print("NDVI column was not found. Computed NDVI from band_red and band_nir.")
        else:
            print("No NDVI computed (missing 'band_red' or 'band_nir').")
    else:
        print("NDVI column already present in dataset.")

    return df


def prepare_features_and_labels(df: pd.DataFrame):
    """
    Split the DataFrame into feature matrix X and label vector y.

    Assumes 'landcover_class' is the target.
    """
    # All columns except 'landcover_class' are treated as features
    feature_cols = [col for col in df.columns if col != "landcover_class"]
    X = df[feature_cols]
    y = df["landcover_class"]

    print(f"Using feature columns: {feature_cols}")
    print(f"Number of samples: {len(df)}")

    return X, y


def train_model(X, y):
    """
    Train a Random Forest model on the given features and labels.

    Returns the trained scaler and classifier.
    """
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale numeric features (helps some algorithms, though RF is robust)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Random Forest classifier
    rf = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )

    rf.fit(X_train_scaled, y_train)

    # Predictions on test set
    y_pred = rf.predict(X_test_scaled)

    # Evaluation
    acc = accuracy_score(y_test, y_pred)
    print("\n=== Model Evaluation ===")
    print(f"Accuracy: {acc:.3f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    return scaler, rf


def save_model(scaler, model, output_path: str):
    """
    Save the trained scaler and model to disk using joblib.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    bundle = {
        "scaler": scaler,
        "model": model
    }

    joblib.dump(bundle, output_path)
    print(f"\nModel and scaler saved to: {output_path}")


def main():
    # Path to your CSV file
    csv_path = os.path.join("..", "data", "training_data.csv")  # adjust if needed

    print("=== Land Cover Classification (Geoinformatics ML Project) ===")

    # 1. Load data
    df = load_dataset(csv_path)

    # 2. Compute NDVI if needed
    df = maybe_compute_ndvi(df)

    # 3. Prepare X and y
    X, y = prepare_features_and_labels(df)

    # 4. Train the model
    scaler, model = train_model(X, y)

    # 5. Save the model
    model_output_path = os.path.join("..", "models", "landcover_rf_model.pkl")
    save_model(scaler, model, model_output_path)


if __name__ == "__main__":
    main()

