from __future__ import annotations

from pathlib import Path
import json
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    df = pd.read_csv(OUTPUT_DIR / "property_features.csv")

    feature_cols = [
        "city",
        "property_type",
        "insured_value",
        "year_built",
        "in_flood_zone",
        "distance_to_wildfire_km",
        "rainfall_mm",
        "elevation_m",
        "property_age",
        "flood_risk_level",
    ]
    target = "claim_occurred"

    X = df[feature_cols]
    y = df[target]

    categorical_features = ["city", "property_type", "flood_risk_level"]
    numeric_features = [col for col in feature_cols if col not in categorical_features]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))]),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=250, max_depth=8, random_state=42)),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
    }

    scored = df.copy()
    scored["claim_probability"] = model.predict_proba(X)[:, 1].round(4)
    scored["risk_band"] = pd.cut(
        scored["claim_probability"],
        bins=[-0.01, 0.2, 0.5, 1.0],
        labels=["Low", "Medium", "High"],
    )

    scored.to_csv(OUTPUT_DIR / "property_risk_scores.csv", index=False)
    with open(OUTPUT_DIR / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Model training complete")
    print(json.dumps({k: v for k, v in metrics.items() if k != "classification_report"}, indent=2))


if __name__ == "__main__":
    main()
