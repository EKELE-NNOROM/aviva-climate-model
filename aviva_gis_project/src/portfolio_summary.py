from __future__ import annotations

from pathlib import Path
import json
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    df = pd.read_csv(OUTPUT_DIR / "property_risk_scores.csv")

    summary = {
        "portfolio_size": int(len(df)),
        "properties_in_flood_zone_pct": round(float(df["in_flood_zone"].mean() * 100), 2),
        "avg_claim_probability": round(float(df["claim_probability"].mean()), 4),
        "high_risk_property_count": int((df["risk_band"] == "High").sum()),
        "medium_risk_property_count": int((df["risk_band"] == "Medium").sum()),
        "low_risk_property_count": int((df["risk_band"] == "Low").sum()),
        "avg_distance_to_wildfire_km": round(float(df["distance_to_wildfire_km"].mean()), 2),
        "top_5_cities_by_avg_risk": (
            df.groupby("city", as_index=False)["claim_probability"]
            .mean()
            .sort_values("claim_probability", ascending=False)
            .head(5)
            .to_dict(orient="records")
        ),
    }

    with open(OUTPUT_DIR / "portfolio_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
