from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def haversine_distance_km(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    lat1r = np.radians(lat1)
    lon1r = np.radians(lon1)
    lat2r = np.radians(lat2)
    lon2r = np.radians(lon2)
    dlat = lat2r - lat1r
    dlon = lon2r - lon1r
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1r) * np.cos(lat2r) * np.sin(dlon / 2) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    return 6371 * c


def assign_flood_zone(properties: pd.DataFrame, flood_zones: pd.DataFrame) -> pd.DataFrame:
    properties = properties.copy()
    properties["in_flood_zone"] = 0
    properties["flood_zone_id"] = pd.NA
    properties["flood_risk_level"] = pd.NA

    for _, zone in flood_zones.iterrows():
        mask = (
            properties["latitude"].between(zone["min_lat"], zone["max_lat"])
            & properties["longitude"].between(zone["min_lon"], zone["max_lon"])
        )
        properties.loc[mask, "in_flood_zone"] = 1
        properties.loc[mask, "flood_zone_id"] = zone["zone_id"]
        properties.loc[mask, "flood_risk_level"] = zone["risk_level"]

    return properties


def nearest_wildfire_distance(properties: pd.DataFrame, wildfire_events: pd.DataFrame) -> pd.Series:
    wildfire_lats = wildfire_events["latitude"].to_numpy()
    wildfire_lons = wildfire_events["longitude"].to_numpy()

    distances = []
    for _, row in properties.iterrows():
        km = haversine_distance_km(row["latitude"], row["longitude"], wildfire_lats, wildfire_lons)
        distances.append(round(float(km.min()), 2))
    return pd.Series(distances)


def main() -> None:
    properties = pd.read_csv(DATA_DIR / "properties.csv")
    flood_zones = pd.read_csv(DATA_DIR / "flood_zones.csv")
    wildfire_events = pd.read_csv(DATA_DIR / "wildfire_events.csv")
    claims = pd.read_csv(DATA_DIR / "claims_history.csv")

    features = assign_flood_zone(properties, flood_zones)
    features["distance_to_wildfire_km"] = nearest_wildfire_distance(features, wildfire_events)
    features["rainfall_mm"] = np.clip(900 + (features["latitude"] - 43.2) * 700, 700, 1600).round(1)
    features["elevation_m"] = np.clip(220 - (features["latitude"] - 43.2) * 250, 40, 300).round(1)
    features["property_age"] = 2026 - features["year_built"]

    feature_table = features.merge(
        claims[["property_id", "claim_occurred", "claim_amount"]],
        on="property_id",
        how="left",
    )

    feature_table.to_csv(OUTPUT_DIR / "property_features.csv", index=False)
    print("Feature table written to ./outputs/property_features.csv")


if __name__ == "__main__":
    main()
