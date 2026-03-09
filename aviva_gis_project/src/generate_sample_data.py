from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

RNG = np.random.default_rng(42)


def build_properties(n: int = 2000) -> pd.DataFrame:
    cities = [
        ("Toronto", 43.6532, -79.3832),
        ("Mississauga", 43.5890, -79.6441),
        ("Brampton", 43.7315, -79.7624),
        ("Oakville", 43.4675, -79.6877),
        ("Hamilton", 43.2557, -79.8711),
        ("Markham", 43.8561, -79.3370),
    ]

    rows = []
    for i in range(n):
        city, lat_center, lon_center = cities[i % len(cities)]
        lat = lat_center + RNG.normal(0, 0.08)
        lon = lon_center + RNG.normal(0, 0.08)
        insured_value = int(np.clip(RNG.normal(700_000, 220_000), 150_000, 2_500_000))
        year_built = int(RNG.integers(1950, 2025))
        property_type = RNG.choice(["Detached", "Condo", "Townhouse", "Semi-Detached"])
        rows.append(
            {
                "property_id": f"P{i+1:05d}",
                "city": city,
                "latitude": round(lat, 6),
                "longitude": round(lon, 6),
                "insured_value": insured_value,
                "year_built": year_built,
                "property_type": property_type,
            }
        )
    return pd.DataFrame(rows)


def build_flood_zones() -> pd.DataFrame:
    zones = [
        {"zone_id": "FZ001", "min_lat": 43.57, "max_lat": 43.74, "min_lon": -79.55, "max_lon": -79.30, "risk_level": "High"},
        {"zone_id": "FZ002", "min_lat": 43.42, "max_lat": 43.58, "min_lon": -79.80, "max_lon": -79.55, "risk_level": "Medium"},
        {"zone_id": "FZ003", "min_lat": 43.15, "max_lat": 43.34, "min_lon": -80.02, "max_lon": -79.70, "risk_level": "High"},
        {"zone_id": "FZ004", "min_lat": 43.76, "max_lat": 43.92, "min_lon": -79.45, "max_lon": -79.20, "risk_level": "Low"},
    ]
    return pd.DataFrame(zones)


def build_wildfire_events() -> pd.DataFrame:
    events = [
        {"fire_id": "WF001", "latitude": 43.90, "longitude": -79.80, "severity": 0.8},
        {"fire_id": "WF002", "latitude": 43.25, "longitude": -79.95, "severity": 0.6},
        {"fire_id": "WF003", "latitude": 43.55, "longitude": -79.15, "severity": 0.7},
        {"fire_id": "WF004", "latitude": 43.70, "longitude": -79.95, "severity": 0.5},
    ]
    return pd.DataFrame(events)


def build_claims(properties: pd.DataFrame, flood_zones: pd.DataFrame, wildfire_events: pd.DataFrame) -> pd.DataFrame:
    claims = properties[["property_id", "latitude", "longitude", "insured_value", "year_built"]].copy()

    in_flood = np.zeros(len(claims), dtype=int)
    for _, zone in flood_zones.iterrows():
        mask = (
            claims["latitude"].between(zone["min_lat"], zone["max_lat"])
            & claims["longitude"].between(zone["min_lon"], zone["max_lon"])
        )
        in_flood = np.maximum(in_flood, mask.astype(int))

    claims["in_flood_zone"] = in_flood
    claims["rainfall_mm"] = np.clip(900 + (claims["latitude"] - 43.2) * 700 + RNG.normal(0, 90, len(claims)), 700, 1600).round(1)
    claims["elevation_m"] = np.clip(220 - (claims["latitude"] - 43.2) * 250 + RNG.normal(0, 25, len(claims)), 40, 300).round(1)
    claims["property_age"] = 2026 - claims["year_built"]

    def min_fire_distance_km(row: pd.Series) -> float:
        lat1 = np.radians(row["latitude"])
        lon1 = np.radians(row["longitude"])
        lat2 = np.radians(wildfire_events["latitude"].to_numpy())
        lon2 = np.radians(wildfire_events["longitude"].to_numpy())
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
        c = 2 * np.arcsin(np.sqrt(a))
        km = 6371 * c
        return float(np.min(km))

    claims["distance_to_wildfire_km"] = claims.apply(min_fire_distance_km, axis=1).round(2)

    logit = (
        -3.8
        + 1.25 * claims["in_flood_zone"]
        + 0.0021 * (claims["rainfall_mm"] - 1000)
        - 0.0055 * claims["elevation_m"]
        + 0.012 * claims["property_age"]
        + 0.000001 * claims["insured_value"]
        + 0.06 * np.maximum(0, 20 - claims["distance_to_wildfire_km"])
    )
    prob = 1 / (1 + np.exp(-logit))
    claims["claim_occurred"] = RNG.binomial(1, np.clip(prob, 0.01, 0.95))

    claims["claim_amount"] = np.where(
        claims["claim_occurred"] == 1,
        np.clip(claims["insured_value"] * RNG.uniform(0.01, 0.15, len(claims)), 2000, 200000).round(2),
        0.0,
    )

    return claims[["property_id", "in_flood_zone", "distance_to_wildfire_km", "rainfall_mm", "elevation_m", "property_age", "claim_occurred", "claim_amount"]]


def main() -> None:
    properties = build_properties()
    flood_zones = build_flood_zones()
    wildfire_events = build_wildfire_events()
    claims = build_claims(properties, flood_zones, wildfire_events)

    properties.to_csv(DATA_DIR / "properties.csv", index=False)
    flood_zones.to_csv(DATA_DIR / "flood_zones.csv", index=False)
    wildfire_events.to_csv(DATA_DIR / "wildfire_events.csv", index=False)
    claims.to_csv(DATA_DIR / "claims_history.csv", index=False)

    print("Sample data generated in ./data")


if __name__ == "__main__":
    main()
