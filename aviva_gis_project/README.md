# Aviva GIS Climate Risk Exposure Project

A portfolio-style Python project for a **Data Science Manager (GIS)** role.

## What it does
This project simulates a simple insurance geospatial analytics workflow:
1. Generate synthetic property, flood zone, wildfire, and claims data.
2. Create geospatial-style features such as:
   - property inside flood zone
   - distance to nearest wildfire event
   - rainfall and elevation based risk indicators
3. Train a claim risk model.
4. Score the portfolio and produce a business summary.

## Project structure

```text
aviva_gis_project/
├── data/
├── outputs/
├── src/
│   ├── generate_sample_data.py
│   ├── geospatial_features.py
│   ├── train_risk_model.py
│   └── portfolio_summary.py
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # macOS / Linux
# .venv\Scripts\activate    # Windows
pip install -r requirements.txt
```

## Run end-to-end

```bash
python src/generate_sample_data.py
python src/geospatial_features.py
python src/train_risk_model.py
python src/portfolio_summary.py
```

## Output files

After running, look for:
- `data/properties.csv`
- `data/flood_zones.csv`
- `data/wildfire_events.csv`
- `data/claims_history.csv`
- `outputs/property_features.csv`
- `outputs/property_risk_scores.csv`
- `outputs/model_metrics.json`
- `outputs/portfolio_summary.json`

## Notes
- This version avoids heavy GIS dependencies so it is easy to run locally.
- Flood zone membership is approximated using rectangular bounding boxes.
- Wildfire proximity is calculated using haversine distance.
- You can later upgrade this to `geopandas`, `shapely`, `kepler.gl`, or a cloud pipeline on GCP.
