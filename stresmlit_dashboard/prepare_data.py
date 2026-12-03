"""Build the small data files the dashboard reads.

Usage (only needed if you re-run the cleaning / ML notebooks and want fresh numbers):
    python prepare_data.py  path/to/clean_wildlife.parquet  path/to/ml_outputs

Writes:  data/strikes.parquet   (one row per reported strike, only the columns the dashboard uses)
         data/ml/*              (the ML notebook's exports; test predictions stored as parquet)
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PARQUET = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "clean_run" / "clean_wildlife.parquet"
ML_DIR = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE.parent / "ml_final" / "ml_outputs"
OUT = HERE / "data"
(OUT / "ml").mkdir(parents=True, exist_ok=True)

# same height bands as the ML notebook, so both parts of the dashboard agree
H_BINS = [-np.inf, 0, 100, 500, 1000, 3000, 5000, np.inf]
H_LABELS = ["Ground (0)", "1-100", "101-500", "501-1,000", "1,001-3,000", "3,001-5,000", "5,000+"]

cols = ["INDEX_NR", "INCIDENT_YEAR", "INCIDENT_MONTH", "HOUR", "STATE", "FAAREGION", "AIRPORT_ID", "AIRPORT",
        "PHASE_OF_FLIGHT", "HEIGHT", "SPECIES", "SIZE", "NUM_STRUCK", "DAMAGE_TARGET", "DAMAGE_LEVEL", "SEASON"]
df = pd.read_parquet(PARQUET, columns=cols)
print("rows in cleaned file:", f"{len(df):,}")

out = pd.DataFrame({
    "INDEX_NR": df["INDEX_NR"].astype("int64"),
    "YEAR": df["INCIDENT_YEAR"].astype("int16"),
    "MONTH": df["INCIDENT_MONTH"].astype("int8"),
    "HOUR": df["HOUR"].astype("Int8"),
    "STATE": df["STATE"].astype("string"),
    "FAA_REGION": df["FAAREGION"].astype("string"),
    "AIRPORT": df["AIRPORT"].astype("string"),
    "PHASE": df["PHASE_OF_FLIGHT"].astype("string").str.strip().str.title(),
    "SPECIES": df["SPECIES"].astype("string"),
    "ANIMAL_SIZE": df["SIZE"].astype("string"),
    "NUM_STRUCK": df["NUM_STRUCK"].astype("string").replace({"More than 100": "100+"}),
    "DAMAGE": df["DAMAGE_TARGET"].astype("Int8"),        # 1 = damaging (M, M?, S, D), 0 = none, <NA> = not assessed
    "DAMAGE_LEVEL": df["DAMAGE_LEVEL"].astype("string"),
    "SEASON": df["SEASON"].astype("string"),
})
h = df["HEIGHT"]
band = pd.Series(pd.cut(h, H_BINS, labels=H_LABELS).astype(object), index=df.index)
out["HEIGHT_BAND"] = band.where(h.notna(), "Not reported").astype("string")
out["SPECIES_KNOWN"] = ~out["SPECIES"].str.lower().str.contains("unknown", na=True)
for c in ["STATE", "FAA_REGION", "AIRPORT", "PHASE", "SPECIES", "ANIMAL_SIZE", "NUM_STRUCK", "DAMAGE_LEVEL", "SEASON", "HEIGHT_BAND"]:
    out[c] = out[c].astype("category")
out.to_parquet(OUT / "strikes.parquet", index=False)
print("strikes.parquet:", f"{(OUT / 'strikes.parquet').stat().st_size / 1e6:.1f} MB", "| assessed:", f"{out['DAMAGE'].notna().sum():,}",
      "| damaging:", f"{int((out['DAMAGE'] == 1).sum()):,}")

# ML exports
for f in ["model_metrics.csv", "operating_points.csv", "feature_importance.csv", "pr_curve_points.csv", "calibration_points.csv",
          "gains_curve.csv", "precision_at_k.csv", "ablations.csv", "scenario_risk_by_species_phase_height.csv",
          "whatif_risk_grid.csv", "species_risk_tiers.csv", "run_summary.json"]:
    shutil.copy(ML_DIR / f, OUT / "ml" / f)
tp = pd.read_csv(ML_DIR / "test_predictions.csv", dtype={"NUM_STRUCK": "string"})
keep = ["INDEX_NR", "INCIDENT_DATE", "YEAR", "STATE", "AIRPORT", "AIRCRAFT", "SPECIES", "SPECIES_GROUP", "SPECIES_RISK_TIER", "PHASE",
        "HEIGHT_FT", "HEIGHT_BAND", "SPEED_KT", "ANIMAL_SIZE", "NUM_STRUCK", "PREDICTED_RISK", "RISK_PERCENTILE", "RISK_TIER",
        "FLAG_F1_OPTIMAL", "FLAG_RECALL80", "ACTUAL_DAMAGE"]
tp = tp[keep].copy()
for c in ["STATE", "AIRPORT", "AIRCRAFT", "SPECIES", "SPECIES_GROUP", "SPECIES_RISK_TIER", "PHASE", "HEIGHT_BAND", "ANIMAL_SIZE", "NUM_STRUCK", "RISK_TIER"]:
    tp[c] = tp[c].astype("category")
tp.to_parquet(OUT / "ml" / "test_predictions.parquet", index=False)
print("test_predictions.parquet:", f"{len(tp):,} rows,", f"{(OUT / 'ml' / 'test_predictions.parquet').stat().st_size / 1e6:.1f} MB")
print("done")
