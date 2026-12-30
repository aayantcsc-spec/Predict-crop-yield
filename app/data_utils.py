"""Load and clean the data. Same steps as src/run_study.py (sections 1-3).

run_study.py cannot be imported, because importing it would run the whole study
and overwrite results/. Its cleaning steps are therefore repeated here, and
tests/test_app.py checks that the output matches the study's own dataset.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = APP_DIR / "models"

# Reuse the study's list of weather indices from src/features.py.
# Bytecode writing is paused so that no __pycache__ folder is added to src/.
_old_flag = sys.dont_write_bytecode
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))
from features import WEATHER  # noqa: E402
sys.dont_write_bytecode = _old_flag

KEY = ["State", "Crop", "Season"]            # one "selection" in the app
CATEGORICAL = ["Crop_c", "Season_c", "State_c"]
# Study feature set S1 (crop records + daily weather indices) plus State.
# Production is NOT here: yield = production / area, so it would leak the answer.
FEATURES = CATEGORICAL + ["log_Area", "yr"] + WEATHER


def load_crop_records():
    """Read crop_yield.csv and apply the study's cleaning steps."""
    df = pd.read_csv(DATA_DIR / "crop_yield.csv")
    for col in ["Crop", "Season", "State"]:
        df[col] = df[col].astype(str).str.strip()
    df = df[~df.Crop.isin(["Coconut", "Oilseeds total"])]   # nuts not tonnes; an aggregate
    df = df[(df.Area > 0) & (df.Production > 0) & (df.Yield > 0)]
    df = df.drop_duplicates()

    # Remove extreme outliers: outside 3 x IQR of log-yield, per crop
    df["log_yield"] = np.log1p(df.Yield)
    q = df.groupby("Crop").log_yield.quantile([0.25, 0.75]).unstack()
    iqr = q[0.75] - q[0.25]
    low, high = df.Crop.map(q[0.25] - 3 * iqr), df.Crop.map(q[0.75] + 3 * iqr)
    return df[(df.log_yield >= low) & (df.log_yield <= high)].reset_index(drop=True)


def load_weather():
    """Full-season weather indices: one row per state, crop year and season."""
    idx = pd.read_csv(DATA_DIR / "season_climate_indices.csv")
    return idx[idx.Window == "full"].drop(columns="Window").reset_index(drop=True)


def load_dataset():
    """Crop records joined with the weather of the same state, year and season."""
    df = load_crop_records().merge(load_weather()[["State", "Crop_Year", "Season"] + WEATHER],
                                   on=["State", "Crop_Year", "Season"], how="left")
    if df[WEATHER].isna().any().any():
        raise ValueError("Some crop records have no matching weather data.")
    return df


def category_lists(df):
    """The sorted names of each category. A name's position is its code."""
    return {c: sorted(df[c].unique()) for c in ["Crop", "Season", "State"]}


def make_features(df, categories):
    """Turn records into the numeric table the model expects."""
    X = df[WEATHER].astype(float).copy()
    for col, names in categories.items():
        X[col + "_c"] = pd.Categorical(df[col], categories=names).codes
    X["log_Area"] = np.log(df.Area.astype(float))
    X["yr"] = df.Crop_Year - 2000
    return X[FEATURES]
