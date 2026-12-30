"""Load the saved model and make one prediction with its explanation."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap

from data_utils import KEY, MODEL_DIR, WEATHER, make_features

AVERAGE = "Long-term average"
FEW_RECORDS = 10      # warn below this many past records
MIN_TEST = 10         # a crop needs this many test records for its own typical error

# Plain words for each model input: (label, unit, decimals)
LABELS = {
    "Crop_c": ("Crop", "", 0), "Season_c": ("Season", "", 0), "State_c": ("State", "", 0),
    "log_Area": ("Area planted", "ha", 0), "yr": ("Year", "", 0),
    "Rain_total": ("Total rainfall in the season", "mm", 0),
    "Rain_days": ("Rainy days (2.5 mm or more)", "days", 0),
    "CDD_max": ("Longest dry spell", "days", 0),
    "Heavy_rain_days": ("Heavy-rain days (64.5 mm or more)", "days", 1),
    "Rx5day": ("Wettest 5-day rainfall", "mm", 0),
    "Rain_first30": ("Rainfall in the first 30 days", "mm", 0),
    "GDD": ("Growing warmth (degree days)", "°C-days", 0),
    "Heat35_days": ("Hot days (35 °C or more)", "days", 0),
    "Heat40_days": ("Very hot days (40 °C or more)", "days", 0),
    "Cold4_days": ("Cold nights (4 °C or less)", "nights", 0),
    "Tmax_mean": ("Average daytime high", "°C", 1),
    "Tmin_mean": ("Average night-time low", "°C", 1),
    "DTR_mean": ("Gap between day and night temperature", "°C", 1),
    "VPD_mean": ("Air dryness (vapour pressure deficit)", "kPa", 2),
    "Solar_mean": ("Sunlight (solar radiation)", "MJ/m²/day", 1),
}


def load_model():
    """Return the saved model, its metadata and the test error per crop."""
    files = [MODEL_DIR / n for n in ("yield_model.txt", "metadata.json", "test_error_by_crop.csv")]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"Missing model files: {', '.join(missing)}. Run: python train_model.py")
    return (lgb.Booster(model_file=str(files[0])), json.loads(files[1].read_text(encoding="utf-8")),
            pd.read_csv(files[2]).set_index("Crop"))


def select(df, state, crop, season):
    """Past records for one state, crop and season."""
    return df[(df.State == state) & (df.Crop == crop) & (df.Season == season)]


def get_weather(weather, state, season, choice):
    """Weather indices of one past year, or their mean over all years."""
    rows = weather[(weather.State == state) & (weather.Season == season)]
    if choice != AVERAGE:
        rows = rows[rows.Crop_Year == choice]
    if rows.empty:
        raise ValueError(f"No weather data for {state}, {season}, {choice}.")
    return rows[WEATHER].mean()


def typical_error(crop, predicted, errors, meta):
    """Average test error for this crop in t/ha, and a note on where it comes from."""
    if crop in errors.index and errors.Test_records[crop] >= MIN_TEST:
        return float(errors.MAE_model[crop]), f"Average error on {int(errors.Test_records[crop])} test records of {crop}"
    pct = meta["metrics"][0]["Median_pct_error"]
    return predicted * pct / 100, f"Few test records for {crop}, so this uses the overall median error of {pct:.0f}%"


def describe(feature, row, inputs):
    """Example: 'Longest dry spell: 14 days'."""
    label, unit, decimals = LABELS[feature]
    if feature in ("Crop_c", "Season_c", "State_c"):
        return f"{label}: {inputs[feature[:-2]]}"
    if feature == "yr":
        return f"{label}: {inputs['Crop_Year']}"
    value = inputs["Area"] if feature == "log_Area" else row[feature]
    return f"{label}: {value:,.{decimals}f} {unit}"


def predict(model, meta, errors, df, weather, state, crop, season, area, weather_choice):
    """Predict the yield for one selection. Returns everything Page 1 shows."""
    if not np.isfinite(area) or area <= 0:
        raise ValueError("Area must be greater than zero.")
    past = select(df, state, crop, season)
    if past.empty:
        raise ValueError(f"There are no past records for {crop} in {state} ({season}).")

    # Year is not asked for: use the latest year on record for this selection
    inputs = {"State": state, "Crop": crop, "Season": season, "Area": area,
              "Crop_Year": int(past.Crop_Year.max())}
    indices = get_weather(weather, state, season, weather_choice)
    X = make_features(pd.DataFrame([{**inputs, **indices}]), meta["categories"])

    log_pred = float(model.predict(X)[0])
    yield_tha = max(float(np.expm1(log_pred)), 0.0)      # back to t/ha

    # SHAP splits the log prediction into one part per input. To give a t/ha
    # figure, compare the prediction with and without each part. These figures
    # are approximate and do not add up exactly, because of the log scale.
    parts = np.asarray(shap.TreeExplainer(model).shap_values(X)).reshape(-1)
    factors = pd.DataFrame({"feature": X.columns, "shap": parts})
    factors["effect_tha"] = np.expm1(log_pred) - np.expm1(log_pred - factors["shap"])
    factors["text"] = [describe(f, X.iloc[0], inputs) for f in factors.feature]
    factors = factors.sort_values("shap", key=abs, ascending=False)

    error, error_note = typical_error(crop, yield_tha, errors, meta)
    return {"yield": yield_tha, "production": yield_tha * area, "error": error, "error_note": error_note,
            "past_average": float(past.Yield.mean()), "n_past": len(past),
            "n_train": int((past.Crop_Year <= meta["train_years"][1]).sum()),
            "year": inputs["Crop_Year"], "indices": indices,
            "area_range": (float(past.Area.min()), float(past.Area.max())), "factors": factors.head(5)}
