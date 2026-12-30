"""Train the LightGBM yield model, test it on later years and save it.

Run from the app folder:  python train_model.py
"""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

from data_utils import CATEGORICAL, FEATURES, KEY, MODEL_DIR, category_lists, load_dataset, make_features

TEST_START = 2017   # train on 1997-2016, test on 2017-2020

# Same settings as lgbm() in src/run_study.py
PARAMS = dict(n_estimators=500, learning_rate=0.05, num_leaves=31, min_child_samples=30, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=42, verbose=-1, n_jobs=4)


def past_average(train, test, keys):
    """Baseline: average past yield for the same keys.

    With no history for the keys, use the crop's average, then the overall average.
    """
    means = train.groupby(keys).Yield.mean().rename("avg").reset_index()
    pred = test[keys].merge(means, on=keys, how="left").avg
    pred.index = test.index
    return pred.fillna(test.Crop.map(train.groupby("Crop").Yield.mean())).fillna(train.Yield.mean())


def scores(actual, pred):
    """All errors are in tonnes per hectare, except the median % error."""
    return {"MAE": round(float(mean_absolute_error(actual, pred)), 4),
            "RMSE": round(float(np.sqrt(np.mean((actual - pred) ** 2))), 4),
            "R2": round(float(r2_score(actual, pred)), 4),
            "Median_pct_error": round(float(np.median(np.abs(pred - actual) / actual) * 100), 2)}


def fit(X, y):
    cats = [c for c in CATEGORICAL if c in X.columns]
    return lgb.LGBMRegressor(**PARAMS).fit(X, y, categorical_feature=cats)


def main():
    df = load_dataset()
    cats = category_lists(df)
    X, y = make_features(df, cats), df.log_yield       # target is log(1 + yield)
    is_train = df.Crop_Year < TEST_START
    train, test = df[is_train], df[~is_train]

    # The app's model, and the same model without State (the paper's inputs)
    model = fit(X[is_train], y[is_train])
    no_state = [f for f in FEATURES if f != "State_c"]
    model_ns = fit(X.loc[is_train, no_state], y[is_train])

    # expm1 undoes log1p, so predictions are back in t/ha
    pred = pd.Series(np.expm1(model.predict(X[~is_train])), index=test.index)
    preds = {
        "LightGBM (used in this app)": pred,
        "LightGBM without state (paper's inputs)": np.expm1(model_ns.predict(X.loc[~is_train, no_state])),
        "Baseline: past average, same crop and state": past_average(train, test, ["Crop", "State"]),
        "Baseline: past average, same crop, state and season": past_average(train, test, KEY),
    }
    table = pd.DataFrame([{"Method": name, **scores(test.Yield, p)} for name, p in preds.items()])

    # Error per crop: the app shows this as the "typical error"
    err = pd.DataFrame({"Crop": test.Crop, "model": (pred - test.Yield).abs(),
                        "base": (preds["Baseline: past average, same crop and state"] - test.Yield).abs()})
    by_crop = err.groupby("Crop").agg(Test_records=("model", "size"), MAE_model=("model", "mean"),
                                      MAE_baseline=("base", "mean")).round(4).reset_index()

    MODEL_DIR.mkdir(exist_ok=True)
    model.booster_.save_model(str(MODEL_DIR / "yield_model.txt"))
    by_crop.to_csv(MODEL_DIR / "test_error_by_crop.csv", index=False)
    meta = {"features": FEATURES, "categories": cats, "target": "log(1 + yield in t/ha)",
            "train_years": [int(train.Crop_Year.min()), int(train.Crop_Year.max())],
            "test_years": [int(test.Crop_Year.min()), int(test.Crop_Year.max())],
            "n_train": len(train), "n_test": len(test), "params": PARAMS,
            "metrics": table.to_dict("records")}
    (MODEL_DIR / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"Train {len(train)} records, test {len(test)} records")
    print(table.to_string(index=False))
    print(f"Lower error than the baseline in {(by_crop.MAE_model < by_crop.MAE_baseline).sum()} of {len(by_crop)} crops")


if __name__ == "__main__":
    main()
