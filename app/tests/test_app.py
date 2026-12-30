"""Run from the app folder:  python -m pytest tests"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
import predict as P  # noqa: E402
from data_utils import FEATURES, KEY, ROOT, WEATHER, load_dataset, load_weather, make_features  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return load_dataset(), load_weather()


@pytest.fixture(scope="module")
def saved():
    return P.load_model()


def test_data_matches_the_study(data):
    study = pd.read_csv(ROOT / "results" / "fused_dataset.csv.gz")
    order = KEY + ["Crop_Year"]
    ours, study = (d.sort_values(order).reset_index(drop=True) for d in (data[0], study))
    assert len(ours) == 19252
    assert (ours[order] == study[order]).all().all()
    assert np.allclose(ours[["Yield"] + WEATHER], study[["Yield"] + WEATHER], atol=1e-3)


def test_production_is_not_an_input(saved):
    assert not any("production" in f.lower() for f in FEATURES)
    assert saved[0].feature_name() == FEATURES == saved[1]["features"]


def test_saved_metrics_match_the_saved_model(data, saved):
    model, meta, _ = saved
    test = data[0][data[0].Crop_Year > meta["train_years"][1]]
    pred = np.expm1(model.predict(make_features(test, meta["categories"])))
    assert len(test) == meta["n_test"]
    assert np.mean(np.abs(pred - test.Yield)) == pytest.approx(meta["metrics"][0]["MAE"], abs=1e-3)


@pytest.mark.parametrize("choice", [P.AVERAGE, 2009])
def test_prediction(data, saved, choice):
    r = P.predict(*saved, *data, "Maharashtra", "Rice", "Kharif", 1000.0, choice)
    assert 0.5 < r["yield"] < 6                          # sensible for rice, in t/ha
    assert r["production"] == pytest.approx(r["yield"] * 1000)
    assert len(r["factors"]) == 5 and r["error"] > 0


def test_every_selection_can_be_predicted(data, saved):
    """Every combination offered has weather and gives a finite, usable yield."""
    df, weather = data
    combos = df.sort_values("Crop_Year").drop_duplicates(KEY, keep="last")
    avg = weather.groupby(["State", "Season"], as_index=False)[WEATHER].mean()
    rows = combos.drop(columns=WEATHER).merge(avg, on=["State", "Season"])
    assert len(rows) == len(combos)
    assert np.isfinite(saved[0].predict(make_features(rows, saved[1]["categories"]))).all()


def test_bad_inputs_give_clear_errors(data, saved):
    with pytest.raises(ValueError, match="greater than zero"):
        P.predict(*saved, *data, "Maharashtra", "Rice", "Kharif", 0, P.AVERAGE)
    with pytest.raises(ValueError, match="no past records"):
        P.predict(*saved, *data, "Delhi", "Cardamom", "Kharif", 10, P.AVERAGE)


@pytest.mark.parametrize("page", ["predict_page", "dashboard_page", "about_page"])
def test_page_opens(page):
    # Run the script with the chosen page as the only one
    code = (APP / "streamlit_app.py").read_text(encoding="utf-8").split("pages = [")[0] + f"\n{page}()\n"
    app = AppTest.from_string(code, default_timeout=60).run()
    assert not app.exception and not app.error
    if page == "predict_page":
        assert len(app.metric) == 4
        app.number_input[0].set_value(0.0).run()
        assert "greater than zero" in app.error[0].value
