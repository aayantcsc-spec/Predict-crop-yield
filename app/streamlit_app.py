"""Climate-Aware Crop Yield Predictor: the Streamlit pages."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_utils import load_dataset, load_weather
from predict import AVERAGE, FEW_RECORDS, LABELS, get_weather, load_model, predict, select

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#b8c2cc"
st.set_page_config(page_title="Climate-Aware Crop Yield Predictor", page_icon="🌾", layout="wide")


# Cached, so files are read once and not on every click
@st.cache_data
def get_data():
    return load_dataset(), load_weather()


@st.cache_resource
def get_model():
    return load_model()


def pick(label, options, default=None, **kw):
    """A drop-down that starts on `default` when that option exists."""
    options = list(options)
    return st.selectbox(label, options, index=options.index(default) if default in options else 0, **kw)


def style(fig, ytitle, height=300):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                      font=dict(size=14, color="#191919"), hovermode="x unified",
                      legend=dict(orientation="h", y=1.12, x=0))
    fig.update_yaxes(title=ytitle, gridcolor="#e6e6e6", rangemode="tozero")
    fig.update_xaxes(showgrid=False)
    return fig


def show(fig, key):
    st.plotly_chart(fig, key=key, config={"displayModeBar": False})


# ---------------------------------------------------------------- Page 1
def predict_page():
    st.title("Predict crop yield")
    st.caption("A state-level research demo. Not advice for individual farms.")
    df, weather = get_data()
    model, meta, errors = get_model()

    # Each list depends on the choice before it, so only real combinations appear
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        state = pick("State", sorted(df.State.unique()), "Maharashtra", key="p_state")
    in_state = df[df.State == state]
    with c2:
        crop = pick("Crop", sorted(in_state.Crop.unique()), "Rice", key="p_crop")
    with c3:
        season = pick("Season", sorted(in_state[in_state.Crop == crop].Season.unique()), "Kharif", key="p_season")
    past = select(df, state, crop, season)
    with c4:
        # The key holds the selection, so the default resets when it changes
        area = st.number_input("Area (hectares)", min_value=0.0, value=float(round(past.Area.median(), 1)),
                               step=100.0, key=f"area_{state}_{crop}_{season}",
                               help="Starts at the median past area for this selection.")

    years = sorted(weather[(weather.State == state) & (weather.Season == season)].Crop_Year.unique(), reverse=True)
    choice = pick("Weather to use", [AVERAGE] + [int(y) for y in years], key="p_weather",
                  help="Weather for the chosen state and season.")

    if area <= 0:
        st.error("Please enter an area greater than zero.")
        return
    try:
        r = predict(model, meta, errors, df, weather, state, crop, season, area, choice)
    except ValueError as e:
        st.error(str(e))
        return

    used = (f"the {choice} season" if choice != AVERAGE
            else f"the long-term average ({min(years)}–{max(years)})")
    st.info(f"**Weather used:** {used} for {state}, {season}.")
    if r["n_past"] < FEW_RECORDS:
        st.warning(f"Only {r['n_past']} past record(s) exist for this selection. Treat this prediction with extra caution.")
    if r["n_train"] == 0:
        st.warning(f"The model saw no records of this selection in training (up to {meta['train_years'][1]}).")
    low, high = r["area_range"]
    if not low <= area <= high:
        st.warning(f"This area is outside the past range for this selection ({low:,.0f} to {high:,.0f} ha), "
                   "so the prediction is less reliable.")

    m = st.columns(4)
    m[0].metric("Predicted yield", f"{r['yield']:.2f} t/ha")
    m[1].metric("Estimated production", f"{r['production']:,.0f} t", help="Predicted yield × area")
    m[2].metric("Typical error", f"± {r['error']:.2f} t/ha", help=r["error_note"])
    m[3].metric("Past average yield", f"{r['past_average']:.2f} t/ha",
                help=f"Mean of {r['n_past']} past records for this state, crop and season")
    st.caption(f"{r['error_note']}. This is an average error, not a guaranteed range.")

    st.subheader("Top 5 factors behind this prediction")
    for i, f in enumerate(r["factors"].itertuples(), 1):
        up = f.effect_tha >= 0
        st.markdown(f"{i}. **{f.text}** {'▲ raised' if up else '▼ lowered'} the prediction by about "
                    f"{abs(f.effect_tha):.2f} t/ha")
    st.caption("Effects are measured with SHAP against the model's average prediction for all crops. They are approximate, "
               "do not add up exactly, and show what the model used, not what causes yield.")

    with st.expander("Other inputs filled in for you"):
        st.write(f"**Year:** {r['year']}, the latest record for this selection. The model learned from data up to "
                 f"{meta['train_years'][1]}, so it treats later years like {meta['train_years'][1]}.")
        table = pd.DataFrame([{"Weather input": LABELS[k][0], "Value": f"{v:,.{max(LABELS[k][2], 1)}f}",
                               "Unit": LABELS[k][1]} for k, v in r["indices"].items()])
        st.dataframe(table, hide_index=True)


# ---------------------------------------------------------------- Page 2
def dashboard_page():
    st.title("Dashboard")
    df, weather = get_data()
    c1, c2, c3, c4 = st.columns([1, 1, 1, 1.4])
    with c1:
        state = pick("State", sorted(df.State.unique()), "Maharashtra", key="d_state")
    in_state = df[df.State == state]
    with c2:
        crop = pick("Crop", sorted(in_state.Crop.unique()), "Rice", key="d_crop")
    with c3:
        season = pick("Season", sorted(in_state[in_state.Crop == crop].Season.unique()), "Kharif", key="d_season")
    with c4:
        y0, y1 = st.slider("Year range", int(df.Crop_Year.min()), int(df.Crop_Year.max()),
                           (int(df.Crop_Year.min()), int(df.Crop_Year.max())), key="d_years")

    years = range(y0, y1 + 1)
    crop_rows = df[(df.Crop == crop) & (df.Season == season) & df.Crop_Year.between(y0, y1)]
    here = crop_rows[crop_rows.State == state]
    if here.empty:
        st.warning("There are no records for this selection in these years. Try a wider year range.")
        return
    # reindex leaves gaps for missing years, so lines do not hide them
    own = here.groupby("Crop_Year").Yield.mean().reindex(years)
    avg = crop_rows.groupby("Crop_Year").Yield.mean().reindex(years)

    st.subheader(f"{crop} yield over time ({season})")
    fig = go.Figure()
    fig.add_scatter(x=list(years), y=own, name=state, mode="lines+markers", line=dict(color=BLUE, width=2),
                    marker=dict(size=8), hovertemplate="%{y:.2f} t/ha")
    fig.add_scatter(x=list(years), y=avg, name="Average of states with data", mode="lines+markers",
                    line=dict(color=ORANGE, width=2), marker=dict(size=8), hovertemplate="%{y:.2f} t/ha")
    show(style(fig, "Yield (t/ha)", 340), "yield")
    st.caption("Sudden spikes may be errors in the source data. See Limitations on the About page.")
    if y1 == 2020:
        st.caption("The data for 2020 covers only one state, so its average is not comparable with other years.")

    st.subheader(f"Season weather in {state} ({season})")
    w = weather[(weather.State == state) & (weather.Season == season)].set_index("Crop_Year").reindex(years)
    charts = [("Rain_total", "Rainfall", "mm"), ("Heat35_days", "Hot days (35 °C or more)", "days"),
              ("CDD_max", "Longest dry spell", "days")]
    for col, (name, title, unit) in zip(st.columns(3), charts):
        with col:
            st.markdown(f"**{title}**")
            fig = go.Figure(go.Bar(x=list(years), y=w[name], marker=dict(color=BLUE, cornerradius=4),
                                   hovertemplate="%{y:,.0f} " + unit + "<extra></extra>"))
            show(style(fig, unit, 260), name)
    st.caption("Weather is the average of NASA POWER points in the state. NASA rainfall drifts upward over the years, "
               "so do not read its trend as proof of a wetter climate.")

    st.subheader(f"States compared: average {crop} yield, {y0}–{y1} ({season})")
    comp = crop_rows.groupby("State").Yield.agg(["mean", "size"]).sort_values("mean")
    fig = go.Figure(go.Bar(x=comp["mean"], y=comp.index, orientation="h", customdata=comp["size"],
                           marker=dict(color=[BLUE if s == state else GREY for s in comp.index], cornerradius=4),
                           text=comp["mean"].map("{:.2f}".format), textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:.2f} t/ha from %{customdata} records<extra></extra>"))
    style(fig, None, 90 + 26 * len(comp)).update_layout(hovermode="closest")
    fig.update_xaxes(title="Average yield (t/ha)", rangemode="tozero")
    fig.update_yaxes(showgrid=False)
    show(fig, "states")
    st.caption(f"{state} is shown in blue. States may have data for different years.")

    with st.expander("Show the data as a table"):
        st.dataframe(pd.DataFrame({"Year": list(years), f"{state} yield (t/ha)": own.values,
                                   "Average of states (t/ha)": avg.values, "Rainfall (mm)": w.Rain_total.values,
                                   "Hot days": w.Heat35_days.values, "Longest dry spell (days)": w.CDD_max.values}
                                  ).round(2), hide_index=True)
        st.dataframe(comp.iloc[::-1].round(2).rename(columns={"mean": "Average yield (t/ha)", "size": "Records"}))


# ---------------------------------------------------------------- Page 3
def about_page():
    st.title("About this app")
    st.warning("This is a state-level research demo. It is **not advice for individual farms**.")
    df, _ = get_data()
    _, meta, errors = get_model()
    a, b = meta["train_years"], meta["test_years"]

    st.subheader("Data sources")
    st.markdown(f"""
- **Crop records:** Indian states, 1997–2020. P. Kumaresan and V. Ramesh, Mendeley Data,
  [DOI 10.17632/ncw2vbcgnk.2](https://doi.org/10.17632/ncw2vbcgnk.2), CC BY 4.0. This copy came from a public mirror.
  After cleaning: {len(df):,} records, {df.Crop.nunique()} crops, {df.State.nunique()} states.
- **Weather:** daily data at 66 points from the NASA Langley Research Center (LaRC) POWER Project, funded through the
  NASA Earth Science/Applied Science Program.""")

    st.subheader("Method")
    st.markdown(f"""
1. Clean the crop records with the same steps as the study.
2. Turn daily weather into 15 indices per season, such as total rainfall, hot days and the longest dry spell.
3. Train a LightGBM model on crop, season, state, area, year and the weather indices. Production is never an input,
   because yield is production divided by area.
4. The model learns log(1 + yield). Predictions are converted back, so all results here are in t/ha.
5. Explain each prediction with SHAP.

The study's paper tests states the model has never seen, so it leaves state out. This app predicts for known states,
so it adds state as an input. Its results are therefore not the paper's results.""")

    st.subheader("Test results")
    st.write(f"Trained on {a[0]}–{a[1]} ({meta['n_train']:,} records). Tested on {b[0]}–{b[1]} "
             f"({meta['n_test']:,} records) that the model did not see.")
    res = pd.DataFrame(meta["metrics"])
    st.dataframe(res.rename(columns={"MAE": "Average error, MAE (t/ha)", "RMSE": "RMSE (t/ha)", "R2": "R²",
                                     "Median_pct_error": "Median error (%)"}), hide_index=True)
    # Wording is built from the saved numbers, so it stays true after retraining
    model, base, strong = res.iloc[0], res.iloc[2], res.iloc[3]
    word = lambda x, y: "better" if x < y else "worse"
    wins = int((errors.MAE_model < errors.MAE_baseline).sum())
    st.markdown(f"""
- Against the past average for the same crop and state, the model is **{word(model.MAE, base.MAE)} on average error**
  ({model.MAE:.2f} vs {base.MAE:.2f} t/ha) and **{word(model.RMSE, base.RMSE)} on RMSE**
  ({model.RMSE:.2f} vs {base.RMSE:.2f}), which punishes large misses.
- Against the past average that also matches the season, average error is {model.MAE:.2f} vs {strong.MAE:.2f} t/ha.
- The model has a lower average error than the crop-and-state baseline in {wins} of {len(errors)} crops.
- High-yield crops such as sugarcane and banana dominate the overall t/ha errors, so check the error for each crop.""")
    with st.expander("Test error for each crop"):
        st.dataframe(errors.rename(columns={"Test_records": "Test records", "MAE_model": "Model error (t/ha)",
                                            "MAE_baseline": "Baseline error (t/ha)"}))

    st.subheader("Limitations")
    st.markdown("""
- One value stands for a whole state, so differences between districts and farms are hidden.
- Soil type, crop variety, irrigation, pests and prices are not included.
- In the study, adding weather did **not** improve year-ahead forecasts. Do not use this app to forecast a coming season.
- NASA rainfall drifts upward over the years, which can mislead the model.
- The outlier filter was calculated from all years, including the test years, as in the study. The test may look
  slightly better than real use.
- Test data for 2020 covers only one state.
- Some source yields look wrong. For 240 of the cleaned records, the listed yield is more than double, or less than half,
  of production divided by area. Example: Kharif rice in Maharashtra, 1997, is listed as 8.78 t/ha against 1.74 from
  production and area. These records are kept, to match the study, and they can distort past averages.
- Predictions can be too low on average, because the model learns yield on a log scale.""")


pages = [st.Page(predict_page, title="Predict", icon="🌾", default=True),
         st.Page(dashboard_page, title="Dashboard", icon="📊"),
         st.Page(about_page, title="About", icon="ℹ️")]
page = st.navigation(pages, position="top")
try:
    page.run()
except FileNotFoundError as e:
    st.error(f"A required file is missing. {e}")
except ValueError as e:
    st.error(f"The data could not be read correctly. {e}")
