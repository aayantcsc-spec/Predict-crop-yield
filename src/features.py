"""Season-level agro-climatic indices from daily NASA POWER data.

For each state, crop year and season, indices are computed at every sample point
and then averaged over the state's points. Two windows are built:
  full  - the whole growing season
  early - the first half of the season (an in-season, earlier forecast)
"""
import numpy as np
import pandas as pd

# (start month, start-year offset, length in months) relative to crop year Y
WINDOWS = {
    "Kharif": (6, 0, 5),       # 1 Jun Y  - 31 Oct Y
    "Autumn": (5, 0, 5),       # 1 May Y  - 30 Sep Y
    "Winter": (7, 0, 6),       # 1 Jul Y  - 31 Dec Y
    "Rabi": (11, 0, 5),        # 1 Nov Y  - 31 Mar Y+1
    "Summer": (3, 1, 4),       # 1 Mar Y+1 - 30 Jun Y+1
    "Whole Year": (6, 0, 12),  # 1 Jun Y  - 31 May Y+1
}

WEATHER = ["Rain_total", "Rain_days", "CDD_max", "Heavy_rain_days", "Rx5day", "Rain_first30",
           "GDD", "Heat35_days", "Heat40_days", "Cold4_days", "Tmax_mean", "Tmin_mean", "DTR_mean",
           "VPD_mean", "Solar_mean"]
WATER = ["PET_total", "Water_balance", "SoilRoot_mean", "SoilRoot_min", "SoilTop_mean",
         "SoilRoot_presow", "Rain_presow30"]


def extraterrestrial_radiation(lat_deg, doy):
    """FAO-56 eq. 21, MJ m-2 day-1."""
    phi = np.deg2rad(lat_deg)
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    delta = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1, 1))
    return 24 * 60 / np.pi * 0.0820 * dr * (ws * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(ws))


def add_daily_derived(d):
    d = d.copy()
    doy = d.Date.dt.dayofyear.values
    ra = extraterrestrial_radiation(d.Lat.values, doy)
    rng = np.clip(d.T2M_MAX - d.T2M_MIN, 0, None)
    d["PET"] = 0.0023 * 0.408 * ra * (d.T2M + 17.8) * np.sqrt(rng)  # Hargreaves, mm/day
    es = lambda t: 0.6108 * np.exp(17.27 * t / (t + 237.3))
    d["VPD"] = (es(d.T2M_MAX) + es(d.T2M_MIN)) / 2 - es(d.T2M) * d.RH2M / 100
    d["GDDd"] = np.clip((np.clip(d.T2M_MAX, None, 30) + np.clip(d.T2M_MIN, 10, None)) / 2 - 10, 0, None)
    return d


def max_run(mask):
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0
        best = max(best, cur)
    return best


def window_indices(w, pre):
    p = w.PRECTOTCORR.values
    rx5 = pd.Series(p).rolling(5, min_periods=1).sum().max()
    return {
        "Rain_total": p.sum(),
        "Rain_days": (p >= 2.5).sum(),               # IMD rainy-day threshold
        "CDD_max": max_run(p < 1.0),                 # longest dry spell (days)
        "Heavy_rain_days": (p >= 64.5).sum(),        # IMD 'heavy rain' threshold
        "Rx5day": rx5,
        "Rain_first30": p[:30].sum(),
        "GDD": w.GDDd.sum(),
        "Heat35_days": (w.T2M_MAX >= 35).sum(),
        "Heat40_days": (w.T2M_MAX >= 40).sum(),
        "Cold4_days": (w.T2M_MIN <= 4).sum(),
        "Tmax_mean": w.T2M_MAX.mean(),
        "Tmin_mean": w.T2M_MIN.mean(),
        "DTR_mean": (w.T2M_MAX - w.T2M_MIN).mean(),
        "VPD_mean": w.VPD.mean(),
        "Solar_mean": w.ALLSKY_SFC_SW_DWN.mean(),
        "PET_total": w.PET.sum(),
        "Water_balance": p.sum() - w.PET.sum(),
        "SoilRoot_mean": w.GWETROOT.mean(),
        "SoilRoot_min": w.GWETROOT.min(),
        "SoilTop_mean": w.GWETTOP.mean(),
        "SoilRoot_presow": pre.GWETROOT.mean(),
        "Rain_presow30": pre.PRECTOTCORR.sum(),
    }


def build_season_indices(daily, years):
    daily = add_daily_derived(daily)
    out = []
    for (state, point), d in daily.groupby(["State", "Point"]):
        d = d.set_index("Date").sort_index()
        for y in years:
            for season, (m0, yoff, n) in WINDOWS.items():
                start = pd.Timestamp(year=y + yoff, month=m0, day=1)
                end = start + pd.DateOffset(months=n) - pd.Timedelta(days=1)
                mid = start + (end - start) / 2
                pre = d.loc[start - pd.Timedelta(days=30): start - pd.Timedelta(days=1)]
                for win, stop in (("full", end), ("early", mid)):
                    w = d.loc[start:stop]
                    if len(w) < 20:
                        continue
                    rec = window_indices(w, pre)
                    rec.update(State=state, Point=point, Crop_Year=y, Season=season, Window=win)
                    out.append(rec)
    pts = pd.DataFrame(out)
    return pts.groupby(["State", "Crop_Year", "Season", "Window"], as_index=False)[WEATHER + WATER].mean()
