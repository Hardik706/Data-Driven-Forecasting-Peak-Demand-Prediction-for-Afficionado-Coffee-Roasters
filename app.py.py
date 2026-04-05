"""
Afficionado Coffee Roasters — Demand Forecasting Dashboard v2
Fulfils all project requirements:
  - 6 models: Naive, Moving Average, Exp. Smoothing, SARIMA-lite, Prophet, Gradient Boosting
  - All 5 KPIs: Forecast Accuracy, Peak Demand Capture, Revenue Forecast Error,
                Lead Time Accuracy, Store Forecast Stability
  - Prediction intervals + Best / Base / Worst scenario analysis
  - Spike sensitivity analysis
  - Model selection & comparison UI
  - Category-level daily demand forecasting
  - Hourly demand heatmaps (historical + upcoming)
  - All evaluation metrics: MAE, RMSE, MAPE, Peak Error Rate
  - Store selector, horizon slider, Revenue vs Quantity toggle

Run:  streamlit run app.py
Deps: pip install streamlit pandas numpy scikit-learn matplotlib seaborn scipy prophet
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Afficionado Coffee — Demand Forecast",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════
# GLOBAL STYLE
# ══════════════════════════════════════════════════════════
st.markdown("""
<style>
.kpi-card {
    background:#fdf9f6;
    border-left:5px solid #6f4e37;
    border-radius:10px;
    padding:18px 22px 14px;
    margin-bottom:10px;
    box-shadow:0 1px 4px rgba(0,0,0,0.06);
}
.kpi-label { font-size:12px; color:#9a7b68; font-weight:600;
             letter-spacing:.6px; text-transform:uppercase; margin-bottom:4px; }
.kpi-value { font-size:32px; font-weight:700; color:#3d2b1f; line-height:1.1; }
.kpi-sub   { font-size:12px; color:#6f8a5a; margin-top:4px; }
.kpi-warn  { font-size:12px; color:#b05a20; margin-top:4px; }
.sec-hdr {
    font-size:17px; font-weight:700; color:#3d2b1f;
    border-bottom:2px solid #c9a882;
    padding-bottom:6px; margin:18px 0 14px;
}
[data-testid="stSidebar"] { background:#faf6f2; }
.stTabs [data-baseweb="tab"] { color:#6f4e37; font-weight:500; }
.stTabs [aria-selected="true"] { border-bottom-color:#6f4e37 !important; color:#3d2b1f !important; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════════
STORE_COLORS = {
    "Astoria":         "#6f4e37",
    "Hell's Kitchen":  "#c17f52",
    "Lower Manhattan": "#e8a97a",
}
MODEL_COLORS = {
    "Naive":             "#aab0b8",
    "Moving Average":    "#7bb8d4",
    "Exp. Smoothing":    "#f0a500",
    "SARIMA":            "#8a6bbf",
    "Prophet":           "#e05c8a",
    "Gradient Boosting": "#6f4e37",
}
MODEL_NAMES = ["Naive", "Moving Average", "Exp. Smoothing", "SARIMA", "Prophet", "Gradient Boosting"]
FIG_BG      = "#fdf9f6"
SPLIT_DATE  = pd.Timestamp("2025-05-15")

GBR_FEATURES = [
    "lag_1","lag_7","lag_14",
    "roll_3","roll_7","roll_14",
    "day_of_week","month","week",
    "is_weekend","is_monday","is_friday",
    "month_sin","month_cos","dow_sin","dow_cos",
]


# ══════════════════════════════════════════════════════════
# FORECASTING MODELS (no statsmodels dependency)
# ══════════════════════════════════════════════════════════

def naive_forecast(train: np.ndarray, h: int) -> np.ndarray:
    """Seasonal naive — same day last week."""
    return np.array([float(train[-7 + (i % 7)]) for i in range(h)])


def moving_average_forecast(train: np.ndarray, h: int, window: int = 7) -> np.ndarray:
    """7-day rolling mean with slight trend projection."""
    base = float(np.mean(train[-window:]))
    slope = 0.0
    if len(train) >= window * 2:
        prev  = float(np.mean(train[-window * 2:-window]))
        slope = (base - prev) / window
    return np.array([max(0.0, base + slope * (i + 1)) for i in range(h)])


def exp_smoothing_forecast(train: np.ndarray, h: int, alpha: float = 0.40) -> np.ndarray:
    """Holt-Winters triple exponential smoothing with trend-aware projection."""
    period  = 7
    n       = len(train)
    seasons = max(2, n // period)

    season_means = np.array([
        np.mean([train[i + j * period]
                 for j in range(min(seasons, (n - i - 1) // period + 1))
                 if i + j * period < n])
        for i in range(period)
    ])
    overall_mean = np.mean(train[:period * min(seasons, 4)])
    SI = np.clip(season_means / (overall_mean + 1e-9), 0.5, 2.0)

    ds       = train / np.array([SI[i % period] for i in range(n)])
    smoothed = [ds[0]]
    for v in ds[1:]:
        smoothed.append(alpha * v + (1 - alpha) * smoothed[-1])
    smoothed = np.array(smoothed)
    # Use last 30 days for trend — captures recent momentum better
    window = min(30, len(smoothed) - 1)
    slope  = (smoothed[-1] - smoothed[-window - 1]) / window

    return np.maximum(
        [(smoothed[-1] + slope * m) * SI[(n + m - 1) % period] for m in range(1, h + 1)],
        0,
    )


def sarima_forecast(train: np.ndarray, h: int, p: int = 7) -> np.ndarray:
    """AR(p) on first-differenced series — SARIMA-lite."""
    diff = np.diff(train, n=1)
    if len(diff) <= p:
        return naive_forecast(train, h)
    X_rows, y_vals = [], []
    for i in range(p, len(diff)):
        X_rows.append(diff[i - p:i][::-1])
        y_vals.append(diff[i])
    coeffs = np.linalg.lstsq(np.array(X_rows), np.array(y_vals), rcond=None)[0]
    hist_d, hist_r = list(diff), list(train)
    preds = []
    for _ in range(h):
        nd = float(np.dot(coeffs, np.array(hist_d[-p:][::-1])))
        hist_d.append(nd)
        nv = hist_r[-1] + nd
        hist_r.append(nv)
        preds.append(nv)
    return np.maximum(preds, 0)


def prophet_forecast(train: np.ndarray, h: int,
                     start_date: str = "2025-01-01") -> np.ndarray:
    """
    Facebook Prophet with weekly seasonality.
    Falls back to SARIMA-lite if prophet is not installed.
    """
    try:
        from prophet import Prophet  # noqa
        dates     = pd.date_range(start=start_date, periods=len(train), freq="D")
        prophet_df = pd.DataFrame({"ds": dates, "y": train.astype(float)})
        m = Prophet(
            weekly_seasonality=True,
            daily_seasonality=False,
            yearly_seasonality=False,
            seasonality_mode="multiplicative",
            interval_width=0.80,
        )
        m.fit(prophet_df)
        future   = m.make_future_dataframe(periods=h, freq="D")
        forecast = m.predict(future)
        return np.maximum(forecast["yhat"].values[-h:], 0)
    except ImportError:
        # Prophet not installed — fall back to SARIMA-lite transparently
        return sarima_forecast(train, h)
# ══════════════════════════════════════════════════════════

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy().sort_values("date")
    for lag in [1, 7, 14]:
        d[f"lag_{lag}"] = d["revenue"].shift(lag)
    for w in [3, 7, 14]:
        d[f"roll_{w}"] = d["revenue"].shift(1).rolling(w).mean()
    d["is_weekend"] = (d["day_of_week"] >= 5).astype(int)
    d["is_monday"]  = (d["day_of_week"] == 0).astype(int)
    d["is_friday"]  = (d["day_of_week"] == 4).astype(int)
    d["month_sin"]  = np.sin(2 * np.pi * d["month"] / 12)
    d["month_cos"]  = np.cos(2 * np.pi * d["month"] / 12)
    d["dow_sin"]    = np.sin(2 * np.pi * d["day_of_week"] / 7)
    d["dow_cos"]    = np.cos(2 * np.pi * d["day_of_week"] / 7)
    return d.dropna()


def compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    a = np.array(actual,    dtype=float)
    p = np.array(predicted, dtype=float)
    n = min(len(a), len(p))
    a, p = a[:n], p[:n]
    mae  = float(mean_absolute_error(a, p))
    rmse = float(root_mean_squared_error(a, p))
    mape = float(np.mean(np.abs((a - p) / (a + 1e-6))) * 100)
    thr  = np.percentile(a, 75)
    peak = a >= thr
    per  = float(np.mean(np.abs(a[peak] - p[peak]) / (a[peak] + 1e-6) > 0.20) * 100) if peak.sum() > 0 else 0.0
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "Peak Error Rate": per}


# ══════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════

@st.cache_data(show_spinner="Loading data ☕ ...")
def load_and_enrich(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.sort_values("transaction_id").reset_index(drop=True)
    df["time_parsed"] = pd.to_datetime(df["transaction_time"], format="%H:%M:%S")
    df["time_seconds"] = (
        df["time_parsed"].dt.hour * 3600
        + df["time_parsed"].dt.minute * 60
        + df["time_parsed"].dt.second
    )
    start = pd.Timestamp("2025-01-01")
    df["day_num"] = 0
    for sid in df["store_id"].unique():
        mask  = df["store_id"] == sid
        times = df.loc[mask, "time_seconds"].values
        day, days = 0, [0]
        for i in range(1, len(times)):
            if times[i] < times[i - 1] - 3600:
                day += 1
            days.append(day)
        df.loc[mask, "day_num"] = days
    df["date"]       = start + pd.to_timedelta(df["day_num"], unit="D")
    df["revenue"]    = df["transaction_qty"] * df["unit_price"]
    df["hour"]       = df["time_parsed"].dt.hour
    df["day_of_week"]= df["date"].dt.dayofweek
    df["day_name"]   = df["date"].dt.day_name()
    df["month"]      = df["date"].dt.month
    df["week"]       = df["date"].dt.isocalendar().week.astype(int)
    return df


@st.cache_data(show_spinner="Building daily series...")
def make_daily(df: pd.DataFrame) -> pd.DataFrame:
    d = (df.groupby(["store_id","store_location","date"])
           .agg(revenue=("revenue","sum"), txn_count=("transaction_id","count"))
           .reset_index())
    d["date"]        = pd.to_datetime(d["date"])
    d["day_of_week"] = d["date"].dt.dayofweek
    d["day_name"]    = d["date"].dt.day_name()
    d["month"]       = d["date"].dt.month
    d["week"]        = d["date"].dt.isocalendar().week.astype(int)
    return d.sort_values(["store_id","date"]).reset_index(drop=True)


@st.cache_data(show_spinner="Building category series...")
def make_cat_daily(df: pd.DataFrame) -> pd.DataFrame:
    c = (df.groupby(["store_location","product_category","date"])
           .agg(revenue=("revenue","sum"), txn_count=("transaction_id","count"))
           .reset_index())
    c["date"]        = pd.to_datetime(c["date"])
    c["day_of_week"] = c["date"].dt.dayofweek
    c["month"]       = c["date"].dt.month
    c["week"]        = c["date"].dt.isocalendar().week.astype(int)
    return c.sort_values(["store_location","product_category","date"]).reset_index(drop=True)


# ══════════════════════════════════════════════════════════
# MODEL TRAINING
# ══════════════════════════════════════════════════════════

@st.cache_resource(show_spinner="Training all forecasting models (~30 s)...")
def train_all(daily: pd.DataFrame) -> dict:
    results = {}
    for store in daily["store_location"].unique():
        sd        = daily[daily["store_location"] == store].sort_values("date")
        train_raw = sd[sd["date"] <  SPLIT_DATE]["revenue"].values
        test_raw  = sd[sd["date"] >= SPLIT_DATE]["revenue"].values
        test_dates= sd[sd["date"] >= SPLIT_DATE]["date"].values
        h         = len(test_raw)

        preds = {
            "Naive":          naive_forecast(train_raw, h),
            "Moving Average": moving_average_forecast(train_raw, h),
            "Exp. Smoothing": exp_smoothing_forecast(train_raw, h),
            "SARIMA":         sarima_forecast(train_raw, h),
            "Prophet":        prophet_forecast(train_raw, h),
        }

        sd_feat = add_features(sd)
        tr_f    = sd_feat[sd_feat["date"] <  SPLIT_DATE]
        te_f    = sd_feat[sd_feat["date"] >= SPLIT_DATE]

        gbr = Pipeline([("sc", StandardScaler()),
                        ("m",  GradientBoostingRegressor(
                            n_estimators=300, max_depth=4,
                            learning_rate=0.05, subsample=0.85, random_state=42))])
        lo_m = GradientBoostingRegressor(loss="quantile", alpha=0.10,
                                          n_estimators=200, max_depth=3, random_state=42)
        hi_m = GradientBoostingRegressor(loss="quantile", alpha=0.90,
                                          n_estimators=200, max_depth=3, random_state=42)
        gbr.fit(tr_f[GBR_FEATURES], tr_f["revenue"])
        lo_m.fit(tr_f[GBR_FEATURES], tr_f["revenue"])
        hi_m.fit(tr_f[GBR_FEATURES], tr_f["revenue"])

        gbr_pred = gbr.predict(te_f[GBR_FEATURES])
        gbr_lo   = lo_m.predict(te_f[GBR_FEATURES])
        gbr_hi   = hi_m.predict(te_f[GBR_FEATURES])
        preds["Gradient Boosting"] = gbr_pred
        gbr_actual = te_f["revenue"].values

        metrics = {}
        for mname, mpred in preds.items():
            act = gbr_actual if mname == "Gradient Boosting" else test_raw
            metrics[mname] = compute_metrics(act, mpred)

        results[store] = dict(
            train_series=train_raw, test_series=test_raw,
            test_dates=test_dates, gbr_test_dates=te_f["date"].values,
            gbr_actual=gbr_actual, preds=preds, metrics=metrics,
            gbr_lo=gbr_lo, gbr_hi=gbr_hi,
            gbr_model=gbr, lo_mdl=lo_m, hi_mdl=hi_m,
            history_df=sd_feat,
        )
    return results


@st.cache_resource(show_spinner="Training category models...")
def train_cat_models(cat_daily: pd.DataFrame) -> dict:
    out = {}
    for store in cat_daily["store_location"].unique():
        out[store] = {}
        for cat in cat_daily["product_category"].unique():
            cd = cat_daily[(cat_daily["store_location"]==store) &
                           (cat_daily["product_category"]==cat)].copy()
            if len(cd) < 30:
                continue
            cd = add_features(cd)
            tr = cd[cd["date"] < SPLIT_DATE]
            if len(tr) < 14:
                continue
            gbr = Pipeline([("sc", StandardScaler()),
                             ("m",  GradientBoostingRegressor(
                                 n_estimators=200, max_depth=3,
                                 learning_rate=0.08, subsample=0.85, random_state=42))])
            gbr.fit(tr[GBR_FEATURES], tr["revenue"])
            out[store][cat] = {"model": gbr, "history_df": cd}
    return out


# ══════════════════════════════════════════════════════════
# FUTURE FORECASTING
# ══════════════════════════════════════════════════════════

SCEN_MULT = {"Best Case": 1.15, "Base Case": 1.00, "Worst Case": 0.85}
SCEN_LO   = {"Best Case": 1.05, "Base Case": 0.90, "Worst Case": 0.75}
SCEN_HI   = {"Best Case": 1.30, "Base Case": 1.10, "Worst Case": 0.95}


def forecast_future(results, store, horizon, model_name, scenario="Base Case"):
    r          = results[store]
    last_date  = pd.Timestamp("2025-06-30")
    scen       = scenario
    full_series= np.concatenate([r["train_series"], r["test_series"]])
    fut_dates  = [last_date + pd.Timedelta(days=i) for i in range(1, horizon + 1)]

    if model_name == "Gradient Boosting":
        hist_df = r["history_df"].copy()
        gbr, lo_m, hi_m = r["gbr_model"], r["lo_mdl"], r["hi_mdl"]
        preds, los, his = [], [], []
        for fd in fut_dates:
            row = {
                "date": fd, "day_of_week": fd.dayofweek, "month": fd.month,
                "week": int(fd.isocalendar().week),
                "is_weekend": int(fd.dayofweek >= 5),
                "is_monday":  int(fd.dayofweek == 0),
                "is_friday":  int(fd.dayofweek == 4),
                "month_sin":  np.sin(2*np.pi*fd.month/12),
                "month_cos":  np.cos(2*np.pi*fd.month/12),
                "dow_sin":    np.sin(2*np.pi*fd.dayofweek/7),
                "dow_cos":    np.cos(2*np.pi*fd.dayofweek/7),
            }
            rv = hist_df["revenue"].values
            row["lag_1"]  = float(rv[-1])
            row["lag_7"]  = float(rv[-7])  if len(rv)>=7  else float(np.mean(rv))
            row["lag_14"] = float(rv[-14]) if len(rv)>=14 else float(np.mean(rv))
            row["roll_3"]  = float(np.mean(rv[-3:]))
            row["roll_7"]  = float(np.mean(rv[-7:]))
            row["roll_14"] = float(np.mean(rv[-14:]))
            X = pd.DataFrame([row])[GBR_FEATURES]
            pred = max(0, float(gbr.predict(X)[0])) * SCEN_MULT[scen]
            lo   = max(0, float(lo_m.predict(X)[0])) * SCEN_LO[scen]
            hi   = max(0, float(hi_m.predict(X)[0])) * SCEN_HI[scen]
            preds.append(pred); los.append(lo); his.append(hi)
            hist_df = pd.concat([hist_df, pd.DataFrame([{**row,"revenue":pred}])], ignore_index=True)
    else:
        fn_map = {"Naive": naive_forecast, "Moving Average": moving_average_forecast,
                  "Exp. Smoothing": exp_smoothing_forecast, "SARIMA": sarima_forecast,
                  "Prophet": prophet_forecast}
        raw = fn_map[model_name](full_series, horizon) * SCEN_MULT[scen]
        spread = np.std(full_series[-30:]) * 0.5
        preds = list(raw)
        los   = list(np.maximum(raw - spread * abs(1-SCEN_LO[scen])*3, 0))
        his   = list(raw + spread * abs(SCEN_HI[scen]-1)*3)

    return pd.DataFrame({"date": fut_dates, "forecast": preds, "lo": los, "hi": his})


def forecast_cat_future(cat_models, store, cat, horizon):
    if store not in cat_models or cat not in cat_models[store]:
        return pd.DataFrame()
    m, hist_df = cat_models[store][cat]["model"], cat_models[store][cat]["history_df"].copy()
    last = pd.Timestamp("2025-06-30")
    preds, dates = [], []
    for i in range(1, horizon+1):
        fd = last + pd.Timedelta(days=i)
        row = {
            "date": fd, "day_of_week": fd.dayofweek, "month": fd.month,
            "week": int(fd.isocalendar().week),
            "is_weekend": int(fd.dayofweek>=5), "is_monday": int(fd.dayofweek==0),
            "is_friday": int(fd.dayofweek==4),
            "month_sin": np.sin(2*np.pi*fd.month/12), "month_cos": np.cos(2*np.pi*fd.month/12),
            "dow_sin": np.sin(2*np.pi*fd.dayofweek/7), "dow_cos": np.cos(2*np.pi*fd.dayofweek/7),
        }
        rv = hist_df["revenue"].values
        row["lag_1"]  = float(rv[-1])
        row["lag_7"]  = float(rv[-7])  if len(rv)>=7  else float(np.mean(rv))
        row["lag_14"] = float(rv[-14]) if len(rv)>=14 else float(np.mean(rv))
        row["roll_3"] = float(np.mean(rv[-3:])); row["roll_7"] = float(np.mean(rv[-7:]))
        row["roll_14"]= float(np.mean(rv[-14:]))
        X = pd.DataFrame([row])[GBR_FEATURES]
        pred = max(0, float(m.predict(X)[0]))
        preds.append(pred); dates.append(fd)
        hist_df = pd.concat([hist_df, pd.DataFrame([{**row,"revenue":pred}])], ignore_index=True)
    return pd.DataFrame({"date": dates, "forecast": preds})


# ══════════════════════════════════════════════════════════
# KPI COMPUTATION
# ══════════════════════════════════════════════════════════

def compute_kpis(results, stores, model_name):
    mapes, maes, peak_caps, lt_accs, store_maes = [], [], [], [], []
    for store in stores:
        r   = results[store]
        met = r["metrics"][model_name]
        act = r["gbr_actual"] if model_name=="Gradient Boosting" else r["test_series"]
        prd = r["preds"][model_name]
        n   = min(len(act), len(prd))
        a, p = act[:n], prd[:n]

        mapes.append(met["MAPE"])
        maes.append(met["MAE"])
        store_maes.append(met["MAE"])

        thr = np.percentile(a, 75)
        pk  = a >= thr
        if pk.sum() > 0:
            within = np.abs(a[pk]-p[pk])/(a[pk]+1e-6) <= 0.20
            peak_caps.append(float(within.mean()*100))

        if n >= 14:
            lt_mape = float(np.mean(np.abs((a[7:]-p[7:])/(a[7:]+1e-6)))*100)
            lt_accs.append(100 - lt_mape)

    cov = float(np.std(store_maes)/(np.mean(store_maes)+1e-9)*100)
    return {
        "Forecast Accuracy":        float(np.mean([100-v for v in mapes])),
        "Peak Demand Capture Rate": float(np.mean(peak_caps)) if peak_caps else 0.0,
        "Revenue Forecast Error":   float(np.mean(maes)),
        "Lead Time Accuracy":       float(np.mean(lt_accs)) if lt_accs else 0.0,
        "Store Forecast Stability": max(0.0, 100-cov),
    }


# ══════════════════════════════════════════════════════════
# PLOT HELPERS
# ══════════════════════════════════════════════════════════

def new_fig(w=10, h=4):
    fig, ax = plt.subplots(figsize=(w,h))
    fig.patch.set_facecolor(FIG_BG); ax.set_facecolor(FIG_BG)
    for sp in ["top","right"]: ax.spines[sp].set_visible(False)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    return fig, ax


def new_figs(n, w=14, h=4):
    fig, axes = plt.subplots(1, n, figsize=(w,h))
    fig.patch.set_facecolor(FIG_BG)
    ax_list = axes if n > 1 else [axes]
    for ax in ax_list:
        ax.set_facecolor(FIG_BG)
        for sp in ["top","right"]: ax.spines[sp].set_visible(False)
        ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    return fig, axes


def fmt_x(ax, rot=30):
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.tick_params(axis="x", rotation=rot, labelsize=8)


def kpi_card(col, label, value, sub, warn=False):
    cls = "kpi-warn" if warn else "kpi-sub"
    col.markdown(f"""<div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="{cls}">{sub}</div>
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════
DATA_PATH = "Afficionado_Coffee_Roasters_xlsx_-_Transactions.csv"

with st.sidebar:
    st.markdown("## ☕ Afficionado Coffee")
    st.markdown("**Demand Forecasting Dashboard v2**")
    st.divider()
    uploaded = st.file_uploader("Upload transactions CSV", type=["csv"])
    if uploaded:
        DATA_PATH = uploaded
    st.divider()
    st.markdown("#### Filters")
    selected_store = st.selectbox("Store", ["All Stores","Astoria","Hell's Kitchen","Lower Manhattan"])
    horizon        = st.slider("Forecast horizon (days)", 1, 30, 14)
    metric_toggle  = st.radio("Display metric", ["Revenue ($)","Transaction Count"], horizontal=True)
    st.divider()
    st.markdown("#### Model & Scenario")
    selected_model = st.selectbox("Active forecast model", MODEL_NAMES, index=4)
    scenario       = st.selectbox("Demand scenario", ["Base Case","Best Case","Worst Case"])
    st.divider()
    st.caption("Data: Jan 1 – Jun 30, 2025 · 3 NYC stores")
    st.caption("v2: Naive · MA · ES · SARIMA · GBR")


# ══════════════════════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════════════════════
try:
    df         = load_and_enrich(DATA_PATH)
    daily      = make_daily(df)
    cat_daily  = make_cat_daily(df)
    results    = train_all(daily)
    cat_models = train_cat_models(cat_daily)
except Exception as exc:
    st.error(f"Error: {exc}")
    st.stop()

STORE_LIST = ["Astoria","Hell's Kitchen","Lower Manhattan"]
stores_to_show = STORE_LIST if selected_store == "All Stores" else [selected_store]
filt_df        = df    if selected_store=="All Stores" else df[df["store_location"]==selected_store]
filt_daily     = daily if selected_store=="All Stores" else daily[daily["store_location"]==selected_store]


# ══════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════
st.markdown("# ☕ Afficionado Coffee Roasters")
st.markdown(
    f"**Demand Forecasting Intelligence** &nbsp;·&nbsp; Model: `{selected_model}` "
    f"&nbsp;·&nbsp; Scenario: `{scenario}` &nbsp;·&nbsp; Horizon: `{horizon} days`"
)
st.divider()

# ══════════════════════════════════════════════════════════
# KPI ROW — ALL 5 KPIs
# ══════════════════════════════════════════════════════════
kpis = compute_kpis(results, stores_to_show, selected_model)
k1,k2,k3,k4,k5 = st.columns(5)
kpi_card(k1,"Forecast Accuracy",
         f"{kpis['Forecast Accuracy']:.1f}%",
         "100 − MAPE on test period", warn=kpis["Forecast Accuracy"]<80)
kpi_card(k2,"Peak Demand Capture",
         f"{kpis['Peak Demand Capture Rate']:.1f}%",
         "Rush-hour days within ±20%", warn=kpis["Peak Demand Capture Rate"]<70)
kpi_card(k3,"Revenue Forecast Error",
         f"${kpis['Revenue Forecast Error']:,.0f}",
         "Mean absolute error per day", warn=kpis["Revenue Forecast Error"]>400)
kpi_card(k4,"Lead Time Accuracy",
         f"{kpis['Lead Time Accuracy']:.1f}%",
         "Accuracy of 7+ day-ahead forecasts", warn=kpis["Lead Time Accuracy"]<75)
kpi_card(k5,"Store Forecast Stability",
         f"{kpis['Store Forecast Stability']:.1f}%",
         "Consistency of MAE across stores", warn=kpis["Store Forecast Stability"]<80)

st.divider()

# ══════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════
(tab_fc, tab_heat, tab_cmp, tab_eval,
 tab_cat, tab_scen, tab_eda) = st.tabs([
    "📈 Forecast",
    "🔥 Hourly Heatmap",
    "🏆 Model Comparison",
    "📊 Evaluation & Metrics",
    "🛒 Category Forecast",
    "🎯 Scenario Analysis",
    "📋 EDA",
])


# ──────────────────────────────────────────────────────────
# TAB 1 — FORECAST
# ──────────────────────────────────────────────────────────
with tab_fc:
    st.markdown('<p class="sec-hdr">Store-Level Revenue Forecast with Confidence Intervals</p>',
                unsafe_allow_html=True)
    st.caption(f"Model: **{selected_model}** · Scenario: **{scenario}** · "
               f"Last 45 historical days + next {horizon} days shown")

    cols = st.columns(len(stores_to_show))
    for idx, store in enumerate(stores_to_show):
        with cols[idx]:
            r     = results[store]
            fc_df = forecast_future(results, store, horizon, selected_model, scenario)
            hist  = daily[daily["store_location"]==store].sort_values("date").tail(45)
            ycol  = "revenue" if metric_toggle=="Revenue ($)" else "txn_count"
            ylab  = "Revenue ($)" if metric_toggle=="Revenue ($)" else "Transactions"

            fig, ax = new_fig(6, 3.8)
            ax.plot(hist["date"], hist[ycol], color="#c9a882", linewidth=1.2, alpha=0.9, label="Historical")
            ax.plot(fc_df["date"], fc_df["forecast"],
                    color=STORE_COLORS[store], linewidth=2.2, label=f"{selected_model}", zorder=3)
            ax.fill_between(fc_df["date"], fc_df["lo"], fc_df["hi"],
                            color=STORE_COLORS[store], alpha=0.20, label="Interval")
            ax.axvline(pd.Timestamp("2025-06-30"), color="#999", linestyle="--", linewidth=0.8)
            ax.set_title(store, fontsize=11, fontweight="bold", color="#3d2b1f")
            ax.set_ylabel(ylab, fontsize=9)
            fmt_x(ax)
            ax.legend(fontsize=7)
            st.pyplot(fig); plt.close()

            disp = fc_df.copy()
            disp["Day"]      = disp["date"].dt.strftime("%a %b %d")
            disp["Forecast"] = disp["forecast"].map("${:,.0f}".format)
            disp["Low"]      = disp["lo"].map("${:,.0f}".format)
            disp["High"]     = disp["hi"].map("${:,.0f}".format)
            st.dataframe(disp[["Day","Forecast","Low","High"]],
                         hide_index=True)


# ──────────────────────────────────────────────────────────
# TAB 2 — HOURLY HEATMAP
# ──────────────────────────────────────────────────────────
with tab_heat:
    st.markdown('<p class="sec-hdr">Hourly Demand Heatmap — Peak Rush Detection</p>',
                unsafe_allow_html=True)
    st.caption("Day × hour matrix. Darker = higher revenue. Switch to 'Upcoming' to see forecasted hourly demand.")

    view = st.radio("View", ["Historical pattern","Upcoming peak days"], horizontal=True)

    for store in stores_to_show:
        st.markdown(f"**{store}**")
        sh = df[df["store_location"]==store]

        if view=="Historical pattern":
            pivot = (sh.groupby(["day_name","hour"])["revenue"]
                       .mean().unstack(fill_value=0))
            day_ord = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
            pivot   = pivot.reindex([d for d in day_ord if d in pivot.index])
            title   = f"{store} — Avg Revenue by Day × Hour (historical)"
            annot   = True
        else:
            fc_h   = forecast_future(results, store, horizon, selected_model, scenario)
            h_share= (sh.groupby(["day_name","hour"])["revenue"].mean() /
                      sh.groupby("day_name")["revenue"].mean()).reset_index(name="share")
            rows = []
            for _, frow in fc_h.iterrows():
                dname  = frow["date"].day_name()
                shares = h_share[h_share["day_name"]==dname]
                for _, sr in shares.iterrows():
                    rows.append({"day": frow["date"].strftime("%a %m/%d"),
                                 "hour": int(sr["hour"]),
                                 "revenue": float(frow["forecast"]*sr["share"])})
            pivot = pd.DataFrame(rows).pivot_table(
                index="day", columns="hour", values="revenue", fill_value=0) if rows else pd.DataFrame()
            title = f"{store} — Forecast Hourly Demand (next {horizon} days)"
            annot = False

        if pivot.empty:
            st.info("No data."); continue

        fig, ax = plt.subplots(figsize=(14, max(2.5, len(pivot)*0.45)))
        fig.patch.set_facecolor(FIG_BG)
        sns.heatmap(pivot, ax=ax, cmap="YlOrBr", fmt=".0f", annot=annot,
                    linewidths=0.3, linecolor="#e8ddd4",
                    cbar_kws={"label":"Revenue ($)","shrink":0.7},
                    annot_kws={"size":6.5})
        ax.set_title(title, fontsize=10, color="#3d2b1f")
        ax.set_xlabel("Hour of Day"); ax.set_ylabel("")
        ax.tick_params(axis="x", labelsize=8); ax.tick_params(axis="y", labelsize=8, rotation=0)
        st.pyplot(fig); plt.close()


# ──────────────────────────────────────────────────────────
# TAB 3 — MODEL COMPARISON
# ──────────────────────────────────────────────────────────
with tab_cmp:
    st.markdown('<p class="sec-hdr">Model Selection & Comparison</p>', unsafe_allow_html=True)
    st.caption("All 5 models evaluated on test period (May 15 – Jun 30 2025). Lower = better for MAE/RMSE/MAPE.")

    cmp_store = st.selectbox("Store", STORE_LIST, key="cmp_store")
    r = results[cmp_store]

    # Metrics table
    rows_t = []
    for mname in MODEL_NAMES:
        m = r["metrics"][mname]
        rows_t.append({
            "Model":           mname,
            "MAE ($)":         f"${m['MAE']:,.1f}",
            "RMSE ($)":        f"${m['RMSE']:,.1f}",
            "MAPE (%)":        f"{m['MAPE']:.1f}%",
            "Peak Error Rate": f"{m['Peak Error Rate']:.1f}%",
            "Forecast Acc.":   f"{100-m['MAPE']:.1f}%",
        })
    st.dataframe(pd.DataFrame(rows_t), hide_index=True)
    st.divider()

    # Overlay — all models vs actual
    st.markdown("**All models vs actual — test period**")
    actual_test = r["test_series"]
    test_dates  = pd.to_datetime(r["test_dates"])

    fig, ax = new_fig(12, 4.5)
    ax.plot(test_dates[:len(actual_test)], actual_test,
            color="#3d2b1f", linewidth=2.2, label="Actual", zorder=5)
    for mname in MODEL_NAMES:
        pred  = r["preds"][mname]
        dates = r["gbr_test_dates"] if mname=="Gradient Boosting" else test_dates
        n     = min(len(dates), len(pred))
        ax.plot(pd.to_datetime(dates[:n]), pred[:n],
                color=MODEL_COLORS[mname], linewidth=1.4,
                linestyle="--" if mname=="Naive" else "-",
                label=mname, alpha=0.85)
    ax.set_title(f"{cmp_store} — All Models vs Actual", fontsize=11, color="#3d2b1f")
    ax.set_ylabel("Revenue ($)"); fmt_x(ax)
    ax.legend(fontsize=8, ncol=3)
    st.pyplot(fig); plt.close()

    # MAE bar — all stores
    st.markdown("**MAE comparison across all stores**")
    fig, axes = new_figs(3, 13, 3.5)
    for i, store in enumerate(STORE_LIST):
        ax = axes[i]
        maes  = [results[store]["metrics"][m]["MAE"] for m in MODEL_NAMES]
        bars  = ax.bar(MODEL_NAMES, maes, color=[MODEL_COLORS[m] for m in MODEL_NAMES], width=0.6)
        ax.set_title(store, fontsize=10, color="#3d2b1f")
        ax.set_ylabel("MAE ($)" if i==0 else "")
        ax.tick_params(axis="x", rotation=25, labelsize=7.5)
        for bar, v in zip(bars, maes):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+5,
                    f"${v:.0f}", ha="center", va="bottom", fontsize=7)
    plt.tight_layout()
    st.pyplot(fig); plt.close()


# ──────────────────────────────────────────────────────────
# TAB 4 — EVALUATION & METRICS
# ──────────────────────────────────────────────────────────
with tab_eval:
    st.markdown('<p class="sec-hdr">Detailed Model Evaluation</p>', unsafe_allow_html=True)

    eval_store = st.selectbox("Store", STORE_LIST, key="ev_store")
    eval_model = st.selectbox("Model", MODEL_NAMES, index=4, key="ev_model")

    r   = results[eval_store]
    met = r["metrics"][eval_model]

    c1,c2,c3,c4 = st.columns(4)
    kpi_card(c1,"MAE",             f"${met['MAE']:,.1f}",        "Mean absolute error")
    kpi_card(c2,"RMSE",            f"${met['RMSE']:,.1f}",       "Root mean sq. error", warn=met["RMSE"]>400)
    kpi_card(c3,"MAPE",            f"{met['MAPE']:.1f}%",        "Mean abs. pct. error", warn=met["MAPE"]>20)
    kpi_card(c4,"Peak Error Rate", f"{met['Peak Error Rate']:.1f}%",
             "% peak days with >20% miss", warn=met["Peak Error Rate"]>30)

    st.divider()

    actual = r["gbr_actual"] if eval_model=="Gradient Boosting" else r["test_series"]
    pred   = r["preds"][eval_model]
    tdates = pd.to_datetime(r["gbr_test_dates"] if eval_model=="Gradient Boosting" else r["test_dates"])
    n      = min(len(actual), len(pred), len(tdates))
    actual, pred, tdates = actual[:n], pred[:n], tdates[:n]
    resid  = actual - pred
    thr    = np.percentile(actual, 75)

    fig = plt.figure(figsize=(13,8))
    fig.patch.set_facecolor(FIG_BG)
    gs  = gridspec.GridSpec(2,2, figure=fig, hspace=0.45, wspace=0.35)

    # Actual vs Predicted
    ax1 = fig.add_subplot(gs[0,:])
    ax1.set_facecolor(FIG_BG)
    ax1.plot(tdates, actual, color="#3d2b1f", linewidth=2, label="Actual")
    ax1.plot(tdates, pred,   color=MODEL_COLORS[eval_model], linewidth=1.8,
             linestyle="--", label=f"Predicted ({eval_model})")
    if eval_model=="Gradient Boosting":
        lo=r["gbr_lo"]; hi=r["gbr_hi"]; k=min(len(tdates),len(lo),len(hi))
        ax1.fill_between(tdates[:k], lo[:k], hi[:k],
                         color=MODEL_COLORS[eval_model], alpha=0.15, label="80% interval")
    pk_idx = np.where(actual>=thr)[0]
    ax1.scatter(tdates[pk_idx], actual[pk_idx], color="#c05a20", s=28, zorder=4, label="Peak day")
    ax1.set_title(f"{eval_store} — Actual vs {eval_model}", fontsize=11, color="#3d2b1f")
    ax1.set_ylabel("Revenue ($)"); fmt_x(ax1)
    ax1.legend(fontsize=8, ncol=4)
    for sp in ["top","right"]: ax1.spines[sp].set_visible(False)
    ax1.grid(axis="y", alpha=0.25)

    # Scatter
    ax2 = fig.add_subplot(gs[1,0])
    ax2.set_facecolor(FIG_BG)
    ax2.scatter(actual, pred, color=MODEL_COLORS[eval_model], alpha=0.55, s=22, edgecolors="none")
    mn, mx = min(actual.min(),pred.min()), max(actual.max(),pred.max())
    ax2.plot([mn,mx],[mn,mx],"k--",linewidth=1,alpha=0.5)
    ax2.set_xlabel("Actual ($)",fontsize=9); ax2.set_ylabel("Predicted ($)",fontsize=9)
    ax2.set_title("Actual vs Predicted scatter",fontsize=10,color="#3d2b1f")
    for sp in ["top","right"]: ax2.spines[sp].set_visible(False)

    # Residuals
    ax3 = fig.add_subplot(gs[1,1])
    ax3.set_facecolor(FIG_BG)
    ax3.bar(tdates, resid, color=[("#6f8a5a" if v>=0 else "#b05a20") for v in resid],
            width=0.8, alpha=0.8)
    ax3.axhline(0, color="#888", linewidth=0.8)
    ax3.set_title("Residuals (Actual − Predicted)",fontsize=10,color="#3d2b1f")
    ax3.set_ylabel("Residual ($)"); fmt_x(ax3)
    for sp in ["top","right"]: ax3.spines[sp].set_visible(False)

    st.pyplot(fig); plt.close()

    # Day-by-day error table
    st.markdown("**Day-by-day error breakdown**")
    err_df = pd.DataFrame({
        "Date":          pd.to_datetime(tdates).strftime("%a %b %d"),
        "Actual ($)":    [f"${v:,.0f}" for v in actual],
        "Predicted ($)": [f"${v:,.0f}" for v in pred],
        "Error ($)":     [f"${v:+,.0f}" for v in resid],
        "Abs Error %":   [f"{abs(rv/(av+1e-6))*100:.1f}%" for rv,av in zip(resid,actual)],
        "Peak Day":      ["🔴 Yes" if av>=thr else "—" for av in actual],
    })
    st.dataframe(err_df, hide_index=True)


# ──────────────────────────────────────────────────────────
# TAB 5 — CATEGORY FORECAST
# ──────────────────────────────────────────────────────────
with tab_cat:
    st.markdown('<p class="sec-hdr">Category-Level Daily Demand Forecast</p>', unsafe_allow_html=True)
    st.caption("GBR model per store × category. Use for product-level inventory ordering.")

    cat_store = st.selectbox("Store", stores_to_show, key="cat_store")
    CATS      = sorted(df["product_category"].unique().tolist())

    ch = cat_daily[cat_daily["store_location"]==cat_store]
    cat_rev = ch.groupby("product_category")["revenue"].sum().sort_values(ascending=False)

    fig, axes = new_figs(2, 13, 4)
    axes[0].pie(cat_rev.values, labels=cat_rev.index, autopct="%1.1f%%",
                colors=plt.cm.YlOrBr(np.linspace(0.3,0.9,len(cat_rev))),
                startangle=90, textprops={"fontsize":8})
    axes[0].set_title(f"{cat_store} — Revenue share by category",fontsize=10,color="#3d2b1f")

    top4 = cat_rev.index[:4].tolist()
    pal4 = ["#6f4e37","#c17f52","#e8a97a","#f5d3a8"]
    for i, cat in enumerate(top4):
        sub = ch[ch["product_category"]==cat].sort_values("date")
        axes[1].plot(sub["date"], sub["revenue"].rolling(7).mean(),
                     label=cat, color=pal4[i], linewidth=1.6)
    axes[1].set_title(f"{cat_store} — 7-day MA revenue, top 4 categories",fontsize=10,color="#3d2b1f")
    axes[1].set_ylabel("Revenue ($)"); fmt_x(axes[1])
    axes[1].legend(fontsize=7)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    st.divider()
    st.markdown(f"**Forecast next {horizon} days by category — {cat_store}**")

    fc_rows = []
    stack   = {}
    for cat in CATS:
        fc = forecast_cat_future(cat_models, cat_store, cat, horizon)
        if not fc.empty:
            fc_rows.append({
                "Category":          cat,
                "Total Forecast ($)": f"${fc['forecast'].sum():,.0f}",
                "Avg/Day ($)":        f"${fc['forecast'].mean():,.0f}",
                "Peak Day ($)":       f"${fc['forecast'].max():,.0f}",
            })
            stack[cat] = fc.set_index("date")["forecast"]

    if fc_rows:
        st.dataframe(pd.DataFrame(fc_rows), hide_index=True)

    if stack:
        stack_df = pd.DataFrame(stack).fillna(0)
        fig, ax  = new_fig(12, 4)
        sc = plt.cm.YlOrBr(np.linspace(0.2,0.95,len(stack_df.columns)))
        ax.stackplot(stack_df.index, stack_df.T.values,
                     labels=stack_df.columns, colors=sc, alpha=0.85)
        ax.set_title(f"{cat_store} — Stacked Category Forecast",fontsize=11,color="#3d2b1f")
        ax.set_ylabel("Revenue ($)"); fmt_x(ax)
        ax.legend(loc="upper left",fontsize=7,ncol=3)
        st.pyplot(fig); plt.close()


# ──────────────────────────────────────────────────────────
# TAB 6 — SCENARIO ANALYSIS
# ──────────────────────────────────────────────────────────
with tab_scen:
    st.markdown('<p class="sec-hdr">Scenario Analysis & Demand Spike Sensitivity</p>',
                unsafe_allow_html=True)
    st.caption("Compare best-case, base-case, and worst-case demand scenarios. "
               "Spike sensitivity reveals how each model degrades under sudden demand surges.")

    scen_store = st.selectbox("Store", stores_to_show, key="sc_store")
    scen_model = st.selectbox("Model", MODEL_NAMES, index=4, key="sc_model")

    fc_base  = forecast_future(results, scen_store, horizon, scen_model, "Base Case")
    fc_best  = forecast_future(results, scen_store, horizon, scen_model, "Best Case")
    fc_worst = forecast_future(results, scen_store, horizon, scen_model, "Worst Case")

    # 3-scenario overlay
    fig, ax = new_fig(12, 4.5)
    ax.fill_between(fc_best["date"],  fc_best["lo"],  fc_best["hi"],  color="#6f8a5a", alpha=0.12)
    ax.fill_between(fc_worst["date"], fc_worst["lo"], fc_worst["hi"], color="#b05a20", alpha=0.12)
    ax.plot(fc_base["date"],  fc_base["forecast"],  color="#6f4e37", linewidth=2.2, label="Base Case")
    ax.plot(fc_best["date"],  fc_best["forecast"],  color="#6f8a5a", linewidth=1.8,
            linestyle="--", label="Best Case (+15%)")
    ax.plot(fc_worst["date"], fc_worst["forecast"], color="#b05a20", linewidth=1.8,
            linestyle=":",  label="Worst Case (−15%)")
    ax.set_title(f"{scen_store} — 3-Scenario Forecast ({scen_model})",fontsize=11,color="#3d2b1f")
    ax.set_ylabel("Revenue ($)"); fmt_x(ax); ax.legend(fontsize=9)
    st.pyplot(fig); plt.close()

    # Summary table
    st.markdown("**Scenario summary table**")
    st.dataframe(pd.DataFrame({
        "Scenario":              ["Best Case","Base Case","Worst Case"],
        "Assumption":            ["+15% uplift","No adjustment","−15% reduction"],
        f"Total {horizon}d ($)": [f"${fc_best['forecast'].sum():,.0f}",
                                  f"${fc_base['forecast'].sum():,.0f}",
                                  f"${fc_worst['forecast'].sum():,.0f}"],
        "Avg/Day ($)":           [f"${fc_best['forecast'].mean():,.0f}",
                                  f"${fc_base['forecast'].mean():,.0f}",
                                  f"${fc_worst['forecast'].mean():,.0f}"],
        "Peak Day ($)":          [f"${fc_best['forecast'].max():,.0f}",
                                  f"${fc_base['forecast'].max():,.0f}",
                                  f"${fc_worst['forecast'].max():,.0f}"],
    }), hide_index=True)

    st.divider()

    # Spike sensitivity
    st.markdown('<p class="sec-hdr">Spike Sensitivity Analysis</p>', unsafe_allow_html=True)
    st.caption("How does each model's error grow as peak-day demand is amplified? "
               "A flatter line = more robust under demand surges.")

    r_sc   = results[scen_store]
    a_ts   = r_sc["gbr_actual"] if scen_model=="Gradient Boosting" else r_sc["test_series"]
    p_ts   = r_sc["preds"][scen_model]
    n_ts   = min(len(a_ts), len(p_ts))
    a_ts, p_ts = a_ts[:n_ts], p_ts[:n_ts]
    thr_sc = np.percentile(a_ts, 75)
    mults  = [1.0, 1.1, 1.2, 1.3, 1.5, 2.0]
    s_maes, s_mapes = [], []

    for mult in mults:
        a_sp = a_ts.copy().astype(float)
        a_sp[a_sp >= thr_sc] *= mult
        s_maes.append(float(mean_absolute_error(a_sp, p_ts)))
        s_mapes.append(float(np.mean(np.abs((a_sp-p_ts)/(a_sp+1e-6)))*100))

    fig, (ax1,ax2) = plt.subplots(1,2,figsize=(12,4))
    fig.patch.set_facecolor(FIG_BG)
    labs = [f"×{m}" for m in mults]
    for ax in [ax1,ax2]:
        ax.set_facecolor(FIG_BG)
        for sp in ["top","right"]: ax.spines[sp].set_visible(False)
        ax.grid(axis="y",alpha=0.25)

    ax1.plot(labs, s_maes, color=MODEL_COLORS[scen_model], marker="o", linewidth=2, markersize=7)
    ax1.set_title(f"MAE vs Spike Intensity ({scen_model})",fontsize=10,color="#3d2b1f")
    ax1.set_xlabel("Spike multiplier on peak days"); ax1.set_ylabel("MAE ($)")
    for x,y in zip(labs,s_maes): ax1.annotate(f"${y:,.0f}",(x,y),textcoords="offset points",xytext=(0,8),ha="center",fontsize=8)

    ax2.plot(labs, s_mapes, color="#c05a20", marker="s", linewidth=2, markersize=7)
    ax2.set_title(f"MAPE vs Spike Intensity ({scen_model})",fontsize=10,color="#3d2b1f")
    ax2.set_xlabel("Spike multiplier on peak days"); ax2.set_ylabel("MAPE (%)")
    for x,y in zip(labs,s_mapes): ax2.annotate(f"{y:.1f}%",(x,y),textcoords="offset points",xytext=(0,8),ha="center",fontsize=8)

    plt.tight_layout()
    st.pyplot(fig); plt.close()

    st.info(
        "**Reading this chart:** At ×1.0 you see baseline error. "
        "As the multiplier rises, the model increasingly under-predicts surges. "
        "Use this to decide how much safety stock to hold during high-demand events."
    )


# ──────────────────────────────────────────────────────────
# TAB 7 — EDA
# ──────────────────────────────────────────────────────────
with tab_eda:
    st.markdown('<p class="sec-hdr">Exploratory Data Analysis</p>', unsafe_allow_html=True)

    s1,s2,s3,s4 = st.columns(4)
    s1.metric("Total Transactions", f"{len(filt_df):,}")
    s2.metric("Total Revenue",      f"${filt_df['revenue'].sum():,.0f}")
    s3.metric("Avg Transaction",    f"${filt_df['revenue'].mean():.2f}")
    s4.metric("Date Range",         "Jan 1 – Jun 30, 2025")
    st.divider()

    c1,c2 = st.columns(2)
    with c1:
        fig, ax = new_fig(6,3.5)
        for store in stores_to_show:
            sub = daily[daily["store_location"]==store].sort_values("date")
            ax.plot(sub["date"], sub["revenue"].rolling(7).mean(),
                    label=store, color=STORE_COLORS[store], linewidth=1.8)
        ax.set_title("Daily Revenue — 7-Day Rolling Average",fontsize=10,color="#3d2b1f")
        ax.set_ylabel("Revenue ($)"); fmt_x(ax); ax.legend(fontsize=8)
        st.pyplot(fig); plt.close()

    with c2:
        dow = (filt_df.groupby(["day_of_week","day_name"])["revenue"]
                      .mean().reset_index().sort_values("day_of_week"))
        fig, ax = new_fig(6,3.5)
        ax.bar(dow["day_name"], dow["revenue"],
               color=["#c17f52" if d>=5 else "#6f4e37" for d in dow["day_of_week"]],
               width=0.65)
        ax.set_title("Avg Revenue by Day of Week",fontsize=10,color="#3d2b1f")
        ax.set_ylabel("Avg Revenue ($)"); ax.tick_params(axis="x",rotation=30,labelsize=8)
        st.pyplot(fig); plt.close()

    c3,c4 = st.columns(2)
    with c3:
        hr = filt_df.groupby("hour")["revenue"].mean()
        fig, ax = new_fig(6,3.5)
        ax.fill_between(hr.index, hr.values, alpha=0.25, color="#6f4e37")
        ax.plot(hr.index, hr.values, color="#6f4e37", linewidth=2.2, marker="o", markersize=4)
        ax.set_title("Avg Revenue by Hour of Day",fontsize=10,color="#3d2b1f")
        ax.set_xlabel("Hour"); ax.set_ylabel("Avg Revenue ($)"); ax.set_xticks(range(6,22,2))
        st.pyplot(fig); plt.close()

    with c4:
        mo = filt_df.groupby("month")["revenue"].sum()
        mn = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun"}
        fig, ax = new_fig(6,3.5)
        ax.bar([mn[m] for m in mo.index], mo.values,
               color=plt.cm.YlOrBr(np.linspace(0.35,0.85,len(mo))), width=0.6)
        ax.set_title("Monthly Revenue Trend",fontsize=10,color="#3d2b1f")
        ax.set_ylabel("Total Revenue ($)")
        st.pyplot(fig); plt.close()

    # Distribution
    fig, ax = new_fig(12,3)
    ax.hist(filt_df["revenue"], bins=60, color="#6f4e37", alpha=0.75, edgecolor="none")
    ax.axvline(filt_df["revenue"].mean(),   color="#c05a20", linewidth=1.6,
               label=f"Mean: ${filt_df['revenue'].mean():.2f}")
    ax.axvline(filt_df["revenue"].median(), color="#6f8a5a", linewidth=1.6, linestyle="--",
               label=f"Median: ${filt_df['revenue'].median():.2f}")
    ax.set_xlabel("Revenue per transaction ($)"); ax.set_ylabel("Count")
    ax.legend(fontsize=9)
    ax.set_title("Transaction Revenue Distribution",fontsize=10,color="#3d2b1f")
    st.pyplot(fig); plt.close()

    # Top 15 products
    st.markdown("**Top 15 Products by Total Revenue**")
    top15 = (filt_df.groupby(["product_category","product_type","product_detail"])
                    .agg(total_rev=("revenue","sum"), txns=("transaction_id","count"))
                    .sort_values("total_rev", ascending=False).head(15).reset_index())
    top15["total_rev"] = top15["total_rev"].map("${:,.0f}".format)
    st.dataframe(top15, hide_index=True)

    st.divider()
    st.markdown("**Raw Transactions Sample**")
    st.dataframe(
        filt_df[["transaction_id","date","transaction_time","store_location",
                 "product_category","product_type","transaction_qty","unit_price","revenue"]]
        .head(200), hide_index=True
    )
