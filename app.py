"""Registered Live Births Analytics dashboard. Run: python -m streamlit run app.py"""
from pathlib import Path
import os
import tempfile
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
import analysis as an

BASE = Path(__file__).parent
RAW_PATH = BASE / "raw_births_cleaned.csv"
ML_PATH = BASE / "ml_dataset.csv"

st.set_page_config(page_title="Birth Patterns Analytics", page_icon="👶", layout="wide")

BG, TEXT, MUTED, GRID = "#0E1117", "#E6EAF2", "#9AA4B5", "#2A3345"
BLUE, TEAL, AMBER, CORAL, VIOLET = "#5AA9E6", "#2DD4BF", "#F5B547", "#F2766B", "#A78BFA"
plt.rcParams.update({
    "figure.dpi": 115, "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.edgecolor": GRID, "axes.linewidth": 1, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.7, "axes.axisbelow": True, "legend.frameon": False,
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED,
    "ytick.color": MUTED, "legend.labelcolor": TEXT,
})

st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1450px;}
h1 {font-weight: 750; letter-spacing: -0.6px;}
h2, h3 {font-weight: 680;}
[data-testid="stMetricValue"] {font-size: 1.8rem; font-weight: 750;}
div[data-testid="stRadio"] > label {font-weight: 700;}
div[data-testid="stRadio"] div[role="radiogroup"] {gap: .45rem;}
div[data-testid="stRadio"] div[role="radiogroup"] label {background:#1b2433;padding:.55rem 1rem;border-radius:9px;border:1px solid #344158;}
.subtitle {color:#9AA4B5;font-size:1.02rem;margin-top:-.5rem;margin-bottom:1rem;}
.small-note {color:#9AA4B5;font-size:.88rem;}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def get_raw():
    return an.load_raw(RAW_PATH)

@st.cache_data
def get_ml():
    return an.load_ml(ML_PATH)

@st.cache_resource
def get_models(_df, use_sex_totals):
    return an.train_models(_df, use_sex_totals=use_sex_totals)

@st.cache_data
def get_cv(_df, use_sex_totals):
    return an.cross_validate(_df, use_sex_totals=use_sex_totals)

@st.cache_data
def get_forecast(_df, method):
    return an.forecast_births(_df, method, years=5)

@st.cache_data
def get_backtest(_df):
    return an.backtest(_df)


def show_df(frame, **kwargs):
    try:
        st.dataframe(frame, hide_index=True, width="stretch", **kwargs)
    except TypeError:
        st.dataframe(frame, hide_index=True, use_container_width=True, **kwargs)

def show_fig(fig):
    try:
        st.pyplot(fig, width="stretch")
    except TypeError:
        st.pyplot(fig, use_container_width=True)
    plt.close(fig)

def section_note(text):
    st.markdown(f'<p class="small-note">{text}</p>', unsafe_allow_html=True)

def millions(x, _=None):
    return f"{x/1e6:.2f}M"


def replace_dataset(upload, dataset):
    destination = RAW_PATH if dataset == "raw" else ML_PATH
    staged_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=BASE, suffix=".csv", delete=False) as staged:
            staged.write(upload.getvalue())
            staged_path = Path(staged.name)
        if dataset == "raw":
            candidate = an.regional(an.load_raw(staged_path))
            if candidate.empty:
                raise ValueError("The uploaded descriptive dataset has no usable regional rows.")
            cols = candidate[an.NUMERIC_COLS]
            if (cols.isna().any().any()) or not np.isfinite(cols.to_numpy(dtype=float)).all():
                raise ValueError("Birth-count columns must contain only finite numbers for regional rows.")
        else:
            candidate, _ = an.load_ml(staged_path)
            if len(candidate) < 20:
                raise ValueError("At least 20 complete regional rows are needed for modelling.")
            if (candidate["Year"] < 1900).any():
                raise ValueError("'Year' must use full calendar years (for example, 2024).")
            if candidate["HighBirths"].nunique() < 2:
                raise ValueError("Both High and Low classes are needed to train the classifiers.")
            an.train_models(candidate)
        os.replace(staged_path, destination)
    finally:
        if staged_path is not None and staged_path.exists():
            staged_path.unlink()

def handle_dataset_upload(upload, dataset, label):
    if upload is None:
        st.error(f"Choose a CSV file for the {label.lower()} before uploading.")
        return
    try:
        replace_dataset(upload, dataset)
    except Exception as exc:
        st.error(f"The {label.lower()} was not replaced: {exc}")
        return
    for fn in (get_raw, get_ml, get_models, get_cv, get_forecast, get_backtest):
        fn.clear()
    st.session_state["dataset_upload_notice"] = f"{label} saved. Analytics are refreshed with the new data."
    st.rerun()


# Load data and show a useful error rather than a long traceback.
try:
    raw_all = get_raw()
    raw = an.regional(raw_all)
    ml, median_ml = get_ml()
except Exception as exc:
    st.error(f"The app could not load or prepare the datasets: {exc}")
    st.info("Check that raw_births_cleaned.csv and ml_dataset.csv are beside app.py, and that their column names match the expected columns. "
            "Run prepare_data.py to rebuild them from the PDFs.")
    st.stop()

st.title("Birth Patterns Analytics")
st.markdown('<p class="subtitle">Registered live births in the Philippines by region, sex of the child, and legitimacy status (2020–2024): descriptive analysis, five-year projection, and supervised-learning evaluation.</p>', unsafe_allow_html=True)
with st.sidebar:
    st.subheader("Features")
    page = st.radio(
        "Navigate to a feature",
        ["Dashboard", "Descriptive Analytics", "Predictive Analytics", "Supervised Model"],
        label_visibility="collapsed",
        key="main_navigation",
    )
    st.divider()
    st.subheader("Upload datasets")
    st.caption("Upload a CSV to replace the current dataset. Changes are saved for all users.")
    upload_notice = st.session_state.pop("dataset_upload_notice", None)
    if upload_notice:
        st.success(upload_notice)
    with st.form("sidebar_raw_upload_form", clear_on_submit=True):
        raw_upload = st.file_uploader("Raw dataset CSV", type="csv", key="sidebar_raw_dataset_upload",
                                      help="Replaces raw_births_cleaned.csv and updates descriptive analytics.")
        raw_submitted = st.form_submit_button("Upload raw dataset")
    if raw_submitted:
        handle_dataset_upload(raw_upload, "raw", "Raw dataset")
    with st.form("sidebar_ml_upload_form", clear_on_submit=True):
        ml_upload = st.file_uploader("Structured dataset CSV", type="csv", key="sidebar_ml_dataset_upload",
                                     help="Replaces ml_dataset.csv and updates forecasts and model results.")
        ml_submitted = st.form_submit_button("Upload structured dataset")
    if ml_submitted:
        handle_dataset_upload(ml_upload, "ml", "Structured dataset")
st.divider()

# Shared derived values
TARGET = an.TARGET
yearly = raw.groupby("Year", as_index=False)[[TARGET, an.MALE, an.FEMALE, an.MARITAL, an.NONMARITAL]].sum()
region_total = (raw.groupby(["Region_ID", "Region_Short"], as_index=False)[TARGET].sum()
                .sort_values(TARGET, ascending=False))
y_min, y_max = int(raw.Year.min()), int(raw.Year.max())
latest = yearly.iloc[-1]
previous = yearly.iloc[-2] if len(yearly) > 1 else None

if page == "Dashboard":
    st.header("Dashboard Overview")
    st.caption(f"Descriptive source: raw_births_cleaned.csv · Predictive source: ml_dataset.csv · Coverage: {y_min}–{y_max} · Regions only (national total and Foreign Country excluded from sums)")
    configs_dash = get_models(ml, True)
    acc_dash = an.accuracy_of(configs_dash)
    best_name = max(acc_dash, key=acc_dash.get)
    change = (latest[TARGET] / previous[TARGET] - 1) * 100 if previous is not None else np.nan
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total registered births", f"{raw[TARGET].sum():,.0f}", help=f"Sum of all regions, {y_min}–{y_max}.")
    k2.metric(f"Births in {int(latest.Year)}", f"{latest[TARGET]:,.0f}", delta=f"{change:+.1f}% vs {int(previous.Year)}" if previous is not None else None)
    k3.metric("Largest region (total)", region_total.iloc[0].Region_Short, help=f"{region_total.iloc[0][TARGET]:,.0f} births over the period.")
    k4.metric("Top test accuracy", f"{acc_dash[best_name]*100:.1f}%", help=f"{best_name}; hold-out test set. See the Supervised Model page for a caution about leakage.")

    left, right = st.columns([1.35, 1])
    with left:
        st.subheader("Registered births per year")
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(yearly.Year, yearly[TARGET], marker="o", lw=2.5, color=BLUE)
        ax.fill_between(yearly.Year, yearly[TARGET], alpha=.12, color=BLUE)
        ax.yaxis.set_major_formatter(millions)
        ax.set_xlabel("Year"); ax.set_ylabel("Registered live births")
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        show_fig(fig)
    with right:
        st.subheader(f"Top 6 regions · {int(latest.Year)}")
        top = raw[raw.Year == int(latest.Year)].nlargest(6, TARGET).sort_values(TARGET)
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.barh(top.Region_Short, top[TARGET], color=TEAL)
        for bar, val in zip(bars, top[TARGET]):
            ax.text(val * 1.01, bar.get_y() + bar.get_height() / 2, f"{val:,.0f}", va="center", color=TEXT, fontsize=9)
        ax.set_xlim(0, top[TARGET].max() * 1.22); ax.set_xlabel("Registered live births")
        ax.grid(axis="y", visible=False)
        show_fig(fig)
    st.subheader("What each section contains")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**Descriptive Analytics**\n\nYearly totals, regional shares, distribution of births, sex of the child, and marital vs non-marital births.")
    c2.markdown("**Predictive Analytics**\n\nFive-year (2025–2029) projection of registered births per region using Random Forest (from the notebook) and a linear-trend comparison, with a back-test.")
    c3.markdown("**Supervised Model**\n\nNaive Bayes, Logistic Regression, Decision Tree, and Random Forest classifying region-years as High or Low births, on a held-out test set.")
    section_note("Interpretation: figures count births that were registered, which can differ from births that occurred. Model accuracy measures classification on the test split only.")

elif page == "Descriptive Analytics":
    st.header("Descriptive Analytics")
    st.write("This section describes the historical data: its size, central tendency, variation, distribution, and changes over time. It does not train any model.")
    st.caption(f"Source: raw_births_cleaned.csv · {len(raw):,} region-year records · {y_min}–{y_max} · {raw.Region_ID.nunique()} regions")
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Records", f"{len(raw):,}")
    q2.metric("Mean births per region-year", f"{raw[TARGET].mean():,.0f}")
    q3.metric("Median births per region-year", f"{raw[TARGET].median():,.0f}")
    q4.metric("Standard deviation", f"{raw[TARGET].std():,.0f}")

    with st.expander("Dataset preview and descriptive statistics", expanded=True):
        st.markdown("**First 10 records**")
        show_df(raw_all.drop(columns=["Region_Short"]).head(10))
        st.markdown("**Statistical summary (regions only)**")
        stats = raw[an.NUMERIC_COLS].describe().T.rename(columns={"50%": "Median"}).round(1).reset_index(names="Indicator")
        show_df(stats)

    st.subheader("Historical patterns")
    a, b = st.columns(2)
    with a:
        st.markdown("**Registered live births by year**")
        fig, ax = plt.subplots(figsize=(7, 4))
        bars = ax.bar(yearly.Year.astype(str), yearly[TARGET], color=BLUE, width=.6)
        for bar, val in zip(bars, yearly[TARGET]):
            ax.text(bar.get_x() + bar.get_width() / 2, val * 1.01, f"{val/1e6:.2f}M", ha="center", color=TEXT, fontsize=9)
        ax.set_ylim(0, yearly[TARGET].max() * 1.15); ax.yaxis.set_major_formatter(millions)
        ax.set_xlabel("Year"); ax.set_ylabel("Registered live births"); ax.grid(axis="x", visible=False)
        show_fig(fig)
    with b:
        st.markdown("**Share of births by region (all years)**")
        top_n = 5
        pie = region_total.head(top_n)[["Region_Short", TARGET]].copy()
        pie.loc[len(pie)] = ["Other regions", region_total.iloc[top_n:][TARGET].sum()]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.pie(pie[TARGET], labels=pie.Region_Short, autopct="%1.1f%%", startangle=140, pctdistance=.78,
               colors=[BLUE, TEAL, AMBER, CORAL, VIOLET, "#64748B"], textprops={"color": TEXT},
               wedgeprops={"edgecolor": BG, "linewidth": 1.5})
        ax.grid(False)
        show_fig(fig)

    st.markdown("**Total registered births by region (all years combined)**")
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.bar(region_total.Region_Short, region_total[TARGET], color=TEAL)
    ax.set_ylabel("Registered live births"); ax.tick_params(axis="x", rotation=45)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    ax.grid(axis="x", visible=False)
    show_fig(fig)

    c, d = st.columns(2)
    with c:
        st.markdown("**Distribution of births per region-year**")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(raw[TARGET], bins=15, kde=True, color=TEAL, edgecolor=BG, ax=ax)
        ax.axvline(raw[TARGET].mean(), color=AMBER, ls="--", label=f"Mean {raw[TARGET].mean():,.0f}")
        ax.axvline(raw[TARGET].median(), color=CORAL, ls=":", label=f"Median {raw[TARGET].median():,.0f}")
        ax.set_xlabel("Registered live births"); ax.set_ylabel("Number of region-years"); ax.legend()
        show_fig(fig)
    with d:
        st.markdown("**Marital vs non-marital births**")
        fig, ax = plt.subplots(figsize=(7, 4))
        sc = ax.scatter(raw[an.MARITAL], raw[an.NONMARITAL], c=raw.Year, cmap="viridis", s=42, alpha=.85)
        fig.colorbar(sc, ax=ax, label="Year")
        lim = max(raw[an.MARITAL].max(), raw[an.NONMARITAL].max())
        ax.plot([0, lim], [0, lim], "--", color=MUTED, lw=1, label="Equal")
        ax.set_xlabel("Marital births"); ax.set_ylabel("Non-marital births"); ax.legend(loc="upper left")
        show_fig(fig)

    st.subheader("Sex of the child and legitimacy status")
    e, f = st.columns(2)
    with e:
        st.markdown("**Male and female births by year**")
        x = np.arange(len(yearly)); w = .38
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(x - w / 2, yearly[an.MALE], w, color=BLUE, label="Male")
        ax.bar(x + w / 2, yearly[an.FEMALE], w, color=CORAL, label="Female")
        ax.set_xticks(x, yearly.Year.astype(str)); ax.yaxis.set_major_formatter(millions)
        ax.set_ylabel("Registered live births"); ax.legend(); ax.grid(axis="x", visible=False)
        show_fig(fig)
    with f:
        st.markdown(f"**Non-marital share of births by region · {int(latest.Year)}**")
        nm = raw[raw.Year == int(latest.Year)].copy()
        nm["Share"] = nm[an.NONMARITAL] / nm[TARGET] * 100
        nm = nm.sort_values("Share")
        fig, ax = plt.subplots(figsize=(7, 4.4))
        ax.barh(nm.Region_Short, nm.Share, color=VIOLET)
        ax.set_xlabel("Non-marital births (% of region total)"); ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelsize=8)
        show_fig(fig)
    ratio = yearly.assign(**{"Males per 100 females": yearly[an.MALE] / yearly[an.FEMALE] * 100,
                             "Non-marital share (%)": yearly[an.NONMARITAL] / yearly[TARGET] * 100})
    show_df(ratio[["Year", TARGET, "Males per 100 females", "Non-marital share (%)"]].round(2))

    st.subheader("Key descriptive observations")
    hi, lo = yearly.loc[yearly[TARGET].idxmax()], yearly.loc[yearly[TARGET].idxmin()]
    top1 = region_total.iloc[0]
    st.markdown(f"Registered births were highest in **{int(hi.Year)}** ({hi[TARGET]:,.0f}) and lowest in **{int(lo.Year)}** ({lo[TARGET]:,.0f}). "
                f"**{top1.Region_Short}** has the largest cumulative count ({top1[TARGET]/region_total[TARGET].sum()*100:.1f}% of all regional births). "
                f"The male-to-female ratio is about **{yearly[an.MALE].sum()/yearly[an.FEMALE].sum()*100:.1f} males per 100 females**, and non-marital births make up **{yearly[an.NONMARITAL].sum()/yearly[TARGET].sum()*100:.1f}%** of the total.")
    st.warning("Negros Island Region (NIR) appears only in 2024, and Regions VI and VII fall sharply in the same year, which suggests a boundary change. Region-level changes from 2023 to 2024 for these three are not like-for-like. National totals are unaffected.")
    section_note("These describe registered births in the supplied file; they are not causal findings.")

elif page == "Predictive Analytics":
    st.header("Predictive Analytics")
    st.write("This page projects registered live births for each region over the next five years. The Random Forest regressor follows your notebook; a linear-trend projection is shown alongside it for comparison.")
    method = st.selectbox("Projection method", an.FORECAST_METHODS, index=0)
    future = get_forecast(ml, method)
    other = get_forecast(ml, [m for m in an.FORECAST_METHODS if m != method][0])
    start_year, end_year = int(future.Year.min()), int(future.Year.max())
    hist = an.national_by_year(ml)
    nat = future.groupby("Year", as_index=False).Forecast.sum()
    nat_other = other.groupby("Year", as_index=False).Forecast.sum()
    st.caption(f"Forecast horizon: {start_year}–{end_year} · Method: {method} · Trained on {int(ml.Year.min())}–{int(ml.Year.max())} regional data")
    p1, p2, p3 = st.columns(3)
    p1.metric(f"Projected births · {start_year}", f"{nat.Forecast.iloc[0]:,.0f}",
              delta=f"{(nat.Forecast.iloc[0]/hist[TARGET].iloc[-1]-1)*100:+.1f}% vs {int(hist.Year.iloc[-1])}")
    p2.metric(f"Projected births · {end_year}", f"{nat.Forecast.iloc[-1]:,.0f}",
              delta=f"{(nat.Forecast.iloc[-1]/nat.Forecast.iloc[0]-1)*100:+.1f}% vs {start_year}")
    p3.metric("Five-year projected total", f"{nat.Forecast.sum():,.0f}")

    st.subheader("National registered births: history and projection")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(hist.Year, hist[TARGET], color=BLUE, marker="o", lw=2.4, label="Historical (sum of regions)")
    ax.plot(nat.Year, nat.Forecast, color=AMBER, marker="^", ls="--", lw=2.5, label=f"Projection · {method}")
    ax.plot(nat_other.Year, nat_other.Forecast, color=MUTED, marker=".", ls=":", lw=1.6, label=f"Comparison · {[m for m in an.FORECAST_METHODS if m != method][0]}")
    ax.axvline(int(ml.Year.max()) + .5, color=MUTED, ls=":", lw=1)
    ax.yaxis.set_major_formatter(millions); ax.set_xlabel("Year"); ax.set_ylabel("Registered live births"); ax.legend()
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    show_fig(fig)

    st.subheader("Region view")
    choices = ml[["Region_ID", "Region"]].drop_duplicates().sort_values("Region_ID")
    region_name = st.selectbox("Choose a region", choices.Region.tolist())
    rid = int(choices.loc[choices.Region == region_name, "Region_ID"].iloc[0])
    h = ml[ml.Region_ID == rid].sort_values("Year")
    fg, fo = future[future.Region_ID == rid], other[other.Region_ID == rid]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(h.Year, h[TARGET], color=BLUE, marker="o", lw=2.2, label="Historical")
    ax.plot(fg.Year, fg.Forecast, color=AMBER, marker="^", ls="--", lw=2.3, label=method)
    ax.plot(fo.Year, fo.Forecast, color=MUTED, ls=":", lw=1.6, label="Comparison")
    ax.set_xlabel("Year"); ax.set_ylabel("Registered live births"); ax.legend()
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    show_fig(fig)
    if rid in an.BOUNDARY_IDS:
        st.warning("This region is affected by the apparent 2024 boundary change (Negros Island Region). Its history is not comparable across 2023→2024"
                   + (", and NIR has only one observation, so its projection is a placeholder." if rid == 11 else "."))

    st.subheader("Regional forecast table (births)")
    pivot = future.assign(Region=future.Region_ID.map(an.short_name)).pivot(index="Region", columns="Year", values="Forecast")
    pivot = pivot.reindex([an.short_name(r) for r in choices.Region_ID]).reset_index()
    show_df(pivot)
    st.download_button("Download five-year regional forecast (CSV)", future.to_csv(index=False).encode("utf-8"),
                       file_name=f"births_forecast_{start_year}_{end_year}.csv", mime="text/csv")

    last, bt_rows, bt_summary = get_backtest(ml)
    with st.expander(f"Back-test: train on earlier years, predict {last}"):
        show_df(bt_summary.round(2))
        view = bt_rows[["Region", "Actual", *an.FORECAST_METHODS, "Boundary-affected"]].copy()
        show_df(view)
        section_note("MAPE = mean absolute percentage error. 'Comparable regions' leaves out the three boundary-affected regions.")
    with st.expander("How to interpret this forecast and its limitations"):
        st.markdown("The Random Forest regressor uses region and year as inputs. Tree models can only return values seen in training, so beyond the last observed year the forecast is essentially flat at recent levels. "
                    "The linear-trend method fits a straight line per region through five yearly values and extends it. The two methods bracket a plausible range; neither is a demographic forecast.")
        st.warning("Only five years of data (2020–2024) are available, which includes the pandemic period and the apparent 2024 boundary change. These are exploratory projections, not official estimates, with no prediction intervals.")

elif page == "Supervised Model":
    st.header("Supervised Learning Model Evaluation")
    st.write("Each algorithm learns to classify a region-year as Low or High births, using the region, the year, and (optionally) the male and female birth counts as inputs.")
    use_sex = st.checkbox("Include Total Male and Total Female as input features (as in the notebook)", value=True,
                          help="Male + Female equals the total that defines the label, so these inputs leak the answer.")
    if use_sex:
        st.warning("Leakage: the label is 'Total Both Sexes above the median', and Total Male + Total Female equals Total Both Sexes. The near-perfect scores below mostly reflect that arithmetic. Untick the box to see a fairer estimate using only region and year.")
    configs = get_models(ml, use_sex)
    model_accuracy = an.accuracy_of(configs)
    st.caption(f"Source: ml_dataset.csv · {len(ml):,} region-year rows · target threshold: median = {median_ml:,.0f} births · stratified 75/25 train-test split ({len(configs['Random Forest'][2])} test rows)")
    st.info(f"Class definition: Low = at or below {median_ml:,.0f} registered births in the region-year; High = above it. This median split is a modelling label, not an official category.")

    selected = st.selectbox("Choose an algorithm to inspect", an.MODEL_NAMES, index=an.MODEL_NAMES.index(max(model_accuracy, key=model_accuracy.get)))
    model, xt, yt = configs[selected]
    metrics = an.macro_metrics(model, xt, yt)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{metrics['Accuracy']*100:.2f}%")
    m2.metric("Macro precision", f"{metrics['Precision']:.3f}")
    m3.metric("Macro recall", f"{metrics['Recall']:.3f}")
    m4.metric("Macro F1-score", f"{metrics['F1-score']:.3f}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Confusion matrix**")
        cm = an.confusion_for(model, xt, yt)
        fig, ax = plt.subplots(figsize=(5.5, 4.4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, square=True,
                    xticklabels=["Low", "High"], yticklabels=["Low", "High"], ax=ax,
                    annot_kws={"size": 14, "weight": "bold"})
        ax.set_xlabel("Predicted class"); ax.set_ylabel("Actual class"); ax.grid(False)
        show_fig(fig)
    with right:
        st.markdown("**ROC curves (all algorithms)**")
        fig, ax = plt.subplots(figsize=(5.5, 4.4))
        for name, color in zip(an.MODEL_NAMES, [BLUE, AMBER, CORAL, VIOLET]):
            fpr, tpr, auc = an.roc_for(*configs[name])
            ax.plot(fpr, tpr, color=color, lw=3 if name == selected else 1.6, label=f"{name} (AUC {auc:.2f})")
        ax.plot([0, 1], [0, 1], "--", color=MUTED, label="Random classifier")
        ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
        ax.legend(fontsize=8, loc="lower right")
        show_fig(fig)

    st.markdown("**Classification report**")
    show_df(an.report_table(model, xt, yt))
    st.subheader("Compare all supervised algorithms")
    comparison = pd.DataFrame([{"Algorithm": n, "Accuracy (%)": model_accuracy[n] * 100,
                                **{f"{k} (macro)": v for k, v in an.macro_metrics(*configs[n]).items() if k != "Accuracy"}}
                               for n in an.MODEL_NAMES]).sort_values("Accuracy (%)", ascending=False)
    show_df(comparison.round(4))
    fig, ax = plt.subplots(figsize=(9, 4))
    plot_data = comparison.sort_values("Accuracy (%)")
    bars = ax.barh(plot_data.Algorithm, plot_data["Accuracy (%)"], color=[TEAL if n == selected else BLUE for n in plot_data.Algorithm])
    for bar, value in zip(bars, plot_data["Accuracy (%)"]):
        ax.text(value + .5, bar.get_y() + bar.get_height() / 2, f"{value:.1f}%", va="center", color=TEXT)
    ax.set_xlim(0, 110); ax.set_xlabel("Test accuracy (%)"); ax.grid(axis="y", visible=False)
    show_fig(fig)

    st.subheader("5-fold cross-validation")
    st.write("With only a few dozen test rows, one split is noisy. Averaging over five folds gives a steadier comparison.")
    show_df(get_cv(ml, use_sex).round(2))

    st.subheader("Test-set predictions")
    predictions = an.test_predictions(ml, model, xt, yt)
    show_df(predictions)
    st.download_button("Download test-set predictions (CSV)", predictions.to_csv(index=False).encode("utf-8"),
                       file_name=f"{selected.lower().replace(' ', '_')}_test_predictions.csv", mime="text/csv")
    with st.expander("Inputs, target, and evaluation notes"):
        st.markdown("**Input features:** region (encoded), year (offset from 2020)" + (", Total Male, Total Female" if use_sex else "") +
                    ". **Target:** binary label from the median of Total Both Sexes. **Naive Bayes** uses quantile-binned counts learned from the training rows only; **Logistic Regression** one-hot encodes region and scales numeric inputs. "
                    "**Evaluation:** stratified hold-out split, with accuracy, macro precision/recall/F1, confusion matrix, and ROC-AUC on the test portion.")
        st.warning("Every region appears in both training and test rows (in different years), so the models partly learn which regions are large. This does not show they would predict births for a new region or a future year.")

st.divider()
st.caption("Birth Patterns Analytics · Descriptive analysis and exploratory predictive modeling")
