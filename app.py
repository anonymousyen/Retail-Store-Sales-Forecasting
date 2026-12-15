"""Interactive Executive Streamlit Dashboard for Rossmann Store Sales Forecasting."""

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard_utils import (
    CODE_DIR,
    DATA_DIR,
    ML_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    ROOT_DIR,
    eval_metrics,
    load_artifacts,
    load_holdout_and_benchmarks,
    load_raw_and_store_catalog,
    transform_scenario_rows,
)

DAY_NAMES = {1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat", 7: "Sun"}
STORE_COLORS = {"a": "#1D4ED8", "b": "#059669", "c": "#7C3AED", "d": "#EA580C"}
MODEL_COLORS = {
    "Random Forest": "#059669",
    "Decision Tree": "#0284C7",
    "Linear Regression": "#7C3AED",
    "Baseline (Mean)": "#94A3B8",
}

st.set_page_config(
    page_title="Rossmann Store Sales Forecasting — DEPI Data Science",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .hero-banner {
        background: linear-gradient(125deg, #0B2545 0%, #1D4ED8 55%, #0284C7 100%);
        color: #FFFFFF;
        padding: 1.35rem 1.75rem;
        border-radius: 16px;
        margin-bottom: 1rem;
        box-shadow: 0 10px 26px rgba(11, 37, 69, 0.14);
    }
    .depi-pill {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.35);
        border-radius: 999px;
        padding: 0.25rem 0.85rem;
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.3px;
        margin-bottom: 0.55rem;
    }
    .hero-title {
        font-size: 1.95rem;
        font-weight: 800;
        margin: 0;
        line-height: 1.15;
    }
    .hero-sub {
        font-size: 0.98rem;
        opacity: 0.92;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #DCE5F2;
        border-radius: 14px;
        padding: 0.75rem 0.9rem;
        box-shadow: 0 4px 14px rgba(15, 35, 68, 0.05);
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.45rem !important;
        line-height: 1.2 !important;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.85rem !important;
    }
    .info-card {
        background: #FFFFFF;
        border: 1px solid #DCE5F2;
        border-radius: 14px;
        padding: 1rem 1.2rem;
        box-shadow: 0 4px 12px rgba(15, 35, 68, 0.04);
        margin-bottom: 0.75rem;
    }
</style>
""",
    unsafe_allow_html=True,
)


def render_header(audit: dict) -> None:
    """Render DEPI header banner and sidebar health status."""
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="depi-pill">DEPI · Digital Egypt Pioneers Initiative &nbsp;|&nbsp; Track: Data Science</div>
            <div class="hero-title">Retail Store Sales Forecasting — End-to-End Analytics &amp; ML Dashboard</div>
            <div class="hero-sub">
                Supervised daily Euro (€) revenue forecasting across {audit['n_stores']:,} Rossmann stores ·
                {audit['raw_rows']:,} raw records → {audit['active_rows']:,} clean open days ({audit['cutoff_date']} 42-day test split)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("### Project Status")
        st.success("3 / 3 Trained Models Loaded")
        st.info("3 / 3 Fitted Preprocessors Ready")
        st.markdown(
            f"""
            **Dataset Horizon:** `{audit['date_min']}` → `{audit['date_max']}`  
            **Train Split:** `{audit['train_rows']:,}` rows (`< {audit['cutoff_date']}`)  
            **Test Holdout:** `{audit['test_rows']:,}` rows (`42 days`)  
            **Model Features:** `44` clean numeric/OHE columns  
            **Target Variable:** `Sales` (€/day)
            """
        )
        st.divider()
        st.markdown("**Tech Stack**")
        st.caption("Python · Pandas · NumPy · Scikit-learn · SciPy · Joblib · Plotly · Streamlit · Git LFS")
        if st.button("Clear Cache & Reload", width="stretch"):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.rerun()


def render_overview_tab(raw_info: dict, bench_info: dict) -> None:
    """Tab 1: Executive summary, data attrition funnel, file explorer, and DEPI roadmap."""
    audit = raw_info["audit"]
    bm = bench_info["live_benchmark_df"].set_index("Model")
    best = bm.loc["Random Forest"]
    base = bm.loc["Baseline (Mean)"]
    rmse_drop = (base["RMSE"] - best["RMSE"]) / base["RMSE"] * 100

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Raw Dataset", f"{audit['raw_rows']:,}", f"{audit['n_stores']:,} stores · {audit['raw_cols']} cols")
    c2.metric("Clean Active Days", f"{audit['active_rows']:,}", f"-{audit['closed_pct']}% closed + {audit['zero_suspicious_rows']} zeros")
    c3.metric("Train / Holdout", f"{audit['train_rows']:,} / {audit['test_rows']:,}", "Cutoff 2015-06-20")
    c4.metric("Best Test R² (RF)", f"{best['R2_pct']:.2f}%", f"Accuracy {best['Accuracy_pct']:.2f}% (100-MAPE)")
    c5.metric("Best RMSE vs Mean", f"€{best['RMSE']:,.2f}", f"-{rmse_drop:.1f}% error drop")

    col_left, col_right = st.columns([1.15, 1.0])

    with col_left:
        st.subheader("Data Attrition & Chronological Split Funnel")
        funnel_fig = go.Figure(
            go.Funnel(
                y=[
                    "Raw Dataset (data/train.csv)",
                    f"Open Stores Only (-{audit['closed_rows']:,} closed)",
                    f"Valid Sales & Customers (-{audit['zero_suspicious_rows']} zeros)",
                    "Training Split (< 2015-06-20)",
                    "42-Day Future Test Holdout (>= 2015-06-20)",
                ],
                x=[
                    audit["raw_rows"],
                    audit["raw_rows"] - audit["closed_rows"],
                    audit["active_rows"],
                    audit["train_rows"],
                    audit["test_rows"],
                ],
                textinfo="value+percent initial",
                marker={"color": ["#0B2545", "#1D4ED8", "#0284C7", "#059669", "#EA580C"]},
            )
        )
        funnel_fig.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(funnel_fig, width="stretch")

    with col_right:
        st.subheader("3-Model Quick Leaderboard (40,282 Test Rows)")
        summary_show = bench_info["live_benchmark_df"][
            ["Model", "RMSE", "MAE", "R2_pct", "MAPE_pct", "Accuracy_pct", "Within_20pct"]
        ].rename(
            columns={
                "RMSE": "RMSE (€)",
                "MAE": "MAE (€)",
                "R2_pct": "R² (%)",
                "MAPE_pct": "MAPE (%)",
                "Accuracy_pct": "Accuracy (%)",
                "Within_20pct": "Within ±20% (%)",
            }
        )
        st.dataframe(summary_show, width="stretch", hide_index=True)

        st.markdown(
            """
            <div class="info-card">
                <b>Key Business &amp; Modeling Takeaways</b>
                <ul>
                    <li><b>Top Revenue Drivers:</b> Historical store baseline (<code>StoreMeanSales</code> ~68.3% importance) and active <code>Promo</code> (~15.8%).</li>
                    <li><b>Leakage-Free Design:</b> All scalers, Yeo-Johnson transforms, OneHotEncoder, and <code>StoreMeanSales</code> are fitted strictly before <code>2015-06-20</code>.</li>
                    <li><b>Non-Linear Advantage:</b> Random Forest cuts RMSE by <b>61.1%</b> vs mean baseline and reaches <b>81.40%</b> predictions within ±20%.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("DEPI Data Science Project Roadmap Slide")
    slide_path = REPORTS_DIR / "depi_roadmap_slide.png"
    if slide_path.exists():
        with st.expander("View Full 2560 × 1440 DEPI Presentation Slide", expanded=True):
            st.image(str(slide_path), caption="DEPI Data Science Roadmap — Retail Store Sales Forecasting", width="stretch")

    st.subheader("Repository Architecture & Script Explorer")
    folder_map = {
        "code/ (Preprocessing 01–08 & Loader)": CODE_DIR,
        "ML codes/ (3 Regression Models)": ML_DIR,
        "data/ (Datasets & Fitted Preprocessors)": DATA_DIR,
        "models/ (Trained .joblib Artifacts)": MODELS_DIR,
        "reports/ (CSVs, Plots & Slide)": REPORTS_DIR,
    }
    chosen_folder = st.selectbox("Inspect project directory", list(folder_map.keys()))
    target_dir = folder_map[chosen_folder]
    files_rows = [
        {
            "File": f.name,
            "Type": f.suffix or "doc",
            "Size (KB)": round(f.stat().st_size / 1024, 1),
            "Modified": dt.datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
        }
        for f in sorted(target_dir.iterdir())
        if f.is_file()
    ]
    st.dataframe(pd.DataFrame(files_rows), width="stretch", hide_index=True)


def render_eda_tab(raw_info: dict) -> None:
    """Tab 2: Interactive Exploratory Data Analysis across 844,338 open store-days & 1,115 stores."""
    eda_df = raw_info["eda_df"]
    store_catalog = raw_info["store_catalog"]

    st.subheader("Interactive Dataset Filters (Open Store-Days)")
    f1, f2, f3, f4, f5, f6 = st.columns([1.4, 1.0, 1.0, 0.9, 0.9, 1.0])

    min_d, max_d = eda_df["Date"].min().date(), eda_df["Date"].max().date()
    date_range = f1.date_input("Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d)
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = date_range
    else:
        start_d, end_d = min_d, max_d

    store_types = f2.multiselect("StoreType", ["a", "b", "c", "d"], default=["a", "b", "c", "d"])
    assortments = f3.multiselect("Assortment", ["a", "b", "c"], default=["a", "b", "c"])
    promo_opt = f4.selectbox("Promo", ["All", "Promo = 1", "No Promo = 0"])
    holiday_opt = f5.selectbox("Holiday", ["All", "Regular Days", "School Holiday", "State Holiday"])
    store_options = ["All Stores (1,115)"] + [int(s) for s in store_catalog["Store"].tolist()]
    chosen_store = f6.selectbox("Store ID", store_options)

    mask = (
        (eda_df["Date"] >= pd.Timestamp(start_d))
        & (eda_df["Date"] <= pd.Timestamp(end_d))
        & (eda_df["StoreType"].isin(store_types))
        & (eda_df["Assortment"].isin(assortments))
    )
    if promo_opt == "Promo = 1":
        mask &= eda_df["Promo"] == 1
    elif promo_opt == "No Promo = 0":
        mask &= eda_df["Promo"] == 0

    if holiday_opt == "Regular Days":
        mask &= (eda_df["SchoolHoliday"] == 0) & (eda_df["StateHoliday"] == "0")
    elif holiday_opt == "School Holiday":
        mask &= eda_df["SchoolHoliday"] == 1
    elif holiday_opt == "State Holiday":
        mask &= eda_df["StateHoliday"] != "0"

    if chosen_store != "All Stores (1,115)":
        mask &= eda_df["Store"] == int(chosen_store)

    filtered = eda_df.loc[mask]
    if filtered.empty:
        st.warning("No records match the current filter combination. Widen your filters above.")
        return

    promo_1 = filtered.loc[filtered["Promo"] == 1, "Sales"]
    promo_0 = filtered.loc[filtered["Promo"] == 0, "Sales"]
    if len(promo_1) > 0 and len(promo_0) > 0:
        promo_lift_str = f"{(promo_1.mean() / promo_0.mean() - 1) * 100:+.1f}%"
    else:
        promo_lift_str = "N/A"

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Filtered Store-Days", f"{len(filtered):,}", f"{filtered['Store'].nunique():,} store(s)")
    k2.metric("Mean Daily Sales", f"€{filtered['Sales'].mean():,.0f}", f"Median €{filtered['Sales'].median():,.0f}")
    k3.metric("Mean Customers / Day", f"{filtered['Customers'].mean():,.0f}", f"Corr w/ Sales {filtered['Sales'].corr(filtered['Customers']):.2f}")
    k4.metric("Avg Basket / Customer", f"€{filtered['SalesPerCustomer'].mean():.2f}")
    k5.metric("Promo Revenue Lift", promo_lift_str, "Promo=1 vs Promo=0")

    # 1. Time Series with 7-day rolling mean + cutoff marker
    daily = (
        filtered.groupby("Date", as_index=False)
        .agg(MeanSales=("Sales", "mean"), TotalSales=("Sales", "sum"), MeanCustomers=("Customers", "mean"))
        .sort_values("Date")
    )
    metric_choice = st.radio("Time-Series Metric", ["Average Daily Sales per Store (€)", "Total Daily Revenue (€)"], horizontal=True)
    y_col = "MeanSales" if "Average" in metric_choice else "TotalSales"
    daily["Rolling7"] = daily[y_col].rolling(7, min_periods=1).mean()

    ts_fig = go.Figure()
    ts_fig.add_trace(go.Scatter(x=daily["Date"], y=daily[y_col], name="Daily", line=dict(color="rgba(29, 78, 216, 0.35)", width=1.4)))
    ts_fig.add_trace(go.Scatter(x=daily["Date"], y=daily["Rolling7"], name="7-Day Rolling Mean", line=dict(color="#DC2626", width=2.4)))
    cutoff_ts = pd.Timestamp(raw_info["audit"]["cutoff_date"])
    if pd.Timestamp(start_d) <= cutoff_ts <= pd.Timestamp(end_d):
        ts_fig.add_vline(x=cutoff_ts.timestamp() * 1000, line_dash="dash", line_color="#059669", annotation_text="Train / 42-Day Test Split")
    ts_fig.update_layout(title=metric_choice, xaxis_rangeslider_visible=True, height=390, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(ts_fig, width="stretch")

    c_left, c_right = st.columns(2)

    with c_left:
        dow_agg = filtered.groupby(["DayOfWeek", "Promo"], as_index=False)["Sales"].mean()
        dow_agg["Day"] = dow_agg["DayOfWeek"].map(DAY_NAMES)
        dow_agg["PromoStatus"] = dow_agg["Promo"].map({0: "No Promo", 1: "Promo Active"})
        dow_fig = px.bar(
            dow_agg,
            x="Day",
            y="Sales",
            color="PromoStatus",
            barmode="group",
            category_orders={"Day": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]},
            color_discrete_map={"No Promo": "#94A3B8", "Promo Active": "#1D4ED8"},
            title="Average Sales by Day of Week & Promo",
            labels={"Sales": "Avg Daily Sales (€)"},
        )
        dow_fig.update_layout(height=360, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(dow_fig, width="stretch")

    with c_right:
        seg_agg = filtered.groupby(["StoreType", "Assortment"], observed=True, as_index=False).agg(
            MeanSales=("Sales", "mean"), MeanBasket=("SalesPerCustomer", "mean"), Days=("Sales", "count")
        )
        seg_fig = px.bar(
            seg_agg,
            x="StoreType",
            y="MeanSales",
            color="Assortment",
            barmode="group",
            title="Average Daily Sales by StoreType & Assortment",
            labels={"MeanSales": "Avg Daily Sales (€)"},
            color_discrete_sequence=["#0284C7", "#059669", "#7C3AED"],
        )
        seg_fig.update_layout(height=360, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(seg_fig, width="stretch")

    c_sc1, c_sc2 = st.columns([1.25, 1.0])
    with c_sc1:
        st_sub = store_catalog[store_catalog["StoreType"].isin(store_types) & store_catalog["Assortment"].isin(assortments)].dropna(subset=["CompetitionDistance"])
        comp_fig = px.scatter(
            st_sub,
            x="CompetitionDistance",
            y="OverallMeanSales",
            color="StoreType",
            size="MeanCustomers",
            hover_data=["Store", "Assortment", "Promo2", "MeanBasket"],
            color_discrete_map=STORE_COLORS,
            opacity=0.72,
            title="All 1,115 Stores: Competition Distance vs. Mean Daily Sales",
            labels={"CompetitionDistance": "Competition Distance (m)", "OverallMeanSales": "Mean Daily Sales (€)"},
        )
        comp_fig.update_layout(height=380, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(comp_fig, width="stretch")

    with c_sc2:
        st.markdown("**Store Catalog & Leaderboard**")
        show_cols = ["Store", "StoreType", "Assortment", "OverallMeanSales", "MeanCustomers", "MeanBasket", "CompetitionDistance", "Promo2"]
        st.dataframe(
            store_catalog[show_cols].sort_values("OverallMeanSales", ascending=False).round(2),
            height=340,
            width="stretch",
            hide_index=True,
        )


def render_pipeline_tab(raw_info: dict, bench_info: dict, artifacts: dict) -> None:
    """Tab 3: Walkthrough of preprocessing scripts 01–08 and live joblib inspectors."""
    audit = raw_info["audit"]
    st.subheader("Leakage-Free Preprocessing Pipeline (`code/01`–`08` + `pipeline_loader.py`)")

    steps_info = [
        ("01 — Data Exploration", f"Audits {audit['raw_rows']:,} raw records across {audit['n_stores']:,} stores (`2013-01-01` → `2015-07-31`), identifies {audit['closed_pct']}% closed rows, {audit['zero_suspicious_rows']} zero-sales/customer open rows, Promo2 structural NaNs, and strong `Sales ~ Customers` correlation."),
        ("02 — Data Cleaning & Feature Engineering", f"Drops closed days (`Open = 0`) and {audit['zero_suspicious_rows']} invalid open records leaving {audit['active_rows']:,} clean rows (`{audit['incomplete_store_count']}` stores flagged with `IncompleteHistory`), then adds calendar features + `CompetitionOpenMonths`, `Promo2OpenWeeks`, `IsPromo2Month`."),
        ("03 — Missing Values Handling", "Domain-aware imputation: median for right-skewed `CompetitionDistance` & `CompetitionOpenMonths`, mode for competitor opening dates, and explicit `0` / `'None'` placeholders for non-`Promo2` stores → 0 missing values."),
        ("04 — Outliers Handling", f"Replaces invalid `CompetitionOpenSinceYear = 1900` on Store 815 ({audit['year_1900_rows']} active / 779 raw rows) with store-level median `{audit['replacement_1900_year']}`, while preserving genuine peak `Sales` & `Customers` extremes verified by IQR audit."),
        ("05 — Numerical Feature Scaling", f"Fits `RobustScaler`, `MinMaxScaler`, `StandardScaler`, and masked `Promo2` `StandardScaler` strictly on `Date < {audit['cutoff_date']}`, leaving non-Promo2 placeholders fixed at `0.0`."),
        ("07 — Categorical One-Hot Encoding", f"Fits `OneHotEncoder(handle_unknown='ignore')` strictly on `Date < {audit['cutoff_date']}` across 5 categorical columns (`StoreType`, `Assortment`, `StateHoliday`, `PromoInterval`, `DayOfWeek`) adding `22` binary features."),
        ("06 — Yeo-Johnson Power Transformation", f"Fits `PowerTransformer(method='yeo-johnson', standardize=True)` strictly on `Date < {audit['cutoff_date']}` across the 5 skewed numerical features (`|skew| > 0.75`)."),
        ("08 — Final Train/Test Split & Target Encoding", f"Chronologically splits into `{audit['train_rows']:,}` Train and `{audit['test_rows']:,}` Test rows, computes train-only standardized `StoreMeanSales`, drops `Date`/`Store`/`Customers`, and exports 44-feature `train_ready.csv` & `test_ready.csv`."),
    ]

    selected_step = st.selectbox("Inspect Pipeline Step Details", [s[0] for s in steps_info])
    step_desc = dict(steps_info)[selected_step]
    st.info(f"**{selected_step}:** {step_desc} *(Every script `02`–`08` runs standalone in memory via `pipeline_loader.py`.)*")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Raw Missing Value Audit (`train.csv`)")
        st.dataframe(audit["missing_df"], width="stretch", hide_index=True)

        st.markdown("#### Saved Scalers (`data/scalers.joblib`)")
        scalers = artifacts["scalers"]
        scaler_rows = [
            {"Group": k, "Scaler": type(v["scaler"]).__name__, "Columns": ", ".join(v["columns"])}
            for k, v in scalers.items()
            if isinstance(v, dict)
        ]
        st.dataframe(pd.DataFrame(scaler_rows), width="stretch", hide_index=True)
        st.caption(f"Fitted strictly on: `{scalers.get('fitted_on', 'train split')}`")

    with c2:
        st.markdown("#### Yeo-Johnson PowerTransformer (`data/power_transformer.joblib`)")
        skew_df = bench_info["skew_df"]
        skew_melt = skew_df.melt(id_vars=["Feature", "Lambda"], value_vars=["SkewBefore", "SkewAfter"], var_name="Stage", value_name="Skewness")
        skew_fig = px.bar(
            skew_melt,
            x="Feature",
            y="Skewness",
            color="Stage",
            barmode="group",
            color_discrete_map={"SkewBefore": "#EF4444", "SkewAfter": "#10B981"},
            title="Train-Split Skewness Before vs. After Yeo-Johnson Transform",
        )
        skew_fig.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(skew_fig, width="stretch")
        st.dataframe(skew_df, width="stretch", hide_index=True)

    st.markdown("#### Complete 44-Feature Schema Explorer (with Model Drivers)")
    schema_df = pd.DataFrame({"Feature": bench_info["feature_cols"]})
    rf_map = bench_info["rf_fi"].set_index("Feature")["importance"].to_dict()
    dt_map = bench_info["dt_fi"].set_index("Feature")["importance"].to_dict()
    lr_map = bench_info["lr_coefs"].set_index("Feature")["coefficient"].to_dict()

    schema_df["RF_Importance"] = schema_df["Feature"].map(rf_map).round(4)
    schema_df["DT_Importance"] = schema_df["Feature"].map(dt_map).round(4)
    schema_df["LR_Coefficient"] = schema_df["Feature"].map(lr_map).round(2)

    search_feat = st.text_input("Filter features by name (e.g. Promo, DayOfWeek, Competition)", "")
    if search_feat:
        schema_df = schema_df[schema_df["Feature"].str.contains(search_feat, case=False, na=False)]
    st.dataframe(schema_df.sort_values("RF_Importance", ascending=False), width="stretch", hide_index=True, height=320)


def render_benchmark_tab(raw_info: dict, bench_info: dict) -> None:
    """Tab 4: 3-Model Benchmark, Interactive 42-Day Holdout Explorer, Diagnostics, and Feature Drivers."""
    bm_df = bench_info["live_benchmark_df"]
    test_meta = bench_info["test_meta"]

    st.subheader("Model Benchmark Comparison (42-Day Future Test Holdout · 40,282 Rows)")
    b1, b2 = st.columns([1.15, 1.0])

    with b1:
        metric_pick = st.selectbox(
            "Select Benchmark Metric to Visualize",
            ["RMSE", "MAE", "R2_pct", "Accuracy_pct", "MAPE_pct", "RMSPE_pct", "Within_20pct"],
            index=0,
        )
        fig_bm = px.bar(
            bm_df,
            x="Model",
            y=metric_pick,
            color="Model",
            text=bm_df[metric_pick].round(2),
            color_discrete_map=MODEL_COLORS,
            title=f"Holdout Comparison: {metric_pick}",
        )
        fig_bm.update_layout(showlegend=False, height=340, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_bm, width="stretch")

    with b2:
        st.markdown("**Full Unseen Test Set Metrics (Computed Live from `.joblib` Models)**")
        st.dataframe(bm_df, width="stretch", hide_index=True)
        st.markdown("**Saved Train vs Test Archive (`reports/*_metrics.csv`)**")
        st.dataframe(bench_info["saved_metrics_df"][["Model", "Dataset", "RMSE", "MAE", "R2_pct"]], width="stretch", hide_index=True)

    st.divider()
    st.subheader("Interactive 42-Day Test Holdout Forecast Explorer (`2015-06-20` → `2015-07-31`)")
    hc1, hc2, hc3, hc4 = st.columns([1.0, 1.0, 1.0, 1.4])
    store_picks = ["All Test Stores (Average)"] + sorted(int(s) for s in test_meta["Store"].unique())
    h_store = hc1.selectbox("Inspect Store in Holdout", store_picks, index=0)
    h_types = hc2.multiselect("Holdout StoreType", ["a", "b", "c", "d"], default=["a", "b", "c", "d"])
    h_promo = hc3.selectbox("Holdout Promo", ["All", "Promo = 1", "No Promo = 0"])
    h_models = hc4.multiselect("Models to Overlay", ["Random Forest", "Decision Tree", "Linear Regression"], default=["Random Forest", "Linear Regression"])

    h_mask = test_meta["StoreType"].isin(h_types)
    if h_store != "All Test Stores (Average)":
        h_mask &= test_meta["Store"] == int(h_store)
    if h_promo == "Promo = 1":
        h_mask &= test_meta["Promo"] == 1
    elif h_promo == "No Promo = 0":
        h_mask &= test_meta["Promo"] == 0

    h_sub = test_meta.loc[h_mask]
    if h_sub.empty:
        st.warning("No holdout rows match these filters.")
    else:
        col_map = {
            "Random Forest": "Pred_RandomForest",
            "Decision Tree": "Pred_DecisionTree",
            "Linear Regression": "Pred_LinearRegression",
        }
        # Show subset live metrics for each selected model
        if h_models:
            m_cols = st.columns(len(h_models))
            for idx, m_name in enumerate(h_models):
                m_res = eval_metrics(h_sub["Actual"], h_sub[col_map[m_name]])
                m_cols[idx].metric(
                    f"{m_name} (Filtered)",
                    f"RMSE €{m_res['RMSE']:,.0f}",
                    f"R² {m_res['R2_pct']:.1f}% · Acc {m_res['Accuracy_pct']:.1f}% · ±20%: {m_res['Within_20pct']:.1f}%",
                )

        daily_h = h_sub.groupby("Date", as_index=False)[["Actual", "Pred_RandomForest", "Pred_DecisionTree", "Pred_LinearRegression"]].mean()
        fig_holdout = go.Figure()
        fig_holdout.add_trace(go.Scatter(x=daily_h["Date"], y=daily_h["Actual"], name="Actual Sales", line=dict(color="#0F172A", width=3)))
        for m_name in h_models:
            fig_holdout.add_trace(
                go.Scatter(
                    x=daily_h["Date"],
                    y=daily_h[col_map[m_name]],
                    name=m_name,
                    line=dict(color=MODEL_COLORS[m_name], width=2, dash="dot" if m_name != "Random Forest" else "solid"),
                )
            )
        title_suffix = f"Store {h_store}" if h_store != "All Test Stores (Average)" else "Selected Segment Mean"
        fig_holdout.update_layout(title=f"Daily Actual vs. Predicted Sales ({title_suffix})", height=380, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_holdout, width="stretch")

        st.divider()
        st.subheader("Interactive Error Diagnostics & Feature Drivers")
        dc1, dc2 = st.columns([1.0, 1.0])
        diag_model = dc1.selectbox("Diagnostic Model", ["Random Forest", "Decision Tree", "Linear Regression"])
        sample_n = dc2.slider("Scatter Sample Points", min_value=500, max_value=min(8000, len(h_sub)), value=min(3000, len(h_sub)), step=500)

        pred_col = col_map[diag_model]
        sample_df = h_sub.sample(sample_n, random_state=42).copy()
        sample_df["PromoLabel"] = sample_df["Promo"].map({0: "No Promo", 1: "Promo Active"})

        p1, p2, p3 = st.columns(3)
        with p1:
            sc_fig = px.scatter(
                sample_df,
                x="Actual",
                y=pred_col,
                color="PromoLabel",
                opacity=0.38,
                color_discrete_map={"No Promo": "#64748B", "Promo Active": "#1D4ED8"},
                title=f"{diag_model}: Actual vs. Predicted",
                labels={"Actual": "Actual Sales (€)", pred_col: "Predicted Sales (€)"},
            )
            lim_max = float(max(sample_df["Actual"].max(), sample_df[pred_col].max()))
            sc_fig.add_shape(type="line", x0=0, y0=0, x1=lim_max, y1=lim_max, line=dict(color="red", dash="dash"))
            sc_fig.update_layout(height=350, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(sc_fig, width="stretch")

        with p2:
            residuals = h_sub[pred_col] - h_sub["Actual"]
            res_fig = px.histogram(
                residuals.clip(-6000, 6000),
                nbins=55,
                color_discrete_sequence=[MODEL_COLORS[diag_model]],
                title=f"{diag_model}: Residual Error (€)",
                labels={"value": "Predicted - Actual (€)"},
            )
            res_fig.add_vline(x=0, line_dash="dash", line_color="red")
            res_fig.update_layout(showlegend=False, height=350, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(res_fig, width="stretch")

        with p3:
            pct_err = ((h_sub[pred_col] - h_sub["Actual"]).abs() / h_sub["Actual"] * 100).clip(upper=60)
            pe_fig = px.histogram(
                pct_err,
                nbins=50,
                color_discrete_sequence=["#7C3AED"],
                title=f"{diag_model}: Abs % Error (Median {pct_err.median():.1f}%)",
                labels={"value": "Absolute % Error (clipped 60%)"},
            )
            pe_fig.add_vline(x=20, line_dash="dash", line_color="red", annotation_text="20% threshold")
            pe_fig.update_layout(showlegend=False, height=350, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(pe_fig, width="stretch")

    st.subheader("Top Model Drivers Explorer")
    top_n = st.slider("Number of Top Features", 5, 30, 12)
    fc1, fc2 = st.columns(2)
    with fc1:
        rf_top = bench_info["rf_fi"].head(top_n).iloc[::-1]
        dt_top = bench_info["dt_fi"].head(top_n).iloc[::-1]
        tree_pick = st.radio("Tree Feature Importances", ["Random Forest", "Decision Tree"], horizontal=True)
        t_df = rf_top if tree_pick == "Random Forest" else dt_top
        t_fig = px.bar(t_df, x="importance", y="Feature", orientation="h", color_discrete_sequence=["#059669" if tree_pick == "Random Forest" else "#0284C7"], title=f"Top {top_n} Importances — {tree_pick}")
        t_fig.update_layout(height=420, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(t_fig, width="stretch")

    with fc2:
        lr_top = bench_info["lr_coefs"].head(top_n).iloc[::-1].copy()
        lr_top["Sign"] = np.where(lr_top["coefficient"] >= 0, "Positive", "Negative")
        lr_fig = px.bar(
            lr_top,
            x="coefficient",
            y="Feature",
            orientation="h",
            color="Sign",
            color_discrete_map={"Positive": "#16A34A", "Negative": "#DC2626"},
            title=f"Top {top_n} Signed Coefficients — Linear Regression",
        )
        lr_fig.update_layout(height=420, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(lr_fig, width="stretch")

    with st.expander("Official Exported PNG Reports Gallery (`reports/`)"):
        g1, g2, g3 = st.columns(3)
        for col, fname, title in [
            (g1, "random_forest_diagnostics.png", "Random Forest Diagnostics"),
            (g2, "decision_tree_diagnostics.png", "Decision Tree Diagnostics"),
            (g3, "linear_regression_diagnostics.png", "Linear Regression Diagnostics"),
        ]:
            p = REPORTS_DIR / fname
            if p.exists():
                col.image(str(p), caption=title, width="stretch")


def render_forecaster_tab(raw_info: dict, bench_info: dict, artifacts: dict) -> None:
    """Tab 5: Real-time 3-model live sales forecaster & 14-day promo scenario simulator."""
    store_catalog = raw_info["store_catalog"]
    stats = raw_info["pipeline_stats"]
    feature_cols = bench_info["feature_cols"]
    models = artifacts["models"]

    st.subheader("Live Store Sales Forecaster & Promo What-If Simulator")
    st.caption("Inputs pass through your exact saved `scalers.joblib`, `categorical_encoder.joblib`, `power_transformer.joblib`, and train-only `StoreMeanSales` standardization into all 3 `.joblib` models.")

    mode = st.radio("Store Input Mode", ["Select Existing Rossmann Store (1–1,115)", "Custom New Store Parameters"], horizontal=True)

    c_left, c_right = st.columns([1.0, 1.55])

    with c_left:
        if mode.startswith("Select"):
            selected_id = st.selectbox("Store ID", store_catalog["Store"].tolist(), index=0)
            s_row = store_catalog.loc[store_catalog["Store"] == selected_id].iloc[0]
            default_type = str(s_row["StoreType"])
            default_assort = str(s_row["Assortment"])
            default_comp_dist = float(s_row["CompetitionDistance"]) if pd.notna(s_row["CompetitionDistance"]) else stats["med_comp_dist"]
            raw_cy = s_row["CompetitionOpenSinceYear"]
            default_comp_year = int(raw_cy) if pd.notna(raw_cy) and raw_cy != 1900 else int(stats["mode_comp_year"])
            raw_cm = s_row["CompetitionOpenSinceMonth"]
            default_comp_month = int(raw_cm) if pd.notna(raw_cm) else int(stats["mode_comp_month"])
            default_p2 = int(s_row["Promo2"])
            default_p2_week = int(s_row["Promo2SinceWeek"]) if default_p2 == 1 and pd.notna(s_row["Promo2SinceWeek"]) else 14
            default_p2_year = int(s_row["Promo2SinceYear"]) if default_p2 == 1 and pd.notna(s_row["Promo2SinceYear"]) else 2012
            default_p2_int = str(s_row["PromoInterval"]) if default_p2 == 1 and str(s_row["PromoInterval"]) != "None" else "Jan,Apr,Jul,Oct"
            default_mean_sales = float(s_row["TrainMeanSales"])
            store_id_val = int(selected_id)
        else:
            store_id_val = 99999
            default_type, default_assort = "a", "a"
            default_comp_dist, default_comp_year, default_comp_month = 2300.0, 2010, 6
            default_p2, default_p2_week, default_p2_year, default_p2_int = 0, 14, 2012, "Jan,Apr,Jul,Oct"
            default_mean_sales = float(stats["global_train_mean"])

        with st.form("forecast_inputs"):
            f_date = st.date_input("Forecast Date", value=dt.date(2015, 7, 13), min_value=dt.date(2013, 1, 1), max_value=dt.date(2016, 12, 31))
            r1a, r1b = st.columns(2)
            promo_flag = int(r1a.checkbox("Promo Active", value=True))
            school_hol = int(r1b.checkbox("School Holiday", value=False))
            state_hol = st.selectbox("State Holiday", ["0", "a", "b", "c"], format_func=lambda x: {"0": "0 (None)", "a": "a (Public)", "b": "b (Easter)", "c": "c (Christmas)"}[x])

            r2a, r2b = st.columns(2)
            store_type = r2a.selectbox("StoreType", ["a", "b", "c", "d"], index=["a", "b", "c", "d"].index(default_type), key=f"st_{store_id_val}")
            assortment = r2b.selectbox("Assortment", ["a", "b", "c"], index=["a", "b", "c"].index(default_assort), key=f"as_{store_id_val}")

            r2c, r2d = st.columns(2)
            comp_dist = r2c.number_input("Competition Dist (m)", min_value=20.0, max_value=80000.0, value=float(default_comp_dist), step=100.0, key=f"cd_{store_id_val}")
            custom_mean_sales = r2d.number_input("Store Avg Sales (€)", min_value=500.0, max_value=35000.0, value=round(default_mean_sales, 1), step=100.0, key=f"sms_{store_id_val}")

            r3a, r3b = st.columns(2)
            comp_year = r3a.number_input("Comp Open Year", min_value=1990, max_value=2016, value=int(max(1990, min(2016, default_comp_year))), key=f"cy_{store_id_val}")
            comp_month = r3b.number_input("Comp Open Month", min_value=1, max_value=12, value=int(default_comp_month), key=f"cm_{store_id_val}")

            promo2 = int(st.checkbox("Promo2 Enrolled", value=bool(default_p2), key=f"p2_{store_id_val}"))
            p2_interval = st.selectbox("Promo2 Interval", ["Jan,Apr,Jul,Oct", "Feb,May,Aug,Nov", "Mar,Jun,Sept,Dec"], index=["Jan,Apr,Jul,Oct", "Feb,May,Aug,Nov", "Mar,Jun,Sept,Dec"].index(default_p2_int if default_p2_int in ["Jan,Apr,Jul,Oct", "Feb,May,Aug,Nov", "Mar,Jun,Sept,Dec"] else "Jan,Apr,Jul,Oct"), key=f"p2i_{store_id_val}")

            r5a, r5b = st.columns(2)
            p2_year = r5a.number_input("Promo2 Start Year", min_value=2009, max_value=2016, value=int(max(2009, min(2016, default_p2_year))), key=f"p2y_{store_id_val}")
            p2_week = r5b.number_input("Promo2 Start Week", min_value=1, max_value=52, value=int(max(1, min(52, default_p2_week))), key=f"p2w_{store_id_val}")

            horizon_days = st.slider("Forward Horizon Simulation (Days)", min_value=7, max_value=21, value=14)
            st.form_submit_button("Run Live Forecast", type="primary", width="stretch")

    base_scenario = {
        "Store": store_id_val,
        "Date": pd.Timestamp(f_date),
        "Promo": promo_flag,
        "SchoolHoliday": school_hol,
        "StateHoliday": state_hol,
        "StoreType": store_type,
        "Assortment": assortment,
        "CompetitionDistance": comp_dist,
        "CompetitionOpenSinceYear": comp_year,
        "CompetitionOpenSinceMonth": comp_month,
        "Promo2": promo2,
        "Promo2SinceYear": p2_year,
        "Promo2SinceWeek": p2_week,
        "PromoInterval": p2_interval if promo2 == 1 else "None",
        "CustomStoreMeanSales": custom_mean_sales,
    }

    vec_current = transform_scenario_rows([base_scenario], artifacts, stats, feature_cols)
    scenario_no_promo = {**base_scenario, "Promo": 0}
    scenario_promo = {**base_scenario, "Promo": 1}
    vec_pair = transform_scenario_rows([scenario_no_promo, scenario_promo], artifacts, stats, feature_cols)

    preds_current = {
        "Random Forest": float(models["Random Forest"].predict(vec_current)[0]),
        "Decision Tree": float(models["Decision Tree"].predict(vec_current)[0]),
        "Linear Regression": float(np.clip(models["Linear Regression"].predict(vec_current)[0], 0.0, None)),
    }

    with c_right:
        st.markdown(f"#### Predictions for `{f_date}` ({DAY_NAMES[f_date.isoweekday()]}) · Store `{store_id_val}`")
        pm1, pm2, pm3 = st.columns(3)
        for col, m_name in [(pm1, "Random Forest"), (pm2, "Decision Tree"), (pm3, "Linear Regression")]:
            val = preds_current[m_name]
            delta_pct = (val / custom_mean_sales - 1) * 100
            col.metric(m_name, f"€{val:,.0f}", f"{delta_pct:+.1f}% vs store avg")

        rf_off, rf_on = models["Random Forest"].predict(vec_pair)
        promo_diff = float(rf_on - rf_off)
        promo_diff_pct = (rf_on / rf_off - 1) * 100 if rf_off > 0 else 0.0
        st.success(f"**What-If Promo Impact (Random Forest on {DAY_NAMES[f_date.isoweekday()]}):** Promo Off `€{rf_off:,.0f}` → Promo On `€{rf_on:,.0f}` (**{promo_diff:+,.0f}€ / {promo_diff_pct:+.1f}%**)")

        # Horizon curve (next N days)
        horizon_rows = []
        dates_seq = [pd.Timestamp(f_date) + pd.Timedelta(days=i) for i in range(horizon_days)]
        for d_i in dates_seq:
            # Realistic weekday Promo toggle based on user's promo_flag for Mon–Fri
            is_wknd = d_i.dayofweek >= 5
            horizon_rows.append({**base_scenario, "Date": d_i, "Promo": 0 if is_wknd else promo_flag})

        vec_horizon = transform_scenario_rows(horizon_rows, artifacts, stats, feature_cols)
        horizon_df = pd.DataFrame({
            "Date": dates_seq,
            "Weekday": [DAY_NAMES[d.dayofweek + 1] for d in dates_seq],
            "Promo": [r["Promo"] for r in horizon_rows],
            "Random Forest": models["Random Forest"].predict(vec_horizon),
            "Decision Tree": models["Decision Tree"].predict(vec_horizon),
            "Linear Regression": np.clip(models["Linear Regression"].predict(vec_horizon), 0.0, None),
        })

        fig_hz = go.Figure()
        for m_name in ["Random Forest", "Decision Tree", "Linear Regression"]:
            fig_hz.add_trace(
                go.Scatter(
                    x=horizon_df["Date"],
                    y=horizon_df[m_name],
                    name=m_name,
                    mode="lines+markers",
                    line=dict(color=MODEL_COLORS[m_name], width=2.5 if m_name == "Random Forest" else 1.8),
                )
            )
        fig_hz.update_layout(title=f"{horizon_days}-Day Forward Forecast Schedule", yaxis_title="Predicted Sales (€)", height=340, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_hz, width="stretch")

        csv_bytes = horizon_df.round({"Random Forest": 2, "Decision Tree": 2, "Linear Regression": 2}).to_csv(index=False).encode("utf-8")
        st.download_button("Download Forecast Schedule CSV", data=csv_bytes, file_name=f"rossmann_forecast_store_{store_id_val}.csv", mime="text/csv")

        with st.expander("Inspect Preprocessed 44-Feature Vector Sent to Models"):
            st.dataframe(vec_current.T.rename(columns={0: "Transformed Value"}).round(4), width="stretch", height=260)


def main() -> None:
    artifacts = load_artifacts()
    raw_info = load_raw_and_store_catalog()
    bench_info = load_holdout_and_benchmarks()

    render_header(raw_info["audit"])

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "1. Overview & Roadmap",
        "2. Interactive EDA",
        "3. Pipeline & Features",
        "4. Model Benchmark",
        "5. Live Forecaster",
    ])

    with tab1:
        render_overview_tab(raw_info, bench_info)
    with tab2:
        render_eda_tab(raw_info)
    with tab3:
        render_pipeline_tab(raw_info, bench_info, artifacts)
    with tab4:
        render_benchmark_tab(raw_info, bench_info)
    with tab5:
        render_forecaster_tab(raw_info, bench_info, artifacts)


if __name__ == "__main__":
    main()
