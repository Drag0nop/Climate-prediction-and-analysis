from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eda import create_correlation_figure, create_feature_scatter, create_prediction_figure
from src.feature_engineering import MODEL_FEATURES
from src.pipeline import run_pipeline


st.set_page_config(page_title="Climate Change Prediction & Analysis", layout="wide")
st.title("Climate Change Prediction & Analysis")

@st.cache_resource(show_spinner=False)
def load_pipeline_results(scale_numeric: bool) -> dict:
    result = run_pipeline(scale_numeric=scale_numeric)
    return {
        "processed_df": result.processed_df,
        "summary": result.summary,
        "correlations": result.correlations,
        "artifacts": result.artifacts,
        "runtime_seconds": result.runtime_seconds,
        "saved_paths": result.saved_paths,
    }


with st.sidebar:
    st.header("Pipeline Settings")
    scale_numeric = st.toggle("Scale numeric features", value=True)
    rerun_requested = st.button("Rebuild Pipeline", use_container_width=True)
    st.write("This app trains on the datasets found in `data/co2_emissions.csv` and `data/weather.csv`.")

if rerun_requested:
    load_pipeline_results.clear()

results = load_pipeline_results(scale_numeric=scale_numeric)
df = results["processed_df"]
artifacts = results["artifacts"]


def predict_temperature(sample_features: pd.DataFrame) -> float:
    prediction = (
        0.35 * artifacts.ridge_pipeline.predict(sample_features)
        + 0.65 * artifacts.random_forest_pipeline.predict(sample_features)
    )[0]
    return float(prediction)


def create_explainer_figure(dataframe: pd.DataFrame) -> plt.Figure:
    monthly_summary = (
        dataframe.groupby(["year", "month"], as_index=False)
        .agg(
            avg_temperature_c=("temperature_celsius", "mean"),
            avg_co2=("co2_average", "mean"),
        )
        .sort_values(["year", "month"])
    )
    monthly_summary["label"] = monthly_summary["year"].astype(str) + "-" + monthly_summary["month"].astype(str).str.zfill(2)

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(monthly_summary["label"], monthly_summary["avg_temperature_c"], marker="o", linewidth=2, color="#d97706")
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Average Temperature (C)", color="#d97706")
    ax1.tick_params(axis="y", labelcolor="#d97706")
    ax1.tick_params(axis="x", rotation=45)

    ax2 = ax1.twinx()
    ax2.plot(monthly_summary["label"], monthly_summary["avg_co2"], marker="s", linewidth=2, color="#2563eb")
    ax2.set_ylabel("Average CO2", color="#2563eb")
    ax2.tick_params(axis="y", labelcolor="#2563eb")

    fig.suptitle("Temperature and CO2 Trend Overview")
    fig.tight_layout()
    return fig


def build_manual_input_frame(reference_row: pd.Series) -> pd.DataFrame:
    manual_values: dict[str, object] = {}
    with st.form("manual_prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            manual_values["country"] = st.text_input("Country", value=str(reference_row["country"]))
            manual_values["location_name"] = st.text_input("Location Name", value=str(reference_row["location_name"]))
            manual_values["condition_text"] = st.selectbox(
                "Condition",
                options=sorted(df["condition_text"].dropna().unique().tolist()),
                index=max(sorted(df["condition_text"].dropna().unique().tolist()).index(reference_row["condition_text"]), 0)
                if pd.notna(reference_row["condition_text"])
                else 0,
            )
            manual_values["moon_phase"] = st.selectbox(
                "Moon Phase",
                options=sorted(df["moon_phase"].dropna().unique().tolist()),
                index=max(sorted(df["moon_phase"].dropna().unique().tolist()).index(reference_row["moon_phase"]), 0)
                if pd.notna(reference_row["moon_phase"])
                else 0,
            )
            manual_values["latitude"] = st.number_input("Latitude", value=float(reference_row["latitude"]))
            manual_values["longitude"] = st.number_input("Longitude", value=float(reference_row["longitude"]))
            manual_values["wind_kph"] = st.number_input("Wind KPH", value=float(reference_row["wind_kph"]))
            manual_values["wind_degree"] = st.number_input("Wind Degree", value=float(reference_row["wind_degree"]))
            manual_values["pressure_mb"] = st.number_input("Pressure MB", value=float(reference_row["pressure_mb"]))
            manual_values["precip_mm"] = st.number_input("Precipitation MM", value=float(reference_row["precip_mm"]))
            manual_values["humidity"] = st.number_input("Humidity", min_value=0.0, max_value=100.0, value=float(reference_row["humidity"]))
            manual_values["cloud"] = st.number_input("Cloud", min_value=0.0, max_value=100.0, value=float(reference_row["cloud"]))
            manual_values["visibility_km"] = st.number_input("Visibility KM", value=float(reference_row["visibility_km"]))
            manual_values["uv_index"] = st.number_input("UV Index", value=float(reference_row["uv_index"]))
        with col2:
            manual_values["gust_kph"] = st.number_input("Gust KPH", value=float(reference_row["gust_kph"]))
            manual_values["air_quality_Carbon_Monoxide"] = st.number_input(
                "Air Quality CO", value=float(reference_row["air_quality_Carbon_Monoxide"])
            )
            manual_values["air_quality_Ozone"] = st.number_input(
                "Air Quality Ozone", value=float(reference_row["air_quality_Ozone"])
            )
            manual_values["air_quality_Nitrogen_dioxide"] = st.number_input(
                "Air Quality NO2", value=float(reference_row["air_quality_Nitrogen_dioxide"])
            )
            manual_values["air_quality_Sulphur_dioxide"] = st.number_input(
                "Air Quality SO2", value=float(reference_row["air_quality_Sulphur_dioxide"])
            )
            manual_values["air_quality_PM2.5"] = st.number_input(
                "Air Quality PM2.5", value=float(reference_row["air_quality_PM2.5"])
            )
            manual_values["air_quality_PM10"] = st.number_input(
                "Air Quality PM10", value=float(reference_row["air_quality_PM10"])
            )
            manual_values["air_quality_us-epa-index"] = st.number_input(
                "US EPA Index", value=float(reference_row["air_quality_us-epa-index"])
            )
            manual_values["air_quality_gb-defra-index"] = st.number_input(
                "GB DEFRA Index", value=float(reference_row["air_quality_gb-defra-index"])
            )
            manual_values["moon_illumination"] = st.number_input(
                "Moon Illumination", min_value=0.0, max_value=100.0, value=float(reference_row["moon_illumination"])
            )
            manual_values["daylight_minutes"] = st.number_input(
                "Daylight Minutes", min_value=0.0, max_value=1440.0, value=float(reference_row["daylight_minutes"])
            )
            manual_values["month"] = st.number_input("Month", min_value=1, max_value=12, value=int(reference_row["month"]))
            manual_values["day"] = st.number_input("Day", min_value=1, max_value=31, value=int(reference_row["day"]))
            manual_values["hour"] = st.number_input("Hour", min_value=0, max_value=23, value=int(reference_row["hour"]))
        with col3:
            manual_values["day_of_year"] = st.number_input(
                "Day Of Year", min_value=1, max_value=366, value=int(reference_row["day_of_year"])
            )
            manual_values["week_of_year"] = st.number_input(
                "Week Of Year", min_value=1, max_value=53, value=int(reference_row["week_of_year"])
            )
            manual_values["weekend_flag"] = st.selectbox("Weekend Flag", options=[0, 1], index=int(reference_row["weekend_flag"]))
            manual_values["month_sin"] = st.number_input("Month Sin", value=float(reference_row["month_sin"]), format="%.6f")
            manual_values["month_cos"] = st.number_input("Month Cos", value=float(reference_row["month_cos"]), format="%.6f")
            manual_values["decimal"] = st.number_input("Decimal Date", value=float(reference_row["decimal"]), format="%.3f")
            manual_values["co2_average"] = st.number_input("CO2 Average", value=float(reference_row["co2_average"]))
            manual_values["average_unc"] = st.number_input("CO2 Average Unc", value=float(reference_row["average_unc"]))
            manual_values["co2_trend"] = st.number_input("CO2 Trend", value=float(reference_row["co2_trend"]))
            manual_values["trend_unc"] = st.number_input("CO2 Trend Unc", value=float(reference_row["trend_unc"]))
            manual_values["co2_seasonal_gap"] = st.number_input(
                "CO2 Seasonal Gap", value=float(reference_row["co2_seasonal_gap"])
            )
            manual_values["co2_rolling_3"] = st.number_input("CO2 Rolling 3", value=float(reference_row["co2_rolling_3"]))
            manual_values["humidity_temp_interaction"] = st.number_input(
                "Humidity Temp Interaction", value=float(reference_row["humidity_temp_interaction"])
            )
            manual_values["air_quality_pm_ratio"] = st.number_input(
                "PM2.5 / PM10 Ratio",
                value=float(reference_row["air_quality_pm_ratio"]) if pd.notna(reference_row["air_quality_pm_ratio"]) else 0.0,
                format="%.6f",
            )
        submitted = st.form_submit_button("Predict From Manual Values", use_container_width=True)

    if submitted:
        return pd.DataFrame([manual_values], columns=MODEL_FEATURES)
    return pd.DataFrame()

metric_cols = st.columns(5)
metric_cols[0].metric("Rows", f"{results['summary']['rows']:,}")
metric_cols[1].metric("Countries", f"{results['summary']['countries']}")
metric_cols[2].metric("Locations", f"{results['summary']['locations']}")
metric_cols[3].metric("Ensemble R2", f"{artifacts.metrics['ensemble']['r2']:.3f}")
metric_cols[4].metric("Runtime", f"{results['runtime_seconds']:.2f}s")

st.info(
    "The metrics below are computed from the datasets currently inside your local `data/` folder. "
    "If you later replace them with a larger multi-decade dataset, the same pipeline can be retrained from this app."
)

overview_tab, eda_tab, model_tab, inference_tab = st.tabs(
    ["Overview", "EDA", "Model Performance", "Inference"]
)

with overview_tab:
    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Dataset Snapshot")
        st.write(
            {
                "Date range": f"{results['summary']['date_min']} to {results['summary']['date_max']}",
                "Saved model": results["saved_paths"]["model"],
                "Processed export": results["saved_paths"]["processed_data"],
            }
        )
        st.dataframe(df.head(20), use_container_width=True)
    with right:
        st.subheader("Top Numeric Correlations")
        st.dataframe(results["correlations"], use_container_width=True, hide_index=True)

    st.subheader("Easy Explanation Graph")
    st.pyplot(create_explainer_figure(df), clear_figure=True)
    st.caption("This chart gives you a simple story to explain: how the average temperature and merged CO2 signal move across the available months in your dataset.")

    st.subheader("Test With Your Own Values")
    base_index = st.selectbox(
        "Start from an existing row, then edit the values below",
        options=df.index.tolist(),
        index=0,
        format_func=lambda idx: f"{df.loc[idx, 'country']} | {df.loc[idx, 'location_name']} | {df.loc[idx, 'last_updated']}",
        key="overview_base_row",
    )
    manual_input_df = build_manual_input_frame(df.loc[base_index])
    if not manual_input_df.empty:
        manual_prediction = predict_temperature(manual_input_df)
        st.success(f"Predicted temperature from manual values: {manual_prediction:.2f} C")
        preview = manual_input_df.T.reset_index()
        preview.columns = ["feature", "value"]
        preview["value"] = preview["value"].astype(str)
        st.dataframe(preview, use_container_width=True, hide_index=True)

with eda_tab:
    corr_features = [
        "temperature_celsius",
        "humidity",
        "pressure_mb",
        "uv_index",
        "air_quality_Ozone",
        "air_quality_PM2.5",
        "co2_average",
        "co2_trend",
    ]
    st.subheader("Correlation Heatmap")
    st.pyplot(create_correlation_figure(df, corr_features), clear_figure=True)

    scatter_col1, scatter_col2 = st.columns(2)
    with scatter_col1:
        st.pyplot(create_feature_scatter(df, "co2_average", "temperature_celsius"), clear_figure=True)
    with scatter_col2:
        st.pyplot(create_feature_scatter(df, "humidity", "temperature_anomaly"), clear_figure=True)

    st.subheader("Anomalous Warming Events")
    event_rate = df["anomalous_warming_event"].mean()
    st.write(f"Share of records flagged as anomalous warming events: `{event_rate:.1%}`")
    st.dataframe(
        df.loc[df["anomalous_warming_event"] == 1, ["country", "location_name", "last_updated", "temperature_celsius", "temperature_anomaly"]]
        .head(25),
        use_container_width=True,
        hide_index=True,
    )

with model_tab:
    st.subheader("Regression Benchmarks")
    metric_rows = []
    for model_name, metric_values in artifacts.metrics.items():
        if isinstance(metric_values, dict):
            metric_rows.append(
                {
                    "model": model_name,
                    "r2": metric_values["r2"],
                    "mae": metric_values["mae"],
                    "rmse": metric_values["rmse"],
                }
            )
    st.dataframe(pd.DataFrame(metric_rows), use_container_width=True, hide_index=True)
    improvement = artifacts.metrics["ensemble_improvement_vs_linear_r2"]
    st.write(f"Ensemble improvement over linear regression (R2 delta): `{improvement:.3f}`")
    st.pyplot(
        create_prediction_figure(artifacts.y_test, pd.Series(artifacts.ensemble_predictions)),
        clear_figure=True,
    )

with inference_tab:
    st.subheader("Predict From an Existing Record")
    selected_index = st.selectbox(
        "Choose a row from the processed dataset",
        options=df.index.tolist(),
        index=0,
        format_func=lambda idx: f"{df.loc[idx, 'country']} | {df.loc[idx, 'location_name']} | {df.loc[idx, 'last_updated']}",
    )

    sample_features = df.loc[[selected_index], MODEL_FEATURES]
    prediction = predict_temperature(sample_features)
    actual_value = df.loc[selected_index, "temperature_celsius"]

    pred_col, actual_col = st.columns(2)
    pred_col.metric("Predicted Temperature (C)", f"{prediction:.2f}")
    actual_col.metric("Actual Temperature (C)", f"{actual_value:.2f}")

    feature_preview = sample_features.T.reset_index()
    feature_preview.columns = ["feature", "value"]
    feature_preview["value"] = feature_preview["value"].astype(str)
    st.dataframe(feature_preview, use_container_width=True, hide_index=True)

st.caption(f"Artifacts are stored under: `{Path(results['saved_paths']['model']).parent.parent}`")
