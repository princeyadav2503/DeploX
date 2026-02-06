import os
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import streamlit as st

DATASET_GLOB = "*.csv"
TARGET_COL = "arpu_9"
DROP_COLS = ["mobile_number"]

MODEL_OPTIONS = {
    "Linear Regression (Scaled)": {
        "model_path": "models/telecom_regression_model.pkl",
        "scaler_path": "models/scaler.pkl",
        "needs_scaling": True,
    },
    "Random Forest": {
        "model_path": "models/random_forest_model.pkl",
        "scaler_path": None,
        "needs_scaling": False,
    },
}

# Keep the UI compact by asking for only a handful of high-signal features.
UI_FEATURES = [
    "arpu_6",
    "arpu_7",
    "arpu_8",
    "total_og_mou_8",
    "total_ic_mou_8",
    "total_rech_amt_8",
    "total_rech_num_8",
    "vol_2g_mb_8",
    "vol_3g_mb_8",
    "aon",
]


def find_dataset_path() -> str | None:
    candidates = sorted(Path(".").glob(DATASET_GLOB))
    if not candidates:
        return None
    return str(candidates[0])


@st.cache_data
def load_dataset(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_resource
def load_pickle(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    working = df.copy()
    if TARGET_COL in working.columns:
        working = working.drop(columns=[TARGET_COL])
    for col in DROP_COLS:
        if col in working.columns:
            working = working.drop(columns=[col])
    object_cols = working.select_dtypes(include=["object"]).columns
    if len(object_cols) > 0:
        working = working.drop(columns=object_cols)
    return working


def resolve_feature_list(model, scaler, fallback_df: pd.DataFrame | None) -> list[str]:
    if scaler is not None and hasattr(scaler, "feature_names_in_"):
        return list(scaler.feature_names_in_)
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    if fallback_df is not None:
        return list(fallback_df.columns)
    return []


def align_features(df: pd.DataFrame, feature_list: list[str]) -> pd.DataFrame:
    missing = [c for c in feature_list if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    return df[feature_list]


def build_full_input(
    user_inputs: dict[str, float],
    feature_list: list[str],
    defaults: pd.Series | None,
) -> pd.DataFrame:
    row = {}
    for col in feature_list:
        if col in user_inputs:
            row[col] = user_inputs[col]
        elif defaults is not None and col in defaults:
            value = defaults[col]
            row[col] = float(value) if pd.notna(value) else 0.0
        else:
            row[col] = 0.0
    return pd.DataFrame([row])


st.set_page_config(page_title="Telecom ARPU Predictor", layout="wide")

st.title("Telecom ARPU Predictor")
st.caption("Select a model, enter feature values, and get an ARPU prediction.")

with st.sidebar:
    st.header("Model Selection")
    model_name = st.selectbox("Choose model", list(MODEL_OPTIONS.keys()))
    st.markdown("---")
    st.subheader("Data Source")
    dataset_path = find_dataset_path()
    upload = st.file_uploader("Upload CSV (optional)", type=["csv"])
    if upload is not None:
        data_df = pd.read_csv(upload)
        source_label = "Uploaded CSV"
    elif dataset_path is not None:
        data_df = load_dataset(dataset_path)
        source_label = f"Local CSV: {dataset_path}"
    else:
        data_df = None
        source_label = "No CSV found"
    st.write(source_label)

model_info = MODEL_OPTIONS[model_name]

if not os.path.exists(model_info["model_path"]):
    st.error(f"Model file not found: {model_info['model_path']}")
    st.stop()

model = load_pickle(model_info["model_path"])
scaler = None
if model_info["needs_scaling"]:
    if model_info["scaler_path"] and os.path.exists(model_info["scaler_path"]):
        scaler = load_pickle(model_info["scaler_path"])
    else:
        st.error("Scaler file not found for the selected model.")
        st.stop()

feature_df = prepare_features(data_df) if data_df is not None else None
feature_list = resolve_feature_list(model, scaler, feature_df)

if not feature_list:
    st.warning("No feature list available. Provide a dataset CSV to build inputs.")
    st.stop()

if feature_df is None:
    st.info("Using zero defaults since no dataset was loaded.")
    feature_df = pd.DataFrame(columns=feature_list)

defaults = None
if not feature_df.empty:
    defaults = feature_df.median(numeric_only=True)

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Single Prediction")
    with st.form("single_prediction_form"):
        inputs = {}
        ui_cols = [c for c in UI_FEATURES if c in feature_list]
        if not ui_cols:
            st.warning("UI feature list does not match the model features.")
            st.stop()
        for col in ui_cols:
            default_value = 0.0
            if defaults is not None and col in defaults and pd.notna(defaults[col]):
                default_value = float(defaults[col])
            inputs[col] = st.number_input(col, value=float(default_value))
        submitted = st.form_submit_button("Predict")

    if submitted:
        input_df = build_full_input(inputs, feature_list, defaults)
        if model_info["needs_scaling"]:
            scaled = scaler.transform(input_df)
            prediction = model.predict(scaled)
        else:
            prediction = model.predict(input_df)
        st.success(f"Predicted ARPU: {prediction[0]:.4f}")

with col2:
    st.subheader("Batch Prediction")
    batch_upload = st.file_uploader("Upload CSV for batch prediction", type=["csv"], key="batch")
    if batch_upload is not None:
        batch_df = pd.read_csv(batch_upload)
        batch_features = prepare_features(batch_df)
        try:
            batch_features = align_features(batch_features, feature_list)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()
        if model_info["needs_scaling"]:
            batch_scaled = scaler.transform(batch_features)
            preds = model.predict(batch_scaled)
        else:
            preds = model.predict(batch_features)
        results = batch_df.copy()
        results["predicted_arpu_9"] = preds
        st.write(results.head(10))
        st.download_button(
            "Download Predictions",
            results.to_csv(index=False).encode("utf-8"),
            file_name="predictions.csv",
            mime="text/csv",
        )

st.markdown("---")
st.markdown(
    "Tip: If your dataset includes non-numeric columns, they are dropped to match training. "
    "Make sure all numeric features used during training are present."
)
