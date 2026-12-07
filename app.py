import numpy as np
import pandas as pd
import joblib
import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="Retail Sales Predictor", page_icon="🛒", layout="wide")

import os

# Folder where the notebook saved both files
MODEL_DIR = r"C:\Users\Sanju\OneDrive\Deep Learning"
MODEL_PATH = os.path.join(MODEL_DIR, "retail.keras")
PREPROCESSOR_PATH = os.path.join(MODEL_DIR, "preprocessor.joblib")

NUM_COLS = ["RETAIL SALES", "RETAIL TRANSFERS", "WAREHOUSE SALES"]
GROUP_COLS = ["DATE", "YEAR", "MONTH", "ITEM CODE", "ITEM DESCRIPTION", "ITEM TYPE", "SUPPLIER"]

FEATURES = [
    "YEAR", "MONTH_SIN", "MONTH_COS",
    "RETAIL_SALES_LAG_1", "RETAIL_SALES_LAG_2", "RETAIL_SALES_LAG_3", "RETAIL_SALES_LAG_12",
    "RETAIL_TRANSFERS_LAG_1", "WAREHOUSE_SALES_LAG_1",
    "ROLLING_MEAN_3M", "ROLLING_MEAN_6M",
    "ITEM TYPE", "SUPPLIER", "ITEM CODE",
]


# ----------------------------------------------------------------------------
# Loaders
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model...")
def load_artifacts():
    model = tf.keras.models.load_model(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    return model, preprocessor


@st.cache_data(show_spinner=False)
def get_dropdown_options(_preprocessor):
    """Read the categories the preprocessor saw during training."""
    item_types = _preprocessor.named_transformers_["low_cat"].named_steps["onehot"].categories_[0]
    target_enc = _preprocessor.named_transformers_["high_cat"].named_steps["target_enc"]
    suppliers, item_codes = target_enc.categories_  # order: SUPPLIER, ITEM CODE

    def clean(values):
        return sorted({v for v in values.tolist() if pd.notna(v)}, key=str)

    return clean(item_types), clean(suppliers), clean(item_codes)


def predict(model, preprocessor, features_df: pd.DataFrame) -> np.ndarray:
    X = preprocessor.transform(features_df[FEATURES])
    preds = model.predict(X, verbose=0).flatten()
    return np.clip(preds, 0, None)  # sales can't be negative (same as notebook)


# ----------------------------------------------------------------------------
# Data prep (mirrors the notebook)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Preparing history...")
def prepare_history(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    for col in NUM_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["DATE"] = pd.to_datetime(df[["YEAR", "MONTH"]].assign(DAY=1))
    df = (
        df.groupby(GROUP_COLS, dropna=False, as_index=False)
        .agg({c: "sum" for c in NUM_COLS})
        .sort_values(["ITEM CODE", "DATE"])
        .reset_index(drop=True)
    )
    return df


def _lag(arr: np.ndarray, k: int) -> float:
    return float(arr[-k]) if len(arr) >= k else np.nan


def next_month_features(item_hist: pd.DataFrame) -> pd.DataFrame:
    """Build the feature row for the month AFTER the item's last record."""
    item_hist = item_hist.sort_values("DATE")
    sales = item_hist["RETAIL SALES"].to_numpy()
    transfers = item_hist["RETAIL TRANSFERS"].to_numpy()
    wh = item_hist["WAREHOUSE SALES"].to_numpy()
    last = item_hist.iloc[-1]
    target_date = last["DATE"] + pd.DateOffset(months=1)

    row = {
        "DATE": target_date,
        "YEAR": target_date.year,
        "MONTH": target_date.month,
        "MONTH_SIN": np.sin(2 * np.pi * target_date.month / 12.0),
        "MONTH_COS": np.cos(2 * np.pi * target_date.month / 12.0),
        "RETAIL_SALES_LAG_1": _lag(sales, 1),
        "RETAIL_SALES_LAG_2": _lag(sales, 2),
        "RETAIL_SALES_LAG_3": _lag(sales, 3),
        "RETAIL_SALES_LAG_12": _lag(sales, 12),
        "RETAIL_TRANSFERS_LAG_1": _lag(transfers, 1),
        "WAREHOUSE_SALES_LAG_1": _lag(wh, 1),
        "ROLLING_MEAN_3M": float(np.mean(sales[-3:])),
        "ROLLING_MEAN_6M": float(np.mean(sales[-6:])),
        "ITEM TYPE": last["ITEM TYPE"],
        "SUPPLIER": last["SUPPLIER"],
        "ITEM CODE": last["ITEM CODE"],
        "ITEM DESCRIPTION": last["ITEM DESCRIPTION"],
    }
    return pd.DataFrame([row])


# ----------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------
st.title("🛒 Retail Sales Prediction")
st.caption("Predict next month's retail sales per item using the trained neural network.")

try:
    model, preprocessor = load_artifacts()
except Exception as e:
    st.error(
        f"Could not load `{MODEL_PATH}` / `{PREPROCESSOR_PATH}`. Place both files in the "
        f"same folder as app.py.\n\n**Error:** {e}"
    )
    st.stop()

tab_hist, tab_manual = st.tabs(["📂 From sales history (recommended)", "✍️ Manual input"])

# ---------------------------- Tab 1: history upload --------------------------
with tab_hist:
    st.write(
        "Upload the same CSV you trained on. Lags and rolling averages are computed "
        "automatically, and the app forecasts the month after each item's latest record."
    )
    uploaded = st.file_uploader("Upload sales CSV", type="csv")

    if uploaded is not None:
        raw = pd.read_csv(uploaded)
        required = {"YEAR", "MONTH", "ITEM CODE", "ITEM DESCRIPTION", "ITEM TYPE",
                    "SUPPLIER", *NUM_COLS}
        missing = required - set(raw.columns)
        if missing:
            st.error(f"CSV is missing columns: {sorted(missing)}")
            st.stop()

        hist = prepare_history(raw)
        st.success(
            f"Loaded {len(hist):,} rows · {hist['ITEM CODE'].nunique():,} items · "
            f"{hist['DATE'].min():%b %Y} → {hist['DATE'].max():%b %Y}"
        )

        mode = st.radio("Forecast for", ["A single item", "All items"], horizontal=True)

        if mode == "A single item":
            labels = (
                hist.drop_duplicates("ITEM CODE")
                .assign(label=lambda d: d["ITEM CODE"].astype(str) + " — " + d["ITEM DESCRIPTION"].astype(str))
                .set_index("label")["ITEM CODE"]
            )
            choice = st.selectbox("Select item", labels.index.tolist())
            code = labels[choice]
            item_hist = hist[hist["ITEM CODE"] == code]

            feats = next_month_features(item_hist)
            pred = predict(model, preprocessor, feats)[0]
            target = feats.loc[0, "DATE"]

            c1, c2, c3 = st.columns(3)
            c1.metric(f"Predicted sales ({target:%b %Y})", f"{pred:,.2f}")
            c2.metric("Last month's sales", f"{feats.loc[0, 'RETAIL_SALES_LAG_1']:,.2f}")
            c3.metric("3-month average", f"{feats.loc[0, 'ROLLING_MEAN_3M']:,.2f}")

            chart = item_hist.set_index("DATE")[["RETAIL SALES"]].copy()
            chart.loc[target, "RETAIL SALES"] = pred
            st.subheader("Sales history + forecast")
            st.line_chart(chart)
            with st.expander("Features sent to the model"):
                st.dataframe(feats[FEATURES].T.rename(columns={0: "value"}))

        else:
            if st.button("Generate forecasts for all items", type="primary"):
                rows = [
                    next_month_features(g) for _, g in hist.groupby("ITEM CODE", sort=False)
                ]
                feats = pd.concat(rows, ignore_index=True)
                feats["PREDICTED RETAIL SALES"] = predict(model, preprocessor, feats)
                out = feats[["DATE", "ITEM CODE", "ITEM DESCRIPTION", "ITEM TYPE", "SUPPLIER",
                             "RETAIL_SALES_LAG_1", "PREDICTED RETAIL SALES"]].sort_values(
                    "PREDICTED RETAIL SALES", ascending=False
                )
                st.dataframe(out, use_container_width=True, height=450)
                st.download_button(
                    "⬇️ Download forecasts (CSV)",
                    out.to_csv(index=False).encode("utf-8"),
                    file_name="retail_sales_forecast.csv",
                    mime="text/csv",
                )

# ---------------------------- Tab 2: manual input ---------------------------
with tab_manual:
    st.write("Enter the feature values directly. Leave lags at 0 if unknown (e.g., new item).")

    type_options, supplier_options, code_options = get_dropdown_options(preprocessor)

    with st.form("manual_form"):
        c1, c2, c3 = st.columns(3)
        year = c1.number_input("Year", 2015, 2035, 2020, step=1)
        month = c2.selectbox("Month", list(range(1, 13)), index=0)
        item_type = c3.selectbox("Item type", type_options)

        c4, c5 = st.columns(2)
        supplier = c4.selectbox("Supplier", supplier_options)
        item_code = c5.selectbox("Item code", code_options)

        st.markdown("**Past sales**")
        c6, c7, c8, c9 = st.columns(4)
        lag1 = c6.number_input("Retail sales (t-1)", value=0.0)
        lag2 = c7.number_input("Retail sales (t-2)", value=0.0)
        lag3 = c8.number_input("Retail sales (t-3)", value=0.0)
        lag12 = c9.number_input("Retail sales (t-12)", value=0.0)

        c10, c11, c12, c13 = st.columns(4)
        transfers1 = c10.number_input("Retail transfers (t-1)", value=0.0)
        wh1 = c11.number_input("Warehouse sales (t-1)", value=0.0)
        roll3 = c12.number_input("Rolling mean 3M", value=0.0)
        roll6 = c13.number_input("Rolling mean 6M", value=0.0)

        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        row = pd.DataFrame([{
            "YEAR": year,
            "MONTH_SIN": np.sin(2 * np.pi * month / 12.0),
            "MONTH_COS": np.cos(2 * np.pi * month / 12.0),
            "RETAIL_SALES_LAG_1": lag1,
            "RETAIL_SALES_LAG_2": lag2,
            "RETAIL_SALES_LAG_3": lag3,
            "RETAIL_SALES_LAG_12": lag12,
            "RETAIL_TRANSFERS_LAG_1": transfers1,
            "WAREHOUSE_SALES_LAG_1": wh1,
            "ROLLING_MEAN_3M": roll3,
            "ROLLING_MEAN_6M": roll6,
            "ITEM TYPE": item_type,
            "SUPPLIER": supplier,
            "ITEM CODE": item_code,
        }])
        pred = predict(model, preprocessor, row)[0]
        st.metric("Predicted retail sales", f"{pred:,.2f}")