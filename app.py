# ============================================================
# 🚗 USED CAR PRICE PREDICTION (KNN) — FINAL DEPLOY SAFE (with fast SHAP)
# ============================================================

import os
import streamlit as st
import pandas as pd
import numpy as np
import re
import time

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# Optional shap import (we'll handle if missing)
try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    SHAP_AVAILABLE = False

# ============================================================
# PAGE CONFIG + UI STYLING
# ============================================================
st.set_page_config(page_title="🚗 Used Car Price Predictor", layout="wide")

st.markdown("""
<style>
.title { text-align:center; font-size:44px; font-weight:900; color:#2B70F8; margin-bottom:4px; }
.card { background:#ffffff; padding:22px; border-radius:14px; box-shadow:0 6px 18px rgba(0,0,0,0.08); margin-top:16px; }
.predict-btn button { background:#2B70F8 !important; color:white !important; border-radius:10px !important; padding:10px 22px !important; font-size:18px !important; }
.result { font-size:28px; text-align:center; color:#0f7b0f; font-weight:800; }
.small { font-size:13px; color:#6b7280; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="title">🚗 Used Car Price Prediction (KNN)</div>', unsafe_allow_html=True)
st.markdown('<div class="small" style="text-align:center;">Auto preprocessing • Fast KNN • Approx SHAP explainability</div>', unsafe_allow_html=True)

# ============================================================
# SAFE CSV LOADING
# ============================================================
def load_csv_safely():
    POSSIBLE_PATHS = [
        "used_cars.csv",
        "./used_cars.csv",
        "src/used_cars.csv",
        "/home/user/app/used_cars.csv",
        "/home/user/app/src/used_cars.csv",
    ]
    for p in POSSIBLE_PATHS:
        if os.path.exists(p):
            return pd.read_csv(p)

    st.error("❌ used_cars.csv NOT FOUND — upload it in root or /src/")
    st.stop()

# ============================================================
# CLEAN NUMERIC-LIKE COLUMNS
# ============================================================
def try_clean_numeric_like(series, min_ratio=0.9):
    s = series.astype(str).fillna("")
    cleaned = s.str.replace(r'[^0-9.\-]', '', regex=True)
    conv = pd.to_numeric(cleaned.replace('', np.nan), errors='coerce')
    valid_ratio = conv.notna().sum() / max(1, len(conv))
    return conv if valid_ratio >= min_ratio else series

# ============================================================
# LOAD + CLEAN DATASET
# ============================================================
@st.cache_data
def load_and_prepare():
    df_raw = load_csv_safely()
    df_ui = df_raw.copy()

    if "price" not in df_raw.columns:
        st.error("❌ Dataset must contain a 'price' column.")
        st.stop()

    df_raw["price"] = (
        df_raw["price"].astype(str)
        .str.replace(r'[^0-9.\-]', '', regex=True)
        .replace('', np.nan)
    )
    df_raw["price"] = pd.to_numeric(df_raw["price"], errors="coerce")

    for col in df_raw.columns:
        if df_raw[col].dtype == object and col != "price":
            df_raw[col] = try_clean_numeric_like(df_raw[col])

    df_raw = df_raw.dropna(subset=["price"]).reset_index(drop=True)
    return df_raw, df_ui

df, df_ui = load_and_prepare()

# ============================================================
# DETECT COLUMN TYPES (no UI prints)
# ============================================================
all_cols = df.drop(columns=["price"]).columns.tolist()
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
numeric_cols = [c for c in numeric_cols if c != "price"]
categorical_cols = [c for c in all_cols if c not in numeric_cols]

# ============================================================
# PREPROCESSING PIPELINES (OPTIMIZED OHE)
# ============================================================
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="__missing__")),
    ("ohe", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
        min_frequency=0.02   # reduces dimensional explosion and speeds up KNN
    ))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", num_pipeline, numeric_cols),
        ("cat", cat_pipeline, categorical_cols)
    ],
    remainder="drop"
)

# ============================================================
# FAST TRAINING (NO GRIDSEARCH) — K chosen by sqrt(n)
# ============================================================
X = df.drop(columns=["price"])
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42
)

optimal_k = int(np.sqrt(len(X_train)))
optimal_k = max(3, min(optimal_k, 25))

pipe = Pipeline([
    ("pre", preprocessor),
    ("knn", KNeighborsRegressor(
        n_neighbors=optimal_k,
        weights="distance",
        p=2,
        algorithm="auto"
    ))
])

with st.spinner(f"Training optimized fast KNN model (k={optimal_k})..."):
    pipe.fit(X_train, y_train)

model = pipe
best_params = {"n_neighbors": optimal_k, "weights": "distance", "p": 2}

# (no R2 printed as requested)

# ============================================================
# INPUT FORM UI (unchanged layout)
# ============================================================
st.markdown('<div class="card">', unsafe_allow_html=True)
st.write("### 📝 Enter Car Details")

cols = st.columns(3)
user_data = {}

def unique(col):
    if col in df_ui.columns:
        vals = df_ui[col].dropna().unique().tolist()
        return vals[:200]
    return []

for i, col in enumerate(X.columns):
    container = cols[i % 3]
    with container:
        if col in numeric_cols:
            default = float(df[col].median()) if df[col].notna().any() else 0
            # use a sensible step for floats vs ints
            if pd.api.types.is_float_dtype(df[col].dtype):
                user_data[col] = st.number_input(col, value=default, format="%.3f")
            else:
                user_data[col] = st.number_input(col, value=int(default))
        else:
            opts = unique(col)
            user_data[col] = st.selectbox(col, opts) if opts else st.text_input(col, "")

st.markdown('</div>', unsafe_allow_html=True)

# ============================================================
# PREDICTION + FAST SHAP (approx) — user flow
# ============================================================
prediction_placeholder = st.empty()
explain_placeholder = st.empty()

if st.button("🔍 Predict Price"):
    input_df = pd.DataFrame([user_data])
    for col in numeric_cols:
        input_df[col] = pd.to_numeric(input_df[col], errors="coerce")

    start = time.time()
    pred = model.predict(input_df)[0]
    end = time.time()
    prediction_placeholder.markdown(
        f'<div class="card"><div class="result">💰 Estimated Price: **${pred:,.2f}**</div>'
        f'<div style="text-align:center; font-size:13px; color:#6b7280; margin-top:8px;">'
        f'Prediction time: {end - start:.2f}s</div></div>',
        unsafe_allow_html=True
    )

    # Explain button (fast approximate SHAP)
    if not SHAP_AVAILABLE:
        explain_placeholder.info("SHAP not installed. To enable explanations add 'shap' to requirements.txt and restart the Space.")
    else:
        if st.button("🧭 Explain Prediction (fast SHAP)"):
            with st.spinner("Computing fast SHAP explanation..."):
                # Use a small k-means background for Kernel SHAP (fast approx)
                try:
                    # prepare background using a sample of the training set (raw)
                    background = shap.kmeans(X_train, 10)
                    # KernelExplainer expects a function that accepts raw (dataframe-like) numpy arrays
                    predict_fn = lambda x: model.predict(pd.DataFrame(x, columns=X.columns))
                    explainer = shap.KernelExplainer(predict_fn, background.data)
                    # fast approximate: nsamples small
                    shap_values = explainer.shap_values(input_df, nsamples=50)
                    # shap_values shape: (1, n_features) for regression
                    vals = np.array(shap_values).reshape(-1)
                    feat_imp = pd.Series(vals, index=X.columns)
                    # show top 10 absolute contributors
                    top = feat_imp.abs().sort_values(ascending=False).head(10).index.tolist()
                    top_vals = feat_imp[top]

                    # display bar chart (horizontal)
                    st.markdown("<div class='card'><h3 style='text-align:center'>Top feature contributions (approx)</h3></div>", unsafe_allow_html=True)
                    # create dataframe for plotting
                    bar_df = top_vals.sort_values()
                    st.bar_chart(bar_df)
                    # Also show table of contributions (signed)
                    contrib_df = pd.DataFrame({
                        "feature": top,
                        "shap_value": feat_imp[top].values
                    }).set_index("feature")
                    st.table(contrib_df)
                except Exception as e:
                    st.error("SHAP explanation failed: " + str(e))

# ============================================================
# Footer tips
# ============================================================
st.markdown("""
<div style="margin-top:12px; font-size:13px; color:#6b7280;">
- Fast SHAP uses an approximate Kernel SHAP with a small k-means background (10 clusters) and low sample count (nsamples=50) for speed.  
- If you want more accurate SHAP, add `shap` to requirements and increase nsamples / background size, but it will be slower.
</div>
""", unsafe_allow_html=True)
