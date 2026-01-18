import os
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# ---- PATH (relative, portable) ----
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(BASE_DIR, "turkey_used_cars.csv")

# ---- LOAD ----
@st.cache_data(show_spinner=True)
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Basic sanity
    df = df.dropna(subset=["brand", "model", "variant", "year", "km", "price", "city"])
    df = df[(df["price"] > 0) & (df["km"] >= 0)]
    df = df[(df["year"] >= 1980) & (df["year"] <= 2026)]

    # Convert to categories for memory efficiency (UI uses unique observed values anyway)
    for c in ["brand", "model", "variant", "color", "city"]:
        if c in df.columns:
            df[c] = df[c].astype("category")

    # Ensure numeric types
    df["year"] = df["year"].astype(int)
    df["km"] = df["km"].astype(int)
    df["price"] = df["price"].astype(float)

    return df

df = load_data(DATA_PATH)

st.title("Brand & Model Analysis")
st.caption("Marka + model seçip yıl bazında fiyatların değişimini görselleştirin.")

# ---- SIDEBAR FILTERS (observed values only) ----
with st.sidebar:
    st.header("Filters")

    brand_list = sorted(df["brand"].astype(str).unique().tolist())
    brand = st.selectbox("Brand", brand_list)

    df_b = df[df["brand"].astype(str) == brand]
    if df_b.empty:
        st.warning("Bu marka için veri bulunamadı.")
        st.stop()

    model_list = sorted(df_b["model"].astype(str).unique().tolist())
    model = st.selectbox("Model", model_list)

    df_bm = df_b[df_b["model"].astype(str) == model]
    if df_bm.empty:
        st.warning("Bu marka-model kombinasyonu için veri yok. Başka seçim yapın.")
        st.stop()

    variant_list = sorted(df_bm["variant"].astype(str).unique().tolist())
    selected_variants = st.multiselect("Variant (optional)", variant_list, default=[])

    years = df_bm["year"].dropna().astype(int)
    year_min, year_max = int(years.min()), int(years.max())
    year_range = st.slider("Year range", year_min, year_max, (year_min, year_max))

    kms = df_bm["km"].dropna().astype(int)
    km_min, km_max = int(kms.min()), int(kms.max())
    km_range = st.slider("KM range", km_min, km_max, (km_min, km_max))

    city_list = sorted(df_bm["city"].astype(str).unique().tolist())
    selected_cities = st.multiselect("City (optional)", city_list, default=[])

    agg_metric = st.radio("Trend metric", ["Median", "Mean"], horizontal=True)
    show_outlier_trim = st.checkbox("Trim extreme prices (1st-99th percentile)", value=True)

# ---- APPLY FILTERS ----
f = df_bm.copy()

if selected_variants:
    f = f[f["variant"].astype(str).isin(selected_variants)]

f = f[(f["year"] >= year_range[0]) & (f["year"] <= year_range[1])]
f = f[(f["km"] >= km_range[0]) & (f["km"] <= km_range[1])]

if selected_cities:
    f = f[f["city"].astype(str).isin(selected_cities)]

if f.empty:
    st.warning("Bu filtrelerle veri kalmadı. Filtreleri genişletin.")
    st.stop()

# ---- Optional outlier trim for visuals ----
if show_outlier_trim and len(f) >= 50:
    p1, p99 = np.percentile(f["price"], [1, 99])
    f = f[(f["price"] >= p1) & (f["price"] <= p99)]
    if f.empty:
        st.warning("Outlier trim sonrası veri kalmadı. Trim'i kapatın veya filtreyi genişletin.")
        st.stop()

# ---- KPIs ----
c1, c2, c3, c4 = st.columns(4)
c1.metric("Listings", f"{len(f):,}".replace(",", "."))
c2.metric("Min Price", f"{int(f['price'].min()):,} TL".replace(",", "."))
c3.metric("Median Price", f"{int(f['price'].median()):,} TL".replace(",", "."))
c4.metric("Max Price", f"{int(f['price'].max()):,} TL".replace(",", "."))

st.divider()

# ---- YEARLY TREND ----
if agg_metric == "Median":
    trend = f.groupby("year", as_index=False)["price"].median().rename(columns={"price": "price_stat"})
    y_label = "Median price (TL)"
else:
    trend = f.groupby("year", as_index=False)["price"].mean().rename(columns={"price": "price_stat"})
    y_label = "Mean price (TL)"

fig_trend = px.line(
    trend,
    x="year",
    y="price_stat",
    markers=True,
    title=f"{brand.upper()} {model.upper()} — Year vs {agg_metric} Price",
    labels={"year": "Model year", "price_stat": y_label},
)
st.plotly_chart(fig_trend, use_container_width=True)

# ---- DISTRIBUTION BY YEAR ----
st.subheader("Price distribution by year")
fig_box = px.box(
    f,
    x="year",
    y="price",
    points="outliers",
    title="Boxplot: Price by year",
    labels={"year": "Model year", "price": "Price (TL)"},
)
st.plotly_chart(fig_box, use_container_width=True)

# ---- PRICE vs KM ----
st.subheader("Price vs KM")
sample_n = min(len(f), 20000)
f_plot = f.sample(sample_n, random_state=42) if len(f) > sample_n else f

fig_scatter = px.scatter(
    f_plot,
    x="km",
    y="price",
    color="year",
    hover_data=["city", "variant", "color"] if "color" in f.columns else ["city", "variant"],
    title="Scatter: Price vs KM (colored by year)",
    labels={"km": "KM", "price": "Price (TL)", "year": "Year"},
)
st.plotly_chart(fig_scatter, use_container_width=True)

with st.expander("Show aggregated table (yearly)"):
    out = trend.copy()
    out["price_stat"] = out["price_stat"].round(0).astype(int)
    st.dataframe(out, use_container_width=True)
