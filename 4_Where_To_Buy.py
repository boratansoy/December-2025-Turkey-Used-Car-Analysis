import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_PATH = os.path.join(BASE_DIR, "turkey_used_cars.csv")

@st.cache_data(show_spinner=True)
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=["brand", "model", "year", "km", "price", "city"])
    df = df[(df["price"] > 0) & (df["km"] >= 0)]
    df = df[(df["year"] >= 1980) & (df["year"] <= 2026)]

    for c in ["brand", "model", "variant", "color", "city"]:
        if c in df.columns:
            df[c] = df[c].astype("category")

    df["year"] = df["year"].astype(int)
    df["km"] = df["km"].astype(int)
    df["price"] = df["price"].astype(float)
    return df

df = load_data(DATA_PATH)

st.title("Araba hangi ilden alınır?")
st.caption(
    "Amaç: Seçtiğin araç için şehirleri sadece ham medyanla değil, yıl/km etkisini arındırarak (normalize) da karşılaştırmak."
)

# ---------------- Sidebar filters ----------------
with st.sidebar:
    st.header("Filters")

    brand_list = sorted(df["brand"].astype(str).unique().tolist())
    brand = st.selectbox("Brand", brand_list)
    df_b = df[df["brand"].astype(str) == brand]
    if df_b.empty:
        st.warning("Bu marka için veri yok.")
        st.stop()

    model_list = sorted(df_b["model"].astype(str).unique().tolist())
    model = st.selectbox("Model", model_list)
    df_bm = df_b[df_b["model"].astype(str) == model]
    if df_bm.empty:
        st.warning("Bu marka-model için veri yok.")
        st.stop()

    # Opsiyonel variant filtresi
    variant_list = sorted(df_bm["variant"].astype(str).unique().tolist()) if "variant" in df_bm.columns else []
    selected_variants = st.multiselect("Variant (optional)", variant_list, default=[])

    year_min, year_max = int(df_bm["year"].min()), int(df_bm["year"].max())
    year_range = st.slider("Year range", year_min, year_max, (year_min, year_max))

    km_min, km_max = int(df_bm["km"].min()), int(df_bm["km"].max())
    km_range = st.slider("KM range", km_min, km_max, (km_min, km_max))

    min_listings = st.slider("Min listings per city (for ranking)", 10, 300, 50, step=10)
    trim_outliers = st.checkbox("Trim extreme prices (1st-99th percentile)", value=True)

# ---------------- Apply filters ----------------
f = df_bm.copy()

if selected_variants:
    f = f[f["variant"].astype(str).isin(selected_variants)]

f = f[(f["year"] >= year_range[0]) & (f["year"] <= year_range[1])]
f = f[(f["km"] >= km_range[0]) & (f["km"] <= km_range[1])]

if f.empty:
    st.warning("Bu filtrelerle veri kalmadı.")
    st.stop()

if trim_outliers and len(f) >= 100:
    p1, p99 = np.percentile(f["price"], [1, 99])
    f = f[(f["price"] >= p1) & (f["price"] <= p99)]
    if f.empty:
        st.warning("Outlier trim sonrası veri kalmadı. Trim'i kapat veya filtreyi genişlet.")
        st.stop()

# ---------------- City-level raw summary ----------------
city_raw = (
    f.groupby("city", as_index=False)
     .agg(listings=("price", "size"),
          median_price=("price", "median"),
          mean_price=("price", "mean"))
)

# Keep cities with enough volume
city_raw = city_raw[city_raw["listings"] >= min_listings].copy()
if city_raw.empty:
    st.warning("Bu eşiklerle (min listings) şehir kalmadı. Eşiği düşür.")
    st.stop()

# ---------------- Normalization model ----------------
# Model: log(price) ~ year + log1p(km) + city (one-hot)
# We use Ridge to stabilize coefficients under collinearity/sparse cities.

model_df = f[f["city"].isin(city_raw["city"])].copy()
model_df["log_price"] = np.log(model_df["price"])
model_df["log_km"] = np.log1p(model_df["km"])

X = model_df[["year", "log_km", "city"]]
y = model_df["log_price"]

preprocess = ColumnTransformer(
    transformers=[
        ("num", "passthrough", ["year", "log_km"]),
        ("city", OneHotEncoder(handle_unknown="ignore"), ["city"]),
    ],
    remainder="drop"
)

pipe = Pipeline(steps=[
    ("prep", preprocess),
    ("ridge", Ridge(alpha=1.0))
])

pipe.fit(X, y)

# Extract city coefficients to estimate city effect (relative exp-scale)
ohe = pipe.named_steps["prep"].named_transformers_["city"]
city_names = ohe.get_feature_names_out(["city"]).tolist()
coefs = pipe.named_steps["ridge"].coef_

# coef order: [year, log_km, city_onehots...]
city_coefs = coefs[2:]
city_effect = pd.DataFrame({
    "city": [n.replace("city_", "") for n in city_names],
    "city_log_effect": city_coefs
})

# Merge with raw stats
out = city_raw.merge(city_effect, on="city", how="left")

# Convert log effect to % relative to baseline (approx):
# exp(effect) - 1 gives multiplicative factor
out["normalized_factor"] = np.exp(out["city_log_effect"])  # <1 cheaper, >1 more expensive
out["normalized_delta_pct"] = (out["normalized_factor"] - 1.0) * 100.0

# Rank: lowest normalized_factor is "better place to buy" controlling year/km
out = out.sort_values("normalized_factor", ascending=True)

# ---------------- Display ----------------
st.subheader("Özet")
c1, c2, c3 = st.columns(3)
c1.metric("Filtered listings", f"{len(f):,}".replace(",", "."))
c2.metric("Cities in ranking", f"{len(out):,}".replace(",", "."))
c3.metric("Min listings threshold", str(min_listings))

st.write(
    "Aşağıdaki sıralama iki şeyi birlikte verir:\n"
    "- **Ham fiyat seviyesi** (median)\n"
    "- **Normalize şehir etkisi**: Yıl ve km etkisi arındırılmış “şehir pahalı/ucuz” sinyali (selection bias’ı azaltır)."
)

# Top recommendations
top_k = 10
st.markdown(f"### En avantajlı ilk {top_k} il (normalize edilmiş)")
show = out.head(top_k).copy()
show["median_price"] = show["median_price"].round(0).astype(int)
show["mean_price"] = show["mean_price"].round(0).astype(int)
show["normalized_delta_pct"] = show["normalized_delta_pct"].round(1)
show = show[["city", "listings", "median_price", "mean_price", "normalized_delta_pct"]]
show = show.rename(columns={
    "city": "City",
    "listings": "Listings",
    "median_price": "Median price (TL)",
    "mean_price": "Mean price (TL)",
    "normalized_delta_pct": "Normalized city premium (%)"
})
st.dataframe(show, use_container_width=True)

# Bar chart: normalized premium
fig = px.bar(
    out.head(top_k).sort_values("normalized_delta_pct", ascending=True),
    x="normalized_delta_pct",
    y="city",
    orientation="h",
    title="Normalized city premium (%) (controlling for year & km) — lower is cheaper",
    labels={"normalized_delta_pct": "Premium (%)", "city": "City"},
    hover_data=["listings", "median_price"]
)
st.plotly_chart(fig, use_container_width=True)

with st.expander("Tüm şehirleri göster (normalize + ham istatistik)"):
    full = out.copy()
    full["median_price"] = full["median_price"].round(0).astype(int)
    full["mean_price"] = full["mean_price"].round(0).astype(int)
    full["normalized_delta_pct"] = full["normalized_delta_pct"].round(2)
    st.dataframe(
        full.sort_values("normalized_factor", ascending=True)[
            ["city", "listings", "median_price", "mean_price", "normalized_delta_pct"]
        ],
        use_container_width=True
    )

st.info(
    "Yorum: 'Normalized city premium' negatifse, aynı yıl/km düzeyinde o şehirde ilanlar sistematik olarak daha ucuz görünüyor.\n"
    "Pratikte nakliye/ekspertiz ve il içi arz kompozisyonu kararınızı etkileyebilir."
)
