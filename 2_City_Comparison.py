import os
import pandas as pd
import plotly.express as px
import streamlit as st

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

st.title("City Comparison")
st.caption("Seçili marka/model için şehir bazında fiyat seviyelerini kıyaslayın.")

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

    f = df_b[df_b["model"].astype(str) == model]
    if f.empty:
        st.warning("Bu marka-model kombinasyonu için veri yok.")
        st.stop()

    year_min, year_max = int(f["year"].min()), int(f["year"].max())
    year_range = st.slider("Year range", year_min, year_max, (year_min, year_max))

    top_n = st.slider("Top N cities (by listing count)", 5, 30, 15)

f = f[(f["year"] >= year_range[0]) & (f["year"] <= year_range[1])]
if f.empty:
    st.warning("Bu filtrelerle veri kalmadı.")
    st.stop()

city_summary = (
    f.groupby("city")
     .agg(listings=("price", "size"), median_price=("price", "median"), mean_price=("price", "mean"))
     .reset_index()
     .sort_values("listings", ascending=False)
     .head(top_n)
)

fig = px.bar(
    city_summary.sort_values("median_price", ascending=False),
    x="median_price",
    y="city",
    orientation="h",
    title=f"{brand.upper()} {model.upper()} — Top cities by median price",
    labels={"median_price": "Median price (TL)", "city": "City"},
    hover_data=["listings", "mean_price"],
)
st.plotly_chart(fig, use_container_width=True)

st.subheader("City summary table")
city_summary["median_price"] = city_summary["median_price"].round(0).astype(int)
city_summary["mean_price"] = city_summary["mean_price"].round(0).astype(int)
st.dataframe(city_summary, use_container_width=True)
