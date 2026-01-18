import os
import pandas as pd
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

st.title("Data Explorer")
st.caption("Kolonlar: brand, model, variant, year, km, color, price, city")

with st.sidebar:
    st.header("Quick filters")

    brand_list = sorted(df["brand"].astype(str).unique().tolist())
    brands = st.multiselect("Brand", brand_list, default=[])

    year_min, year_max = int(df["year"].min()), int(df["year"].max())
    years = st.slider("Year", year_min, year_max, (year_min, year_max))

    price_max = int(df["price"].quantile(0.99))
    price_range = st.slider("Price (TL) (up to 99th pct)", 0, price_max, (0, price_max))

f = df.copy()
if brands:
    f = f[f["brand"].astype(str).isin(brands)]
f = f[(f["year"] >= years[0]) & (f["year"] <= years[1])]
f = f[(f["price"] >= price_range[0]) & (f["price"] <= price_range[1])]

st.write("Rows:", f"{len(f):,}".replace(",", "."))
st.dataframe(f.head(2000), use_container_width=True)

with st.expander("Describe (numeric)"):
    st.write(f[["year", "km", "price"]].describe())
