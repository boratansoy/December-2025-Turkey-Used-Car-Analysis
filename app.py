import streamlit as st

st.set_page_config(
    page_title="Turkey Used Cars (Dec 2025) - Analytics",
    page_icon="🚗",
    layout="wide",
)

st.title("Turkey Used Cars (Dec 2025) - Price Analytics")
st.write(
    """
Bu uygulama, Aralık 2025 Türkiye ikinci el ilan verisi üzerinden
marka/model/yıl/kilometre kırılımlarında fiyat görselleştirmeleri sunar.

Sol menüden sayfaları kullanabilirsiniz:
- Brand & Model Analysis: Yıl bazında fiyat değişimi (median/mean), boxplot, scatter
- City Comparison: Şehir bazlı özetler ve karşılaştırmalar
- Data Explorer: Filtrelenmiş veri tablosu ve temel istatistikler
"""
)

st.info("İpucu: Büyük veri olduğu için filtreleri önce daraltıp sonra grafiklere bakmanız daha hızlı çalışır.")
