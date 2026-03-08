import streamlit as st
import pandas as pd
import plotly.express as px
from PIL import Image
import os

# ==========================================
# 1. KONFIGURASI HALAMAN & TEMA
# ==========================================
st.set_page_config(
    page_title="Depok UHI Spatial Intelligence",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Injeksi CSS Kustom untuk Tampilan Dashboard Pemerintahan/Profesional
st.markdown("""
    <style>
    .main {background-color: #f4f6f9;}
    h1, h2, h3 {color: #1e3d59; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;}
    .stMetric {background-color: #ffffff; padding: 20px; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.05); border-left: 5px solid #1e3d59;}
    div[data-testid="stSidebar"] {background-color: #ffffff; border-right: 1px solid #e0e0e0;}
    </style>
""", unsafe_allow_html=True)

# ==========================================
# 2. SISTEM PEMUATAN DATA (ZERO-LATENCY CACHING)
# ==========================================
@st.cache_data
def load_data():
    try:
        uhi = pd.read_csv('Streamlit_UHI_Stats.csv')
        area = pd.read_csv('Streamlit_Area_Stats.csv')
        imp = pd.read_csv('Streamlit_Feature_Importance.csv')
        return uhi, area, imp
    except Exception as e:
        st.error(f"⚠️ Sistem gagal memuat dataset: {e}. Pastikan file CSV tersedia di direktori aktif.")
        st.stop()

df_uhi, df_area, df_imp = load_data()

# Palet Warna Global (Konsisten dengan Jurnal)
color_map = {'Built-Up': '#e74c3c', 'Vegetation': '#2ecc71', 'Water': '#3498db'}

# ==========================================
# 3. KENDALI NAVIGASI (SIDEBAR)
# ==========================================
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/b/b3/Lambang_Kota_Depok.png/200px-Lambang_Kota_Depok.png", width=80)
    st.title("Spatial DSS Panel")
    st.markdown("---")
    menu = st.radio(
        "Modul Analisis Interaktif:",
        ("📊 Ringkasan Eksekutif", "🗺️ Peta Distribusi Spasial", "🔥 Termodinamika (UHI)", "🌳 Proporsi Lahan", "🤖 Penjelas Algoritma (XAI)")
    )
    st.markdown("---")
    st.caption("**Mesin Inferensi:** Gradient Tree Boosting (GTB)\n**Akurasi Tervalidasi:** 93.0%\n**Resolusi Optik:** 10m (Sentinel-2)\n**Resolusi Termal:** 100m (Landsat 8/9)")
    st.caption("© 2026 | Riset Sistem Informasi")

# ==========================================
# 4. ROUTING & RENDER KONTEN
# ==========================================

# --- HALAMAN 1: RINGKASAN EKSEKUTIF ---
if menu == "📊 Ringkasan Eksekutif":
    st.title("Sistem Pendukung Keputusan Tata Ruang Kota Depok")
    st.markdown("Platform intelijen geospasial berbasis *Machine Learning* untuk pemantauan krisis mikroklimat.")
    
    # Ekstraksi Dinamis dari Data
    suhu_b = df_uhi[df_uhi['Class'] == 'Built-Up']['Temperature (°C)'].values[0]
    suhu_v = df_uhi[df_uhi['Class'] == 'Vegetation']['Temperature (°C)'].values[0]
    luas_b = df_area[df_area['Class'] == 'Built-Up']['Area (Ha)'].values[0]
    total_luas = df_area['Area (Ha)'].sum()
    
    col1, col2, col3 = st.columns(3)
    col1.metric("🔥 Suhu Lahan Terbangun (LST)", f"{suhu_b:.1f} °C", f"+{(suhu_b - suhu_v):.1f} °C vs Ruang Hijau", delta_color="inverse")
    col2.metric("🏢 Dominasi Material Kedap Air", f"{(luas_b / total_luas * 100):.1f} %", f"{luas_b:,.0f} Hektare")
    col3.metric("🎯 Performa Model AI", "93.0 %", "Gradient Tree Boosting")

    st.markdown("<br>", unsafe_allow_html=True)
    st.info("🚨 **REKOMENDASI INTERVENSI:** Data satelit membuktikan divergensi termal yang ekstrem. Ekspansi wilayah beton menyerap radiasi laten, memicu anomali LST di atas batas toleransi ekologis. Diperlukan moratorium pembangunan di zona jenuh panas dan rekayasa infrastruktur hijau yang agresif.")

# --- HALAMAN 2: PETA DISTRIBUSI SPASIAL ---
elif menu == "🗺️ Peta Distribusi Spasial":
    st.title("Pemetaan Geospasial Resolusi Tinggi")
    st.markdown("Visualisasi spasial hasil prediksi algoritma GTB yang terkalibrasi dengan fusi sensor.")
    
    if os.path.exists('7_Spatial_Maps_EN.png'):
        img = Image.open('7_Spatial_Maps_EN.png')
        st.image(img, use_column_width=True, caption="Kiri: Citra Satelit Asli. Tengah: Hasil Klasifikasi (Merah=Beton, Hijau=Vegetasi). Kanan: Peta Suhu UHI (Merah=Panas).")
    else:
        st.warning("Peta spasial (`7_Spatial_Maps_EN.png`) belum dimasukkan ke dalam direktori. Silakan unduh dari Google Colab dan letakkan di folder yang sama.")

# --- HALAMAN 3: TERMODINAMIKA (UHI) ---
elif menu == "🔥 Termodinamika (UHI)":
    st.title("Analisis Profil Urban Heat Island (UHI)")
    st.markdown("Bukti empiris retensi panas pada kelas material yang berbeda.")
    
    fig_uhi = px.bar(df_uhi, x='Class', y='Temperature (°C)', color='Class', 
                     color_discrete_map=color_map, text='Temperature (°C)')
    fig_uhi.update_traces(texttemplate='<b>%{text:.2f}°C</b>', textposition='outside')
    fig_uhi.update_layout(yaxis_range=[20, 50], showlegend=False, plot_bgcolor='rgba(0,0,0,0)')
    
    st.plotly_chart(fig_uhi, use_container_width=True)

# --- HALAMAN 4: PROPORSI LAHAN ---
elif menu == "🌳 Proporsi Lahan":
    st.title("Dinamika Tutupan Lahan (LULC)")
    st.markdown("Kuantifikasi area hasil segmentasi matriks satelit (Skala: Hektare).")
    
    fig_area = px.pie(df_area, values='Area (Ha)', names='Class', hole=0.45,
                      color='Class', color_discrete_map=color_map)
    fig_area.update_traces(textposition='inside', textinfo='percent+label')
    fig_area.update_layout(annotations=[dict(text='Depok', x=0.5, y=0.5, font_size=20, showarrow=False)])
    
    st.plotly_chart(fig_area, use_container_width=True)

# --- HALAMAN 5: XAI ---
elif menu == "🤖 Penjelas Algoritma (XAI)":
    st.title("Explainable AI (Mengungkap Otak Model)")
    st.markdown("Transparansi metodologi: Variabel satelit mana yang paling krusial dalam membentuk keputusan model?")
    
    fig_imp = px.bar(df_imp.sort_values('Importance', ascending=True), 
                     x='Importance', y='Feature', orientation='h',
                     color='Importance', color_continuous_scale='Reds')
    fig_imp.update_layout(plot_bgcolor='rgba(0,0,0,0)')
    
    st.plotly_chart(fig_imp, use_container_width=True)