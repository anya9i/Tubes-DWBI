import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

# Konfigurasi Halaman
st.set_page_config(
    page_title="Executive BI Dashboard — DW Retail Olist",
    page_icon="📊",
    layout="wide"
)

# ---------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------
@st.cache_data
def load_data():
    # Otomatis membaca pemisah koma (,) atau titik koma (;)
    try:
        df_trx = pd.read_csv("dw_retail_olist.csv", sep=None, engine="python")
    except FileNotFoundError:
        df_trx = pd.read_csv("f.csv", sep=None, engine="python")

    df_trx.columns = df_trx.columns.str.strip().str.replace('"', '')
    df_trx["tanggal"] = pd.to_datetime(df_trx["tanggal"], errors="coerce")
    df_trx["is_on_time"] = pd.to_numeric(df_trx["is_on_time"], errors="coerce").fillna(1)
    df_trx["skor_ulasan"] = pd.to_numeric(df_trx["skor_ulasan"], errors="coerce")
    df_trx["total_pembayaran"] = pd.to_numeric(df_trx["total_pembayaran"], errors="coerce").fillna(0)

    df_churn = pd.read_csv("hasil_prediksi_churn.csv", sep=None, engine="python")
    df_churn.columns = df_churn.columns.str.strip().str.replace('"', '')
    df_churn["probabilitas_churn"] = pd.to_numeric(df_churn["probabilitas_churn"], errors="coerce").fillna(0)

    return df_trx, df_churn

df_trx, df_churn = load_data()

# ---------------------------------------------------------
# 2. SIDEBAR FILTER INTERAKTIF
# ---------------------------------------------------------
st.sidebar.header("Filter Dashboard")

tahun_list = sorted(df_trx["tahun"].dropna().unique().tolist()) if "tahun" in df_trx.columns else []
selected_tahun = st.sidebar.multiselect("Pilih Tahun", tahun_list, default=tahun_list)

state_list = sorted(df_trx["state"].dropna().unique().tolist()) if "state" in df_trx.columns else []
selected_state = st.sidebar.multiselect("Pilih State (Wilayah)", state_list, default=state_list)

wilayah_list = sorted(df_trx["klasifikasi_wilayah"].dropna().unique().tolist()) if "klasifikasi_wilayah" in df_trx.columns else []
selected_wilayah = st.sidebar.multiselect("Klasifikasi Wilayah", wilayah_list, default=wilayah_list)

# Terapkan filter pada data transaksi
df_f = df_trx.copy()
if selected_tahun and "tahun" in df_f.columns:
    df_f = df_f[df_f["tahun"].isin(selected_tahun)]
if selected_state and "state" in df_f.columns:
    df_f = df_f[df_f["state"].isin(selected_state)]
if selected_wilayah and "klasifikasi_wilayah" in df_f.columns:
    df_f = df_f[df_f["klasifikasi_wilayah"].isin(selected_wilayah)]

# Filter state pada data churn jika kolom 'state' tersedia
df_cf = df_churn.copy()
if selected_state and "state" in df_cf.columns:
    df_cf = df_cf[df_cf["state"].isin(selected_state)]

st.sidebar.markdown("---")
st.sidebar.subheader("Target (Threshold) KPI")
st.sidebar.caption("Sesuaikan angka target jika kelompokmu punya ambang berbeda:")
target_revenue = st.sidebar.number_input("Target Pendapatan", value=150000.0, step=10000.0)
target_ontime = st.sidebar.slider("Target Ketepatan Kirim (%)", 50, 100, 90)
target_review = st.sidebar.slider("Target Skor Ulasan", 1.0, 5.0, 4.2, 0.1)
target_orders = st.sidebar.number_input("Target Pesanan Unik", value=900, step=50)
target_churn_risk = st.sidebar.slider("Batas Maks Risiko Churn (%)", 10, 80, 30)

# ---------------------------------------------------------
# 3. HEADER DASHBOARD
# ---------------------------------------------------------
st.title("Executive Retail Overview & Churn Outlook")
st.caption("DWBI Pekan 12 — Data Warehouse (`dw_retail_olist`) & Predictive Analytics (`Random Forest Classifier`)")

# ---------------------------------------------------------
# 4. BARIS 1: 5 KARTU KPI (4 AKTUAL LAGGING + 1 PREDIKTIF LEADING)
# ---------------------------------------------------------
st.markdown("### Ringkasan 5 KPI Utama (Aktual vs Prediktif)")

val_revenue = df_f["total_pembayaran"].sum()
val_ontime = df_f["is_on_time"].mean() * 100 if len(df_f) > 0 else 0
val_review = df_f["skor_ulasan"].mean() if len(df_f) > 0 else 0
val_orders = df_f["order_id"].nunique()
val_churn_prob = df_cf["probabilitas_churn"].mean() * 100 if len(df_cf) > 0 else 0

col1, col2, col3, col4, col5 = st.columns(5)

def status_badge(kondisi):
    return "🟢 **TERCAPAI**" if kondisi else "🔴 **TIDAK TERCAPAI**"

with col1:
    st.metric("KPI 1: Total Pendapatan", f"R$ {val_revenue:,.0f}")
    st.markdown(f"Target: ≥ {target_revenue:,.0f} | {status_badge(val_revenue >= target_revenue)}")

with col2:
    st.metric("KPI 2: Ketepatan Kirim", f"{val_ontime:.1f}%")
    st.markdown(f"Target: ≥ {target_ontime}% | {status_badge(val_ontime >= target_ontime)}")

with col3:
    st.metric("KPI 3: Skor Ulasan", f"{val_review:.2f} / 5.0")
    st.markdown(f"Target: ≥ {target_review:.1f} | {status_badge(val_review >= target_review)}")

with col4:
    st.metric("KPI 4: Total Pesanan Unik", f"{val_orders:,}")
    st.markdown(f"Target: ≥ {target_orders:,} | {status_badge(val_orders >= target_orders)}")

with col5:
    st.metric("KPI 5: Risiko Churn (180 Hr)", f"{val_churn_prob:.1f}%", delta="Prediktif (Leading)", delta_color="off")
    st.markdown(f"Target: < {target_churn_risk}% | {status_badge(val_churn_prob < target_churn_risk)}")

st.markdown("---")

# ---------------------------------------------------------
# 5. BARIS 2: GRAFIK TREN (KPI 1) & KATEGORI PRODUK (KPI 3)
# ---------------------------------------------------------
row2_left, row2_right = st.columns([3, 2])

with row2_left:
    st.subheader("Tren Pendapatan Bulanan (Aktual + Garis Tren)")
    df_trend = (
        df_f.dropna(subset=["tanggal"])
        .assign(bulan=df_f["tanggal"].dt.to_period("M").astype(str))
        .groupby("bulan", as_index=False)["total_pembayaran"]
        .sum()
        .sort_values("bulan")
    )
    if len(df_trend) > 1:
        df_trend["idx"] = np.arange(len(df_trend))
        z = np.polyfit(df_trend["idx"], df_trend["total_pembayaran"], 1)
        df_trend["garis_tren"] = np.poly1d(z)(df_trend["idx"])

        fig_trend = px.line(
            df_trend, x="bulan", y="total_pembayaran",
            markers=True, labels={"bulan": "Bulan", "total_pembayaran": "Pendapatan (R$)"}
        )
        fig_trend.add_scatter(
            x=df_trend["bulan"], y=df_trend["garis_tren"],
            mode="lines", name="Garis Tren (Linear)", line=dict(dash="dash", color="red")
        )
        st.plotly_chart(fig_trend, use_container_width=True)
    else:
        st.info("Data bulan tidak cukup untuk menampilkan garis tren.")

with row2_right:
    st.subheader("Top 10 Kategori Produk (Pendapatan)")
    if "kategori_produk" in df_f.columns:
        df_cat = (
            df_f.groupby("kategori_produk", as_index=False)
            .agg(total_pembayaran=("total_pembayaran", "sum"), avg_review=("skor_ulasan", "mean"))
            .sort_values("total_pembayaran", ascending=False)
            .head(10)
        )
        fig_cat = px.bar(
            df_cat, x="total_pembayaran", y="kategori_produk",
            orientation="h", color="avg_review",
            color_continuous_scale="Tealgrn",
            labels={"total_pembayaran": "Pendapatan (R$)", "kategori_produk": "Kategori", "avg_review": "Rating"}
        )
        fig_cat.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_cat, use_container_width=True)

st.markdown("---")

# ---------------------------------------------------------
# 6. BARIS 3: WILAYAH (KPI 2 & 4) + DONUT CHURN (KPI 5)
# ---------------------------------------------------------
row3_left, row3_right = st.columns([3, 2])

with row3_left:
    st.subheader("Performa Pengiriman & Pendapatan per State")
    if "state" in df_f.columns:
        df_state = (
            df_f.groupby("state", as_index=False)
            .agg(
                total_pembayaran=("total_pembayaran", "sum"),
                on_time_rate=("is_on_time", lambda x: x.mean() * 100),
                orders=("order_id", "nunique")
            )
            .sort_values("total_pembayaran", ascending=False)
            .head(12)
        )
        fig_state = px.bar(
            df_state, x="state", y="on_time_rate",
            color="on_time_rate", color_continuous_scale="RdYlGn",
            range_color=[70, 100],
            labels={"state": "State", "on_time_rate": "Tepat Waktu (%)"}
        )
        st.plotly_chart(fig_state, use_container_width=True)

with row3_right:
    st.subheader("Proporsi Prediksi Churn Pelanggan")
    if "status_churn_prediksi" in df_cf.columns:
        df_pie = df_cf["status_churn_prediksi"].value_counts().reset_index()
        df_pie.columns = ["status", "jumlah"]
        fig_pie = px.pie(
            df_pie, values="jumlah", names="status", hole=0.45,
            color="status",
            color_discrete_map={"Berisiko Churn": "#EF4444", "Loyal": "#10B981"}
        )
        st.plotly_chart(fig_pie, use_container_width=True)

st.markdown("---")

# ---------------------------------------------------------
# 7. BARIS 4: TABEL DAFTAR RISIKO + TINDAKAN & KINERJA MODEL
# ---------------------------------------------------------
row4_left, row4_right = st.columns([3, 1.3])

with row4_left:
    st.subheader("Daftar Risiko Pelanggan & Rencana Tindakan (Prioritas Retensi)")
    def tentukan_risiko(p):
        if p >= 0.70:
            return "Tinggi"
        elif p >= 0.50:
            return "Sedang"
        return "Rendah"

    def tentukan_tindakan(p):
        if p >= 0.70:
            return "Hubungi & kirim voucher retensi (Tim CRM)"
        elif p >= 0.50:
            return "Kirim email promo personal (Tim Marketing)"
        return "Pantau berkala (Tim Customer Service)"

    df_risk = df_cf.sort_values("probabilitas_churn", ascending=False).head(15).copy()
    df_risk["Tingkat Risiko"] = df_risk["probabilitas_churn"].apply(tentukan_risiko)
    df_risk["Tindakan & Penanggung Jawab"] = df_risk["probabilitas_churn"].apply(tentukan_tindakan)

    cols_show = ["customer_unique_id", "probabilitas_churn", "Tingkat Risiko", "Tindakan & Penanggung Jawab"]
    st.dataframe(
        df_risk[cols_show].style.format({"probabilitas_churn": "{:.2%}"}),
        use_container_width=True,
        hide_index=True
    )

with row4_right:
    st.subheader("Kinerja & Evaluasi Model")
    st.info(
        """
        **Algoritma:** Random Forest Classifier  
        **Horizon Waktu:** 180 Hari ke Depan  
        **Fitur Utama:** Frequency, Monetary, Avg Review, On-Time Rate, GDP per Kapita, IDHM  

        **Metrik Evaluasi (Data Uji):**  
        *(Ganti dengan angka hasil `classification_report` Colab kamu)*
        - Accuracy: `XX%`
        - Precision: `XX%`
        - Recall: `XX%`
        - F1-Score: `XX%`

        **Pembaruan Terakhir:** 18 Des 2026
        """
    )
