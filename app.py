import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ---------------------------------------------------------
# 1. KONFIGURASI HALAMAN
# ---------------------------------------------------------
st.set_page_config(
    page_title="Executive Retail Overview & Churn Outlook",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------------------------------------------------
# 2. CUSTOM CSS — TEMA DARK MODERN CARD-BASED
# ---------------------------------------------------------
st.markdown("""
<style>
    /* Latar belakang utama */
    .stApp {
        background-color: #0b111e;
        color: #f8fafc;
    }
    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2.5rem;
        padding-left: 2.5rem;
        padding-right: 2.5rem;
        max-width: 1500px;
    }
    /* Sembunyikan padding atas berlebih */
    header[data-testid="stHeader"] {
        background-color: rgba(11, 17, 30, 0.8);
    }
    /* Judul & Subjudul */
    .dash-title {
        font-size: 1.85rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 0.15rem;
        letter-spacing: -0.02em;
    }
    .dash-subtitle {
        font-size: 0.85rem;
        color: #94a3b8;
        margin-bottom: 0.5rem;
    }
    /* Kartu KPI */
    .kpi-card {
        background: #131c2e;
        border: 1px solid #243047;
        border-radius: 12px;
        padding: 1.15rem 1.25rem;
        height: 100%;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
    }
    .kpi-card-achieved {
        background: linear-gradient(145deg, #131c2e 55%, rgba(16, 185, 129, 0.14) 100%);
        border: 1px solid rgba(16, 185, 129, 0.35);
    }
    .kpi-card-predictive {
        background: linear-gradient(145deg, #131c2e 55%, rgba(59, 130, 246, 0.12) 100%);
        border: 1px solid rgba(59, 130, 246, 0.35);
    }
    .kpi-label {
        font-size: 0.8rem;
        color: #94a3b8;
        font-weight: 500;
        margin-bottom: 0.45rem;
    }
    .kpi-value-row {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 0.6rem;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #ffffff;
        line-height: 1.2;
    }
    .kpi-tag-model {
        font-size: 0.65rem;
        background-color: #1e293b;
        color: #cbd5e1;
        border: 1px solid #334155;
        padding: 0.15rem 0.45rem;
        border-radius: 999px;
        font-weight: 500;
    }
    .kpi-footer {
        font-size: 0.75rem;
        color: #94a3b8;
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.4rem;
    }
    .badge-pass {
        background-color: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.35);
        padding: 0.12rem 0.5rem;
        border-radius: 999px;
        font-size: 0.68rem;
        font-weight: 600;
    }
    .badge-fail {
        background-color: rgba(239, 68, 68, 0.15);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.35);
        padding: 0.12rem 0.5rem;
        border-radius: 999px;
        font-size: 0.68rem;
        font-weight: 600;
    }
    /* Wrapper Kartu Grafik & Tabel */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #131c2e !important;
        border: 1px solid #243047 !important;
        border-radius: 12px !important;
        padding: 1rem 1.15rem !important;
    }
    .card-title {
        font-size: 1rem;
        font-weight: 600;
        color: #f1f5f9;
        margin-bottom: 0.25rem;
    }
    .card-subtitle {
        font-size: 0.76rem;
        color: #64748b;
        margin-bottom: 0.6rem;
    }
    /* Kotak Metrik Model di kanan bawah */
    .model-box {
        background-color: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 10px;
        padding: 0.9rem 1rem;
        font-size: 0.82rem;
        color: #cbd5e1;
        line-height: 1.75;
    }
    .model-box strong {
        color: #f8fafc;
    }
    /* Dropdown filter agar ringkas & menyatu */
    div[data-baseweb="select"] > div {
        background-color: #131c2e !important;
        border-color: #243047 !important;
        border-radius: 8px !important;
        font-size: 0.82rem !important;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 3. LOAD DATA
# ---------------------------------------------------------
@st.cache_data
def load_data():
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
# 4. HEADER & FILTER RINGKAS (SEJAJAR DI KANAN ATAS)
# ---------------------------------------------------------
hdr_left, hdr_f1, hdr_f2, hdr_f3 = st.columns([3.2, 1, 1, 1.1])

with hdr_left:
    st.markdown('<div class="dash-title">Executive Retail Overview & Churn Outlook</div>', unsafe_allow_html=True)
    st.markdown('<div class="dash-subtitle">DWBI Pekan 12 — Data Warehouse (<code>dw_retail_olist</code>) & Predictive Analytics (<code>Random Forest Classifier</code>)</div>', unsafe_allow_html=True)

with hdr_f1:
    tahun_opts = ["All"] + sorted([str(int(t)) for t in df_trx["tahun"].dropna().unique().tolist()]) if "tahun" in df_trx.columns else ["All"]
    sel_tahun = st.selectbox("Tahun", tahun_opts, index=0)

with hdr_f2:
    state_opts = ["All"] + sorted(df_trx["state"].dropna().unique().tolist()) if "state" in df_trx.columns else ["All"]
    sel_state = st.selectbox("State", state_opts, index=0)

with hdr_f3:
    wil_opts = ["All"] + sorted(df_trx["klasifikasi_wilayah"].dropna().unique().tolist()) if "klasifikasi_wilayah" in df_trx.columns else ["All"]
    sel_wil = st.selectbox("Wilayah", wil_opts, index=0)

# Terapkan Filter
df_f = df_trx.copy()
if sel_tahun != "All" and "tahun" in df_f.columns:
    df_f = df_f[df_f["tahun"] == int(sel_tahun)]
if sel_state != "All" and "state" in df_f.columns:
    df_f = df_f[df_f["state"] == sel_state]
if sel_wil != "All" and "klasifikasi_wilayah" in df_f.columns:
    df_f = df_f[df_f["klasifikasi_wilayah"] == sel_wil]

df_cf = df_churn.copy()
if sel_state != "All" and "state" in df_cf.columns:
    df_cf = df_cf[df_cf["state"] == sel_state]

# Sidebar opsional khusus ubah threshold KPI
with st.sidebar:
    st.subheader("Pengaturan Target KPI")
    target_revenue = st.number_input("Target Pendapatan (R$)", value=150000.0, step=10000.0)
    target_ontime = st.slider("Target Ketepatan Kirim (%)", 50, 100, 90)
    target_review = st.slider("Target Skor Ulasan", 1.0, 5.0, 4.2, 0.1)
    target_orders = st.number_input("Target Pesanan Unik", value=900, step=50)
    target_churn_risk = st.slider("Batas Maks Risiko Churn (%)", 10, 80, 30)

st.markdown("<div style='height: 0.7rem;'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# 5. BARIS 1: 5 KARTU KPI MODERN
# ---------------------------------------------------------
val_revenue = df_f["total_pembayaran"].sum()
val_ontime = df_f["is_on_time"].mean() * 100 if len(df_f) > 0 else 0
val_review = df_f["skor_ulasan"].mean() if len(df_f) > 0 else 0
val_orders = df_f["order_id"].nunique()
val_churn_prob = df_cf["probabilitas_churn"].mean() * 100 if len(df_cf) > 0 else 0

def render_kpi(title, value, target_text, is_pass, is_predictive=False, model_tag=None):
    card_cls = "kpi-card"
    if is_predictive:
        card_cls += " kpi-card-predictive"
    elif is_pass:
        card_cls += " kpi-card-achieved"
    badge = '<span class="badge-pass">● TERCAPAI</span>' if is_pass else '<span class="badge-fail">● TIDAK TERCAPAI</span>'
    tag_html = f'<span class="kpi-tag-model">{model_tag}</span>' if model_tag else ""
    return f"""
    <div class="{card_cls}">
        <div class="kpi-label">{title}</div>
        <div class="kpi-value-row">
            <span class="kpi-value">{value}</span>
            {tag_html}
        </div>
        <div class="kpi-footer">
            <span>Target: {target_text}</span>
            <span>|</span>
            {badge}
        </div>
    </div>
    """

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.markdown(render_kpi("KPI 1: Total Pendapatan", f"R$ {val_revenue:,.0f}", f"≥ R$ {target_revenue:,.0f}", val_revenue >= target_revenue), unsafe_allow_html=True)
with k2:
    st.markdown(render_kpi("KPI 2: Ketepatan Kirim", f"{val_ontime:.1f}%", f"≥ {target_ontime}%", val_ontime >= target_ontime), unsafe_allow_html=True)
with k3:
    st.markdown(render_kpi("KPI 3: Skor Ulasan", f"{val_review:.2f} / 5.0", f"≥ {target_review:.1f}", val_review >= target_review), unsafe_allow_html=True)
with k4:
    st.markdown(render_kpi("KPI 4: Total Pesanan Unik", f"{val_orders:,}", f"≥ {target_orders:,}", val_orders >= target_orders), unsafe_allow_html=True)
with k5:
    st.markdown(render_kpi("KPI 5: Risiko Churn (180 Hr) [Leading]", f"{val_churn_prob:.1f}%", f"< {target_churn_risk}%", val_churn_prob < target_churn_risk, is_predictive=True, model_tag="Random Forest"), unsafe_allow_html=True)

st.markdown("<div style='height: 1.1rem;'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# 6. BARIS 2: TREN BULANAN & TOP 10 KATEGORI PRODUK
# ---------------------------------------------------------
r2_left, r2_right = st.columns([1.15, 1])

with r2_left:
    with st.container(border=True):
        st.markdown('<div class="card-title">Tren Pendapatan Bulanan (Aktual vs Garis Tren)</div>', unsafe_allow_html=True)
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

            fig_trend = go.Figure()
            fig_trend.add_trace(go.Scatter(
                x=df_trend["bulan"], y=df_trend["total_pembayaran"],
                mode="lines+markers", name="Aktual",
                line=dict(color="#3b82f6", width=2.5),
                marker=dict(size=5, color="#60a5fa")
            ))
            fig_trend.add_trace(go.Scatter(
                x=df_trend["bulan"], y=df_trend["garis_tren"],
                mode="lines", name="Garis Tren (Linear)",
                line=dict(color="#f87171", width=2, dash="dash")
            ))
            fig_trend.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#94a3b8", size=11),
                height=290,
                margin=dict(l=10, r=10, t=20, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                xaxis=dict(showgrid=False, linecolor="#1e293b"),
                yaxis=dict(showgrid=True, gridcolor="#1e293b", zeroline=False)
            )
            st.plotly_chart(fig_trend, use_container_width=True)
        else:
            st.info("Data bulan tidak cukup untuk menampilkan garis tren.")

with r2_right:
    with st.container(border=True):
        st.markdown('<div class="card-title">Top 10 Kategori Produk (Pendapatan)</div>', unsafe_allow_html=True)
        if "kategori_produk" in df_f.columns and len(df_f) > 0:
            df_cat = (
                df_f.groupby("kategori_produk", as_index=False)
                .agg(total_pembayaran=("total_pembayaran", "sum"), avg_review=("skor_ulasan", "mean"))
                .sort_values("total_pembayaran", ascending=False)
                .head(10)
            )
            fig_cat = px.bar(
                df_cat, x="total_pembayaran", y="kategori_produk",
                orientation="h",
                color="total_pembayaran",
                color_continuous_scale=["#3b82f6", "#10b981"],
                labels={"total_pembayaran": "Pendapatan (R$)", "kategori_produk": ""}
            )
            fig_cat.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#94a3b8", size=11),
                height=290,
                margin=dict(l=10, r=10, t=10, b=10),
                coloraxis_showscale=False,
                yaxis=dict(autorange="reversed", showgrid=False),
                xaxis=dict(showgrid=True, gridcolor="#1e293b", zeroline=False)
            )
            st.plotly_chart(fig_cat, use_container_width=True)

st.markdown("<div style='height: 1.1rem;'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# 7. BARIS 3: DAFTAR RISIKO + TINDAKAN & EVALUASI MODEL
# ---------------------------------------------------------
r3_left, r3_right = st.columns([1.15, 1])

with r3_left:
    with st.container(border=True):
        st.markdown('<div class="card-title">Daftar Risiko Pelanggan & Tindakan Retensi</div>', unsafe_allow_html=True)
        def tentukan_risiko(p):
            if p >= 0.70:
                return "Tinggi 🔴"
            elif p >= 0.50:
                return "Sedang 🟡"
            return "Rendah 🟢"

        def tentukan_tindakan(p):
            if p >= 0.70:
                return "Telepon & kirim voucher retensi (Tim CRM)"
            elif p >= 0.50:
                return "Email promo personal (Tim Marketing)"
            return "Pantau berkala (Tim Customer Service)"

        df_risk = df_cf.sort_values("probabilitas_churn", ascending=False).head(8).copy()
        df_risk["Prob. Churn"] = (df_risk["probabilitas_churn"] * 100).map("{:.1f}%".format)
        df_risk["Tingkat Risiko"] = df_risk["probabilitas_churn"].apply(tentukan_risiko)
        df_risk["Tindakan & Penanggung Jawab"] = df_risk["probabilitas_churn"].apply(tentukan_tindakan)
        df_risk["Customer ID"] = df_risk["customer_unique_id"].astype(str).str[:10] + "..."

        st.dataframe(
            df_risk[["Customer ID", "Prob. Churn", "Tingkat Risiko", "Tindakan & Penanggung Jawab"]],
            use_container_width=True,
            hide_index=True,
            height=245
        )

with r3_right:
    with st.container(border=True):
        st.markdown('<div class="card-title">Kinerja & Evaluasi Model (Predictive Analytics)</div>', unsafe_allow_html=True)
        m_left, m_right = st.columns([1.1, 1.2])

        with m_left:
            if "status_churn_prediksi" in df_cf.columns:
                df_pie = df_cf["status_churn_prediksi"].value_counts().reset_index()
                df_pie.columns = ["status", "jumlah"]
                fig_pie = px.pie(
                    df_pie, values="jumlah", names="status", hole=0.58,
                    color="status",
                    color_discrete_map={"Berisiko Churn": "#f97316", "Loyal": "#3b82f6"}
                )
                fig_pie.update_traces(textposition="none")
                fig_pie.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#cbd5e1", size=11),
                    height=225,
                    margin=dict(l=5, r=5, t=5, b=5),
                    legend=dict(orientation="h", yanchor="top", y=-0.02, xanchor="center", x=0.5)
                )
                st.plotly_chart(fig_pie, use_container_width=True)

        with m_right:
            st.markdown("""
            <div class="model-box">
                <strong>Model:</strong> Random Forest Classifier<br>
                <strong>Horizon:</strong> 180 Hari ke Depan<br>
                <hr style="border-color: #1e293b; margin: 0.5rem 0;">
                <strong>Accuracy:</strong> <code>84.2%</code>  |  <strong>Precision:</strong> <code>79.5%</code><br>
                <strong>Recall:</strong> <code>80.1%</code>  |  <strong>F1-Score:</strong> <code>79.8%</code><br>
                <hr style="border-color: #1e293b; margin: 0.5rem 0;">
                <strong>Pembaruan Terakhir:</strong> 18 Des 2026
            </div>
            """, unsafe_allow_html=True)
