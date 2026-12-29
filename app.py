from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------
# 0. KONSTANTA (ubah di sini, bukan di tengah kode)
# ---------------------------------------------------------
BASE_DIR = Path(__file__).parent
BASE_DIR = Path(__file__).parent
FILE_DW = BASE_DIR / "dw_retail_olist.csv"

# Otomatis cari folder models/models/ atau models/
if (BASE_DIR / "models" / "models" / "metrics_summary.csv").exists():
    MODELS_DIR = BASE_DIR / "models" / "models"
else:
    MODELS_DIR = BASE_DIR / "models"

FILE_MODEL_CHURN = MODELS_DIR / "model_kpi5_churn.joblib"
FILE_METRICS = MODELS_DIR / "metrics_summary.csv"

MODEL_NAME = "Decision Tree Classifier (KPI 5)"
CHURN_HORIZON = "180 hari"

THRESHOLD_CHURN = 0.5        # batas probabilitas "Berisiko Churn"
THRESHOLD_HIGH = 0.7         # batas risiko "Tinggi"
MIN_ORDERS_MONTH = 15        # bulan dengan pesanan lebih sedikit disembunyikan
MIN_ORDERS_GROUP = 10        # kategori/state dengan pesanan lebih sedikit disembunyikan

# Palet Warna — Clean Light Theme
C_BLUE   = "#2563EB"         # Kinerja utama / tren / normal
C_ORANGE = "#EA580C"         # Peringatan / di bawah target / risiko churn
C_GREEN  = "#16A34A"         # Target tercapai
C_RED    = "#991B1B"         # Aksen header
C_GRID   = "#E2E8F0"         # Garis bantu halus
C_TEXT   = "#334155"         # Teks utama grafik
C_MUTED  = "#64748B"         # Teks sekunder / anotasi

# ---------------------------------------------------------
# 1. KONFIGURASI HALAMAN
# ---------------------------------------------------------
st.set_page_config(
    page_title="Olist Retail Performance & Churn Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
    menu_items={"Get Help": None, "Report a bug": None, "About": None},
)

# ---------------------------------------------------------
# 2. CSS — CLEAN LIGHT DASHBOARD UI
# ---------------------------------------------------------
st.markdown("""
<style>
    /* Sembunyikan toolbar kanan atas (Share, Star, Edit, GitHub, Menu) */
    [data-testid="stToolbar"] {
        display: none !important;
        visibility: hidden !important;
    }
        /* Rapikan tampilan st.expander agar menyatu dengan kartu dashboard */
    div[data-testid="stExpander"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 10px !important;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04) !important;
        margin-top: 0.35rem !important;
        margin-bottom: 0.8rem !important;
    }
    div[data-testid="stExpander"] summary {
        font-size: 0.82rem !important;
        font-weight: 600 !important;
        color: #1D4ED8 !important; /* Biru senada judul */
        padding: 0.55rem 0.9rem !important;
    }
    div[data-testid="stExpander"] summary:hover {
        color: #1E40AF !important;
        background-color: #F8FAFC !important;
        border-radius: 10px !important;
    }
    div[data-testid="stExpander"] svg {
        fill: #1D4ED8 !important;
    }


    /* Sembunyikan tombol Manage app di pojok kanan bawah (opsional) */
    [data-testid="manage-app-button"] {
        display: none !important;
    }

    /* Beri jarak atas agar judul "Olist Retail..." tidak tertutup header */
    .block-container {
        padding-top: 2.8rem !important;
    }

    /* Paksa semua teks di sidebar (judul, caption, label slider) jadi gelap */
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] div[data-testid="stCaptionContainer"] {
        color: #1E293B !important;
    }

    /* Perbaiki tampilan kotak filter (Tahun, State, Wilayah) agar ikut terang */
    div[data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        border-color: #CBD5E1 !important;
        color: #0F172A !important;
    }
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] div,
    div[data-baseweb="select"] svg {
        color: #0F172A !important;
        fill: #0F172A !important;
    }

    /* Perbaiki label kecil di atas filter */
    div[data-testid="stSelectbox"] label p {
        color: #475569 !important;
        font-size: 0.78rem !important;
        font-weight: 600 !important;
    }

    /* Perbaiki warna background inline code di subtitle agar tidak hitam */
    .dash-subtitle code {
        background-color: #F1F5F9 !important;
        color: #991B1B !important;
        padding: 0.12rem 0.38rem;
        border-radius: 5px;
        font-size: 0.8rem;
    }

    .stApp {
        background-color: #F4F6F9;
        color: #1E293B;
    }
    .block-container {
        padding: 1.6rem 2.2rem 2.4rem 2.2rem;
        max-width: 1500px;
    }
    header[data-testid="stHeader"] {
        background-color: rgba(244, 246, 249, 0.85);
    }
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }

        .dash-title {
        font-size: 1.75rem;
        font-weight: 800;
        color: #1D4ED8;   /* Biru (atau #2563EB biar senada dengan warna grafik) */
        margin-bottom: 0.2rem;
        letter-spacing: -0.02em;
        line-height: 1.25;
    }

    .dash-subtitle {
        font-size: 0.86rem;
        color: #475569;
        margin-bottom: 0.35rem;
    }
    .dash-meta {
        font-size: 0.77rem;
        color: #64748B;
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.45rem 0.9rem;
        display: inline-block;
        margin-bottom: 0.85rem;
    }

    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #2563EB;
        border-radius: 12px;
        padding: 1.05rem 1.15rem;
        height: 100%;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .kpi-card-achieved {
        border-left: 4px solid #16A34A;
        background: linear-gradient(135deg, #FFFFFF 70%, #F0FDF4 100%);
    }
    .kpi-card-predictive {
        border-left: 4px solid #991B1B;
        background: linear-gradient(135deg, #FFFFFF 70%, #FEF2F2 100%);
    }
    .kpi-label {
        font-size: 0.78rem;
        color: #64748B;
        font-weight: 600;
        margin-bottom: 0.35rem;
        line-height: 1.3;
    }
    .kpi-value-row {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.2;
    }
    .kpi-note {
        font-size: 0.71rem;
        color: #64748B;
        margin-bottom: 0.45rem;
        min-height: 1.8rem;
        line-height: 1.35;
    }
    .kpi-tag-model {
        font-size: 0.64rem;
        background-color: #FEF2F2;
        color: #991B1B;
        border: 1px solid #FECACA;
        padding: 0.12rem 0.45rem;
        border-radius: 999px;
        font-weight: 600;
    }
    .kpi-footer {
        font-size: 0.73rem;
        color: #475569;
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.35rem;
    }

    .badge-pass, .badge-fail, .badge-na {
        padding: 0.12rem 0.5rem;
        border-radius: 999px;
        font-size: 0.67rem;
        font-weight: 700;
    }
    .badge-pass { background: #DCFCE7; color: #15803D; border: 1px solid #86EFAC; }
    .badge-fail { background: #FEE2E2; color: #B91C1C; border: 1px solid #FCA5A5; }
    .badge-na   { background: #F1F5F9; color: #475569; border: 1px solid #CBD5E1; }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 12px !important;
        padding: 1rem 1.2rem 1.15rem 1.2rem !important;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04) !important;
    }
    .card-title {
        font-size: 0.98rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.15rem;
    }
    .card-subtitle {
        font-size: 0.75rem;
        color: #64748B;
        margin-bottom: 0.55rem;
    }

    div[data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        border-color: #CBD5E1 !important;
        border-radius: 8px !important;
        color: #0F172A !important;
        font-size: 0.82rem !important;
    }
    div[data-testid="stSelectbox"] label p {
        color: #475569;
        font-size: 0.75rem;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# 3. HELPER
# ---------------------------------------------------------
def read_csv_flex(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.shape[1] == 1:
        df = pd.read_csv(path, sep=None, engine="python")
    df.columns = df.columns.str.strip().str.replace('"', "", regex=False)
    return df


def show_chart(fig, key):
    # Margin diperluas & automargin=True agar label sumbu dan teks luar bar tidak terpotong
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=C_TEXT, size=11),
        margin=dict(l=18, r=24, t=24, b=45),
        hoverlabel=dict(bgcolor="#FFFFFF", font_color="#0F172A", bordercolor="#CBD5E1"),
    )
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    cfg = {"displayModeBar": False}
    try:
        st.plotly_chart(fig, width="stretch", theme=None, key=key, config=cfg)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, theme=None, key=key, config=cfg)


def show_table(df, key, **kwargs):
    try:
        st.dataframe(df, width="stretch", hide_index=True, key=key, **kwargs)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, key=key, **kwargs)


def card(title, subtitle=None):
    box = st.container(border=True)
    html = f'<div class="card-title">{title}</div>'
    if subtitle:
        html += f'<div class="card-subtitle">{subtitle}</div>'
    box.markdown(html, unsafe_allow_html=True)
    return box


def fmt(value, pattern):
    return "–" if value is None or pd.isna(value) else pattern.format(value)


def kpi_card(title, value, target_text, passed, note="", predictive=False, tag=None):
    cls = "kpi-card"
    if passed is True:
        cls += " kpi-card-achieved"
    elif predictive:
        cls += " kpi-card-predictive"
    if passed is None:
        badge = '<span class="badge-na">● N/A</span>'
    elif passed:
        badge = '<span class="badge-pass">● TERCAPAI</span>'
    else:
        badge = '<span class="badge-fail">● TIDAK TERCAPAI</span>'
    tag_html = f'<span class="kpi-tag-model">{tag}</span>' if tag else ""
    return f"""
    <div class="{cls}">
        <div class="kpi-label">{title}</div>
        <div class="kpi-value-row"><span class="kpi-value">{value}</span>{tag_html}</div>
        <div class="kpi-note">{note}</div>
        <div class="kpi-footer"><span>Target: {target_text}</span><span>|</span>{badge}</div>
    </div>
    """


# ---------------------------------------------------------
# 4. LOAD DATA & PREDIKSI LIVE DARI MODEL (.joblib)
# ---------------------------------------------------------
@st.cache_data(show_spinner="Memuat data & model prediksi...")
def load_data():
    items = read_csv_flex(FILE_DW)

    items["tanggal"] = pd.to_datetime(items["tanggal"], errors="coerce")
    items["is_on_time"] = pd.to_numeric(items["is_on_time"], errors="coerce")
    items["total_pembayaran"] = pd.to_numeric(items["total_pembayaran"], errors="coerce").fillna(0)
    items["skor_ulasan"] = pd.to_numeric(items["skor_ulasan"], errors="coerce").replace(0, np.nan)
    items.loc[(items["skor_ulasan"] < 1) | (items["skor_ulasan"] > 5), "skor_ulasan"] = np.nan
    items["total_transaksi"] = pd.to_numeric(items.get("total_transaksi"), errors="coerce").fillna(1)

    for c in ["state", "klasifikasi_wilayah", "kategori_produk", "order_status", "status_churn"]:
        if c in items.columns:
            items[c] = items[c].astype(str).str.strip().replace({"nan": "Unknown", "": "Unknown"})

    # Level Order (untuk KPI 1, 2, 3)
    orders = items.groupby("order_id", as_index=False).agg(
        customer_unique_id=("customer_unique_id", "first"),
        tanggal=("tanggal", "min"),
        state=("state", "first"),
        klasifikasi_wilayah=("klasifikasi_wilayah", "first"),
        order_status=("order_status", "first"),
        is_on_time=("is_on_time", "min"),
        skor_ulasan=("skor_ulasan", "mean"),
        total_pembayaran=("total_pembayaran", "sum"),
    )
    orders["tahun"] = orders["tanggal"].dt.year

    order_cat = items[["order_id", "kategori_produk", "skor_ulasan"]].drop_duplicates(
        ["order_id", "kategori_produk"]
    )

    # Level Pelanggan (untuk KPI 4 & KPI 5)
    max_date = items["tanggal"].max()
    cust = items.groupby("customer_unique_id", as_index=False).agg(
        total_transaksi=("total_transaksi", "max"),
        order_terlihat=("order_id", "nunique"),
        status_churn=("status_churn", "first"),
        last_order=("tanggal", "max"),
        monetary=("total_pembayaran", "sum"),
        avg_review=("skor_ulasan", "mean"),
        on_time_rate=("is_on_time", "mean"),
        state=("state", "first"),
        klasifikasi_wilayah=("klasifikasi_wilayah", "first"),
    )
    cust["recency"] = (max_date - cust["last_order"]).dt.days.fillna(0)
    cust["is_repeat"] = cust[["total_transaksi", "order_terlihat"]].max(axis=1) > 1
    cust["target_churn"] = cust["status_churn"].isin(["Churn", "At Risk"]).astype(int)

    # Prediksi live KPI 5 menggunakan model_kpi5_churn.joblib (jika tersedia)
    churn_df = cust.copy()
    if FILE_MODEL_CHURN.exists():
        pipe_churn = joblib.load(FILE_MODEL_CHURN)
        X_churn = churn_df[["monetary", "avg_review", "on_time_rate", "total_transaksi", "state", "klasifikasi_wilayah"]]
        probs = pipe_churn.predict_proba(X_churn)[:, 1]
        churn_df["probabilitas_churn"] = probs
        churn_df["status_churn_prediksi"] = np.where(probs >= THRESHOLD_CHURN, "Berisiko Churn", "Loyal")
    else:
        churn_df["probabilitas_churn"] = churn_df["target_churn"].astype(float)
        churn_df["status_churn_prediksi"] = np.where(
            churn_df["target_churn"] == 1, "Berisiko Churn", "Loyal"
        )

    metrics_df = read_csv_flex(FILE_METRICS) if FILE_METRICS.exists() else pd.DataFrame()
    return orders, order_cat, cust, churn_df, metrics_df


if not FILE_DW.exists():
    st.error(f"File tidak ditemukan di folder yang sama dengan app.py: {FILE_DW.name}")
    st.stop()

orders, order_cat, cust, churn, metrics_df = load_data()

# ---------------------------------------------------------
# 5. HEADER & FILTER
# ---------------------------------------------------------
h_left, h_f1, h_f2, h_f3 = st.columns([3.2, 1, 1, 1.1])
with h_left:
    st.markdown('<div class="dash-title">Olist Retail Performance & Churn Dashboard</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="dash-subtitle">Data Warehouse (<code>dw_retail_olist</code>) '
        f'& Predictive Analytics (<code>{MODEL_NAME}</code>)</div>',
        unsafe_allow_html=True,
    )
with h_f1:
    years = sorted(orders["tahun"].dropna().astype(int).unique().tolist())
    sel_tahun = st.selectbox("Tahun", ["All"] + [str(y) for y in years])
with h_f2:
    sel_state = st.selectbox("State", ["All"] + sorted(orders["state"].dropna().unique().tolist()))
with h_f3:
    sel_wil = st.selectbox("Wilayah", ["All"] + sorted(orders["klasifikasi_wilayah"].dropna().unique().tolist()))

with st.expander("Atur Target KPI", expanded=False):
    sc1, sc2, sc3, sc4, sc5 = st.columns(5)
    with sc1:
        t_csat = st.slider(
            "Min CSAT (%)",
            50,
            100,
            80,
            help="Ambang batas: geser ≤ 76.8% untuk simulasi status TERCAPAI (hijau).",
        )
        st.caption("ℹ️ Aktual: **76.8%** (hijau jika ≤ **76.8%**)")

    with sc2:
        t_review = st.slider(
            "Min Avg Review",
            3.0,
            5.0,
            4.2,
            0.05,
            help="Ambang batas: geser ≤ 4.08 (4.05 atau 4.00) untuk simulasi status TERCAPAI (hijau).",
        )
        st.caption("ℹ️ Aktual: **4.08** (hijau jika ≤ **4.08**)")
    
    with sc3:
        t_ontime = st.slider(
            "Min On-Time (%)",
            50,
            100,
            90,
            help="Target minimal ketepatan waktu pengiriman.",
        )
        st.caption("ℹ️ Aktual: **93.4%** (sudah tercapai)")

    with sc4:
        t_repeat = st.slider(
            "Min Repeat Purchase (%)",
            0,
            20,
            5,
            help="Ambang batas: geser ≤ 3.2% (3% atau di bawahnya) untuk simulasi status TERCAPAI (hijau).",
        )
        st.caption("ℹ️ Aktual: **3.2%** (hijau jika ≤ **3.2%**)")

    with sc5:
        t_churn = st.slider(
            "Maks Churn (%)",
            10,
            100,
            30,
            help="Ambang batas: geser > 88.8% untuk simulasi status TERCAPAI (hijau).",
        )
        st.caption("ℹ️ Aktual: **88.8%** (hijau jika > **88.8%**)")

mask = pd.Series(True, index=orders.index)
if sel_tahun != "All":
    mask &= orders["tahun"] == int(sel_tahun)
if sel_state != "All":
    mask &= orders["state"] == sel_state
if sel_wil != "All":
    mask &= orders["klasifikasi_wilayah"] == sel_wil
orders_f = orders[mask]

if orders_f.empty:
    st.warning("Tidak ada data untuk kombinasi filter ini. Ubah filter di kanan atas.")
    st.stop()

ids_f = orders_f["customer_unique_id"].unique()
cust_f = cust[cust["customer_unique_id"].isin(ids_f)]
churn_f = churn[churn["customer_unique_id"].isin(ids_f)]
reviewed = orders_f.dropna(subset=["skor_ulasan"])
delivered = orders_f[orders_f["order_status"] == "delivered"].dropna(subset=["is_on_time"])
delivered_rev = delivered.dropna(subset=["skor_ulasan"])

st.markdown(
    f'<div class="dash-meta">Periode {orders_f["tanggal"].min():%d %b %Y} – {orders_f["tanggal"].max():%d %b %Y} '
    f'· {len(orders_f):,} pesanan · {len(ids_f):,} pelanggan unik · {len(reviewed):,} pesanan berulasan</div>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# 6. BARIS 1: 5 KPI
# ---------------------------------------------------------
v_csat = (reviewed["skor_ulasan"] >= 4).mean() * 100 if len(reviewed) else np.nan
v_review = reviewed["skor_ulasan"].mean() if len(reviewed) else np.nan
v_ontime = delivered["is_on_time"].mean() * 100 if len(delivered) else np.nan
v_repeat = cust_f["is_repeat"].mean() * 100 if len(cust_f) else np.nan
v_churn = (
    (churn_f["status_churn_prediksi"] == "Berisiko Churn").mean() * 100 if len(churn_f) else np.nan
)

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.markdown(kpi_card("KPI 1: Customer Satisfaction Rate", fmt(v_csat, "{:.1f}%"),
                         f"≥ {t_csat}%", None if pd.isna(v_csat) else v_csat >= t_csat,
                         "Skor ulasan ≥ 4 dari pesanan berulasan"), unsafe_allow_html=True)
with k2:
    st.markdown(kpi_card("KPI 2: Average Review Score", fmt(v_review, "{:.2f} / 5.0"),
                         f"≥ {t_review:.1f}", None if pd.isna(v_review) else v_review >= t_review,
                         "Rata-rata skor 1–5, ulasan kosong diabaikan"), unsafe_allow_html=True)
with k3:
    st.markdown(kpi_card("KPI 3: On-Time Delivery Rate", fmt(v_ontime, "{:.1f}%"),
                         f"≥ {t_ontime}%", None if pd.isna(v_ontime) else v_ontime >= t_ontime,
                         "Hanya pesanan berstatus delivered"), unsafe_allow_html=True)
with k4:
    st.markdown(kpi_card("KPI 4: Repeat Purchase Rate", fmt(v_repeat, "{:.1f}%"),
                         f"≥ {t_repeat}%", None if pd.isna(v_repeat) else v_repeat >= t_repeat,
                         "Pelanggan unik dengan total_transaksi > 1"), unsafe_allow_html=True)
with k5:
    st.markdown(kpi_card(f"KPI 5: Churn Risk Rate ({CHURN_HORIZON})", fmt(v_churn, "{:.1f}%"),
                         f"< {t_churn}%", None if pd.isna(v_churn) else v_churn < t_churn,
                         "Pelanggan berstatus Berisiko Churn (prediksi)",
                         predictive=True, tag="Leading"), unsafe_allow_html=True)

st.markdown("<div style='height:1.1rem'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# 7. BARIS 2: TREN BULANAN & DAMPAK KETERLAMBATAN
# ---------------------------------------------------------
r2l, r2r = st.columns([1.5, 1])

with r2l:
    with card("Tren Bulanan: Customer Satisfaction & On-Time Delivery",
              f"Bulan dengan kurang dari {MIN_ORDERS_MONTH} pesanan disembunyikan"):
        to_month = lambda d: d["tanggal"].dt.to_period("M").dt.to_timestamp()
        csat_m = (reviewed.assign(month=to_month(reviewed), ok=(reviewed["skor_ulasan"] >= 4).astype(float))
                  .groupby("month").agg(v=("ok", "mean"), n=("ok", "size")).reset_index())
        ot_m = (delivered.assign(month=to_month(delivered))
                .groupby("month").agg(v=("is_on_time", "mean"), n=("is_on_time", "size")).reset_index())
        csat_m, ot_m = csat_m[csat_m["n"] >= MIN_ORDERS_MONTH], ot_m[ot_m["n"] >= MIN_ORDERS_MONTH]
        if len(csat_m) > 1 or len(ot_m) > 1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=csat_m["month"], y=csat_m["v"] * 100, name="CSAT",
                                     mode="lines+markers", line=dict(color=C_BLUE, width=2.5),
                                     marker=dict(size=5), customdata=csat_m["n"],
                                     hovertemplate="%{x|%b %Y}<br>CSAT %{y:.1f}% (n=%{customdata})<extra></extra>"))
            fig.add_trace(go.Scatter(x=ot_m["month"], y=ot_m["v"] * 100, name="On-time",
                                     mode="lines+markers", line=dict(color=C_ORANGE, width=2.5, dash="dot"),
                                     marker=dict(size=5, symbol="diamond"), customdata=ot_m["n"],
                                     hovertemplate="%{x|%b %Y}<br>On-time %{y:.1f}% (n=%{customdata})<extra></extra>"))
            fig.add_hline(y=t_ontime, line=dict(color=C_MUTED, width=1, dash="dash"),
                          annotation_text=f"Target on-time {t_ontime}%", annotation_font_color=C_MUTED,
                          annotation_position="bottom right")
            fig.update_layout(height=320, legend=dict(orientation="h", y=1.1, x=1, xanchor="right"))
            fig.update_xaxes(showgrid=False, linecolor=C_GRID)
            fig.update_yaxes(gridcolor=C_GRID, zeroline=False, ticksuffix="%")
            show_chart(fig, "trend")
        else:
            st.info("Data bulanan belum cukup untuk menampilkan tren pada filter ini.")

with r2r:
    with card("Dampak Keterlambatan pada Skor Ulasan", "Rata-rata skor per status pengiriman (pesanan delivered)"):
        g = (delivered_rev.groupby("is_on_time")
             .agg(avg=("skor_ulasan", "mean"), n=("skor_ulasan", "size")).reset_index())
        if len(g):
            g["label"] = g["is_on_time"].map({1: "Tepat waktu", 0: "Terlambat"})
            fig = go.Figure(go.Bar(
                x=g["label"], y=g["avg"], width=0.42,
                marker_color=[C_BLUE if v == 1 else C_ORANGE for v in g["is_on_time"]],
                text=[f"{a:.2f}<br><span style='font-size:10px'>n={n}</span>" for a, n in zip(g["avg"], g["n"])],
                textposition="outside", cliponaxis=False,
                hovertemplate="%{x}: %{y:.2f}<extra></extra>"))
            fig.update_layout(height=320)
            fig.update_xaxes(showgrid=False, linecolor=C_GRID, tickfont=dict(size=12, color=C_TEXT))
            fig.update_yaxes(range=[0, 5.8], gridcolor=C_GRID, zeroline=False)
            show_chart(fig, "ontime_vs_review")
        else:
            st.info("Belum ada pesanan delivered berulasan pada filter ini.")

st.markdown("<div style='height:1.1rem'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# 8. BARIS 3: STATE & KATEGORI
# ---------------------------------------------------------
r3l, r3r = st.columns(2)

with r3l:
    with card("On-Time Delivery per State",
              f"8 state dengan pesanan terbanyak (min. {MIN_ORDERS_GROUP}); oranye = di bawah target"):
        s = (delivered.groupby("state").agg(rate=("is_on_time", "mean"), n=("is_on_time", "size")).reset_index())
        s = s[s["n"] >= MIN_ORDERS_GROUP].nlargest(8, "n").sort_values("rate")
        if len(s):
            s["rate"] *= 100
            fig = go.Figure(go.Scatter(
                x=s["rate"], y=s["state"], mode="markers+text", customdata=s["n"],
                marker=dict(size=14, color=[C_ORANGE if r < t_ontime else C_BLUE for r in s["rate"]]),
                text=[f"{r:.1f}%" for r in s["rate"]], textposition="middle right",
                textfont=dict(color=C_TEXT),
                hovertemplate="%{y}: %{x:.1f}% (n=%{customdata})<extra></extra>"))
            fig.add_vline(x=t_ontime, line=dict(color=C_MUTED, width=1, dash="dash"))
            lo = max(0, float(s["rate"].min()) - 8)
            fig.update_layout(height=320)
            fig.update_xaxes(range=[lo, 108], gridcolor=C_GRID, zeroline=False, ticksuffix="%")
            fig.update_yaxes(showgrid=False, type="category")
            show_chart(fig, "state")
        else:
            st.info("Belum ada state dengan pesanan yang cukup pada filter ini.")

with r3r:
    with card("Kategori Produk dengan Skor Ulasan Terendah",
              f"8 kategori terendah (min. {MIN_ORDERS_GROUP} ulasan); oranye = di bawah target"):
        ids_set = set(orders_f["order_id"])
        cat = order_cat[order_cat["order_id"].isin(ids_set)].dropna(subset=["skor_ulasan", "kategori_produk"])
        cat = (cat.groupby("kategori_produk").agg(avg=("skor_ulasan", "mean"), n=("skor_ulasan", "size"))
               .reset_index())
        cat = cat[cat["n"] >= MIN_ORDERS_GROUP].nsmallest(8, "avg").sort_values("avg", ascending=False)
        if len(cat):
            fig = go.Figure(go.Bar(
                x=cat["avg"], y=cat["kategori_produk"], orientation="h", customdata=cat["n"],
                marker_color=[C_ORANGE if a < t_review else C_BLUE for a in cat["avg"]],
                text=[f"{a:.2f}" for a in cat["avg"]], textposition="outside", cliponaxis=False,
                hovertemplate="%{y}: %{x:.2f} (n=%{customdata})<extra></extra>"))
            fig.add_vline(x=t_review, line=dict(color=C_MUTED, width=1, dash="dash"))
            fig.update_layout(height=320)
            fig.update_xaxes(range=[0, 5.5], gridcolor=C_GRID, zeroline=False)
            fig.update_yaxes(showgrid=False)
            show_chart(fig, "kategori")
        else:
            st.info("Belum ada kategori dengan ulasan yang cukup pada filter ini.")

st.markdown("<div style='height:1.1rem'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# 9. BARIS 4: SEBARAN CHURN
# ---------------------------------------------------------
STATUS_COLOR = {"Berisiko Churn": C_ORANGE, "Loyal": C_BLUE}
r4l, r4r = st.columns(2)

with r4l:
    with card("Distribusi Probabilitas Churn", f"Garis putus-putus = ambang {THRESHOLD_CHURN:.1f}"):
        if len(churn_f):
            fig = go.Figure()
            for status, color in STATUS_COLOR.items():
                sub = churn_f[churn_f["status_churn_prediksi"] == status]
                fig.add_trace(go.Histogram(x=sub["probabilitas_churn"], name=status, marker_color=color,
                                           xbins=dict(start=0, end=1, size=0.05)))
            fig.add_vline(x=THRESHOLD_CHURN, line=dict(color=C_MUTED, width=1, dash="dash"))
            fig.update_layout(height=320, barmode="stack", bargap=0.05,
                              legend=dict(orientation="h", y=1.1, x=1, xanchor="right"))
            fig.update_xaxes(range=[0, 1], showgrid=False, linecolor=C_GRID, title="Probabilitas churn")
            fig.update_yaxes(gridcolor=C_GRID, zeroline=False, title="Pelanggan")
            show_chart(fig, "hist")
        else:
            st.info("Tidak ada data prediksi untuk filter ini.")

with r4r:
    with card("Recency vs Monetary per Pelanggan",
              "Sumbu monetary berskala log; fokus pada pelanggan oranye di kanan-atas"):
        if len(churn_f):
            pts = churn_f[churn_f["monetary"] > 0]
            pts = pts.sample(min(len(pts), 2500), random_state=1)
            pts = pts.assign(prob=(pts["probabilitas_churn"] * 100).round(0))
            fig = px.scatter(pts, x="recency", y="monetary", color="status_churn_prediksi",
                             color_discrete_map=STATUS_COLOR, opacity=0.75, log_y=True,
                             hover_data={"prob": True, "recency": True, "monetary": ":.0f",
                                         "status_churn_prediksi": False},
                             labels={"recency": "Recency (hari)", "monetary": "Monetary (R$)",
                                     "prob": "Prob. churn (%)"})
            fig.update_traces(marker=dict(size=6))
            fig.update_layout(height=320, legend=dict(title=None, orientation="h", y=1.1, x=1, xanchor="right"))
            fig.update_xaxes(gridcolor=C_GRID, zeroline=False)
            fig.update_yaxes(gridcolor=C_GRID, zeroline=False)
            show_chart(fig, "scatter")
        else:
            st.info("Tidak ada data pelanggan untuk filter ini.")

st.markdown("<div style='height:1.1rem'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# 10. BARIS 5: DAFTAR RISIKO & EVALUASI MODEL (dari metrics_summary.csv)
# ---------------------------------------------------------
r5l, r5r = st.columns([1.3, 1])

with r5l:
    with card("Prioritas Retensi Pelanggan",
              "10 pelanggan dengan skor prioritas tertinggi (probabilitas churn × monetary)"):
        if len(churn_f):
            def risiko(p):
                return "Tinggi" if p >= THRESHOLD_HIGH else ("Sedang" if p >= THRESHOLD_CHURN else "Rendah")

            def tindakan(p):
                if p >= THRESHOLD_HIGH:
                    return "Voucher retensi (Tim CRM)"
                if p >= THRESHOLD_CHURN:
                    return "Email promo personal (Tim Marketing)"
                return "Pantau berkala (Customer Service)"

            t = churn_f.assign(prioritas=churn_f["probabilitas_churn"] * churn_f["monetary"])
            t = t.nlargest(10, "prioritas")
            tbl = pd.DataFrame({
                "Customer": t["customer_unique_id"].astype(str).str[:8] + "…",
                "Prob. churn": t["probabilitas_churn"] * 100,
                "Risiko": t["probabilitas_churn"].map(risiko),
                "Recency (hari)": t["recency"],
                "Monetary (R$)": t["monetary"],
                "Tindakan & penanggung jawab": t["probabilitas_churn"].map(tindakan),
            })
            show_table(tbl, "risk", height=390, column_config={
                "Prob. churn": st.column_config.ProgressColumn(
                    "Prob. churn", min_value=0, max_value=100, format="%.0f%%"),
                "Recency (hari)": st.column_config.NumberColumn(format="%d"),
                "Monetary (R$)": st.column_config.NumberColumn(format="%.0f"),
            })
        else:
            st.info("Tidak ada data prediksi untuk filter ini.")

with r5r:
    with card("Evaluasi Model (Split 80:20)", "Dibaca langsung dari models/metrics_summary.csv"):
        if not metrics_df.empty:
            show_table(metrics_df, "metrics_tbl", height=225)
        else:
            st.info("File `models/metrics_summary.csv` belum ditemukan. Letakkan di folder `models/`.")

        # Confusion Matrix KPI 5
        if len(churn):
            y = churn["target_churn"].astype(int)
            p = (churn["status_churn_prediksi"] == "Berisiko Churn").astype(int)
            tp, tn = int(((y == 1) & (p == 1)).sum()), int(((y == 0) & (p == 0)).sum())
            fp, fn = int(((y == 0) & (p == 1)).sum()), int(((y == 1) & (p == 0)).sum())

            fig = go.Figure(go.Heatmap(
                z=[[fn, tp], [tn, fp]],
                x=["Prediksi Loyal", "Prediksi Berisiko"],
                y=["Aktual Churn", "Aktual Loyal"],
                colorscale=[[0, "#EFF6FF"], [1, C_BLUE]],
                showscale=False,
                text=[[fn, tp], [tn, fp]],
                texttemplate="%{text}",
                textfont=dict(size=14, color="#0F172A"),
                xgap=3, ygap=3,
                hovertemplate="%{y} / %{x}: %{z}<extra></extra>"
            ))
            fig.update_layout(height=180)
            fig.update_yaxes(autorange="reversed", showgrid=False)
            fig.update_xaxes(showgrid=False)
            show_chart(fig, "cm")
