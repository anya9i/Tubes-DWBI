from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------
# 0. KONSTANTA (ubah di sini, bukan di tengah kode)
# ---------------------------------------------------------
BASE_DIR = Path(__file__).parent
FILE_DW = BASE_DIR / "dw_retail_olist.csv"
FILE_CHURN = BASE_DIR / "hasil_prediksi_churn.csv"

# Isi sesuai model yang sebenarnya kamu pakai; hanya untuk label tampilan.
MODEL_NAME = "Random Forest Classifier"
CHURN_HORIZON = "180 hari"

THRESHOLD_CHURN = 0.5        # batas probabilitas "Berisiko Churn"
THRESHOLD_HIGH = 0.7         # batas risiko "Tinggi"
MIN_ORDERS_MONTH = 15        # bulan dengan pesanan lebih sedikit disembunyikan
MIN_ORDERS_GROUP = 10        # kategori/state dengan pesanan lebih sedikit disembunyikan

C_BLUE, C_ORANGE, C_GREEN = "#3b82f6", "#f97316", "#10b981"
C_GRID, C_TEXT, C_MUTED = "#1e293b", "#94a3b8", "#64748b"

# ---------------------------------------------------------
# 1. KONFIGURASI HALAMAN
# ---------------------------------------------------------
st.set_page_config(
    page_title="Executive Retail Overview & Churn Outlook",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": None,
    }
)

# ---------------------------------------------------------
# 2. CSS
# ---------------------------------------------------------
st.markdown("""
<style>
/* Hide tombol Share */
[data-testid="stShareButton"] {
    display: none !important;
}

/* Hide toolbar bagian kanan atas */
[data-testid="stToolbar"] {
    display: none !important;
}

/* Hide menu utama Streamlit */
#MainMenu {
    visibility: hidden !important;
}

    .stApp { background-color: #0b111e; color: #f8fafc; }
    .block-container {
        padding: 1.8rem 2.5rem 2.5rem 2.5rem;
        max-width: 1500px;
    }
    header[data-testid="stHeader"] { background-color: rgba(11, 17, 30, 0.8); }
    section[data-testid="stSidebar"] { background-color: #0f172a; }
    .dash-title {
        font-size: 1.85rem; font-weight: 700; color: #ffffff;
        margin-bottom: 0.15rem; letter-spacing: -0.02em;
    }
    .dash-subtitle { font-size: 0.85rem; color: #94a3b8; margin-bottom: 0.2rem; }
    .dash-meta { font-size: 0.75rem; color: #64748b; margin-bottom: 0.5rem; }

    .kpi-card {
        background: #131c2e; border: 1px solid #243047; border-radius: 12px;
        padding: 1.15rem 1.25rem; height: 100%;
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
    .kpi-label { font-size: 0.8rem; color: #94a3b8; font-weight: 500; margin-bottom: 0.45rem; }
    .kpi-value-row { display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.45rem; }
    .kpi-value { font-size: 1.65rem; font-weight: 700; color: #ffffff; line-height: 1.2; }
    .kpi-note { font-size: 0.7rem; color: #64748b; margin-bottom: 0.5rem; min-height: 1.1rem; }
    .kpi-tag-model {
        font-size: 0.65rem; background-color: #1e293b; color: #cbd5e1;
        border: 1px solid #334155; padding: 0.15rem 0.45rem;
        border-radius: 999px; font-weight: 500;
    }
    .kpi-footer {
        font-size: 0.75rem; color: #94a3b8; display: flex;
        align-items: center; flex-wrap: wrap; gap: 0.4rem;
    }
    .badge-pass, .badge-fail, .badge-na {
        padding: 0.12rem 0.5rem; border-radius: 999px;
        font-size: 0.68rem; font-weight: 600;
    }
    .badge-pass { background: rgba(16,185,129,.15); color: #34d399; border: 1px solid rgba(16,185,129,.35); }
    .badge-fail { background: rgba(239,68,68,.15); color: #f87171; border: 1px solid rgba(239,68,68,.35); }
    .badge-na   { background: #1e293b; color: #94a3b8; border: 1px solid #334155; }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #131c2e !important;
        border: 1px solid #243047 !important;
        border-radius: 12px !important;
        padding: 1rem 1.15rem !important;
    }
    .card-title { font-size: 1rem; font-weight: 600; color: #f1f5f9; margin-bottom: 0.15rem; }
    .card-subtitle { font-size: 0.76rem; color: #64748b; margin-bottom: 0.5rem; }
    .model-box {
        background-color: #0f172a; border: 1px solid #1e293b; border-radius: 10px;
        padding: 0.9rem 1rem; font-size: 0.82rem; color: #cbd5e1; line-height: 1.75;
    }
    .model-box strong { color: #f8fafc; }
    div[data-baseweb="select"] > div {
        background-color: #131c2e !important; border-color: #243047 !important;
        border-radius: 8px !important; font-size: 0.82rem !important;
    }
    div[data-testid="stSelectbox"] label p { color: #94a3b8; font-size: 0.75rem; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# 3. HELPER
# ---------------------------------------------------------
def read_csv_flex(path: Path) -> pd.DataFrame:
    """Baca CSV; jika delimiter bukan koma, deteksi otomatis."""
    df = pd.read_csv(path)
    if df.shape[1] == 1:
        df = pd.read_csv(path, sep=None, engine="python")
    df.columns = df.columns.str.strip().str.replace('"', "", regex=False)
    return df


def show_chart(fig, key):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=C_TEXT, size=11), margin=dict(l=10, r=10, t=10, b=10),
        hoverlabel=dict(bgcolor="#0f172a", font_color="#f8fafc"),
    )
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
    if predictive:
        cls += " kpi-card-predictive"
    elif passed is True:
        cls += " kpi-card-achieved"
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
# 4. LOAD DATA
#    Tabel fact berisi 1 baris per ITEM, jadi semua KPI dihitung di level ORDER.
# ---------------------------------------------------------
@st.cache_data(show_spinner="Memuat data...")
def load_data():
    items = read_csv_flex(FILE_DW)
    churn = read_csv_flex(FILE_CHURN)

    items["tanggal"] = pd.to_datetime(items["tanggal"], errors="coerce")
    items["is_on_time"] = pd.to_numeric(items["is_on_time"], errors="coerce")
    items["total_pembayaran"] = pd.to_numeric(items["total_pembayaran"], errors="coerce").fillna(0)
    # Di data warehouse, ulasan kosong tersimpan sebagai 0 -> harus jadi NaN.
    items["skor_ulasan"] = pd.to_numeric(items["skor_ulasan"], errors="coerce").replace(0, np.nan)
    items["total_transaksi"] = pd.to_numeric(items.get("total_transaksi"), errors="coerce")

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

    # total_transaksi = jumlah order seumur hidup dari dim_pelanggan,
    # lebih lengkap daripada menghitung order yang kebetulan ada di CSV.
    cust = items.groupby("customer_unique_id", as_index=False).agg(
        total_transaksi=("total_transaksi", "max"),
        order_terlihat=("order_id", "nunique"),
    )
    cust["is_repeat"] = cust[["total_transaksi", "order_terlihat"]].max(axis=1) > 1

    for col in ["probabilitas_churn", "recency", "monetary", "avg_review", "target_churn"]:
        if col in churn.columns:
            churn[col] = pd.to_numeric(churn[col], errors="coerce")
    return orders, order_cat, cust, churn


missing = [p.name for p in (FILE_DW, FILE_CHURN) if not p.exists()]
if missing:
    st.error(f"File tidak ditemukan di folder yang sama dengan app.py: {', '.join(missing)}")
    st.stop()

orders, order_cat, cust, churn = load_data()

# ---------------------------------------------------------
# 5. HEADER & FILTER
# ---------------------------------------------------------
h_left, h_f1, h_f2, h_f3 = st.columns([3.2, 1, 1, 1.1])
with h_left:
    st.markdown('<div class="dash-title">Executive Retail Overview & Churn Outlook</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="dash-subtitle">DWBI Pekan 12 — Data Warehouse (<code>dw_retail_olist</code>) '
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

with st.sidebar:
    st.subheader("Target KPI")
    st.caption("Nilai awal hanya contoh. Sesuaikan dengan target kompetisi atau bisnis.")
    t_csat = st.slider("Customer Satisfaction Rate (%)", 50, 100, 80)
    t_review = st.slider("Average Review Score", 1.0, 5.0, 4.2, 0.1)
    t_ontime = st.slider("On-Time Delivery Rate (%)", 50, 100, 90)
    t_repeat = st.slider("Repeat Purchase Rate (%)", 0, 30, 5)
    t_churn = st.slider("Batas maks Churn Risk Rate (%)", 10, 80, 30)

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
# 6. BARIS 1: 5 KPI (sesuai slide KPI Utama)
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
                         "Pelanggan unik dengan lebih dari 1 pesanan"), unsafe_allow_html=True)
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
              f"Bulan dengan kurang dari {MIN_ORDERS_MONTH} pesanan disembunyikan agar tidak menyesatkan"):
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
            fig.update_layout(height=300, legend=dict(orientation="h", y=1.08, x=1, xanchor="right"))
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
                x=g["label"], y=g["avg"], width=0.45,
                marker_color=[C_BLUE if v == 1 else C_ORANGE for v in g["is_on_time"]],
                text=[f"{a:.2f}<br><span style='font-size:10px'>n={n}</span>" for a, n in zip(g["avg"], g["n"])],
                textposition="outside", cliponaxis=False,
                hovertemplate="%{x}: %{y:.2f}<extra></extra>"))
            fig.update_layout(height=300)
            fig.update_xaxes(showgrid=False, linecolor=C_GRID)
            fig.update_yaxes(range=[0, 5.6], gridcolor=C_GRID, zeroline=False)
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
                textfont=dict(color="#cbd5e1"),
                hovertemplate="%{y}: %{x:.1f}% (n=%{customdata})<extra></extra>"))
            fig.add_vline(x=t_ontime, line=dict(color=C_MUTED, width=1, dash="dash"))
            lo = max(0, float(s["rate"].min()) - 8)
            fig.update_layout(height=300)
            fig.update_xaxes(range=[lo, 104], gridcolor=C_GRID, zeroline=False, ticksuffix="%")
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
            fig.update_layout(height=300)
            fig.update_xaxes(range=[0, 5.4], gridcolor=C_GRID, zeroline=False)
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
            fig.update_layout(height=300, barmode="stack", bargap=0.05,
                              legend=dict(orientation="h", y=1.08, x=1, xanchor="right"))
            fig.update_xaxes(range=[0, 1], showgrid=False, linecolor=C_GRID, title="Probabilitas churn")
            fig.update_yaxes(gridcolor=C_GRID, zeroline=False, title="Pelanggan")
            show_chart(fig, "hist")
        else:
            st.info("Tidak ada data prediksi untuk filter ini.")

with r4r:
    with card("Recency vs Monetary per Pelanggan",
              "Sumbu monetary berskala log; fokus pada pelanggan oranye di kanan-atas (berisiko dan bernilai tinggi)"):
        if len(churn_f) and {"recency", "monetary"} <= set(churn_f.columns):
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
            fig.update_layout(height=300, legend=dict(title=None, orientation="h", y=1.08, x=1, xanchor="right"))
            fig.update_xaxes(gridcolor=C_GRID, zeroline=False)
            fig.update_yaxes(gridcolor=C_GRID, zeroline=False)
            show_chart(fig, "scatter")
        else:
            st.info("Kolom recency/monetary tidak tersedia pada file prediksi.")

st.markdown("<div style='height:1.1rem'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# 10. BARIS 5: DAFTAR RISIKO & EVALUASI MODEL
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
                    return "Telepon + voucher retensi (Tim CRM)"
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
    with card("Evaluasi Model", "Dihitung dari seluruh file hasil prediksi, tidak terpengaruh filter"):
        need = {"target_churn", "status_churn_prediksi"}
        if need <= set(churn.columns):
            y = churn["target_churn"].astype(int)
            p = (churn["status_churn_prediksi"] == "Berisiko Churn").astype(int)
            tp, tn = int(((y == 1) & (p == 1)).sum()), int(((y == 0) & (p == 0)).sum())
            fp, fn = int(((y == 0) & (p == 1)).sum()), int(((y == 1) & (p == 0)).sum())
            div = lambda a, b: a / b if b else 0.0
            acc, prec = div(tp + tn, len(y)), div(tp, tp + fp)
            rec = div(tp, tp + fn)
            f1 = div(2 * prec * rec, prec + rec)

            fig = go.Figure(go.Heatmap(
                z=[[fn, tp], [tn, fp]], x=["Prediksi Loyal", "Prediksi Berisiko"],
                y=["Aktual Churn", "Aktual Loyal"], colorscale=[[0, "#0f172a"], [1, C_BLUE]],
                showscale=False, text=[[fn, tp], [tn, fp]], texttemplate="%{text}",
                textfont=dict(size=15, color="#f8fafc"), xgap=3, ygap=3,
                hovertemplate="%{y} / %{x}: %{z}<extra></extra>"))
            fig.update_layout(height=190)
            fig.update_yaxes(autorange="reversed", showgrid=False)
            fig.update_xaxes(showgrid=False)
            show_chart(fig, "cm")

            st.markdown(f"""
            <div class="model-box">
                <strong>Model:</strong> {MODEL_NAME} &nbsp;|&nbsp; <strong>Horizon:</strong> {CHURN_HORIZON}<br>
                <strong>Accuracy:</strong> <code>{acc:.1%}</code> &nbsp;|&nbsp; <strong>Precision:</strong> <code>{prec:.1%}</code><br>
                <strong>Recall:</strong> <code>{rec:.1%}</code> &nbsp;|&nbsp; <strong>F1-Score:</strong> <code>{f1:.1%}</code><br>
                <span style="color:#64748b;font-size:0.72rem">n = {len(y):,} pelanggan. Jika file ini memuat data latih,
                angka bisa lebih optimistis daripada kinerja pada data uji.</span>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.info("Kolom target_churn dan status_churn_prediksi diperlukan untuk menghitung metrik model.")
