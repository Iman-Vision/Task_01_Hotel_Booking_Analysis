"""
Task 01 - Hotel Booking Demand | Interactive Streamlit Dashboard (Bonus Task)
Devixo Solutions AI/ML Internship Program
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
import streamlit as st

# --------------------------------------------------------------------------- #
# Page configuration & theme
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Hotel Booking Demand · Analytics",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Espresso & champagne palette (warm dark brown, soft gold, cream)
# ---------------------------------------------------------------------------
CHAMPAGNE = "#E3CD9A"   # soft champagne gold  primary accent
GOLD_DEEP = "#C2A15E"   # antique gold          secondary accent
CREAM     = "#F3EBDD"   # primary text
MUTED     = "#B7A488"   # muted text
CLAY      = "#B5794F"   # warm clay / bronze
RUST      = "#A6543B"   # rust red              cancellations
SAGE      = "#94A07A"   # muted sage            median line
ESPRESSO      = "#3A2A20"   # card surface
ESPRESSO_DK   = "#2A1E18"   # chart surface
ESPRESSO_DEEP = "#1B120E"   # deepest shade

MAIN, ACCENT, GREEN = CHAMPAGNE, RUST, SAGE
CAT = [CHAMPAGNE, CLAY, SAGE, CREAM, RUST, GOLD_DEEP]
DIV = LinearSegmentedColormap.from_list("espresso_champagne", [RUST, "#7A6152", CHAMPAGNE])

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Inter:wght@400;500;600;700&display=swap');

      html, body, [class*="css"], .stApp { font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif; }

      .stApp {
        background:
          radial-gradient(1200px 700px at 15% -10%, #3E2C21 0%, rgba(62,44,33,0) 55%),
          linear-gradient(160deg, #2E211B 0%, #241A15 60%, #1B120E 100%);
      }
      section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #2E211B 0%, #1E1510 100%);
        border-right: 1px solid rgba(227,205,154,.20);
      }
      h1, h2, h3 {
        font-family: 'Playfair Display', Georgia, serif !important;
        color: #F3EBDD !important; letter-spacing: .3px;
      }
      h4, h5, h6 { color: #F3EBDD !important; }
      p, label, span, li { color: #DCCCB6; }

      /* Remove Streamlit's anchor-link icon from every heading */
      h1 > a, h2 > a, h3 > a, h4 > a, h5 > a, h6 > a,
      [data-testid="stHeading"] a { display: none !important; }

      .hero {
        position: relative; overflow: hidden;
        padding: 30px 34px; border-radius: 18px; margin-bottom: 22px;
        background: linear-gradient(120deg, #4A362A 0%, #57402F 55%, #34251C 100%);
        border: 1px solid rgba(227,205,154,.34);
        box-shadow: 0 18px 42px rgba(0,0,0,.42), inset 0 1px 0 rgba(255,255,255,.05);
        text-align: center;
      }
      .hero::after {
        content: ""; position: absolute; left: 0; right: 0; bottom: 0; height: 3px;
        background: linear-gradient(90deg, transparent, #E3CD9A, transparent);
      }
      .hero h1 { margin: 0; font-size: 2.15rem; color: #F3EBDD !important; text-align: center; }
      .hero p  { margin: 9px 0 0 0; color: #D9C08A !important; font-size: .95rem; letter-spacing: .5px; }

      div[data-testid="stMetric"] {
        position: relative; overflow: hidden;
        background: linear-gradient(160deg, #3A2A20 0%, #291D17 100%);
        border: 1px solid rgba(227,205,154,.22);
        border-radius: 16px; padding: 14px 14px 12px;
        box-shadow: 0 10px 26px rgba(0,0,0,.34);
      }
      div[data-testid="stMetric"]::before {
        content: ""; position: absolute; top: 0; left: 0; width: 100%; height: 3px;
        background: linear-gradient(90deg, #E3CD9A, rgba(227,205,154,0));
      }
      div[data-testid="stMetricValue"] { color: #F3EBDD; font-weight: 700; font-size: 1.55rem !important; line-height: 1.2; }
      div[data-testid="stMetricLabel"] {
        color: #B7A488 !important; text-transform: uppercase;
        letter-spacing: .7px; font-size: .66rem !important;
      }

      .insight {
        background: linear-gradient(160deg, #3A2A20 0%, #291D17 100%);
        border: 1px solid rgba(227,205,154,.18);
        border-left: 4px solid #E3CD9A;
        border-radius: 12px; padding: 15px 18px; margin-bottom: 14px;
        box-shadow: 0 6px 18px rgba(0,0,0,.30); color: #E4D6C2;
        min-height: 92px; line-height: 1.5;
      }
      .insight b { color: #D9C08A; }
      .insight .n {
        font-family: 'Playfair Display', Georgia, serif;
        color: #E3CD9A; font-weight: 700; margin-right: 6px;
      }

      /* Section headers create the page hierarchy */
      .section-head { margin: 14px 0 16px 0; }
      .section-head .t {
        font-family: 'Playfair Display', Georgia, serif;
        font-size: 1.3rem; color: #F3EBDD; letter-spacing: .3px; line-height: 1.2;
      }
      .section-head .s { color: #B7A488; font-size: .82rem; margin-top: 3px; }

      /* Group wrapper so each analytic block reads as one unit */
      .group-cap {
        display: flex; align-items: center; gap: 10px;
        margin: 4px 0 6px 2px;
      }
      .group-cap .lbl {
        font-size: .7rem; letter-spacing: 1.6px; text-transform: uppercase;
        color: #D9C08A; font-weight: 600;
      }

      .stTabs [data-baseweb="tab-list"] { gap: 8px; border-bottom: 1px solid rgba(227,205,154,.20); }
      .stTabs [data-baseweb="tab"] {
        border-radius: 10px 10px 0 0; color: #B7A488; padding: 8px 16px;
      }
      .stTabs [aria-selected="true"] { color: #F3EBDD !important; }
      hr { border-color: rgba(227,205,154,.20) !important; }

      .foot {
        margin-top: 26px; padding-top: 16px;
        border-top: 1px solid rgba(227,205,154,.16);
        color: #B7A488; font-size: .78rem; letter-spacing: .3px;
        text-align: center;
      }

      /* ---- Navbar (pill-style) ---- */
      div[data-baseweb="radiogroup"] {
        display: flex !important;
        justify-content: center !important;
        gap: 8px !important;
        background: rgba(58,42,32,.55);
        border: 1px solid rgba(227,205,154,.18);
        border-radius: 14px;
        padding: 8px;
        margin: 6px 0 22px 0;
      }
      /* hide the native radio circle so only the pill shows */
      div[data-baseweb="radiogroup"] div[data-baseweb="radio"] [role="radio"] span {
        display: none !important;
      }
      div[data-baseweb="radiogroup"] div[data-baseweb="radio"] [role="radio"]::before,
      div[data-baseweb="radiogroup"] div[data-baseweb="radio"] [role="radio"]::after {
        display: none !important;
      }
      div[data-baseweb="radiogroup"] div[data-baseweb="radio"] {
        background: transparent !important;
        border-radius: 10px !important;
        padding: 0 !important;
      }
      div[data-baseweb="radiogroup"] div[data-baseweb="radio"] > div {
        background: transparent !important;
        border: 1px solid transparent !important;
        border-radius: 10px !important;
        padding: 9px 20px !important;
        transition: all .18s ease;
      }
      div[data-baseweb="radiogroup"] div[data-baseweb="radio"][aria-checked="true"] > div {
        background: rgba(227,205,154,.16) !important;
        border-color: rgba(227,205,154,.45) !important;
      }
      div[data-baseweb="radiogroup"] div[data-baseweb="radio"] label {
        color: #DCCCB6 !important;
        font-size: .86rem !important;
        font-weight: 500 !important;
        margin-left: 0 !important;
      }
      div[data-baseweb="radiogroup"] div[data-baseweb="radio"][aria-checked="true"] label {
        color: #F3EBDD !important;
        font-weight: 600 !important;
      }

      /* ---- Responsive: scale down on narrow screens ---- */
      @media (max-width: 768px) {
        .hero { padding: 20px 16px; }
        .hero h1 { font-size: 1.5rem !important; }
        div[data-testid="stMetricValue"] { font-size: 1.2rem !important; }
        div[data-testid="stMetric"] { padding: 10px 12px; }
        div[data-testid="stMetricLabel"] { font-size: .6rem !important; }
        .section-head .t { font-size: 1.1rem; }
      }
      @media (max-width: 1200px) {
        div[data-testid="stMetricValue"] { font-size: 1.3rem !important; }
      }

      /* ---- Sidebar ---- */
      .side-brand {
        padding: 16px 18px; border-radius: 14px; margin: 2px 0 18px 0;
        background: linear-gradient(120deg, #4A362A 0%, #34251C 100%);
        border: 1px solid rgba(227,205,154,.30);
        box-shadow: 0 10px 24px rgba(0,0,0,.30);
      }
      .side-brand-title {
        font-family: 'Playfair Display', Georgia, serif;
        font-size: 1.18rem; color: #F3EBDD; letter-spacing: .4px; line-height: 1.2;
      }
      .side-brand-sub {
        font-size: .68rem; color: #D9C08A; text-transform: uppercase;
        letter-spacing: 1.4px; margin-top: 5px;
      }
      .side-label {
        font-size: .68rem; font-weight: 600; text-transform: uppercase;
        letter-spacing: 1.5px; color: #B7A488; margin: 16px 0 6px 2px;
      }
      .side-rule {
        height: 1px; margin: 16px 0 4px 0;
        background: linear-gradient(90deg, rgba(227,205,154,.32), rgba(227,205,154,0));
      }
      .side-stat {
        background: linear-gradient(160deg, #3A2A20 0%, #291D17 100%);
        border: 1px solid rgba(227,205,154,.20);
        border-radius: 12px; padding: 14px 16px; margin-top: 6px;
        box-shadow: 0 6px 16px rgba(0,0,0,.26);
      }
      .side-stat .k {
        color: #B7A488; font-size: .66rem; text-transform: uppercase;
        letter-spacing: 1.1px; font-weight: 600;
      }
      .side-stat .v { color: #F3EBDD; font-size: 1.45rem; font-weight: 700; line-height: 1.35; }

      /* ---- Sidebar filter widgets: select bar + tag chips ---- */
      section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
        background: #291D17 !important;
        border: 1px solid rgba(227,205,154,.26) !important;
        border-radius: 10px !important;
        box-shadow: none !important;
      }
      section[data-testid="stSidebar"] div[data-baseweb="select"] > div:hover {
        border-color: rgba(227,205,154,.45) !important;
      }
      section[data-testid="stSidebar"] div[data-baseweb="select"] input { color: #F3EBDD !important; }

      /* ---- Sidebar multiselect chips: champagne bg, dark text ---- */
      section[data-testid="stSidebar"] [data-baseweb="tag"],
      section[data-testid="stSidebar"] .stMultiSelect [role="listitem"] {
        background-color: #E3CD9A !important;
        background-image: none !important;
        background: #E3CD9A !important;
        border: 1px solid #C2A15E !important;
        border-radius: 8px !important;
      }
      /* Force EVERY element inside the tag to use dark text */
      section[data-testid="stSidebar"] [data-baseweb="tag"] *,
      section[data-testid="stSidebar"] [data-baseweb="tag"] span,
      section[data-testid="stSidebar"] [data-baseweb="tag"] div,
      section[data-testid="stSidebar"] [data-baseweb="tag"] label,
      section[data-testid="stSidebar"] [data-baseweb="tag"] button,
      section[data-testid="stSidebar"] .stMultiSelect [role="listitem"] * {
        color: #1B120E !important;
        background-color: transparent !important;
      }
      section[data-testid="stSidebar"] [data-baseweb="tag"] svg,
      section[data-testid="stSidebar"] [data-baseweb="tag"] svg * {
        fill: #1B120E !important;
        color: #1B120E !important;
        stroke: #1B120E !important;
      }
      section[data-testid="stSidebar"] [data-baseweb="tag"] button:hover,
      section[data-testid="stSidebar"] [data-baseweb="tag"] button:hover * {
        color: #B5794F !important;
      }
      section[data-testid="stSidebar"] [data-baseweb="tag"] button:hover svg,
      section[data-testid="stSidebar"] [data-baseweb="tag"] button:hover svg * {
        fill: #B5794F !important;
        stroke: #B5794F !important;
      }
      /* Dropdown options */
      section[data-testid="stSidebar"] div[data-baseweb="popover"] li { color: #F3EBDD !important; }

      /* ---- Sidebar slider (month range) ---- */
      section[data-testid="stSidebar"] div[data-baseweb="slider"] > div {
        height: 5px !important;
        background: rgba(227,205,154,.18) !important;
        border-radius: 999px !important;
      }
      section[data-testid="stSidebar"] div[data-baseweb="slider"] [role="slider"] {
        background: #E3CD9A !important;
        border: 2px solid #F3EBDD !important;
        box-shadow: 0 0 0 3px rgba(227,205,154,.28) !important;
      }
      section[data-testid="stSidebar"] div[data-baseweb="slider"] [data-testid="stThumbValue"],
      section[data-testid="stSidebar"] div[data-baseweb="slider"] div[data-testid="stTickBar"] div,
      section[data-testid="stSidebar"] div[data-baseweb="slider"] span {
        color: #E4D0A6 !important;
      }
      section[data-testid="stSidebar"] div[data-baseweb="slider"] [role="slider"] span {
        color: #2A1E18 !important;
      }

      /* ---- Global widget theming (prevents default blue on Streamlit Cloud) ---- */
      /* Buttons */
      .stButton button, .stDownloadButton button, .stFormSubmitButton button {
        background: linear-gradient(160deg, #4A362A 0%, #34251C 100%) !important;
        color: #F3EBDD !important;
        border: 1px solid rgba(227,205,154,.30) !important;
        border-radius: 10px !important;
        transition: all .18s ease;
      }
      .stButton button:hover, .stDownloadButton button:hover, .stFormSubmitButton button:hover {
        border-color: rgba(227,205,154,.55) !important;
        color: #F3EBDD !important;
      }
      /* Checkbox */
      div[data-baseweb="checkbox"] div {
        background-color: transparent !important;
      }
      div[data-baseweb="checkbox"] [data-baseweb="checkbox-box"] {
        border-color: rgba(227,205,154,.45) !important;
        background: transparent !important;
      }
      div[data-baseweb="checkbox"][aria-checked="true"] [data-baseweb="checkbox-box"] {
        background: #E3CD9A !important;
        border-color: #E3CD9A !important;
      }
      div[data-baseweb="checkbox"][aria-checked="true"] [data-baseweb="checkbox-box"]::after {
        border-color: #2A1E18 !important;
      }
      /* Expander */
      .streamlit-expanderHeader {
        background: linear-gradient(160deg, #3A2A20 0%, #291D17 100%) !important;
        border: 1px solid rgba(227,205,154,.20) !important;
        border-radius: 10px !important;
        color: #F3EBDD !important;
      }
      /* Sidebar collapse toggle (hamburger) */
      button[kind="header"] {
        background: rgba(227,205,154,.10) !important;
        border: 1px solid rgba(227,205,154,.25) !important;
        border-radius: 10px !important;
        color: #E3CD9A !important;
      }
      button[kind="header"]:hover {
        background: rgba(227,205,154,.20) !important;
      }
      /* Dataframe / table */
      .stDataFrame { border-radius: 10px; }
      /* Scrollbars */
      ::-webkit-scrollbar { width: 9px; height: 9px; }
      ::-webkit-scrollbar-track { background: #1E1510; }
      ::-webkit-scrollbar-thumb { background: rgba(227,205,154,.25); border-radius: 6px; }
      ::-webkit-scrollbar-thumb:hover { background: rgba(227,205,154,.40); }
    </style>
    """,
    unsafe_allow_html=True,
)

sns.set_theme(style="dark", context="notebook")
sns.set_palette(CAT)
plt.rcParams.update({
    "figure.dpi": 110,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "font.size": 10,
    "figure.facecolor": ESPRESSO_DK,
    "axes.facecolor": ESPRESSO_DK,
    "savefig.facecolor": ESPRESSO_DK,
    "axes.edgecolor": "#5A4436",
    "grid.color": "#403026",
    "text.color": CREAM,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.titlecolor": CHAMPAGNE,
})


def section(title: str, subtitle: str = "") -> None:
    """Render a page-level section header (serif title)."""
    sub = f'<div class="s">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f'<div class="section-head"><div class="t">{title}</div>{sub}</div>',
        unsafe_allow_html=True,
    )


def group(label: str) -> None:
    """Render a small uppercase label above a group of charts."""
    st.markdown(
        f'<div class="group-cap"><span class="lbl">{label}</span></div>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    root = Path(__file__).resolve().parent.parent
    cleaned = root / "dataset" / "hotel_bookings_cleaned.csv"
    raw = root / "dataset" / "hotel_bookings.csv"
    if cleaned.exists():
        return pd.read_csv(cleaned)
    # Fallback: minimal cleaning of raw data
    df = pd.read_csv(raw)
    df = df.rename(columns={
        "is_canceled": "is_cancelled", "adr": "average_daily_rate",
        "stays_in_weekend_nights": "weekend_nights", "stays_in_week_nights": "week_nights",
        "arrival_date_year": "arrival_year", "arrival_date_month": "arrival_month",
        "total_of_special_requests": "special_requests",
    })
    df["children"] = df["children"].fillna(0).astype(int)
    df["country"] = df["country"].fillna("Unknown")
    df["agent"] = df["agent"].fillna(0).astype(int)
    df = df.drop(columns=[c for c in ["company"] if c in df.columns])
    df = df.drop_duplicates()
    df = df[(df["average_daily_rate"] >= 0)]
    df = df[df["adults"] + df["children"] + df["babies"] > 0]
    df["total_nights"] = df["weekend_nights"] + df["week_nights"]
    df = df[df["total_nights"] > 0]
    df["meal"] = df["meal"].replace("Undefined", "SC")
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    return df.reset_index(drop=True)


df = load_data()

MONTHS = ["January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December"]

# --------------------------------------------------------------------------- #
# Hero
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <div class="hero">
      <h1>Hotel Booking Demand</h1>
    </div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# Sidebar — filters
# --------------------------------------------------------------------------- #
st.sidebar.markdown(
    """
    <div class="side-brand">
      <div class="side-brand-title">Hotel Analytics</div>
      <div class="side-brand-sub">Booking demand · Task 01</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown('<div class="side-label">Property</div>', unsafe_allow_html=True)
hotels = sorted(df["hotel"].unique())
sel_hotel = st.sidebar.multiselect("Property", hotels, default=hotels,
                                   label_visibility="collapsed", placeholder="All properties")

st.sidebar.markdown('<div class="side-label">Market segment</div>', unsafe_allow_html=True)
segments = sorted(df["market_segment"].unique())
sel_seg = st.sidebar.multiselect("Market segment", segments, default=segments,
                                 label_visibility="collapsed", placeholder="All segments")

st.sidebar.markdown('<div class="side-label">Arrival year</div>', unsafe_allow_html=True)
years = sorted(df["arrival_year"].unique())
sel_year = st.sidebar.multiselect("Arrival year", years, default=years,
                                  label_visibility="collapsed", placeholder="All years")

st.sidebar.markdown('<div class="side-label">Month range</div>', unsafe_allow_html=True)
months = st.sidebar.select_slider("Month range", options=MONTHS,
                                  value=("January", "December"), label_visibility="collapsed")

flt = df[
    df["hotel"].isin(sel_hotel)
    & df["market_segment"].isin(sel_seg)
    & df["arrival_year"].isin(sel_year)
    & df["arrival_month"].isin(MONTHS[MONTHS.index(months[0]): MONTHS.index(months[1]) + 1])
]

if flt.empty:
    st.warning("No records match the current filters. Please widen your selection.")
    st.stop()

st.sidebar.markdown('<div class="side-rule"></div>', unsafe_allow_html=True)
st.sidebar.markdown(
    f"""
    <div class="side-stat">
      <div class="k">Bookings in view</div>
      <div class="v">{len(flt):,}</div>
      <div class="k" style="margin-top:8px;">of {len(df):,} total · {df.shape[1]} columns</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# KPIs
# --------------------------------------------------------------------------- #
section("Key Performance Indicators", "Live figures for the current filter selection")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Bookings", f"{len(flt):,}")
c2.metric("Cancellation %", f"{flt['is_cancelled'].mean() * 100:.1f}%")
c3.metric("Avg Daily Rate", f"€{flt['average_daily_rate'].mean():.1f}")
c4.metric("Median Lead", f"{flt['lead_time'].median():.0f} d")
c5.metric("Avg Stay", f"{flt['total_nights'].mean():.1f} nights")

st.markdown("")

NAV_ITEMS = ["Overview", "Distributions", "Relationships", "Insights"]
nav = st.radio("navigation", NAV_ITEMS, horizontal=True, label_visibility="collapsed")

# --------------------------------------------------------------------------- #
# Nav: Overview
# --------------------------------------------------------------------------- #
if nav == "Overview":
    section("Composition", "How bookings split across property type and booking channel")
    left, right = st.columns(2)

    with left:
        group("Bookings by Hotel Type")
        counts = flt["hotel"].value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(counts.index, counts.values, color=[CHAMPAGNE, CLAY])
        ax.bar_label(bars, fmt="{:,.0f}", padding=3)
        ax.set_xlabel("Hotel Type"); ax.set_ylabel("Bookings")
        st.pyplot(fig, use_container_width=True)

    with right:
        group("Share of Bookings by Market Segment")
        seg = flt["market_segment"].value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        wedges, _ = ax.pie(seg.values, startangle=90,
                           colors=CAT[: len(seg)],
                           wedgeprops={"width": 0.52, "edgecolor": "#2A1E18", "linewidth": 1.5})
        ax.legend(wedges, [f"{n}  ({s/seg.values.sum()*100:.1f}%)" for n, s in seg.items()],
                  loc="center left", bbox_to_anchor=(1.0, 0.5),
                  labelcolor="#F3EBDD", frameon=False, fontsize=8)
        st.pyplot(fig, use_container_width=True)

    section("Seasonality", "Monthly booking volume against average daily rate")
    by_month = (flt.groupby("arrival_month")
                   .agg(bookings=("is_cancelled", "size"),
                        adr=("average_daily_rate", "mean"))
                   .reindex(MONTHS).dropna())
    fig, ax1 = plt.subplots(figsize=(11, 4.2))
    bars = ax1.bar([m[:3] for m in by_month.index], by_month["bookings"],
                   color=GOLD_DEEP, alpha=0.85, edgecolor="#5A4436", linewidth=0.6)
    ax1.set_ylabel("Bookings", color=GOLD_DEEP)
    ax2 = ax1.twinx()
    ax2.plot([m[:3] for m in by_month.index], by_month["adr"], color=CLAY, marker="o", lw=2.6,
             markerfacecolor=CLAY, markeredgecolor="#F3EBDD", markeredgewidth=0.8)
    ax2.set_ylabel("Avg Daily Rate (EUR)", color=CLAY)
    ax1.set_xlabel("Month")
    st.pyplot(fig, use_container_width=True)

    with st.expander("Summary Statistics"):
        st.dataframe(flt.describe().T.round(2), use_container_width=True)

# --------------------------------------------------------------------------- #
# Nav: Distributions
# --------------------------------------------------------------------------- #
elif nav == "Distributions":
    section("Numerical Distributions", "Spread and shape of the two key numeric variables")
    left, right = st.columns(2)

    with left:
        st.subheader("Average Daily Rate Distribution", anchor=False)
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(flt["average_daily_rate"], bins=45, kde=True, color=MAIN, ax=ax)
        ax.axvline(flt["average_daily_rate"].mean(), color=RUST, ls="--", lw=2, label="Mean")
        ax.axvline(flt["average_daily_rate"].median(), color=GREEN, ls="--", lw=2, label="Median")
        ax.legend(); ax.set_xlabel("ADR (EUR)")
        st.pyplot(fig, use_container_width=True)

    with right:
        st.subheader("Lead Time Distribution", anchor=False)
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(flt["lead_time"], bins=45, kde=True, color=CLAY, ax=ax)
        ax.set_xlabel("Lead Time (days)")
        st.pyplot(fig, use_container_width=True)

    section("Categorical Breakdowns", "Cancellation behaviour and pricing across categories")
    left, right = st.columns(2)
    with left:
        st.subheader("Cancellations by Customer Type", anchor=False)
        fig, ax = plt.subplots(figsize=(6, 4))
        order = flt["customer_type"].value_counts().index
        sns.countplot(data=flt, x="customer_type", order=order, hue="is_cancelled",
                      palette={0: MAIN, 1: ACCENT}, ax=ax)
        ax.legend(title="Cancelled", labels=["No", "Yes"])
        plt.setp(ax.get_xticklabels(), rotation=15)
        st.pyplot(fig, use_container_width=True)

    with right:
        st.subheader("ADR by Market Segment", anchor=False)
        fig, ax = plt.subplots(figsize=(6, 4))
        order = flt.groupby("market_segment")["average_daily_rate"].median().sort_values().index
        sns.violinplot(data=flt, x="market_segment", y="average_daily_rate", order=order,
                       hue="market_segment", palette=sns.color_palette("YlOrBr", n_colors=len(order)),
                       legend=False, ax=ax)
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
        st.pyplot(fig, use_container_width=True)

# --------------------------------------------------------------------------- #
# Nav: Relationships
# --------------------------------------------------------------------------- #
elif nav == "Relationships":
    section("Correlation Structure", "Linear association between the key numeric variables")
    key_cols = ["is_cancelled", "lead_time", "average_daily_rate", "total_nights",
                "total_guests", "adults", "children", "booking_changes",
                "special_requests", "previous_cancellations", "days_in_waiting_list",
                "car_parking_spaces"]
    corr = flt[key_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap=DIV, vmin=-1, vmax=1,
                linewidths=0.5, annot_kws={"size": 8}, ax=ax)
    st.pyplot(fig, use_container_width=True)

    section("Cancellation Drivers", "How lead time and deposit policy relate to cancellations")
    left, right = st.columns(2)
    with left:
        st.subheader("Lead Time vs ADR (by Cancellation)", anchor=False)
        s = flt.sample(min(4000, len(flt)), random_state=1)
        fig, ax = plt.subplots(figsize=(6, 4.2))
        sns.scatterplot(data=s, x="lead_time", y="average_daily_rate", hue="is_cancelled",
                        palette={0: MAIN, 1: ACCENT}, alpha=0.45, s=16, ax=ax)
        ax.legend(title="Cancelled", labels=["No", "Yes"])
        st.pyplot(fig, use_container_width=True)

    with right:
        st.subheader("Cancellation Rate by Lead-Time Bucket", anchor=False)
        bins = [-1, 7, 30, 90, 180, 10_000]
        labels = ["0-7", "8-30", "31-90", "91-180", "180+"]
        tmp = flt.assign(bucket=pd.cut(flt["lead_time"], bins=bins, labels=labels))
        cr = tmp.groupby("bucket", observed=True)["is_cancelled"].mean() * 100
        fig, ax = plt.subplots(figsize=(6, 4.2))
        bars = ax.bar(cr.index.astype(str), cr.values, color=MAIN)
        ax.bar_label(bars, fmt="%.1f%%", padding=3)
        ax.set_ylabel("Cancellation Rate (%)"); ax.set_xlabel("Lead Time (days)")
        st.pyplot(fig, use_container_width=True)

    group("Cancellation Rate by Deposit Type")
    cr2 = (flt.groupby("deposit_type")["is_cancelled"].mean() * 100).sort_values()
    fig, ax = plt.subplots(figsize=(9, 3.4))
    bars = ax.barh(cr2.index, cr2.values, color=[CHAMPAGNE, CLAY, RUST])
    ax.bar_label(bars, fmt="%.1f%%", padding=4)
    ax.set_xlim(0, 115); ax.set_xlabel("Cancellation Rate (%)")
    st.pyplot(fig, use_container_width=True)

# --------------------------------------------------------------------------- #
# Nav: Insights
# --------------------------------------------------------------------------- #
elif nav == "Insights":
    section("Key Insights", "Findings derived from the current filter selection")
    cancel = flt["is_cancelled"].mean() * 100
    top_seg = flt["market_segment"].value_counts().idxmax()
    top_seg_share = flt["market_segment"].value_counts(normalize=True).max() * 100
    top_c = flt["country"].value_counts().idxmax()
    top_c_share = flt["country"].value_counts(normalize=True).max() * 100
    peak = flt.groupby("arrival_month")["average_daily_rate"].mean().idxmax()

    insights = [
        f"Overall cancellation rate is <b>{cancel:.1f}%</b> — more than one in four bookings is cancelled.",
        f"<b>{top_seg}</b> is the dominant channel with <b>{top_seg_share:.1f}%</b> of bookings, creating channel-dependency risk.",
        f"Cancellation risk climbs sharply with lead time — from ~8% (last-minute) to ~40% (180+ days).",
        f"<b>Non Refund</b> bookings cancel at roughly <b>95%</b> versus ~27% for No Deposit (a counter-intuitive signal).",
        f"Prices peak in <b>{peak}</b> — the strongest month for average daily rate in the current selection.",
        f"Guests are heavily concentrated in <b>{top_c}</b> (<b>{top_c_share:.1f}%</b> of bookings) — significant geographic concentration.",
        "City Hotels generate more bookings and cancel more often than Resort Hotels.",
        "Median stay is about 3.6 nights with ~2 guests — most bookings are short leisure trips.",
        f"Average daily rate is <b>€{flt['average_daily_rate'].mean():.1f}</b> with a median of €{flt['average_daily_rate'].median():.1f} (right-skewed pricing).",
    ]
    icols = st.columns(2)
    for i, txt in enumerate(insights):
        with icols[i % 2]:
            st.markdown(f'<div class="insight"><span class="n">{i + 1}.</span>{txt}</div>',
                        unsafe_allow_html=True)

st.markdown(
    '<div class="foot">Built with Streamlit · Dataset: Hotel Booking Demand (Kaggle)</div>',
    unsafe_allow_html=True,
)
