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
    page_title="Hotel Booking Demand Dashboard",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Hospitality palette: deep teal / sand-gold / terracotta on a navy canvas
NAVY, TEAL, DEEP = "#0F1E2A", "#2A9D8F", "#264653"
GOLD, SAND, CLAY, SAGE, MAUVE = "#E9C46A", "#F4A261", "#E76F51", "#8AB17D", "#B5838D"
CANVAS, MUTED = "#132433", "#9BA7A2"
MAIN, ACCENT, GREEN = TEAL, CLAY, SAGE
VIRIDIS = [DEEP, TEAL, SAGE, GOLD, SAND, CLAY, MAUVE, "#6D597A"]
DIV = LinearSegmentedColormap.from_list("teal_clay", [CLAY, "#F2EAE0", TEAL])

st.markdown(
    """
    <style>
      .stApp {
        background: radial-gradient(1200px 620px at 12% -12%, #17384A 0%, #102230 45%, #0B1721 100%);
      }
      section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #13303F 0%, #0E1F2B 100%);
        border-right: 1px solid rgba(42,157,143,0.28);
      }
      h1, h2, h3, h4 { color: #EAF1EF !important; letter-spacing: .3px; }
      p, label, span, li { color: #C7D3CF; }
      .hero {
        padding: 26px 30px; border-radius: 18px; margin-bottom: 18px;
        background: linear-gradient(120deg, rgba(42,157,143,.26), rgba(233,196,106,.14));
        border: 1px solid rgba(42,157,143,.38);
      }
      .hero h1 { margin: 0; font-size: 2rem; }
      .hero p  { margin: 6px 0 0 0; color: #C7D3CF; }
      div[data-testid="stMetric"] {
        background: rgba(42,157,143,.12);
        border: 1px solid rgba(42,157,143,.32);
        border-radius: 14px; padding: 14px 16px;
      }
      div[data-testid="stMetricValue"] { color: #EAF1EF; }
      div[data-testid="stMetricLabel"] { color: #9BA7A2 !important; }
      .insight {
        background: rgba(42,157,143,.10);
        border-left: 4px solid #2A9D8F;
        border-radius: 10px; padding: 12px 16px; margin-bottom: 10px;
      }
      .insight b { color: #E9C46A; }
      .stTabs [data-baseweb="tab-list"] { gap: 6px; }
      .stTabs [data-baseweb="tab"] { border-radius: 10px 10px 0 0; }
    </style>
    """,
    unsafe_allow_html=True,
)

sns.set_theme(style="dark", context="notebook")
sns.set_palette([TEAL, CLAY])
plt.rcParams.update({
    "figure.dpi": 110,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "font.size": 10,
    "figure.facecolor": CANVAS,
    "axes.facecolor": CANVAS,
    "savefig.facecolor": CANVAS,
    "axes.edgecolor": "#2E4A5C",
    "grid.color": "#22415A",
    "text.color": "#DDE6E3",
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.titlecolor": "#EAF1EF",
})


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
    df["country"] = df["country"].fillna(df["country"].mode()[0])
    df["agent"] = df["agent"].fillna(0).astype(int)
    df = df.drop(columns=[c for c in ["company"] if c in df.columns])
    df = df.drop_duplicates()
    df = df[(df["average_daily_rate"] >= 0) & (df["average_daily_rate"] <= 1000)]
    df = df[df["adults"] + df["children"] + df["babies"] > 0]
    df["total_nights"] = df["weekend_nights"] + df["week_nights"]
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
      <h1>🏨 Hotel Booking Demand — Analytics Dashboard</h1>
      <p>Devixo Solutions · AI/ML Internship · Task 01 — Python, Data Analysis &amp; Visualization</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# Sidebar filters
# --------------------------------------------------------------------------- #
st.sidebar.header("🔎 Filters")

hotels = sorted(df["hotel"].unique())
sel_hotel = st.sidebar.multiselect("Hotel Type", hotels, default=hotels)

segments = sorted(df["market_segment"].unique())
sel_seg = st.sidebar.multiselect("Market Segment", segments, default=segments)

years = sorted(df["arrival_year"].unique())
sel_year = st.sidebar.multiselect("Arrival Year", years, default=years)

months = st.sidebar.select_slider(
    "Month Range", options=MONTHS, value=("January", "December")
)

flt = df[
    df["hotel"].isin(sel_hotel)
    & df["market_segment"].isin(sel_seg)
    & df["arrival_year"].isin(sel_year)
    & df["arrival_month"].isin(MONTHS[MONTHS.index(months[0]): MONTHS.index(months[1]) + 1])
]

if flt.empty:
    st.warning("No records match the current filters. Please widen your selection.")
    st.stop()

st.sidebar.markdown("---")
st.sidebar.caption(f"Showing **{len(flt):,}** of **{len(df):,}** bookings")
st.sidebar.caption(f"Dataset: {df.shape[1]} columns")

# --------------------------------------------------------------------------- #
# KPIs
# --------------------------------------------------------------------------- #
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Bookings", f"{len(flt):,}")
c2.metric("Cancellation Rate", f"{flt['is_cancelled'].mean() * 100:.1f}%")
c3.metric("Avg Daily Rate", f"€{flt['average_daily_rate'].mean():.1f}")
c4.metric("Median Lead Time", f"{flt['lead_time'].median():.0f} d")
c5.metric("Avg Stay", f"{flt['total_nights'].mean():.1f} nights")

st.markdown("")

tabs = st.tabs(["📊 Overview", "📈 Distributions", "🔗 Relationships", "💡 Insights"])

# --------------------------------------------------------------------------- #
# Tab 1 - Overview
# --------------------------------------------------------------------------- #
with tabs[0]:
    left, right = st.columns(2)

    with left:
        st.subheader("Bookings by Hotel Type")
        counts = flt["hotel"].value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(counts.index, counts.values, color=[MAIN, ACCENT])
        ax.bar_label(bars, fmt="{:,.0f}", padding=3)
        ax.set_xlabel("Hotel Type"); ax.set_ylabel("Bookings")
        st.pyplot(fig, use_container_width=True)

    with right:
        st.subheader("Share of Bookings by Market Segment")
        seg = flt["market_segment"].value_counts()
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.pie(seg.values, labels=seg.index, autopct="%1.1f%%", startangle=90,
               colors=VIRIDIS[: len(seg)], textprops={"color": "#DDE6E3", "fontsize": 9},
               wedgeprops={"edgecolor": "#0B1721", "linewidth": 1.2})
        st.pyplot(fig, use_container_width=True)

    st.subheader("Monthly Bookings & Average Daily Rate")
    by_month = (flt.groupby("arrival_month")
                   .agg(bookings=("is_cancelled", "size"),
                        adr=("average_daily_rate", "mean"))
                   .reindex(MONTHS).dropna())
    fig, ax1 = plt.subplots(figsize=(11, 4.2))
    ax1.bar([m[:3] for m in by_month.index], by_month["bookings"], color=MAIN, alpha=0.8)
    ax1.set_ylabel("Bookings", color=MAIN)
    ax2 = ax1.twinx()
    ax2.plot([m[:3] for m in by_month.index], by_month["adr"], color=ACCENT, marker="o", lw=2.4)
    ax2.set_ylabel("Avg Daily Rate (EUR)", color=ACCENT)
    ax1.set_xlabel("Month")
    st.pyplot(fig, use_container_width=True)

    with st.expander("📋 Summary Statistics"):
        st.dataframe(flt.describe().T.round(2), use_container_width=True)

# --------------------------------------------------------------------------- #
# Tab 2 - Distributions
# --------------------------------------------------------------------------- #
with tabs[1]:
    left, right = st.columns(2)

    with left:
        st.subheader("Average Daily Rate Distribution")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(flt["average_daily_rate"], bins=45, kde=True, color=MAIN, ax=ax)
        ax.axvline(flt["average_daily_rate"].mean(), color=ACCENT, ls="--", lw=2, label="Mean")
        ax.axvline(flt["average_daily_rate"].median(), color=GREEN, ls="--", lw=2, label="Median")
        ax.legend(); ax.set_xlabel("ADR (EUR)")
        st.pyplot(fig, use_container_width=True)

    with right:
        st.subheader("Lead Time Distribution")
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(flt["lead_time"], bins=45, kde=True, color=ACCENT, ax=ax)
        ax.set_xlabel("Lead Time (days)")
        st.pyplot(fig, use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Cancellations by Customer Type")
        fig, ax = plt.subplots(figsize=(6, 4))
        order = flt["customer_type"].value_counts().index
        sns.countplot(data=flt, x="customer_type", order=order, hue="is_cancelled",
                      palette={0: MAIN, 1: ACCENT}, ax=ax)
        ax.legend(title="Cancelled", labels=["No", "Yes"])
        plt.setp(ax.get_xticklabels(), rotation=15)
        st.pyplot(fig, use_container_width=True)

    with right:
        st.subheader("ADR by Market Segment")
        fig, ax = plt.subplots(figsize=(6, 4))
        order = flt.groupby("market_segment")["average_daily_rate"].median().sort_values().index
        sns.violinplot(data=flt, x="market_segment", y="average_daily_rate", order=order,
                       hue="market_segment", palette=VIRIDIS[: len(order)],
                       legend=False, ax=ax)
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
        st.pyplot(fig, use_container_width=True)

# --------------------------------------------------------------------------- #
# Tab 3 - Relationships
# --------------------------------------------------------------------------- #
with tabs[2]:
    st.subheader("Correlation Heatmap")
    key_cols = ["is_cancelled", "lead_time", "average_daily_rate", "total_nights",
                "total_guests", "adults", "children", "booking_changes",
                "special_requests", "previous_cancellations", "days_in_waiting_list",
                "car_parking_spaces"]
    corr = flt[key_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap=DIV, vmin=-1, vmax=1,
                linewidths=0.5, annot_kws={"size": 8}, ax=ax)
    st.pyplot(fig, use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Lead Time vs ADR (by Cancellation)")
        s = flt.sample(min(4000, len(flt)), random_state=1)
        fig, ax = plt.subplots(figsize=(6, 4.2))
        sns.scatterplot(data=s, x="lead_time", y="average_daily_rate", hue="is_cancelled",
                        palette={0: MAIN, 1: ACCENT}, alpha=0.45, s=16, ax=ax)
        ax.legend(title="Cancelled", labels=["No", "Yes"])
        st.pyplot(fig, use_container_width=True)

    with right:
        st.subheader("Cancellation Rate by Lead-Time Bucket")
        bins = [-1, 7, 30, 90, 180, 10_000]
        labels = ["0-7", "8-30", "31-90", "91-180", "180+"]
        tmp = flt.assign(bucket=pd.cut(flt["lead_time"], bins=bins, labels=labels))
        cr = tmp.groupby("bucket", observed=True)["is_cancelled"].mean() * 100
        fig, ax = plt.subplots(figsize=(6, 4.2))
        bars = ax.bar(cr.index.astype(str), cr.values, color=MAIN)
        ax.bar_label(bars, fmt="%.1f%%", padding=3)
        ax.set_ylabel("Cancellation Rate (%)"); ax.set_xlabel("Lead Time (days)")
        st.pyplot(fig, use_container_width=True)

    st.subheader("Cancellation Rate by Deposit Type")
    cr2 = (flt.groupby("deposit_type")["is_cancelled"].mean() * 100).sort_values()
    fig, ax = plt.subplots(figsize=(9, 3.4))
    bars = ax.barh(cr2.index, cr2.values, color=[MAIN, SAND, ACCENT])
    ax.bar_label(bars, fmt="%.1f%%", padding=4)
    ax.set_xlim(0, 115); ax.set_xlabel("Cancellation Rate (%)")
    st.pyplot(fig, use_container_width=True)

# --------------------------------------------------------------------------- #
# Tab 4 - Insights
# --------------------------------------------------------------------------- #
with tabs[3]:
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
    for i, txt in enumerate(insights, 1):
        st.markdown(f'<div class="insight"><b>{i}.</b> {txt}</div>', unsafe_allow_html=True)

st.markdown("---")
st.caption("Built with Streamlit · Dataset: Hotel Booking Demand (Kaggle) · Devixo Solutions AI/ML Internship — Task 01")
