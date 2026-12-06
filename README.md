# Hotel Booking Demand — Data Analysis, Visualization & Interactive Dashboard

**Devixo Solutions | AI/ML Internship Program — Task 01**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?logo=pandas&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)
![License](https://img.shields.io/badge/License-MIT-green)

An end-to-end data-analysis project on a **real-world Hotel Booking Demand dataset**.
It walks through the full analytics workflow — loading, understanding, cleaning, exploratory
analysis, statistics, visualization, insight generation and documentation — and ships an
interactive **Streamlit dashboard** as a bonus.

---

## Links

| Resource | URL |
|----------|-----|
| **GitHub Repository** | <https://github.com/Iman-Vision/Task_01_Hotel_Booking_Analysis> |
| **Live Dashboard** | <https://task01-hotel-booking-analysis.streamlit.app> *(activates after cloud deployment)* |
| **Source Dataset** | <https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand> |

---

## Table of Contents

1. [Objective](#objective)
2. [Dataset](#dataset)
3. [Tech Stack](#tech-stack)
4. [Project Structure](#project-structure)
5. [Workflow](#workflow)
6. [Data Cleaning](#data-cleaning)
7. [Exploratory Analysis & Statistics](#exploratory-analysis--statistics)
8. [Key Insights](#key-insights)
9. [Visualizations](#visualizations)
10. [Interactive Dashboard](#interactive-dashboard)
11. [How to Run](#how-to-run)
12. [Deployment](#deployment)
13. [Report](#report)
14. [Author](#author)

---

## Objective

Perform a complete, professional data-analysis workflow and communicate the results clearly.
The analysis answers three business questions:

1. **Demand** — When and where is demand highest?
2. **Pricing** — How does the average daily rate (ADR) change across time and segments?
3. **Cancellations** — What drives bookings to be cancelled, and how can that be reduced?

---

## Dataset

### Source

- **Name:** Hotel Booking Demand
- **Author:** Nuno Antonio, Ana de Almeida, Luis Nunes (2019)
- **Source:** [Kaggle — Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)
- **Coverage:** Two hotels in Portugal (a **City Hotel** and a **Resort Hotel**), arrivals from
  **July 2015 to August 2017**.

### Shape

| Stage | Rows | Columns |
|-------|------|---------|
| Raw dataset | 119,390 | 32 |
| After cleaning | 86,631 | 34 |

Each row is **one booking**, recording the booking channel, guest composition, length of stay,
average daily rate, special requests, deposit type and the final reservation status
(completed or cancelled).

### Column Reference (grouped)

| Group | Columns |
|-------|---------|
| **Booking / timing** | `hotel`, `is_canceled`, `lead_time`, `arrival_date_year`, `arrival_date_month`, `arrival_date_week_number`, `arrival_date_day_of_month` |
| **Stay & guests** | `stays_in_weekend_nights`, `stays_in_week_nights`, `adults`, `children`, `babies`, `meal` |
| **Origin & channel** | `country`, `market_segment`, `distribution_channel`, `agent`, `company` |
| **Guest history** | `is_repeated_guest`, `previous_cancellations`, `previous_bookings_not_canceled` |
| **Rooms & requests** | `reserved_room_type`, `assigned_room_type`, `booking_changes`, `days_in_waiting_list`, `total_of_special_requests`, `required_car_parking_spaces` |
| **Pricing & policy** | `adr` (average daily rate), `deposit_type`, `customer_type` |
| **Outcome** | `reservation_status`, `reservation_status_date` |

---

## Tech Stack

- **Language:** Python 3.12
- **Notebook environment:** Jupyter Notebook (also runnable in Google Colab)
- **Dashboard:** Streamlit

| Library | Purpose |
|---------|---------|
| **Pandas** | Data loading, cleaning, manipulation, aggregation |
| **NumPy** | Numerical operations and calculations |
| **Matplotlib** | Base plotting engine for every chart |
| **Seaborn** | Statistical / advanced visualizations |
| **Streamlit** | Interactive dashboard (bonus task) |

---

## Project Structure

```
Task_01_AI_ML/
├── dataset/
│   ├── hotel_bookings.csv               # RAW dataset — never modified (evidence)
│   └── hotel_bookings_cleaned.csv       # CLEANED dataset — notebook output
├── notebook/
│   └── Task_01_Data_Analysis.ipynb      # full analysis notebook (executed, with outputs)
├── images/
│   ├── visualization_01..12_*.png       # 12 exported charts
│   └── screenshot_code/output_*.png     # code & output screenshots
├── report/
│   └── Task_01_Report.pdf               # professional PDF report (20 sections)
├── app/
│   └── app.py                           # Streamlit dashboard (bonus)
├── .streamlit/
│   └── config.toml                      # dashboard theme (read at repo root on deploy)
├── requirements.txt
├── README.md
└── .gitignore
```

> **Why two CSV files?** Keeping the raw file untouched proves exactly what the cleaning step did —
> anyone can compare `hotel_bookings.csv` (before) with `hotel_bookings_cleaned.csv` (after).

---

## Workflow

```
Dataset Selection → Data Loading → Data Understanding → Data Cleaning
→ Exploratory Data Analysis → Statistical Analysis → Data Visualization
→ Insights & Findings → Conclusion → Documentation → Deployment
```

The notebook is organised into numbered parts that follow this workflow:

| Part | Contents |
|------|----------|
| **Part 1 — Data Loading** | Import libraries, load the raw CSV, first look at shape/head/dtypes |
| **Part 2 — Data Understanding** | `info()`, missing values, duplicates, summary stats, unique values |
| **Part 3 — Data Cleaning** | Handle missing values, drop duplicates, fix dtypes, rename columns, remove invalid rows, engineer features |
| **Part 4 — EDA & Statistics** | Grouped analysis, correlations, distributions, descriptive statistics |
| **Part 5 — Visualization** | 12 charts covering the required chart types |
| **Part 6 — Insights & Conclusion** | 12 business insights, conclusions and recommendations |

---

## Data Cleaning

| Issue found | Action taken |
|-------------|--------------|
| Missing `children` (4 values) | Filled with `0`, cast to integer |
| Missing `country` (488 values) | Filled with `"Unknown"` |
| Missing `agent` (16,340 values) | Filled with `0` (means "no agent") |
| Missing `company` (112,593 values, 94.3%) | **Dropped** the column |
| `reservation_status_date` as text | Converted to **datetime** |
| Inconsistent / unclear names | **11 columns renamed** to clear snake_case names (e.g. `is_canceled → is_cancelled`, `adr → average_daily_rate`, `stays_in_week_nights → week_nights`) |
| Exact duplicate rows | Removed **32,001** duplicates |
| Invalid values | Removed 1 **negative ADR**, 166 **zero-guest** and **zero-night** bookings |
| `meal` = "Undefined" | Replaced with `"SC"` (both mean no meal package) |
| No length/party/date field | Engineered **`total_nights`**, **`total_guests`**, and **`arrival_date`** |

**Result:** 119,390 → **86,631 rows**, 32 → **34 columns**, zero missing values.

> **Outliers kept on purpose** — the 5,400 ADR and large-party bookings are genuine (if unusual)
> records and are not logically impossible, so they stay. Only the price-distribution chart clips
> the top end for readability.

---

## Exploratory Analysis & Statistics

### Descriptive statistics (cleaned data)

| Metric | Mean | Median | Std |
|--------|-----:|-------:|----:|
| Average Daily Rate (EUR) | 107.25 | 98.00 | 52.27 |
| Lead time (days) | 80.30 | 49.00 | 86.12 |
| Total nights | — | — | — |

### Selected group-level results

| Dimension | Result |
|-----------|--------|
| Cancellation rate (all bookings) | **27.69%** |
| Cancellation — City Hotel / Resort Hotel | **30.1%** / 23.5% |
| ADR — busiest month (August) / quietest (January) | **EUR 151.06** / EUR 70.18 |
| Deposit type — "Non Refund" cancellation rate | **94.70%** |
| Market segment — Online TA share | **59.11%** |
| Top guest origin — Portugal (PRT) | **31.0%** |
| Correlation — lead time ↔ cancellation | 0.184 |
| Correlation — total guests ↔ ADR | 0.404 |

### Cancellation rate by lead-time bucket

| Lead time | 0–7 days | 8–30 | 31–90 | 91–180 | 180+ |
|-----------|---------:|-----:|------:|-------:|-----:|
| Cancel rate | 8.42% | — | — | — | **39.74%** |

---

## Key Insights

1. **27.5% of all bookings are cancelled** — more than one in four.
2. **Lead time is the strongest cancellation driver**, rising from ~8% (booked 0–7 days ahead)
   to ~40% (booked 180+ days ahead).
3. **Strong price seasonality** — average ADR peaks in **August (~EUR 151)** and bottoms in
   **January (~EUR 70)**.
4. **Online Travel Agents generate ~59% of bookings** — a significant channel-dependency risk.
5. **The "Non Refund" paradox** — Non Refund bookings cancel at **~95%**, far above
   No Deposit bookings (~27%), suggesting these are often high-risk OTA reservations.
6. **City Hotels lead both demand (53,041 bookings) and cancellations (30.1%).**
7. **Cancellations are rising over time**, from ~20.4% (2015) to ~32.0% (2017).
8. **Longer stays do not guarantee higher value** — ADR is only weakly related to stay length.
9. **Special requests are a loyalty signal** — guests with more requests cancel less often.
10. **Deposit type is the single strongest categorical red flag** for cancellation.
11. **Repeat guests are rare but far more reliable** than first-time bookers.
12. **Reducing cancellations is the biggest lever** — it directly recovers lost room revenue.

> Full analysis, all 12 visualizations and every number are in the notebook and the PDF report.

---

## Visualizations

Twelve charts, all exported to `images/` and embedded in the report:

| # | Chart | Type |
|---|-------|------|
| 01 | ADR distribution | Histogram + KDE |
| 02 | Bookings by hotel type | Bar |
| 03 | Share by market segment | Donut / pie |
| 04 | Lead time vs ADR | Scatter |
| 05 | ADR by month | Line / bar (twin axis) |
| 06 | ADR spread by hotel | Box plot |
| 07 | Correlation matrix | Heatmap |
| 08 | Cancellations by customer type | Stacked count |
| 09 | Feature relationships | Pair plot |
| 10 | ADR by market segment | Violin |
| 11 | Cancellation by deposit type | Horizontal bar |
| 12 | Cancellation by lead-time bucket | Bar |

---

## Interactive Dashboard

A Streamlit dashboard that lets you explore the cleaned data live. Styled with an
espresso-and-champagne dark theme and a centered pill-style navigation bar.

- **Sidebar filters** — hotel type, market segment, arrival year, month range
- **5 KPI cards** — total bookings, cancellation rate, average daily rate, median lead time,
  average stay
- **Navigation bar (4 views)**:
  - **Overview** — bookings by hotel, market-segment share (donut), monthly bookings vs ADR
  - **Distributions** — ADR distribution, lead-time distribution, cancellations by customer type,
    ADR by market segment
  - **Relationships** — correlation heatmap, lead time vs ADR scatter, cancellation by lead-time
    bucket, cancellation by deposit type
  - **Insights** — the key findings, rendered as numbered cards

---

## How to Run

### 1. Clone & install

```bash
git clone https://github.com/Iman-Vision/Task_01_Hotel_Booking_Analysis.git
cd Task_01_Hotel_Booking_Analysis
pip install -r requirements.txt
```

### 2. Run the analysis notebook

```bash
jupyter notebook notebook/Task_01_Data_Analysis.ipynb
```

Run all cells top-to-bottom. The notebook regenerates `hotel_bookings_cleaned.csv` and every
figure in `images/`.

### 3. Launch the dashboard

```bash
streamlit run app/app.py
```

Then open the local URL shown in the terminal (default `http://localhost:8501`).

---

## Deployment

### GitHub

The repository is hosted at
**<https://github.com/Iman-Vision/Task_01_Hotel_Booking_Analysis>**.

### Streamlit Community Cloud

1. Go to <https://share.streamlit.io> and sign in with GitHub.
2. Click **Create app → Deploy a public app from GitHub**.
3. Fill in:
   - **Repository:** `Iman-Vision/Task_01_Hotel_Booking_Analysis`
   - **Branch:** `main`
   - **Main file path:** `app/app.py`
4. Click **Deploy** and wait for the build to finish.

---

## Report

The professional report — 20 sections with embedded charts and screenshots — is available at
[`report/Task_01_Report.pdf`](report/Task_01_Report.pdf).

---

## Author

- **Name:** Iman
- **Domain:** AI / Machine Learning
- **Program:** Devixo Solutions AI/ML Internship
- **Submission Date:** 2026-12-06

---

## License

Released under the **MIT License**. The dataset is provided by its original authors for
educational and research use.

---

*Build. Analyze. Learn. Create.*
