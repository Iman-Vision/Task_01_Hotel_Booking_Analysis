# Task 01 — Python Programming, Data Analysis & Visualization

**Devixo Solutions | AI/ML Internship Program**

An end-to-end exploratory data analysis (EDA) and visualization project on a real-world
**Hotel Booking Demand** dataset, built with Python, Pandas, NumPy, Matplotlib and Seaborn —
plus an optional interactive **Streamlit** dashboard.

---

## Links

- **GitHub Repository:** <https://github.com/Iman-Vision/Task_01_Hotel_Booking_Analysis>
- **Live Dashboard (Streamlit Cloud):** <https://task01-hotel-booking-analysis.streamlit.app> *(available after deployment)*

---

## Project Objective

Perform a complete data-analysis workflow — load, understand, clean, analyse, visualize and
interpret a real dataset — and communicate the results professionally. The analysis focuses on
understanding **demand patterns, pricing behaviour and the drivers of booking cancellations**.

## Dataset Source

- **Name:** Hotel Booking Demand
- **Source:** [Kaggle — Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)
- **Original authors:** Nuno Antonio, Ana de Almeida, Luis Nunes (2019)

## Dataset Description

Booking records for a **City Hotel** and a **Resort Hotel** in Portugal, covering arrivals from
July 2015 to August 2017. Each row is one booking and records the booking channel, guest
composition, stay length, average daily rate, special requests, deposit type and the final
reservation status (completed or cancelled).

| Stage | Rows | Columns |
|-------|------|---------|
| Raw dataset | 119,390 | 32 |
| After cleaning | 87,202 | 33 |

## Technologies Used

- **Language:** Python 3.12
- **Environment:** Jupyter Notebook (also runnable in Google Colab)
- **Dashboard:** Streamlit

## Libraries Used

| Library | Purpose |
|---------|---------|
| Pandas | Data loading, cleaning, manipulation and analysis |
| NumPy | Numerical operations and calculations |
| Matplotlib | Base plotting engine for all charts |
| Seaborn | Statistical and advanced visualizations |
| Streamlit | Interactive dashboard (bonus task) |

## Project Workflow

```
Dataset Selection -> Data Loading -> Data Understanding -> Data Cleaning
-> Exploratory Data Analysis -> Statistical Analysis -> Data Visualization
-> Insights & Findings -> Conclusion -> Documentation
```

## Cleaning Summary

| Issue | Action |
|-------|--------|
| Missing values | `children` → 0, `country` → mode, `agent` → 0, `company` → dropped (94.3% missing) |
| Duplicate records | Removed 32,020 exact duplicates |
| Data types | Converted `reservation_status_date` to datetime; counts to integers |
| Column names | Renamed 11 columns to clear, consistent names |
| Invalid values | Removed 1 negative ADR, 1 extreme ADR (5400), 166 zero-guest bookings |
| New features | Added `total_nights` and `total_guests` |

## Major Findings

- **27.5%** of all bookings are cancelled — more than one in four.
- **Lead time** is the strongest cancellation driver, rising from ~8% (0–7 days) to ~40% (180+ days).
- Strong **price seasonality**: average ADR peaks in August (~€151) and bottoms in January (~€70).
- **Online Travel Agents** generate ~59% of bookings — a major channel-dependency risk.
- The **"Non Refund" paradox**: Non Refund bookings cancel at ~95%, far above No Deposit (~27%).
- **City Hotels** lead both demand (53,271 bookings) and cancellations (30.1%).
- Cancellations are **rising over time**, from ~20.4% (2015) to ~32.0% (2017).

> Full analysis, 12 insights and 12 visualizations are in the notebook and the PDF report.

## Project Structure

```
Task_01_AI_ML/
├── dataset/
│   ├── hotel_bookings.csv              # raw dataset (119,390 rows)
│   └── hotel_bookings_cleaned.csv      # cleaned dataset (87,202 rows)
├── notebook/
│   └── Task_01_Data_Analysis.ipynb     # full analysis notebook (with outputs)
├── images/
│   ├── visualization_01..12*.png       # 12 generated charts
│   └── screenshot_code/output_*.png    # code & output screenshots
├── report/
│   └── Task_01_Report.pdf              # professional PDF report
├── app/
│   ├── app.py                          # Streamlit dashboard (bonus)
│   └── .streamlit/config.toml          # dark theme config
├── requirements.txt
└── README.md
```

## How to Run the Project

**1. Install the dependencies**

```bash
pip install -r requirements.txt
```

**2. Run the analysis notebook**

```bash
jupyter notebook notebook/Task_01_Data_Analysis.ipynb
```

Run all cells from top to bottom. The notebook regenerates the cleaned dataset and all figures
in the `images/` folder.

**3. Launch the Streamlit dashboard (optional)**

```bash
streamlit run app/app.py
```

Then open the local URL shown in the terminal (e.g. `http://localhost:8501`).

## Report

The professional report is available at [`report/Task_01_Report.pdf`](report/Task_01_Report.pdf).

## Author

- **Name:** Imaan
- **Internship Domain:** AI/ML
- **Program:** Devixo Solutions AI/ML Internship
- **Submission Date:** 2026-12-05

---

*Build. Analyze. Learn. Create.*
