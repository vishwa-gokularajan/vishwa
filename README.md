# Customer Segmentation & Churn Pattern Analytics in European Banking 🏦

**Academic & Industry Analytics Project | Capstone / College Project Submission**

---

## 📌 Project Overview & Abstract

In retail banking, customer attrition (churn) directly impacts net interest margins, deposit stability, and long-term customer lifetime value (LTV). Acquiring a new retail banking customer in Europe costs **5x to 7x more** than retaining an existing account holder.

This project delivers a production-grade, interactive **Power BI / Tableau-style executive data analytics dashboard** built with Python and Streamlit. Analyzing **10,000 European bank customers** across **France, Germany, and Spain**, the system applies **Exploratory Data Analysis (EDA)**, **K-Means Unsupervised Machine Learning**, and **Random Forest Feature Attribution** to diagnose churn pattern drivers and formulate data-backed retention strategies.

---

## 📁 Project Folder Structure

```
vichu/
│
├── European_Bank.csv         # Primary European Banking Dataset (10,000 records)
├── app.py                    # Complete Streamlit Web Dashboard (10 Modular Sections, Custom CSS)
├── requirements.txt          # Python package dependencies & version definitions
└── README.md                 # Project Documentation, Academic Abstract & Execution Guide
```

### File Descriptions:
- **`European_Bank.csv`**: Raw dataset containing customer demographics, financial balances, product holdings, activity statuses, and exit labels.
- **`app.py`**: Main application file housing the data pipeline, K-Means clustering model, Random Forest model, custom Power BI styling engine, and 10 interactive analytics pages.
- **`requirements.txt`**: Specifies exact library versions required to run the project.
- **`README.md`**: Project documentation, folder hierarchy, schema descriptions, setup guide, and academic findings.

---

## 📊 Expected Dataset Columns & Schema

The dataset `European_Bank.csv` consists of **10,000 rows** and **14 columns**.

| Column Name | Data Type | Description | Sample Values / Range |
| :--- | :--- | :--- | :--- |
| `Year` | Integer | Reporting calendar year | `2025` |
| `CustomerId` | Integer | Unique identifier for each customer | `15634602`, `15647311` |
| `Surname` | String | Customer last name | `Hargrave`, `Hill`, `Chu` |
| `CreditScore` | Integer | Credit bureau score | `350` to `850` |
| `Geography` | String | Country of customer residence | `France`, `Spain`, `Germany` |
| `Gender` | String | Customer gender | `Female`, `Male` |
| `Age` | Integer | Customer age in years | `18` to `92` |
| `Tenure` | Integer | Number of years with the bank | `0` to `10` |
| `Balance` | Float | Current account balance ($ / €) | `0.0` to `250,898.09` |
| `NumOfProducts` | Integer | Number of bank products held | `1`, `2`, `3`, `4` |
| `HasCrCard` | Integer | Credit Card indicator flag | `1` (Yes), `0` (No) |
| `IsActiveMember` | Integer | Active membership status flag | `1` (Active), `0` (Inactive) |
| `EstimatedSalary` | Float | Estimated annual income ($ / €) | `11.58` to `199,992.48` |
| `Exited` | Integer | **Target Variable** (Churn Status) | `1` (Churned), `0` (Retained) |

---

## 🎯 Key Features & Dashboard Sections

### 1. 🏠 Home Dashboard
- Executive metrics: Total Customers, Churn Rate %, Retained Count, Total Portfolio Balance, Active Member Ratio.
- Quick visual widgets for Overall Churn Pie Chart, Country Churn Bar Chart, Customer Segments, and Age Churn Trend line.
- High-risk alert callouts.

### 2. 👥 Customer Overview & Data Explorer
- Complete filterable table with column customization.
- One-click **CSV Data Export** functionality.
- Key demographic summary cards.

### 3. 🧩 Machine Learning Customer Segmentation
- **K-Means Clustering (k=4)** normalized via `StandardScaler`.
- **Personas Identified**:
  - 🟢 **Young & Growing Earners**: Moderate balance, young age, low churn.
  - 🔴 **High-Balance Risk HNWIs**: High account balance, older demographic, elevated churn rate.
  - 🟡 **Zero-Balance Mainstream**: Low/zero balance, standard credit profile.
  - 🔵 **Senior Preferred VIPs**: Long tenure, high product adoption, stable deposits.
- Persona comparison matrices and 2D scatter plots.

### 4. 📉 Deep-Dive Churn Analysis
- Churn diagnostics across **Gender**, **Product Count** (exposing 80-100% churn in 3-4 product holders), **Credit Score Tiers**, and **Balance Tiers**.

### 5. 🌍 Demographic & Geographic Analysis
- Customer distribution across France, Spain, and Germany.
- Gender breakdown donut charts.
- Age cohort histograms and Tenure distribution bar charts.

### 6. 💰 Financial Portfolio Analysis
- Credit Score and Balance distribution plots with box-whisker margin plots.
- Salary distribution and an interactive **Plotly Correlation Heatmap**.

### 7. 💎 High Value Customer (HNWI) Analysis
- Special focus on High Net Worth Individuals (`Balance >= $100k` & `Salary >= $100k`).
- **Random Forest Machine Learning Feature Importance** chart for churn prediction.

### 8. 💡 Business Insights & Strategic Recommendations
- Top 5 empirical findings from data diagnostics.
- Capital loss impact calculations.
- Actionable retention playbooks (Senior Concierge, German Market Audit, Inactivity Trigger Workflows).

### 9. 🔬 Analytical Methodology & Pipeline
- Full technical lifecycle overview: Data Ingestion, Data Cleaning, Feature Binning, K-Means Clustering, Random Forest Feature Attribution, and Streamlit UI Integration.

### 10. 📊 Comprehensive KPI Scorecard
- Executive metric summary tables grouped by Geography, Customer Segment, and Gender.

---

## 💻 Installation & Setup Guide

### 1. System Requirements
- Operating System: Windows / macOS / Linux
- Python: Version `3.9` or higher

### 2. Install Required Packages
Run the following command in your terminal/powershell:
```bash
pip install -r requirements.txt
```

### 3. Launch the Application
Execute the Streamlit application command:
```bash
streamlit run app.py
```
The application will launch in your default web browser at `http://localhost:8501`.

---

## ⚙️ Technical Architecture & Performance Optimization

- **Caching Mechanism**: All dataset loading, feature engineering, K-Means model fitting, and Random Forest feature importance calculations are cached using Streamlit's `@st.cache_data` decorator for instantaneous page transitions.
- **Custom Power BI CSS Design System**: Injected CSS styling provides a dark navy header (`#002B49`), clean white background (`#F8FAFC`), crisp typography (Inter font), card border indicators, and styled alert boxes.
- **Plotly Express Visuals**: All charts are interactive with hover tooltips, smooth animations, and responsive layout containers.

---

## 🎓 College & Academic Project Submission Notes

### Problem Statement
Retail banks face significant capital loss due to unpredicted customer churn. Identifying high-risk customer cohorts and understanding the key financial/demographic drivers of churn is essential for proactive retention modeling.

### Objectives Achieved
1. **Descriptive Analytics**: Profiled 10,000 customers across demographic and financial dimensions.
2. **Unsupervised Learning**: Grouped customers into 4 distinct behavioral clusters using K-Means.
3. **Supervised Attribution**: Measured Gini feature importances using Random Forest to rank churn drivers.
4. **Interactive BI Interface**: Developed a responsive dashboard providing real-time filtering and data export capabilities.

---

## 📜 License & Credits

Developed as a Senior Data Analytics & Machine Learning Project for Banking Intelligence.
- **Libraries**: Streamlit, Pandas, NumPy, Plotly, Scikit-Learn.
- **Dataset**: European Banking Customer Analytics Dataset (`European_Bank.csv`).
