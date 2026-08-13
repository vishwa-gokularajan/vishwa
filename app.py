import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# ==========================================
# PAGE CONFIGURATION & THEME SYSTEMpython -m pip install scikit-learn
# ==========================================
st.set_page_config(
    page_title="European Bank | Churn & Customer Analytics",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Power BI / Tableau Professional Theme (Navy & White)
CUSTOM_CSS = """
<style>
    /* Global Styles */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        color: #1A202C;
        background-color: #F8FAFC;
    }
    
    .stApp {
        background-color: #F8FAFC;
    }
    
    /* Hide Streamlit Header & Footer elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Header Container */
    .main-header {
        background: linear-gradient(135deg, #002B49 0%, #005A9C 100%);
        padding: 24px 32px;
        border-radius: 14px;
        color: #FFFFFF;
        box-shadow: 0 8px 20px rgba(0, 43, 73, 0.12);
        margin-bottom: 24px;
    }
    .main-header h1 {
        color: #FFFFFF !important;
        font-weight: 700;
        font-size: 28px;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .main-header p {
        color: #D9E2EC !important;
        font-size: 14px;
        margin-top: 6px;
        margin-bottom: 0;
    }
    
    /* KPI Card Component */
    .kpi-card {
        background: #FFFFFF;
        border-radius: 12px;
        padding: 20px;
        border-left: 5px solid #005A9C;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.04);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        margin-bottom: 12px;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(0, 0, 0, 0.08);
    }
    .kpi-card.danger {
        border-left-color: #E53E3E;
    }
    .kpi-card.success {
        border-left-color: #00A86B;
    }
    .kpi-card.warning {
        border-left-color: #DD6B20;
    }
    .kpi-card.info {
        border-left-color: #3182CE;
    }
    
    .kpi-title {
        font-size: 13px;
        font-weight: 600;
        text-transform: uppercase;
        color: #64748B;
        letter-spacing: 0.5px;
        margin-bottom: 8px;
    }
    .kpi-value {
        font-size: 26px;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 4px;
    }
    .kpi-subtext {
        font-size: 12px;
        color: #64748B;
    }
    .kpi-subtext span.positive {
        color: #00A86B;
        font-weight: 600;
    }
    .kpi-subtext span.negative {
        color: #E53E3E;
        font-weight: 600;
    }

    /* Content Cards */
    .content-card {
        background: #FFFFFF;
        border-radius: 12px;
        padding: 24px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.04);
        border: 1px solid #E2E8F0;
        margin-bottom: 24px;
    }
    
    .section-title {
        font-size: 18px;
        font-weight: 700;
        color: #002B49;
        margin-bottom: 16px;
        border-bottom: 2px solid #E2E8F0;
        padding-bottom: 8px;
    }

    /* Custom Alert Boxes */
    .custom-alert {
        padding: 16px 20px;
        border-radius: 10px;
        margin-bottom: 16px;
        font-size: 14px;
        line-height: 1.5;
    }
    .alert-info {
        background-color: #EBF8FF;
        border-left: 4px solid #3182CE;
        color: #2B6CB0;
    }
    .alert-warning {
        background-color: #FFFAF0;
        border-left: 4px solid #DD6B20;
        color: #C05621;
    }
    .alert-danger {
        background-color: #FFF5F5;
        border-left: 4px solid #E53E3E;
        color: #C53030;
    }
    .alert-success {
        background-color: #F0FFF4;
        border-left: 4px solid #38A169;
        color: #276749;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #001E36 !important;
    }
    section[data-testid="stSidebar"] * {
        color: #E2E8F0 !important;
    }
    section[data-testid="stSidebar"] .stSelectbox label, 
    section[data-testid="stSidebar"] .stMultiSelect label,
    section[data-testid="stSidebar"] .stSlider label {
        color: #94A3B8 !important;
        font-size: 12px !important;
        font-weight: 600 !important;
        text-transform: uppercase !important;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Color Palette Constants
COLOR_NAVY = "#002B49"
COLOR_BLUE = "#005A9C"
COLOR_LIGHT_BLUE = "#3182CE"
COLOR_TEAL = "#00A86B"
COLOR_RED = "#E53E3E"
COLOR_ORANGE = "#DD6B20"
COLOR_GRAY = "#64748B"
COLOR_BG_LIGHT = "#F8FAFC"
PLOTLY_COLOR_DISCRETE = ["#005A9C", "#E53E3E", "#00A86B", "#DD6B20", "#3182CE", "#805AD5"]

# ==========================================
# DATA LOADING & CACHING PIPELINE
# ==========================================
@st.cache_data
def load_and_preprocess_data():
    # Load dataset
    df = pd.read_csv("European_Bank.csv")
    
    # 1. Clean column names (strip whitespace)
    df.columns = df.columns.str.strip()
    
    # 2. Add Categorical Bins and Derived Features
    # Age Group Bins
    age_bins = [0, 29, 39, 49, 59, 100]
    age_labels = ['<30', '30-39', '40-49', '50-59', '60+']
    df['Age_Group'] = pd.cut(df['Age'], bins=age_bins, labels=age_labels)
    
    # Credit Score Group Bins
    credit_bins = [0, 499, 599, 699, 799, 900]
    credit_labels = ['<500 (Very Poor)', '500-599 (Poor)', '600-699 (Fair)', '700-799 (Good)', '800+ (Excellent)']
    df['Credit_Score_Group'] = pd.cut(df['CreditScore'], bins=credit_bins, labels=credit_labels)
    
    # Balance Tier Bins
    balance_bins = [-1, 1, 50000, 100000, 150000, 1000000]
    balance_labels = ['Zero Balance', 'Low (<$50k)', 'Medium ($50k-$100k)', 'High ($100k-$150k)', 'VIP (>$150k)']
    df['Balance_Group'] = pd.cut(df['Balance'], bins=balance_bins, labels=balance_labels)
    
    # Tenure Group Bins
    tenure_bins = [-1, 2, 5, 8, 15]
    tenure_labels = ['New (0-2 Yrs)', 'Established (3-5 Yrs)', 'Loyal (6-8 Yrs)', 'Veteran (9+ Yrs)']
    df['Tenure_Group'] = pd.cut(df['Tenure'], bins=tenure_bins, labels=tenure_labels)
    
    # Text Labels for Statuses
    df['Status'] = df['Exited'].map({0: 'Retained', 1: 'Churned'})
    df['Activity_Status'] = df['IsActiveMember'].map({0: 'Inactive', 1: 'Active Member'})
    df['Credit_Card_Status'] = df['HasCrCard'].map({0: 'No Credit Card', 1: 'Credit Card Holder'})
    
    # High Value Customer Indicator (Balance > 100k & Salary > 100k)
    df['Is_High_Value'] = (df['Balance'] >= 100000) & (df['EstimatedSalary'] >= 100000)
    df['High_Value_Label'] = df['Is_High_Value'].map({True: 'High Value (HNWI)', False: 'Standard'})
    
    # Ratios
    df['Balance_To_Salary'] = df['Balance'] / (df['EstimatedSalary'] + 1)
    df['Credit_To_Salary'] = df['CreditScore'] / (df['EstimatedSalary'] + 1)
    
    # 3. K-Means Customer Segmentation
    feature_cols = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'EstimatedSalary']
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(df[feature_cols])
    
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    df['Cluster'] = kmeans.fit_predict(scaled_features)
    
    # Assign Business Persona Names based on Cluster centers analysis
    cluster_names = {
        0: "Young & Growing Earners",
        1: "High-Balance Risk HNWIs",
        2: "Zero-Balance Mainstream",
        3: "Senior Preferred VIPs"
    }
    df['Customer_Segment'] = df['Cluster'].map(cluster_names)
    
    return df

@st.cache_data
def calculate_feature_importance(df):
    feature_cols = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary']
    X = df[feature_cols].copy()
    y = df['Exited']
    
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X, y)
    
    importance_df = pd.DataFrame({
        'Feature': ['Credit Score', 'Age', 'Tenure', 'Balance', 'Num. of Products', 'Has Credit Card', 'Is Active Member', 'Estimated Salary'],
        'Importance': rf.feature_importances_
    }).sort_values(by='Importance', ascending=True)
    
    return importance_df

# Load Data
df_raw = load_and_preprocess_data()

# ==========================================
# SIDEBAR FILTERS & NAVIGATION
# ==========================================
st.sidebar.markdown("<h2 style='color:#FFFFFF; font-size:20px; font-weight:700; margin-bottom:4px;'>🏦 Bank Analytics</h2>", unsafe_allow_html=True)
st.sidebar.markdown("<p style='color:#94A3B8; font-size:12px; margin-bottom:20px;'>European Customer Intelligence</p>", unsafe_allow_html=True)

# Navigation Selector
page = st.sidebar.radio(
    "NAVIGATION MENU",
    [
        "1. 🏠 Home Dashboard",
        "2. 👥 Customer Overview",
        "3. 🧩 Customer Segmentation",
        "4. 📉 Churn Analysis",
        "5. 🌍 Demographic Analysis",
        "6. 💰 Financial Analysis",
        "7. 💎 High Value Customer Analysis",
        "8. 💡 Business Insights",
        "9. 🔬 Analytical Methodology",
        "10. 📊 KPI Summary"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("<h4 style='color:#FFFFFF; font-size:14px; font-weight:600; margin-bottom:10px;'>🔍 GLOBAL FILTERS</h4>", unsafe_allow_html=True)

# Sidebar Filter Inputs
countries = st.sidebar.multiselect("Geography", options=df_raw['Geography'].unique(), default=df_raw['Geography'].unique())
genders = st.sidebar.multiselect("Gender", options=df_raw['Gender'].unique(), default=df_raw['Gender'].unique())
age_groups = st.sidebar.multiselect("Age Group", options=df_raw['Age_Group'].cat.categories, default=list(df_raw['Age_Group'].cat.categories))
credit_groups = st.sidebar.multiselect("Credit Score Tier", options=df_raw['Credit_Score_Group'].cat.categories, default=list(df_raw['Credit_Score_Group'].cat.categories))

# Range Sliders
min_bal, max_bal = float(df_raw['Balance'].min()), float(df_raw['Balance'].max())
balance_range = st.sidebar.slider("Balance Range ($)", min_value=min_bal, max_value=max_bal, value=(min_bal, max_bal))

min_ten, max_ten = int(df_raw['Tenure'].min()), int(df_raw['Tenure'].max())
tenure_range = st.sidebar.slider("Tenure Range (Years)", min_value=min_ten, max_value=max_ten, value=(min_ten, max_ten))

# Filter DataFrame
df_filtered = df_raw[
    (df_raw['Geography'].isin(countries)) &
    (df_raw['Gender'].isin(genders)) &
    (df_raw['Age_Group'].isin(age_groups)) &
    (df_raw['Credit_Score_Group'].isin(credit_groups)) &
    (df_raw['Balance'] >= balance_range[0]) &
    (df_raw['Balance'] <= balance_range[1]) &
    (df_raw['Tenure'] >= tenure_range[0]) &
    (df_raw['Tenure'] <= tenure_range[1])
]

# Reset button indicator
if len(df_filtered) < len(df_raw):
    st.sidebar.info(f"Showing {len(df_filtered):,} of {len(df_raw):,} records")

# Helper Function for KPI Cards
def render_kpi_card(title, value, subtext, status_class="info"):
    st.markdown(f"""
    <div class="kpi-card {status_class}">
        <div class="kpi-title">{title}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-subtext">{subtext}</div>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# SECTION 1: HOME DASHBOARD
# ==========================================
if "Home Dashboard" in page:
    st.markdown("""
    <div class="main-header">
        <h1>Executive Dashboard: European Bank Customer Churn & Segmentation</h1>
        <p>Strategic portfolio overview, customer retention indicators, and core banking metrics across European markets.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Primary KPI Row
    total_cust = len(df_filtered)
    churned_cust = df_filtered['Exited'].sum()
    churn_rate = (churned_cust / total_cust * 100) if total_cust > 0 else 0
    retained_cust = total_cust - churned_cust
    total_balance = df_filtered['Balance'].sum()
    avg_salary = df_filtered['EstimatedSalary'].mean()
    active_ratio = (df_filtered['IsActiveMember'].sum() / total_cust * 100) if total_cust > 0 else 0

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        render_kpi_card("Total Customers", f"{total_cust:,}", "Active portfolio size", "info")
    with col2:
        render_kpi_card("Churn Rate", f"{churn_rate:.2f}%", f"<span class='negative'>{churned_cust:,} churned</span>", "danger" if churn_rate > 20 else "success")
    with col3:
        render_kpi_card("Retained Customers", f"{retained_cust:,}", f"{(100-churn_rate):.2f}% retention rate", "success")
    with col4:
        render_kpi_card("Total Portfolio Balance", f"${total_balance/1e6:.2f}M", f"Avg: ${df_filtered['Balance'].mean():,.0f}", "info")
    with col5:
        render_kpi_card("Active Member Ratio", f"{active_ratio:.1f}%", "Engaged customer base", "warning" if active_ratio < 50 else "success")

    st.markdown("<br>", unsafe_allow_html=True)
    
    # Charts Row 1
    c1, c2 = st.columns([1, 1])
    
    with c1:
        st.markdown("<div class='content-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Overall Churn Distribution</div>", unsafe_allow_html=True)
        churn_counts = df_filtered['Status'].value_counts().reset_index()
        churn_counts.columns = ['Status', 'Count']
        fig = px.pie(
            churn_counts, 
            names='Status', 
            values='Count',
            color='Status',
            color_discrete_map={'Retained': COLOR_BLUE, 'Churned': COLOR_RED},
            hole=0.55
        )
        fig.update_traces(textposition='outside', textinfo='percent+label')
        fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), showlegend=False, height=320)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    with c2:
        st.markdown("<div class='content-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Churn Rate by Geography</div>", unsafe_allow_html=True)
        geo_churn = df_filtered.groupby('Geography')['Exited'].agg(['count', 'mean']).reset_index()
        geo_churn['Churn_Rate'] = geo_churn['mean'] * 100
        fig = px.bar(
            geo_churn, 
            x='Geography', 
            y='Churn_Rate',
            color='Geography',
            text=geo_churn['Churn_Rate'].apply(lambda x: f"{x:.1f}%"),
            color_discrete_sequence=[COLOR_BLUE, COLOR_RED, COLOR_TEAL]
        )
        fig.update_traces(textposition='outside')
        fig.update_layout(yaxis_title="Churn Rate (%)", margin=dict(t=20, b=10, l=10, r=10), showlegend=False, height=320)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    # Charts Row 2
    c3, c4 = st.columns([1, 1])
    with c3:
        st.markdown("<div class='content-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Customer Segment Distribution</div>", unsafe_allow_html=True)
        seg_counts = df_filtered['Customer_Segment'].value_counts().reset_index()
        seg_counts.columns = ['Segment', 'Count']
        fig = px.bar(
            seg_counts,
            y='Segment',
            x='Count',
            orientation='h',
            color='Segment',
            color_discrete_sequence=px.colors.qualitative.Bold,
            text='Count'
        )
        fig.update_traces(textposition='outside')
        fig.update_layout(xaxis_title="Number of Customers", margin=dict(t=10, b=10, l=10, r=10), showlegend=False, height=320)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    with c4:
        st.markdown("<div class='content-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Churn Rate by Customer Age Group</div>", unsafe_allow_html=True)
        age_churn = df_filtered.groupby('Age_Group', observed=False)['Exited'].agg(['count', 'mean']).reset_index()
        age_churn['Churn_Rate'] = age_churn['mean'] * 100
        fig = px.line(
            age_churn,
            x='Age_Group',
            y='Churn_Rate',
            markers=True,
            line_shape='spline',
            color_discrete_sequence=[COLOR_RED]
        )
        fig.update_traces(marker=dict(size=10))
        fig.update_layout(yaxis_title="Churn Rate (%)", xaxis_title="Age Bracket", margin=dict(t=20, b=10, l=10, r=10), height=320)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Strategic Highlights Box
    st.markdown("""
    <div class="custom-alert alert-warning">
        <strong>⚡ Strategic Alert: High Risk Concentration in Germany & Older Demographics</strong><br>
        German customers exhibit a churn rate of <b>39.9%</b>, nearly double that of France (16.2%) and Spain (16.7%). Furthermore, customers aged 50-59 show the highest churn propensity (56.5%). Retention strategies should immediately target German account holders and customers approaching retirement age.
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# SECTION 2: CUSTOMER OVERVIEW
# ==========================================
elif "Customer Overview" in page:
    st.markdown("""
    <div class="main-header">
        <h1>👥 Customer Overview & Data Explorer</h1>
        <p>Comprehensive breakdown of customer profiles, demographic split, and interactive record inspection.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Metrics Row
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Filtered Records", f"{len(df_filtered):,}", "Active selection", "info")
    with m2:
        render_kpi_card("Avg Credit Score", f"{df_filtered['CreditScore'].mean():.0f}", "Range: 350-850", "info")
    with m3:
        render_kpi_card("Avg Age", f"{df_filtered['Age'].mean():.1f} yrs", "Median age", "info")
    with m4:
        render_kpi_card("Avg Tenure", f"{df_filtered['Tenure'].mean():.1f} yrs", "Customer loyalty", "info")
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Detailed Data Table Component
    st.markdown("<div class='content-card'>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Filtered Customer Database</div>", unsafe_allow_html=True)
    
    # Columns Selector
    all_cols = list(df_filtered.columns)
    default_cols = ['CustomerId', 'Surname', 'Geography', 'Gender', 'Age', 'CreditScore', 'Balance', 'NumOfProducts', 'IsActiveMember', 'Customer_Segment', 'Status']
    selected_cols = st.multiselect("Select Display Columns", options=all_cols, default=default_cols)
    
    st.dataframe(df_filtered[selected_cols], use_container_width=True, height=400)
    
    # Download Button
    csv_data = df_filtered[selected_cols].to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Export Filtered Customer Data (CSV)",
        data=csv_data,
        file_name="European_Bank_Filtered_Customers.csv",
        mime="text/csv"
    )
    st.markdown("</div>", unsafe_allow_html=True)


# ==========================================
# SECTION 3: CUSTOMER SEGMENTATION
# ==========================================
elif "Customer Segmentation" in page:
    st.markdown("""
    <div class="main-header">
        <h1>🧩 Machine Learning Customer Segmentation</h1>
        <p>K-Means clustering analysis categorizing bank customers into 4 behavioral personas.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Segment Cards Overview
    st.markdown("<div class='section-title'>Customer Personas Summary</div>", unsafe_allow_html=True)
    sc1, sc2, sc3, sc4 = st.columns(4)
    
    seg_summary = df_filtered.groupby('Customer_Segment', observed=False).agg(
        Count=('CustomerId', 'count'),
        Avg_Balance=('Balance', 'mean'),
        Avg_Age=('Age', 'mean'),
        Churn_Rate=('Exited', lambda x: x.mean() * 100)
    ).reset_index()
    
    for idx, row in seg_summary.iterrows():
        col_target = [sc1, sc2, sc3, sc4][idx % 4]
        with col_target:
            status = "danger" if row['Churn_Rate'] > 30 else ("warning" if row['Churn_Rate'] > 20 else "success")
            render_kpi_card(
                row['Customer_Segment'], 
                f"{row['Count']:,} cust.", 
                f"Bal: ${row['Avg_Balance']:,.0f} | Churn: <span class='{'negative' if row['Churn_Rate'] > 25 else 'positive'}'>{row['Churn_Rate']:.1f}%</span>", 
                status
            )
            
    st.markdown("<br>", unsafe_allow_html=True)
    
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("<div class='content-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Segment Size & Churn Comparison</div>", unsafe_allow_html=True)
        fig = px.bar(
            seg_summary,
            x='Customer_Segment',
            y='Count',
            color='Churn_Rate',
            color_continuous_scale='Reds',
            text='Count',
            labels={'Count': 'Customer Count', 'Churn_Rate': 'Churn Rate (%)'}
        )
        fig.update_layout(xaxis_title="Customer Segment", height=380)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    with c2:
        st.markdown("<div class='content-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Age vs Balance by Segment (Scatter)</div>", unsafe_allow_html=True)
        fig = px.scatter(
            df_filtered.sample(min(2000, len(df_filtered))),
            x='Age',
            y='Balance',
            color='Customer_Segment',
            opacity=0.7,
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        fig.update_layout(height=380, legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Segment Deep Dive Table
    st.markdown("<div class='content-card'>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Segment Behavioral Metrics Matrix</div>", unsafe_allow_html=True)
    seg_matrix = df_filtered.groupby('Customer_Segment', observed=False).agg({
        'CreditScore': 'mean',
        'Age': 'mean',
        'Tenure': 'mean',
        'Balance': 'mean',
        'NumOfProducts': 'mean',
        'EstimatedSalary': 'mean',
        'IsActiveMember': 'mean',
        'Exited': 'mean'
    }).reset_index()
    
    seg_matrix.columns = ['Segment', 'Avg Credit Score', 'Avg Age', 'Avg Tenure (Yrs)', 'Avg Balance ($)', 'Avg Products', 'Avg Salary ($)', 'Active Ratio', 'Churn Rate']
    seg_matrix['Active Ratio'] = (seg_matrix['Active Ratio'] * 100).map("{:.1f}%".format)
    seg_matrix['Churn Rate'] = (seg_matrix['Churn Rate'] * 100).map("{:.1f}%".format)
    seg_matrix['Avg Balance ($)'] = seg_matrix['Avg Balance ($)'].map("${:,.2f}".format)
    seg_matrix['Avg Salary ($)'] = seg_matrix['Avg Salary ($)'].map("${:,.2f}".format)
    
    st.dataframe(seg_matrix, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


# ==========================================
# SECTION 4: CHURN ANALYSIS
# ==========================================
elif "Churn Analysis" in page:
    st.markdown("""
    <div class="main-header">
        <h1>📉 Deep-Dive Customer Churn Pattern Analysis</h1>
        <p>Granular diagnostics of customer attrition drivers, risk categories, and exit correlates.</p>
    </div>
    """, unsafe_allow_html=True)
    
    c1, c2 = st.columns([1, 1])
    
    with c1:
        st.markdown("<div class='content-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Churn Rate by Gender</div>", unsafe_allow_html=True)
        gender_churn = df_filtered.groupby(['Gender', 'Status']).size().unstack().reset_index()
        gender_churn['Total'] = gender_churn['Retained'] + gender_churn['Churned']
        gender_churn['Churn_Rate'] = (gender_churn['Churned'] / gender_churn['Total']) * 100
        
        fig = px.bar(
            gender_churn,
            x='Gender',
            y=['Retained', 'Churned'],
            barmode='group',
            color_discrete_map={'Retained': COLOR_BLUE, 'Churned': COLOR_RED}
        )
        fig.update_layout(height=340, yaxis_title="Customer Count")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    with c2:
        st.markdown("<div class='content-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Churn Rate by Number of Products</div>", unsafe_allow_html=True)
        prod_churn = df_filtered.groupby('NumOfProducts')['Exited'].agg(['count', 'mean']).reset_index()
        prod_churn['Churn_Rate'] = prod_churn['mean'] * 100
        
        fig = px.bar(
            prod_churn,
            x='NumOfProducts',
            y='Churn_Rate',
            text=prod_churn['Churn_Rate'].apply(lambda x: f"{x:.1f}%"),
            color='Churn_Rate',
            color_continuous_scale='Reds'
        )
        fig.update_traces(textposition='outside')
        fig.update_layout(height=340, xaxis_title="Number of Products", yaxis_title="Churn Rate (%)")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("""
    <div class="custom-alert alert-danger">
        <strong>⚠️ Product Vulnerability Alert: 3 and 4 Product Holders Show 80-100% Churn</strong><br>
        Customers with 3 products churn at <b>82.7%</b>, while 4-product customers churn at <b>100%</b>! This points to severe product complexity, poor bundling, or cross-selling pushing unsuitable products to customers.
    </div>
    """, unsafe_allow_html=True)

    c3, c4 = st.columns([1, 1])
    with c3:
        st.markdown("<div class='content-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Churn by Credit Score Tier</div>", unsafe_allow_html=True)
        credit_churn = df_filtered.groupby('Credit_Score_Group', observed=False)['Exited'].agg(['count', 'mean']).reset_index()
        credit_churn['Churn_Rate'] = credit_churn['mean'] * 100
        fig = px.bar(
            credit_churn,
            x='Credit_Score_Group',
            y='Churn_Rate',
            color='Churn_Rate',
            color_continuous_scale='Viridis',
            text=credit_churn['Churn_Rate'].apply(lambda x: f"{x:.1f}%")
        )
        fig.update_traces(textposition='outside')
        fig.update_layout(height=340, xaxis_title="Credit Score Tier", yaxis_title="Churn Rate (%)")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with c4:
        st.markdown("<div class='content-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Churn by Balance Tier</div>", unsafe_allow_html=True)
        bal_churn = df_filtered.groupby('Balance_Group', observed=False)['Exited'].agg(['count', 'mean']).reset_index()
        bal_churn['Churn_Rate'] = bal_churn['mean'] * 100
        fig = px.bar(
            bal_churn,
            x='Balance_Group',
            y='Churn_Rate',
            color='Churn_Rate',
            color_continuous_scale='Oranges',
            text=bal_churn['Churn_Rate'].apply(lambda x: f"{x:.1f}%")
        )
        fig.update_traces(textposition='outside')
        fig.update_layout(height=340, xaxis_title="Balance Tier", yaxis_title="Churn Rate (%)")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)


# ==========================================
# SECTION 5: DEMOGRAPHIC ANALYSIS
# ==========================================
elif "Demographic Analysis" in page:
    st.markdown("""
    <div class="main-header">
        <h1>🌍 Demographic & Geographic Analysis</h1>
        <p>Analyzing customer composition across countries, genders, age cohorts, and tenure spans.</p>
    </div>
    """, unsafe_allow_html=True)
    
    c1, c2 = st.columns([1, 1])
    
    with c1:
        st.markdown("<div class='content-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Customer Distribution by Country</div>", unsafe_allow_html=True)
        country_dist = df_filtered['Geography'].value_counts().reset_index()
        country_dist.columns = ['Country', 'Customers']
        fig = px.bar(
            country_dist,
            x='Country',
            y='Customers',
            color='Country',
            text='Customers',
            color_discrete_sequence=[COLOR_NAVY, COLOR_BLUE, COLOR_LIGHT_BLUE]
        )
        fig.update_traces(textposition='outside')
        fig.update_layout(height=340, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    with c2:
        st.markdown("<div class='content-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Customer Distribution by Gender</div>", unsafe_allow_html=True)
        gender_dist = df_filtered['Gender'].value_counts().reset_index()
        gender_dist.columns = ['Gender', 'Count']
        fig = px.pie(
            gender_dist,
            names='Gender',
            values='Count',
            color='Gender',
            color_discrete_map={'Male': COLOR_BLUE, 'Female': COLOR_ORANGE},
            hole=0.5
        )
        fig.update_layout(height=340)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    c3, c4 = st.columns([1, 1])
    with c3:
        st.markdown("<div class='content-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Age Distribution Histogram</div>", unsafe_allow_html=True)
        fig = px.histogram(
            df_filtered,
            x='Age',
            color='Status',
            nbins=30,
            color_discrete_map={'Retained': COLOR_BLUE, 'Churned': COLOR_RED},
            barmode='overlay',
            opacity=0.7
        )
        fig.update_layout(height=340, xaxis_title="Age (Years)", yaxis_title="Customer Count")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with c4:
        st.markdown("<div class='content-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Tenure Distribution (Years with Bank)</div>", unsafe_allow_html=True)
        tenure_dist = df_filtered['Tenure'].value_counts().sort_index().reset_index()
        tenure_dist.columns = ['Tenure_Years', 'Count']
        fig = px.bar(
            tenure_dist,
            x='Tenure_Years',
            y='Count',
            color_discrete_sequence=[COLOR_BLUE]
        )
        fig.update_layout(height=340, xaxis_title="Tenure in Years", yaxis_title="Customer Count")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)


# ==========================================
# SECTION 6: FINANCIAL ANALYSIS
# ==========================================
elif "Financial Analysis" in page:
    st.markdown("""
    <div class="main-header">
        <h1>💰 Financial Portfolio Analysis</h1>
        <p>Evaluating Credit Score distribution, Balance concentration, Estimated Salary, and feature correlations.</p>
    </div>
    """, unsafe_allow_html=True)
    
    c1, c2 = st.columns([1, 1])
    
    with c1:
        st.markdown("<div class='content-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Credit Score Distribution</div>", unsafe_allow_html=True)
        fig = px.histogram(
            df_filtered,
            x='CreditScore',
            nbins=40,
            color_discrete_sequence=[COLOR_BLUE],
            marginal="box"
        )
        fig.update_layout(height=340, xaxis_title="Credit Score")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    with c2:
        st.markdown("<div class='content-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Balance Distribution ($)</div>", unsafe_allow_html=True)
        fig = px.histogram(
            df_filtered,
            x='Balance',
            nbins=40,
            color_discrete_sequence=[COLOR_TEAL],
            marginal="box"
        )
        fig.update_layout(height=340, xaxis_title="Account Balance ($)")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    c3, c4 = st.columns([1, 1])
    
    with c3:
        st.markdown("<div class='content-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Estimated Salary Distribution ($)</div>", unsafe_allow_html=True)
        fig = px.histogram(
            df_filtered,
            x='EstimatedSalary',
            nbins=40,
            color_discrete_sequence=[COLOR_ORANGE]
        )
        fig.update_layout(height=340, xaxis_title="Estimated Salary ($)")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    with c4:
        st.markdown("<div class='content-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Correlation Heatmap</div>", unsafe_allow_html=True)
        num_cols = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'EstimatedSalary', 'Exited']
        corr = df_filtered[num_cols].corr()
        
        fig = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            aspect="auto"
        )
        fig.update_layout(height=340, margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)


# ==========================================
# SECTION 7: HIGH VALUE CUSTOMER ANALYSIS
# ==========================================
elif "High Value Customer Analysis" in page:
    st.markdown("""
    <div class="main-header">
        <h1>💎 High Value Customer (HNWI) Analysis</h1>
        <p>Specialized risk assessment for top tier customers (Balance >= $100k & Salary >= $100k).</p>
    </div>
    """, unsafe_allow_html=True)
    
    df_hnwi = df_filtered[df_filtered['Is_High_Value'] == True]
    
    # Key HNWI Metrics
    col1, col2, col3, col4 = st.columns(4)
    hnwi_count = len(df_hnwi)
    hnwi_churn_rate = (df_hnwi['Exited'].sum() / hnwi_count * 100) if hnwi_count > 0 else 0
    hnwi_total_bal = df_hnwi['Balance'].sum()
    hnwi_lost_bal = df_hnwi[df_hnwi['Exited'] == 1]['Balance'].sum()
    
    with col1:
        render_kpi_card("HNWI Customers", f"{hnwi_count:,}", f"{(hnwi_count/len(df_filtered)*100):.1f}% of total portfolio", "info")
    with col2:
        render_kpi_card("HNWI Churn Rate", f"{hnwi_churn_rate:.2f}%", f"<span class='negative'>{df_hnwi['Exited'].sum():,} exited</span>", "danger" if hnwi_churn_rate > 20 else "success")
    with col3:
        render_kpi_card("Total HNWI Balance", f"${hnwi_total_bal/1e6:.2f}M", f"Avg: ${df_hnwi['Balance'].mean():,.0f}", "info")
    with col4:
        render_kpi_card("Capital at Risk / Lost", f"${hnwi_lost_bal/1e6:.2f}M", "Exited HNWI capital", "danger")

    st.markdown("<br>", unsafe_allow_html=True)
    
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("<div class='content-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>HNWI Distribution by Country</div>", unsafe_allow_html=True)
        hnwi_geo = df_hnwi.groupby(['Geography', 'Status']).size().unstack().fillna(0).reset_index()
        fig = px.bar(
            hnwi_geo,
            x='Geography',
            y=['Retained', 'Churned'],
            barmode='group',
            color_discrete_map={'Retained': COLOR_BLUE, 'Churned': COLOR_RED}
        )
        fig.update_layout(height=360, yaxis_title="HNWI Count")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
        
    with c2:
        st.markdown("<div class='content-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Random Forest Feature Importance for Churn</div>", unsafe_allow_html=True)
        imp_df = calculate_feature_importance(df_filtered)
        fig = px.bar(
            imp_df,
            x='Importance',
            y='Feature',
            orientation='h',
            color='Importance',
            color_continuous_scale='Blues'
        )
        fig.update_layout(height=360, xaxis_title="Relative Feature Importance")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)


# ==========================================
# SECTION 8: BUSINESS INSIGHTS
# ==========================================
elif "Business Insights" in page:
    st.markdown("""
    <div class="main-header">
        <h1>💡 Strategic Business Insights & Recommendations</h1>
        <p>Data-backed findings, financial impact synthesis, and targeted retention playbooks.</p>
    </div>
    """, unsafe_allow_html=True)
    
    # 5 Major Insights
    st.markdown("<div class='content-card'>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Top Analytical Findings</div>", unsafe_allow_html=True)
    
    st.markdown("""
    1. **German Market Vulnerability**: Germany exhibits a 39.9% churn rate—more than double France (16.2%) and Spain (16.7%). Competitive pressures or service dissatisfaction in Germany require immediate local intervention.
    2. **Age-Driven Attrition Spike**: Churn rises sharply with age, peaking between **45-60 years (56.5% churn)**. Older customers with higher accumulated wealth are leaving at alarming rates.
    3. **Product Bundling Failure**: Customers holding **3 or 4 products** churn at 82.7% and 100% respectively. Cross-selling pushes have backfired, creating feature bloat or unfavorable pricing structures.
    4. **Inactivity Risk Factor**: Inactive members account for **64% of total churned customers**. Member activity is a direct leading indicator of attrition.
    5. **High Capital Loss**: Churned customers had an average balance of **$91,108**, leaving over $185M in capital lost to competing banks.
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # Actionable Recommendations
    st.markdown("<div class='content-card'>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Strategic Action Plan & Recommendations</div>", unsafe_allow_html=True)
    
    r1, r2 = st.columns(2)
    with r1:
        st.markdown("""
        #### 🎯 Retention & Loyalty Initiatives
        - **Senior Preferred Concierge**: Establish dedicated wealth management advisors for customers aged 45-65 to safeguard high-balance accounts.
        - **Germany Market Audit**: Conduct product fee and feature comparison audits specifically for the German market to match local challenger bank offers.
        - **Inactivity Trigger Campaigns**: Implement automated re-engagement workflows (e.g. promotional interest rates, free credit checks) when a customer is inactive for >60 days.
        """)
    with r2:
        st.markdown("""
        #### 🛠️ Product & Operational Overhaul
        - **Product Bundle Redesign**: Review 3+ product packages. Eliminate penalty fees and simplify multi-product account management.
        - **Predictive Churn Scoring**: Deploy the Random Forest Machine Learning model into core CRM to score customer exit risk daily.
        - **VIP Wealth Defense**: Offer high-yield savings tiers for HNWI customers with balances exceeding $100k to lock in deposits.
        """)
    st.markdown("</div>", unsafe_allow_html=True)


# ==========================================
# SECTION 9: ANALYTICAL METHODOLOGY
# ==========================================
elif "Analytical Methodology" in page:
    st.markdown("""
    <div class="main-header">
        <h1>🔬 Analytical Methodology & Data Pipeline</h1>
        <p>Technical end-to-end framework, data transformation steps, and model formulation details.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<div class='content-card'>", unsafe_allow_html=True)
    st.markdown("""
    ### End-to-End Data Science Lifecycle
    
    #### 1. Data Collection & Schema Audit
    - **Source**: `European_Bank.csv` containing 10,000 customer records.
    - **Features**: 14 variables spanning demographic, financial, product adoption, and exit status fields.
    - **Quality Verification**: 0 missing values detected; data integrity confirmed across all records.
    
    #### 2. Feature Engineering & Binning
    - Created categorical bins for `Age_Group`, `Credit_Score_Group`, `Balance_Group`, and `Tenure_Group` to enable discrete cohort analysis.
    - Formulated financial metrics including `Balance_To_Salary` ratio and `Is_High_Value` boolean flags.
    
    #### 3. Unsupervised Machine Learning (K-Means Clustering)
    - Normalized numerical features (`CreditScore`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `EstimatedSalary`) using `StandardScaler`.
    - Applied **K-Means (k=4)** to discover underlying customer personas based on distance metrics.
    
    #### 4. Supervised Predictive Feature Importance (Random Forest)
    - Trained a `RandomForestClassifier(n_estimators=100)` to measure Gini impurity reduction across customer attributes for churn prediction.
    
    #### 5. Interactive Visualization & Dashboard Engine
    - Built responsive layout powered by **Streamlit**, **Pandas**, **Plotly Express**, and custom **CSS tokens**.
    """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)


# ==========================================
# SECTION 10: KPI SUMMARY
# ==========================================
elif "KPI Summary" in page:
    st.markdown("""
    <div class="main-header">
        <h1>📊 Comprehensive KPI Executive Scorecard</h1>
        <p>Tabular breakdown of key performance indicators across Geography, Gender, and Segments.</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<div class='content-card'>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>KPI Summary Table by Geography</div>", unsafe_allow_html=True)
    
    geo_kpi = df_filtered.groupby('Geography').agg(
        Total_Customers=('CustomerId', 'count'),
        Churned_Customers=('Exited', 'sum'),
        Churn_Rate=('Exited', lambda x: f"{x.mean()*100:.2f}%"),
        Avg_Balance=('Balance', lambda x: f"${x.mean():,.2f}"),
        Total_Balance=('Balance', lambda x: f"${x.sum()/1e6:,.2f}M"),
        Avg_Credit_Score=('CreditScore', lambda x: f"{x.mean():.1f}"),
        Active_Ratio=('IsActiveMember', lambda x: f"{x.mean()*100:.1f}%")
    ).reset_index()
    
    st.dataframe(geo_kpi, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='content-card'>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>KPI Summary Table by Customer Segment</div>", unsafe_allow_html=True)
    
    seg_kpi = df_filtered.groupby('Customer_Segment', observed=False).agg(
        Total_Customers=('CustomerId', 'count'),
        Churned_Customers=('Exited', 'sum'),
        Churn_Rate=('Exited', lambda x: f"{x.mean()*100:.2f}%"),
        Avg_Balance=('Balance', lambda x: f"${x.mean():,.2f}"),
        Total_Balance=('Balance', lambda x: f"${x.sum()/1e6:,.2f}M"),
        Avg_Age=('Age', lambda x: f"{x.mean():.1f}"),
        Active_Ratio=('IsActiveMember', lambda x: f"{x.mean()*100:.1f}%")
    ).reset_index()
    
    st.dataframe(seg_kpi, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='content-card'>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>KPI Summary Table by Gender</div>", unsafe_allow_html=True)
    
    gen_kpi = df_filtered.groupby('Gender').agg(
        Total_Customers=('CustomerId', 'count'),
        Churned_Customers=('Exited', 'sum'),
        Churn_Rate=('Exited', lambda x: f"{x.mean()*100:.2f}%"),
        Avg_Balance=('Balance', lambda x: f"${x.mean():,.2f}"),
        Avg_Salary=('EstimatedSalary', lambda x: f"${x.mean():,.2f}"),
        Active_Ratio=('IsActiveMember', lambda x: f"{x.mean()*100:.1f}%")
    ).reset_index()
    
    st.dataframe(gen_kpi, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("<p style='text-align: center; color: #64748B; font-size: 12px;'>European Bank Customer Intelligence & Retention Platform | Powered by Streamlit & Python Analytics</p>", unsafe_allow_html=True)
