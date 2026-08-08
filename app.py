import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="Project FORESIGHT",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------
# CUSTOM CSS
# -------------------------------
st.markdown("""
<style>

.main{
    background-color:#f5f7fb;
}

h1,h2,h3{
    color:#0f172a;
}

.metric-box{
    background:white;
    padding:20px;
    border-radius:12px;
    box-shadow:0px 2px 10px rgba(0,0,0,0.1);
}

.sidebar .sidebar-content{
    background:#0f172a;
}

</style>
""",unsafe_allow_html=True)

# -------------------------------
# LOAD DATA
# -------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("data/processed/final_inventory_predictions.csv")
    return df

df = load_data()

# -------------------------------
# HEADER
# -------------------------------
st.title("📦 Project FORESIGHT")

st.markdown("""
### AI Powered Demand Forecasting & Inventory Intelligence
Predict demand, identify stock risks and optimize inventory using Machine Learning.
""")

st.markdown("---")

# -------------------------------
# SIDEBAR
# -------------------------------
st.sidebar.title("⚙ Inventory Filters")

category = st.sidebar.selectbox(
    "Category",
    ["All"] + sorted(df["Category"].unique())
)

region = st.sidebar.selectbox(
    "Region",
    ["All"] + sorted(df["Region"].unique())
)

season = st.sidebar.selectbox(
    "Season",
    ["All"] + sorted(df["Seasonality"].unique())
)

status = st.sidebar.selectbox(
    "Inventory Status",
    ["All"] + sorted(df["Inventory Status"].unique())
)

# -------------------------------
# APPLY FILTERS
# -------------------------------
filtered_df = df.copy()

if category != "All":
    filtered_df = filtered_df[
        filtered_df["Category"] == category
    ]

if region != "All":
    filtered_df = filtered_df[
        filtered_df["Region"] == region
    ]

if season != "All":
    filtered_df = filtered_df[
        filtered_df["Seasonality"] == season
    ]

if status != "All":
    filtered_df = filtered_df[
        filtered_df["Inventory Status"] == status
    ]

# -------------------------------
# KPI CARDS
# -------------------------------
st.subheader("📈 Executive Dashboard")

c1,c2,c3,c4 = st.columns(4)

c1.metric(
    "Total Revenue",
    f"{filtered_df['Revenue'].sum():,.2f}"
)

c2.metric(
    "Units Sold",
    int(filtered_df["Units Sold"].sum())
)

c3.metric(
    "Average Inventory",
    int(filtered_df["Inventory Level"].mean())
)

stockout = (
    filtered_df["Stockout Risk"]=="High"
).sum()

c4.metric(
    "Stockout Products",
    int(stockout)
)

st.markdown("---")

# -------------------------------
# SECOND KPI ROW
# -------------------------------
c5,c6,c7,c8 = st.columns(4)

c5.metric(
    "Products",
    filtered_df["Product ID"].nunique()
)

c6.metric(
    "Stores",
    filtered_df["Store ID"].nunique()
)

c7.metric(
    "Average Forecast",
    round(filtered_df["Predicted Units Sold"].mean(),2)
)

overstock = (
    filtered_df["Overstock Risk"]=="High"
).sum()

c8.metric(
    "Overstock Products",
    int(overstock)
)

st.markdown("---")
# ==========================================
# REVENUE & SALES ANALYTICS
# ==========================================

st.subheader("📊 Business Analytics")

col1, col2 = st.columns(2)

# Revenue by Category
with col1:
    revenue_category = (
        filtered_df.groupby("Category", as_index=False)["Revenue"]
        .sum()
        .sort_values("Revenue", ascending=False)
    )

    fig = px.bar(
        revenue_category,
        x="Category",
        y="Revenue",
        color="Category",
        title="Revenue by Category",
        text_auto=".2s"
    )

    fig.update_layout(height=450)
    st.plotly_chart(fig, use_container_width=True)

# Revenue by Region
with col2:
    revenue_region = (
        filtered_df.groupby("Region", as_index=False)["Revenue"]
        .sum()
    )

    fig = px.pie(
        revenue_region,
        names="Region",
        values="Revenue",
        hole=0.45,
        title="Revenue Contribution by Region"
    )

    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# ==========================================
# MONTHLY SALES TREND
# ==========================================

col3, col4 = st.columns(2)

with col3:

    monthly_sales = (
        filtered_df.groupby("Month", as_index=False)["Units Sold"]
        .sum()
    )

    fig = px.line(
        monthly_sales,
        x="Month",
        y="Units Sold",
        markers=True,
        title="Monthly Units Sold"
    )

    fig.update_layout(height=450)

    st.plotly_chart(fig, use_container_width=True)

with col4:

    monthly_revenue = (
        filtered_df.groupby("Month", as_index=False)["Revenue"]
        .sum()
    )

    fig = px.area(
        monthly_revenue,
        x="Month",
        y="Revenue",
        title="Monthly Revenue"
    )

    fig.update_layout(height=450)

    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# ==========================================
# INVENTORY ANALYSIS
# ==========================================

st.subheader("📦 Inventory Analysis")

col5, col6 = st.columns(2)

with col5:

    status = (
        filtered_df["Inventory Status"]
        .value_counts()
        .reset_index()
    )

    status.columns = ["Status","Count"]

    fig = px.bar(
        status,
        x="Status",
        y="Count",
        color="Status",
        title="Inventory Status"
    )

    st.plotly_chart(fig, use_container_width=True)

with col6:

    fig = px.histogram(
        filtered_df,
        x="Inventory Level",
        nbins=30,
        title="Inventory Level Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# ==========================================
# STOCKOUT & OVERSTOCK
# ==========================================

col7, col8 = st.columns(2)

with col7:

    fig = px.pie(
        filtered_df,
        names="Stockout Risk",
        title="Stockout Risk"
    )

    st.plotly_chart(fig, use_container_width=True)

with col8:

    fig = px.pie(
        filtered_df,
        names="Overstock Risk",
        title="Overstock Risk"
    )

    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# ==========================================
# AI FORECAST
# ==========================================

st.subheader("🤖 AI Demand Forecast")

forecast = filtered_df[
    [
        "Product ID",
        "Units Sold",
        "Predicted Units Sold"
    ]
].head(100)

fig = go.Figure()

fig.add_trace(
    go.Scatter(
        y=forecast["Units Sold"],
        mode="lines",
        name="Actual Sales"
    )
)

fig.add_trace(
    go.Scatter(
        y=forecast["Predicted Units Sold"],
        mode="lines",
        name="Predicted Sales"
    )
)

fig.update_layout(
    height=500,
    title="Actual vs Predicted Demand"
)

st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
# ==========================================
# PRODUCT SEARCH
# ==========================================

st.subheader("🔍 Product Search")

product_list = ["All"] + sorted(filtered_df["Product ID"].unique())

selected_product = st.selectbox(
    "Select Product",
    product_list
)

search_df = filtered_df.copy()

if selected_product != "All":
    search_df = search_df[
        search_df["Product ID"] == selected_product
    ]

st.dataframe(search_df, use_container_width=True)

st.markdown("---")


# ==========================================
# TOP 10 PRODUCTS BY REVENUE
# ==========================================

st.subheader("🏆 Top 10 Products by Revenue")

top_products = (
    filtered_df.groupby("Product ID", as_index=False)["Revenue"]
    .sum()
    .sort_values("Revenue", ascending=False)
    .head(10)
)

fig = px.bar(
    top_products,
    x="Product ID",
    y="Revenue",
    color="Revenue",
    title="Top Revenue Generating Products",
    text_auto=".2s"
)

st.plotly_chart(fig, use_container_width=True)

st.markdown("---")


# ==========================================
# WEATHER ANALYSIS
# ==========================================

st.subheader("🌦 Weather Impact on Sales")

weather = (
    filtered_df.groupby("Weather Condition", as_index=False)["Units Sold"]
    .mean()
)

fig = px.bar(
    weather,
    x="Weather Condition",
    y="Units Sold",
    color="Weather Condition",
    title="Average Units Sold by Weather"
)

st.plotly_chart(fig, use_container_width=True)

st.markdown("---")


# ==========================================
# SEASONAL ANALYSIS
# ==========================================

st.subheader("🍂 Seasonal Demand")

season = (
    filtered_df.groupby("Seasonality", as_index=False)["Units Sold"]
    .sum()
)

fig = px.bar(
    season,
    x="Seasonality",
    y="Units Sold",
    color="Seasonality",
    title="Units Sold by Season"
)

st.plotly_chart(fig, use_container_width=True)

st.markdown("---")


# ==========================================
# DISCOUNT ANALYSIS
# ==========================================

st.subheader("💰 Discount vs Sales")

fig = px.scatter(
    filtered_df,
    x="Discount",
    y="Units Sold",
    color="Category",
    size="Revenue",
    hover_data=["Product ID"],
    title="Discount Impact on Sales"
)

st.plotly_chart(fig, use_container_width=True)

st.markdown("---")


# ==========================================
# INVENTORY RECOMMENDATIONS
# ==========================================

st.subheader("📦 Inventory Intelligence")

recommendation_df = filtered_df[
    [
        "Product ID",
        "Category",
        "Region",
        "Inventory Level",
        "Predicted Units Sold",
        "Stockout Risk",
        "Overstock Risk",
        "Reorder Quantity",
        "Recommendation"
    ]
]

st.dataframe(
    recommendation_df,
    use_container_width=True,
    height=500
)

st.markdown("---")


# ==========================================
# HIGH RISK PRODUCTS
# ==========================================

st.subheader("🚨 High Risk Products")

risk = filtered_df[
    (filtered_df["Stockout Risk"] == "High") |
    (filtered_df["Overstock Risk"] == "High")
]

st.dataframe(
    risk[
        [
            "Product ID",
            "Category",
            "Inventory Level",
            "Predicted Units Sold",
            "Stockout Risk",
            "Overstock Risk",
            "Recommendation"
        ]
    ],
    use_container_width=True
)

st.markdown("---")
# ==========================================
# DOWNLOAD REPORT
# ==========================================

st.subheader("📥 Download Report")

csv = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="⬇ Download Filtered Inventory Report",
    data=csv,
    file_name="inventory_report.csv",
    mime="text/csv",
)

st.markdown("---")

# ==========================================
# SUMMARY STATISTICS
# ==========================================

st.subheader("📊 Summary Statistics")

st.dataframe(filtered_df.describe(), use_container_width=True)

st.markdown("---")

# ==========================================
# BUSINESS INSIGHTS
# ==========================================

st.subheader("💡 Business Insights")

total_products = filtered_df["Product ID"].nunique()
high_stockout = (filtered_df["Stockout Risk"] == "High").sum()
high_overstock = (filtered_df["Overstock Risk"] == "High").sum()

top_category = (
    filtered_df.groupby("Category")["Revenue"]
    .sum()
    .idxmax()
)

top_region = (
    filtered_df.groupby("Region")["Revenue"]
    .sum()
    .idxmax()
)

avg_forecast = filtered_df["Predicted Units Sold"].mean()

st.success(f"✅ Total Products Analysed : {total_products}")

st.warning(f"⚠ High Stockout Risk Products : {high_stockout}")

st.error(f"🚨 High Overstock Risk Products : {high_overstock}")

st.info(f"🏆 Highest Revenue Category : {top_category}")

st.info(f"🌍 Highest Revenue Region : {top_region}")

st.info(f"🤖 Average Predicted Demand : {avg_forecast:.2f}")

st.markdown("---")

# ==========================================
# FINAL INVENTORY RECOMMENDATIONS
# ==========================================

st.subheader("📦 Inventory Recommendations")

recommendation_counts = (
    filtered_df["Recommendation"]
    .value_counts()
    .reset_index()
)

recommendation_counts.columns = [
    "Recommendation",
    "Count"
]

fig = px.bar(
    recommendation_counts,
    x="Recommendation",
    y="Count",
    color="Recommendation",
    title="Recommendation Distribution",
    text_auto=True
)

st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# ==========================================
# PROJECT INFORMATION
# ==========================================

st.subheader("ℹ About Project FORESIGHT")

st.markdown("""
### Project Objective

Project FORESIGHT is an AI-powered Demand Forecasting and Inventory Intelligence platform.

It helps businesses to:

- Predict future product demand
- Detect stockout risks
- Detect overstock situations
- Generate intelligent reorder recommendations
- Improve inventory planning
- Support business decision making

### Machine Learning Model

- Random Forest Regressor

### Dataset

Retail Store Inventory Dataset (Kaggle)

### Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Plotly
- Streamlit
""")

st.markdown("---")

# ==========================================
# FOOTER
# ==========================================

st.markdown(
"""
---
<center>

## 📦 Project FORESIGHT

AI Powered Demand Forecasting & Inventory Intelligence

Developed using Python • Machine Learning • Streamlit • Plotly



</center>
""",
unsafe_allow_html=True
)