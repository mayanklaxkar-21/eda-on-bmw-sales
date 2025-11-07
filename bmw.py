import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

# Configuration
st.set_page_config(page_title="BMW Sales EDA Pro+", layout="wide")
BMW_COLORS = {'primary': '#1C69D4', 'accent': '#00D4FF', 'gradient': 'Blues'}

@st.cache_data
def load_data(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df.rename(columns={"Sales_Volume": "Sales"}, inplace=True, errors='ignore')
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce").astype("Int64")
    df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce")
    for c in ["Region", "Model", "Fuel_Type"]:
        df[c] = df.get(c, "Unknown")
    df.dropna(subset=["Year", "Sales"], inplace=True)
    return df.reset_index(drop=True)

# Load data
try:
    df = load_data("BMW sales data (2010-2024) (1).csv")
except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

# Header
st.markdown("<h1 style='text-align:center;color:#00D4FF;'>🚗 BMW Sales EDA Pro+</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;color:#a9d6ff;'>Interactive Analysis · Outliers · Insights</p>", unsafe_allow_html=True)
st.markdown("---")

# Sidebar filters
st.sidebar.header("🔧 Filters")
min_year, max_year = int(df["Year"].min()), int(df["Year"].max())
year_range = st.sidebar.slider("Year Range", min_year, max_year, (min_year, max_year))
regions = st.sidebar.multiselect("Region(s)", sorted(df["Region"].unique()))
models = st.sidebar.multiselect("Model(s)", sorted(df["Model"].unique()))
fuel_types = st.sidebar.multiselect("Fuel Type(s)", sorted(df["Fuel_Type"].unique()))

# Apply filters
filtered = df[df["Year"].between(year_range[0], year_range[1])]
if regions: filtered = filtered[filtered["Region"].isin(regions)]
if models: filtered = filtered[filtered["Model"].isin(models)]
if fuel_types: filtered = filtered[filtered["Fuel_Type"].isin(fuel_types)]
if filtered.empty:
    st.warning("No data matches the filters.")
    st.stop()

# KPI metrics
sales_by_year = filtered.groupby("Year", as_index=False)["Sales"].sum().sort_values("Year")
total_sales, avg_sales = int(filtered["Sales"].sum()), int(filtered["Sales"].mean())
yoy = ((sales_by_year.iloc[-1]["Sales"] / sales_by_year.iloc[-2]["Sales"] - 1) * 100) if len(sales_by_year) > 1 and sales_by_year.iloc[-2]["Sales"] != 0 else 0

k1, k2, k3, k4 = st.columns(4)
k1.metric("💰 Total Sales", f"{total_sales:,}")
k2.metric("📊 Avg Sales", f"{avg_sales:,}")
k3.metric("📈 YOY Growth", f"{yoy:+.1f}%")
k4.metric("🧾 Records", f"{len(filtered):,}")
st.markdown("---")

# Tabs
tab_over, tab_analysis, tab_stats, tab_smart = st.tabs(["📈 Overview", "🔍 Advanced Analysis", "📋 Summary & Explorer", "🧠 Smart Insights"])

with tab_over:
    st.subheader("Yearly Trend & Top Categories")
    fig = px.line(sales_by_year, x="Year", y="Sales", markers=True, title="Yearly Total Sales")
    fig.update_layout(template="plotly_dark", height=420)
    st.plotly_chart(fig, use_container_width=True)
    
    c1, c2 = st.columns(2)
    with c1:
        reg = filtered.groupby("Region", as_index=False)["Sales"].sum().sort_values("Sales", ascending=False)
        st.plotly_chart(px.bar(reg, x="Region", y="Sales", color="Sales", color_continuous_scale=BMW_COLORS['gradient'], title="Sales by Region"), use_container_width=True)
    with c2:
        top = filtered.groupby("Model", as_index=False)["Sales"].sum().nlargest(10, "Sales")
        st.plotly_chart(px.bar(top, x="Sales", y="Model", orientation="h", color="Sales", color_continuous_scale=BMW_COLORS['gradient'], title="Top 10 Models"), use_container_width=True)

with tab_analysis:
    st.subheader("Sales Distribution & Outlier Insights")
    c1, c2 = st.columns([2, 1])
    with c1:
        fig_hist = px.histogram(filtered, x="Sales", nbins=50, color_discrete_sequence=["#1C69D4"], title="Sales Distribution")
        fig_hist.update_layout(template="plotly_dark", height=420)
        st.plotly_chart(fig_hist, use_container_width=True)
    with c2:
        st.dataframe(filtered["Sales"].describe().to_frame("Sales Summary"), height=220)
    
    st.markdown("### 📦 Boxplot by Region (Outlier Detection)")
    top_regions = filtered.groupby("Region")["Sales"].sum().nlargest(10).index.tolist()
    fig_box = px.box(filtered[filtered["Region"].isin(top_regions)], x="Region", y="Sales", color="Region", points="outliers", title="Regional Sales Spread")
    fig_box.update_layout(template="plotly_dark", height=420, showlegend=False)
    st.plotly_chart(fig_box, use_container_width=True)
    
    st.markdown("### 🔗 Correlation Heatmap")
    num = filtered.select_dtypes(include=[np.number])
    if num.shape[1] >= 2:
        st.plotly_chart(px.imshow(num.corr(), text_auto=True, aspect="auto", title="Numeric Feature Correlation", color_continuous_scale=BMW_COLORS['gradient']), use_container_width=True)
    else:
        st.info("Not enough numeric columns for correlation.")

with tab_stats:
    st.subheader("Summary Viewer & Data Explorer")
    group_by = st.selectbox("Group by", ["Region", "Model", "Fuel_Type"], 0)
    agg_funcs = st.multiselect("Aggregations", ["mean", "median", "sum", "count", "min", "max", "std"], ["mean", "sum"])
    if agg_funcs:
        grouped = filtered.groupby(group_by)["Sales"].agg(agg_funcs).reset_index()
        st.dataframe(grouped, use_container_width=True, height=300)
    
    st.markdown("### 🔍 Search & Explore")
    search = st.text_input("Search keyword")
    limit = st.selectbox("Rows to show", [10, 25, 50, 100], 1)
    data_show = filtered
    if search:
        mask = data_show.astype(str).apply(lambda r: r.str.contains(search, case=False, na=False)).any(axis=1)
        data_show = data_show[mask]
    st.dataframe(data_show.head(limit), use_container_width=True, height=320)
    st.caption(f"Showing {min(limit, len(data_show))} of {len(data_show):,} rows")

with tab_smart:
    st.subheader("🤖 Smart Insights 2.0")
    try:
        yr = filtered.groupby("Year", as_index=False)["Sales"].sum().sort_values("Year")
        yr["YoY"] = yr["Sales"].pct_change() * 100
        best_y, worst_y = yr.loc[yr["YoY"].idxmax()], yr.loc[yr["YoY"].idxmin()]
        
        region_sales = filtered.groupby("Region", as_index=False)["Sales"].sum()
        top_region = region_sales.loc[region_sales["Sales"].idxmax(), "Region"]
        high_regions = region_sales[region_sales["Sales"] > filtered["Sales"].mean()]["Region"].tolist()
        
        mg = filtered.groupby(["Model", "Year"])["Sales"].sum().reset_index()
        mg["YoY"] = mg.groupby("Model")["Sales"].pct_change() * 100
        fast = mg.dropna().sort_values("YoY", ascending=False).iloc[0]
        
        st.success(f"📈 Best Growth Year: {int(best_y['Year'])} (+{best_y['YoY']:.1f}%)")
        st.warning(f"📉 Worst Growth Year: {int(worst_y['Year'])} ({worst_y['YoY']:.1f}%)")
        st.info(f"🌍 Top Region: {top_region}")
        st.markdown(f"✅ Above Avg Regions: {', '.join(high_regions)}")
        st.markdown(f"🚗 Fastest Growing Model: {fast['Model']} (+{fast['YoY']:.1f}%)")
        st.markdown("---")
        st.markdown(f"""**In {int(best_y['Year'])}**, BMW achieved its peak growth of **{best_y['YoY']:.1f}%**, 
        driven by strong performance in **{top_region}** and surging **{fast['Model']}** sales.
        Despite a dip in **{int(worst_y['Year'])}**, {len(high_regions)} regions remained above average.""")
    except Exception as e:
        st.error(f"Not enough data for insights — {e}")
    
    st.markdown("---")
    st.subheader("🌍 Sales Hierarchy (Region → Model → Fuel Type)")
    try:
        fig_sb = px.sunburst(filtered, path=["Region", "Model", "Fuel_Type"], values="Sales", color="Sales", color_continuous_scale=BMW_COLORS['gradient'])
        fig_sb.update_layout(template="plotly_dark", height=600)
        st.plotly_chart(fig_sb, use_container_width=True)
    except Exception as e:
        st.warning(f"Cannot create sunburst: {e}")

st.markdown("---")
st.markdown("<div style='text-align:center;color:#888;'>BMW Sales EDA Pro+ · MAYANK LAXKAR | TANISH PANWAR | VISHAL KUMAWAT</div>", unsafe_allow_html=True)