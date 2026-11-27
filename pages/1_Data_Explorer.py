import streamlit as st
import pandas as pd
import plotly.express as px

# -------------------------
# Page configuration
# -------------------------

st.set_page_config(
    page_title="Credit Risk Explorer",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Credit Risk Explorer")
st.write("Explore customer data through interactive visualizations.")

# -------------------------
# Load the dataset
# -------------------------

@st.cache_data
def load_data():
    return pd.read_csv("Dataset/credit_risk.csv")

df = load_data()

# -------------------------
# Dataset overview
# -------------------------

st.subheader("Dataset Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Customers", f"{len(df):,}")

with col2:
    st.metric("Variables", f"{df.shape[1]:,}")

with col3:
    st.metric("Missing Values", f"{df.isna().sum().sum():,}")

# -------------------------
# Display the data
# -------------------------

with st.expander("View dataset"):
    st.dataframe(df, use_container_width=True)

# Interactive Data Explorer
st.subheader("Explore Your Customers")

# Default Status Distribution
# -----------------------------------------
# Default Status Overview
# -----------------------------------------
st.subheader("Default Status Overview")

# Count customers in each default category
default_counts = (
    df["DEFAULT"]
    .map({0: "Did not default", 1: "Defaulted"})
    .value_counts()
    .reindex(["Did not default", "Defaulted"], fill_value=0)
    .reset_index()
)

default_counts.columns = ["Default Status", "Customers"]

# Calculate summary metrics
total_customers = len(df)
defaulted_customers = (df["DEFAULT"] == 1).sum()
non_defaulted_customers = (df["DEFAULT"] == 0).sum()

default_rate = (
    defaulted_customers / total_customers * 100
    if total_customers > 0
    else 0
)

# Arrange the metrics and chart side by side
metrics_col, chart_col = st.columns([1, 1.5])

with metrics_col:
    st.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

    st.metric(
        "Customers who defaulted",
        f"{defaulted_customers:,}"
    )

    st.metric(
        "Default Rate",
        f"{default_rate:.1f}%"
    )

with chart_col:
    fig_default = px.pie(
        default_counts,
        names="Default Status",
        values="Customers",
        title="Customer Default Distribution",
        hole=0.45,
    )

    fig_default.update_traces(
        textinfo="percent+label",
        hovertemplate=(
            "%{label}<br>"
            "Customers: %{value:,}<br>"
            "Percentage: %{percent}"
            "<extra></extra>"
        )
    )

    fig_default.update_layout(
        legend_title_text="Default Status",
        height=300,
        margin=dict(t=40, b=5, l=5, r=5)
    )

    st.plotly_chart(
        fig_default,
        use_container_width=True
    )

# Filter by default status
default_status = st.selectbox(
    "Filter by default status",
    ["All customers", "Defaulted", "Did not default"]
)

if default_status == "Defaulted":
    filtered_df = df[df["DEFAULT"] == 1].copy()
elif default_status == "Did not default":
    filtered_df = df[df["DEFAULT"] == 0].copy()
else:
    filtered_df = df.copy()

st.metric("Customers in selection", f"{len(filtered_df):,}")

# Identify numerical columns
numeric_columns = filtered_df.select_dtypes(
    include="number"
).columns.tolist()

# -----------------------------------------
# ROW 1: Chart controls and section headings
# -----------------------------------------
control_left, control_right = st.columns(2)

with control_left:
    st.subheader("Numerical Variables")

    if numeric_columns:
        selected_numeric = st.selectbox(
            "Choose a numerical variable",
            numeric_columns,
            key="numeric_variable"
        )

        numeric_chart_type = st.radio(
            "Choose chart type",
            ["Histogram", "Box plot"],
            horizontal=True,
            key="numeric_chart_type"
        )

with control_right:
    st.subheader("Gambling Habits")
    st.caption(
        "Explore the distribution of customers across "
        "gambling Habits."
    )

# -----------------------------------------
# ROW 2: Charts
# Both charts begin at the same height.
# -----------------------------------------
chart_left, chart_right = st.columns(2)

with chart_left:
    if numeric_columns:
        if numeric_chart_type == "Histogram":
            fig_numeric = px.histogram(
                filtered_df,
                x=selected_numeric,
                title=f"Distribution of {selected_numeric}",
                marginal="box"
            )
        else:
            fig_numeric = px.box(
                filtered_df,
                y=selected_numeric,
                title=f"Distribution of {selected_numeric}"
            )

        st.plotly_chart(
            fig_numeric,
            use_container_width=True
        )
    else:
        st.info("No numerical variables are available.")

with chart_right:
    category_counts = (
        filtered_df["CAT_GAMBLING"]
        .fillna("Missing")
        .astype(str)
        .value_counts()
        .rename_axis("Gambling Category")
        .reset_index(name="Customers")
    )

    fig_category = px.bar(
        category_counts,
        x="Gambling Category",
        y="Customers",
        title="Customer Distribution by Gambling Category",
        text="Customers"
    )

    st.plotly_chart(
        fig_category,
        use_container_width=True
    )