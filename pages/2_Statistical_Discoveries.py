import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


# =========================
# PAGE CONFIGURATION
# =========================

st.set_page_config(
    page_title="Analytics",
    page_icon="📈",
    layout="wide"
)


# =========================
# LOAD DATA
# =========================

@st.cache_data
def load_data():
    return pd.read_csv("Dataset/credit_risk.csv")


DATA = load_data()


# =========================
# CONFIGURATION
# =========================

INCOME_DEBT_BINS = [
    0, 5_000, 15_000, 30_000, 50_000,
    70_000, 100_000, 200_000, 500_000,
    1_000_000, np.inf
]

EXPENSE_CATEGORIES = [
    "CLOTHING",
    "EDUCATION",
    "ENTERTAINMENT",
    "FINES",
    "GAMBLING",
    "GROCERIES",
    "HEALTH",
    "HOUSING",
    "TAX",
    "TRAVEL",
    "UTILITIES",
    "EXPENDITURE"
]

INCOME_DEBT_LABELS = [
    "0–5k",
    "5k–15k",
    "15k–30k",
    "30k–50k",
    "50k–70k",
    "70k–100k",
    "100k–200k",
    "200k–500k",
    "500k–1m",
    "1m+"
]

DEBT_INCOME_RATIO_BINS = [
    1, 5, 10, 15, 20, 25, 30, np.inf
]

DEBT_INCOME_RATIO_LABELS = [
    "1–5",
    "5–10",
    "10–15",
    "15–20",
    "20–25",
    "25–30",
    "30+"
]

# =========================
# CHART COLOR PALETTES
# =========================

# Shared palette for income and debt ranges
RANGE_COLORS = [
    "#636EFA",  # Blue
    "#EF553B",  # Red-orange
    "#00CC96",  # Green
    "#AB63FA",  # Purple
    "#FFA15A",  # Orange
    "#19D3F3",  # Cyan
    "#FF6692",  # Pink
    "#B6E880",  # Light green
    "#FF97FF",  # Magenta
    "#FECB52"   # Yellow
]

# A consistent color mapping for each income/debt range
RANGE_COLOR_MAP = dict(
    zip(INCOME_DEBT_LABELS, RANGE_COLORS)
)

# Colors for debt-to-income ratio ranges
RATIO_COLORS = [
    "#636EFA",
    "#EF553B",
    "#00CC96",
    "#AB63FA",
    "#FFA15A",
    "#19D3F3",
    "#FF6692"
]

RATIO_COLOR_MAP = dict(
    zip(DEBT_INCOME_RATIO_LABELS, RATIO_COLORS)
)

# Colors for credit card ownership
CREDIT_CARD_COLOR_MAP = {
    0: "#636EFA",  # Non-holders
    1: "#EF553B"   # Holders
}

# =========================
# HELPER FUNCTIONS
# =========================

def add_range_group(data, column, bins, labels, new_column):
    """Group numeric values into intervals."""
    result = data.copy()

    result[new_column] = pd.cut(
        result[column],
        bins=bins,
        labels=labels,
        right=False,
        include_lowest=True
    )

    return result


def default_summary(data):
    """
    Summarize default and non-default counts and percentages.
    DEFAULT = 1 means defaulted.
    DEFAULT = 0 means did not default.
    """
    target = data["DEFAULT"]
    target = target[target.isin([0, 1])]

    total = len(target)
    defaults = (target == 1).sum()
    non_defaults = (target == 0).sum()

    return pd.Series({
        "Customers": total,
        "Defaults": defaults,
        "Default %": defaults / total * 100 if total else np.nan,
        "Non-defaults": non_defaults,
        "Non-default %": non_defaults / total * 100 if total else np.nan
    })


def calculate_default_rates(data, group_column):
    """Calculate default statistics for each group."""
    results = (
        data.dropna(subset=[group_column])
        .groupby(group_column, observed=False)
        .apply(default_summary, include_groups=False)
        .reset_index()
    )

    return results


def display_default_analysis(data, group_column, title, chart_key):
    """Display a default-rate table and a corresponding chart."""

    st.subheader(title)

    results = calculate_default_rates(data, group_column)

    if results.empty:
        st.info("No data is available for this analysis.")
        return

    results["Default %"] = results["Default %"].round(2)
    results["Non-default %"] = results["Non-default %"].round(2)

    # Choose the appropriate color palette for this analysis.
    if group_column in ["INCOME_RANGE", "DEBT_RANGE"]:
        color_map = RANGE_COLOR_MAP

    elif group_column == "DEBT_INCOME_RANGE":
        color_map = RATIO_COLOR_MAP

    else:
        color_map = CREDIT_CARD_COLOR_MAP

    # Make credit card ownership labels easier to understand.
    if group_column == "CAT_CREDIT_CARD":
        results[group_column] = results[group_column].map({
            0: "Non-Holders",
            1: "Credit Card Holders"
        })

        color_map = {
            "Non-Holders": CREDIT_CARD_COLOR_MAP[0],
            "Credit Card Holders": CREDIT_CARD_COLOR_MAP[1]
        }

    chart_col, table_col = st.columns([1.2, 1])

    with chart_col:
        fig = px.bar(
            results,
            x=group_column,
            y="Default %",
            color=group_column,
            color_discrete_map=color_map,
            title="Default Rate by Group",
            text="Default %",
            hover_data=[
                "Customers",
                "Defaults",
                "Non-defaults"
            ],
            labels={
                group_column: title.replace(
                    "Default Rates by ", ""
                ),
                "Default %": "Default Rate (%)"
            }
        )

        fig.update_traces(
            texttemplate="%{text:.1f}%",
            textposition="outside",
            cliponaxis=False
        )

        fig.update_layout(
            yaxis_title="Default Rate (%)",
            xaxis_title="",
            yaxis_ticksuffix="%",
            height=400,
            showlegend=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            key=f"{chart_key}_chart"
        )

    with table_col:
        st.markdown("#### Detailed Results")

        st.dataframe(
            results,
            hide_index=True,
            use_container_width=True,
            key=f"{chart_key}_table"
        )


# =========================
# PAGE TITLE
# =========================

st.title("📈 Analytics")

st.write(
    "Relations between customer characteristics to credit default "
    "and examination of differences across income, debt, and other categories."
)

st.caption(
    "These analyses describe associations in the dataset; "
    "they do not establish that a characteristic causes default."
)


# =========================
# VALIDATION
# =========================

required_columns = [
    "DEFAULT",
    "INCOME",
    "DEBT",
    "R_DEBT_INCOME",
    "CAT_CREDIT_CARD"
]

missing_columns = [
    column for column in required_columns
    if column not in DATA.columns
]

if missing_columns:
    st.error(
        f"The dataset is missing required columns: {missing_columns}"
    )
    st.stop()

# Ensure the default target contains only the expected values.
valid_default_values = DATA["DEFAULT"].dropna().isin([0, 1])

if not valid_default_values.all():
    st.warning(
        "Some DEFAULT values are neither 0 nor 1. "
        "They will be excluded from the default-rate calculations."
    )


# =========================
# PREPARE GROUPED DATA
# =========================

df_income = add_range_group(
    DATA,
    "INCOME",
    INCOME_DEBT_BINS,
    INCOME_DEBT_LABELS,
    "INCOME_RANGE"
)

df_debt = add_range_group(
    DATA,
    "DEBT",
    INCOME_DEBT_BINS,
    INCOME_DEBT_LABELS,
    "DEBT_RANGE"
)

df_ratio = add_range_group(
    DATA,
    "R_DEBT_INCOME",
    DEBT_INCOME_RATIO_BINS,
    DEBT_INCOME_RATIO_LABELS,
    "DEBT_INCOME_RANGE"
)


# =========================
# 1. DEFAULT RATES BY INCOME
# =========================

st.divider()

display_default_analysis(
    df_income,
    "INCOME_RANGE",
    "Default Rates by Income Range",
    "income"
)


# =========================
# 2. DEFAULT RATES BY DEBT
# =========================

st.divider()

display_default_analysis(
    df_debt,
    "DEBT_RANGE",
    "Default Rates by Debt Range",
    "debt"
)


# =========================
# 3. DEFAULT RATES BY DEBT/INCOME RATIO
# =========================

st.divider()

display_default_analysis(
    df_ratio,
    "DEBT_INCOME_RANGE",
    "Default Rates by Debt-to-Income Ratio",
    "debt_income_ratio"
)


# =========================
# 4. DEFAULT RATES BY CREDIT CARD OWNERSHIP
# =========================

st.divider()

display_default_analysis(
    DATA,
    "CAT_CREDIT_CARD",
    "Default Rates by Credit Card Ownership",
    "credit_card"
)


# =========================
# END OF CURRENT ANALYSES
# =========================


#-----------------------------------------------------------------------------------------------------------------
# =========================
# DEBT STATISTICS BY INCOME RANGE
# =========================

st.divider()
st.subheader("Debt Statistics by Income Range")

# -----------------------------------------
# 1. Prepare chart data
# -----------------------------------------

chart_data = DATA[["INCOME", "DEBT"]].copy()

chart_data["INCOME_RANGE"] = pd.cut(
    chart_data["INCOME"],
    bins=INCOME_DEBT_BINS,
    labels=INCOME_DEBT_LABELS,
    right=False
)

chart_data = chart_data.dropna(
    subset=["INCOME_RANGE", "DEBT"]
)

# -----------------------------------------
# 2. Calculate statistics for the table
# -----------------------------------------

debt_by_income = (
    chart_data
    .groupby("INCOME_RANGE", observed=False)["DEBT"]
    .agg(["count", "mean", "min", "max"])
    .reset_index()
)

debt_by_income = debt_by_income.rename(columns={
    "INCOME_RANGE": "Income Range",
    "count": "Count",
    "mean": "Average Debt",
    "min": "Minimum Debt",
    "max": "Maximum Debt"
})

# Display minimum and maximum as an interval
debt_by_income["Debt Range"] = debt_by_income.apply(
    lambda row: (
        f"{row['Minimum Debt']:,.2f} – {row['Maximum Debt']:,.2f}"
        if pd.notna(row["Minimum Debt"])
        and pd.notna(row["Maximum Debt"])
        else "N/A"
    ),
    axis=1
)

# Round numeric values
numeric_columns = [
    "Average Debt",
    "Minimum Debt",
    "Maximum Debt"
]

debt_by_income[numeric_columns] = (
    debt_by_income[numeric_columns].round(2)
)

# Arrange columns
debt_by_income = debt_by_income[
    [
        "Income Range",
        "Count",
        "Average Debt",
        "Minimum Debt",
        "Maximum Debt",
        "Debt Range"
    ]
]

# -----------------------------------------
# 3. Display the statistics table
# -----------------------------------------

with st.expander("📋 Debt Summary — View Statistics"):
    st.dataframe(
        debt_by_income,
        hide_index=True,
        use_container_width=True
    )

# -----------------------------------------
# 4. Create box plot and average markers
# -----------------------------------------

trace_groups = {}
fig_debt = go.Figure()

for income_range in INCOME_DEBT_LABELS:

    group = chart_data[
        chart_data["INCOME_RANGE"] == income_range
    ]

    if group.empty:
        continue

    stats = group["DEBT"].agg(
        ["count", "mean", "min", "max"]
    )

    range_width = stats["max"] - stats["min"]

    hover_info = (
        f"Income range: {income_range}<br>"
        f"Customers: {int(stats['count']):,}<br>"
        f"Average debt: {stats['mean']:,.2f}<br>"
        f"Minimum debt: {stats['min']:,.2f}<br>"
        f"Maximum debt: {stats['max']:,.2f}<br>"
        f"Range width: {range_width:,.2f}"
    )

    trace_groups[income_range] = []

    # Box plot
    trace_groups[income_range].append(len(fig_debt.data))

    fig_debt.add_trace(
        go.Box(
            y=group["DEBT"],
            name=income_range,
            boxpoints="outliers",
            customdata=np.full(
                (len(group), 1),
                hover_info
            ),
            hovertemplate="%{customdata[0]}<extra></extra>"
        )
    )

    # Average debt marker
    trace_groups[income_range].append(len(fig_debt.data))

    fig_debt.add_trace(
        go.Scatter(
            x=[income_range],
            y=[stats["mean"]],
            mode="markers",
            name=f"Average — {income_range}",
            marker=dict(
                symbol="diamond",
                size=10
            ),
            hovertemplate=(
                f"Income range: {income_range}<br>"
                f"Average debt: {stats['mean']:,.2f}"
                "<extra></extra>"
            )
        )
    )

# -----------------------------------------
# 5. Create dropdown menu
# -----------------------------------------

buttons = [
    {
        "label": "All income ranges",
        "method": "update",
        "args": [
            {"visible": [True] * len(fig_debt.data)},
            {"title": "Debt Distribution by Income Range"}
        ]
    }
]

for income_range, indexes in trace_groups.items():

    visible = [False] * len(fig_debt.data)

    for index in indexes:
        visible[index] = True

    buttons.append({
        "label": income_range,
        "method": "update",
        "args": [
            {"visible": visible},
            {"title": f"Debt Distribution — Income {income_range}"}
        ]
    })

# -----------------------------------------
# 6. Configure chart
# -----------------------------------------

fig_debt.update_layout(
    title="Debt Distribution by Income Range",
    xaxis_title="Income Range",
    yaxis_title="Debt",
    template="plotly_white",
    height=650,
    updatemenus=[
        {
            "buttons": buttons,
            "direction": "down",
            "x": 0,
            "y": 1.12,
            "xanchor": "left",
            "yanchor": "top"
        }
    ],
    margin=dict(
        l=70,
        r=40,
        t=140,
        b=70
    )
)

# -----------------------------------------
# 7. Display chart in Streamlit
# -----------------------------------------

st.plotly_chart(
    fig_debt,
    use_container_width=True
)

# =========================
# EXPENSE STATISTICS BY INCOME RANGE
# =========================

st.divider()
st.subheader("Expense Statistics by Income Range")

# 1. Select the expense period.
expense_period = st.radio(
    "Select expense period",
    options=["6", "12"],
    format_func=lambda period: f"{period} MONTHS",
    horizontal=True,
    key="expense_period_selector"
)

expense_columns = [
    f"T_{category}_{expense_period}"
    for category in EXPENSE_CATEGORIES
]

# 3. Validate that the required columns exist.
missing_expense_columns = [
    column for column in expense_columns
    if column not in DATA.columns
]

if missing_expense_columns:
    st.error(
        "The following expense columns are missing from the dataset: "
        + ", ".join(missing_expense_columns)
    )

else:
    # 4. Prepare the analysis data.
    expense_chart_data = DATA[
        ["INCOME", *expense_columns]
    ].copy()

    expense_chart_data["INCOME_RANGE"] = pd.cut(
        expense_chart_data["INCOME"],
        bins=INCOME_DEBT_BINS,
        labels=INCOME_DEBT_LABELS,
        right=False,
        include_lowest=True
    )

    expense_chart_data = expense_chart_data.dropna(
        subset=["INCOME_RANGE"]
    )

    # 5. Create readable expense category names.
    expense_category_names = {
        column: column.replace(f"T_", "").replace(
            f"_{expense_period}", ""
        ).replace("_", " ").title()
        for column in expense_columns
    }

    available_categories = list(expense_category_names.values())

    # 6. Add independent chart filters.
    filter_col1, filter_col2 = st.columns(2)

    with filter_col1:
        selected_expense_category = st.selectbox(
            "Expense category",
            options=available_categories,
            key="expense_category_selector"
        )

    with filter_col2:
        selected_income_range = st.selectbox(
            "Income range",
            options=["All income ranges", *INCOME_DEBT_LABELS],
            key="expense_income_range_selector"
        )

    # Map the selected display name back to its dataset column.
    selected_expense_column = next(
        column
        for column, category_name in expense_category_names.items()
        if category_name == selected_expense_category
    )

    # 7. Prepare chart data for the selected category.
    selected_chart_data = expense_chart_data[
        ["INCOME_RANGE", selected_expense_column]
    ].copy()

    selected_chart_data = selected_chart_data.dropna(
        subset=[selected_expense_column]
    )

    selected_chart_data = selected_chart_data.rename(
        columns={selected_expense_column: "Expense"}
    )

    # Apply the income-range filter if one was selected.
    if selected_income_range != "All income ranges":
        selected_chart_data = selected_chart_data[
            selected_chart_data["INCOME_RANGE"]
            == selected_income_range
        ]

    # 8. Calculate statistics for the summary table.
    expense_summary = (
        selected_chart_data
        .groupby("INCOME_RANGE", observed=False)["Expense"]
        .agg(
            Count="count",
            Average="mean",
            Minimum="min",
            Maximum="max"
        )
        .reset_index()
    )

    expense_summary = expense_summary.rename(
        columns={"INCOME_RANGE": "Income Range"}
    )

    expense_summary["Spending Range"] = expense_summary.apply(
        lambda row: (
            f"{row['Minimum']:,.2f} – {row['Maximum']:,.2f}"
            if pd.notna(row["Minimum"])
            and pd.notna(row["Maximum"])
            else "N/A"
        ),
        axis=1
    )

    expense_summary[
        ["Average", "Minimum", "Maximum"]
    ] = expense_summary[
        ["Average", "Minimum", "Maximum"]
    ].round(2)

    # Keep only the columns intended for display.
    expense_summary = expense_summary[
        [
            "Income Range",
            "Count",
            "Average",
            "Minimum",
            "Maximum",
            "Spending Range"
        ]
    ]

    # 9. Display the summary table in an expander.
    with st.expander("📋 Expense Summary — View Statistics"):
        if expense_summary.empty:
            st.info("No expense data is available for these filters.")
        else:
            st.dataframe(
                expense_summary,
                hide_index=True,
                use_container_width=True
            )

    # 10. Create the box plot and average markers.
    fig_expense = go.Figure()

    if selected_chart_data.empty:
        st.info("No expense data is available for these filters.")

    else:
        income_ranges_to_plot = (
            [selected_income_range]
            if selected_income_range != "All income ranges"
            else INCOME_DEBT_LABELS
        )

        for income_range in income_ranges_to_plot:
            group = selected_chart_data[
                selected_chart_data["INCOME_RANGE"] == income_range
            ]

            if group.empty:
                continue

            stats = group["Expense"].agg(
                ["count", "mean", "min", "max"]
            )

            hover_info = (
                f"Income range: {income_range}<br>"
                f"Expense category: {selected_expense_category}<br>"
                f"Customers: {int(stats['count']):,}<br>"
                f"Average: {stats['mean']:,.2f}<br>"
                f"Minimum: {stats['min']:,.2f}<br>"
                f"Maximum: {stats['max']:,.2f}<br>"
                f"Spending range: "
                f"{stats['min']:,.2f} – {stats['max']:,.2f}"
            )

            fig_expense.add_trace(
                go.Box(
                    y=group["Expense"],
                    name=str(income_range),
                    boxpoints="outliers",
                    customdata=np.full(
                        (len(group), 1),
                        hover_info
                    ),
                    hovertemplate=(
                        "%{customdata[0]}<extra></extra>"
                    ),
                    showlegend=False
                )
            )

            fig_expense.add_trace(
                go.Scatter(
                    x=[str(income_range)],
                    y=[stats["mean"]],
                    mode="markers",
                    name=f"Average — {income_range}",
                    marker=dict(
                        symbol="diamond",
                        size=10
                    ),
                    hovertemplate=(
                        f"Income range: {income_range}<br>"
                        f"Expense category: "
                        f"{selected_expense_category}<br>"
                        f"Average: {stats['mean']:,.2f}"
                        "<extra></extra>"
                    )
                )
            )

        # 11. Configure the chart.
        chart_title = (
            f"{selected_expense_category} — "
            f"{expense_period} Spending by Income Range"
        )

        if selected_income_range != "All income ranges":
            chart_title = (
                f"{selected_expense_category} — "
                f"{expense_period} Spending "
                f"for Income {selected_income_range}"
            )

        fig_expense.update_layout(
            title=chart_title,
            xaxis_title="Income Range",
            yaxis_title="Expense Amount",
            template="plotly_white",
            height=600,
            margin=dict(
                l=70,
                r=40,
                t=100,
                b=70
            )
        )

        st.plotly_chart(
            fig_expense,
            use_container_width=True,
            key="expense_distribution_chart"
        )

# =========================
# EXPENSE STATISTICS BY DEBT RANGE
# =========================

st.divider()
st.subheader("Expense Statistics by Debt Range")

# 1. Select the expense period.
debt_expense_period = st.radio(
    "Select expense period",
    options=["6", "12"],
    format_func=lambda period: f"{period} MONTHS",
    horizontal=True,
    key="debt_expense_period_selector"
)

# 2. Identify expense columns for the selected period.
debt_expense_columns = [
    f"T_{category}_{debt_expense_period}"
    for category in EXPENSE_CATEGORIES
]

# 3. Validate the required columns.
missing_debt_expense_columns = [
    column for column in debt_expense_columns
    if column not in DATA.columns
]

if missing_debt_expense_columns:
    st.error(
        "Missing expense columns: "
        + ", ".join(missing_debt_expense_columns)
    )

else:
    # 4. Prepare the data.
    debt_expense_data = DATA[
        ["DEBT", *debt_expense_columns]
    ].copy()

    debt_expense_data["DEBT_RANGE"] = pd.cut(
        debt_expense_data["DEBT"],
        bins=INCOME_DEBT_BINS,
        labels=INCOME_DEBT_LABELS,
        right=False,
        include_lowest=True
    )

    debt_expense_data = debt_expense_data.dropna(
        subset=["DEBT_RANGE"]
    )

    # 5. Prepare readable category names.
    debt_expense_category_names = {
        column: column.replace(
            f"T_", ""
        ).replace(
            f"_{debt_expense_period}", ""
        ).replace(
            "_", " "
        ).title()
        for column in debt_expense_columns
    }

    available_debt_expense_categories = list(
        debt_expense_category_names.values()
    )

    # 6. Add category and debt-range selectors.
    filter_col1, filter_col2 = st.columns(2)

    with filter_col1:
        selected_debt_expense_category = st.selectbox(
            "Expense category",
            options=available_debt_expense_categories,
            key="debt_expense_category_selector"
        )

    available_debt_ranges = [
        label for label in INCOME_DEBT_LABELS
        if (debt_expense_data["DEBT_RANGE"] == label).any()
    ]

    with filter_col2:
        selected_debt_range = st.selectbox(
            "Debt range",
            options=["All debt ranges", *available_debt_ranges],
            key="debt_expense_range_selector"
        )

    # Map the selected category back to its dataset column.
    selected_debt_expense_column = next(
        column
        for column, category_name
        in debt_expense_category_names.items()
        if category_name == selected_debt_expense_category
    )

    # 7. Filter data by category and debt range.
    selected_debt_expense_data = debt_expense_data[
        ["DEBT_RANGE", selected_debt_expense_column]
    ].copy()

    selected_debt_expense_data = (
        selected_debt_expense_data.dropna(
            subset=[selected_debt_expense_column]
        )
    )

    selected_debt_expense_data = (
        selected_debt_expense_data.rename(
            columns={
                selected_debt_expense_column: "Expense"
            }
        )
    )

    if selected_debt_range != "All debt ranges":
        selected_debt_expense_data = (
            selected_debt_expense_data[
                selected_debt_expense_data["DEBT_RANGE"]
                == selected_debt_range
            ]
        )

    # 8. Calculate summary statistics.
    debt_expense_summary = (
        selected_debt_expense_data
        .groupby("DEBT_RANGE", observed=False)["Expense"]
        .agg(
            Count="count",
            Average="mean",
            Minimum="min",
            Maximum="max"
        )
        .reset_index()
    )

    debt_expense_summary = debt_expense_summary.rename(
        columns={"DEBT_RANGE": "Debt Range"}
    )

    debt_expense_summary["Spending Range"] = (
        debt_expense_summary.apply(
            lambda row: (
                f"{row['Minimum']:,.2f} – "
                f"{row['Maximum']:,.2f}"
                if pd.notna(row["Minimum"])
                and pd.notna(row["Maximum"])
                else "N/A"
            ),
            axis=1
        )
    )

    debt_expense_summary[
        ["Average", "Minimum", "Maximum"]
    ] = debt_expense_summary[
        ["Average", "Minimum", "Maximum"]
    ].round(2)

    debt_expense_summary = debt_expense_summary[
        [
            "Debt Range",
            "Count",
            "Average",
            "Minimum",
            "Maximum",
            "Spending Range"
        ]
    ]

    # 9. Display the expandable summary table.
    with st.expander("📋 Expense Summary — View Statistics"):
        if debt_expense_summary.empty:
            st.info(
                "No expense data is available for these filters."
            )
        else:
            st.dataframe(
                debt_expense_summary,
                hide_index=True,
                use_container_width=True
            )

    # 10. Create box plots and average markers.
    fig_debt_expense = go.Figure()

    if selected_debt_expense_data.empty:
        st.info("No expense data is available for these filters.")

    else:
        ranges_to_plot = (
            [selected_debt_range]
            if selected_debt_range != "All debt ranges"
            else available_debt_ranges
        )

        for debt_range in ranges_to_plot:
            group = selected_debt_expense_data[
                selected_debt_expense_data["DEBT_RANGE"]
                == debt_range
            ]

            if group.empty:
                continue

            stats = group["Expense"].agg(
                ["count", "mean", "min", "max"]
            )

            hover_text = (
                f"Expense category: "
                f"{selected_debt_expense_category}<br>"
                f"Debt range: {debt_range}<br>"
                f"Customers: {int(stats['count']):,}<br>"
                f"Average spending: {stats['mean']:,.2f}<br>"
                f"Minimum spending: {stats['min']:,.2f}<br>"
                f"Maximum spending: {stats['max']:,.2f}<br>"
                f"Spending range: "
                f"{stats['min']:,.2f} – {stats['max']:,.2f}"
            )

            fig_debt_expense.add_trace(
                go.Box(
                    x=[str(debt_range)] * len(group),
                    y=group["Expense"],
                    name=str(debt_range),
                    boxpoints="outliers",
                    customdata=np.full(
                        (len(group), 1),
                        hover_text
                    ),
                    hovertemplate=(
                        "%{customdata[0]}<extra></extra>"
                    ),
                    showlegend=False
                )
            )

            fig_debt_expense.add_trace(
                go.Scatter(
                    x=[str(debt_range)],
                    y=[stats["mean"]],
                    mode="markers",
                    name=f"Average — {debt_range}",
                    marker=dict(
                        symbol="diamond",
                        size=10
                    ),
                    hovertemplate=(
                        f"Expense category: "
                        f"{selected_debt_expense_category}<br>"
                        f"Debt range: {debt_range}<br>"
                        f"Average spending: {stats['mean']:,.2f}"
                        "<extra></extra>"
                    )
                )
            )

        # 11. Configure the chart.
        debt_expense_title = (
            f"{selected_debt_expense_category} Spending "
            f"by Debt Range — {debt_expense_period} Months"
        )

        if selected_debt_range != "All debt ranges":
            debt_expense_title = (
                f"{selected_debt_expense_category} Spending "
                f"for Debt Range {selected_debt_range} — "
                f"{debt_expense_period} Months"
            )

        fig_debt_expense.update_layout(
            title=debt_expense_title,
            xaxis_title="Debt Range",
            yaxis_title="Expense Amount",
            template="plotly_white",
            height=600,
            margin=dict(
                l=70,
                r=40,
                t=100,
                b=70
            )
        )

        st.plotly_chart(
            fig_debt_expense,
            use_container_width=True,
            key="expense_distribution_by_debt_chart"
        )

# ============================================================
# EXPENSE STATISTICS BY CREDIT CARD OWNERSHIP
# Enhanced analysis: income/debt ranges + ownership filters
# ============================================================

st.divider()
st.subheader("Expense Statistics by Customer Profile")

st.write(
    "Explore how customer spending varies by income, debt, "
    "and credit card ownership."
)

# ------------------------------------------------------------
# 1. FILTERS
# ------------------------------------------------------------

filter_col1, filter_col2 = st.columns(2)

with filter_col1:
    card_profile_period = st.radio(
        "Expense period",
        options=["6", "12"],
        format_func=lambda period: f"{period} MONTHS",
        horizontal=True,
        key="profile_expense_period"
    )

    card_profile_category = st.selectbox(
        "Expense category",
        options=EXPENSE_CATEGORIES,
        format_func=lambda category: category.replace(
            "_", " "
        ).title(),
        key="profile_expense_category"
    )

with filter_col2:
    card_profile_ownership = st.selectbox(
        "Credit card ownership",
        options=[
            "All",
            "Credit Card Holders",
            "Non-Holders"
        ],
        key="profile_expense_ownership"
    )

    card_profile_range_type = st.selectbox(
        "Group customers by",
        options=["Income Range", "Debt Range"],
        key="profile_expense_range_type"
    )


# ------------------------------------------------------------
# 2. DETERMINE THE RANGE VARIABLE AND LABELS
# ------------------------------------------------------------

if card_profile_range_type == "Income Range":
    profile_range_column = "INCOME"
    profile_range_name = "Income Range"
else:
    profile_range_column = "DEBT"
    profile_range_name = "Debt Range"

profile_range_options = [
    "All ranges",
    *INCOME_DEBT_LABELS
]

card_profile_selected_range = st.selectbox(
    f"Select {profile_range_name.lower()}",
    options=profile_range_options,
    key="profile_expense_selected_range"
)


# ------------------------------------------------------------
# 3. VALIDATE REQUIRED COLUMNS
# ------------------------------------------------------------

card_profile_expense_column = (
    f"T_{card_profile_category}_{card_profile_period}"
)

card_profile_required_columns = [
    "CAT_CREDIT_CARD",
    profile_range_column,
    card_profile_expense_column
]

card_profile_missing_columns = [
    column
    for column in card_profile_required_columns
    if column not in DATA.columns
]

if card_profile_missing_columns:

    st.error(
        "The following required columns are missing: "
        + ", ".join(card_profile_missing_columns)
    )

else:

    # --------------------------------------------------------
    # 4. PREPARE THE DATA
    # Work on a copy so the original DATA remains unchanged.
    # --------------------------------------------------------

    card_profile_data = DATA[
        card_profile_required_columns
    ].copy()

    card_profile_data = card_profile_data.rename(
        columns={
            card_profile_expense_column: "Expense",
            profile_range_column: "Range Value"
        }
    )

    # Ensure the numeric columns contain numeric values.
    card_profile_data["Range Value"] = pd.to_numeric(
        card_profile_data["Range Value"],
        errors="coerce"
    )

    card_profile_data["Expense"] = pd.to_numeric(
        card_profile_data["Expense"],
        errors="coerce"
    )

    card_profile_data["CAT_CREDIT_CARD"] = pd.to_numeric(
        card_profile_data["CAT_CREDIT_CARD"],
        errors="coerce"
    )

    # Convert credit card ownership codes into readable labels.
    card_profile_data["CARD_GROUP"] = (
        card_profile_data["CAT_CREDIT_CARD"].map({
            1: "Credit Card Holders",
            0: "Non-Holders"
        })
    )

    # Exclude missing range values and unexpected ownership codes.
    card_profile_data = card_profile_data.dropna(
        subset=["Range Value", "CARD_GROUP"]
    )

    # Assign customers to income or debt ranges.
    card_profile_data["CUSTOMER_RANGE"] = pd.cut(
        card_profile_data["Range Value"],
        bins=INCOME_DEBT_BINS,
        labels=INCOME_DEBT_LABELS,
        include_lowest=True
    )

    # Remove observations that fall outside the defined ranges.
    card_profile_data = card_profile_data.dropna(
        subset=["CUSTOMER_RANGE"]
    )

    # Apply the credit card ownership filter.
    if card_profile_ownership != "All":

        card_profile_data = card_profile_data[
            card_profile_data["CARD_GROUP"]
            == card_profile_ownership
        ]

    # Apply the selected income or debt range.
    if card_profile_selected_range != "All ranges":

        card_profile_data = card_profile_data[
            card_profile_data["CUSTOMER_RANGE"].astype(str)
            == card_profile_selected_range
        ]

    # Remove missing expense values for the selected category.
    card_profile_data = card_profile_data.dropna(
        subset=["Expense"]
    )

    # --------------------------------------------------------
    # 5. DEFINE DISPLAY ORDER
    # --------------------------------------------------------

    card_profile_range_order = [
        label
        for label in INCOME_DEBT_LABELS
        if (
            card_profile_selected_range == "All ranges"
            or label == card_profile_selected_range
        )
    ]

    card_profile_group_order = [
        "Non-Holders",
        "Credit Card Holders"
    ]

    if card_profile_ownership != "All":
        card_profile_group_order = [
            card_profile_ownership
        ]

    # --------------------------------------------------------
    # 6. HANDLE EMPTY RESULTS
    # --------------------------------------------------------

    if card_profile_data.empty:

        st.info(
            "No expense observations match the selected filters. "
            "Try a different category, ownership group, period, "
            "or income/debt range."
        )

    else:

        # ----------------------------------------------------
        # 7. CALCULATE SUMMARY STATISTICS
        # ----------------------------------------------------

        card_profile_summary = (
            card_profile_data
            .groupby(
                ["CUSTOMER_RANGE", "CARD_GROUP"],
                observed=True
            )["Expense"]
            .agg(
                Count="count",
                Average="mean",
                Median="median",
                Minimum="min",
                Maximum="max"
            )
            .reset_index()
        )

        card_profile_summary["CUSTOMER_RANGE"] = (
            card_profile_summary["CUSTOMER_RANGE"].astype(str)
        )

        card_profile_summary = card_profile_summary.rename(
            columns={
                "CUSTOMER_RANGE": profile_range_name,
                "CARD_GROUP": "Credit Card Ownership"
            }
        )

        # Format the spending range as minimum – maximum.
        card_profile_summary["Spending Range"] = (
            card_profile_summary.apply(
                lambda row: (
                    f"{row['Minimum']:,.2f} – "
                    f"{row['Maximum']:,.2f}"
                ),
                axis=1
            )
        )

        # Sort the summary in the same order as the chart.
        card_profile_summary[
            profile_range_name
        ] = pd.Categorical(
            card_profile_summary[profile_range_name],
            categories=INCOME_DEBT_LABELS,
            ordered=True
        )

        card_profile_summary["Credit Card Ownership"] = (
            pd.Categorical(
                card_profile_summary["Credit Card Ownership"],
                categories=card_profile_group_order,
                ordered=True
            )
        )

        card_profile_summary = card_profile_summary.sort_values(
            [profile_range_name, "Credit Card Ownership"]
        )

        # Round monetary statistics for display.
        card_profile_summary[
            ["Average", "Median", "Minimum", "Maximum"]
        ] = card_profile_summary[
            ["Average", "Median", "Minimum", "Maximum"]
        ].round(2)

        card_profile_summary = card_profile_summary[
            [
                profile_range_name,
                "Credit Card Ownership",
                "Count",
                "Average",
                "Median",
                "Minimum",
                "Maximum",
                "Spending Range"
            ]
        ]

        # ----------------------------------------------------
        # 8. DISPLAY THE SUMMARY TABLE
        # ----------------------------------------------------

        with st.expander(
            "📋 Spending Statistics — View Detailed Table"
        ):

            st.caption(
                "Average and median spending are calculated "
                "separately for each range and ownership group."
            )

            st.dataframe(
                card_profile_summary,
                hide_index=True,
                use_container_width=True
            )

        # ----------------------------------------------------
        # 9. CREATE THE BOXPLOT
        # ----------------------------------------------------

        fig_profile_expense = go.Figure()

        # Numeric positions let us place the two ownership
        # groups side by side within each income/debt range.
        profile_position = {
            label: index
            for index, label in enumerate(
                card_profile_range_order
            )
        }

        # Use small horizontal offsets for the two groups.
        profile_group_offset = {
            "Non-Holders": -0.18,
            "Credit Card Holders": 0.18
        }

        profile_group_colors = {
            "Non-Holders": "#636EFA",
            "Credit Card Holders": "#EF553B"
        }

        for card_group in card_profile_group_order:

            group_data = card_profile_data[
                card_profile_data["CARD_GROUP"] == card_group
            ].copy()

            if group_data.empty:
                continue

            # Map each customer's range to a numeric x-position.
            group_data["X_POSITION"] = (
                group_data["CUSTOMER_RANGE"]
                .astype(str)
                .map(profile_position)
            )

            group_data = group_data.dropna(
                subset=["X_POSITION"]
            )

            if group_data.empty:
                continue

            group_data["X_POSITION"] = (
                group_data["X_POSITION"].astype(float)
                + profile_group_offset[card_group]
            )

            # Hover information for individual box-plot points.
            hover_columns = [
                "Range Value",
                "Expense"
            ]

            # One box plot per range for this ownership group.
            fig_profile_expense.add_trace(
                go.Box(
                    x=group_data["X_POSITION"],
                    y=group_data["Expense"],
                    name=card_group,
                    legendgroup=card_group,
                    offsetgroup=card_group,
                    boxpoints="outliers",
                    marker=dict(
                        color=profile_group_colors[card_group],
                        size=5
                    ),
                    line=dict(
                        color=profile_group_colors[card_group]
                    ),
                    showlegend=True,
                    customdata=group_data[
                        ["Range Value"]
                    ].to_numpy(),
                    hovertemplate=(
                        f"Ownership: {card_group}<br>"
                        f"{profile_range_name}: "
                        "%{customdata[0]:,.2f}<br>"
                        "Expense: %{y:,.2f}"
                        "<extra></extra>"
                    )
                )
            )

            # Calculate the mean and median for each range.
            group_stats = (
                group_data
                .groupby("CUSTOMER_RANGE", observed=True)["Expense"]
                .agg(
                    Count="count",
                    Average="mean",
                    Median="median",
                    Minimum="min",
                    Maximum="max"
                )
            )

            # Add a diamond marker for the mean of each range.
            mean_x = []
            mean_y = []
            mean_hover = []

            for range_label in card_profile_range_order:

                if range_label not in group_stats.index:
                    continue

                stats = group_stats.loc[range_label]

                mean_x.append(
                    profile_position[range_label]
                    + profile_group_offset[card_group]
                )

                mean_y.append(stats["Average"])

                mean_hover.append(
                    f"{profile_range_name}: {range_label}<br>"
                    f"Ownership: {card_group}<br>"
                    f"Customers: {int(stats['Count']):,}<br>"
                    f"Average: {stats['Average']:,.2f}<br>"
                    f"Median: {stats['Median']:,.2f}<br>"
                    f"Minimum: {stats['Minimum']:,.2f}<br>"
                    f"Maximum: {stats['Maximum']:,.2f}"
                )

            fig_profile_expense.add_trace(
                go.Scatter(
                    x=mean_x,
                    y=mean_y,
                    mode="markers",
                    name=f"Average — {card_group}",
                    legendgroup=card_group,
                    marker=dict(
                        symbol="diamond",
                        size=11,
                        color=profile_group_colors[card_group],
                        line=dict(width=1, color="white")
                    ),
                    customdata=np.array(mean_hover).reshape(-1, 1),
                    hovertemplate=(
                        "%{customdata[0]}<extra></extra>"
                    )
                )
            )

        # ----------------------------------------------------
        # 10. CONFIGURE THE CHART
        # ----------------------------------------------------

        chart_title_range = (
            card_profile_selected_range
            if card_profile_selected_range != "All ranges"
            else f"All {card_profile_range_type.lower()}s"
        )

        fig_profile_expense.update_layout(
            title=(
                f"{card_profile_category.replace('_', ' ').title()} "
                f"Spending by {profile_range_name} "
                f"and Credit Card Ownership"
                f"<br><sup>{card_profile_period}-month period"
                f" · {chart_title_range}</sup>"
            ),
            xaxis=dict(
                title=profile_range_name,
                tickmode="array",
                tickvals=[
                    profile_position[label]
                    for label in card_profile_range_order
                ],
                ticktext=card_profile_range_order,
                range=[
                    -0.6,
                    max(0, len(card_profile_range_order) - 1) + 0.6
                ]
            ),
            yaxis_title="Expense Amount",
            boxmode="group",
            template="plotly_white",
            height=650,
            margin=dict(
                l=70,
                r=40,
                t=110,
                b=90
            ),
            legend_title_text="Credit Card Ownership"
        )

        st.plotly_chart(
            fig_profile_expense,
            use_container_width=True,
            key="profile_expense_boxplot"
        )

        # ----------------------------------------------------
        # 11. EXPLAIN HOW TO READ THE CHART
        # ----------------------------------------------------

        st.caption(
            "Each box represents the distribution of customer "
            "spending within a range. The horizontal line inside "
            "the box is the median; the diamond represents the "
            "average. Points beyond the whiskers may be outliers. "
            "Compare both the average and median when extreme "
            "spending values are present."
        )