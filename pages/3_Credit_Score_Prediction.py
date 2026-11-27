import streamlit as st
import pandas as pd

from src.data_loader import load_data
from src.experiment_registry import (
    get_regression_experiments,
    get_regression_leaderboard
)
from src.credit_score_model import (
    load_model,
    predict_credit_score,
    run_experiment
)


st.set_page_config(
    page_title="Credit Score Prediction",
    page_icon="🔮",
    layout="wide"
)


@st.cache_resource
def get_model():
    return load_model()


# --------------------------------------------------
# Page title and data
# --------------------------------------------------

st.title("🎯 Credit Score Prediction")

df = load_data()


# --------------------------------------------------
# Initialize experiment history
# --------------------------------------------------

if "experiment_history" not in st.session_state:
    st.session_state["experiment_history"] = []


# --------------------------------------------------
# Feature set definitions
# --------------------------------------------------

st.subheader("Feature Set Definitions")

st.markdown("""
- **Debt to Income Ratio:** Uses only `R_DEBT_INCOME`, the feature most strongly correlated with credit score.

- **10 Features:** The ten features with the strongest absolute correlations with `CREDIT_SCORE`, identified through the initial correlation analysis.

- **8 Features:** A reduced subset of the ten most correlated features, excluding raw `DEBT` and `INCOME` while retaining the remaining financial ratios and customer-profile variables.

- **Lasso-Selected Features:** Features selected through Lasso regression based on non-zero coefficients. The selection retained 29 encoded features representing 28 original predictor columns.

- **All Features:** Uses all available predictors, excluding the target variable `CREDIT_SCORE`, as well as `DEFAULT` and `CUST_ID`.
""")

st.divider()


# --------------------------------------------------
# Historical regression experiments
# --------------------------------------------------

st.subheader("Historical Regression Experiments")

experiments = get_regression_experiments()

st.write(
    f"Total experiments registered: {len(experiments)}"
)

historical_leaderboard = get_regression_leaderboard(
    sort_by="mae"
)

st.dataframe(
    historical_leaderboard,
    use_container_width=True,
    hide_index=True
)


# --------------------------------------------------
# Experiment configuration
# --------------------------------------------------

st.header("Credit Score Experiments")

# Model selection
model_options = [
    "Linear Regression",
    "Polynomial Regression",
    "Ridge Regression",
    "ElasticNet",
    "Random Forest",
    "Lasso",
    "Gradient Boosting",
    "XGBoost"
]

model_name = st.selectbox(
    "Select a regression model",
    options=model_options
)

feature_sets = {

    "Debt to Income Ratio": [
        "R_DEBT_INCOME"
    ],

    "10 Features": [
        "R_DEBT_INCOME",
        "R_DEBT_SAVINGS",
        "DEBT",
        "R_SAVINGS_INCOME",
        "INCOME",
        "SAVINGS",
        "CAT_CREDIT_CARD",
        "CAT_MORTGAGE",
        "CAT_SAVINGS_ACCOUNT",
        "CAT_DEPENDENTS"
    ],

    "8 Features": [
            "R_DEBT_INCOME",
            "R_DEBT_SAVINGS",
            "R_SAVINGS_INCOME",
            "SAVINGS",
            "CAT_CREDIT_CARD",
            "CAT_MORTGAGE",
            "CAT_SAVINGS_ACCOUNT",
            "CAT_DEPENDENTS"
    ],

    "Lasso Selected 28 Features" : [
        "R_DEBT_INCOME",
        "R_EXPENDITURE",
        "CAT_GAMBLING",
        "INCOME",
        "R_ENTERTAINMENT",
        "DEBT",
        "T_TAX_12",
        "R_GAMBLING_INCOME",
        "T_EDUCATION_12",
        "T_ENTERTAINMENT_12",
        "T_HOUSING_12",
        "T_FINES_6",
        "R_EXPENDITURE_INCOME",
        "R_GROCERIES",
        "R_TAX",
        "R_TAX_DEBT",
        "R_CLOTHING_INCOME",
        "CAT_SAVINGS_ACCOUNT",
        "T_FINES_12",
        "R_TRAVEL_DEBT",
        "R_FINES_SAVINGS",
        "R_GAMBLING",
        "CAT_CREDIT_CARD",
        "CAT_DEBT",
        "R_FINES",
        "R_HEALTH_SAVINGS",
        "R_GROCERIES_INCOME",
        "T_GAMBLING_6"
    ],


    "All Features" : [
        col for col in df.columns
        if col not in ["CREDIT_SCORE", "CUST_ID", "DEFAULT"]
    ],

    "Custom": None
}


# Feature set selection
selected_set = st.selectbox(
    "Select a feature set",
    options=list(feature_sets.keys())
)


# Custom feature selection
if selected_set == "Custom":

    available_features = [
        col for col in df.columns
        if col not in [
            "CREDIT_SCORE",
            "CUST_ID",
            "DEFAULT"
        ]
    ]

    selected_features = st.multiselect(
        "Choose your features",
        options=available_features
    )

else:

    selected_features = feature_sets[selected_set]


# Random state selection
random_state = st.number_input(
    "Random state",
    min_value=0,
    max_value=999999,
    value=42,
    step=1
)


# Polynomial degree selection
polynomial_degree = None

if model_name == "Polynomial Regression":

    polynomial_degree = st.selectbox(
        "Polynomial degree",
        options=[1, 2, 3, 4],
        index=1
    )

# Tuning mode selection
tuning_mode_label = st.radio(
    "Parameter tuning mode",
    options=["Automatic", "Manual"],
    horizontal=True,
    help=(
        "Automatic uses GridSearchCV to test predefined parameter "
        "combinations. Manual lets you specify the parameters yourself."
    )
)

tuning_mode = tuning_mode_label.lower()

# --------------------------------------------------
# Model-specific parameters
# --------------------------------------------------

model_params = {}

if model_name == "Linear Regression":

    st.subheader("Linear Regression Settings")

    fit_intercept = st.checkbox(
        "Fit intercept",
        value=True,
        key="linear_fit_intercept",
        help=(
            "If enabled, the model calculates an intercept. "
            "If disabled, the regression line is constrained "
            "to pass through the origin."
        )
    )

    model_params["model__fit_intercept"] = fit_intercept

    if tuning_mode == "automatic":
        st.caption(
            "Fit intercept remains fixed while automatic "
            "parameter evaluation is performed."
        )

elif model_name == "Ridge Regression":

    st.subheader("Ridge Regression Settings")

    fit_intercept = st.checkbox(
        "Fit intercept",
        value=True,
        key="ridge_fit_intercept"
    )

    solver = st.selectbox(
        "Solver",
        options=["auto", "lsqr", "sag", "saga"],
        index=0,
        key="ridge_solver",
        help=(
            "Selects the numerical method used to fit Ridge Regression. "
            "These options are compatible with the sparse feature matrix "
            "produced by the current preprocessing pipeline."
        )
    )

    model_params["model__fit_intercept"] = fit_intercept
    model_params["model__solver"] = solver

    if tuning_mode == "manual":

        model_params["model__alpha"] = st.number_input(
            "Alpha",
            min_value=0.0001,
            max_value=1000.0,
            value=1.0,
            step=0.1,
            key="ridge_alpha",
            help="Controls the strength of L2 regularization."
        )

    else:
        st.caption(
            "Alpha is selected automatically using GridSearchCV. "
            "Fit intercept and solver remain fixed during the search."
        )

elif model_name == "Lasso":

    st.subheader("Lasso Settings")

    if tuning_mode == "manual":

        model_params["model__alpha"] = st.number_input(
            "Alpha",
            min_value=0.0001,
            max_value=1000.0,
            value=0.1,
            step=0.01,
            format="%.4f",
            key="lasso_alpha",
            help="Controls the strength of L1 regularization."
        )

    else:
        st.caption(
            "Alpha is selected automatically using GridSearchCV."
        )

elif model_name == "ElasticNet":

    st.subheader("ElasticNet Settings")

    if tuning_mode == "manual":

        model_params["model__alpha"] = st.number_input(
            "Alpha",
            min_value=0.0001,
            max_value=1000.0,
            value=0.1,
            step=0.01,
            format="%.4f",
            key="elasticnet_alpha",
            help="Controls the overall strength of regularization."
        )

        model_params["model__l1_ratio"] = st.slider(
            "L1 ratio",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
            key="elasticnet_l1_ratio",
            help=(
                "Controls the balance between L1 and L2 regularization. "
                "0 corresponds to Ridge-like regularization; 1 corresponds "
                "to Lasso-like regularization."
            )
        )

    else:
        st.caption(
            "Alpha and L1 ratio are selected automatically using GridSearchCV."
        )

elif model_name == "Random Forest":

    st.subheader("Random Forest Settings")

    # Parameters outside the automatic search grid

    st.markdown("**Additional Model Settings**")

    min_samples_split = st.number_input(
        "Minimum samples required to split a node",
        min_value=2,
        max_value=50,
        value=2,
        step=1,
        key="rf_min_samples_split",
        help="A node must contain at least this many samples to be split."
    )

    max_features = st.selectbox(
        "Maximum features considered at each split",
        options=[1.0, "sqrt", "log2"],
        index=0,
        format_func=lambda x: (
            "All features" if x == 1.0 else x
        ),
        key="rf_max_features",
        help=(
            "Determines how many features are considered when searching "
            "for the best split."
        )
    )

    bootstrap = st.checkbox(
        "Use bootstrap samples",
        value=True,
        key="rf_bootstrap",
        help=(
            "If enabled, each tree is trained using a bootstrap sample "
            "drawn from the training data."
        )
    )

    model_params["model__min_samples_split"] = min_samples_split
    model_params["model__max_features"] = max_features
    model_params["model__bootstrap"] = bootstrap


    if tuning_mode == "manual":

        st.markdown("**Manual Hyperparameter Configuration**")

        model_params["model__n_estimators"] = st.number_input(
            "Number of trees",
            min_value=10,
            max_value=1000,
            value=200,
            step=10,
            key="rf_n_estimators",
            help="The number of decision trees in the forest."
        )

        max_depth = st.selectbox(
            "Maximum tree depth",
            options=[None, 5, 10, 20, 30, 50],
            index=0,
            format_func=lambda x: (
                "Unlimited" if x is None else str(x)
            ),
            key="rf_max_depth",
            help="Maximum depth of each decision tree."
        )

        model_params["model__max_depth"] = max_depth

        model_params["model__min_samples_leaf"] = st.number_input(
            "Minimum samples required at a leaf",
            min_value=1,
            max_value=20,
            value=1,
            step=1,
            key="rf_min_samples_leaf",
            help=(
                "Minimum number of samples required to form a leaf node."
            )
        )

    else:

        st.caption(
            "Number of trees, maximum depth, and minimum samples per leaf "
            "are evaluated automatically using GridSearchCV. "
            "The additional settings above remain fixed during the search."
        )

elif model_name == "Gradient Boosting":

    st.subheader("Gradient Boosting Settings")

    # Parameters outside the automatic search grid

    st.markdown("**Additional Model Settings**")

    model_params["model__min_samples_split"] = st.number_input(
        "Minimum samples required to split a node",
        min_value=2,
        max_value=50,
        value=2,
        step=1,
        key="gb_min_samples_split",
        help="Minimum number of samples required to split an internal node."
    )

    model_params["model__min_samples_leaf"] = st.number_input(
        "Minimum samples required at a leaf",
        min_value=1,
        max_value=50,
        value=1,
        step=1,
        key="gb_min_samples_leaf",
        help="Minimum number of samples required to form a leaf node."
    )

    model_params["model__subsample"] = st.slider(
        "Subsample",
        min_value=0.1,
        max_value=1.0,
        value=1.0,
        step=0.05,
        key="gb_subsample",
        help=(
            "Fraction of training samples used to fit each boosting stage. "
            "Values below 1.0 introduce stochastic gradient boosting."
        )
    )

    st.divider()

    if tuning_mode == "manual":

        st.markdown("**Manual Hyperparameter Configuration**")

        model_params["model__n_estimators"] = st.number_input(
            "Number of boosting stages",
            min_value=10,
            max_value=1000,
            value=100,
            step=10,
            key="gb_n_estimators",
            help="Number of sequential boosting stages."
        )

        model_params["model__learning_rate"] = st.number_input(
            "Learning rate",
            min_value=0.001,
            max_value=1.0,
            value=0.1,
            step=0.01,
            format="%.3f",
            key="gb_learning_rate",
            help=(
                "Controls how much each boosting stage contributes "
                "to the final prediction."
            )
        )

        model_params["model__max_depth"] = st.number_input(
            "Maximum tree depth",
            min_value=1,
            max_value=20,
            value=3,
            step=1,
            key="gb_max_depth",
            help="Maximum depth of the individual regression trees."
        )

    else:

        st.caption(
            "Number of boosting stages, learning rate, and maximum tree "
            "depth are evaluated automatically using GridSearchCV. "
            "The additional settings above remain fixed during the search."
        )

elif model_name == "XGBoost":

    st.subheader("XGBoost Settings")

    # Parameters outside the automatic search grid

    st.markdown("**Additional Model Settings**")

    model_params["model__min_child_weight"] = st.number_input(
        "Minimum child weight",
        min_value=0.1,
        max_value=20.0,
        value=1.0,
        step=0.1,
        key="xgb_min_child_weight",
        help=(
            "Controls the minimum sum of instance weights required "
            "in a child node. Higher values make the model more conservative."
        )
    )

    model_params["model__reg_alpha"] = st.number_input(
        "L1 regularization (reg_alpha)",
        min_value=0.0,
        max_value=10.0,
        value=0.0,
        step=0.1,
        key="xgb_reg_alpha",
        help=(
            "L1 regularization penalizes large coefficients and can "
            "encourage simpler models."
        )
    )

    model_params["model__reg_lambda"] = st.number_input(
        "L2 regularization (reg_lambda)",
        min_value=0.0,
        max_value=10.0,
        value=1.0,
        step=0.1,
        key="xgb_reg_lambda",
        help=(
            "L2 regularization discourages overly complex models "
            "by penalizing large leaf weights."
        )
    )

    st.divider()

    if tuning_mode == "manual":

        st.markdown("**Manual Hyperparameter Configuration**")

        model_params["model__n_estimators"] = st.number_input(
            "Number of boosting rounds",
            min_value=10,
            max_value=1000,
            value=100,
            step=10,
            key="xgb_n_estimators",
            help="Number of boosting iterations."
        )

        model_params["model__max_depth"] = st.number_input(
            "Maximum tree depth",
            min_value=1,
            max_value=20,
            value=3,
            step=1,
            key="xgb_max_depth",
            help="Maximum depth of each decision tree."
        )

        model_params["model__learning_rate"] = st.number_input(
            "Learning rate",
            min_value=0.001,
            max_value=1.0,
            value=0.1,
            step=0.01,
            format="%.3f",
            key="xgb_learning_rate",
            help="Controls the contribution of each boosting round."
        )

        model_params["model__subsample"] = st.slider(
            "Subsample",
            min_value=0.1,
            max_value=1.0,
            value=1.0,
            step=0.05,
            key="xgb_subsample",
            help="Fraction of training samples used in each boosting round."
        )

        model_params["model__colsample_bytree"] = st.slider(
            "Column subsampling per tree",
            min_value=0.1,
            max_value=1.0,
            value=1.0,
            step=0.05,
            key="xgb_colsample_bytree",
            help="Fraction of features randomly selected for each tree."
        )

    else:

        st.caption(
            "Number of boosting rounds, maximum tree depth, learning rate, "
            "subsample, and column subsampling are evaluated automatically "
            "using GridSearchCV. The additional settings above remain fixed."
        )

elif model_name == "Polynomial Regression":

    st.subheader("Polynomial Regression Settings")
    st.caption(
        "Polynomial degree is configured above. The underlying linear "
        "regression model uses its default settings."
    )



# --------------------------------------------------
# Run experiment
# --------------------------------------------------

if st.button("Run Experiment"):

    if not selected_features:

        st.warning("Please select at least one feature.")

    else:

        with st.spinner(
            "Training and evaluating the model..."
        ):

            results = run_experiment(
                df,
                selected_features=selected_features,
                model_name=model_name,
                polynomial_degree=polynomial_degree,
                random_state=int(random_state),
                tuning_mode=tuning_mode,
                model_params=model_params
            )

            # Create experiment history record
            experiment_record = {
                "Experiment": (
                    len(st.session_state["experiment_history"]) + 1
                ),

                "Feature Set": selected_set,

                "Model": results["model_name"],

                "Polynomial Degree": results["polynomial_degree"],

                "Features": selected_features.copy(),

                "Random State": int(random_state),

                # Model configuration
                "Best Params": results["best_params"],

                "Tuning Mode": results["tuning_mode"],

                "Model Params": results["model_params"],

                "Search Results": results["search_results"].copy(),

                # Evaluation metrics
                "MAE": results["mae"],
                "RMSE": results["rmse"],
                "R²": results["r2"],
                "CV MAE": results["cv_mae"],

                # Experiment details
                "Customer Results": (
                    results["customer_results"].copy()
                ),

                "Train Size": results["train_size"],
                "Test Size": results["test_size"]

            }

            # Add experiment to session history
            st.session_state["experiment_history"].append(
                experiment_record
            )

            # Automatically select the newly completed experiment
            st.session_state["selected_experiment_number"] = (
                experiment_record["Experiment"]
            )

        st.success("Experiment completed successfully!")


# --------------------------------------------------
# Experiment leaderboard
# --------------------------------------------------

st.divider()

st.subheader("Experiment Leaderboard")


# Retrieve experiment history
experiment_history = st.session_state["experiment_history"]


# Check that records contain the information needed
required_fields = [
    "Experiment",
    "Feature Set",
    "Features",
    "Random State",
    "Best Params",
    "MAE",
    "RMSE",
    "R²",
    "CV MAE",
    "Customer Results",
    "Train Size",
    "Test Size",
    "Model",
    "Polynomial Degree",
    "Tuning Mode",
    "Model Params",
    "Search Results"
]

valid_experiments = [
    exp for exp in experiment_history
    if all(field in exp for field in required_fields)
]


if len(valid_experiments) < len(experiment_history):

    st.warning(
        "Some experiments were created using an earlier version "
        "of this page and cannot be displayed with the current "
        "experiment details. Restart the Streamlit session and "
        "rerun those experiments if necessary."
    )


if valid_experiments:

    # Build leaderboard
    leaderboard = pd.DataFrame([
        {
            "Experiment": exp["Experiment"],
            "Model": exp["Model"],
            "Polynomial Degree": exp["Polynomial Degree"],
            "Feature Set": exp["Feature Set"],
            "Features": len(exp["Features"]),
            "MAE": exp["MAE"],
            "RMSE": exp["RMSE"],
            "R²": exp["R²"],
            "CV MAE": exp["CV MAE"]
        }
        for exp in valid_experiments
    ])

    # Rank experiments by test MAE
    leaderboard = leaderboard.sort_values(
        by="MAE",
        ascending=True
    ).reset_index(drop=True)

    leaderboard.insert(
        0,
        "Rank",
        range(1, len(leaderboard) + 1)
    )

    st.dataframe(
        leaderboard,
        use_container_width=True,
        hide_index=True
    )

else:

    st.info(
        "Run an experiment to start building your leaderboard."
    )


# --------------------------------------------------
# Select experiment to inspect
# --------------------------------------------------

if valid_experiments:

    st.divider()

    st.subheader("Inspect an Experiment")

    # Use experiment numbers instead of dictionaries as options
    experiment_numbers = [
        exp["Experiment"]
        for exp in valid_experiments
    ]

    # Find the latest experiment number
    latest_experiment_number = experiment_numbers[-1]

    # Ensure the selected experiment still exists
    if (
        "selected_experiment_number" not in st.session_state
        or st.session_state["selected_experiment_number"]
        not in experiment_numbers
    ):

        st.session_state["selected_experiment_number"] = (
            latest_experiment_number
        )

    selected_number = st.selectbox(
        "Select an experiment to inspect",

        options=experiment_numbers,

        format_func=lambda number: next(
            (
                f"Experiment {exp['Experiment']} — "
                f"{exp['Feature Set']} "
                f"(MAE: {exp['MAE']:.2f})"
            )
            for exp in valid_experiments
            if exp["Experiment"] == number
        ),

        key="selected_experiment_number"
    )

    # Retrieve the selected experiment
    selected_experiment = next(
        exp for exp in valid_experiments
        if exp["Experiment"] == selected_number
    )

    # Retrieve customer-level results for this experiment
    selected_customer_results = (
        selected_experiment["Customer Results"].copy()
    )


    # --------------------------------------------------
    # Selected experiment details
    # --------------------------------------------------

    st.divider()

    st.subheader(
        f"Experiment {selected_experiment['Experiment']} Details"
    )

    st.write(
        f"**Model:** {selected_experiment['Model']}"
    )

    if selected_experiment["Polynomial Degree"] is not None:
        st.write(
            f"**Polynomial Degree:** "
            f"{selected_experiment['Polynomial Degree']}"
        )

    st.write(
        f"**Feature Set:** {selected_experiment['Feature Set']}"
    )

    st.markdown("**Selected Features:**")

    st.markdown(
        " · ".join(f"`{feature}`" for feature in selected_experiment["Features"])
    )

    st.write(
        f"**Random State:** {selected_experiment['Random State']}"
    )

    st.write(
        f"**Best Hyperparameters:** "
        f"{selected_experiment['Best Params']}"
    )

    # --------------------------------------------------
    # Automatic tuning results
    # --------------------------------------------------

    st.divider()

    st.subheader("Automatic Tuning Results")

    if selected_experiment["Tuning Mode"] == "automatic":

        search_results = selected_experiment["Search Results"].copy()

        if not search_results.empty:

            # Display the best tested configuration
            best_result = search_results.iloc[0]

            st.success(
                f"Best tested configuration — "
                f"Cross-validation MAE: {best_result['mean_cv_mae']:.4f}"
            )

            # Prepare a readable version of the search results
            display_results = search_results[
                [
                    "rank_test_score",
                    "params",
                    "mean_cv_mae",
                    "std_cv_mae"
                ]
            ].copy()

            # Make parameter dictionaries easier to read
            display_results["params"] = display_results["params"].apply(
                lambda params: " | ".join(
                    f"{key.replace('model__', '', 1)} = {value}"
                    for key, value in params.items()
                )
            )

            # Rename columns for the interface
            display_results = display_results.rename(
                columns={
                    "rank_test_score": "Rank",
                    "params": "Parameter Configuration",
                    "mean_cv_mae": "Mean CV MAE",
                    "std_cv_mae": "CV MAE Standard Deviation"
                }
            )

            st.dataframe(
                display_results,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "Configurations are ranked by mean cross-validation MAE. "
                "Lower values indicate better average performance. "
                "The best configuration is the best among the candidates tested."
            )

        else:

            st.info(
                "No parameter combinations were recorded for this experiment."
            )

    else:

        st.info(
            "This experiment used manual configuration. "
            "GridSearchCV was not performed, so there are no automatic "
            "parameter combinations to display."
        )

    st.write(
        f"Training records: **{selected_experiment['Train Size']}**"
    )

    st.write(
        f"Testing records: **{selected_experiment['Test Size']}**"
    )


    # --------------------------------------------------
    # Selected experiment metrics
    # --------------------------------------------------

    st.divider()

    st.subheader("Evaluation Metrics")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "MAE",
        f"{selected_experiment['MAE']:.2f}"
    )

    col2.metric(
        "RMSE",
        f"{selected_experiment['RMSE']:.2f}"
    )

    col3.metric(
        "R²",
        f"{selected_experiment['R²']:.4f}"
    )

    cv_mae = selected_experiment["CV MAE"]

    col4.metric(
        "CV MAE",
        f"{cv_mae:.2f}" if cv_mae is not None else "N/A"
    )


    # --------------------------------------------------
    # Customer predictions
    # --------------------------------------------------

    st.divider()

    st.subheader("Customer Predictions")

    search_id = st.text_input(
        "Search by Customer ID",
        key="customer_id_search"
    )

    # Work with a copy of the selected experiment's results
    customer_results = selected_customer_results.copy()

    # Convert IDs to strings for reliable searching
    customer_results["CUST_ID"] = (
        customer_results["CUST_ID"].astype(str)
    )

    if search_id:

        filtered_results = customer_results[
            customer_results["CUST_ID"].str.contains(
                search_id,
                case=False,
                na=False
            )
        ]

    else:

        filtered_results = customer_results


    st.write(
        f"Displaying **{len(filtered_results)}** "
        f"of **{len(customer_results)}** customers."
    )

    st.dataframe(
        filtered_results,
        use_container_width=True,
        hide_index=True
    )


    # --------------------------------------------------
    # Actual vs Predicted
    # --------------------------------------------------

    st.divider()

    st.subheader("Actual vs Predicted Credit Scores")

    chart_data = selected_customer_results[
        ["Actual", "Predicted"]
    ]

    st.scatter_chart(
        chart_data,
        x="Actual",
        y="Predicted"
    )


    # --------------------------------------------------
    # Prediction error distribution
    # --------------------------------------------------

    st.divider()

    st.subheader("Prediction Error Distribution")

    error_bins = pd.cut(
        selected_customer_results["Error"],
        bins=20,
        precision=0
    )

    error_counts = (
        error_bins
        .value_counts()
        .sort_index()
    )

    error_counts.index = error_counts.index.astype(str)

    error_chart_data = error_counts.rename(
        "Number of customers"
    )

    st.bar_chart(
        error_chart_data,
        x_label="Prediction error (points)",
        y_label="Number of customers"
    )


    # --------------------------------------------------
    # Prediction error by credit score range
    # --------------------------------------------------

    st.divider()

    st.subheader(
        "Prediction Error by Credit Score Range"
    )

    # Use a separate copy to avoid modifying stored results
    score_results = selected_customer_results.copy()

    score_results["Score Range"] = pd.cut(
        score_results["Actual"],
        bins=5,
        include_lowest=True
    )

    error_by_range = (
        score_results
        .groupby(
            "Score Range",
            observed=False
        )["Error"]
        .mean()
    )

    error_by_range.index = error_by_range.index.astype(str)

    error_chart_data = error_by_range.rename(
        "Average prediction error"
    )

    st.bar_chart(
        error_chart_data,
        x_label="Actual credit score range",
        y_label="Average prediction error (points)"
    )

else:

    st.divider()

    st.info(
        "Once you run an experiment, its details, "
        "customer predictions, and visualizations will appear here."
    )
