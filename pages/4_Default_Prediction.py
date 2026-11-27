import streamlit as st
import pandas as pd

from src.data_loader import load_data
from src.default_model import get_model_specs, run_classification_experiment
from src.default_experiment_registry import (
    get_classification_experiments,
    get_classification_leaderboard,
    create_classification_experiment_record
)


# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Default Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("Default Prediction")
st.write(
    "Explore and compare machine learning models designed "
    "to predict whether a customer will default."
)

df = load_data()

# --------------------------------------------------
# Feature set definitions
# --------------------------------------------------

st.subheader("Feature Set Definitions")

st.markdown("""
- **Original Features:** Uses all available predictor variables, excluding `DEFAULT` (the target) and `CUST_ID` (the customer identifier).

- **Correlation-Selected:** Uses 14 predictors retained from the correlation analysis, including credit score, debt-related ratios, expenditure-to-debt ratios, and selected customer financial variables.

- **Credit Score:** Uses only `CREDIT_SCORE` to evaluate how well credit score alone predicts default.

- **Credit Score + D/I Ratio:** Combines `CREDIT_SCORE` with `R_DEBT_INCOME (Debt to Income Ratio)` to examine whether the debt-to-income relationship adds predictive information.

- **Credit Score + Debt:** Combines `CREDIT_SCORE` with raw `DEBT` to examine whether the amount of debt adds information beyond credit score.

- **Debt + D/I Ratio:** Combines raw `DEBT` with `R_DEBT_INCOME (Debt to Income Ratio)` to compare the contribution of debt amount and debt relative to income.

- **Credit Score + Debt + D/I Ratio:** Combines all three variables to evaluate their joint predictive performance.
""")

st.divider()


# --------------------------------------------------
# Session State
# --------------------------------------------------

if "classification_experiments" not in st.session_state:
    st.session_state["classification_experiments"] = []

if "classification_experiment_counter" not in st.session_state:
    st.session_state["classification_experiment_counter"] = 0

if "latest_classification_result" not in st.session_state:
    st.session_state["latest_classification_result"] = None


# --------------------------------------------------
# Feature Set Definitions
# --------------------------------------------------

correlation_features = [
    "CREDIT_SCORE",
    "R_EXPENDITURE_DEBT",
    "R_ENTERTAINMENT_DEBT",
    "R_TAX_DEBT",
    "R_UTILITIES_DEBT",
    "R_GROCERIES_DEBT",
    "R_HEALTH_DEBT",
    "R_CLOTHING_DEBT",
    "R_TRAVEL_DEBT",
    "DEBT",
    "R_GROCERIES_SAVINGS",
    "CAT_CREDIT_CARD",
    "R_DEBT_SAVINGS",
    "R_DEBT_INCOME",
]

feature_sets = {
    "Original features": [
        c for c in df.columns
        if c not in ["DEFAULT", "CUST_ID"]
    ],
    "Correlation-selected": correlation_features,
    "Credit score": ["CREDIT_SCORE"],

    "Credit score + debt": ["CREDIT_SCORE", "DEBT"],

    "Credit score + D/I ratio": ["CREDIT_SCORE", "R_DEBT_INCOME"],

    "Debt + D/I ratio": ["DEBT", "R_DEBT_INCOME"],

    "Credit score + debt + D/I ratio": [
    "CREDIT_SCORE",
    "DEBT",
    "R_DEBT_INCOME"
],
}

# --------------------------------------------------
# Historical Classification Experiments
# --------------------------------------------------

st.header("Historical Classification Experiments")

st.write(
    "The following results were obtained from the original "
    "classification experiments conducted in the Jupyter notebook."
)

historical_results = pd.read_csv(
    "Dataset/default_prediction_experiment_results.csv"
)

historical_results["Feature Set"] = historical_results["Feature Set"].replace({
    "Credit score + debt ratio": "Credit score + D/I ratio",
    "Debt + debt ratio": "Debt + D/I ratio",
    "Credit score + debt + debt ratio": "Credit score + debt + D/I ratio"
})

historical_leaderboard = historical_results.sort_values(
    ["Test ROC-AUC", "Recall"],
    ascending=False
).reset_index(drop=True)

historical_leaderboard.insert(
    0,
    "Rank",
    range(1, len(historical_leaderboard) + 1)
)

st.dataframe(
    historical_leaderboard.round(4),
    use_container_width=True,
    hide_index=True,
    height=500,
    column_config={
        "Feature Set": st.column_config.TextColumn(
            "Feature Set",
            width="medium"
        )
    }
)

st.divider()


# --------------------------------------------------
# Classification experiment configuration
# --------------------------------------------------

st.header("Default Prediction Experiments")

model_specs = get_model_specs()

model_name = st.selectbox(
    "Select a classification model",
    options=list(model_specs.keys())
)

feature_set_name = st.selectbox(
    "Select a feature set",
    options=list(feature_sets.keys()) + ["Custom"]
)

if feature_set_name == "Custom":
    selected_features = st.multiselect(
        "Select predictor variables",
        options=[
            col for col in df.columns
            if col not in ["DEFAULT", "CUST_ID"]
        ],
        default=["CREDIT_SCORE", "DEBT", "R_DEBT_INCOME"]
    )
else:
    selected_features = feature_sets[feature_set_name]


random_state = st.number_input(
    "Random State",
    min_value=0,
    max_value=9999,
    value=42,
    step=1
)

st.divider()

st.subheader("Model Hyperparameters")

tuning_mode = st.radio(
    "Hyperparameter Tuning",
    options=["Automatic", "Manual"],
    horizontal=True
)

manual_params = {}

if tuning_mode == "Manual" and model_name == "Logistic Regression":

    st.write("Configure Logistic Regression parameters:")

    manual_params["model__C"] = st.selectbox(
        "Regularization Strength (C)",
        options=[0.01, 0.1, 1, 10],
        index=1
    )

    manual_params["model__class_weight"] = st.selectbox(
        "Class Weight",
        options=[None, "balanced"]
    )


elif tuning_mode == "Manual" and model_name == "Decision Tree":

    st.write("Configure Decision Tree parameters:")

    manual_params["model__max_depth"] = st.selectbox(
        "Maximum Tree Depth",
        options=[None, 3, 5, 10],
        index=0,
        format_func=lambda x: "Unlimited" if x is None else str(x)
    )

    manual_params["model__min_samples_leaf"] = st.selectbox(
        "Minimum Samples per Leaf",
        options=[1, 3, 5],
        index=0
    )

    manual_params["model__class_weight"] = st.selectbox(
        "Class Weight",
        options=[None, "balanced"]
    )


elif tuning_mode == "Manual" and model_name == "Random Forest":

    st.write("Configure Random Forest parameters:")

    manual_params["model__n_estimators"] = st.selectbox(
        "Number of Trees",
        options=[150, 300],
        index=0
    )

    manual_params["model__max_depth"] = st.selectbox(
        "Maximum Tree Depth",
        options=[None, 8],
        index=0,
        format_func=lambda x: "Unlimited" if x is None else str(x)
    )

    manual_params["model__min_samples_leaf"] = st.selectbox(
        "Minimum Samples per Leaf",
        options=[1, 3],
        index=0
    )

    manual_params["model__class_weight"] = st.selectbox(
        "Class Weight",
        options=[None, "balanced"]
    )

elif tuning_mode == "Manual" and model_name == "Extra Trees":

    st.write("Configure Extra Trees parameters:")

    manual_params["model__n_estimators"] = st.selectbox(
        "Number of Trees",
        options=[150, 300],
        index=0
    )

    manual_params["model__max_depth"] = st.selectbox(
        "Maximum Tree Depth",
        options=[None, 8],
        index=0,
        format_func=lambda x: "Unlimited" if x is None else str(x)
    )

    manual_params["model__min_samples_leaf"] = st.selectbox(
        "Minimum Samples per Leaf",
        options=[1, 3],
        index=0
    )

    manual_params["model__class_weight"] = st.selectbox(
        "Class Weight",
        options=[None, "balanced"]
    )


elif tuning_mode == "Manual" and model_name == "Gradient Boosting":

    st.write("Configure Gradient Boosting parameters:")

    manual_params["model__n_estimators"] = st.selectbox(
        "Number of Boosting Stages",
        options=[100, 200],
        index=0
    )

    manual_params["model__learning_rate"] = st.selectbox(
        "Learning Rate",
        options=[0.03, 0.1],
        index=0
    )

    manual_params["model__max_depth"] = st.selectbox(
        "Maximum Tree Depth",
        options=[1, 2, 3],
        index=2
    )

elif tuning_mode == "Manual" and model_name == "SVM":

    st.write("Configure SVM parameters:")

    manual_params["model__C"] = st.selectbox(
        "Regularization Strength (C)",
        options=[0.1, 1, 10],
        index=1
    )

    manual_params["model__kernel"] = st.selectbox(
        "Kernel",
        options=["rbf", "linear"],
        index=0
    )

    manual_params["model__class_weight"] = st.selectbox(
        "Class Weight",
        options=[None, "balanced"]
    )

elif tuning_mode == "Manual" and model_name == "KNN":

    st.write("Configure KNN parameters:")

    manual_params["model__n_neighbors"] = st.selectbox(
        "Number of Neighbors",
        options=[5, 9, 15],
        index=0
    )

    manual_params["model__weights"] = st.selectbox(
        "Neighbor Weights",
        options=["uniform", "distance"],
        index=0
    )

    manual_params["model__p"] = st.selectbox(
        "Distance Metric",
        options=[1, 2],
        index=1,
        format_func=lambda x: "Manhattan (1)" if x == 1 else "Euclidean (2)"
    )


elif tuning_mode == "Manual" and model_name == "XGBoost":

    st.write("Configure XGBoost parameters:")

    manual_params["model__n_estimators"] = st.selectbox(
        "Number of Boosting Rounds",
        options=[100, 200],
        index=0
    )

    manual_params["model__max_depth"] = st.selectbox(
        "Maximum Tree Depth",
        options=[2, 3],
        index=0
    )

    manual_params["model__learning_rate"] = st.selectbox(
        "Learning Rate",
        options=[0.03, 0.1],
        index=0
    )

    manual_params["model__subsample"] = st.selectbox(
        "Subsample Ratio",
        options=[0.8, 1.0],
        index=0
    )


st.divider()

if st.button("Run Experiment", type="primary"):

    if not selected_features:
        st.error("Please select at least one predictor variable.")

    else:
        try:
            with st.spinner("Training model and evaluating performance..."):

                result = run_classification_experiment(
                    df=df,
                    features=selected_features,
                    model_name=model_name,
                    random_state=random_state,
                    tuning_mode=tuning_mode,
                    manual_params=(
                        manual_params if tuning_mode == "Manual" else None
                    )
                )

                st.session_state["latest_classification_result"] = result

                # Update experiment counter
                st.session_state["classification_experiment_counter"] += 1

                experiment_number = st.session_state[
                    "classification_experiment_counter"
                ]

                # Create experiment record
                experiment_record = create_classification_experiment_record(
                    result,
                    experiment_number
                )

                # Store additional experiment information
                experiment_record.update({
                    "feature_set": feature_set_name,
                    "random_state": random_state,
                    "tuning_mode": tuning_mode,
                    "result": result
                })

                # Add experiment to session history
                st.session_state["classification_experiments"].append(
                    experiment_record
                )

            st.success("Experiment completed successfully!")

        except Exception as e:
            st.error(f"Experiment failed: {e}")

# --------------------------------------------------
# Classification Experiment Leaderboard
# --------------------------------------------------

st.divider()
st.header("Classification Experiment Leaderboard")

experiments = st.session_state["classification_experiments"]

if experiments:

    leaderboard = pd.DataFrame(experiments)

    sort_options = {
        "Test ROC-AUC": "test_roc_auc",
        "CV ROC-AUC": "cv_roc_auc",
        "Accuracy": "accuracy",
        "Precision": "precision",
        "Recall": "recall",
        "F1": "f1"
    }

    sort_label = st.selectbox(
        "Rank experiments by",
        options=list(sort_options.keys())
    )

    sort_column = sort_options[sort_label]

    leaderboard = leaderboard.sort_values(
        by=sort_column,
        ascending=False
    ).reset_index(drop=True)

    leaderboard.insert(
        0,
        "Rank",
        range(1, len(leaderboard) + 1)
    )

    display_columns = [
        "Rank",
        "id",
        "model",
        "feature_set",
        "n_features",
        "tuning_mode",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "test_roc_auc",
        "cv_roc_auc"
    ]

    leaderboard_display = leaderboard[display_columns].rename(
        columns={
            "id": "Experiment ID",
            "model": "Model",
            "feature_set": "Feature Set",
            "n_features": "Features",
            "tuning_mode": "Tuning",
            "accuracy": "Accuracy",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1",
            "test_roc_auc": "Test ROC-AUC",
            "cv_roc_auc": "CV ROC-AUC"
        }
    )

    st.dataframe(
        leaderboard_display.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.divider()
    st.header("Inspect an Experiment")

    experiment_ids = [
        experiment["id"]
        for experiment in experiments
    ]

    selected_experiment_id = st.selectbox(
        "Select an experiment",
        options=experiment_ids
    )

    selected_experiment = next(
        experiment
        for experiment in experiments
        if experiment["id"] == selected_experiment_id
    )

    st.write(
        f"**Model:** {selected_experiment['model']}"
    )

    st.write(
        f"**Feature Set:** {selected_experiment['feature_set']}"
    )

    st.markdown("**Selected Features:**")

    st.markdown(
        " · ".join(
            f"`{feature}`"
            for feature in selected_experiment["features"]
        )
    )

    st.write(
        f"**Random State:** {selected_experiment['random_state']}"
    )

    st.write(
        f"**Tuning Mode:** {selected_experiment['tuning_mode']}"
    )

    st.write(
        f"**Best Hyperparameters:** "
        f"{selected_experiment['hyperparameters']}"
    )

    # --------------------------------------------------
    # Automatic tuning results
    # --------------------------------------------------

    st.divider()
    st.subheader("Automatic Tuning Results")

    if selected_experiment["tuning_mode"] == "Automatic":

        search_results = selected_experiment["result"]["cv_results"].copy()

        if not search_results.empty:

            best_result = search_results.iloc[0]

            st.success(
                f"Best cross-validation ROC-AUC: "
                f"{best_result['mean_test_score']:.4f}"
            )

            display_results = search_results[
                [
                    "rank_test_score",
                    "params",
                    "mean_test_score",
                    "std_test_score"
                ]
            ].copy()

            display_results["params"] = display_results["params"].apply(
                lambda params: " | ".join(
                    f"{key.replace('model__', '', 1)} = {value}"
                    for key, value in params.items()
                )
            )

            display_results = display_results.rename(
                columns={
                    "rank_test_score": "Rank",
                    "params": "Hyperparameters",
                    "mean_test_score": "Mean CV ROC-AUC",
                    "std_test_score": "Std CV ROC-AUC"
                }
            )

            st.dataframe(
                display_results.round(4),
                use_container_width=True,
                hide_index=True
            )

    else:
        st.info(
            "Manual tuning evaluates only the selected hyperparameter "
            "combination, so there are no alternative configurations to display."
        )

    # --------------------------------------------------
    # Classification Performance
    # --------------------------------------------------

    st.divider()
    st.subheader("Classification Performance")

    metrics = selected_experiment["result"]["metrics"]

    col1, col2, col3 = st.columns(3)
    col4, col5, col6 = st.columns(3)

    col1.metric("Test ROC-AUC", f"{metrics['Test ROC-AUC']:.4f}")
    col2.metric("CV ROC-AUC", f"{metrics['CV ROC-AUC']:.4f}")
    col3.metric("Accuracy", f"{metrics['Accuracy']:.4f}")

    col4.metric("Precision", f"{metrics['Precision']:.4f}")
    col5.metric("Recall", f"{metrics['Recall']:.4f}")
    col6.metric("F1 Score", f"{metrics['F1']:.4f}")

    # --------------------------------------------------
    # Confusion Matrix
    # --------------------------------------------------

    st.divider()
    st.subheader("Confusion Matrix")

    confusion_matrix = selected_experiment["result"]["confusion_matrix"]

    confusion_df = pd.DataFrame(
        confusion_matrix,
        index=["Actual: No Default", "Actual: Default"],
        columns=["Predicted: No Default", "Predicted: Default"]
    )

    st.dataframe(
        confusion_df,
        use_container_width=True
    )

    # --------------------------------------------------
    # Classification Report
    # --------------------------------------------------

    st.divider()
    st.subheader("Classification Report")

    report = selected_experiment["result"]["classification_report"]

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(
        report_df.round(4),
        use_container_width=True
    )

    # --------------------------------------------------
    # Customer-Level Predictions
    # --------------------------------------------------

    st.divider()
    st.subheader("Customer-Level Predictions")

    customer_predictions = selected_experiment["result"][
        "customer_predictions"
    ].copy()

    # Search by customer ID
    search_id = st.text_input(
        "Search by Customer ID",
        placeholder="Enter a customer ID..."
    )

    if search_id:
        customer_predictions = customer_predictions[
            customer_predictions["CUST_ID"]
            .astype(str)
            .str.contains(search_id, case=False, na=False)
        ]

    customer_predictions["Default Probability"] = (
        customer_predictions["Default Probability"].round(4)
    )

    st.dataframe(
        customer_predictions,
        use_container_width=True,
        hide_index=True
    )


else:
    st.info("No classification experiments have been run yet.")