from src.data_loader import load_data
from src.credit_score_model import run_experiment


# Load dataset
df = load_data()


# Use our existing 8-feature configuration
selected_features = [
    "R_DEBT_INCOME",
    "R_DEBT_SAVINGS",
    "R_SAVINGS_INCOME",
    "SAVINGS",
    "CAT_CREDIT_CARD",
    "CAT_MORTGAGE",
    "CAT_SAVINGS_ACCOUNT",
    "CAT_DEPENDENTS"
]


# Models to test
experiments = [
    {"name": "Linear Regression", "model": "Linear Regression"},
    {
        "name": "Polynomial Regression (Degree 2)",
        "model": "Polynomial Regression",
        "degree": 2
    },
    {"name": "ElasticNet", "model": "ElasticNet"},
    {"name": "XGBoost", "model": "XGBoost"},
    {"name": "Ridge Regression", "model": "Ridge Regression"},
    {"name": "Random Forest", "model": "Random Forest"},
    {"name": "Gradient Boosting", "model": "Gradient Boosting"},
    {"name": "ElasticNet", "model": "ElasticNet"},
]


# Run experiments
#for experiment in experiments:

    #print("\n" + "=" * 50)
    #print(f"Running: {experiment['name']}")
    #print("=" * 50)

    #results = run_experiment(
    #    df=df,
    #    selected_features=selected_features,
    #    model_name=experiment["model"],
    #    polynomial_degree=experiment.get("degree"),
    #    random_state=42
    #)

    #print(f"MAE:    {results['mae']:.4f}")
    #print(f"RMSE:   {results['rmse']:.4f}")
    #print(f"R²:     {results['r2']:.4f}")
    #print(f"CV MAE: {results['cv_mae']:.4f}")

    #print(f"Best parameters: {results['best_params']}")

    #print("\nCustomer predictions:")
    #print(results["customer_results"].head())

results = run_experiment(
    df=df,
    selected_features=selected_features,
    model_name="Lasso",
    random_state=42,
    tuning_mode="manual",
    model_params={"model__alpha": 0.1}
)

print(results["best_params"])
print(results["mae"])
print(results["cv_mae"])