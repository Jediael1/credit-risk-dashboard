from src.data_loader import load_data
from src.credit_score_model import run_experiment

df = load_data()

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

results = run_experiment(
    df,
    selected_features=selected_features,
    random_state=42
)

print("Best parameters:", results["best_params"])
print("CV MAE:", results["cv_mae"])
print("Test MAE:", results["mae"])
print("Test RMSE:", results["rmse"])
print("Test R²:", results["r2"])

print("\nTraining records:", results["train_size"])
print("Testing records:", results["test_size"])

print("\nCustomer predictions:")
print(results["customer_results"].head(10))