import pandas as pd


# ============================================================
# HISTORICAL CREDIT SCORE REGRESSION EXPERIMENTS
# ============================================================

REGRESSION_EXPERIMENTS = [

    # --------------------------------------------------------
    # ALL FEATURES
    # --------------------------------------------------------

    {
        "id": "REG-001",
        "model": "Elastic Net",
        "feature_set": "All Features",
        "n_features": 86,
        "mae": 19.8228,
        "rmse": 26.8099,
        "r2": 0.8189,
        "cv_mae": 19.9995,
        "hyperparameters": {
            "alpha": 0.7848,
            "l1_ratio": 0.99
        },
        "notes": "Full-feature Elastic Net with preprocessing and hyperparameter tuning."
    },

    {
        "id": "REG-002",
        "model": "Lasso",
        "feature_set": "All Features",
        "n_features": 86,
        "mae": 19.8444,
        "rmse": 26.7427,
        "r2": 0.8198,
        "cv_mae": 19.9606,
        "hyperparameters": {
            "alpha": 0.57362
        },
        "notes": "Retained 29 encoded features and eliminated 57."
    },

    {
        "id": "REG-003",
        "model": "Elastic Net",
        "feature_set": "Lasso-Selected Features",
        "n_features": 30,
        "mae": 20.4076,
        "rmse": 27.4510,
        "r2": 0.8102,
        "cv_mae": 19.7582,
        "hyperparameters": {
            "alpha": 0.2336,
            "l1_ratio": 0.95
        },
        "notes": (
            "Lasso initially selected 29 encoded features representing "
            "28 original columns. These were mapped back to original "
            "columns and preprocessed again, producing 30 encoded inputs."
        )
    },


    # --------------------------------------------------------
    # 8 FEATURES
    # --------------------------------------------------------

    {
        "id": "REG-004",
        "model": "Linear Regression",
        "feature_set": "8 Features",
        "n_features": 8,
        "mae": 23.0273,
        "rmse": 30.8183,
        "r2": 0.7607,
        "cv_mae": None,
        "hyperparameters": {},
        "notes": "Eight-feature regression experiment."
    },

    {
        "id": "REG-005",
        "model": "Ridge Regression",
        "feature_set": "8 Features",
        "n_features": 8,
        "mae": 23.0273,
        "rmse": 30.8184,
        "r2": 0.7607,
        "cv_mae": None,
        "hyperparameters": {
            "alpha": 0.01
        },
        "notes": "Ridge regression with StandardScaler and GridSearchCV."
    },

    {
        "id": "REG-006",
        "model": "Gradient Boosting",
        "feature_set": "8 Features",
        "n_features": 8,
        "mae": 24.2508,
        "rmse": 31.8378,
        "r2": 0.7446,
        "cv_mae": None,
        "hyperparameters": {
            "n_estimators": 200,
            "learning_rate": 0.05,
            "max_depth": 2,
            "min_samples_leaf": 5,
            "loss": "squared_error"
        },
        "notes": "Gradient Boosting regression."
    },

    {
        "id": "REG-007",
        "model": "Polynomial Regression",
        "feature_set": "8 Features",
        "n_features": 8,
        "mae": 24.4369,
        "rmse": 32.1548,
        "r2": 0.7395,
        "cv_mae": None,
        "hyperparameters": {
            "degree": 2
        },
        "notes": "Degree-2 polynomial regression."
    },

    {
        "id": "REG-008",
        "model": "Random Forest",
        "feature_set": "8 Features",
        "n_features": 8,
        "mae": 25.0241,
        "rmse": 33.2121,
        "r2": 0.7221,
        "cv_mae": None,
        "hyperparameters": {
            "n_estimators": 300,
            "min_samples_leaf": 3,
            "random_state": 42,
            "n_jobs": -1
        },
        "notes": "Random Forest regression."
    },


    # --------------------------------------------------------
    # 10 FEATURES
    # --------------------------------------------------------

    {
        "id": "REG-009",
        "model": "Linear Regression",
        "feature_set": "10 Features",
        "n_features": 10,
        "mae": 23.03,
        "rmse": 30.64,
        "r2": 0.7634,
        "cv_mae": None,
        "hyperparameters": {},
        "notes": "Notebook output reports MAE and RMSE to two decimal places."
    },

    {
        "id": "REG-010",
        "model": "Ridge Regression",
        "feature_set": "10 Features",
        "n_features": 10,
        "mae": 23.03,
        "rmse": 30.64,
        "r2": 0.7634,
        "cv_mae": None,
        "hyperparameters": {
            "alpha": 1
        },
        "notes": "Ridge regression with StandardScaler and GridSearchCV."
    },

    {
        "id": "REG-011",
        "model": "Gradient Boosting",
        "feature_set": "10 Features",
        "n_features": 10,
        "mae": 24.55,
        "rmse": 33.60,
        "r2": 0.7157,
        "cv_mae": None,
        "hyperparameters": {
            "n_estimators": 200,
            "learning_rate": 0.05,
            "max_depth": 2,
            "min_samples_leaf": 5,
            "loss": "squared_error"
        },
        "notes": "Gradient Boosting regression."
    },

    {
        "id": "REG-012",
        "model": "Polynomial Regression",
        "feature_set": "10 Features",
        "n_features": 10,
        "mae": 25.48,
        "rmse": 33.70,
        "r2": 0.7139,
        "cv_mae": None,
        "hyperparameters": {
            "degree": 2
        },
        "notes": "Degree-2 polynomial regression."
    },

    {
        "id": "REG-013",
        "model": "Random Forest",
        "feature_set": "10 Features",
        "n_features": 10,
        "mae": 25.41,
        "rmse": 34.59,
        "r2": 0.6986,
        "cv_mae": None,
        "hyperparameters": {
            "n_estimators": 300,
            "min_samples_leaf": 3,
            "random_state": 42,
            "n_jobs": -1
        },
        "notes": "Random Forest regression."
    },


    # --------------------------------------------------------
    # DEBT TO INCOME RATIO ONLY FEATURE
    # --------------------------------------------------------

    {
        "id": "REG-014",
        "model": "Linear Regression",
        "feature_set": "Debt to Income Ratio",
        "n_features": 1,
        "mae": 23.2037,
        "rmse": 31.3145,
        "r2": 0.7530,
        "cv_mae": None,
        "hyperparameters": {},
        "notes": "Uses R_DEBT_INCOME only."
    },

    {
        "id": "REG-015",
        "model": "Polynomial Regression",
        "feature_set": "Debt to Income Ratio",
        "n_features": 1,
        "mae": 23.2592,
        "rmse": 31.3551,
        "r2": 0.7523,
        "cv_mae": None,
        "hyperparameters": {
            "degree": 2
        },
        "notes": "Degree-2 polynomial regression using R_DEBT_INCOME."
    },

    {
        "id": "REG-016",
        "model": "Random Forest",
        "feature_set": "Debt to Income Ratio",
        "n_features": 1,
        "mae": 26.0177,
        "rmse": 34.1103,
        "r2": 0.7069,
        "cv_mae": None,
        "hyperparameters": {
            "n_estimators": 300,
            "min_samples_leaf": 3,
            "random_state": 42,
            "n_jobs": -1
        },
        "notes": "Random Forest using R_DEBT_INCOME only."
    },


    # --------------------------------------------------------
    # LASSO — 8 FEATURES
    # --------------------------------------------------------

    {
        "id": "REG-017",
        "model": "Lasso",
        "feature_set": "8 Features",
        "n_features": 8,
        "mae": 23.0390,
        "rmse": 30.8807,
        "r2": 0.7598,
        "cv_mae": None,
        "hyperparameters": {
            "alpha": 0.38566
        },
        "notes": "Lasso with StandardScaler and GridSearchCV."
    }
]


# ============================================================
# REGISTRY FUNCTIONS
# ============================================================

def get_regression_experiments():
    """
    Return all historical regression experiments.
    """

    return pd.DataFrame(REGRESSION_EXPERIMENTS)


def get_regression_leaderboard(sort_by="mae"):
    """
    Return experiments sorted by a selected evaluation metric.

    Available metrics:
        mae  - lower is better
        rmse - lower is better
        r2   - higher is better
    """

    leaderboard = get_regression_experiments()

    sort_options = {
        "mae": ("mae", True),
        "rmse": ("rmse", True),
        "r2": ("r2", False)
    }

    if sort_by not in sort_options:
        raise ValueError(
            "Invalid sorting metric. Choose 'mae', 'rmse', or 'r2'."
        )

    column, ascending = sort_options[sort_by]

    leaderboard = leaderboard.sort_values(
        by=column,
        ascending=ascending
    ).reset_index(drop=True)

    leaderboard.insert(
        0,
        "rank",
        range(1, len(leaderboard) + 1)
    )

    return leaderboard