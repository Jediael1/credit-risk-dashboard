import numpy as np
import pandas as pd
import joblib
import os
from sklearn.model_selection import GridSearchCV
from xgboost import XGBRegressor

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.linear_model import Lasso

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    PolynomialFeatures
)

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    ElasticNet
)

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)


# --------------------------------------------------
# 1. PREPROCESSING
# --------------------------------------------------

def build_preprocessor(
    numerical_features,
    categorical_features,
    polynomial_degree=None
):

    # Numerical preprocessing
    numerical_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    # Optional polynomial expansion
    if polynomial_degree is not None:
        numerical_steps.append(
            (
                "polynomial",
                PolynomialFeatures(
                    degree=polynomial_degree,
                    include_bias=False
                )
            )
        )

    numerical_steps.append(
        ("scaler", StandardScaler())
    )

    numerical_pipeline = Pipeline(numerical_steps)

    # Categorical preprocessing
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    return preprocessor


# --------------------------------------------------
# 2. MODEL FACTORY
# --------------------------------------------------

def build_model(model_name):

    models = {

        "Linear Regression": LinearRegression(),

        "Ridge Regression": Ridge(),

        "ElasticNet": ElasticNet(
            max_iter=100_000
        ),

        "Lasso": Lasso(max_iter=100_000),

        "XGBoost": XGBRegressor(
            objective="reg:squarederror",
            random_state=42,
            n_jobs=1,
            tree_method="hist"
        ),

        "Random Forest": RandomForestRegressor(
            random_state=42,
            n_jobs=1
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            random_state=42
        )
    }

    if model_name not in models:
        raise ValueError(
            f"Unknown model: {model_name}"
        )

    return models[model_name]

# --------------------------------------------------
# 3. HYPERPARAMETER CONFIGURATION
# --------------------------------------------------

def get_param_grid(model_name):

    param_grids = {

        "Linear Regression": {},

        "Polynomial Regression": {},

        "Ridge Regression": {
            "model__alpha": np.logspace(-3, 3, 10)
        },

        "Lasso": {
            "model__alpha": np.logspace(-3, 3, 10)
        },

        "XGBoost": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [2, 4],
            "model__learning_rate": [0.03, 0.1],
            "model__subsample": [0.8, 1.0],
            "model__colsample_bytree": [0.8, 1.0]
        },

        "ElasticNet": {
            "model__alpha": np.logspace(-3, 2, 20),
            "model__l1_ratio": [
                0.1, 0.3, 0.5, 0.7,
                0.9, 0.95, 0.99
            ]
        },

        "Random Forest": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 10, 20],
            "model__min_samples_leaf": [1, 2]
        },

        "Gradient Boosting": {
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.03, 0.1],
            "model__max_depth": [2, 3]
        }
    }

    if model_name not in param_grids:
        raise ValueError(
            f"No hyperparameter configuration found for: {model_name}"
        )

    return param_grids[model_name]

# --------------------------------------------------
# 4. MODEL TUNING
# --------------------------------------------------

def tune_model(model_pipeline, model_name, X_train, y_train):

    param_grid = get_param_grid(model_name)

    grid_search = GridSearchCV(
        estimator=model_pipeline,
        param_grid=param_grid,
        cv=5,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
        return_train_score=True
    )

    grid_search.fit(X_train, y_train)

    return grid_search


# --------------------------------------------------
# 5. MODEL PIPELINE
# --------------------------------------------------

def build_model_pipeline(
    preprocessor,
    model_name,
    polynomial_degree=None
):

    if polynomial_degree is not None:

        if model_name != "Polynomial Regression":
            raise ValueError(
                "Polynomial degree can only be used "
                "with Polynomial Regression."
            )

        if polynomial_degree not in [1, 2, 3, 4]:
            raise ValueError(
                "Polynomial degree must be between 1 and 4."
            )

    if model_name == "Polynomial Regression":

        model = LinearRegression()

    else:

        model = build_model(model_name)

    model_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    return model_pipeline


# --------------------------------------------------
# 6. FEATURE IDENTIFICATION
# --------------------------------------------------

def identify_feature_types(X):

    numerical_features = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    return numerical_features, categorical_features


# --------------------------------------------------
# 7. MODEL EVALUATION
# --------------------------------------------------

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "predictions": predictions
    }


# --------------------------------------------------
# 8. EXPERIMENT RUNNER
# --------------------------------------------------

def run_experiment(
    df,
    selected_features,
    model_name="ElasticNet",
    polynomial_degree=None,
    random_state=42,
    tuning_mode="automatic",
    model_params=None
):

    target = "CREDIT_SCORE"

    excluded_columns = [
        "CREDIT_SCORE",
        "CUST_ID",
        "DEFAULT"
    ]

    model_params = model_params or {}

    # Validate tuning mode
    if tuning_mode not in ["automatic", "manual"]:
        raise ValueError(
            "Tuning mode must be automatic or manual."
        )

    # Validate selected features
    if not selected_features:
        raise ValueError(
            "Please select at least one feature."
        )

    invalid_features = [
        feature for feature in selected_features
        if feature not in df.columns
        or feature in excluded_columns
    ]

    if invalid_features:
        raise ValueError(
            f"Invalid features selected: {invalid_features}"
        )

    if target not in df.columns:
        raise ValueError(
            f"Target column '{target}' not found."
        )

    if "CUST_ID" not in df.columns:
        raise ValueError(
            "CUST_ID column not found."
        )

    # Validate polynomial degree
    if model_name == "Polynomial Regression":

        if polynomial_degree not in [1, 2, 3, 4]:
            raise ValueError(
                "Polynomial degree must be between 1 and 4."
            )

    elif polynomial_degree is not None:

        raise ValueError(
            "Polynomial degree is only applicable "
            "to Polynomial Regression."
        )

    # Separate predictors, target and customer IDs
    X = df[selected_features].copy()
    y = df[target].copy()
    customer_ids = df["CUST_ID"].copy()

    # Split dataset
    (
        X_train,
        X_test,
        y_train,
        y_test,
        id_train,
        id_test
    ) = train_test_split(
        X,
        y,
        customer_ids,
        test_size=0.2,
        random_state=random_state
    )

    # Identify feature types
    numerical_features, categorical_features = (
        identify_feature_types(X_train)
    )

    # Apply polynomial expansion only when required
    degree = (
        polynomial_degree
        if model_name == "Polynomial Regression"
        else None
    )

    # Build preprocessing pipeline
    preprocessor = build_preprocessor(
        numerical_features,
        categorical_features,
        polynomial_degree=degree
    )

    # Build model pipeline
    model_pipeline = build_model_pipeline(
        preprocessor,
        model_name,
        polynomial_degree=polynomial_degree
    )

    # --------------------------------------------------
    # AUTOMATIC TUNING
    # --------------------------------------------------

    if tuning_mode == "automatic":

        param_grid = get_param_grid(model_name)

        grid_parameters = set(param_grid.keys())
        additional_parameters = set(model_params.keys())

        # Prevent users from overriding grid-search parameters
        overlapping_parameters = (
            grid_parameters & additional_parameters
        )

        if overlapping_parameters:
            raise ValueError(
                "These parameters are already controlled "
                f"by GridSearchCV: {overlapping_parameters}"
            )

        # Apply additional fixed parameters
        if model_params:
            model_pipeline.set_params(**model_params)

        grid_search = tune_model(
            model_pipeline,
            model_name,
            X_train,
            y_train
        )

        best_model = grid_search.best_estimator_

        best_params = {
            **grid_search.best_params_,
            **model_params
        }

        cv_mae = -grid_search.best_score_

        # Collect all tested configurations
        search_results = pd.DataFrame(
            grid_search.cv_results_
        )

        search_results["mean_cv_mae"] = (
            -search_results["mean_test_score"]
        )

        search_results["std_cv_mae"] = (
            search_results["std_test_score"]
        )

        search_results = search_results[
            [
                "params",
                "mean_cv_mae",
                "std_cv_mae",
                "rank_test_score"
            ]
        ].sort_values("rank_test_score")

    # --------------------------------------------------
    # MANUAL TUNING
    # --------------------------------------------------

    else:

        if model_params:
            model_pipeline.set_params(**model_params)

        best_model = model_pipeline.fit(
            X_train,
            y_train
        )

        best_params = model_params.copy()

        cv_mae = None

        search_results = pd.DataFrame()

    # --------------------------------------------------
    # EVALUATION
    # --------------------------------------------------

    evaluation = evaluate_model(
        best_model,
        X_test,
        y_test
    )

    predictions = evaluation["predictions"]

    # Collect customer-level predictions
    customer_results = pd.DataFrame({
        "CUST_ID": id_test.values,
        "Actual": y_test.values,
        "Predicted": predictions,
        "Error": predictions - y_test.values
    })

    return {
        "model": best_model,
        "model_name": model_name,
        "polynomial_degree": polynomial_degree,
        "selected_features": selected_features,
        "random_state": random_state,
        "tuning_mode": tuning_mode,
        "model_params": model_params,
        "best_params": best_params,
        "search_results": search_results,
        "cv_mae": cv_mae,
        "mae": evaluation["mae"],
        "rmse": evaluation["rmse"],
        "r2": evaluation["r2"],
        "train_size": len(X_train),
        "test_size": len(X_test),
        "customer_results": customer_results
    }

# --------------------------------------------------
# 9. MODEL PERSISTENCE
# --------------------------------------------------

def save_model(
    model,
    path="models/credit_score_model.joblib"
):

    directory = os.path.dirname(path)

    if directory:
        os.makedirs(directory, exist_ok=True)

    joblib.dump(model, path)

    return path


def load_model(
    path="models/credit_score_model.joblib"
):

    return joblib.load(path)


# --------------------------------------------------
# 10. CREDIT SCORE PREDICTION
# --------------------------------------------------

def predict_credit_score(model, customer_data):

    prediction = model.predict(customer_data)

    return prediction[0]
