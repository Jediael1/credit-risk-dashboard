import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier


# --------------------------------------------------
# Preprocessing
# --------------------------------------------------

def make_one_hot_encoder():

    try:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )

    except TypeError:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse=False
        )


def build_preprocessor(X):

    numeric_cols = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_cols = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", make_one_hot_encoder())
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric_cols),
        ("categorical", categorical_pipe, categorical_cols)
    ], remainder="drop")


# --------------------------------------------------
# Model definitions
# --------------------------------------------------

def get_model_specs(random_state=42):

    model_specs = {

        "Logistic Regression": (
            LogisticRegression(
                max_iter=3000,
                random_state=random_state
            ),
            {
                "model__C": [0.01, 0.1, 1, 10],
                "model__class_weight": [None, "balanced"]
            }
        ),

        "Decision Tree": (
            DecisionTreeClassifier(
                random_state=random_state
            ),
            {
                "model__max_depth": [None, 3, 5, 10],
                "model__min_samples_leaf": [1, 3, 5],
                "model__class_weight": [None, "balanced"]
            }
        ),

        "Random Forest": (
            RandomForestClassifier(
                random_state=random_state,
                n_jobs=-1
            ),
            {
                "model__n_estimators": [150, 300],
                "model__max_depth": [None, 8],
                "model__min_samples_leaf": [1, 3],
                "model__class_weight": [None, "balanced"]
            }
        ),

        "Extra Trees": (
            ExtraTreesClassifier(
                random_state=random_state,
                n_jobs=-1
            ),
            {
                "model__n_estimators": [150, 300],
                "model__max_depth": [None, 8],
                "model__min_samples_leaf": [1, 3],
                "model__class_weight": [None, "balanced"]
            }
        ),

        "Gradient Boosting": (
            GradientBoostingClassifier(
                random_state=random_state
            ),
            {
                "model__n_estimators": [100, 200],
                "model__learning_rate": [0.03, 0.1],
                "model__max_depth": [1, 2, 3]
            }
        ),

        "SVM": (
            SVC(
                probability=True,
                random_state=random_state
            ),
            {
                "model__C": [0.1, 1, 10],
                "model__kernel": ["rbf", "linear"],
                "model__class_weight": [None, "balanced"]
            }
        ),

        "KNN": (
            KNeighborsClassifier(),
            {
                "model__n_neighbors": [5, 9, 15],
                "model__weights": ["uniform", "distance"],
                "model__p": [1, 2]
            }
        )
    }

    # XGBoost

    model_specs["XGBoost"] = (
        XGBClassifier(
            objective="binary:logistic",
            eval_metric="auc",
            random_state=random_state,
            n_jobs=1
        ),
        {
            "model__n_estimators": [100, 200],
            "model__max_depth": [2, 3],
            "model__learning_rate": [0.03, 0.1],
            "model__subsample": [0.8, 1.0]
        }
    )

    return model_specs

# --------------------------------------------------
# Experiment runner
# --------------------------------------------------

def run_classification_experiment(
    df,
    features,
    model_name,
    random_state=42,
    tuning_mode="Automatic",
    manual_params=None
):

    target = "DEFAULT"

    # Validate dataset
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found.")

    if "CUST_ID" in features:
        raise ValueError("CUST_ID cannot be used as a predictor.")

    missing_features = [
        col for col in features
        if col not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Features not found in dataset: {missing_features}"
        )

    y = df[target]

    if y.isna().any():
        raise ValueError("The target contains missing values.")

    if set(y.unique()) != {0, 1}:
        raise ValueError("DEFAULT must contain only 0 and 1.")

    X = df[features].copy()

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=random_state,
        stratify=y
    )

    # Cross-validation
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=random_state
    )

    # Build pipeline
    preprocessor = build_preprocessor(X_train)

    model_specs = get_model_specs(random_state)

    if model_name not in model_specs:
        raise ValueError(f"Unknown model: {model_name}")

    model, param_grid = model_specs[model_name]

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    # Hyperparameter tuning
    if tuning_mode == "Automatic":

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            refit=True,
            return_train_score=False,
            error_score="raise"
        )

    elif tuning_mode == "Manual":

        if not manual_params:
            raise ValueError(
                "Manual tuning requires at least one hyperparameter."
            )

        # Convert selected parameters into a single-candidate grid
        manual_grid = {
            key: [value]
            for key, value in manual_params.items()
        }

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=manual_grid,
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            refit=True,
            return_train_score=False,
            error_score="raise"
        )

    else:
        raise ValueError(
            "tuning_mode must be 'Automatic' or 'Manual'."
        )

    search.fit(X_train, y_train)

    best_model = search.best_estimator_

    # Predictions
    y_pred = best_model.predict(X_test)

    if hasattr(best_model, "predict_proba"):
        y_score = best_model.predict_proba(X_test)[:, 1]
    else:
        y_score = best_model.decision_function(X_test)


    # Customer-level predictions
    customer_predictions = pd.DataFrame({
        "CUST_ID": df.loc[X_test.index, "CUST_ID"].values,
        "Actual Default": y_test.values,
        "Predicted Default": y_pred,
        "Default Probability": y_score
    })

    # Evaluation metrics
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(
            y_test, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_test, y_pred, zero_division=0
        ),
        "F1": f1_score(
            y_test, y_pred, zero_division=0
        ),
        "Test ROC-AUC": roc_auc_score(y_test, y_score),
        "CV ROC-AUC": search.best_score_
    }

    return {
        "model_name": model_name,
        "features": features,
        "best_model": best_model,
        "best_params": search.best_params_,
        "metrics": metrics,
        "y_test": y_test,
        "y_pred": y_pred,
        "y_score": y_score,
        "customer_predictions": customer_predictions,
        "confusion_matrix": confusion_matrix(
            y_test, y_pred, labels=[0, 1]
        ),
        "classification_report": classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            zero_division=0,
            output_dict=True
        ),
        "cv_results": pd.DataFrame(search.cv_results_)
    }