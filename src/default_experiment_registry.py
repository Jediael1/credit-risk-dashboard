import pandas as pd


# ============================================================
# HISTORICAL DEFAULT CLASSIFICATION EXPERIMENTS
# ============================================================

CLASSIFICATION_EXPERIMENTS = []


# ============================================================
# REGISTRY FUNCTIONS
# ============================================================

def get_classification_experiments():
    """
    Return all historical classification experiments.
    """

    return pd.DataFrame(CLASSIFICATION_EXPERIMENTS)


def get_classification_leaderboard(sort_by="test_roc_auc"):
    """
    Return experiments sorted by a selected evaluation metric.

    Available metrics:
        test_roc_auc - higher is better
        cv_roc_auc   - higher is better
        accuracy     - higher is better
        precision    - higher is better
        recall       - higher is better
        f1           - higher is better
    """

    leaderboard = get_classification_experiments()

    if leaderboard.empty:
        return leaderboard

    sort_options = {
        "test_roc_auc": False,
        "cv_roc_auc": False,
        "accuracy": False,
        "precision": False,
        "recall": False,
        "f1": False
    }

    if sort_by not in sort_options:
        raise ValueError(
            "Invalid sorting metric. Choose from: "
            f"{list(sort_options.keys())}"
        )

    leaderboard = leaderboard.sort_values(
        by=sort_by,
        ascending=sort_options[sort_by]
    ).reset_index(drop=True)

    leaderboard.insert(
        0,
        "rank",
        range(1, len(leaderboard) + 1)
    )

    return leaderboard


def create_classification_experiment_record(result, experiment_number):
    """
    Convert a completed classification experiment into a history record.
    """

    metrics = result["metrics"]
    features = result["features"]

    return {
        "id": f"CLS-{experiment_number:03d}",
        "model": result["model_name"],
        "features": features,
        "n_features": len(features),
        "accuracy": metrics["Accuracy"],
        "precision": metrics["Precision"],
        "recall": metrics["Recall"],
        "f1": metrics["F1"],
        "test_roc_auc": metrics["Test ROC-AUC"],
        "cv_roc_auc": metrics["CV ROC-AUC"],
        "hyperparameters": result["best_params"]
    }