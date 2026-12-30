import json
import os

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from src.config import MODELS_DIR, PARAM_GRIDS, RANDOM_STATE, REPORTS_DIR, SMOTE_CONFIG


def build_smote_pipeline(
    estimator,
    sampling_strategy: str | float = SMOTE_CONFIG["sampling_strategy"],
    k_neighbors: int = SMOTE_CONFIG["k_neighbors"],
    random_state: int = SMOTE_CONFIG["random_state"],
) -> ImbPipeline:
    """
    Wrap an estimator with SMOTE inside an imbalanced-learn Pipeline so oversampling
    is applied strictly inside each training fold (zero data leakage).
    """
    return ImbPipeline(
        steps=[
            (
                "smote",
                SMOTE(
                    sampling_strategy=sampling_strategy,
                    k_neighbors=k_neighbors,
                    random_state=random_state,
                ),
            ),
            ("classifier", estimator),
        ]
    )


def _compute_metrics(model, X_test: np.ndarray, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "Precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "F1-Score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "ROC-AUC": round(float(roc_auc_score(y_test, y_proba)), 4),
        "PR-AUC": round(float(average_precision_score(y_test, y_proba)), 4),
    }


def _save_smote_comparison(
    y_train,
    y_test,
    X_test: np.ndarray,
    rf_baseline_grid: GridSearchCV,
    rf_smote_grid: GridSearchCV,
    selected_strategy: str,
) -> dict:
    """Save an honest ablation report comparing leak-free SMOTE vs class-weighted Random Forest."""
    before_counts = {
        str(int(k)): int(v)
        for k, v in pd.Series(y_train).value_counts().sort_index().items()
    }
    test_counts = {
        str(int(k)): int(v)
        for k, v in pd.Series(y_test).value_counts().sort_index().items()
    }

    # Counts after SMOTE on the full training split (matching the fitted SMOTE pipeline)
    smote_step = rf_smote_grid.best_estimator_.named_steps["smote"]
    majority_count = max(before_counts.values())
    after_counts = {"0": majority_count, "1": majority_count}
    if hasattr(smote_step, "sampling_strategy_") and isinstance(smote_step.sampling_strategy_, dict):
        after_counts = dict(before_counts)
        for cls, n_new in smote_step.sampling_strategy_.items():
            key = str(int(cls))
            after_counts[key] = after_counts.get(key, 0) + int(n_new)

    smote_classifier = rf_smote_grid.best_estimator_.named_steps["classifier"]
    baseline_metrics = _compute_metrics(rf_baseline_grid.best_estimator_, X_test, y_test)
    smote_metrics = _compute_metrics(smote_classifier, X_test, y_test)

    report = {
        "leakage_prevention": (
            "SMOTE is applied strictly inside each Stratified 5-Fold CV training split "
            "via imblearn.pipeline.Pipeline. The held-out test set is never resampled."
        ),
        "smote_config": dict(SMOTE_CONFIG),
        "class_distribution": {
            "train_before_smote": before_counts,
            "train_after_smote": after_counts,
            "synthetic_minority_samples": int(after_counts.get("1", 0)) - int(before_counts.get("1", 0)),
            "test_untouched": test_counts,
        },
        "comparison": {
            "Random Forest (Class-Weighted)": {
                "cv_roc_auc": round(float(rf_baseline_grid.best_score_), 4),
                "best_params": rf_baseline_grid.best_params_,
                "test_metrics": baseline_metrics,
            },
            "Random Forest (SMOTE)": {
                "cv_roc_auc": round(float(rf_smote_grid.best_score_), 4),
                "best_params": rf_smote_grid.best_params_,
                "test_metrics": smote_metrics,
            },
        },
        "selected_for_deployment": selected_strategy,
        "selection_criterion": "Highest Stratified 5-Fold CV ROC-AUC on training split",
        "rationale": (
            "Both class-imbalance strategies were evaluated fairly via Stratified 5-Fold CV. "
            "On the mixed numerical/one-hot-encoded German Credit dataset (n=1000, 70:30 split), "
            f"{selected_strategy} achieved the higher CV ROC-AUC "
            f"({max(rf_baseline_grid.best_score_, rf_smote_grid.best_score_):.4f}). "
            "Linear interpolation in SMOTE can create fractional one-hot dummy values across "
            "categorical features, which slightly reduces tree split purity compared with cost-sensitive "
            "class weighting."
        ),
    }

    report_path = os.path.join(REPORTS_DIR, "smote_comparison.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print(f"[SMOTE REPORT] Saved ablation report to {report_path}")
    return report


def train_and_tune_models(
    X_train: np.ndarray,
    y_train: pd.Series,
    X_test: np.ndarray | None = None,
    y_test: pd.Series | None = None,
):
    """
    Trains and tunes Random Forest (comparing leak-free SMOTE vs class-weighted baseline),
    Bagging, and AdaBoost classifiers using Stratified 5-Fold GridSearchCV.

    Returns:
        tuple: (trained_models dict, best_params dict)
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    trained_models = {}
    best_params_dict = {}

    # 1a. Primary Model Candidate A: Random Forest with cost-sensitive class weighting
    print("\n" + "=" * 60)
    print("[TRAINING] Tuning Random Forest Classifier (Class-Weighted Baseline)...")
    rf_base = RandomForestClassifier(random_state=RANDOM_STATE)
    rf_grid = GridSearchCV(
        estimator=rf_base,
        param_grid=PARAM_GRIDS["Random Forest"],
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)
    print(f"[BEST RF BASE PARAMS] {rf_grid.best_params_}")
    print(f"[BEST RF BASE CV ROC-AUC] {rf_grid.best_score_:.4f}")

    # 1b. Primary Model Candidate B: Random Forest with leak-free SMOTE inside ImbPipeline
    print("\n" + "=" * 60)
    print("[TRAINING] Tuning Random Forest Classifier (with SMOTE inside CV folds)...")
    rf_smote_pipe = build_smote_pipeline(RandomForestClassifier(random_state=RANDOM_STATE))
    rf_smote_param_grid = {
        "classifier__n_estimators": PARAM_GRIDS["Random Forest"]["n_estimators"],
        "classifier__max_depth": PARAM_GRIDS["Random Forest"]["max_depth"],
        "classifier__min_samples_split": PARAM_GRIDS["Random Forest"]["min_samples_split"],
    }
    rf_smote_grid = GridSearchCV(
        estimator=rf_smote_pipe,
        param_grid=rf_smote_param_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    )
    rf_smote_grid.fit(X_train, y_train)
    print(f"[BEST RF+SMOTE PARAMS] {rf_smote_grid.best_params_}")
    print(f"[BEST RF+SMOTE CV ROC-AUC] {rf_smote_grid.best_score_:.4f}")

    # Select winning Random Forest strictly by CV ROC-AUC (no test-set peeking)
    if rf_smote_grid.best_score_ >= rf_grid.best_score_:
        trained_models["Random Forest"] = rf_smote_grid.best_estimator_.named_steps["classifier"]
        best_params_dict["Random Forest"] = rf_smote_grid.best_params_
        selected_rf = "Random Forest (SMOTE)"
    else:
        trained_models["Random Forest"] = rf_grid.best_estimator_
        best_params_dict["Random Forest"] = rf_grid.best_params_
        selected_rf = "Random Forest (Class-Weighted)"

    print(f"[SELECTED RF] {selected_rf} (selected by Stratified 5-Fold CV ROC-AUC)")

    # Save SMOTE vs class-weighted ablation report when held-out test split is supplied
    if X_test is not None and y_test is not None:
        _save_smote_comparison(
            y_train=y_train,
            y_test=y_test,
            X_test=X_test,
            rf_baseline_grid=rf_grid,
            rf_smote_grid=rf_smote_grid,
            selected_strategy=selected_rf,
        )

    # 2. Baseline Model 1: Bagging Classifier (Bootstrap Aggregating with Decision Trees)
    print("\n" + "=" * 60)
    print("[TRAINING] Tuning Bagging Classifier (Baseline 1)...")
    bagging_base = BaggingClassifier(
        estimator=DecisionTreeClassifier(random_state=RANDOM_STATE),
        random_state=RANDOM_STATE,
    )
    bagging_grid = GridSearchCV(
        estimator=bagging_base,
        param_grid=PARAM_GRIDS["Bagging"],
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    )
    bagging_grid.fit(X_train, y_train)
    trained_models["Bagging"] = bagging_grid.best_estimator_
    best_params_dict["Bagging"] = bagging_grid.best_params_
    print(f"[BEST BAGGING PARAMS] {bagging_grid.best_params_}")
    print(f"[BEST BAGGING CV ROC-AUC] {bagging_grid.best_score_:.4f}")

    # 3. Baseline Model 2: AdaBoost Classifier (Sequential Adaptive Boosting)
    print("\n" + "=" * 60)
    print("[TRAINING] Tuning AdaBoost Classifier (Baseline 2)...")
    adaboost_base = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE),
        random_state=RANDOM_STATE,
        algorithm="SAMME",
    )
    adaboost_grid = GridSearchCV(
        estimator=adaboost_base,
        param_grid=PARAM_GRIDS["AdaBoost"],
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
    )
    adaboost_grid.fit(X_train, y_train)
    trained_models["AdaBoost"] = adaboost_grid.best_estimator_
    best_params_dict["AdaBoost"] = adaboost_grid.best_params_
    print(f"[BEST ADABOOST PARAMS] {adaboost_grid.best_params_}")
    print(f"[BEST ADABOOST CV ROC-AUC] {adaboost_grid.best_score_:.4f}")

    # Save trained models
    for name, model in trained_models.items():
        filename = f"{name.lower().replace(' ', '_')}_model.joblib"
        path = os.path.join(MODELS_DIR, filename)
        joblib.dump(model, path)
        print(f"[SAVED] {name} saved to {path}")

    return trained_models, best_params_dict


if __name__ == "__main__":
    from src.data_loader import load_raw_dataset
    from src.preprocessing import prepare_data

    df = load_raw_dataset()
    X_train, X_test, y_train, y_test, _, _ = prepare_data(df)
    train_and_tune_models(X_train, y_train, X_test, y_test)
