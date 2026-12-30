import numpy as np
import pandas as pd

from src.config import TARGET_COLUMN
from src.data_loader import load_raw_dataset
from src.preprocessing import apply_smote, prepare_data


def test_preprocessing_split_and_transform():
    df = load_raw_dataset()

    (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor,
        feature_names,
    ) = prepare_data(df)

    assert len(X_train) + len(X_test) == len(df)
    assert len(y_train) == len(X_train)
    assert len(y_test) == len(X_test)

    assert X_train.shape[1] == X_test.shape[1]
    assert X_train.shape[1] == len(feature_names)

    assert TARGET_COLUMN not in feature_names


def test_apply_smote_balances_training_classes():
    rng = np.random.RandomState(42)
    X_majority = rng.normal(loc=0.0, scale=1.0, size=(30, 4))
    X_minority = rng.normal(loc=2.0, scale=1.0, size=(10, 4))
    X_train = np.vstack([X_majority, X_minority])
    y_train = np.array([0] * 30 + [1] * 10)

    X_res, y_res, summary = apply_smote(X_train, y_train, k_neighbors=3, random_state=42)

    assert X_res.shape[0] == 60
    assert X_res.shape[1] == 4
    assert summary["before"] == {0: 30, 1: 10}
    assert summary["after"] == {0: 30, 1: 30}
    assert summary["synthetic_samples_added"] == 20
    # Ensure original training arrays were not mutated
    assert len(y_train) == 40
    assert np.sum(y_res == 1) == 30