import matplotlib

matplotlib.use("Agg")

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.explainability import (
    compute_shap_values,
    create_single_shap_figure,
    explain_single_applicant,
    extract_positive_class_shap,
    format_feature_name,
    generate_shap_explanations,
)


def _train_small_rf():
    rng = np.random.RandomState(42)
    X = rng.randn(40, 4)
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X, y)
    feature_names = ["duration", "credit_amount", "checking_status_A11", "housing_A152"]
    return model, X, y, feature_names


def test_format_feature_name():
    assert format_feature_name("duration") == "Loan Duration (months)"
    assert format_feature_name("checking_status_A11") == "Checking: Overdrawn (< ₹0)"
    assert format_feature_name("housing_A152") == "Housing: Own House"
    assert format_feature_name("custom_feature") == "Custom Feature"


def test_extract_positive_class_shap_3d_array():
    arr = np.zeros((5, 4, 2))
    arr[:, :, 1] = 0.25
    exp_val = np.array([0.7, 0.3])

    pos, base = extract_positive_class_shap(arr, exp_val)

    assert pos.shape == (5, 4)
    assert np.allclose(pos, 0.25)
    assert base == 0.3


def test_extract_positive_class_shap_list_format():
    cls0 = np.full((3, 2), -0.1)
    cls1 = np.full((3, 2), 0.1)
    pos, base = extract_positive_class_shap([cls0, cls1], [0.6, 0.4])

    assert pos.shape == (3, 2)
    assert np.allclose(pos, 0.1)
    assert base == 0.4


def test_compute_shap_values_and_single_explanation():
    model, X, _, feature_names = _train_small_rf()

    shap_pos, base_val, display_names = compute_shap_values(model, X[:5], feature_names)
    assert shap_pos.shape == (5, 4)
    assert 0.0 <= base_val <= 1.0
    assert len(display_names) == 4

    explanation = explain_single_applicant(model, X[0], feature_names, top_k=3)
    assert "base_value" in explanation
    assert "predicted_probability" in explanation
    assert len(explanation["contributions"]) == 3

    fig = create_single_shap_figure(explanation, top_k=3)
    assert fig is not None
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_generate_shap_explanations_saves_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr("src.explainability.ASSETS_DIR", str(tmp_path))
    monkeypatch.setattr("src.explainability.REPORTS_DIR", str(tmp_path))

    model, X, y, feature_names = _train_small_rf()
    report = generate_shap_explanations(
        model,
        X[:12],
        y[:12],
        feature_names,
        model_name="Random Forest",
        max_display=4,
    )

    assert report["model"] == "Random Forest"
    assert report["explainer"] == "SHAP TreeExplainer"
    assert len(report["top_features"]) == 4
    assert (tmp_path / "shap_summary.png").exists()
    assert (tmp_path / "shap_bar.png").exists()
    assert (tmp_path / "shap_waterfall.png").exists()
    assert (tmp_path / "shap_summary.json").exists()
