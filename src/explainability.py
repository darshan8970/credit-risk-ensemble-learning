import json
import os
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import ASSETS_DIR, CATEGORICAL_FEATURES, CATEGORY_MAPPINGS, REPORTS_DIR

# Concise readable labels for numerical features
_NUMERICAL_LABELS = {
    "duration": "Loan Duration (months)",
    "credit_amount": "Credit Amount",
    "installment_rate": "Installment Rate Tier",
    "residence_since": "Years at Address",
    "age": "Applicant Age",
    "existing_credits": "Existing Bank Loans",
    "num_dependents": "Dependents",
    "credit_per_month": "Credit per Month",
    "log_credit_amount": "Log Credit Amount",
}

_CAT_PREFIX_LABELS = {
    "checking_status": "Checking",
    "credit_history": "Credit History",
    "purpose": "Purpose",
    "savings_status": "Savings",
    "employment_since": "Employment",
    "personal_status_sex": "Status",
    "other_debtors": "Guarantor",
    "property": "Property",
    "other_installment_plans": "Other EMIs",
    "housing": "Housing",
    "job": "Job",
    "telephone": "Telephone",
    "foreign_worker": "Foreign Worker",
}

_SHORT_VALUE_LABELS = {
    "checking_status": {
        "A11": "Overdrawn (< ₹0)",
        "A12": "Low (₹0-₹10k)",
        "A13": "High (≥ ₹10k)",
        "A14": "None",
    },
    "credit_history": {
        "A30": "No Prior History",
        "A31": "Past Defaults",
        "A32": "Paid On Time",
        "A33": "Restructured",
        "A34": "Excellent Record",
    },
    "savings_status": {
        "A61": "Low (< ₹5k)",
        "A62": "Moderate (₹5k-₹25k)",
        "A63": "Good (₹25k-₹50k)",
        "A64": "High (≥ ₹50k)",
        "A65": "None / Unknown",
    },
    "employment_since": {
        "A71": "Unemployed",
        "A72": "< 1 yr",
        "A73": "1-4 yrs",
        "A74": "4-7 yrs",
        "A75": "7+ yrs",
    },
    "other_installment_plans": {
        "A141": "Bank EMI",
        "A142": "Store EMI",
        "A143": "None",
    },
    "other_debtors": {
        "A101": "None",
        "A102": "Co-Applicant",
        "A103": "Guarantor",
    },
    "property": {
        "A121": "Real Estate",
        "A122": "Insurance / FD",
        "A123": "Car / Moveable",
        "A124": "None / Rented",
    },
    "housing": {
        "A151": "Rented",
        "A152": "Own House",
        "A153": "Free / Family",
    },
}


def format_feature_name(raw_name: str) -> str:
    """Convert an encoded feature name into a concise, human-readable label."""
    if raw_name in _NUMERICAL_LABELS:
        return _NUMERICAL_LABELS[raw_name]

    for col in sorted(CATEGORICAL_FEATURES, key=len, reverse=True):
        prefix = f"{col}_"
        if raw_name.startswith(prefix):
            code = raw_name[len(prefix):]
            col_label = _CAT_PREFIX_LABELS.get(col, col.replace("_", " ").title())
            val_label = _SHORT_VALUE_LABELS.get(col, {}).get(code)
            if val_label is None:
                full = CATEGORY_MAPPINGS.get(col, {}).get(code, code)
                val_label = full.split("(")[0].strip()
            return f"{col_label}: {val_label}"

    return raw_name.replace("_", " ").title()


def extract_positive_class_shap(
    shap_values: Any,
    expected_value: Any,
) -> tuple[np.ndarray, float]:
    """
    Normalize SHAP outputs across SHAP versions into a 2D array for class 1 (Default)
    and a scalar expected (base) value.
    """
    if isinstance(shap_values, list):
        pos_values = np.asarray(shap_values[1] if len(shap_values) > 1 else shap_values[0])
    else:
        arr = np.asarray(shap_values)
        if arr.ndim == 3:
            pos_values = arr[:, :, 1 if arr.shape[2] > 1 else 0]
        elif arr.ndim == 2:
            pos_values = arr
        else:
            raise ValueError(f"Unsupported SHAP values shape: {arr.shape}")

    exp_arr = np.ravel(np.asarray(expected_value, dtype=float))
    if exp_arr.size >= 2:
        base_value = float(exp_arr[1])
    elif exp_arr.size == 1:
        base_value = float(exp_arr[0])
    else:
        raise ValueError("Expected value cannot be empty.")

    return pos_values, base_value


def compute_shap_values(
    model: Any,
    X: np.ndarray,
    feature_names: list[str],
) -> tuple[np.ndarray, float, list[str]]:
    """Compute SHAP TreeExplainer values for class 1 (Default) on feature matrix X."""
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(1, -1)

    explainer = shap.TreeExplainer(model)
    raw_shap_values = explainer.shap_values(X_arr)
    shap_pos, base_value = extract_positive_class_shap(
        raw_shap_values,
        explainer.expected_value,
    )
    display_names = [format_feature_name(name) for name in feature_names]
    return shap_pos, base_value, display_names


def explain_single_applicant(
    model: Any,
    X_single: np.ndarray,
    feature_names: list[str],
    top_k: int = 10,
) -> dict[str, Any]:
    """Compute local SHAP feature contributions for a single preprocessed applicant."""
    X_arr = np.asarray(X_single, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(1, -1)

    shap_pos, base_value, display_names = compute_shap_values(model, X_arr, feature_names)
    row_shap = shap_pos[0]
    row_vals = X_arr[0]

    order = np.argsort(np.abs(row_shap))[::-1][:top_k]
    contributions = [
        {
            "feature": feature_names[idx],
            "display_name": display_names[idx],
            "shap_value": round(float(row_shap[idx]), 4),
            "feature_value": round(float(row_vals[idx]), 4),
        }
        for idx in order
    ]

    pred_prob = (
        float(model.predict_proba(X_arr)[0][1])
        if hasattr(model, "predict_proba")
        else float(base_value + np.sum(row_shap))
    )

    return {
        "base_value": round(base_value, 4),
        "predicted_probability": round(pred_prob, 4),
        "contributions": contributions,
    }


def generate_shap_explanations(
    model: Any,
    X_test: np.ndarray,
    y_test: Any,
    feature_names: list[str],
    model_name: str = "Random Forest",
    max_display: int = 15,
) -> dict[str, Any]:
    """
    Generate global and local SHAP explanations for a tree-based ensemble model,
    saving publication-quality plots to ASSETS_DIR and a summary JSON to REPORTS_DIR.
    """
    print("\n" + "=" * 60)
    print(f"[SHAP] Computing TreeExplainer values for {model_name}...")

    X_arr = np.asarray(X_test, dtype=float)
    y_arr = np.asarray(y_test).ravel()
    shap_pos, base_value, display_names = compute_shap_values(model, X_arr, feature_names)

    # 1. Global mean |SHAP| ranking
    mean_abs_shap = np.mean(np.abs(shap_pos), axis=0)
    top_indices = np.argsort(mean_abs_shap)[::-1][:max_display]
    top_features = [
        {
            "feature": feature_names[i],
            "display_name": display_names[i],
            "mean_abs_shap": round(float(mean_abs_shap[i]), 5),
        }
        for i in top_indices
    ]

    # 2. Plot 1: SHAP Beeswarm Summary Plot
    fig_summary = plt.figure(figsize=(10, 7), dpi=300)
    shap.summary_plot(
        shap_pos,
        features=X_arr,
        feature_names=display_names,
        max_display=max_display,
        show=False,
    )
    plt.title(
        f"SHAP Summary Plot — {model_name} (Impact on Default Risk)",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )
    plt.xlabel("SHAP Value (Impact on Default Probability)", fontsize=10)
    plt.tight_layout()
    summary_img_path = os.path.join(ASSETS_DIR, "shap_summary.png")
    fig_summary.savefig(summary_img_path, dpi=300, bbox_inches="tight")
    plt.close(fig_summary)

    # 3. Plot 2: SHAP Global Feature Importance Bar Chart
    fig_bar = plt.figure(figsize=(10, 6.5), dpi=300)
    shap.summary_plot(
        shap_pos,
        features=X_arr,
        feature_names=display_names,
        plot_type="bar",
        max_display=max_display,
        color="#2E86AB",
        show=False,
    )
    plt.title(
        f"Global SHAP Feature Importance — {model_name}",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )
    plt.xlabel("Mean |SHAP Value| (Average Impact on Default Probability)", fontsize=10)
    plt.tight_layout()
    bar_img_path = os.path.join(ASSETS_DIR, "shap_bar.png")
    fig_bar.savefig(bar_img_path, dpi=300, bbox_inches="tight")
    plt.close(fig_bar)

    # 4. Plot 3: Local SHAP Waterfall Plot for a Representative High-Risk Applicant
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_arr)[:, 1]
    else:
        probs = base_value + np.sum(shap_pos, axis=1)

    default_indices = np.where(y_arr == 1)[0]
    if default_indices.size > 0:
        sample_idx = int(default_indices[np.argmax(probs[default_indices])])
    else:
        sample_idx = int(np.argmax(probs))

    local_exp = shap.Explanation(
        values=shap_pos[sample_idx],
        base_values=base_value,
        data=np.round(X_arr[sample_idx], 2),
        feature_names=display_names,
    )

    fig_wf = plt.figure(figsize=(10, 6.5), dpi=300)
    shap.plots.waterfall(local_exp, max_display=12, show=False)
    plt.title(
        f"Local SHAP Waterfall — High-Risk Test Applicant #{sample_idx} "
        f"(Predicted Default Prob: {probs[sample_idx]:.1%})",
        fontsize=11,
        fontweight="bold",
        pad=14,
    )
    plt.tight_layout()
    wf_img_path = os.path.join(ASSETS_DIR, "shap_waterfall.png")
    fig_wf.savefig(wf_img_path, dpi=300, bbox_inches="tight")
    plt.close(fig_wf)

    # 5. Structured JSON Summary Report
    sample_row = shap_pos[sample_idx]
    pos_order = np.argsort(sample_row)[::-1]
    neg_order = np.argsort(sample_row)

    top_pos_drivers = [
        {
            "feature": feature_names[i],
            "display_name": display_names[i],
            "shap_value": round(float(sample_row[i]), 5),
        }
        for i in pos_order[:5]
        if sample_row[i] > 0
    ]
    top_neg_drivers = [
        {
            "feature": feature_names[i],
            "display_name": display_names[i],
            "shap_value": round(float(sample_row[i]), 5),
        }
        for i in neg_order[:5]
        if sample_row[i] < 0
    ]

    report = {
        "model": model_name,
        "explainer": "SHAP TreeExplainer",
        "shap_version": shap.__version__,
        "target_class": "Default (1)",
        "num_test_samples": int(X_arr.shape[0]),
        "num_features": int(X_arr.shape[1]),
        "base_value": round(base_value, 5),
        "top_features": top_features,
        "sample_local_explanation": {
            "test_index": sample_idx,
            "true_label": int(y_arr[sample_idx]),
            "predicted_probability": round(float(probs[sample_idx]), 4),
            "base_value": round(base_value, 5),
            "top_risk_increasing_drivers": top_pos_drivers,
            "top_risk_reducing_drivers": top_neg_drivers,
        },
        "artifacts": {
            "summary_plot": os.path.basename(summary_img_path),
            "bar_plot": os.path.basename(bar_img_path),
            "waterfall_plot": os.path.basename(wf_img_path),
        },
    }

    report_path = os.path.join(REPORTS_DIR, "shap_summary.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print(f"[SHAP] Saved plots to {ASSETS_DIR}/ (shap_summary.png, shap_bar.png, shap_waterfall.png)")
    print(f"[SHAP] Saved summary report to {report_path}")
    print(f"[SHAP] Top 3 drivers: {[f['display_name'] for f in top_features[:3]]}")
    return report


def create_single_shap_figure(explanation: dict[str, Any], top_k: int = 8):
    """Build a compact horizontal bar chart visualizing one applicant's SHAP contributions."""
    contribs = explanation["contributions"][:top_k][::-1]
    labels = [c["display_name"] for c in contribs]
    values = [c["shap_value"] for c in contribs]
    bar_colors = ["#dc2626" if v > 0 else "#16a34a" for v in values]

    fig, ax = plt.subplots(figsize=(7.5, max(3.6, 0.45 * len(contribs) + 1.0)), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    y_pos = np.arange(len(labels))
    ax.barh(y_pos, values, color=bar_colors, edgecolor="none", height=0.62, alpha=0.92)
    ax.axvline(0.0, color="#334155", linewidth=1.0, linestyle="--")

    max_abs = max((abs(v) for v in values), default=0.05)
    pad = max_abs * 0.28
    ax.set_xlim(-(max_abs + pad), max_abs + pad)

    for idx, val in enumerate(values):
        offset = max_abs * 0.03
        ha = "left" if val >= 0 else "right"
        x_pos = val + offset if val >= 0 else val - offset
        ax.text(
            x_pos,
            idx,
            f"{val:+.3f}",
            va="center",
            ha=ha,
            fontsize=8,
            fontweight="bold",
            color="#991b1b" if val > 0 else "#166534",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5, color="#0f172a")
    ax.set_xlabel("SHAP Contribution to Default Probability (Red = Higher Risk, Green = Lower Risk)", fontsize=8.5, color="#475569")
    ax.set_title(
        f"Base Risk: {explanation['base_value']:.1%}  →  RF Predicted Risk: {explanation['predicted_probability']:.1%}",
        fontsize=9.5,
        fontweight="bold",
        color="#0f172a",
        pad=10,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.grid(axis="x", linestyle=":", alpha=0.5, color="#cbd5e1")
    ax.set_axisbelow(True)
    plt.tight_layout()
    return fig
