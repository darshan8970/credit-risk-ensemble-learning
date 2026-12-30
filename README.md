# Credit Risk Ensemble Learning

An end-to-end **machine learning project for credit-risk classification** using ensemble learning techniques. The project trains and compares multiple models, evaluates their performance, and provides an interactive **Streamlit web application** for credit-risk prediction.

## 🚀 Features

* End-to-end ML pipeline
* Numerical & categorical data preprocessing
* Leak-free **SMOTE** class-imbalance handling (`imblearn.pipeline.Pipeline`) & ablation vs class weighting
* Random Forest, Bagging & AdaBoost
* Hyperparameter tuning with Stratified 5-Fold CV
* **SHAP** (`TreeExplainer`) global & local model explainability (beeswarm, bar, waterfall & live per-applicant UI chart)
* Multi-metric model evaluation
* ROC-AUC & PR-AUC analysis
* Confusion matrices & feature importance
* Statistical model comparison (McNemar's test & bootstrap 95% CIs)
* Saved model artifacts with Joblib
* Single & batch prediction
* Automated testing with Pytest
* Interactive Streamlit dashboard

## 🖥️ Web Application

### Credit Risk Assessment

![Credit Risk Assessment](./assets/credit-risk-assessment.png)

Enter applicant and loan information to receive predictions and risk probabilities from the trained ensemble models.

### Model Diagnostics

![Model Diagnostics](./assets/model-diagnostics.png)

View model performance through:

* ROC curves
* Precision-Recall curves
* Confusion matrices
* Feature importance
* Model comparison
* Statistical analysis

## 🤖 Models & Results

| Model             |  Accuracy |   F1-Score |    ROC-AUC |
| ----------------- | --------: | ---------: | ---------: |
| **Random Forest** | **78.0%** | **60.71%** | **0.8058** |
| AdaBoost          |     77.5% |     58.72% |     0.7930 |
| Bagging           |     75.0% |     46.81% |     0.7842 |

**Random Forest achieved the highest ROC-AUC (0.8058 ≈ 0.81)** in the current experiment.

### Class-Imbalance Handling (SMOTE Ablation)

The UCI German Credit dataset has a **70:30 class imbalance** (`560` Non-Default vs `240` Default in the training split; `140` vs `60` in the untouched held-out test split). SMOTE (`k_neighbors=5`, `+320` synthetic minority samples -> `560:560`) was applied **strictly inside each Stratified 5-Fold CV training fold** via `imblearn.pipeline.Pipeline` to prevent data leakage, and benchmarked fairly against cost-sensitive class weighting (`class_weight="balanced"`):

| Random Forest Strategy | CV ROC-AUC | Test ROC-AUC | PR-AUC | Accuracy | Recall | F1-Score |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Class-Weighted (`balanced`)** ⭐ | **0.8003** | **0.8058** | **0.6343** | **78.0%** | **56.67%** | **60.71%** |
| **SMOTE (`ImbPipeline`, k=5)** | 0.7919 | 0.7850 | 0.6233 | 75.5% | 48.33% | 54.21% |

Both strategies were evaluated strictly by CV ROC-AUC without test-set peeking; the full report is saved to `reports/smote_comparison.json`. Class weighting was selected for deployment because linear interpolation in SMOTE can introduce fractional values across one-hot encoded categorical features on a small mixed-type dataset (`n=1,000`).

### Model Explainability (SHAP)

Global and local predictions from the Random Forest model are explained with `SHAP TreeExplainer` (`src/explainability.py`, summary saved to `reports/shap_summary.json`):

* **Top Risk Drivers:** `Checking: None`, `Loan Duration (months)`, `Checking: Overdrawn (< ₹0)`, `Credit History: Excellent Record`, `Credit Amount`, `Savings: Low (< ₹5k)`
* **Global Beeswarm Plot:** `./assets/shap_summary.png`
* **Global Mean |SHAP| Bar Chart:** `./assets/shap_bar.png`
* **Local Waterfall Explanation:** `./assets/shap_waterfall.png`
* **Interactive Live Explanation:** The Streamlit app computes real-time local SHAP contributions for every applicant entered in the Assessment workspace.

![SHAP Summary Plot](./assets/shap_summary.png)

## 🔄 ML Workflow

```text
Dataset
   ↓
Data Loading
   ↓
Preprocessing (Stratified 80:20 Split)
   ↓
Training, SMOTE CV Ablation & Tuning
   ↓
Evaluation (Untouched Test Set)
   ↓
SHAP Explainability (Global & Local)
   ↓
Hypothesis Testing
   ↓
Best Model Selection & Prediction
   ↓
Streamlit UI (with Live SHAP)
```

## 🛠️ Tech Stack

**Language:** Python

**ML:** Scikit-learn, Imbalanced-learn (SMOTE), Random Forest, Bagging, AdaBoost

**Explainability:** SHAP (`TreeExplainer`)

**Data:** Pandas, NumPy

**Visualization:** Matplotlib, Seaborn

**Web:** Streamlit

**Testing:** Pytest

**Model Persistence:** Joblib

## 📁 Project Structure

```text
credit-risk-ensemble-learning/
│
├── app.py
├── main.py
├── README.md
├── requirements.txt
│
├── assets/
├── data/
├── models/
├── reports/
│
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── evaluate.py
│   ├── explainability.py
│   ├── hypothesis_testing.py
│   ├── predict.py
│   ├── preprocessing.py
│   └── train.py
│
└── tests/
    ├── test_config.py
    ├── test_data_loader.py
    ├── test_evaluate.py
    ├── test_explainability.py
    ├── test_predict.py
    ├── test_preprocessing.py
    └── test_training.py
```

## ▶️ Run Locally

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the ML pipeline

```bash
python main.py
```

### Launch the web application

```bash
streamlit run app.py
```

### Run tests

```bash
python -m pytest tests/
```

**Current test status: 33 passed ✅**

## 📊 Dataset

The current version uses the **UCI German Credit dataset** for credit-risk classification.

The project architecture is modular so the dataset can be replaced in a future version with a larger dataset and the preprocessing, training, prediction, and UI layers can be adapted accordingly.

## 🔮 Future Improvements

* Larger and more representative credit-risk dataset
* SMOTENC / CatBoost / LightGBM comparison on mixed categorical data
* Probability calibration
* Cloud deployment
* API-based serving
* Model monitoring and drift detection

## ⚠️ Disclaimer

This project is for **educational and portfolio purposes** and should not be used as a real-world banking or lending decision system.

---

**Built as an end-to-end machine learning engineering project.**
