# Credit Risk Ensemble Learning

An end-to-end **machine learning project for credit-risk classification** using ensemble learning techniques. The project trains and compares multiple models, evaluates their performance, and provides an interactive **Streamlit web application** for credit-risk prediction.

## 🚀 Features

* End-to-end ML pipeline
* Numerical & categorical data preprocessing
* Random Forest, Bagging & AdaBoost
* Hyperparameter tuning
* Multi-metric model evaluation
* ROC-AUC & PR-AUC analysis
* Confusion matrices & feature importance
* Statistical model comparison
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

**Random Forest achieved the highest ROC-AUC (0.8058)** in the current experiment.

## 🔄 ML Workflow

```text
Dataset
   ↓
Data Loading
   ↓
Preprocessing
   ↓
Training & Tuning
   ↓
Evaluation
   ↓
Best Model Selection
   ↓
Prediction
   ↓
Streamlit UI
```

## 🛠️ Tech Stack

**Language:** Python

**ML:** Scikit-learn, Random Forest, Bagging, AdaBoost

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
│   ├── hypothesis_testing.py
│   ├── predict.py
│   ├── preprocessing.py
│   └── train.py
│
└── tests/
    ├── test_config.py
    ├── test_data_loader.py
    ├── test_evaluate.py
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

**Current test status: 26 passed ✅**

## 📊 Dataset

The current version uses the **UCI German Credit dataset** for credit-risk classification.

The project architecture is modular so the dataset can be replaced in a future version with a larger dataset and the preprocessing, training, prediction, and UI layers can be adapted accordingly.

## 🔮 Future Improvements

* Larger and more representative credit-risk dataset
* Improved model validation
* Model explainability
* Probability calibration
* Cloud deployment
* API-based serving
* Model monitoring and drift detection

## ⚠️ Disclaimer

This project is for **educational and portfolio purposes** and should not be used as a real-world banking or lending decision system.

---

**Built as an end-to-end machine learning engineering project.**
