import time

from src.data_loader import load_raw_dataset
from src.evaluate import evaluate_models
from src.explainability import generate_shap_explanations
from src.hypothesis_testing import run_hypothesis_tests
from src.preprocessing import prepare_data
from src.train import train_and_tune_models


def main():
    start_time = time.time()

    print("=" * 70)
    print("       CREDIT RISK ENSEMBLE LEARNING PIPELINE")
    print("=" * 70)

    # Step 1: Data loading and preprocessing
    print("\n[STEP 1/5] Loading and preprocessing dataset...")
    df = load_raw_dataset()

    X_train, X_test, y_train, y_test, preprocessor, feature_names = prepare_data(df)

    # Step 2: Model training, SMOTE imbalance comparison, and tuning
    print("\n[STEP 2/5] Training and tuning ensemble models (with leak-free SMOTE evaluation)...")
    trained_models, best_params = train_and_tune_models(X_train, y_train, X_test, y_test)

    # Step 3: Model evaluation
    print("\n[STEP 3/5] Evaluating trained models on untouched held-out test set...")
    evaluate_models(
        trained_models,
        X_test,
        y_test,
        feature_names,
    )

    # Step 4: SHAP model explainability (global + local)
    print("\n[STEP 4/5] Generating SHAP explainability artifacts for Random Forest...")
    generate_shap_explanations(
        trained_models["Random Forest"],
        X_test,
        y_test,
        feature_names,
        model_name="Random Forest",
    )

    # Step 5: Statistical analysis
    print("\n[STEP 5/5] Running statistical hypothesis tests...")
    run_hypothesis_tests(
        trained_models,
        X_test,
        y_test,
    )

    elapsed = time.time() - start_time

    print("\n" + "=" * 70)
    print(f"PIPELINE COMPLETED SUCCESSFULLY IN {elapsed:.2f} SECONDS")
    print("=" * 70)


if __name__ == "__main__":
    main()
