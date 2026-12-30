import joblib
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier

import main
from src.train import build_smote_pipeline


class MockModel:
    def predict(self, X):
        return np.array([0, 1])


def test_main_module_imports():
    assert callable(main.main)


def test_build_smote_pipeline_wraps_sampler_and_classifier():
    pipe = build_smote_pipeline(RandomForestClassifier(n_estimators=5, random_state=42))

    assert isinstance(pipe, ImbPipeline)
    assert isinstance(pipe.named_steps["smote"], SMOTE)
    assert isinstance(pipe.named_steps["classifier"], RandomForestClassifier)


def test_saved_model_can_be_loaded(tmp_path):
    model = MockModel()

    model_path = tmp_path / "test_model.joblib"
    joblib.dump(model, model_path)

    loaded_model = joblib.load(model_path)

    predictions = loaded_model.predict(
        np.array([
            [1, 10],
            [2, 20],
        ])
    )

    assert len(predictions) == 2
    assert predictions.tolist() == [0, 1]