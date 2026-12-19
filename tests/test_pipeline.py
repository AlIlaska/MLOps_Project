import pickle
import numpy as np
from sklearn.pipeline import Pipeline


def test_transform_and_predict(pipeline, splits):
    X_train, _, _, _, X_test, _ = splits
    prep = pipeline["prep"]
    train = prep.transform(X_train)
    test = prep.transform(X_test)
    assert test.shape == (len(X_test), train.shape[1])
    assert np.isfinite(test).all()
    columns = prep["columns"].named_transformers_
    assert "New" not in columns["categories"]["encode"].categories_[0]
    assert set(columns["lines"].vocabulary_) == {"Red", "Blue Line"}
    predictions = pipeline.predict(X_test)
    assert predictions.shape == (len(X_test),)
    assert np.isfinite(predictions).all()


def test_pickle_roundtrip(pipeline, splits, tmp_path):
    X_test = splits[4]
    expected = pipeline.predict(X_test)
    path = tmp_path / "model.pkl"
    with path.open("wb") as file:
        pickle.dump(pipeline, file)
    with path.open("rb") as file:
        restored = pickle.load(file)
    assert isinstance(restored, Pipeline)
    np.testing.assert_allclose(restored.predict(X_test), expected)
