import pandas as pd
from training_and_features import prepare_data


def test_read_and_prepare_csv(tables, tmp_path):
    listings, stations, tourism = tables
    listings = pd.concat([listings, listings.iloc[[0]]], ignore_index=True)
    for name, frame in zip(["listings", "stations", "tourism"], [listings, stations, tourism]):
        frame.to_csv(tmp_path / f"{name}.csv", index=False)

    train, y_train, val, y_val, test, y_test = prepare_data(
        pd.read_csv(tmp_path / "listings.csv"),
        pd.read_csv(tmp_path / "stations.csv"),
        pd.read_csv(tmp_path / "tourism.csv"))
    
    for X, y, month, size in [(train, y_train, 3, 6), (val, y_val, 6, 2), (test, y_test, 9, 2)]:
        assert len(X) == len(y) == size
        assert X.index.equals(y.index)
        assert X["month"].eq(month).all()
        assert "price" not in X

    assert train.iloc[0]["bedrooms"] == 1
    assert train.iloc[0]["property_type"] == "Entire home"
    assert y_test.tolist() == [110, 250]


def test_geographic_features(splits):
    X_test = splits[4]
    assert X_test["landmarks_1km"].tolist() == [2, 0]
    assert X_test["stations_name"].tolist() == ["A", "B"]
    assert X_test.iloc[0]["stations_line"] == ["Red", "Blue Line"]
    assert X_test.iloc[0]["landmark_type"] == ["museum", "artwork"]
    assert X_test.iloc[0]["distance_to_landmark_m"] == 0
    assert X_test.iloc[1]["distance_to_landmark_m"] > 1000
