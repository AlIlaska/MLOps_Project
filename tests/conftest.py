"""Один небольшой набор и одна модель на всю сессию pytest."""
import pandas as pd
import pytest

from training_and_features import make_pipeline, prepare_data


@pytest.fixture(scope="session")
def tables():

    listings = pd.DataFrame({
        "listing_id": range(10),
        "snapshot_date": ["2026-03-21"] * 6 + ["2026-06-19"] * 2 + ["2026-09-17"] * 2,
        "longitude": [-0.14] * 10,
        "latitude": [51.50, 51.55] * 5,
        "accommodates": [2, 4] * 5,
        "bathrooms": 1,
        "bedrooms": [None, 2] * 5,
        "beds": [1, 2] * 5,
        "minimum_nights": 1,
        "neighbourhood_cleansed": ["West", "North"] * 4 + ["New", "North"],
        "property_type": ["Entire vacation home", "Private room"] * 5,
        "room_type": ["Entire home", "Room"] * 5,
        "price": [80, 150, 85, 155, 90, 160, 95, 170, 110, 250]})
    
    stations = pd.DataFrame({
        "stations_name": ["A", "B"],
        "stations_line": ["Red;Blue Line", "Red"],
        "stations_latitude": [51.50, 51.55],
        "stations_longitude": [-0.14, -0.14]})
    
    tourism = pd.DataFrame({
        "landmark_name": ["Museum", "Gallery"],
        "landmark_type": ["museum;artwork", "gallery"],
        "landmark_latitude": [51.50, 51.504],
        "landmark_longitude": [-0.14, -0.14]})
    
    return listings, stations, tourism


@pytest.fixture(scope="session")
def splits(tables):
    return prepare_data(*tables)


@pytest.fixture(scope="session")
def pipeline(splits):
    X_train, y_train, *_ = splits
    model = make_pipeline(X_train, n_estimators=3, max_depth=2, n_jobs=1)
    return model.fit(X_train, y_train)
