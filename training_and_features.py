import numpy as np
import pandas as pd
import pickle

from pyproj import Transformer
from scipy.spatial import cKDTree
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBRegressor
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score

def project(longitude, latitude):
    projection = Transformer.from_crs(4326, 32630, always_xy=True)
    x, y = projection.transform(np.asarray(longitude, float).tolist(),
                                np.asarray(latitude, float).tolist(), errcheck=True)
    points = np.column_stack([x, y])
    return points


def split_month(df, number):
    part = df.loc[df['month'] == number].dropna(subset=["price"])
    return part.drop(columns=["price"]), part["price"]

def to_records(X):
    return X.to_dict("records")

class TopStations(TransformerMixin, BaseEstimator):
    """Запоминаем частые станции при fit и используем тот же список при predict."""
    
    def __init__(self, k=10):
        self.k = k

    def fit(self, X, y=None):
        self.top_stations_ = X["stations_name"].value_counts().head(self.k).index
        return self

    def transform(self, X):
        check_is_fitted(self, "top_stations_")
        names = X["stations_name"]
        return X.assign(stations_name=names.where(names.isin(self.top_stations_), "Other"))

def prepare_data(df, stations, tourism):
    
    df = df.copy()
    df = df.drop_duplicates(keep='first')
    df['snapshot_date'] = pd.to_datetime(df['snapshot_date'])
    df['month'] = df['snapshot_date'].apply(lambda x: x.month)
    df['minimum_nights'] = df['minimum_nights'].fillna(1)
    df['bedrooms'] = df['bedrooms'].fillna(df['beds']).fillna(1)
    df['beds'] = df['beds'].fillna(df['bedrooms']).fillna(1)
    df['accommodates'] = df['accommodates'].fillna(0)
    df['bathrooms'] = df['bathrooms'].fillna(0)
    
    lower = df['price'].quantile(0.001)
    upper = df['price'].quantile(0.99)
    df['price'] = df['price'].clip(lower=lower, upper=upper)

    property_type_dict = {'Private room in bed and breakfast': 'Room in bed and breakfast',
                      'Private room in townhouse': 'Room in townhouse',
                      'Private room in serviced apartment': 'Room in serviced apartment',
                      'Entire vacation home': 'Entire home'}
    
    df['property_type'] = df['property_type'].replace(property_type_dict)

    homes = project(df.longitude, df.latitude)
    metro = project(stations.stations_longitude, stations.stations_latitude)
    sights = project(tourism.landmark_longitude, tourism.landmark_latitude)
    center = project([-0.143139], [51.500687])
    tree = cKDTree(sights)

    distance_stations, idx_stations = cKDTree(metro).query(homes)
    nearest_stations = stations.iloc[idx_stations]
    df["distance_to_center_m"] = np.linalg.norm(homes - center, axis=1)
    df["distance_to_station_m"] = distance_stations.round(0)
    df["stations_name"] = nearest_stations["stations_name"].to_numpy()
    df["stations_line"] = nearest_stations["stations_line"].to_numpy()
    df['stations_line'] = df['stations_line'].apply(lambda x: x.split(';'))
    df["stations_line"] = df["stations_line"].fillna("Unknown").astype(str)

    distance_landmark, idx_landmark = tree.query(homes)
    nearest_landmark = tourism.iloc[idx_landmark]
    df["distance_to_landmark_m"] = distance_landmark.round(0)
    df["landmarks_1km"] = tree.query_ball_point(homes, 1000, return_length=True)
    df["landmark_name"] = nearest_landmark["landmark_name"].to_numpy()
    df["landmark_type"] = nearest_landmark["landmark_type"].to_numpy()
    df['landmark_type'] = df['landmark_type'].apply(lambda x: x.split(';'))

    df = df.drop(["listing_id", 'snapshot_date', 'latitude', 'longitude'], axis=1)
        
    # Разделяем ДО любой обработки
    X_train, y_train = split_month(df, 3)
    X_val, y_val = split_month(df, 6)
    X_test, y_test = split_month(df, 9)
    print(f"Размеры: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")


    return X_train, y_train, X_val, y_val, X_test, y_test

def make_preprocessor(X):

    numeric = ["accommodates", "bathrooms", "bedrooms", "beds", "minimum_nights",
               "month", "distance_to_center_m", "distance_to_station_m",
               "distance_to_landmark_m", "landmarks_1km"]
    
    categories = ["neighbourhood_cleansed", "room_type", "stations_name",
                 "landmark_name"]
    
    categorical = Pipeline([
        ("fill", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    
    columns = ColumnTransformer([
        ("numbers", 'passthrough', numeric),
        ("categories", categorical, categories),
        ("property_tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True), "property_type"),
        ("landmark_types", CountVectorizer(analyzer=iter, binary=True), "landmark_type"),
        ("lines", CountVectorizer(analyzer=iter, binary=True), "stations_line")],
        remainder="drop", sparse_threshold=0)
    
    return Pipeline([("stations", TopStations(k=10)),
                     ("columns", columns)])

def make_pipeline(X, **params):
    defaults = dict(n_estimators=400, learning_rate=0.05, max_depth=4,
                    random_state=42, tree_method="hist", n_jobs=1)
    defaults.update(params)
    
    return Pipeline([
        ("prep", make_preprocessor(X)),
        ("XGB", XGBRegressor(**defaults))])

def evaluate(y, pred):
    return {"MAE": mean_absolute_error(y, pred),
            "RMSE": root_mean_squared_error(y, pred),
            "R2": r2_score(y, pred)}

