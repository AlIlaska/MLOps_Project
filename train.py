import pandas as pd
import numpy as np
import pickle
import geopandas as gpd
from shapely.geometry import Point
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV
from xgboost import XGBRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.feature_extraction import DictVectorizer


df = pd.read_csv('data/listings.csv')
stations_df = pd.read_csv('data/stations.csv')
tourism_df = pd.read_csv('data/tourism.csv')

print('Размер датасета из AirBnB:', df.shape)
print('Размер датасета со станциями метро:', stations_df.shape)
print('Размер датасета с достопримечательностями:', tourism_df.shape)


gdf = gpd.GeoDataFrame(
    df, 
    geometry=gpd.points_from_xy(df.longitude, df.latitude),
    crs="EPSG:4326")

utm_crs = gdf.estimate_utm_crs()
gdf = gdf.to_crs(utm_crs)

# Это для расчёта расстояния между stay и станциями метро в метрах
stations_gdf = gpd.GeoDataFrame(
    stations_df, 
    geometry=gpd.points_from_xy(stations_df.stations_longitude, stations_df.stations_latitude),
    crs="EPSG:4326").to_crs(utm_crs)

# Это для расчёта между stay и достопримечательностями в метрах
tourism_gdf = gpd.GeoDataFrame(
    tourism_df, 
    geometry=gpd.points_from_xy(tourism_df.landmark_longitude, tourism_df.landmark_latitude),
    crs="EPSG:4326").to_crs(utm_crs)

# Это для расчёта между stay и центром города в метрах
center_point = Point(-0.143139, 51.500687) # Центр Лондона (Взяла координаты Букенгемского Дворца)
center_point_proj = gpd.GeoSeries([center_point], crs="EPSG:4326").to_crs(utm_crs).iloc[0]
gdf['distance_to_center_m'] = gdf.geometry.distance(center_point_proj)


gdf = gdf.sjoin_nearest(stations_gdf, how="left", distance_col="distance_to_station_m")
gdf = gdf.drop('index_right', axis=1)
gdf = gdf.sjoin_nearest(tourism_gdf, how="left", distance_col="distance_to_landmark_m")

gdf['buffer_1km'] = gdf.geometry.buffer(1000)
buffers_gdf = gdf[['buffer_1km']].copy()
buffers_gdf = buffers_gdf.set_geometry('buffer_1km')
buffers_gdf['stay_id'] = gdf.index
joined = gpd.sjoin(tourism_gdf, buffers_gdf, how='inner', predicate='within')

landmark_counts = (joined.groupby('stay_id').size().rename('landmarks_1km'))
gdf['landmarks_1km'] = (gdf.index.map(landmark_counts).fillna(0).astype(int))



result_df = gdf.drop(['latitude', 'longitude', 'geometry', 'stations_latitude', 'stations_longitude', 'index_right', 'landmark_name', 'landmark_latitude',
       'landmark_longitude', 'buffer_1km'], axis=1)

result_df['snapshot_date'] = pd.to_datetime(result_df['snapshot_date'])
result_df['month'] = result_df['snapshot_date'].apply(lambda x: x.month)

top_stations = result_df['stations_name'].value_counts().head(10).index
result_df['stations_name'] = result_df['stations_name'].where(result_df['stations_name'].isin(top_stations), 'Other')

result_df = result_df.drop_duplicates(keep='first')

listing_id_df = result_df['listing_id']
result_df = result_df.drop(['listing_id', 'snapshot_date'], axis=1)


cat_cols = result_df.select_dtypes(include='object').columns.tolist()
cat_cols.remove('stations_line')
print(len(cat_cols))

num_cols = result_df.select_dtypes(include=['int64', 'float64']).columns.tolist()
num_cols.remove('price')
print(len(num_cols))


result_df['stations_line'] = result_df['stations_line'].apply(lambda x: x.split(';'))

train = result_df[result_df['month'] == 3]
val = result_df[result_df['month'] == 6]
test = result_df[result_df['month'] == 9]
y_train = train['price']
y_val = val['price']
y_test = test['price']
X_train = train.drop('price', axis=1)
X_val = val.drop('price', axis=1)
X_test =  test.drop('price', axis=1)

def evaluate(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


results = {}


RANDOM_STATE = 42

params = {
    "XGB__n_estimators": [400, 500, 1000],
    "XGB__learning_rate": [0.001, 0.01, 0.05, 0.1],
    "XGB__max_depth": [4, 6, 10],
    "XGB__subsample": [0.8, 1.0],
    "XGB__colsample_bytree": [0.8, 1.0]
}


def to_records(X):
    return X.to_dict("records")


pipeline = Pipeline([
    ("to_records", FunctionTransformer(to_records)),
    ("encoder", DictVectorizer(sparse=False)),
    ("XGB", XGBRegressor(
        random_state=RANDOM_STATE,
        n_jobs=1,
        tree_method="hist"
    ))
])

xgb_model = GridSearchCV(
    pipeline,
    param_grid=params,
    scoring="neg_mean_absolute_error",
    n_jobs=-1,
    verbose=1)

xgb_model.fit(X_train, y_train)

pipeline = xgb_model.best_estimator_

results["XGBoost (tuned)"] = evaluate(y_test, pipeline.predict(X_test).clip(min=1, max=100000))

with open('model.pkl', 'wb') as f:
    pickle.dump(xgb_model, f)