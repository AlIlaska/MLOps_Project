import pickle
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field

app = FastAPI()


class Listing(BaseModel):
    accommodates: float
    bathrooms: float
    bedrooms: float
    beds: float
    minimum_nights: float
    month: int = Field(ge=1, le=12)
    distance_to_center_m: float = Field(ge=0)
    distance_to_station_m: float = Field(ge=0)
    distance_to_landmark_m: float = Field(ge=0)
    landmarks_1km: int = Field(ge=0)
    neighbourhood_cleansed: str
    room_type: str
    property_type: str
    stations_name: str
    stations_line: list[str]
    landmark_name: str
    landmark_type: list[str]


class PredictionRequest(BaseModel):
    records: list[Listing] = Field(min_length=1)


@lru_cache(maxsize=1)
def get_pipeline():
    with Path(__file__).with_name("model.pkl").open("rb") as file:
        return pickle.load(file)


@app.post("/predict")
def predict(payload: PredictionRequest, pipeline=Depends(get_pipeline)) -> dict[str, list[float]]:
    features = pd.DataFrame([row.model_dump() for row in payload.records])
    return {"predictions": pipeline.predict(features).tolist()}
