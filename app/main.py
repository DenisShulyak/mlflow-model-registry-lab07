import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from mlflow import MlflowClient
from pydantic import BaseModel, Field

MODEL_NAME = "titanic-fare"


class Passenger(BaseModel):
    Pclass: Literal[1, 2, 3]
    Sex: Literal["female", "male"]
    Age: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    SibSp: int = Field(ge=0)
    Parch: int = Field(ge=0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.getenv("MODEL_SOURCE") == "local":
        with Path("model.pkl").open("rb") as stream:
            app.state.model = pickle.load(stream)
        app.state.version = "v3.0"
    else:
        version = MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion").version
        # Resolve the alias once so the response version matches the loaded artifact.
        app.state.model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{version}")
        app.state.version = version
    yield


app = FastAPI(title="Inference API", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", include_in_schema=False)
@app.post("/infer")
def infer(passenger: Passenger):
    frame = pd.DataFrame([passenger.model_dump()]).astype({"Age": "float64"})
    fare = float(app.state.model.predict(frame)[0])
    return {"model_version": app.state.version, "variant": "titanic-fare", "fare_estimate": round(fare, 2)}
