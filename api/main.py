from contextlib import asynccontextmanager

import joblib
from fastapi import FastAPI, Query

from api.schemas import MachineReading
from api.storage import (
    get_latest_machine_readings,
    get_machine_readings,
    init_db,
    save_reading,
)
from src.model.predict import predict_reading
from src.model.train import MODEL_PATH


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = joblib.load(MODEL_PATH)
    init_db()
    yield


app = FastAPI(title="PredictAI", version="2.0", lifespan=lifespan)


@app.post("/predict")
def predict(reading: MachineReading):
    result = predict_reading(app.state.model, reading)
    if reading.machine_id:
        result["reading_id"] = save_reading(
            machine_id=reading.machine_id,
            reading=reading,
            probability=result["failure_probability"],
            threshold=result["alert_threshold"],
            alert=result["alert"],
        )
    return result


@app.get("/machines")
def list_machines():
    return get_latest_machine_readings()


@app.get("/machines/{machine_id}/readings")
def machine_history(machine_id: str, limit: int = Query(default=50, ge=1, le=200)):
    return get_machine_readings(machine_id, limit)


@app.get("/health")
def health():
    return {"status": "ok"}
