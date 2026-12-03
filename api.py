"""FastAPI service.   uvicorn api:app --reload      docs: http://localhost:8000/docs"""
from contextlib import asynccontextmanager
from typing import List, Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import service
from data_gen import SHIFT_START

state = {}


@asynccontextmanager
async def lifespan(app):
    state["engine"] = service.Engine()
    yield


app = FastAPI(title="ML Delivery Scheduler", version="1.0", lifespan=lifespan,
              description="Predict-then-optimize courier scheduling: LightGBM ETA + "
                          "delay-risk model + OR-Tools VRP with time windows.")


class ParcelIn(BaseModel):
    id: str
    x: float = Field(description="km east")
    y: float = Field(description="km north")
    weight: float = Field(1.0, gt=0)
    deadline: float = Field(description="minutes since midnight")


class CourierIn(BaseModel):
    id: str
    x: float
    y: float
    skill: float = Field(1.0, gt=0.3, lt=3)
    available_from: Optional[float] = Field(None, description="minutes since midnight; default shift start")


class ScheduleRequest(BaseModel):
    parcels: List[ParcelIn]
    couriers: List[CourierIn]
    rain: bool = False
    method: Literal["greedy_naive", "greedy_ml", "vrp"] = "vrp"
    time_limit: int = Field(8, ge=1, le=60, description="optimizer seconds")
    simulate: bool = Field(True, description="also execute the plan in the simulated true world")


class Stop(BaseModel):
    parcel_id: str
    seq: int
    x: float
    y: float
    planned_arrival: float
    deadline: float
    slack: float
    service_min: float
    risk: Optional[float] = None


class RoutePlan(BaseModel):
    courier_id: str
    n_stops: int
    stops: List[Stop]


class ScheduleResponse(BaseModel):
    summary: dict
    true_world: Optional[dict] = None
    routes: List[RoutePlan]


@app.get("/health")
def health():
    eng = state["engine"]
    return {"status": "ok", "methods": eng.methods, "risk_model_loaded": eng.risk is not None}


@app.get("/demo-scenario")
def demo(seed: int = 0, n_parcels: int = 180, n_couriers: int = 8):
    n_parcels = max(1, min(int(n_parcels), 400))
    return service.demo_scenario(seed, n_parcels, max(1, min(n_couriers, 30)))


@app.post("/schedule", response_model=ScheduleResponse)
def schedule(req: ScheduleRequest):
    if not req.parcels or not req.couriers:
        raise HTTPException(422, "need at least one parcel and one courier")
    if len({p.id for p in req.parcels}) != len(req.parcels) or \
       len({c.id for c in req.couriers}) != len(req.couriers):
        raise HTTPException(422, "parcel ids and courier ids must be unique")
    parcels = [{"id": p.id, "loc": (p.x, p.y), "weight": p.weight, "deadline": p.deadline}
               for p in req.parcels]
    couriers = [{"id": c.id, "start": (c.x, c.y), "skill": c.skill,
                 "t0": c.available_from if c.available_from is not None else SHIFT_START}
                for c in req.couriers]
    try:
        return state["engine"].schedule(parcels, couriers, req.rain, req.method,
                                        req.time_limit, req.simulate)
    except ValueError as e:
        raise HTTPException(400, str(e))
