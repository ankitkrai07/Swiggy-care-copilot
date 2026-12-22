"""FastAPI app for the Swiggy Care Copilot (Part F).

Start with:  uvicorn app:app --host 127.0.0.1 --port 8000
"""
from contextlib import asynccontextmanager
from datetime import date

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.agent import run_agent
from src.data import PROCESSED_DIR
from src.memory import Memory
from src.predict import RISK_THRESHOLD, load_model, predict_one
from src.text import classify_ticket

MODEL_VERSION = "v2"

# category values that exist in the training data; anything else is rejected
CATEGORY_COLUMNS = ["city", "city_tier", "cuisine_category", "membership_level", "payment_mode", "weather"]
_orders = pd.read_csv(PROCESSED_DIR / "orders_clean.csv")
KNOWN_VALUES = {col: set(_orders[col].unique()) for col in CATEGORY_COLUMNS}

sessions = {}  # session_id -> Memory, kept in RAM, so it is lost when the server stops


@asynccontextmanager
async def lifespan(_app):
    # load the models once at start-up so the first request is not slow
    load_model(MODEL_VERSION)
    classify_ticket("warm up")
    run_agent("How long does a refund take?", Memory())
    yield


app = FastAPI(title="Swiggy Care Copilot", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def handle_bad_request(_request, exc):
    # short error list: field and message only
    errors = []
    for err in exc.errors():
        field = ".".join(str(part) for part in err["loc"][1:]) or "body"
        errors.append({"field": field, "message": err["msg"]})
    return JSONResponse(status_code=422, content={"detail": errors})


class OrderIn(BaseModel):
    """One cleaned order (the columns of orders_clean.csv without the label)."""
    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(pattern=r"^ORD\d{6}$")
    customer_id: str = Field(min_length=1, max_length=20)
    order_date: date
    order_hour: int = Field(ge=0, le=23)
    city: str
    city_tier: str
    cuisine_category: str
    membership_level: str
    payment_mode: str
    weather: str
    items_count: int = Field(ge=1, le=50)
    order_value_inr: float = Field(gt=0, le=100000)
    delivery_distance_km: float = Field(ge=0, le=100)
    promised_eta_min: int = Field(gt=0, le=300)
    actual_delivery_min: int = Field(gt=0, le=600)
    restaurant_rating: float = Field(ge=0, le=5)
    customer_age: float = Field(ge=10, le=100)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(ge=0)
    is_high_value_order: bool


class RiskOut(BaseModel):
    order_id: str
    refund_probability: float
    risk_threshold: float
    high_risk: bool
    model_version: str


class TicketIn(BaseModel):
    text: str = Field(min_length=1, max_length=1000)

    @field_validator("text")
    @classmethod
    def not_blank(cls, value):
        if not value.strip():
            raise ValueError("text must not be blank")
        return value.strip()


class TriageOut(BaseModel):
    category: str
    confidence: float


class AskIn(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    session_id: str = Field(min_length=1, max_length=64)


class AskOut(BaseModel):
    session_id: str
    answer: str
    trace: list[dict]


@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/predict-risk", response_model=RiskOut)
def predict_risk(order: OrderIn):
    values = order.model_dump()
    for column, known in KNOWN_VALUES.items():
        if values[column] not in known:
            message = f"unknown value {values[column]!r}, expected one of {sorted(known)}"
            raise HTTPException(status_code=422, detail=[{"field": column, "message": message}])
    values["order_date"] = values["order_date"].isoformat()
    probability = float(predict_one(values, MODEL_VERSION))
    return {
        "order_id": values["order_id"],
        "refund_probability": round(probability, 4),
        "risk_threshold": RISK_THRESHOLD,
        "high_risk": probability >= RISK_THRESHOLD,
        "model_version": MODEL_VERSION,
    }


@app.post("/triage", response_model=TriageOut)
def triage(ticket: TicketIn):
    category, confidence = classify_ticket(ticket.text)
    return {"category": category, "confidence": round(float(confidence), 4)}


@app.post("/ask", response_model=AskOut)
def ask(body: AskIn):
    if body.session_id not in sessions:
        sessions[body.session_id] = Memory()
    result = run_agent(body.message, sessions[body.session_id])
    return {"session_id": body.session_id, "answer": result["answer"], "trace": result["trace"]}