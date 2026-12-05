import os
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Literal

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=True)

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

MODEL_NAME = os.getenv(
    "MLFLOW_MODEL_NAME",
    "purchase-intention-model",
)
MODEL_ALIAS = os.getenv("MLFLOW_MODEL_ALIAS", "champion")
MODEL_URI = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
FRONTEND_DIR = PROJECT_ROOT / "frontend"

FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]


class VisitorFeatures(BaseModel):
    """Features expected by the trained pipeline."""

    model_config = ConfigDict(extra="forbid")

    Administrative: int = Field(ge=0)
    Administrative_Duration: float = Field(ge=0)
    Informational: int = Field(ge=0)
    Informational_Duration: float = Field(ge=0)
    ProductRelated: int = Field(ge=0)
    ProductRelated_Duration: float = Field(ge=0)
    BounceRates: float = Field(ge=0, le=1)
    ExitRates: float = Field(ge=0, le=1)
    PageValues: float = Field(ge=0)
    SpecialDay: float = Field(ge=0, le=1)
    Month: Literal[
        "Jan", "Feb", "Mar", "Apr", "May", "June",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ]
    OperatingSystems: int = Field(ge=1)
    Browser: int = Field(ge=1)
    Region: int = Field(ge=1)
    TrafficType: int = Field(ge=1)
    VisitorType: Literal[
        "Returning_Visitor",
        "New_Visitor",
        "Other",
    ]
    Weekend: bool


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the registered model once when the API starts.
    app.state.model = mlflow.sklearn.load_model(MODEL_URI)
    yield
    app.state.model = None


app = FastAPI(
    title="Purchase Intention API",
    description=(
        "Predicts whether an online shopper is likely "
        "to complete a purchase."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/app/")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model-info")
def model_info():
    return {
        "model_name": MODEL_NAME,
        "model_alias": MODEL_ALIAS,
        "model_uri": MODEL_URI,
    }


@app.post("/predict")
def predict(visitor: VisitorFeatures):
    try:
        row = pd.DataFrame([visitor.model_dump()], columns=FEATURES)
        model = app.state.model

        prediction = int(model.predict(row)[0])

        result = {
            "prediction": prediction,
            "purchase_intention": (
                "achat" if prediction == 1 else "pas d'achat"
            ),
        }

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(row)[0]
            result["probability_no_purchase"] = float(probabilities[0])
            result["probability_purchase"] = float(probabilities[1])

        return result

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check the API logs.",
        ) from exc


# Small web interface, served by the API itself (same origin, no CORS needed).
# Mounted last so it never shadows the API routes.
if FRONTEND_DIR.is_dir():
    app.mount("/app", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
