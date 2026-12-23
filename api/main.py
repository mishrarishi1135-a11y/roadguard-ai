import os
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google import genai

from api.schemas import AdvisoryRequest, PredictionResponse, RoadInput
from src.explain import explain_single_prediction
from src.preprocess import add_domain_features
from src.weather import get_live_weather

load_dotenv()

app = FastAPI(title="RoadGuard AI API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

MODEL_DIR = Path("models")

# Load preprocessor & trained models once at startup
prep = joblib.load(MODEL_DIR / "preprocessor.joblib")

cb_model = CatBoostRegressor()
cb_model.load_model(str(MODEL_DIR / "catboost_model.cbm"))
lgb_model = joblib.load(MODEL_DIR / "lgbm_model.pkl")
xgb_model = joblib.load(MODEL_DIR / "xgb_model.pkl")


def classify_risk(score: float) -> str:
    if score < 0.30:
        return "Low"
    if score < 0.55:
        return "Moderate"
    if score < 0.75:
        return "High"
    return "Critical"


def prepare_row(payload: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_df = pd.DataFrame([payload])
    fe_df = add_domain_features(raw_df)
    X_cb = prep.transform(fe_df)

    # LightGBM / XGBoost ke liye categorical dtype conversion
    X_tree = X_cb.copy()
    for col in prep.cat_cols:
        if col in X_tree.columns:
            X_tree[col] = X_tree[col].astype("category")
    return X_cb, X_tree


@app.get("/")
def health_check():
    return {"status": "ok", "service": "RoadGuard AI API"}


@app.get("/weather/{city}")
def live_weather(city: str):
    data = get_live_weather(city)
    if "error" in data:
        raise HTTPException(status_code=404, detail=data["error"])
    return data


@app.post("/predict", response_model=PredictionResponse)
def predict_risk(road: RoadInput):
    try:
        X_cb, X_tree = prepare_row(road.model_dump())

        p_cb = float(cb_model.predict(X_cb)[0])
        p_lgb = float(lgb_model.predict(X_tree)[0])
        p_xgb = float(xgb_model.predict(X_tree)[0])

        # Weighted Ensemble (0.45 CB + 0.35 LGBM + 0.20 XGB)
        ensemble_score = float(np.clip(0.45 * p_cb + 0.35 * p_lgb + 0.20 * p_xgb, 0.0, 1.0))
        shap_info = explain_single_prediction(cb_model, X_cb, top_k=3)

        return PredictionResponse(
            risk_score=round(ensemble_score, 4),
            risk_level=classify_risk(ensemble_score),
            model_breakdown={
                "catboost": round(p_cb, 4),
                "lightgbm": round(p_lgb, 4),
                "xgboost": round(p_xgb, 4),
            },
            base_risk=shap_info["base_risk"],
            top_factors=shap_info["top_factors"],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ai-advisory")
def ai_safety_advisory(req: AdvisoryRequest):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY missing in .env file.",
        )

    factors_text = "\n".join(
        f"- {f.feature} = {f.value} (SHAP impact: {f.impact:+.4f})"
        for f in req.top_factors
    )
    city_note = f"Location: {req.city}\n" if req.city else ""

    prompt = (
        f"You are a road safety engineer. Analyze this ML accident risk prediction:\n"
        f"{city_note}"
        f"Predicted Risk Score: {req.risk_score:.2f} / 1.00 ({req.risk_level})\n"
        f"Top SHAP Risk Drivers:\n{factors_text}\n\n"
        "Give a crisp response with:\n"
        "1. One-sentence summary of why the risk is at this level.\n"
        "2. Two practical tips for drivers.\n"
        "3. One infrastructure/policy action for local traffic authorities."
    )

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
        )
        return {"advisory": response.text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gemini API error: {e}")