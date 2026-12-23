from typing import List, Optional
from pydantic import BaseModel, Field


class RoadInput(BaseModel):
    road_type: str = Field(..., example="highway")
    num_lanes: int = Field(..., ge=1, le=10, example=2)
    curvature: float = Field(..., ge=0.0, le=1.0, example=0.35)
    speed_limit: int = Field(..., ge=10, le=150, example=60)
    lighting: str = Field(..., example="daylight")
    weather: str = Field(..., example="clear")
    road_signs_present: bool = Field(default=True)
    public_road: bool = Field(default=True)
    time_of_day: str = Field(default="afternoon", example="afternoon")
    holiday: bool = Field(default=False)
    school_season: bool = Field(default=False)
    num_reported_accidents: int = Field(default=1, ge=0, example=1)


class ShapFactor(BaseModel):
    feature: str
    value: str
    impact: float


class PredictionResponse(BaseModel):
    risk_score: float
    risk_level: str
    model_breakdown: dict
    base_risk: float
    top_factors: List[ShapFactor]


class AdvisoryRequest(BaseModel):
    risk_score: float
    risk_level: str
    top_factors: List[ShapFactor]
    city: Optional[str] = None