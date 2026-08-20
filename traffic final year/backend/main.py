from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from services.ors_service import get_route


app = FastAPI(
    title="TrafficSense AI API",
    description="Backend API for traffic prediction and future-aware route recommendation",
    version="1.0.0",
)


class RouteRequest(BaseModel):
    start_longitude: float
    start_latitude: float
    end_longitude: float
    end_latitude: float


@app.get("/")
def root():
    return {
        "project": "TrafficSense AI",
        "status": "running",
        "message": "TrafficSense AI backend is working",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "TrafficSense AI Backend",
    }


@app.post("/route")
def route(request: RouteRequest):
    try:
        result = get_route(
            start_longitude=request.start_longitude,
            start_latitude=request.start_latitude,
            end_longitude=request.end_longitude,
            end_latitude=request.end_latitude,
        )

        feature = result["features"][0]

        properties = feature["properties"]
        geometry = feature["geometry"]

        summary = properties["summary"]

        return {
            "source": "OpenRouteService",
            "distance_km": round(summary["distance"] / 1000, 2),
            "duration_minutes": round(summary["duration"] / 60, 2),
            "route": geometry["coordinates"],
        }

    except Exception as error:
        raise HTTPException(
            status_code=502,
            detail=f"Routing service error: {str(error)}",
        )