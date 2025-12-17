import os
import joblib
import pandas as pd
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MASTER_PATH = os.path.join(BASE_DIR, "data", "master_models.pkl")

app = FastAPI(title="Hariss Intl Sales Forecast API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "app", "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "app", "templates"))

# Load forecast data
forecast_files = {
    "weekly": os.path.join(BASE_DIR, "data", "weekly_forecast.csv"),
    "monthly": os.path.join(BASE_DIR, "data", "monthly_forecast.csv"),
}
forecast_data = {}
for freq, path in forecast_files.items():
    if os.path.exists(path):
        df = pd.read_csv(path)
        df["ds"] = pd.to_datetime(df["ds"])
        forecast_data[freq] = df
    else:
        forecast_data[freq] = pd.DataFrame()

# -------- Models --------
class PredictRequest(BaseModel):
    start_date: str
    end_date: str
    type: Optional[str] = "weekly"
    item_name: Optional[str] = "all"

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("forecast.html", {"request": request})

@app.get("/visualize", response_class=HTMLResponse)
async def visualize_page(request: Request):
    return templates.TemplateResponse("visualize.html", {"request": request})

@app.get("/items")
async def list_items():
    items = set()
    for df in forecast_data.values():
        if not df.empty:
            items.update(df["item_name"].unique())
    return sorted(list(items))

@app.post("/predict/")
async def predict(req: PredictRequest):
    if not req.start_date or not req.end_date:
        raise HTTPException(status_code=400, detail="start_date and end_date required")

    freq = req.type.lower()
    if freq not in forecast_data or forecast_data[freq].empty:
        raise HTTPException(status_code=404, detail=f"No {freq} forecast data available.")

    df = forecast_data[freq]
    start = pd.to_datetime(req.start_date)
    end = pd.to_datetime(req.end_date)
    df = df[(df["ds"] >= start) & (df["ds"] <= end)]

    # ✅ if "all", don't filter items
    if req.item_name and req.item_name.lower() != "all":
        match = next((k for k in df["item_name"].unique() if k.lower() == req.item_name.lower()), None)
        if not match:
            raise HTTPException(status_code=404, detail=f"No entry found for item '{req.item_name}'.")
        df = df[df["item_name"] == match]

    if df.empty:
        return JSONResponse({"data": []})

    results = [
        {"date": str(r.ds.date()), "item_name": r.item_name, "yhat": float(r.yhat)}
        for _, r in df.iterrows()
    ]

    return JSONResponse({"forecast_type": req.type, "data": results})
