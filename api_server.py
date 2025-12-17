#!/usr/bin/env python3
"""ANPR HTTP API server.

This server exposes endpoints to run the existing ANPR pipeline on uploaded video files
and returns the structured JSON detections. It does NOT modify the core pipeline; it
imports and uses plate_detector as-is.

Endpoints:
- GET /health: simple health check
- POST /anpr: multipart/form-data with a 'video' file and optional params

Run:
  uvicorn api_server:app --host 0.0.0.0 --port 8000

"""
from __future__ import annotations

import io
import json
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import uvicorn
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# Lazy import to ensure we use the local project module
import importlib

app = FastAPI(title="ANPR API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Globals initialized at startup
_plate_detector = None
_model = None
_vehicle_detector = None
_plate_reader = None
_device = None

# Default locations
BASE_RUNS = Path("runs/api")
UPLOADS_DIR = BASE_RUNS / "uploads"
OUTPUTS_DIR = BASE_RUNS / "outputs"
WEB_DIR = Path("web")


@app.on_event("startup")
def startup_load_models() -> None:
    global _plate_detector, _model, _vehicle_detector, _plate_reader, _device
    try:
        _plate_detector = importlib.import_module("plate_detector")
    except ModuleNotFoundError as exc:
        raise RuntimeError(f"plate_detector not found: {exc}") from exc

    # Choose device from plate_detector defaults
    try:
        import torch  # noqa: WPS433
        _device = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        _device = "cpu"

    # Load models once for performance
    _model = _plate_detector.load_model(_device, conf_thres=0.25)
    _vehicle_detector = _plate_detector.load_vehicle_detector(_device)
    _plate_reader = _plate_detector.load_plate_reader(_device)

    # Ensure dirs
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/anpr")
def run_anpr(
    video: UploadFile = File(..., description="Video file (mp4/avi/mov)"),
    save_video: bool = Form(False),
    save_crops: bool = Form(False),
    conf_thres: float = Form(0.25),
    ocr_conf: float = Form(0.6),
) -> JSONResponse:
    if _plate_detector is None or _model is None:
        raise HTTPException(status_code=503, detail="Models are not initialized")

    # Basic validation
    content_type = (video.content_type or "").lower()
    if not any(x in content_type for x in ("video/", "mp4", "avi", "quicktime", "x-matroska")):
        # We still accept the file; many clients set octet-stream.
        pass

    # Persist upload
    req_id = f"req-{int(time.time())}-{uuid.uuid4().hex[:8]}"
    upload_path = UPLOADS_DIR / f"{req_id}_{video.filename or 'input.mp4'}"
    try:
        with upload_path.open("wb") as f:
            shutil.copyfileobj(video.file, f)
    finally:
        try:
            video.file.close()
        except Exception:
            pass

    # Prepare output paths
    out_dir = OUTPUTS_DIR / req_id
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "detections.json"

    # Run pipeline
    try:
        _plate_detector.process_video(
            _model,
            upload_path,
            out_dir,
            save_video=save_video,
            save_crops=save_crops,
            conf_thres=conf_thres,
            vehicle_detector=_vehicle_detector,
            plate_reader=_plate_reader,
            ocr_conf=ocr_conf,
            json_file=json_path,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Processing failed: {exc}") from exc

    # Load and return JSON
    if not json_path.exists():
        raise HTTPException(status_code=500, detail="detections.json not produced")

    try:
        with json_path.open() as fp:
            data = json.load(fp)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read JSON: {exc}") from exc

    return JSONResponse(content=data)


# Serve frontend
if WEB_DIR.exists():
    # Mount static assets (CSS/JS/images)
    app.mount("/assets", StaticFiles(directory=str(WEB_DIR)), name="assets")


@app.get("/")
def index() -> FileResponse:
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        # Fallback message if the web directory is missing
        raise HTTPException(status_code=404, detail="Frontend not found. Ensure web/index.html exists.")
    return FileResponse(str(index_path))


if __name__ == "__main__":
    uvicorn.run("api_server:app", host="0.0.0.0", port=8000, reload=False)
