#!/usr/bin/env python3
"""Hard-coded runner for plate_detector so you only edit this file."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import torch

# --- EDIT THESE PATHS / OPTIONS ------------------------------------------------
VIDEO_PATH = Path("input.mp4")
OUTPUT_DIR = Path("runs/selection")
SAVE_VIDEO = True
SAVE_CROPS = True
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CONF_THRES = 0.25
LOG_FILE: Optional[Path] = None  # set to Path("runs/selection/detections.txt") to customize
OCR_CONF = 0.45
# ------------------------------------------------------------------------------


def main() -> None:
    try:
        plate_detector = importlib.import_module("plate_detector")
    except ModuleNotFoundError as exc:
        sys.exit(f"Could not import plate_detector: {exc}")

    if not VIDEO_PATH.exists():
        sys.exit(f"Video file does not exist: {VIDEO_PATH}")

    model = plate_detector.load_model(DEVICE, CONF_THRES)
    vehicle_detector = plate_detector.load_vehicle_detector(DEVICE)
    plate_reader = plate_detector.load_plate_reader(DEVICE)
    json_path = LOG_FILE or OUTPUT_DIR / "detections.json"

    plate_detector.process_video(
        model,
        VIDEO_PATH,
        OUTPUT_DIR,
        save_video=SAVE_VIDEO,
        save_crops=SAVE_CROPS,
        conf_thres=CONF_THRES,
        vehicle_detector=vehicle_detector,
        plate_reader=plate_reader,
        ocr_conf=OCR_CONF,
        json_file=json_path,
    )

    with json_path.open() as fp:
        data = json.load(fp)
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
