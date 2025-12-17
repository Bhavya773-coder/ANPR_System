#!/usr/bin/env python3
"""Run the `intigration/yolov-number-plate-recognizer` YOLOv5 model on a video."""
from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import count
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

try:
    from transformers import pipeline as hf_pipeline
except ImportError:  # pragma: no cover - optional dependency
    hf_pipeline = None

try:
    import easyocr
except ImportError:  # pragma: no cover - optional dependency
    easyocr = None

try:  # torch>=2.6 defaults to weights_only=True which requires allow-listing custom classes
    from torch.serialization import add_safe_globals
except ImportError:  # pragma: no cover
    add_safe_globals = None

try:
    from yolov5.models.yolo import DetectionModel  # type: ignore
except ImportError:
    DetectionModel = None
else:
    if add_safe_globals is not None:
        add_safe_globals([DetectionModel])

BBox = Tuple[float, float, float, float]

REPO_ID = "intigration/yolov-number-plate-recognizer"
WEIGHTS_FILENAME = "best.pt"
VEHICLE_DETECTOR_MODEL = "facebook/detr-resnet-50"
VEHICLE_LABEL_MAP: Dict[str, str] = {
    "car": "car",
    "truck": "truck",
    "bus": "bus",
    "van": "van",
    "pickup": "truck",
    "motorcycle": "motorcycle",
    "motorbike": "motorcycle",
    "bike": "motorcycle",
    "bicycle": "bike",
    "train": "train",
}

VEHICLE_OUTPUT_CONF = 0.87
VEHICLE_MAX_AGE = 15
PLATE_MAX_AGE = 10
VEHICLE_HIT_CONFIRMATION = 3
PLATE_HIT_CONFIRMATION = 2
PLATE_MIN_CONF = 0.60


def compute_iou(box_a: BBox, box_b: BBox) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union_area = area_a + area_b - inter_area
    return inter_area / union_area if union_area else 0.0


def center_of(box: BBox) -> Tuple[float, float]:
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def point_in_box(point: Tuple[float, float], box: BBox) -> bool:
    x, y = point
    x1, y1, x2, y2 = box
    return x1 <= x <= x2 and y1 <= y <= y2


def assign_track(
    bbox: BBox,
    tracks: List[Dict[str, Any]],
    id_counter,
    iou_threshold: float,
    frame_idx: int,
) -> Tuple[Dict[str, Any], bool]:
    best_track = None
    best_iou = iou_threshold
    for track in tracks:
        iou = compute_iou(bbox, track["bbox"])
        if iou >= best_iou:
            best_iou = iou
            best_track = track
    if best_track is not None:
        best_track["bbox"] = bbox
        best_track["last_seen"] = frame_idx
        best_track["hits"] = best_track.get("hits", 0) + 1
        return best_track, False
    new_track = {
        "id": next(id_counter),
        "bbox": bbox,
        "last_seen": frame_idx,
        "hits": 1,
    }
    tracks.append(new_track)
    return new_track, True


def prune_tracks(tracks: List[Dict[str, Any]], frame_idx: int, max_age: int):
    tracks[:] = [
        track
        for track in tracks
        if frame_idx - track.get("last_seen", frame_idx) <= max_age
    ]


def match_vehicle_for_plate(
    bbox: BBox,
    vehicle_tracks: List[Dict[str, Any]],
    frame_idx: int,
    max_age: int = VEHICLE_MAX_AGE,
) -> Optional[Dict[str, Any]]:
    plate_center = center_of(bbox)
    best_track = None
    best_score = 0.0
    for track in vehicle_tracks:
        if frame_idx - track.get("last_seen", frame_idx) > max_age:
            continue
        if not track.get("confirmed"):
            continue
        veh_box = track["bbox"]
        score = 0.0
        if point_in_box(plate_center, veh_box):
            veh_center = center_of(veh_box)
            diag = max(
                np.hypot(veh_box[2] - veh_box[0], veh_box[3] - veh_box[1]), 1.0
            )
            dist = np.hypot(plate_center[0] - veh_center[0], plate_center[1] - veh_center[1])
            score = max(0.0, 1.0 - dist / diag)
        else:
            score = compute_iou(bbox, veh_box)
        if score > best_score:
            best_score = score
            best_track = track
    return best_track


def format_box(box: BBox) -> str:
    return f"{int(box[0])},{int(box[1])},{int(box[2])},{int(box[3])}"


def normalize_plate_text(text: str) -> str:
    return "".join(ch for ch in text.upper() if ch.isalnum())


def box_from_pipeline(pred_box: Dict[str, float]) -> BBox:
    if {"xmin", "ymin", "xmax", "ymax"} <= pred_box.keys():
        return (
            float(pred_box["xmin"]),
            float(pred_box["ymin"]),
            float(pred_box["xmax"]),
            float(pred_box["ymax"]),
        )
    # fallback to center-width-height
    x = float(pred_box.get("x", 0.0))
    y = float(pred_box.get("y", 0.0))
    w = float(pred_box.get("width", 0.0))
    h = float(pred_box.get("height", 0.0))
    return (x - w / 2, y - h / 2, x + w / 2, y + h / 2)


def preprocess_plate_crop(crop: np.ndarray) -> np.ndarray:
    if crop.size == 0:
        return crop
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    blur = cv2.bilateralFilter(enhanced, 5, 75, 75)
    sharp = cv2.addWeighted(blur, 1.5, cv2.GaussianBlur(blur, (0, 0), 3), -0.5, 0)
    thresh = cv2.adaptiveThreshold(
        sharp, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)
    rgb = cv2.cvtColor(morph, cv2.COLOR_GRAY2RGB)
    rgb = cv2.resize(rgb, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    return rgb


def expand_box(bbox: BBox, w: int, h: int, scale: float = 1.10) -> BBox:
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    bw = (x2 - x1) * scale
    bh = (y2 - y1) * scale
    nx1 = max(0.0, cx - bw / 2.0)
    ny1 = max(0.0, cy - bh / 2.0)
    nx2 = min(float(w - 1), cx + bw / 2.0)
    ny2 = min(float(h - 1), cy + bh / 2.0)
    return (nx1, ny1, nx2, ny2)


def deskew_plate_crop(crop: np.ndarray) -> np.ndarray:
    if crop.size == 0:
        return crop
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 200)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return crop
    cnt = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(cnt)
    angle = rect[-1]
    if angle < -45:
        angle = 90 + angle
    (h, w) = crop.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(crop, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--video",
        type=Path,
        required=True,
        help="Path to the input video file (e.g. MP4, AVI, MOV).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/plates"),
        help="Directory where annotated media will be written.",
    )
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Write an annotated copy of the video (MP4) into --output-dir.",
    )
    parser.add_argument(
        "--save-crops",
        action="store_true",
        help="Export cropped plate detections as PNG files into --output-dir/plates.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device to run inference on (e.g. 'cpu', 'cuda', 'cuda:0').",
    )
    parser.add_argument(
        "--conf-thres",
        type=float,
        default=0.25,
        help="Confidence threshold for YOLO detections.",
    )
    parser.add_argument(
        "--json-file",
        type=Path,
        default=None,
        help="Optional path to write detections JSON (default: <output-dir>/detections.json).",
    )
    parser.add_argument(
        "--ocr-conf",
        type=float,
        default=0.45,
        help="Minimum EasyOCR confidence to accept text (ignored if EasyOCR unavailable).",
    )
    return parser.parse_args()


def load_model(device: str, conf_thres: float):
    weights_path = hf_hub_download(repo_id=REPO_ID, filename=WEIGHTS_FILENAME)
    model = torch.hub.load(
        "ultralytics/yolov5",
        "custom",
        path=weights_path,
        source="github",
        trust_repo=True,
    )
    model.to(device)
    model.eval()
    model.conf = conf_thres
    return model


def load_vehicle_detector(device: str):
    if hf_pipeline is None:
        print("transformers not installed; skipping vehicle classification.")
        return None
    device_arg = 0 if device.startswith("cuda") and torch.cuda.is_available() else -1
    try:
        return hf_pipeline(
            "object-detection",
            model=VEHICLE_DETECTOR_MODEL,
            device=device_arg,
        )
    except Exception as exc:  # pragma: no cover - optional feature
        print(f"Failed to load vehicle detector pipeline: {exc}")
        return None


def load_plate_reader(device: str):
    if easyocr is None:
        print("easyocr not installed; skipping plate text extraction.")
        return None
    gpu = device.startswith("cuda") and torch.cuda.is_available()
    try:
        return easyocr.Reader(["en"], gpu=gpu)
    except Exception as exc:  # pragma: no cover - optional feature
        print(f"Failed to initialize EasyOCR reader: {exc}")
        return None


def read_plate_text(reader, crop, conf_threshold: float) -> Tuple[Optional[str], Optional[float]]:
    if reader is None or crop.size == 0:
        return None, None
    try:
        results = reader.readtext(crop)
    except Exception as exc:  # pragma: no cover
        print(f"EasyOCR failed: {exc}")
        return None, None
    if not results:
        return None, None
    best = max(results, key=lambda r: r[2])
    text_conf = float(best[2])
    if text_conf < conf_threshold:
        return None, text_conf
    normalized = normalize_plate_text(best[1])
    return (normalized if normalized else None), text_conf


def extract_plate_text(reader, crop_bgr: np.ndarray, conf_threshold: float) -> Tuple[Optional[str], Optional[float]]:
    if reader is None or crop_bgr.size == 0:
        return None, None
    variants: List[np.ndarray] = []
    variants.append(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
    preprocessed = preprocess_plate_crop(crop_bgr)
    if preprocessed.size != 0:
        variants.append(preprocessed)

    best_text: Optional[str] = None
    best_conf: Optional[float] = None
    for variant in variants:
        text, conf = read_plate_text(reader, variant, conf_threshold)
        if text is not None:
            if best_conf is None or (conf or 0.0) > best_conf:
                best_text, best_conf = text, conf
        elif best_text is None and conf is not None:
            if best_conf is None or conf > best_conf:
                best_conf = conf
    return best_text, best_conf


def plate_candidate_key(candidate: Dict[str, Any]) -> Tuple[int, int, float, float]:
    text = candidate.get("plate_text") or ""
    return (
        1 if text else 0,
        len(text),
        candidate.get("plate_text_confidence") or 0.0,
        candidate.get("plate_confidence") or 0.0,
    )


def create_video_writer(
    output_path: Path,
    frame_width: int,
    frame_height: int,
    fps: float,
) -> cv2.VideoWriter:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(str(output_path), fourcc, fps, (frame_width, frame_height))


def draw_box(frame, box, label, color=(0, 165, 255)):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (text_width, text_height), baseline = cv2.getTextSize(
        label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
    )
    cv2.rectangle(
        frame,
        (x1, y1 - text_height - baseline),
        (x1 + text_width, y1),
        color,
        -1,
    )
    cv2.putText(
        frame,
        label,
        (x1, y1 - baseline),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )
    return frame


def save_crop(
    frame,
    box,
    crop_dir: Path,
    frame_idx: int,
    detection_id: str,
    crop_img=None,
):
    if crop_img is None:
        x1, y1, x2, y2 = map(int, box)
        crop_img = frame[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)]
    if crop_img.size == 0:
        return
    crop_dir.mkdir(parents=True, exist_ok=True)
    crop_path = crop_dir / f"{detection_id}_frame{frame_idx:06d}.png"
    cv2.imwrite(str(crop_path), crop_img)


def process_video(
    model,
    video_path: Path,
    output_dir: Path,
    save_video: bool,
    save_crops: bool,
    conf_thres: Optional[float] = None,
    vehicle_detector=None,
    plate_reader=None,
    ocr_conf: float = 0.45,
    json_file: Optional[Path] = None,
):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video file: {video_path}")

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    video_writer: Optional[cv2.VideoWriter] = None
    annotated_path = output_dir / f"{video_path.stem}_annotated.mp4"
    if save_video:
        output_dir.mkdir(parents=True, exist_ok=True)
        video_writer = create_video_writer(annotated_path, frame_width, frame_height, fps)

    crop_dir = output_dir / "plates"
    json_path = json_file or output_dir / "detections.json"
    detections_data: Dict[str, List[Dict[str, Any]]] = {
        "vehicles": [],
        "plates": [],
        "matches": [],
    }

    plate_tracks: List[Dict[str, Any]] = []
    vehicle_tracks: List[Dict[str, Any]] = []
    plate_id_counter = count(1)
    vehicle_id_counter = count(1)
    vehicle_color = (60, 179, 113)  # medium sea green
    vehicle_best_matches: Dict[int, Dict[str, Any]] = {}
    plate_entries: Dict[int, Dict[str, Any]] = {}
    logged_vehicle_ids: Set[int] = set()
    logged_plate_ids: Set[int] = set()

    frame_idx = 0
    plate_count = 0
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if vehicle_detector is not None:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_frame = Image.fromarray(rgb_frame)
            try:
                vehicle_preds = vehicle_detector(pil_frame)
            except Exception as exc:  # pragma: no cover
                print(f"Vehicle detector failed on frame {frame_idx}: {exc}")
                vehicle_preds = []

            for pred in vehicle_preds:
                raw_label = pred.get("label", "").lower()
                vehicle_type = VEHICLE_LABEL_MAP.get(raw_label)
                if not vehicle_type:
                    continue
                score = float(pred.get("score", 0.0))
                if score < VEHICLE_OUTPUT_CONF:
                    continue
                bbox = box_from_pipeline(pred["box"])
                vehicle_track, veh_is_new = assign_track(
                    bbox,
                    vehicle_tracks,
                    vehicle_id_counter,
                    iou_threshold=0.4,
                    frame_idx=frame_idx,
                )
                vehicle_track["label"] = vehicle_type
                vehicle_track["score"] = score
                vehicle_track["confirmed"] = vehicle_track.get("hits", 0) >= VEHICLE_HIT_CONFIRMATION
                veh_id = vehicle_track["id"]
                veh_id_str = f"veh-{veh_id:04d}"
                draw_box(
                    frame,
                    bbox,
                    f"{veh_id_str} {vehicle_type} {score:.2f}",
                    color=vehicle_color,
                )
                if vehicle_track.get("confirmed") and veh_id not in logged_vehicle_ids:
                    detections_data["vehicles"].append(
                        {
                            "vehicle_id": veh_id_str,
                            "type": vehicle_type,
                            "confidence": float(score),
                            "box": format_box(bbox),
                        }
                    )
                    logged_vehicle_ids.add(veh_id)

        prune_tracks(vehicle_tracks, frame_idx, VEHICLE_MAX_AGE)
        prune_tracks(plate_tracks, frame_idx, PLATE_MAX_AGE)

        results = model(frame)
        det_array = results.xyxy[0].cpu().numpy()
        threshold = conf_thres if conf_thres is not None else getattr(model, "conf", 0.0)
        eff_thres = max(float(threshold or 0.0), float(PLATE_MIN_CONF))
        if eff_thres:
            det_array = det_array[det_array[:, 4] >= eff_thres]

        for (*box, conf, _cls) in det_array:
            bbox = tuple(float(v) for v in box)
            plate_track, plate_is_new = assign_track(
                bbox,
                plate_tracks,
                plate_id_counter,
                iou_threshold=0.5,
                frame_idx=frame_idx,
            )
            plate_track["confirmed"] = plate_track.get("hits", 0) >= PLATE_HIT_CONFIRMATION
            plate_id = plate_track["id"]
            plate_id_str = f"plate-{plate_id:04d}"
            draw_box(frame, bbox, f"{plate_id_str} {conf:.2f}")
            plate_count += 1

            eb = expand_box(bbox, frame_width, frame_height, scale=1.12)
            x1, y1, x2, y2 = map(int, eb)
            raw_crop = frame[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)].copy()
            plate_crop = deskew_plate_crop(raw_crop)
            if save_crops:
                save_crop(frame, eb, crop_dir, frame_idx, plate_id_str, crop_img=plate_crop)

            plate_text = None
            plate_text_conf = None
            if plate_reader is not None and plate_crop.size > 0:
                plate_text, plate_text_conf = extract_plate_text(
                    plate_reader, plate_crop, ocr_conf
                )

            vehicle_track = match_vehicle_for_plate(bbox, vehicle_tracks, frame_idx)
            if (
                vehicle_track is not None
                and vehicle_track.get("confirmed")
                and plate_track.get("confirmed")
            ):
                veh_id = vehicle_track["id"]
                veh_label = vehicle_track.get("label", "vehicle")
                veh_id_str = f"veh-{veh_id:04d}"
                # Only consider as a candidate if OCR text present and confidences meet thresholds
                if (plate_text is not None) and ((plate_text_conf or 0.0) >= ocr_conf) and (float(conf) >= PLATE_MIN_CONF):
                    candidate = {
                        "vehicle_id": veh_id_str,
                        "vehicle_type": veh_label,
                        "vehicle_confidence": float(vehicle_track.get("score", 0.0)),
                        "vehicle_box": format_box(vehicle_track["bbox"]),
                        "plate_id": plate_id_str,
                        "plate_confidence": float(conf),
                        "plate_box": format_box(bbox),
                        "plate_text": plate_text,
                        "plate_text_confidence": float(plate_text_conf)
                        if plate_text_conf is not None
                        else None,
                        "box": format_box(bbox),
                        "frame_index": frame_idx,
                    }
                    current_best = vehicle_best_matches.get(veh_id)
                    if current_best is None or plate_candidate_key(candidate) > plate_candidate_key(
                        current_best
                    ):
                        vehicle_best_matches[veh_id] = candidate

            if plate_track.get("confirmed") and plate_id not in logged_plate_ids:
                entry = plate_entries.get(plate_id)
                plate_info = {
                    "plate_id": plate_id_str,
                    "confidence": float(conf),
                    "text": plate_text,
                    "text_confidence": float(plate_text_conf)
                    if plate_text_conf is not None
                    else None,
                    "box": format_box(bbox),
                }
                if entry is None:
                    plate_entries[plate_id] = plate_info
                else:
                    prev_conf = entry.get("confidence", 0.0)
                    prev_text = entry.get("text")
                    prev_text_conf = entry.get("text_confidence") or 0.0
                    if plate_text:
                        if (not prev_text) or (plate_text_conf or 0.0) > prev_text_conf:
                            entry["text"] = plate_text
                            entry["text_confidence"] = float(plate_text_conf or 0.0)
                    if float(conf) > prev_conf:
                        entry["confidence"] = float(conf)
                        entry["box"] = format_box(bbox)
                logged_plate_ids.add(plate_id)

        if video_writer is not None:
            video_writer.write(frame)

        frame_idx += 1

    cap.release()
    if video_writer is not None:
        video_writer.release()

    detections_data["plates"] = [
        info for pid, info in sorted(plate_entries.items(), key=lambda kv: kv[0])
        if (info.get("text") is not None)
        and ((info.get("text_confidence") or 0.0) >= ocr_conf)
        and ((info.get("confidence") or 0.0) >= PLATE_MIN_CONF)
    ]
    detections_data["matches"] = [
        match
        for match in sorted(
            vehicle_best_matches.values(), key=lambda item: item["vehicle_id"]
        )
    ]

    elapsed = time.time() - start_time
    print(
        f"Processed {frame_idx} frames, detected {plate_count} plates in {elapsed:.1f}s."
    )
    if save_video:
        print(f"Annotated video saved to: {annotated_path}")
    if save_crops:
        print(f"Plate crops saved under: {crop_dir}")

    json_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w") as fp:
        json.dump(detections_data, fp, indent=2)
    print(f"Detections JSON saved to: {json_path}")


def main():
    args = parse_args()

    if not args.video.exists():
        sys.exit(f"Video file does not exist: {args.video}")

    model = load_model(args.device, args.conf_thres)
    vehicle_detector = load_vehicle_detector(args.device)
    plate_reader = load_plate_reader(args.device)
    process_video(
        model,
        args.video,
        args.output_dir,
        save_video=args.save_video,
        save_crops=args.save_crops,
        conf_thres=args.conf_thres,
        vehicle_detector=vehicle_detector,
        plate_reader=plate_reader,
        ocr_conf=args.ocr_conf,
        json_file=args.json_file,
    )


if __name__ == "__main__":
    main()
