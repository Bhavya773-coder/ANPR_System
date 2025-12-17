# ANPR System (Simple Guide)

Detect vehicle number plates in a video and get the results as detections.json. You can use a web page or the CLI.

## 1) Quick start – Web UI

1. Install deps (Python 3.9+):
   - CPU PyTorch:
     ```bash
     pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
     ```
   - Core + API:
     ```bash
     pip install opencv-python huggingface_hub ultralytics transformers pillow fastapi uvicorn python-multipart
     ```
   - Optional OCR (improves plate text extraction):
     ```bash
     pip install easyocr
     ```

2. Start the API:
   ```bash
   python3 -m uvicorn api_server:app --host 0.0.0.0 --port 8000
   ```

3. Open the UI:
   - Visit http://localhost:8000/
   - Choose a video file and click “Upload & Process”.
   - The page shows detections.json and lets you download it.

Outputs are saved under `runs/api/outputs/<req-id>/` (annotated video/crops if selected).

## 2) Command line (no web)

- Run with flags:
  ```bash
  python3 plate_detector.py --video /path/to/video.mp4 --save-video --save-crops
  ```

- Or use the simple runner:
  ```bash
  python3 run_plate_detector.py
  ```

Both will download YOLO weights on first run and write results under `runs/`.

## 3) API (programmatic)

POST a video to `/anpr` and get JSON back:

```bash
curl -X POST http://localhost:8000/anpr \
  -F "video=@/path/to/video.mp4" \
  -F "save_video=false" \
  -F "save_crops=false"
```

Response is the same detections.json shown in the UI.

## Notes
- First run may take longer (model downloads + initialization).
- GPU is supported if available (PyTorch CUDA required). On CPU it still works, just slower.
