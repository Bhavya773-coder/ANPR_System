# Number Plate Detection Script

This workspace contains a standalone script to run the [`intigration/yolov-number-plate-recognizer`](https://huggingface.co/intigration/yolov-number-plate-recognizer) YOLOv5 model on any video and optionally save annotated videos and cropped number-plate images.

## Requirements

Install the dependencies (Python 3.9+ recommended):

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install opencv-python huggingface_hub ultralytics transformers pillow
```

If you have a CUDA-capable GPU, install the matching CUDA build of PyTorch instead of the CPU wheel.

## Usage

### Option 1 – CLI flags

```bash
python plate_detector.py --video /path/to/video.mp4 --save-video --save-crops
```

Key flags:

- `--video`: **(required)** Path to the video to analyze.
- `--output-dir`: Directory where outputs are written (default `runs/plates`).
- `--save-video`: Save an annotated MP4 with bounding boxes.
- `--save-crops`: Save cropped PNGs of each detected number plate under `output-dir/plates`.
- `--device`: Torch device (`cuda`, `cuda:0`, `cpu`, etc.). Defaults to GPU when available.
- `--conf-thres`: Detection confidence threshold (default `0.25`).

### Option 2 – Hard-coded runner

Edit `run_plate_detector.py` and set the `VIDEO_PATH`, `OUTPUT_DIR`, `SAVE_VIDEO`, `SAVE_CROPS`, `DEVICE`, and `CONF_THRES` values near the top. Then run:

```bash
python run_plate_detector.py
```

This is handy when you want to kick off the detector without typing CLI arguments.

Both entry points download the YOLO weights (`best.pt`) from Hugging Face via `huggingface_hub`, load them through `torch.hub`'s Ultralytics YOLOv5 entry point, and process the video frame-by-frame.
