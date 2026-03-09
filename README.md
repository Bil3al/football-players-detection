# Football Analysis - YOLOv8 Player Detection

## Overview

This project builds a **football player detection system** using YOLOv8. It covers the full pipeline: dataset acquisition, fine-tuning a custom YOLO model, and running inference on real match footage.

---

## Project Structure

```
football_analysis/
├── input_videos/
│   └── 08fd33_4.mp4              # Input football match video
├── models/
│   ├── best.pt                   # Best model weights (saved after training)
│   └── last.pt                   # Last checkpoint weights
├── training/
│   ├── football_training_yolow.ipynb   # Training notebook
│   └── football-players-detection-1/
│       ├── data.yaml             # Dataset config (classes, paths)
│       ├── README.roboflow.txt   # Dataset info from Roboflow
│       └── football-players-detection-1/
│           ├── train/images/     # 298 training images
│           ├── valid/images/     # 49 validation images
│           └── test/images/      # 25 test images
├── yolo_inference.py             # Inference script
└── yolov8x.pt                    # Pretrained YOLOv8x base model
```

---

## Dataset

- **Source:** Roboflow — `football-players-detection` v1
- **Total images:** 372
- **Split:**
  - Train: 298 images
  - Validation: 49 images
  - Test: 25 images
- **Format:** YOLOv5 PyTorch (compatible with YOLOv8)
- **Preprocessing:** Auto-orientation + resize to 640×640 (stretch)
- **License:** CC BY 4.0

### Classes (4 total)

| ID | Class      |
|----|------------|
| 0  | ball       |
| 1  | goalkeeper |
| 2  | player     |
| 3  | referee    |

---

## Step 1 — Download the Dataset

In `training/football_training_yolow.ipynb`, the dataset is pulled from Roboflow using its Python SDK:

```python
from roboflow import Roboflow

rf = Roboflow(api_key="<YOUR_API_KEY>")
project = rf.workspace("bilals-workspace-wmd5n").project("football-players-detection-3zvbc-zzhee")
version = project.version(1)
dataset = version.download("yolov5")
```

After download, the `train`, `valid`, and `test` folders are moved into a nested directory to match the paths declared in `data.yaml`.

---

## Step 2 — Fine-tune YOLOv8 on the Dataset

The base model used is **YOLOv8x** (`yolov8x.pt`) — the largest and most accurate variant in the YOLOv8 family. It is fine-tuned on the football dataset using Ultralytics:

```python
from ultralytics import YOLO

model = YOLO('yolov8x.pt')   # Load pretrained base model
model.train(
    data='training/football-players-detection-1/data.yaml',
    epochs=100,
    imgsz=640
)
```

After training:
- `models/best.pt` — weights from the epoch with the best validation performance
- `models/last.pt` — weights from the final epoch

---

## Step 3 — Run Inference on a Match Video

`yolo_inference.py` loads the fine-tuned model and runs it on the input video:

```python
from ultralytics import YOLO

model = YOLO('models/best.pt')

results = model.predict('input_videos/08fd33_4.mp4', save=True)

print(results[0])
for box in results[0].boxes:
    print(box)
```

- `save=True` writes the annotated output video to the `runs/` directory automatically created by Ultralytics.
- Each `box` contains the bounding box coordinates, confidence score, and predicted class.

---

## Requirements

```bash
pip install ultralytics roboflow
```

| Package       | Purpose                          |
|---------------|----------------------------------|
| `ultralytics` | YOLOv8 training and inference    |
| `roboflow`    | Dataset download from Roboflow   |

---

## How to Run

### 1. Install dependencies
```bash
pip install ultralytics roboflow
```

### 2. (Optional) Re-train the model
Open and run `training/football_training_yolow.ipynb` in Jupyter.

### 3. Run inference
```bash
python yolo_inference.py
```

The annotated output video will be saved under `runs/detect/predict/`.

---

## Results

The model detects 4 object classes in real match footage:
- **Players** from both teams
- **Goalkeeper**
- **Referee**
- **Ball**

Detected bounding boxes are drawn on each frame with class labels and confidence scores.

---

## Notes

- The base model `yolov8x.pt` (~137 MB) is the pretrained backbone and is only needed for training, not inference.
- For inference only, `models/best.pt` (~6 MB) is sufficient.
- The dataset images are frame extracts from the same match video (`08fd33_4.mp4`), which makes the model highly adapted to this footage style.
