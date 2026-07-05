# Automated Quality Inspection — Computer Vision

Project 2: Automated optical inspection system that detects defective parts on a conveyor belt using OpenCV and Python.

## What this does

Given an image or live video feed of a manufactured part, the system:

1. **Converts to Grayscale** — simplifies processing
2. **Applies Gaussian Blur** — removes noise
3. **Applies Thresholding** — separates defects from background
4. **Finds Contours** — locates defect regions
5. **Draws Bounding Boxes** — highlights each defect
6. **Pass/Fail decision** — rejects parts exceeding defect tolerance

## Project layout

```
quality_inspection/
├── src/
│   ├── defect_detector.py   # Core detection engine
│   └── batch_inspect.py     # Batch processing + CSV report
├── test/
│   └── test_defect_detector.py  # Automated tests (6 tests)
├── test_images/             # Put your input images here
├── results/                 # Output annotated images + report
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

**Single image:**
```bash
cd src
python defect_detector.py
```

**Batch inspection (folder of images):**
```bash
python src/batch_inspect.py --input test_images/ --output results/
```

**Live webcam inspection:**
```python
from src.defect_detector import DefectDetector, run_on_video
run_on_video(video_source=0)  # 0 = webcam
```

**Run tests:**
```bash
python test/test_defect_detector.py
```

## Configuring Pass/Fail criteria

```python
from src.defect_detector import DefectDetector, InspectionConfig

config = InspectionConfig(
    blur_kernel=5,           # Gaussian blur size
    threshold_value=80,      # Darkness threshold
    min_defect_area=100,     # Ignore tiny noise (px²)
    max_allowed_defects=0,   # Zero tolerance
    max_allowed_total_area=500  # Max total defect area
)
detector = DefectDetector(config)
result = detector.inspect_image("part.jpg")
print("PASS" if result.passed else "FAIL")
```

## Key skills demonstrated

Python, OpenCV, Image Processing (Grayscale, Gaussian Blur, Thresholding, Contour Detection), Bounding Box annotation, Pass/Fail logic gates, Batch processing, CSV reporting.
