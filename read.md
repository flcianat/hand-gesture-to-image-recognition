# Hand Gesture Recognition

## Overview

This repository provides a real-time hand gesture recognition demo using hand landmarks (similar to MediaPipe) and simple classifiers. It includes scripts to collect gesture images, example notebooks for experimentation, and pretrained models.

## Repository structure

- `app.py` - main demo application to run gesture recognition
- `create_gesture_images.py` - helper to capture gesture images for dataset creation
- `hand_landmarker.task` - configuration/task file for the hand landmark model
- `gesture_images/` - folder storing captured training images
- `model/` - pretrained models and classifier code
  - `keypoint_classifier/` - model and metadata for the keypoint classifier
  - `point_history_classifier/` - model and metadata for the point-history classifier
- `utils/` - small utilities (e.g., `cvfpscalc.py`)
- Notebooks: `keypoint_classification.ipynb`, `point_history_classification.ipynb`

## Quickstart

1. Create and activate a Python environment (recommended Python 3.8+):

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# or CMD
.\.venv\Scripts\activate
```

2. Install required dependencies:

```bash
pip install -r requirements.txt
```

3. Run the demo:

```bash
python app.py
```

## Collecting training images

Use `create_gesture_images.py` to capture labeled gesture images into `gesture_images/`. Open the script and follow its prompts or adjust capture settings.

## Models and training

Pretrained model files are inside `model/`. To retrain or convert models, check the classifier scripts in `model/keypoint_classifier/` and `model/point_history_classifier/`.

## Notebooks

Example notebooks are available for trying classification pipelines: `keypoint_classification.ipynb` and `point_history_classification.ipynb`.
