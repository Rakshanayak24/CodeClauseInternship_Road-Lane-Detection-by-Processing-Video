# Lane Detection Project (OpenCV)
    
## Aim
Develop an intelligent system that detects and highlights road lanes in a video stream using OpenCV (classical CV techniques). This project is runnable in VS Code and uses Python + OpenCV.

## Features
- Processes a video or webcam.
- Applies grayscale -> blur -> Canny -> ROI -> HoughLinesP to detect lanes.
- Draws smoothed lane lines on the frames and saves/display output.

## Requirements
- Python 3.8+
- Packages listed in `requirements.txt`

## Quick start (VS Code)
1. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # macOS / Linux
   .venv\Scripts\activate    # Windows (PowerShell: .\.venv\Scripts\Activate.ps1)
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run sample with generated test video:
   ```bash
   python src/main.py --input sample_videos/test_road.mp4 --output output/output.mp4 --display
   ```
4. Or run webcam:
   ```bash
   python src/main.py --input 0 --display
   ```

## Project structure
```
lane_detection_project/
├─ src/
│  ├─ main.py
│  └─ lane_detector.py
├─ sample_videos/
│  └─ test_road.mp4   # small generated video
├─ output/
├─ requirements.txt
└─ README.md
```

## Notes
- This implementation uses classical CV methods. You can extend it with deep learning models (e.g., segmentation networks).
- The `--display` flag shows a window. Close with `q` to quit.
