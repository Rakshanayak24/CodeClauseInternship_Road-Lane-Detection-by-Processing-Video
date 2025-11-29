#!/usr/bin/env python3
"""
Main runner for lane detection.
Usage:
    python src/main.py --input sample_videos/test_road.mp4 --output output/output.mp4 --display
    python src/main.py --input 0 --display   # for webcam
"""
import argparse, os, cv2
from lane_detector import LaneDetector

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to input video file or webcam index (0,1...)")
    parser.add_argument("--output", default="output/output.mp4", help="Path to save output video")
    parser.add_argument("--display", action="store_true", help="Display output in a window")
    parser.add_argument("--width", type=int, default=640, help="Resize width for processing")
    return parser.parse_args()

def open_capture(source):
    try:
        idx = int(source)
        return cv2.VideoCapture(idx)
    except:
        return cv2.VideoCapture(source)

def main():
    args = parse_args()
    cap = open_capture(args.input)
    if not cap.isOpened():
        print("ERROR: cannot open input:", args.input)
        return
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or args.width)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or int(args.width*9/16))
    out = cv2.VideoWriter(args.output, fourcc, fps, (width, height))

    detector = LaneDetector(width=width, height=height)

    print("Processing... press 'q' to quit if display enabled.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (width, height))
        output = detector.process(frame)
        out.write(output)
        if args.display:
            cv2.imshow("Lane Detection", output)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("Saved output to", args.output)

if __name__ == "__main__":
    main()
