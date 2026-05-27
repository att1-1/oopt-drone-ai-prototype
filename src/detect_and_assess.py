import argparse
import csv
import json
import sys
from pathlib import Path
from typing import List, Dict

import cv2

from risk_engine import DetectionInput, MissionContext, assess_detection, mission_level_summary


DEFAULT_OUTPUT_DIR = Path("outputs")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OOPT drone AI video analytics prototype")
    parser.add_argument("--input", required=True, help="Path to input drone video")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLO model path/name, default: yolov8n.pt")
    parser.add_argument("--output-video", default=str(DEFAULT_OUTPUT_DIR / "annotated_video.mp4"))
    parser.add_argument("--events-csv", default=str(DEFAULT_OUTPUT_DIR / "events.csv"))
    parser.add_argument("--summary-json", default=str(DEFAULT_OUTPUT_DIR / "mission_summary.json"))
    parser.add_argument("--confidence", type=float, default=0.35, help="Detection confidence threshold")
    parser.add_argument("--frame-stride", type=int, default=3, help="Process each Nth frame to speed up demo")
    parser.add_argument("--season", default="summer", choices=["spring", "summer", "autumn", "winter"])
    parser.add_argument("--weather", default="normal", choices=["normal", "wind", "rain", "fog"])
    parser.add_argument("--sensitive-zone", action="store_true", help="Use if flight is near a sensitive zone")
    parser.add_argument("--altitude", type=float, default=50.0, help="Approximate flight altitude in meters")
    parser.add_argument("--wind", type=float, default=0.0, help="Wind speed in m/s")
    return parser.parse_args()


def load_yolo(model_name: str):
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Package 'ultralytics' is not installed. Install dependencies first:\n"
            "pip install -r requirements.txt\n\n"
            "If there is no internet, run the mock demo instead:\n"
            "python src/mock_demo.py"
        ) from exc
    return YOLO(model_name)


def draw_event(frame, event: Dict[str, object]) -> None:
    x1, y1, x2, y2 = event["x1"], event["y1"], event["x2"], event["y2"]
    risk_level = event["risk_level"]

    if risk_level == "high":
        color = (0, 0, 255)
    elif risk_level == "medium":
        color = (0, 165, 255)
    else:
        color = (0, 255, 0)

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    text = f"{event['label']} {event['confidence']:.2f} | risk {event['risk_score']} ({risk_level})"
    cv2.putText(frame, text, (x1, max(25, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def main() -> int:
    args = parse_args()
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Input video not found: {input_path}", file=sys.stderr)
        return 1

    DEFAULT_OUTPUT_DIR.mkdir(exist_ok=True)
    Path(args.output_video).parent.mkdir(parents=True, exist_ok=True)
    Path(args.events_csv).parent.mkdir(parents=True, exist_ok=True)
    Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)

    model = load_yolo(args.model)
    context = MissionContext(
        season=args.season,
        weather=args.weather,
        sensitive_zone=args.sensitive_zone,
        altitude_m=args.altitude,
        wind_mps=args.wind,
    )

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        print(f"Could not open video: {input_path}", file=sys.stderr)
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(
        args.output_video,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    events: List[Dict[str, object]] = []
    frame_index = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_events: List[Dict[str, object]] = []

        if frame_index % max(1, args.frame_stride) == 0:
            results = model.predict(frame, conf=args.confidence, verbose=False)
            names = results[0].names

            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                label = str(names.get(cls_id, cls_id))
                conf = float(box.conf[0])
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]

                detection = DetectionInput(
                    label=label,
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                    frame_width=width,
                    frame_height=height,
                )
                risk = assess_detection(detection, context)

                event = {
                    "frame": frame_index,
                    "time_sec": round(frame_index / fps, 2),
                    "label": label,
                    "confidence": round(conf, 3),
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    **risk,
                    "season": context.season,
                    "weather": context.weather,
                    "sensitive_zone": context.sensitive_zone,
                    "altitude_m": context.altitude_m,
                    "wind_mps": context.wind_mps,
                }
                frame_events.append(event)
                events.append(event)

        for event in frame_events:
            draw_event(frame, event)

        # Mission context overlay
        overlay = (
            f"season={context.season}, weather={context.weather}, "
            f"zone={'sensitive' if context.sensitive_zone else 'normal'}, "
            f"alt={context.altitude_m}m, wind={context.wind_mps}m/s"
        )
        cv2.putText(frame, overlay, (20, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        writer.write(frame)
        frame_index += 1

    cap.release()
    writer.release()

    fieldnames = [
        "frame", "time_sec", "label", "confidence", "x1", "y1", "x2", "y2",
        "risk_score", "risk_level", "recommendation", "area_ratio", "centrality",
        "season", "weather", "sensitive_zone", "altitude_m", "wind_mps",
    ]
    with open(args.events_csv, "w", newline="", encoding="utf-8") as f:
        writer_csv = csv.DictWriter(f, fieldnames=fieldnames)
        writer_csv.writeheader()
        writer_csv.writerows(events)

    summary = mission_level_summary(events)
    with open(args.summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("Done.")
    print(f"Annotated video: {args.output_video}")
    print(f"Events CSV:      {args.events_csv}")
    print(f"Summary JSON:    {args.summary_json}")
    print("Mission summary:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
