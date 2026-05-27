import csv
import json
from pathlib import Path

from risk_engine import DetectionInput, MissionContext, assess_detection, mission_level_summary


OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def main() -> None:
    context = MissionContext(
        season="spring",
        weather="wind",
        sensitive_zone=True,
        altitude_m=35,
        wind_mps=6,
    )

    detections = [
        DetectionInput("bird", 0.82, (520, 260, 760, 470), 1280, 720),
        DetectionInput("person", 0.77, (180, 300, 250, 560), 1280, 720),
        DetectionInput("truck", 0.69, (820, 310, 1100, 560), 1280, 720),
    ]

    events = []
    for i, detection in enumerate(detections, start=1):
        risk = assess_detection(detection, context)
        x1, y1, x2, y2 = detection.bbox
        events.append({
            "event_id": i,
            "label": detection.label,
            "confidence": detection.confidence,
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
        })

    summary = mission_level_summary(events)

    with open(OUTPUT_DIR / "mock_events.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(events[0].keys()))
        writer.writeheader()
        writer.writerows(events)

    with open(OUTPUT_DIR / "mock_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("Offline demo completed.")
    print("Created outputs/mock_events.csv and outputs/mock_summary.json")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
