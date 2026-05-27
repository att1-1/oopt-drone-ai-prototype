from dataclasses import dataclass
from typing import Dict, Tuple


ANIMAL_CLASSES = {
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"
}
HUMAN_CLASSES = {"person"}
VEHICLE_CLASSES = {"bicycle", "car", "motorcycle", "bus", "truck", "boat"}
ANOMALY_CLASSES = {"fire", "smoke"}


@dataclass
class MissionContext:
    season: str = "summer"          
    weather: str = "normal"         
    sensitive_zone: bool = False     
    altitude_m: float = 50.0
    wind_mps: float = 0.0


@dataclass
class DetectionInput:
    label: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    frame_width: int
    frame_height: int


def _object_weight(label: str) -> float:
    """Base object importance for protected-area scenarios."""
    label = label.lower()
    if label in ANIMAL_CLASSES:
        return 42.0
    if label in HUMAN_CLASSES:
        return 30.0
    if label in VEHICLE_CLASSES:
        return 38.0
    if label in ANOMALY_CLASSES:
        return 55.0
    return 18.0


def _context_modifier(context: MissionContext) -> float:
    """Risk multiplier based on season, weather and zone."""
    modifier = 1.0

    if context.season.lower() == "spring":
        # Spring is treated conservatively because it may include nesting/reproduction periods.
        modifier += 0.25
    elif context.season.lower() == "winter":
        modifier += 0.10

    if context.weather.lower() in {"wind", "rain", "fog"}:
        modifier += 0.20

    if context.sensitive_zone:
        modifier += 0.35

    if context.wind_mps >= 8:
        modifier += 0.25
    elif context.wind_mps >= 5:
        modifier += 0.10

    if context.altitude_m < 30:
        modifier += 0.30
    elif context.altitude_m < 50:
        modifier += 0.15

    return modifier


def assess_detection(detection: DetectionInput, context: MissionContext) -> Dict[str, object]:
    """Return risk score, risk level and recommendation for one detection."""
    x1, y1, x2, y2 = detection.bbox
    bbox_area = max(0, x2 - x1) * max(0, y2 - y1)
    frame_area = max(1, detection.frame_width * detection.frame_height)
    area_ratio = bbox_area / frame_area

    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    normalized_dx = abs(cx - detection.frame_width / 2) / max(1, detection.frame_width / 2)
    normalized_dy = abs(cy - detection.frame_height / 2) / max(1, detection.frame_height / 2)
    centrality = max(0.0, 1.0 - (normalized_dx + normalized_dy) / 2)

    base = _object_weight(detection.label)
    visual_proximity = min(35.0, area_ratio * 450.0)  # large object in frame = likely close / important
    center_bonus = centrality * 12.0
    confidence_bonus = max(0.0, detection.confidence - 0.4) * 10.0

    raw_score = (base + visual_proximity + center_bonus + confidence_bonus) * _context_modifier(context)
    score = round(max(0.0, min(100.0, raw_score)), 1)

    label = detection.label.lower()
    if score >= 75:
        level = "high"
    elif score >= 45:
        level = "medium"
    else:
        level = "low"

    if label in ANIMAL_CLASSES and score >= 75:
        recommendation = "stop_or_leave_zone"
    elif label in ANIMAL_CLASSES and score >= 45:
        recommendation = "increase_altitude_and_keep_distance"
    elif label in HUMAN_CLASSES and score >= 45:
        recommendation = "mark_tourist_event_and_check_route"
    elif label in VEHICLE_CLASSES and score >= 45:
        recommendation = "mark_unauthorized_vehicle_event"
    elif label in ANOMALY_CLASSES:
        recommendation = "notify_operator_immediately"
    else:
        recommendation = "continue_observation"

    return {
        "risk_score": score,
        "risk_level": level,
        "recommendation": recommendation,
        "area_ratio": round(area_ratio, 5),
        "centrality": round(centrality, 3),
    }


def mission_level_summary(events: list[Dict[str, object]]) -> Dict[str, object]:
    """Aggregate per-object events into a mission-level conclusion."""
    if not events:
        return {
            "max_risk_score": 0,
            "mission_risk_level": "low",
            "main_recommendation": "continue_observation",
            "events_count": 0,
        }

    max_event = max(events, key=lambda e: float(e.get("risk_score", 0)))
    max_score = float(max_event.get("risk_score", 0))

    if max_score >= 75:
        mission_level = "high"
        main_recommendation = "limit_or_stop_flight_in_current_zone"
    elif max_score >= 45:
        mission_level = "medium"
        main_recommendation = "continue_with_restrictions"
    else:
        mission_level = "low"
        main_recommendation = "continue_observation"

    return {
        "max_risk_score": max_score,
        "mission_risk_level": mission_level,
        "main_recommendation": main_recommendation,
        "events_count": len(events),
    }
