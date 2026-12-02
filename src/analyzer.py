"""Core crack segmentation analysis, geometric measurement, and decision logic.

Architecture:
    Model (YOLO11-Seg) -> Rules & Measurement (this module) -> UI (src/app.py)
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

DEFAULT_CONF = 0.25

SEVERITY_COLORS_BGR = {
    "SAFE": (80, 185, 65),      # Green
    "LOW": (0, 200, 240),       # Yellow-amber
    "MEDIUM": (0, 140, 255),    # Orange
    "HIGH": (45, 50, 235),      # Red
}

SEVERITY_VI = {
    "SAFE": "An toàn (Không phát hiện vết nứt)",
    "LOW": "Nhẹ (Theo dõi định kỳ)",
    "MEDIUM": "Trung bình (Cần bảo trì sớm)",
    "HIGH": "Nghiêm trọng (Cảnh báo kiểm tra khẩn cấp)",
}

RECOMMENDATIONS_VI = {
    "SAFE": "Bề mặt ổn định, chưa ghi nhận vết nứt vượt ngưỡng.",
    "LOW": "Ghi nhận vết nứt nhỏ/mảnh. Lưu hồ sơ và chụp kiểm tra lại sau 3–6 tháng.",
    "MEDIUM": "Vết nứt rõ hoặc diện tích nứt đáng kể. Nên khảo sát hiện trường và trám chống thấm trong 30 ngày.",
    "HIGH": "CẢNH BÁO: Vết nứt rộng hoặc lan tỏa nhiều. Cần kỹ sư kết cấu đánh giá khẩn cấp trước khi mất an toàn.",
}


@dataclass
class CrackReport:
    """Quantitative inspection summary for a single image/frame."""

    crack_count: int
    crack_area_px: int
    total_area_px: int
    area_ratio_pct: float
    max_width_px: float
    mean_width_px: float
    est_length_px: float
    max_width_mm: float | None
    est_length_cm: float | None
    mean_conf: float
    max_conf: float
    severity_code: str
    severity_label: str
    recommendation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AlertHysteresis:
    """Anti-flicker temporal filter for video crack alerts.

    Turns alert ON only after `on_frames` consecutive positive frames,
    and turns alert OFF only after `off_frames` consecutive clean frames.
    """

    def __init__(self, on_frames: int = 3, off_frames: int = 5) -> None:
        self.on_frames = max(1, int(on_frames))
        self.off_frames = max(1, int(off_frames))
        self.on_run = 0
        self.off_run = 0
        self.alert = False
        self.flips = 0
        self.raw_flips = 0
        self._prev_raw: bool | None = None

    def update(self, seen: bool) -> bool:
        if self._prev_raw is not None and seen != self._prev_raw:
            self.raw_flips += 1
        self._prev_raw = seen

        self.on_run = self.on_run + 1 if seen else 0
        self.off_run = 0 if seen else self.off_run + 1

        prev_alert = self.alert
        if self.on_run >= self.on_frames:
            self.alert = True
        if self.off_run >= self.off_frames:
            self.alert = False
        if self.alert != prev_alert:
            self.flips += 1
        return self.alert


def load_locked_conf(conf_path: str | Path = "models/conf.txt", default: float = DEFAULT_CONF) -> float:
    """Read the confidence threshold selected on validation from models/conf.txt."""
    path = Path(conf_path)
    if not path.exists():
        return default
    try:
        raw = path.read_text(encoding="utf-8").strip().splitlines()[0].strip()
        val = float(raw)
        if 0.01 <= val <= 0.99:
            return val
    except (ValueError, IndexError):
        pass
    return default


def extract_prediction_mask(result: Any, height: int, width: int) -> tuple[np.ndarray, list[np.ndarray], list[float]]:
    """Convert Ultralytics segmentation result into original-resolution binary mask & polygons."""
    mask = np.zeros((height, width), dtype=np.uint8)
    polygons: list[np.ndarray] = []
    confs: list[float] = []

    if result.masks is None or len(result.masks.xy) == 0:
        return mask, polygons, confs

    box_confs = (
        result.boxes.conf.cpu().numpy().tolist()
        if result.boxes is not None and result.boxes.conf is not None
        else [1.0] * len(result.masks.xy)
    )
    for idx, poly in enumerate(result.masks.xy):
        pts = np.round(poly).astype(np.int32)
        if len(pts) < 3:
            continue
        cv2.fillPoly(mask, [pts], 1)
        polygons.append(pts)
        confs.append(float(box_confs[idx]) if idx < len(box_confs) else 1.0)

    return mask, polygons, confs


def measure_crack_geometry(mask: np.ndarray) -> tuple[float, float, float]:
    """Estimate max width (px), mean width (px), and total length (px) from binary mask."""
    if mask.sum() == 0:
        return 0.0, 0.0, 0.0

    # Euclidean distance transform gives radius (half-width) at every foreground pixel
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    max_width_px = float(dist.max() * 2.0)

    # Approximate ridge/medial pixels using local maxima of distance map
    kernel = np.ones((3, 3), np.uint8)
    local_max = (dist == cv2.dilate(dist, kernel)) & (dist > 0)
    ridge_vals = dist[local_max]
    if ridge_vals.size > 0:
        mean_width_px = float(ridge_vals.mean() * 2.0)
    else:
        mean_width_px = float(dist[mask > 0].mean() * 2.0)

    # Total length approximated by half the sum of external contour perimeters
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    total_perimeter = sum(cv2.arcLength(c, True) for c in contours)
    est_length_px = float(total_perimeter / 2.0)

    return max_width_px, mean_width_px, est_length_px


def classify_severity(crack_count: int, area_ratio_pct: float, max_width_px: float) -> str:
    """Rule-based structural surface damage triage."""
    if crack_count == 0 or area_ratio_pct < 0.05:
        return "SAFE"
    if area_ratio_pct >= 2.5 or max_width_px >= 24.0 or crack_count >= 5:
        return "HIGH"
    if area_ratio_pct >= 0.8 or max_width_px >= 12.0:
        return "MEDIUM"
    return "LOW"


def analyze_result(
    image_bgr: np.ndarray,
    result: Any,
    px_per_cm: float = 0.0,
    alert_override: bool | None = None,
) -> tuple[np.ndarray, CrackReport]:
    """Measure crack properties from YOLO-seg output and render an annotated inspection image."""
    h, w = image_bgr.shape[:2]
    total_px = h * w
    mask, polygons, confs = extract_prediction_mask(result, h, w)

    crack_area_px = int(mask.sum())
    area_ratio_pct = (crack_area_px / total_px * 100.0) if total_px > 0 else 0.0
    crack_count = len(polygons)
    max_width_px, mean_width_px, est_length_px = measure_crack_geometry(mask)

    max_width_mm: float | None = None
    est_length_cm: float | None = None
    if px_per_cm > 0:
        max_width_mm = round((max_width_px / px_per_cm) * 10.0, 2)
        est_length_cm = round(est_length_px / px_per_cm, 2)

    severity = classify_severity(crack_count, area_ratio_pct, max_width_px)
    report = CrackReport(
        crack_count=crack_count,
        crack_area_px=crack_area_px,
        total_area_px=total_px,
        area_ratio_pct=round(area_ratio_pct, 3),
        max_width_px=round(max_width_px, 1),
        mean_width_px=round(mean_width_px, 1),
        est_length_px=round(est_length_px, 1),
        max_width_mm=max_width_mm,
        est_length_cm=est_length_cm,
        mean_conf=round(float(np.mean(confs)), 3) if confs else 0.0,
        max_conf=round(float(np.max(confs)), 3) if confs else 0.0,
        severity_code=severity,
        severity_label=SEVERITY_VI[severity],
        recommendation=RECOMMENDATIONS_VI[severity],
    )

    annotated = draw_inspection_overlay(image_bgr, mask, polygons, confs, report, alert_override=alert_override)
    return annotated, report


def draw_inspection_overlay(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    polygons: list[np.ndarray],
    confs: list[float],
    report: CrackReport,
    alert_override: bool | None = None,
) -> np.ndarray:
    """Render translucent crack mask, contour outlines, instance labels, and HUD banner."""
    vis = image_bgr.copy()
    h, w = vis.shape[:2]
    sev_color = SEVERITY_COLORS_BGR[report.severity_code]

    if mask.sum() > 0:
        color_layer = np.zeros_like(vis)
        color_layer[mask > 0] = sev_color
        vis = np.where(mask[:, :, None] > 0, cv2.addWeighted(vis, 0.55, color_layer, 0.45, 0), vis)

        for idx, (pts, conf) in enumerate(zip(polygons, confs), 1):
            cv2.polylines(vis, [pts], isClosed=True, color=sev_color, thickness=2, lineType=cv2.LINE_AA)
            x, y, bw, bh = cv2.boundingRect(pts)
            tag = f"#{idx} {conf:.2f}"
            ty = max(20, y - 6)
            cv2.putText(vis, tag, (x, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 3, cv2.LINE_AA)
            cv2.putText(vis, tag, (x, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # Top status banner (ASCII to avoid OpenCV Unicode '?' issue)
    banner_h = max(36, int(h * 0.08))
    overlay = vis.copy()
    banner_color = sev_color
    if alert_override is True:
        banner_color = SEVERITY_COLORS_BGR["HIGH"]
    elif alert_override is False:
        banner_color = SEVERITY_COLORS_BGR["SAFE"]

    cv2.rectangle(overlay, (0, 0), (w, banner_h), (20, 24, 30), -1)
    vis = cv2.addWeighted(overlay, 0.78, vis, 0.22, 0)
    cv2.rectangle(vis, (0, 0), (8, banner_h), banner_color, -1)

    width_str = f"{report.max_width_mm:.1f}mm" if report.max_width_mm is not None else f"{report.max_width_px:.1f}px"
    hud = f"{report.severity_code} | Cracks: {report.crack_count} | Area: {report.area_ratio_pct:.2f}% | MaxW: {width_str}"
    if alert_override is not None:
        hud += " | ALERT: ON" if alert_override else " | ALERT: OFF"

    font_scale = max(0.45, min(0.75, w / 950.0))
    cv2.putText(
        vis,
        hud,
        (16, int(banner_h * 0.68)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (245, 248, 252),
        1,
        cv2.LINE_AA,
    )
    return vis
