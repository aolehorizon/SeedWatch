"""Localization pipeline for milestones M1 and M2."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .calibration.image_registration import register_image
from .calibration.marker_detector import classify_markers, detect_markers
from .config import VisionConfig
from .layout.grid_detector import detect_grid
from .layout.roi_generator import generate_rois
from .schemas import GridResult, MarkerDetectionResult, RegistrationResult, UnitROI

VISION_VERSION = "0.2.0"


@dataclass
class LocalizationResult:
    """Structured result of marker detection, registration and ROI extraction."""

    status: str
    config: VisionConfig
    markers: MarkerDetectionResult
    registration: RegistrationResult
    grid: GridResult
    units: tuple[UnitROI, ...]
    warnings: list[str]

    def to_dict(self) -> dict:
        """Return a JSON-serializable summary without image rasters."""

        registration: dict = {
            "status": self.registration.status,
            "method": self.registration.method,
            "detected_markers": list(self.registration.detected_markers),
        }
        if self.registration.missing_markers:
            registration["missing_markers"] = list(self.registration.missing_markers)
        if self.registration.reprojection_error_px is not None:
            registration["reprojection_error_px"] = round(
                self.registration.reprojection_error_px, 4
            )

        output: dict = {
            "status": self.status,
            "algorithm_version": VISION_VERSION,
            "stage": "localization",
            "markers": {
                "detected_ids": list(self.markers.detected_ids),
                "reference_ids": [
                    marker.marker_id for marker in self.markers.reference_markers
                ],
                "orientation_ids": [
                    marker.marker_id for marker in self.markers.orientation_markers
                ],
                "unexpected_ids": list(self.markers.unexpected_ids),
            },
            "camera_registration": registration,
            "grid": {
                "status": self.grid.status,
                "orientation_marker_ids": list(self.grid.orientation_marker_ids),
                "rotation_deg": (
                    round(self.grid.rotation_deg, 4)
                    if self.grid.rotation_deg is not None
                    else None
                ),
                "origin_mm": (
                    [round(value, 4) for value in self.grid.origin_mm]
                    if self.grid.origin_mm is not None
                    else None
                ),
                "expected_marker_distance_mm": (
                    round(self.grid.expected_marker_distance_mm, 4)
                    if self.grid.expected_marker_distance_mm is not None
                    else None
                ),
                "measured_marker_distance_mm": (
                    round(self.grid.measured_marker_distance_mm, 4)
                    if self.grid.measured_marker_distance_mm is not None
                    else None
                ),
                "warnings": list(self.grid.warnings),
            },
            "units": [
                {
                    "unit_id": unit.unit_id,
                    "grid_position": {"row": unit.row, "col": unit.col},
                    "status": unit.status,
                    "polygon_mm": (
                        [[round(float(x), 4), round(float(y), 4)] for x, y in unit.polygon_mm]
                        if unit.polygon_mm is not None
                        else None
                    ),
                    "warnings": list(unit.warnings),
                }
                for unit in self.units
            ],
            "warnings": list(self.warnings),
        }
        return output


def analyze_frame(
    image: np.ndarray, config: VisionConfig | None = None
) -> LocalizationResult:
    """Analyze one panorama up to nine standardized ROIs.

    Plant segmentation and phenotype metrics are intentionally not part of
    this milestone.
    """

    if config is None:
        config = VisionConfig()
    detected = detect_markers(image, config)
    markers = classify_markers(detected, config)
    registration = register_image(image, markers.markers, config)
    warnings: list[str] = []
    if markers.unexpected_ids:
        warnings.append("unexpected_marker_ids")

    if registration.status != "success" or registration.registered_image is None:
        warnings.extend(registration.warnings)
        return LocalizationResult(
            status="failed",
            config=config,
            markers=markers,
            registration=registration,
            grid=GridResult(status="failed", warnings=["registration_failed"]),
            units=generate_rois(
                np.empty((0, 0), dtype=np.uint8),
                GridResult(status="failed", warnings=["registration_failed"]),
                config,
            ),
            warnings=list(dict.fromkeys(warnings)),
        )

    grid = detect_grid(registration.registered_image, config)
    units = generate_rois(registration.registered_image, grid, config)
    warnings.extend(registration.warnings)
    warnings.extend(grid.warnings)
    for unit in units:
        warnings.extend(unit.warnings)
    warnings = list(dict.fromkeys(warnings))

    if grid.status == "failed":
        overall = "failed"
    elif grid.status == "success" and all(unit.status == "success" for unit in units):
        overall = "success"
    else:
        overall = "partial_success"

    return LocalizationResult(
        status=overall,
        config=config,
        markers=markers,
        registration=registration,
        grid=grid,
        units=units,
        warnings=warnings,
    )
