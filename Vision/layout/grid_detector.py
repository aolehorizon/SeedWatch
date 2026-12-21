"""Recover the rigid 3x3 layout pose from its two orientation markers."""

from __future__ import annotations

import math

import numpy as np

from ..calibration.marker_detector import detect_markers
from ..config import VisionConfig
from ..schemas import GridResult


def detect_grid(
    registered_image: np.ndarray, config: VisionConfig | None = None
) -> GridResult:
    """Estimate layout rotation and translation in the global coordinate system.

    The two orientation markers have known, different local coordinates. Their
    observed centres define a directed vector, which removes the 180-degree
    ambiguity of an unoriented line.
    """

    if config is None:
        config = VisionConfig()

    markers = detect_markers(registered_image, config)
    found = {
        marker.marker_id: marker
        for marker in markers
        if marker.marker_id in config.orientation_marker_ids
    }
    detected_ids = tuple(
        marker_id for marker_id in config.orientation_marker_ids if marker_id in found
    )
    missing_ids = tuple(
        marker_id
        for marker_id in config.orientation_marker_ids
        if marker_id not in found
    )
    if len(detected_ids) != 2:
        return GridResult(
            status="failed",
            orientation_marker_ids=detected_ids,
            missing_orientation_ids=missing_ids,
            warnings=["missing_orientation_markers"],
        )

    first_id, second_id = config.orientation_marker_ids
    first_local, second_local = (
        np.asarray(point, dtype=np.float64)
        for point in config.orientation_marker_local_centers_mm
    )
    first_observed = found[first_id].centre_px / config.pixels_per_mm
    second_observed = found[second_id].centre_px / config.pixels_per_mm

    local_vector = second_local - first_local
    observed_vector = second_observed - first_observed
    cross = float(local_vector[0] * observed_vector[1] - local_vector[1] * observed_vector[0])
    dot = float(np.dot(local_vector, observed_vector))
    theta = math.atan2(cross, dot)
    cosine, sine = math.cos(theta), math.sin(theta)
    rotation = np.array([[cosine, -sine], [sine, cosine]], dtype=np.float64)
    origin = first_observed - rotation @ first_local

    expected_distance = float(np.linalg.norm(local_vector))
    measured_distance = float(np.linalg.norm(observed_vector))
    relative_error = abs(measured_distance - expected_distance) / expected_distance
    warnings: list[str] = []
    status = "success"
    if relative_error > config.max_relative_marker_distance_error:
        status = "needs_review"
        warnings.append("orientation_marker_distance_mismatch")

    return GridResult(
        status=status,
        orientation_marker_ids=detected_ids,
        rotation_deg=math.degrees(theta),
        origin_mm=(float(origin[0]), float(origin[1])),
        rotation_matrix=rotation,
        expected_marker_distance_mm=expected_distance,
        measured_marker_distance_mm=measured_distance,
        warnings=warnings,
    )
