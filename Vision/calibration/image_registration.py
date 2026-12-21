"""Estimate and apply the camera-to-global homography."""

from __future__ import annotations

import cv2
import numpy as np

from ..config import VisionConfig
from ..schemas import DetectedMarker, RegistrationResult


def register_image(
    image: np.ndarray,
    markers: tuple[DetectedMarker, ...],
    config: VisionConfig | None = None,
) -> RegistrationResult:
    """Rectify a camera image using the fixed reference ArUco markers.

    At least two fixed markers are required. Extra corners from additional
    markers are used to improve the least-squares homography estimate.
    """

    if config is None:
        config = VisionConfig()

    expected_corners = config.reference_marker_corners_px()
    found = {marker.marker_id: marker for marker in markers}
    detected_ids = tuple(
        marker_id for marker_id in config.reference_marker_ids if marker_id in found
    )
    missing_ids = tuple(
        marker_id
        for marker_id in config.reference_marker_ids
        if marker_id not in found
    )
    warnings = ["reference_marker_missing"] if missing_ids else []

    if len(detected_ids) < 2:
        warnings.append("insufficient_reference_markers")
        return RegistrationResult(
            status="failed",
            detected_markers=detected_ids,
            missing_markers=missing_ids,
            warnings=warnings,
        )

    source_points = np.concatenate(
        [found[marker_id].corners_px for marker_id in detected_ids], axis=0
    ).astype(np.float64)
    destination_points = np.concatenate(
        [expected_corners[marker_id] for marker_id in detected_ids], axis=0
    ).astype(np.float64)

    homography, _ = cv2.findHomography(source_points, destination_points, method=0)
    if homography is None or not np.all(np.isfinite(homography)):
        warnings.append("homography_estimation_failed")
        return RegistrationResult(
            status="failed",
            detected_markers=detected_ids,
            missing_markers=missing_ids,
            warnings=warnings,
        )

    projected = cv2.perspectiveTransform(
        source_points.reshape(-1, 1, 2), homography
    ).reshape(-1, 2)
    error = float(np.sqrt(np.mean(np.sum((projected - destination_points) ** 2, axis=1))))
    if not np.isfinite(error) or error > config.max_registration_error_px:
        warnings.append("homography_reprojection_error_too_high")
        return RegistrationResult(
            status="failed",
            detected_markers=detected_ids,
            missing_markers=missing_ids,
            homography=homography,
            reprojection_error_px=error,
            warnings=warnings,
        )

    registered_image = cv2.warpPerspective(
        image,
        homography,
        config.global_size_px,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    return RegistrationResult(
        status="success",
        detected_markers=detected_ids,
        missing_markers=missing_ids,
        homography=homography,
        registered_image=registered_image,
        reprojection_error_px=error,
        warnings=warnings,
    )
