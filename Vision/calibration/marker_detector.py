"""OpenCV ArUco marker detection."""

from __future__ import annotations

import cv2
import numpy as np

from ..config import VisionConfig
from ..schemas import DetectedMarker, MarkerDetectionResult


def _dictionary(config: VisionConfig) -> cv2.aruco.Dictionary:
    dictionary_id = getattr(cv2.aruco, config.dictionary_name)
    return cv2.aruco.getPredefinedDictionary(dictionary_id)


def _detector(config: VisionConfig) -> cv2.aruco.ArucoDetector:
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(_dictionary(config), parameters)


def detect_markers(
    image: np.ndarray, config: VisionConfig | None = None
) -> tuple[DetectedMarker, ...]:
    """Detect all ArUco markers in a BGR or grayscale image.

    Results are sorted by marker ID and contain four corners per marker in
    OpenCV's order: top-left, top-right, bottom-right, bottom-left.
    """

    if config is None:
        config = VisionConfig()
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("image must be a non-empty numpy array")
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")

    corners, ids, _ = _detector(config).detectMarkers(gray)
    if ids is None:
        return ()

    detected: list[DetectedMarker] = []
    for marker_corners, marker_id in zip(corners, ids.flatten(), strict=True):
        points = np.asarray(marker_corners, dtype=np.float32).reshape(4, 2)
        detected.append(DetectedMarker(marker_id=int(marker_id), corners_px=points))
    return tuple(sorted(detected, key=lambda marker: marker.marker_id))


def classify_markers(
    markers: tuple[DetectedMarker, ...], config: VisionConfig
) -> MarkerDetectionResult:
    """Separate fixed references, layout orientation markers and unknowns."""

    reference_ids = set(config.reference_marker_ids)
    orientation_ids = set(config.orientation_marker_ids)
    reference = tuple(marker for marker in markers if marker.marker_id in reference_ids)
    orientation = tuple(
        marker for marker in markers if marker.marker_id in orientation_ids
    )
    unexpected = tuple(
        marker.marker_id
        for marker in markers
        if marker.marker_id not in reference_ids | orientation_ids
    )
    return MarkerDetectionResult(
        markers=markers,
        reference_markers=reference,
        orientation_markers=orientation,
        unexpected_ids=unexpected,
    )
