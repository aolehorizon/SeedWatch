"""Typed results passed between Vision pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class DetectedMarker:
    """One detected ArUco marker in the coordinate system of its input image."""

    marker_id: int
    corners_px: np.ndarray

    @property
    def centre_px(self) -> np.ndarray:
        return self.corners_px.mean(axis=0)


@dataclass(frozen=True)
class MarkerDetectionResult:
    """Detected markers classified by their configured role."""

    markers: tuple[DetectedMarker, ...]
    reference_markers: tuple[DetectedMarker, ...]
    orientation_markers: tuple[DetectedMarker, ...]
    unexpected_ids: tuple[int, ...]

    @property
    def detected_ids(self) -> tuple[int, ...]:
        return tuple(marker.marker_id for marker in self.markers)


@dataclass
class RegistrationResult:
    """Camera-to-global homography and its rectified image."""

    status: str
    method: str = "aruco_homography"
    detected_markers: tuple[int, ...] = ()
    missing_markers: tuple[int, ...] = ()
    homography: np.ndarray | None = None
    registered_image: np.ndarray | None = None
    reprojection_error_px: float | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class GridResult:
    """Pose of the rigid seedling grid in global millimetres."""

    status: str
    orientation_marker_ids: tuple[int, ...] = ()
    missing_orientation_ids: tuple[int, ...] = ()
    rotation_deg: float | None = None
    origin_mm: tuple[float, float] | None = None
    rotation_matrix: np.ndarray | None = None
    expected_marker_distance_mm: float | None = None
    measured_marker_distance_mm: float | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class UnitROI:
    """A single grid unit and its standardized image."""

    unit_id: str
    row: int
    col: int
    status: str
    polygon_px: np.ndarray | None = None
    polygon_mm: np.ndarray | None = None
    image: np.ndarray | None = None
    warnings: list[str] = field(default_factory=list)
