"""Configuration and geometry constants for the first Vision milestones."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .exceptions import InvalidConfigError

Point2D = tuple[float, float]


@dataclass(frozen=True)
class GridPose:
    """Pose of the rigid seedling layout in the global coordinate system.

    Coordinates are in millimetres. Positive rotation is clockwise in the
    image-style coordinate system where the Y axis points down.
    """

    origin_x_mm: float = 110.0
    origin_y_mm: float = 76.0
    rotation_deg: float = 0.0


@dataclass(frozen=True)
class VisionConfig:
    """Versioned configuration shared by detection, registration and ROIs.

    The default marker positions are a synthetic starting point. Replace them
    with measured values from the physical setup before analyzing real photos.
    """

    dictionary_name: str = "DICT_4X4_50"

    # Fixed reference markers: IDs are listed in physical corner order.
    reference_marker_ids: tuple[int, ...] = (1, 2, 3, 4)
    reference_marker_centers_mm: tuple[Point2D, ...] = (
        (40.0, 40.0),
        (480.0, 40.0),
        (480.0, 400.0),
        (40.0, 400.0),
    )
    reference_marker_size_mm: float = 36.0

    # Global experimental area and its raster resolution.
    global_width_mm: float = 520.0
    global_height_mm: float = 440.0
    pixels_per_mm: float = 2.0

    # Two differently numbered orientation markers rigidly attached to the
    # seedling layout. Their centres are in the layout's local coordinates.
    orientation_marker_ids: tuple[int, int] = (10, 11)
    orientation_marker_local_centers_mm: tuple[Point2D, Point2D] = (
        (0.0, -18.0),
        (328.0, 0.0),
    )
    orientation_marker_size_mm: float = 24.0

    # Rigid 3x3 seedling grid.
    rows: int = 3
    cols: int = 3
    pot_size_mm: float = 90.0
    pot_gap_mm: float = 20.0

    # Standardized per-unit image size.
    roi_size_px: int = 256

    # Quality limits used while solving the first two milestones.
    max_registration_error_px: float = 4.0
    max_relative_marker_distance_error: float = 0.08

    def __post_init__(self) -> None:
        errors: list[str] = []
        if not isinstance(self.dictionary_name, str) or not hasattr(
            cv2.aruco, self.dictionary_name
        ):
            errors.append(f"Unknown ArUco dictionary: {self.dictionary_name!r}")

        if len(self.reference_marker_ids) < 2:
            errors.append("At least two fixed reference markers are required")
        if len(self.reference_marker_ids) != len(self.reference_marker_centers_mm):
            errors.append(
                "reference_marker_ids and reference_marker_centers_mm must have "
                "the same length"
            )
        if len(self.orientation_marker_ids) != 2:
            errors.append("Exactly two orientation marker IDs are required")
        if len(self.orientation_marker_local_centers_mm) != 2:
            errors.append("Exactly two orientation marker centres are required")

        all_ids = (*self.reference_marker_ids, *self.orientation_marker_ids)
        if len(set(all_ids)) != len(all_ids):
            errors.append("Reference and orientation marker IDs must be unique")
        if any(not isinstance(marker_id, int) or marker_id < 0 for marker_id in all_ids):
            errors.append("Marker IDs must be non-negative integers")

        positive_values = {
            "reference_marker_size_mm": self.reference_marker_size_mm,
            "orientation_marker_size_mm": self.orientation_marker_size_mm,
            "global_width_mm": self.global_width_mm,
            "global_height_mm": self.global_height_mm,
            "pixels_per_mm": self.pixels_per_mm,
            "pot_size_mm": self.pot_size_mm,
            "max_registration_error_px": self.max_registration_error_px,
            "max_relative_marker_distance_error": (
                self.max_relative_marker_distance_error
            ),
        }
        for name, value in positive_values.items():
            if not np.isfinite(value) or value <= 0:
                errors.append(f"{name} must be a positive finite number")

        if self.pot_gap_mm < 0:
            errors.append("pot_gap_mm must be non-negative")
        if not isinstance(self.rows, int) or self.rows <= 0:
            errors.append("rows must be a positive integer")
        if not isinstance(self.cols, int) or self.cols <= 0:
            errors.append("cols must be a positive integer")
        if not isinstance(self.roi_size_px, int) or self.roi_size_px <= 0:
            errors.append("roi_size_px must be a positive integer")

        if errors:
            raise InvalidConfigError("; ".join(errors))

    @property
    def global_size_px(self) -> tuple[int, int]:
        """Registered canvas size as OpenCV ``(width, height)``."""

        return (
            int(round(self.global_width_mm * self.pixels_per_mm)),
            int(round(self.global_height_mm * self.pixels_per_mm)),
        )

    @property
    def pitch_mm(self) -> float:
        return self.pot_size_mm + self.pot_gap_mm

    @property
    def grid_width_mm(self) -> float:
        return self.cols * self.pot_size_mm + (self.cols - 1) * self.pot_gap_mm

    @property
    def grid_height_mm(self) -> float:
        return self.rows * self.pot_size_mm + (self.rows - 1) * self.pot_gap_mm

    def reference_marker_corners_px(self) -> dict[int, np.ndarray]:
        """Expected global pixel corners in ArUco order: TL, TR, BR, BL."""

        half = self.reference_marker_size_mm / 2.0
        offsets = np.array(
            [(-half, -half), (half, -half), (half, half), (-half, half)],
            dtype=np.float64,
        )
        result: dict[int, np.ndarray] = {}
        for marker_id, centre in zip(
            self.reference_marker_ids, self.reference_marker_centers_mm, strict=True
        ):
            result[marker_id] = (np.asarray(centre) + offsets) * self.pixels_per_mm
        return result
