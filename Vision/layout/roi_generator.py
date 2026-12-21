"""Generate the nine seedling ROI polygons and standardized images."""

from __future__ import annotations

import cv2
import numpy as np

from ..config import VisionConfig
from ..schemas import GridResult, UnitROI


def generate_rois(
    registered_image: np.ndarray,
    grid: GridResult,
    config: VisionConfig | None = None,
) -> tuple[UnitROI, ...]:
    """Compute row-major ROIs from the localized rigid-grid geometry."""

    if config is None:
        config = VisionConfig()
    unit_count = config.rows * config.cols
    if (
        grid.status == "failed"
        or grid.origin_mm is None
        or grid.rotation_matrix is None
    ):
        return tuple(
            UnitROI(
                unit_id=f"unit_{index + 1:02d}",
                row=index // config.cols,
                col=index % config.cols,
                status="failed",
                warnings=["grid_not_localized"],
            )
            for index in range(unit_count)
        )

    origin = np.asarray(grid.origin_mm, dtype=np.float64)
    rotation = grid.rotation_matrix
    half = config.pot_size_mm / 2.0
    local_offsets = np.array(
        [(-half, -half), (half, -half), (half, half), (-half, half)],
        dtype=np.float64,
    )
    canvas_width, canvas_height = config.global_size_px
    tolerance_px = 1e-3
    target_size = config.roi_size_px
    destination = np.array(
        [(0, 0), (target_size, 0), (target_size, target_size), (0, target_size)],
        dtype=np.float32,
    )

    units: list[UnitROI] = []
    for row in range(config.rows):
        for col in range(config.cols):
            index = row * config.cols + col
            centre_local = np.array(
                [
                    col * config.pitch_mm + config.pot_size_mm / 2.0,
                    row * config.pitch_mm + config.pot_size_mm / 2.0,
                ],
                dtype=np.float64,
            )
            polygon_local = local_offsets + centre_local
            polygon_mm = origin + polygon_local @ rotation.T
            polygon_px = (polygon_mm * config.pixels_per_mm).astype(np.float32)
            warnings: list[str] = []
            status = "success"

            area = cv2.contourArea(polygon_px.astype(np.float32))
            out_of_bounds = bool(
                np.any(polygon_px < -tolerance_px)
                or polygon_px[:, 0].max() > canvas_width + tolerance_px
                or polygon_px[:, 1].max() > canvas_height + tolerance_px
            )
            if area <= 0:
                warnings.append("roi_has_invalid_area")
                status = "failed"
            if out_of_bounds:
                warnings.append("roi_out_of_bounds")
                status = "failed"
            if grid.status == "needs_review" and status == "success":
                warnings.append("grid_requires_review")
                status = "needs_review"

            roi_image: np.ndarray | None = None
            if status != "failed":
                transform = cv2.getPerspectiveTransform(polygon_px, destination)
                roi_image = cv2.warpPerspective(
                    registered_image,
                    transform,
                    (target_size, target_size),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0, 0, 0),
                )

            units.append(
                UnitROI(
                    unit_id=f"unit_{index + 1:02d}",
                    row=row,
                    col=col,
                    status=status,
                    polygon_px=polygon_px,
                    polygon_mm=polygon_mm,
                    image=roi_image,
                    warnings=warnings,
                )
            )
    return tuple(units)
