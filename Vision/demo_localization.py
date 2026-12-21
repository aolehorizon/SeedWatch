"""Generate a synthetic panorama and save localization artifacts for review."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .config import GridPose, VisionConfig
from .pipeline import LocalizationResult, analyze_frame
from .synthetic import generate_synthetic_scene


def _marker_overlay(image: np.ndarray, result: LocalizationResult) -> np.ndarray:
    canvas = image.copy()
    reference_ids = set(result.config.reference_marker_ids)
    orientation_ids = set(result.config.orientation_marker_ids)
    for marker in result.markers.markers:
        if marker.marker_id in reference_ids:
            colour = (70, 210, 90)
        elif marker.marker_id in orientation_ids:
            colour = (0, 165, 255)
        else:
            colour = (50, 50, 230)
        points = np.rint(marker.corners_px).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [points], True, colour, 2, cv2.LINE_AA)
        for point in points.reshape(-1, 2):
            cv2.circle(canvas, tuple(point), 4, colour, -1, cv2.LINE_AA)
        centre = tuple(np.rint(marker.centre_px).astype(int))
        cv2.putText(
            canvas,
            str(marker.marker_id),
            (centre[0] - 14, centre[1] + 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            colour,
            2,
            cv2.LINE_AA,
        )
    return canvas


def _grid_overlay(image: np.ndarray, result: LocalizationResult) -> np.ndarray:
    canvas = image.copy()
    for unit in result.units:
        if unit.polygon_px is None:
            continue
        colour = (60, 210, 80) if unit.status == "success" else (0, 140, 255)
        points = np.rint(unit.polygon_px).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [points], True, colour, 3, cv2.LINE_AA)
        centre = tuple(np.rint(unit.polygon_px.mean(axis=0)).astype(int))
        cv2.putText(
            canvas,
            unit.unit_id.upper(),
            (centre[0] - 38, centre[1] + 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (240, 240, 240),
            2,
            cv2.LINE_AA,
        )
    return canvas


def save_artifacts(
    result: LocalizationResult,
    output_dir: Path,
    original_image: np.ndarray,
    board_image: np.ndarray,
    pose: GridPose,
) -> None:
    """Write review images, nine ROI files and a JSON summary."""

    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_dir / "original_synthetic_camera.png"), original_image)
    cv2.imwrite(str(output_dir / "synthetic_global_board.png"), board_image)
    cv2.imwrite(
        str(output_dir / "detected_markers.png"),
        _marker_overlay(original_image, result),
    )
    if result.registration.registered_image is not None:
        cv2.imwrite(
            str(output_dir / "registered.png"), result.registration.registered_image
        )
        cv2.imwrite(
            str(output_dir / "grid_rois.png"),
            _grid_overlay(result.registration.registered_image, result),
        )
    for unit in result.units:
        if unit.image is None:
            continue
        unit_dir = output_dir / "units" / unit.unit_id
        unit_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(unit_dir / "roi.png"), unit.image)

    payload = result.to_dict()
    payload["synthetic_truth"] = {
        "origin_x_mm": pose.origin_x_mm,
        "origin_y_mm": pose.origin_y_mm,
        "rotation_deg": pose.rotation_deg,
    }
    (output_dir / "results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("Vision/data/results/localization_demo"),
    )
    parser.add_argument("--origin-x", type=float, default=114.0)
    parser.add_argument("--origin-y", type=float, default=80.0)
    parser.add_argument("--rotation", type=float, default=4.0)
    args = parser.parse_args()

    config = VisionConfig()
    pose = GridPose(args.origin_x, args.origin_y, args.rotation)
    scene = generate_synthetic_scene(config, pose)
    result = analyze_frame(scene.image, config)
    save_artifacts(result, args.output, scene.image, scene.board_image, pose)

    summary = {
        "status": result.status,
        "detected_marker_ids": list(result.markers.detected_ids),
        "rotation_deg": result.grid.rotation_deg,
        "origin_mm": result.grid.origin_mm,
        "reprojection_error_px": result.registration.reprojection_error_px,
        "units": {unit.unit_id: unit.status for unit in result.units},
        "output": str(args.output),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
