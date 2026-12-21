from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import pytest

from Vision.calibration.image_registration import register_image
from Vision.calibration.marker_detector import detect_markers
from Vision.config import GridPose, VisionConfig
from Vision.exceptions import InvalidConfigError
from Vision.layout.roi_generator import generate_rois
from Vision.pipeline import analyze_frame
from Vision.schemas import GridResult
from Vision.synthetic import generate_synthetic_scene


@pytest.fixture(scope="module")
def config() -> VisionConfig:
    return VisionConfig()


@pytest.fixture(scope="module")
def default_scene(config: VisionConfig):
    return generate_synthetic_scene(config, GridPose())


def test_synthetic_scene_detects_all_configured_markers(default_scene, config) -> None:
    markers = detect_markers(default_scene.image, config)
    expected_ids = tuple(
        sorted((*config.reference_marker_ids, *config.orientation_marker_ids))
    )
    assert tuple(marker.marker_id for marker in markers) == expected_ids
    for marker in markers:
        assert marker.corners_px.shape == (4, 2)
        assert np.all(np.isfinite(marker.corners_px))


def test_registration_survives_one_missing_reference_marker(
    default_scene, config: VisionConfig
) -> None:
    markers = detect_markers(default_scene.image, config)
    without_second = tuple(marker for marker in markers if marker.marker_id != 2)
    result = register_image(default_scene.image, without_second, config)
    assert result.status == "success"
    assert result.detected_markers == (1, 3, 4)
    assert result.missing_markers == (2,)
    assert "reference_marker_missing" in result.warnings
    assert result.registered_image is not None
    assert result.registered_image.shape[:2] == config.global_size_px[::-1]


def test_registration_fails_with_only_one_reference_marker(
    default_scene, config: VisionConfig
) -> None:
    markers = detect_markers(default_scene.image, config)
    only_one = tuple(marker for marker in markers if marker.marker_id == 1)
    result = register_image(default_scene.image, only_one, config)
    assert result.status == "failed"
    assert result.homography is None
    assert result.registered_image is None
    assert "insufficient_reference_markers" in result.warnings


@pytest.mark.parametrize(
    ("pose", "expected_rotation"),
    [
        (GridPose(110.0, 76.0, 0.0), 0.0),
        (GridPose(114.0, 80.0, 4.0), 4.0),
        (GridPose(116.0, 84.0, -3.0), -3.0),
    ],
)
def test_pipeline_recovers_pose_and_nine_rois(
    config: VisionConfig, pose: GridPose, expected_rotation: float
) -> None:
    scene = generate_synthetic_scene(config, pose)
    result = analyze_frame(scene.image, config)

    assert result.status == "success"
    assert result.registration.status == "success"
    assert result.registration.reprojection_error_px is not None
    assert result.registration.reprojection_error_px < config.max_registration_error_px
    assert result.grid.status == "success"
    assert result.grid.rotation_deg == pytest.approx(expected_rotation, abs=0.3)
    assert result.grid.origin_mm is not None
    assert result.grid.origin_mm == pytest.approx(
        (pose.origin_x_mm, pose.origin_y_mm), abs=0.8
    )

    assert len(result.units) == 9
    assert [unit.unit_id for unit in result.units] == [
        f"unit_{index:02d}" for index in range(1, 10)
    ]
    for index, unit in enumerate(result.units):
        assert unit.row == index // 3
        assert unit.col == index % 3
        assert unit.status == "success"
        assert unit.image is not None
        assert unit.image.shape == (config.roi_size_px, config.roi_size_px, 3)
        assert unit.image.std() > 10.0

    summary = result.to_dict()
    assert summary["status"] == "success"
    assert summary["grid"]["orientation_marker_ids"] == [10, 11]
    assert len(summary["units"]) == 9


def test_out_of_bounds_roi_fails_without_fake_image(config: VisionConfig) -> None:
    registered = np.zeros(
        (config.global_size_px[1], config.global_size_px[0], 3), dtype=np.uint8
    )
    grid = GridResult(
        status="success",
        orientation_marker_ids=(10, 11),
        rotation_deg=0.0,
        origin_mm=(-20.0, 76.0),
        rotation_matrix=np.eye(2, dtype=np.float64),
    )
    units = generate_rois(registered, grid, config)
    failed = [unit for unit in units if unit.status == "failed"]
    successful = [unit for unit in units if unit.status == "success"]
    assert {unit.unit_id for unit in failed} == {"unit_01", "unit_04", "unit_07"}
    assert all("roi_out_of_bounds" in unit.warnings for unit in failed)
    assert all(unit.image is None for unit in failed)
    assert len(successful) == 6
    assert all(unit.image is not None for unit in successful)


def test_invalid_dictionary_is_rejected() -> None:
    with pytest.raises(InvalidConfigError, match="Unknown ArUco dictionary"):
        replace(VisionConfig(), dictionary_name="NOT_A_DICTIONARY")


def test_duplicate_marker_ids_are_rejected() -> None:
    with pytest.raises(InvalidConfigError, match="must be unique"):
        replace(VisionConfig(), orientation_marker_ids=(1, 11))
