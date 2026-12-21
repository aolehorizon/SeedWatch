"""Deterministic synthetic scenes for developing the localization pipeline.

The renderer models the planned setup: one overhead camera, a fixed global
area with four reference markers, and a rigid 3x3 seedling tray carrying two
orientation markers. It is a software test fixture, not evidence of real-world
segmentation accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import GridPose, VisionConfig


@dataclass(frozen=True)
class CameraModel:
    """Simple pinhole-style plane-to-image projection represented by a quad."""

    width_px: int = 1280
    height_px: int = 960
    board_quad_px: tuple[tuple[float, float], ...] = (
        (110.0, 70.0),
        (1190.0, 95.0),
        (1140.0, 900.0),
        (70.0, 880.0),
    )


@dataclass
class SyntheticScene:
    """Rendered camera frame and the distortion-free global board."""

    image: np.ndarray
    board_image: np.ndarray
    pose: GridPose
    board_to_camera: np.ndarray
    camera_to_board: np.ndarray


def _polygon(points: np.ndarray) -> np.ndarray:
    return np.rint(points).astype(np.int32).reshape(-1, 1, 2)


def _draw_seedlings(
    board: np.ndarray, centre_px: tuple[float, float], rotation_deg: float, scale_px: float
) -> None:
    """Draw a deterministic rosette-like cluster inside one pot."""

    centre = np.asarray(centre_px, dtype=np.float64)
    theta = np.deg2rad(rotation_deg)
    cosine, sine = np.cos(theta), np.sin(theta)
    rotation = np.array([[cosine, -sine], [sine, cosine]])
    colours = (
        (35, 120, 40),
        (45, 145, 50),
        (35, 160, 60),
        (55, 135, 45),
        (40, 150, 55),
        (50, 165, 45),
    )
    leaf_angles = (-155.0, -115.0, -75.0, -35.0, 15.0, 75.0)
    for index, angle_deg in enumerate(leaf_angles):
        angle = np.deg2rad(angle_deg)
        local_direction = np.array([np.cos(angle), np.sin(angle)])
        direction = rotation @ local_direction
        leaf_centre = centre + direction * scale_px * (0.16 + 0.03 * (index % 3))
        cv2.ellipse(
            board,
            tuple(np.rint(leaf_centre).astype(int)),
            (max(8, int(scale_px * 0.22)), max(5, int(scale_px * 0.095))),
            angle_deg + rotation_deg,
            0,
            360,
            colours[index],
            thickness=-1,
            lineType=cv2.LINE_AA,
        )
    cv2.circle(
        board,
        tuple(np.rint(centre).astype(int)),
        max(4, int(scale_px * 0.09)),
        (30, 125, 45),
        thickness=-1,
        lineType=cv2.LINE_AA,
    )


def _marker_tile(
    dictionary: cv2.aruco.Dictionary,
    marker_id: int,
    size_px: int,
    rotation_deg: float,
) -> np.ndarray:
    """Render one marker with white quiet zone, rotated as a rigid tile."""

    marker = cv2.aruco.generateImageMarker(dictionary, marker_id, size_px)
    padding = max(8, size_px // 6)
    tile = np.full(
        (size_px + 2 * padding, size_px + 2 * padding), 255, dtype=np.uint8
    )
    tile[padding : padding + size_px, padding : padding + size_px] = marker
    if abs(rotation_deg) > 1e-8:
        height, width = tile.shape
        matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), rotation_deg, 1.0)
        cosine = abs(matrix[0, 0])
        sine = abs(matrix[0, 1])
        new_width = int(np.ceil(height * sine + width * cosine)) + 4
        new_height = int(np.ceil(height * cosine + width * sine)) + 4
        matrix[0, 2] += new_width / 2.0 - width / 2.0
        matrix[1, 2] += new_height / 2.0 - height / 2.0
        tile = cv2.warpAffine(
            tile,
            matrix,
            (new_width, new_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255,
        )
    return cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)


def _paste_centred(
    board: np.ndarray, tile: np.ndarray, centre: tuple[float, float]
) -> None:
    height, width = tile.shape[:2]
    left = int(round(centre[0] - width / 2.0))
    top = int(round(centre[1] - height / 2.0))
    board_height, board_width = board.shape[:2]
    x0, y0 = max(0, left), max(0, top)
    x1, y1 = min(board_width, left + width), min(board_height, top + height)
    if x0 >= x1 or y0 >= y1:
        return
    board[y0:y1, x0:x1] = tile[y0 - top : y1 - top, x0 - left : x1 - left]


def generate_synthetic_scene(
    config: VisionConfig | None = None,
    pose: GridPose | None = None,
    camera: CameraModel | None = None,
) -> SyntheticScene:
    """Render a camera frame containing the rigid 3x3 synthetic seedling tray."""

    if config is None:
        config = VisionConfig()
    if pose is None:
        pose = GridPose()
    if camera is None:
        camera = CameraModel()

    ppm = config.pixels_per_mm
    canvas_width, canvas_height = config.global_size_px
    board = np.full((canvas_height, canvas_width, 3), (225, 229, 229), dtype=np.uint8)
    # A subtle frame makes the rectified experimental area easy to inspect.
    cv2.rectangle(
        board,
        (int(8 * ppm), int(8 * ppm)),
        (canvas_width - int(8 * ppm), canvas_height - int(8 * ppm)),
        (188, 194, 194),
        thickness=max(1, int(ppm)),
    )

    theta = np.deg2rad(pose.rotation_deg)
    cosine, sine = np.cos(theta), np.sin(theta)
    rotation = np.array([[cosine, -sine], [sine, cosine]], dtype=np.float64)
    origin = np.array([pose.origin_x_mm, pose.origin_y_mm], dtype=np.float64)
    half = config.pot_size_mm / 2.0
    local_offsets = np.array(
        [(-half, -half), (half, -half), (half, half), (-half, half)],
        dtype=np.float64,
    )

    for row in range(config.rows):
        for col in range(config.cols):
            centre_local = np.array(
                [
                    col * config.pitch_mm + half,
                    row * config.pitch_mm + half,
                ],
                dtype=np.float64,
            )
            polygon_mm = origin + (local_offsets + centre_local) @ rotation.T
            polygon_px = _polygon(polygon_mm * ppm)
            cv2.fillConvexPoly(board, polygon_px, (51, 65, 76), lineType=cv2.LINE_AA)
            cv2.polylines(
                board,
                [polygon_px],
                isClosed=True,
                color=(159, 169, 170),
                thickness=max(2, int(round(1.5 * ppm))),
                lineType=cv2.LINE_AA,
            )
            # Inner rim separates the pot wall from the soil surface.
            inner_scale = 0.91
            inner_mm = origin + ((local_offsets * inner_scale) + centre_local) @ rotation.T
            cv2.polylines(
                board,
                [_polygon(inner_mm * ppm)],
                isClosed=True,
                color=(103, 116, 122),
                thickness=max(1, int(ppm)),
                lineType=cv2.LINE_AA,
            )
            centre_global = origin + rotation @ centre_local
            _draw_seedlings(
                board,
                tuple(centre_global * ppm),
                pose.rotation_deg,
                config.pot_size_mm * ppm,
            )

    dictionary_id = getattr(cv2.aruco, config.dictionary_name)
    dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
    reference_size_px = int(round(config.reference_marker_size_mm * ppm))
    for marker_id, centre_mm in zip(
        config.reference_marker_ids, config.reference_marker_centers_mm, strict=True
    ):
        tile = _marker_tile(dictionary, marker_id, reference_size_px, 0.0)
        _paste_centred(board, tile, tuple(np.asarray(centre_mm) * ppm))

    orientation_size_px = int(round(config.orientation_marker_size_mm * ppm))
    for marker_id, centre_local in zip(
        config.orientation_marker_ids,
        config.orientation_marker_local_centers_mm,
        strict=True,
    ):
        centre_global = origin + rotation @ np.asarray(centre_local, dtype=np.float64)
        # OpenCV's positive angle is counter-clockwise; GridPose is clockwise.
        tile = _marker_tile(
            dictionary, marker_id, orientation_size_px, -pose.rotation_deg
        )
        _paste_centred(board, tile, tuple(centre_global * ppm))

    board_corners = np.array(
        [(0, 0), (canvas_width, 0), (canvas_width, canvas_height), (0, canvas_height)],
        dtype=np.float32,
    )
    camera_corners = np.asarray(camera.board_quad_px, dtype=np.float32)
    board_to_camera = cv2.getPerspectiveTransform(board_corners, camera_corners)
    camera_to_board = np.linalg.inv(board_to_camera)
    camera_image = cv2.warpPerspective(
        board,
        board_to_camera,
        (camera.width_px, camera.height_px),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(35, 39, 42),
    )
    return SyntheticScene(
        image=camera_image,
        board_image=board,
        pose=pose,
        board_to_camera=board_to_camera,
        camera_to_board=camera_to_board,
    )
