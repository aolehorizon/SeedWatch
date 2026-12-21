from pathlib import Path

import cv2
import numpy as np
import plantcv


def load_image(image_path: str) -> np.ndarray:
    """
    Load an image from disk.

    Args:
        image_path: Path to the image file.

    Returns:
        Image in OpenCV BGR format.

    Raises:
        FileNotFoundError: If the image does not exist.
        ValueError: If the image cannot be decoded.
    """
    path = Path(image_path)

    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    image = cv2.imread(str(path))

    if image is None:
        raise ValueError(f"Unable to decode image: {path}")

    return image