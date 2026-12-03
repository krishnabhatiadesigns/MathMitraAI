import numpy as np


def normalize_formula_polarity(gray_image: np.ndarray) -> np.ndarray:
    if gray_image.ndim != 2 or not gray_image.size:
        raise ValueError("UniMERNet expects a non-empty grayscale image.")

    border = np.concatenate(
        (
            gray_image[0],
            gray_image[-1],
            gray_image[:, 0],
            gray_image[:, -1],
        )
    )
    if float(np.median(border)) < 127:
        return 255 - gray_image
    return gray_image.copy()
