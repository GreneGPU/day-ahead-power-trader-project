"""Ships in satellite photos: where they are and how long."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage

BLOCK = 10  # pixels: the water around a ship is judged in blocks of 100 metres
BRIGHTER = 400  # than the water around it, in the image's own units (10,000 is a perfect white)


def _large(blocks: np.ndarray) -> np.ndarray:
    return np.repeat(np.repeat(blocks, BLOCK, 0), BLOCK, 1)


def find_ships(image: np.ndarray, smallest: int = 8) -> pd.DataFrame:
    """Bright objects on open water in a near-infrared image with 10 m pixels, where water is almost black."""
    size = image.shape[0] // BLOCK
    image = image[:size * BLOCK, :size * BLOCK].astype(np.int32)
    blocks = np.median(image.reshape(size, BLOCK, size, BLOCK).swapaxes(1, 2).reshape(size, size, -1), axis=2)
    around = ndimage.median_filter(blocks, 9)
    if not (blocks > 0).any():
        return pd.DataFrame(columns=["row", "column", "length", "width"])
    dry, _ = ndimage.label(blocks > np.percentile(blocks[blocks > 0], 1) + 700)
    land = (np.bincount(dry.ravel())[dry] > 60) & (dry > 0)
    shore = ndimage.binary_dilation(land, iterations=4) | ndimage.binary_dilation(blocks == 0, iterations=3)
    cloudy = ndimage.uniform_filter((blocks - around > 60).astype(float), 9)  # share of the nearest 900 metres
    extra = image - _large(around)
    objects, _ = ndimage.label((extra > BRIGHTER) & ~_large(shore), np.ones((3, 3)))
    found = []
    for number, place in enumerate(ndimage.find_objects(objects), 1):
        own = objects[place] == number
        if not smallest <= own.sum() <= 600:
            continue
        light = np.where(own, extra[place], 0)
        row, column = np.nonzero(light > max(BRIGHTER, 0.35 * light.max()))  # the hull without the fainter wake
        if len(row) < 4:
            continue
        middle = np.array([column.mean(), row.mean()])
        points = np.column_stack([column, row]) - middle
        along = points @ np.linalg.eigh(np.cov(points.T))[1][:, 1]
        length = np.ptp(along) + 1
        at = place[0].start + middle[1], place[1].start + middle[0]
        if cloudy[min(int(at[0] / BLOCK), size - 1), min(int(at[1] / BLOCK), size - 1)] <= 0.12:
            found.append((at[0], at[1], 10 * length, 10 * len(row) / length))
    return pd.DataFrame(found, columns=["row", "column", "length", "width"])
