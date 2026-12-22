"""Oil stocks at Cushing, Oklahoma, estimated from the shadows inside its storage tanks.

Crude oil tanks have roofs that float on the oil. The lower the roof, the more of it lies in the shadow of
the tank wall on the side facing the sun. Each tank is cut out of the satellite image, turned so the sun is
always on the same side, and the dark part is measured. Longer shadows from a low sun are divided out.
"""
from __future__ import annotations

import numpy as np

GRID = np.linspace(-2, 2, 17)  # in tank radii; the first axis points towards the sun
_TOWARDS_SUN, _ACROSS = np.meshgrid(GRID, GRID, indexing="ij")
_DISTANCE = np.hypot(_TOWARDS_SUN, _ACROSS)
SHADED_SIDE = (_TOWARDS_SUN >= 0.25) & (_DISTANCE <= 0.85)
LIT_SIDE = (_TOWARDS_SUN <= 0) & (_TOWARDS_SUN >= -0.6) & (np.abs(_ACROSS) <= 0.5)
PIXEL_M = 10.0
PENALTY = 30.0  # ridge penalty, chosen on 2018 to 2022
PUBLISHED_AFTER_DAYS = 5  # a Friday's official stock is published the next Wednesday
MIN_IMAGES = 60


def _bilinear(image: np.ndarray, row: np.ndarray, col: np.ndarray) -> np.ndarray:
    row = np.clip(row, 0, image.shape[0] - 1.001)
    col = np.clip(col, 0, image.shape[1] - 1.001)
    i, j = np.floor(row).astype(int), np.floor(col).astype(int)
    a, b = row - i, col - j
    return ((1 - a) * (1 - b) * image[i, j] + (1 - a) * b * image[i, j + 1]
            + a * (1 - b) * image[i + 1, j] + a * b * image[i + 1, j + 1])


def cut_out_tanks(image: np.ndarray, tanks: np.ndarray, left: float, top: float, sun_azimuth: float,
                  shift: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """One small picture per tank with the sun always on the same side. ``tanks`` holds x, y and diameter in metres."""
    angle = np.radians(sun_azimuth)
    radius = tanks[:, 2][:, None, None] / 2
    x = tanks[:, 0][:, None, None] + radius * (_TOWARDS_SUN * np.sin(angle) + _ACROSS * np.cos(angle))
    y = tanks[:, 1][:, None, None] + radius * (_TOWARDS_SUN * np.cos(angle) - _ACROSS * np.sin(angle))
    return _bilinear(image, (top - y) / PIXEL_M - 0.5 + shift[0], (x - left) / PIXEL_M - 0.5 + shift[1])


def shadow_depth(pictures: np.ndarray, sun_zenith: float) -> np.ndarray:
    """How far down the roof sits, up to a scale that differs between tanks: higher means emptier."""
    shaded = pictures[:, SHADED_SIDE].mean(axis=1)
    lit = pictures[:, LIT_SIDE].mean(axis=1)
    return np.clip(1 - shaded / np.maximum(lit, 300), -0.5, 1) / np.tan(np.radians(sun_zenith))


def roof_brightness(pictures: np.ndarray) -> np.ndarray:
    return pictures[:, LIT_SIDE].mean(axis=1)


def hide_missing_tanks(depth: np.ndarray, brightness: np.ndarray, dimmest: float = 0.45) -> np.ndarray:
    """Empty the measurements from before a tank was built or while it was being rebuilt: bare ground is dark."""
    return np.where(brightness < dimmest * np.median(brightness[-60:], axis=0), np.nan, depth)


def image_shift(image: np.ndarray, reference: np.ndarray) -> tuple[float, float]:
    """How many pixels (rows, columns) the image lies from the reference, from their cross-correlation."""
    def detail(a: np.ndarray) -> np.ndarray:
        a = np.nan_to_num(np.clip(a, 0, 5000))
        slope = np.pad(a, ((1, 1), (1, 1)), mode="edge")
        return np.clip(4 * a - slope[:-2, 1:-1] - slope[2:, 1:-1] - slope[1:-1, :-2] - slope[1:-1, 2:], -3000, 3000)

    match = np.fft.irfft2(np.fft.rfft2(detail(image)) * np.conj(np.fft.rfft2(detail(reference))), s=image.shape)
    peak = np.unravel_index(match.argmax(), match.shape)
    shift = []
    for axis in (0, 1):
        before, after = list(peak), list(peak)
        before[axis] = (peak[axis] - 1) % match.shape[axis]
        after[axis] = (peak[axis] + 1) % match.shape[axis]
        low, mid, high = match[tuple(before)], match[peak], match[tuple(after)]
        size = match.shape[axis]
        position = peak[axis] + 0.5 * (low - high) / (low - 2 * mid + high)
        shift.append(float((position + size / 2) % size - size / 2))
    return shift[0], shift[1]


def _inputs(depth: np.ndarray, zenith: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Each tank against its own usual shadow, plus the sun's height. Scales come from the training images only."""
    seen = np.isfinite(depth[train]).sum(axis=0) >= 20
    depth = np.where(seen, depth, 0.0)  # a tank with too little history says nothing yet
    middle = np.nanmedian(depth[train], axis=0)
    spread = 1.48 * np.nanmedian(np.abs(depth[train] - middle), axis=0) + 1e-6
    tan = np.tan(np.radians(zenith))
    sun = np.column_stack([tan, tan**2])
    sun = 3 * (sun - sun[train].mean(axis=0)) / sun[train].std(axis=0)
    return np.column_stack([np.nan_to_num(np.clip((depth - middle) / spread, -3, 3)), sun])


def fit_predict(depth: np.ndarray, zenith: np.ndarray, stock: np.ndarray, train: np.ndarray, target: np.ndarray,
                penalty: float = PENALTY) -> np.ndarray:
    """Ridge regression from every tank's shadow to the total stock, fitted on ``train`` and applied to ``target``."""
    x = _inputs(depth, zenith, train)
    centre, average = x[train].mean(axis=0), stock[train].mean()
    a = x[train] - centre
    weights = np.linalg.solve(a @ a.T + penalty * np.eye(len(a)), stock[train] - average)
    return average + (x[target] - centre) @ (a.T @ weights)


def estimate_as_known(days: np.ndarray, depth: np.ndarray, zenith: np.ndarray, stock: np.ndarray,
                      stock_days: np.ndarray, first_day: float) -> np.ndarray:
    """For every image from ``first_day``: an estimate that only uses stock figures published before it."""
    result = np.full(len(days), np.nan)
    for i in np.flatnonzero(days >= first_day):
        train = stock_days + PUBLISHED_AFTER_DAYS < days[i]
        if train.sum() >= MIN_IMAGES:
            result[i] = fit_predict(depth, zenith, stock, train, np.array([i]))[0]
    return result


def score(estimate: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    miss = estimate - actual
    return {"images": int(len(miss)), "miss": float(np.abs(miss).mean()), "bias": float(miss.mean()),
            "correlation": float(np.corrcoef(estimate, actual)[0, 1]) if np.std(estimate) > 0 else 0.0}
