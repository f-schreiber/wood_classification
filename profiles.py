"""Grayscale profiles of an image: sums of gray values along one image axis.

A profile along x has one entry per image column (the column's gray values
summed over all rows); a profile along y has one entry per image row.

Usage:
    from profiles import gray_profile, plot_gray_profile
    profile = gray_profile(image, axis="x")
    profile, out_path = plot_gray_profile("path/to/image.png", axis="x")
"""

from datetime import datetime
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Plots are written here, named by creation timestamp.
DEBUG_DIR = Path(__file__).resolve().parent / "debug"

# A profile along x sums over the rows (numpy axis 0); along y over the columns (axis 1).
SUM_AXIS = {"x": 0, "y": 1}


def load_image(image):
    """Return image unchanged if it is an array, otherwise read it from that path."""
    if isinstance(image, np.ndarray):
        return image
    loaded = cv2.imread(str(image))
    if loaded is None:
        raise FileNotFoundError(f"Could not read image: {image}")
    return loaded


def gray_profile(image, axis):
    """Return the summed grayscale values (0..255) along the given axis ("x" or "y")."""
    gray = cv2.cvtColor(load_image(image), cv2.COLOR_BGR2GRAY)
    # Use int64 so large images cannot overflow the sum.
    return gray.astype(np.int64).sum(axis=SUM_AXIS[axis])


def runs(mask):
    """Return (starts, ends) of the runs of True values in a 1D mask; ends are exclusive."""
    edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)


def plot_gray_profile(image_path, axis):
    """Save a line plot of the gray profile along axis to debug/<timestamp>.png.

    Returns (profile, out_path).
    """
    profile = gray_profile(image_path, axis)

    unit = "column" if axis == "x" else "row"
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(np.arange(profile.size), profile, linewidth=1)
    ax.set_title(f"Gray profile along {axis}: {Path(image_path).name}")
    ax.set_xlabel(f"{axis} (pixel {unit})")
    ax.set_ylabel("sum of gray values")
    ax.set_xlim(0, profile.size - 1)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    DEBUG_DIR.mkdir(exist_ok=True)
    out_path = DEBUG_DIR / f"{datetime.now():%Y%m%d_%H%M%S_%f}.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return profile, out_path
