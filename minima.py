"""Gray profiles of an image and the minima (dark gaps between the laser dots) in them.

A gray profile sums the gray values along one image axis: along x it has one
entry per image column (summed over all rows), along y one entry per image row.

Usage:
    from minima import find_minima, get_start_end, load_image
    image = load_image("path/to/image.jpg")
    columns = find_minima(image, axis="x")
    rows = find_minima(image, axis="y")
"""

import cv2
import numpy as np

# A profile along x sums over the rows (numpy axis 0); along y over the columns (axis 1).
SUM_AXIS = {"x": 0, "y": 1}


def load_image(path):
    """Read the image at path as a BGR array."""
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def get_start_end(mask):
    """Return (starts, ends) of the runs of True values in a 1D mask; ends are exclusive."""
    edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    return np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)


def find_minima(image, axis):
    """Return the positions of the gray-value minima along axis ("x" or "y").

    image is a BGR image array. Along x the result holds column indices,
    along y row indices.

    The gray profile is split at the midpoint between its dark and bright
    levels; each stretch below that line is one dip, and its lowest point is
    the minimum. Stretches touching either end of the profile are incomplete
    dips (or the image border) and are skipped.
    """
    # Sum the gray values (0..255); int64 so large images cannot overflow the sum.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    profile = gray.astype(np.int64).sum(axis=SUM_AXIS[axis])
    lo, hi = np.percentile(profile, [5, 95])
    starts, ends = get_start_end(profile < (lo + hi) / 2)
    minima = [s + np.argmin(profile[s:e]) for s, e in zip(starts, ends)
              if s > 0 and e < profile.size]
    return np.array(minima, dtype=int)
