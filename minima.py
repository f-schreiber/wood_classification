"""Find the gray-value minima (dark gaps between the laser dots) along an image axis.

Usage:
    from minima import find_minima
    columns = find_minima("path/to/image.jpg", axis="x")
    rows = find_minima("path/to/image.jpg", axis="y")
"""

import numpy as np

from profiles import gray_profile, runs


def find_minima(image, axis):
    """Return the positions of the gray-value minima along axis ("x" or "y").

    image is an image array or a path to one. Along x the result holds
    column indices, along y row indices.

    The gray profile is split at the midpoint between its dark and bright
    levels; each stretch below that line is one dip, and its lowest point is
    the minimum. Stretches touching either end of the profile are incomplete
    dips (or the image border) and are skipped.
    """
    profile = gray_profile(image, axis)
    lo, hi = np.percentile(profile, [5, 95])
    starts, ends = runs(profile < (lo + hi) / 2)
    minima = [s + np.argmin(profile[s:e]) for s, e in zip(starts, ends)
              if s > 0 and e < profile.size]
    return np.array(minima, dtype=int)
