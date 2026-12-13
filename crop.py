"""Crop the raw images to the bright wooden board, found from the gray profiles.

The board is assumed to be axis-aligned. Its left/right edges come from the
profile along x, its top/bottom edges from the profile along y.

Usage:
    from crop import crop_all
    failed = crop_all()
"""

from pathlib import Path
from statistics import NormalDist

import cv2
import numpy as np

from minima import SUM_AXIS, find_minima, get_start_end, load_image

DATA_DIR = Path(__file__).resolve().parent / "data"


def crop_all(raw_dir=DATA_DIR / "raw_data", out_dir=DATA_DIR / "preprocessed_data",
             threshold=0.1, max_gap=50, pattern="*.jpg", width_multiple=37,
             confidence=0.9875):
    """Crop every JPG image under raw_dir to its board and save it under out_dir.

    Only files whose name matches the glob pattern are cropped, e.g. "*_B.jpg".
    The minimum along x nearest the center of the board is used as anchor:
    the board is split into width_multiple-wide column candidates on the grid
    through the anchor, as far out as the board allows. The total brightness
    of the inner candidates is assumed to be normally distributed; the
    leftmost and rightmost candidate are dropped only if a one-sided test
    shows, with the given confidence, that they are darker than that
    distribution. The width stays a multiple of width_multiple.

    The subfolder structure and file names of raw_dir are kept. In each
    profile, entries above threshold * (95th percentile) count as board.
    Runs separated by at most max_gap pixels are joined, since the dark gaps
    between rows of laser dots can dip below the threshold; the longest
    joined run is used so isolated bright specks are ignored.
    Images that cannot be cropped are skipped; returns {path: error message}
    for those.
    """
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    failed = {}
    for path in sorted(raw_dir.rglob(pattern)):
        try:
            image = load_image(path)
            # Gray values (0..255) as int64 so large images cannot overflow the sums.
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.int64)
            bounds = []
            for axis in ("x", "y"):
                profile = gray.sum(axis=SUM_AXIS[axis])
                starts, ends = get_start_end(profile > threshold * np.percentile(profile, 95))
                if starts.size == 0:
                    raise ValueError(f"No board found along {axis}")
                # Drop the boundaries between runs that are only a short gap apart.
                keep = np.concatenate(([True], starts[1:] - ends[:-1] > max_gap))
                starts = starts[keep]
                ends = ends[np.concatenate((keep[1:], [True]))]
                longest = np.argmax(ends - starts)
                bounds.append((starts[longest], ends[longest]))
            (x0, x1), (y0, y1) = bounds

            # Anchor on the minimum nearest the center and cut whole periods to either side.
            minima = find_minima(image[y0:y1, x0:x1], "x")
            if minima.size == 0:
                raise ValueError("No minimum found along x")
            width = x1 - x0
            anchor = minima[np.argmin(np.abs(minima - width / 2))]
            x0, x1 = (x0 + anchor - (anchor // width_multiple) * width_multiple,
                      x0 + anchor + ((width - anchor) // width_multiple) * width_multiple)

            # Total brightness of each column candidate (one width_multiple-wide strip).
            profile = gray[y0:y1, x0:x1].sum(axis=SUM_AXIS["x"])
            strips = profile.reshape(-1, width_multiple).sum(axis=1)
            if strips.size >= 4:
                # Fit a normal distribution to the inner strips and drop each border
                # strip only if it is significantly darker (one-sided lower test).
                inner = strips[1:-1]
                mean, std = inner.mean(), inner.std(ddof=1)
                z_critical = NormalDist().inv_cdf(confidence)
                if strips[-1] < mean - z_critical * std:
                    x1 -= width_multiple
                if strips[0] < mean - z_critical * std:
                    x0 += width_multiple

            out_path = out_dir / path.relative_to(raw_dir)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(out_path), image[y0:y1, x0:x1]):
                raise OSError(f"Could not write image: {out_path}")
        except (OSError, ValueError) as error:
            failed[path] = str(error)
    return failed
