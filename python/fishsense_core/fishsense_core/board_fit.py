"""Checkerboard corners by fitting the known board to the image.

Ported (into Rust, ``fishsense_core._native.checkerboard``) from
``2026-12-20_checkerboard_calibration/scripts/boardfit.py``, pass 3 of that
study. Where :func:`fishsense_core.checkerboard.detect_checkerboard` asks
OpenCV to find corners bottom-up, this renders the board it was told about and
aligns that model to the photo: locate it, align the whole sheet
coarse-to-fine, resolve the lattice (whole-square shifts and 90° turns) with
the sheet's margins, then refine every corner by a masked patch fit that grows
outward from trusted seeds, and finally shift each onto the visible edge
crossing. See the Rust module docs (``checkerboard::boardfit``) for the steps.

On FSL-07's laser-calibration capture (calib.io 18 x 25, 30 mm, 2025-01-29,
Scripps Pier, 23 frames) the study's reference found the board from its own
locators on 16 frames (002-017; in 018-023 the board is not visible, and
001, a board larger than the frame, needs a prior pose passed as an init),
where OpenCV's ``findChessboardCornersSB`` found it on none of the 15 camera
JPEGs evaluated and 1 of the 15 raw frames. Against a shared-distortion
calibration constraint its corners score 0.24 px rms, against 0.51 px for an
OpenCV-based pipeline and 0.75-0.98 px for ``cornerSubPix``. Without its one
addition (below) this Rust port reproduced the reference on 9 of those frames:
the same verdict and the same accepted corners on every frame, positions
within 0.004 px median and 0.05 px p95. Three deliberate fixes to the
reference: a pose whose one-square-shifted model is mostly
off the frame is not scored, where the reference's off-frame sentinel (-1)
inflated its checker specificity above real boards'; and a pose whose sheet is
stretched more than 4:1 against the board's own aspect is discarded as
implausible (on a faint crop of 016 the port's diverged ECC otherwise kept
such a sliver, which OpenCV's happened to push past the reference's size
check); and the numbering is checked against the margin (below).

The addition: each corner's patch fit is checked for pixels the board cannot
explain (glare, a hand, a cable, the surface's reflection) and refit without
them. The reference masked whole squares only, and a printed-light square under
glare passes as visible, so occluders pulled nearby corners up to 1.7 px. On
synthetic boards with known corners the refit takes glare from 1.71 to 0.36 px
worst and a hand over the edge from 0.77 to 0.35 px, and leaves a clean board
exactly as it was. On the 9 real frames it moves the corners next to
occluders, so the port now agrees with the reference to 0.0004-0.03 px median
rather than 0.004.

The numbering check: a board turned 180° and shifted one square lands every
square on one of its own shade, and only the white margin tells it from the
printed numbering. The reference numbered 002 that way and an ORF decode of
003 fooled the port the same way, both reporting ``anchored``. After the
corners are found, the margin is read beyond each edge, at full resolution
and placed by the corners themselves (so lens distortion does not move it off
the sheet); a numbering it contradicts is moved onto the printed squares and
the corners refitted, kept only if that is a plausible board that loses no
corner and the margin then agrees (else the original fit stands, unanchored).
On the 9 frames it renumbers 002 alone.

**Which image.** Pass the frame in the geometry you will calibrate in. For
camera intrinsics that is the *unrectified* frame; the camera's in-camera
JPEGs are distortion-corrected and cropped, so a JPEG calibration does not
transfer to the raw (ORF, 4014 x 3016) pipeline. This is the opposite of
``detect_checkerboard``, which feeds ``solvePnP`` with zero distortion and so
must see the rectified frame.

**Indices.** Corner ``(row, col)`` is board-intrinsic: row 0 is the row next
to the sheet's top margin, and the square up-left of corner (0, 0) is dark,
both read off the board's margins. When the margins cannot be read on both
axes (the board is larger than the frame, or an edge is lost in the surface)
``anchored`` is False and the indices are only relative, which calibration
tolerates: a whole-square offset only changes the pose.

**Cost.** Seconds to tens of seconds per 12-megapixel frame on a laptop CPU,
spread over all cores; this is a calibration step, run once per capture, not
per measurement.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# pylint: disable=import-error,no-name-in-module
from fishsense_core._native import checkerboard as _native_checkerboard
from fishsense_core.checkerboard import _to_grayscale


@dataclass(frozen=True)
class Board:
    """A printed checkerboard.

    `cols` x `rows` interior corners, `square_m` the square side, and
    `sheet_m` the sheet's edges ``(x0, y0, x1, y1)`` in board coordinates:
    metres from interior corner (0, 0), x along a row of `cols` corners, y down
    a column. The squares run one past the interior corners on every side.
    """

    cols: int
    rows: int
    square_m: float
    sheet_m: tuple[float, float, float, float]


#: calib.io 18 x 25 squares, 30 mm (24 x 17 interior corners), as used for
#: FSL-07's laser calibration. Margins measured off the frames: ~27 mm at the
#: sides, 34 mm under the bottom row (the calib.io text strip), 28 mm on top.
CALIB_IO_18X25_30MM = Board(
    cols=24,
    rows=17,
    square_m=0.030,
    sheet_m=(-0.057, -0.058, 0.747, 0.544),
)


@dataclass(frozen=True)
class BoardFit:  # pylint: disable=too-many-instance-attributes
    """An accepted board and its corners.

    `image_points`, `body_points` and `rows_cols` are index-aligned and hold
    only the corners that were measured and passed every check: pixels,
    board metres, and each corner's ``(row, col)``. `homography` maps board
    metres to pixels (the whole-sheet fit, before per-corner refinement).
    """

    image_points: np.ndarray
    body_points: np.ndarray
    rows_cols: np.ndarray
    homography: np.ndarray
    specificity: float
    local_corr: np.ndarray
    anchored: bool
    visible: np.ndarray
    init: str


def fit_board(
    image: np.ndarray,
    board: Board = CALIB_IO_18X25_30MM,
    *,
    inits: list[tuple[str, np.ndarray]] | None = None,
) -> BoardFit | None:
    """Find `board` in `image` and return its measured corners.

    `image` is uint8, grey, BGR or BGRA. `inits` are optional precise poses
    (label, 3 x 3 homography from board **metres** to pixels), e.g. from
    another detector; they are tried along with the built-in locators and win
    ties.

    Returns None when there is no board: no plausible pose, or the best one
    is no more like a checkerboard than the same board shifted one square
    (checker specificity under 0.2; real boards score 0.64-1.8), or
    a pose was accepted but not one corner passed its checks.

    Raises:
        TypeError: The image is not uint8.
        ValueError: The image is not grey, BGR or BGRA, or is under 64 px.
    """
    gray = np.ascontiguousarray(_to_grayscale(image))
    mm = 1000.0
    to_mm = np.diag([1.0 / mm, 1.0 / mm, 1.0])
    native_inits = []
    for label, h in inits or []:
        h = np.asarray(h, dtype=np.float64)
        if h.shape != (3, 3):
            raise ValueError(f"init {label!r}: homography must be 3x3, got {h.shape}")
        native_inits.append((label, h @ to_mm))
    res = _native_checkerboard.fit_board(
        gray,
        board.cols,
        board.rows,
        board.square_m * mm,
        [v * mm for v in board.sheet_m],
        native_inits,
    )
    if res is None or res["rejected"]:
        return None
    ok = np.asarray(res["ok"], dtype=bool)
    if not ok.any():
        return None
    k = np.flatnonzero(ok)
    rows_cols = np.stack([k // board.cols, k % board.cols], axis=1)
    body_points = rows_cols[:, ::-1].astype(np.float64) * board.square_m
    return BoardFit(
        image_points=np.asarray(res["points"], dtype=np.float64)[ok],
        body_points=body_points,
        rows_cols=rows_cols,
        homography=np.asarray(res["homography"]) @ np.diag([mm, mm, 1.0]),
        specificity=float(res["specificity"]),
        local_corr=np.asarray(res["local_corr"])[ok],
        anchored=bool(res["anchored"]),
        visible=np.asarray(res["visible"], dtype=bool),
        init=str(res["init"]),
    )
