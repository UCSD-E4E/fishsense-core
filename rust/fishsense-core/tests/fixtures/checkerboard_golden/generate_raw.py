"""Raw-frame fixtures for checkerboard_golden.rs: FSL-07 ORFs as the pipeline sees them.

Decoded with fishsense-core's own decode_linear_stage (the unrectified sensor-coordinate
frame board_fit.py asks callers to pass), then luminance, a 0.1-99.9 percentile stretch
and gamma 1/2.2: exactly 2026-12-20_checkerboard_calibration/scripts/decode_raw.py, whose
output this reproduces byte for byte. Run with fishsense-core's venv, from this directory:

    ../../../../../python/fishsense_core/.venv/bin/python -I generate_raw.py

The expected corners are the study's raw fits (out5/raw/corners), each correctly numbered:
- raw_p1290003: the whole frame, stored as JPEG quality 90 (2 MB; the lossless PNG is
  6 MB). From its own locators the reference numbers this board turned 180 degrees and
  one column over, with anchored=True (PR #118 review), and so did the port; the study's
  fit started from the in-camera JPEG's pose, which is right. The JPEG copy reproduces the
  misnumbering exactly (391 corners, anchored), so it pins the fix.
- raw_p1290016_far: a lossless crop around the far, faint board (14 px squares).
"""

import json
from pathlib import Path

import cv2
import numpy as np
from fishsense_core.image.decode import DecodeConfig, decode_linear_stage

ORF = Path("/home/chris/mnt/fishsense_data/2025.01.29.FishSense NIWC.Scripps Pier/ED-00/Laser Calibration")
STUDY = Path("/home/chris/Repos/school/e4e/fishsense/2026-12-20_checkerboard_calibration/out5/raw/corners")
CASES = {
    # name: (frame, crop (x0, y0, x1, y1) or None for the whole frame, format)
    "raw_p1290003": ("P1290003", None, "jpg"),
    "raw_p1290016_far": ("P1290016", (1331, 974, 2654, 2208), "png"),
}


def decode(frame: str) -> np.ndarray:
    bgr = decode_linear_stage(ORF / f"{frame}.ORF", DecodeConfig()).astype(np.float32)
    y = bgr @ np.array([0.114, 0.587, 0.299], np.float32)
    lo, hi = np.percentile(y, [0.1, 99.9])
    g = np.clip((y - lo) / (hi - lo), 0, 1) ** (1 / 2.2)
    return (g * 255 + 0.5).astype(np.uint8)


for name, (frame, crop, fmt) in CASES.items():
    g = decode(frame)
    x0, y0 = (0, 0) if crop is None else crop[:2]
    if crop is not None:
        g = g[crop[1]:crop[3], crop[0]:crop[2]]
    params = [cv2.IMWRITE_JPEG_QUALITY, 90] if fmt == "jpg" else [cv2.IMWRITE_PNG_COMPRESSION, 9]
    cv2.imwrite(f"{name}.{fmt}", g, params)
    z = np.load(STUDY / f"{frame}.npz")
    pts = np.full((17 * 24, 2), np.nan)
    ok = np.zeros(17 * 24, np.uint8)
    for (r, c), p in zip(z["rc"], z["pts"]):
        pts[r * 24 + c] = p - (x0, y0)
        ok[r * 24 + c] = 1
    np.save(f"{name}_points.npy", pts)
    np.save(f"{name}_ok.npy", ok)
    with open(f"{name}.json", "w") as f:
        json.dump({"frame": frame, "crop": crop, "format": fmt, "anchored": bool(z["anchored"]),
                   "source": f"study out5/raw/corners/{frame}.npz"}, f)
        f.write("\n")
    print(name, g.shape, int(ok.sum()))
