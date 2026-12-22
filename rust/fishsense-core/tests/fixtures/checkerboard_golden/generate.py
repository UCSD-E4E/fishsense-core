"""Regenerate the board-fit golden fixtures (not run by the tests).

Each case is a crop of an FSL-07 laser-calibration JPEG (2025-01-29, Scripps
Pier), decoded with OpenCV's IMREAD_GRAYSCALE (libjpeg's Y), saved as a
lossless PNG, and fitted by the reference implementation, boardfit.py from
2026-12-20_checkerboard_calibration (pass 3), from its own locators only,
exactly as the Rust `detect` starts. The Rust test compares against these.

    python -I generate.py <checkerboard_calibration>/scripts <dir of the JPEGs>

Needs numpy and opencv (the study's environment).
"""
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# name -> (frame, x0, y0, x1, y1): the board's bounding box plus a margin.
# 006 needs ~500 px: with 200 px the reference's locators miss the board
# (they find it in the full frame), a framing sensitivity of the locators.
CASES = {
    "p1290006_surface": ("P1290006", 1160, 170, 3420, 1945),
    "p1290016_faint": ("P1290016", 1545, 1185, 2420, 1975),
}


def main(scripts: str, frames: str) -> None:
    sys.path.insert(0, scripts)
    import boardfit as bf  # pylint: disable=import-outside-toplevel,import-error

    for case, (frame, x0, y0, x1, y1) in CASES.items():
        g = cv2.imread(f"{frames}/{frame}.JPG", cv2.IMREAD_GRAYSCALE)[y0:y1, x0:x1]
        png = f"{HERE}/{case}.png"
        cv2.imwrite(png, g)
        g = cv2.imread(png, cv2.IMREAD_GRAYSCALE)
        inits = [(f"loc{i}", h) for i, (_, h) in enumerate(bf.locate(g, k=3))]
        inits += [(f"locchk{i}", h) for i, (_, h) in enumerate(bf.locate_checker(g, k=3))]
        res = bf.fit(g, inits)
        assert res and not res["rejected"], case
        np.save(f"{HERE}/{case}_points.npy", res["pts"].astype(np.float64))
        np.save(f"{HERE}/{case}_ok.npy", res["ok"].astype(np.uint8))
        with open(f"{HERE}/{case}.json", "w", encoding="utf-8") as f:
            json.dump({"frame": frame, "crop": [x0, y0, x1, y1], "init": res["init"],
                       "specificity": float(res["corr"]), "anchored": bool(res["anchored"]),
                       "n_ok": int(res["ok"].sum())}, f, indent=1)
        print(case, res["init"], round(float(res["corr"]), 3), int(res["ok"].sum()))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
