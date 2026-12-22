"""OpenCV's output for each operation checkerboard/ reimplements.

tests/checkerboard_opencv.rs checks the Rust ops against these, called the way
boardfit.py (2026-12-20_checkerboard_calibration) calls them. Regenerate with
any Python that has opencv-python and numpy (the study's venv: OpenCV 5.1.0,
numpy 2.5.5), from this directory:

    python generate.py
"""

import json

import cv2
import numpy as np

rng = np.random.default_rng(20261221)

# A smooth, textured float image in [0, 1]: blurred 12 px checks, a ripple
# and a little noise. Small, so the fixtures stay a few hundred KB.
H, W = 120, 160
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
checks = (((xx // 12) + (yy // 12)) % 2).astype(np.float32)
src = 0.15 + 0.6 * checks + 0.1 * np.sin(xx * 0.21) * np.cos(yy * 0.17)
src = cv2.GaussianBlur(src.astype(np.float32), (0, 0), 1.0)
src = (src + rng.normal(0, 0.01, src.shape)).astype(np.float32)
src_u8 = np.clip(np.rint(src * 255), 0, 255).astype(np.uint8)

out = {"src_f32": src, "src_u8": src_u8}

# INTER_AREA shrinks: a non-integer factor (the locators' scales) and 1/8
# (locate's) on uint8.
out["resize_037"] = cv2.resize(src, None, fx=0.37, fy=0.37, interpolation=cv2.INTER_AREA)
out["resize_u8_0125"] = cv2.resize(src_u8, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA)

# GaussianBlur by sigma (kernel cvRound(8 sigma + 1) | 1) and by size (ECC's).
out["blur_s12"] = cv2.GaussianBlur(src, (0, 0), 1.2)
out["blur_k5"] = cv2.GaussianBlur(src, (5, 5), 0)

# warpPerspective, destination -> source, NaN outside (lattice_disambiguate).
warp_h = np.array([[0.93, 0.12, 14.0], [-0.08, 1.05, 6.0], [2e-4, -3e-4, 1.0]])
out["warp_h"] = warp_h
out["warp"] = cv2.warpPerspective(src, warp_h, (150, 110), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))

# TM_CCOEFF_NORMED, plain (locate) and masked (checker_search).
templ = (src[30:70, 50:100] * 0.8 + 0.05).astype(np.float32)
templ_mask = np.zeros(templ.shape, np.uint8)
cv2.ellipse(templ_mask, (25, 20), (22, 16), 15, 0, 360, 1, -1)
out["templ"], out["templ_mask"] = templ, templ_mask
out["match_plain"] = cv2.matchTemplate(src, templ, cv2.TM_CCOEFF_NORMED)
out["match_masked"] = cv2.matchTemplate(src, templ, cv2.TM_CCOEFF_NORMED, mask=templ_mask)

# findTransformECCWithMask, homography, as ecc_global calls it: the template
# is the image seen through a known homography; start 2-3 px off it.
ecc_true = np.array([[1.04, 0.06, 22.0], [-0.05, 0.97, 18.0], [1e-4, 2e-4, 1.0]])
ecc_templ = cv2.warpPerspective(src, ecc_true, (100, 70), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
ecc_tmask = np.ones(ecc_templ.shape, np.uint8)
ecc_tmask[:12, :20] = 0
ecc_w0 = ecc_true + np.array([[0.0, 0.0, 2.5], [0.0, 0.0, -2.0], [0.0, 0.0, 0.0]])
crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-6)
rho, ecc_w = cv2.findTransformECCWithMask(ecc_templ, src, ecc_tmask, np.ones(src.shape, np.uint8),
                                          ecc_w0.astype(np.float32), cv2.MOTION_HOMOGRAPHY, crit, 1)
out.update(ecc_templ=ecc_templ, ecc_tmask=ecc_tmask, ecc_w0=ecc_w0, ecc_w=ecc_w.astype(np.float64),
           ecc_rho=np.array([rho]))

# cornerSubPix as visible_corner_field calls it, on a blurred uint8 crossing.
cy, cx = 30.3, 29.8
fine = (np.arange(240) + 0.5) / 4 - 0.5  # 4x supersampled pixel coordinates
cross = np.where((fine[None, :] - cx) * (fine[:, None] - cy) > 0, 200.0, 40.0).astype(np.float32)
cross = cv2.GaussianBlur(cv2.resize(cross, (60, 60), interpolation=cv2.INTER_AREA), (0, 0), 1.3)
subpix_img = np.clip(np.rint(cross), 0, 255).astype(np.uint8)
starts = np.array([[29.0, 31.0], [31.2, 29.5], [28.4, 28.9], [30.0, 30.0]], np.float32)
subpix = np.array([cv2.cornerSubPix(subpix_img, s.reshape(1, 1, 2).copy(), (7, 7), (-1, -1),
                                    (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-4))[0, 0]
                   for s in starts], np.float64)
out.update(subpix_img=subpix_img, subpix_starts=starts.astype(np.float64), subpix=subpix)

for name, arr in out.items():
    np.save(f"{name}.npy", arr)
with open("versions.json", "w") as f:
    json.dump({"opencv": cv2.__version__, "numpy": np.__version__}, f)
    f.write("\n")
