"""fit_board: the Rust board fit through its Python wrapper.

The algorithm is pinned by the Rust unit tests and by the parity run against
the Python reference recorded in the PR; these check the glue: units (board
metres in, metres out), corner indexing, the None contract and input
validation.
"""
# pylint: disable=import-error
import cv2
import numpy as np
import pytest

from fishsense_core.board_fit import CALIB_IO_18X25_30MM, Board, fit_board

PPM_RENDER = 4.0  # px per mm of the rendered sheet


def _sheet(board: Board) -> tuple[np.ndarray, np.ndarray]:
    """The sheet rendered at PPM_RENDER, and its pixel -> board-mm map."""
    x0, y0, x1, y1 = (v * 1000 for v in board.sheet_m)
    sq = board.square_m * 1000
    w, h = round((x1 - x0) * PPM_RENDER), round((y1 - y0) * PPM_RENDER)
    u = x0 + (np.arange(w) + 0.5) / PPM_RENDER
    v = y0 + (np.arange(h) + 0.5) / PPM_RENDER
    xx, yy = np.meshgrid(u, v)
    in_sq = (xx >= -sq) & (xx < board.cols * sq) & (yy >= -sq) & (yy < board.rows * sq)
    dark = in_sq & ((np.floor(xx / sq) + np.floor(yy / sq)) % 2 == 0)
    t = np.array(
        [[1 / PPM_RENDER, 0, x0 + 0.5 / PPM_RENDER], [0, 1 / PPM_RENDER, y0 + 0.5 / PPM_RENDER], [0, 0, 1]]
    )
    return np.where(dark, 0.0, 1.0).astype(np.float32), t


def _frame(board: Board, h_mm: np.ndarray, size=(1200, 900)) -> np.ndarray:
    """The board seen through `h_mm` (board mm -> px), low contrast, noisy."""
    sheet, t = _sheet(board)
    img = cv2.warpPerspective(
        sheet, h_mm @ t, size, flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=0.35
    )
    img = cv2.GaussianBlur(img, (0, 0), 1.0)
    noise = np.random.default_rng(0).normal(0.0, 1.0, img.shape)
    return np.clip(100 + 120 * (img - 0.35) + noise, 0, 255).astype(np.uint8)


TRUTH_MM = np.array([[0.82, 0.08, 250.0], [-0.06, 0.80, 200.0], [2e-5, 1e-5, 1.0]])


def _project(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    q = np.c_[pts, np.ones(len(pts))] @ h.T
    return q[:, :2] / q[:, 2:]


@pytest.fixture(scope="module")
def fitted():
    return fit_board(_frame(CALIB_IO_18X25_30MM, TRUTH_MM))


def test_finds_every_corner_to_a_fraction_of_a_pixel(fitted):
    assert fitted is not None
    assert len(fitted.image_points) >= 400
    truth = _project(TRUTH_MM, fitted.body_points * 1000)
    err = np.linalg.norm(fitted.image_points - truth, axis=1)
    assert err.max() < 0.3, err.max()
    assert fitted.anchored
    assert fitted.specificity > 0.64


def test_points_are_index_aligned_in_metres(fitted):
    rc = fitted.rows_cols
    np.testing.assert_allclose(fitted.body_points, rc[:, ::-1] * 0.030)
    assert rc[:, 0].max() <= 16 and rc[:, 1].max() <= 23
    # Corner (0, 0) is the board's own: up-left of it is the dark square.
    k = np.flatnonzero((rc[:, 0] == 0) & (rc[:, 1] == 0))
    np.testing.assert_allclose(fitted.image_points[k[0]], _project(TRUTH_MM, np.zeros((1, 2)))[0], atol=0.3)


def test_homography_is_in_metres(fitted):
    got = _project(fitted.homography, fitted.body_points)
    assert np.median(np.linalg.norm(got - fitted.image_points, axis=1)) < 1.0


def test_no_board_is_none():
    rng = np.random.default_rng(1)
    img = cv2.GaussianBlur(rng.integers(60, 200, (600, 800), dtype=np.uint8), (0, 0), 3)
    assert fit_board(img) is None


def test_precise_init_in_metres_is_used():
    img = _frame(CALIB_IO_18X25_30MM, TRUTH_MM)
    h_m = TRUTH_MM @ np.diag([1000.0, 1000.0, 1.0])
    res = fit_board(img, inits=[("given", h_m)])
    assert res is not None
    # Whichever init wins (they converge to the same pose), the corners agree.
    truth = _project(TRUTH_MM, res.body_points * 1000)
    assert np.linalg.norm(res.image_points - truth, axis=1).max() < 0.3


def test_malformed_init_is_a_value_error():
    with pytest.raises(ValueError, match="3x3"):
        fit_board(np.zeros((100, 100), dtype=np.uint8), inits=[("bad", np.eye(2))])


def test_rejects_non_uint8():
    with pytest.raises(TypeError):
        fit_board(np.zeros((100, 100), dtype=np.float32))


def test_bgr_frame_fits_as_its_grey(fitted):
    """A camera frame as cv2.imread returns it: converted to grey first, so
    a BGR copy of the grey frame fits to exactly the same corners."""
    grey = _frame(CALIB_IO_18X25_30MM, TRUTH_MM)
    res = fit_board(np.dstack([grey] * 3))
    assert res is not None
    np.testing.assert_array_equal(res.rows_cols, fitted.rows_cols)
    np.testing.assert_array_equal(res.image_points, fitted.image_points)


def test_a_pose_with_no_corners_is_none(monkeypatch):
    """A pose can clear specificity while every corner patch fails; that is
    no board for calibration, not a BoardFit of empty arrays."""
    board = CALIB_IO_18X25_30MM
    n = board.rows * board.cols
    stub = {
        "rejected": False,
        "ok": [False] * n,
        "points": [[0.0, 0.0]] * n,
        "homography": np.eye(3),
        "specificity": 0.9,
        "local_corr": [-1.0] * n,
        "anchored": False,
        "visible": np.zeros((board.rows + 2, board.cols + 2), bool),
        "init": "stub",
    }

    class _Native:  # pylint: disable=too-few-public-methods
        @staticmethod
        def fit_board(*_args):
            return stub

    monkeypatch.setattr("fishsense_core.board_fit._native_checkerboard", _Native)
    assert fit_board(np.zeros((100, 100), np.uint8)) is None
