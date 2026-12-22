//! The printed board: its geometry, and a renderer for any window of it.
//!
//! Board frame: millimetres, origin at inner corner (row 0, col 0), `x` along
//! the `cols` axis and `y` along the `rows` axis. Corner `(r, c)` sits at
//! `(c * square, r * square)`. The squares run one beyond the inner corners
//! on every side (`cols + 1` by `rows + 1` squares), and the square up-left
//! of corner (0, 0) is dark; the sheet extends past the squares by the
//! margins in [`Board::sheet`].

use nalgebra::Matrix3;
use ndarray::Array2;

use super::imgproc::{Img, cv_round};

/// A checkerboard: inner-corner grid, square size, and the sheet's extent.
#[derive(Clone, Debug, PartialEq)]
pub struct Board {
    /// Inner corners along `x` (one fewer than the squares).
    pub cols: usize,
    /// Inner corners along `y`.
    pub rows: usize,
    /// Square side, mm.
    pub square: f64,
    /// Sheet edges in board mm: `[x0, y0, x1, y1]`.
    pub sheet: [f64; 4],
}

impl Board {
    /// The calib.io 18 x 25 board with 30 mm squares (24 x 17 inner corners)
    /// used for FSL-07's laser calibration. Margins measured off the frames:
    /// ~27 mm at the sides, 34 mm under the bottom row (the calib.io text
    /// strip); the top is taken as 28 mm.
    pub fn calib_io_18x25_30mm() -> Self {
        let (sq, nc, nr) = (30.0, 24usize, 17usize);
        Self {
            cols: nc,
            rows: nr,
            square: sq,
            sheet: [
                -sq - 27.0,
                -sq - 28.0,
                (nc - 1) as f64 * sq + sq + 27.0,
                (nr - 1) as f64 * sq + sq + 34.0,
            ],
        }
    }

    pub fn n_corners(&self) -> usize {
        self.rows * self.cols
    }

    /// Corner `k`'s `(row, col)`, row-major.
    pub fn rc(&self, k: usize) -> (usize, usize) {
        (k / self.cols, k % self.cols)
    }

    /// Corner `k`'s board coordinates, mm.
    pub fn obj(&self, k: usize) -> [f64; 2] {
        let (r, c) = self.rc(k);
        [c as f64 * self.square, r as f64 * self.square]
    }

    /// Centre of the inner-corner grid, mm.
    pub fn center(&self) -> [f64; 2] {
        [
            (self.cols - 1) as f64 * self.square / 2.0,
            (self.rows - 1) as f64 * self.square / 2.0,
        ]
    }

    pub fn sheet_w(&self) -> f64 {
        self.sheet[2] - self.sheet[0]
    }

    pub fn sheet_h(&self) -> f64 {
        self.sheet[3] - self.sheet[1]
    }

    /// The sheet's corners, mm, in order.
    pub fn sheet_quad(&self) -> [[f64; 2]; 4] {
        let [x0, y0, x1, y1] = self.sheet;
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    }
}

/// A rendered window of the board.
pub struct Render {
    /// White 1, dark 0, off-sheet `band` (or 0).
    pub img: Img,
    /// 1 where the pixel lies wholly on the sheet (> 0.99 of it); all ones
    /// when rendered with a band.
    pub mask: Array2<u8>,
    /// Template pixel -> board mm.
    pub t: Matrix3<f64>,
}

/// Per-axis sample means over each pixel's `ss` sub-samples: on the sheet,
/// on the sheet and the squares, and that times the square parity (+1 on
/// even squares).
fn axis_terms(
    lo: f64,
    n: usize,
    ppm: f64,
    ss: usize,
    sheet: (f64, f64),
    squares: (f64, f64),
    sq: f64,
) -> Vec<[f64; 3]> {
    (0..n)
        .map(|p| {
            let mut acc = [0.0; 3];
            for s in 0..ss {
                let u = ((p * ss + s) as f64 + 0.5) / (ss as f64 * ppm) + lo;
                let on = u >= sheet.0 && u < sheet.1;
                let inq = on && u >= squares.0 && u < squares.1;
                let par = if (u / sq).floor().rem_euclid(2.0) == 0.0 {
                    1.0
                } else {
                    -1.0
                };
                acc[0] += f64::from(u8::from(on));
                acc[1] += f64::from(u8::from(inq));
                acc[2] += if inq { par } else { 0.0 };
            }
            acc.map(|v| v / ss as f64)
        })
        .collect()
}

/// Render board region `[x0, x1] x [y0, y1]` (mm) at `ppm` px/mm, each pixel
/// the mean of `ss x ss` point samples (what rendering at `ss` times the
/// size and INTER_AREA-shrinking does). Off-sheet pixels read `band`, or 0
/// with `band = None`, in which case [`Render::mask`] excludes them.
///
/// The pattern is separable: dark = `Q (1 + s_x s_y) / 2` on the squares `Q`
/// with `s = (-1)^floor(u / square)`, the sheet a product of two intervals,
/// so each pixel's mean is a sum of products of per-axis means, exactly.
#[allow(clippy::too_many_arguments)] // the reference's signature: window, scale, band, supersampling
pub fn render(
    board: &Board,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    ppm: f64,
    band: Option<f64>,
    ss: usize,
) -> Render {
    let w = cv_round((x1 - x0) * ppm).max(8) as usize;
    let h = cv_round((y1 - y0) * ppm).max(8) as usize;
    let sq = board.square;
    let [sx0, sy0, sx1, sy1] = board.sheet;
    let ax = axis_terms(
        x0,
        w,
        ppm,
        ss,
        (sx0, sx1),
        (-sq, board.cols as f64 * sq),
        sq,
    );
    let ay = axis_terms(
        y0,
        h,
        ppm,
        ss,
        (sy0, sy1),
        (-sq, board.rows as f64 * sq),
        sq,
    );
    let bv = band.unwrap_or(0.0);
    let img = Img::from_shape_fn((h, w), |(r, c)| {
        let (a, b) = (ax[c], ay[r]);
        let on = a[0] * b[0];
        let dark = 0.5 * (a[1] * b[1] + a[2] * b[2]);
        (on - dark + bv * (1.0 - on)) as f32
    });
    let mask = match band {
        Some(_) => Array2::ones((h, w)),
        None => Array2::from_shape_fn((h, w), |(r, c)| u8::from(ax[c][0] * ay[r][0] > 0.99)),
    };
    let t = Matrix3::new(
        1.0 / ppm,
        0.0,
        x0 + 0.5 / ppm,
        0.0,
        1.0 / ppm,
        y0 + 0.5 / ppm,
        0.0,
        0.0,
        1.0,
    );
    Render { img, mask, t }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calib_io_sheet() {
        let b = Board::calib_io_18x25_30mm();
        assert_eq!(b.sheet, [-57.0, -58.0, 747.0, 544.0]);
        assert_eq!(b.n_corners(), 408);
        assert_eq!(b.obj(25), [30.0, 30.0]);
    }

    /// Brute-force supersampling (the reference's render), for comparison.
    #[allow(clippy::too_many_arguments)]
    fn brute(b: &Board, x0: f64, y0: f64, x1: f64, y1: f64, ppm: f64, band: f64, ss: usize) -> Img {
        let w = cv_round((x1 - x0) * ppm).max(8) as usize;
        let h = cv_round((y1 - y0) * ppm).max(8) as usize;
        let sq = b.square;
        Img::from_shape_fn((h, w), |(r, c)| {
            let mut acc = 0.0;
            for i in 0..ss {
                for j in 0..ss {
                    let u = ((c * ss + j) as f64 + 0.5) / (ss as f64 * ppm) + x0;
                    let v = ((r * ss + i) as f64 + 0.5) / (ss as f64 * ppm) + y0;
                    let on = u >= b.sheet[0] && u < b.sheet[2] && v >= b.sheet[1] && v < b.sheet[3];
                    let inq =
                        u >= -sq && u < b.cols as f64 * sq && v >= -sq && v < b.rows as f64 * sq;
                    let dark = inq && ((u / sq).floor() + (v / sq).floor()).rem_euclid(2.0) == 0.0;
                    acc += if on {
                        if dark { 0.0 } else { 1.0 }
                    } else {
                        band
                    };
                }
            }
            (acc / (ss * ss) as f64) as f32
        })
    }

    #[test]
    fn separable_render_equals_supersampling() {
        let b = Board::calib_io_18x25_30mm();
        for (x0, y0, x1, y1, ppm, band) in [
            (-90.0, -95.0, 60.0, 50.0, 0.37, 0.0),
            (600.0, 400.0, 800.0, 600.0, 0.51, 0.0),
            (-57.0, -58.0, 747.0, 544.0, 0.13, 0.0),
            (-200.0, -150.0, 900.0, 700.0, 0.07, 0.0),
        ] {
            let r = render(&b, x0, y0, x1, y1, ppm, Some(band), 4);
            let want = brute(&b, x0, y0, x1, y1, ppm, band, 4);
            for (a, w) in r.img.iter().zip(want.iter()) {
                assert!((a - w).abs() < 1e-6, "{a} vs {w}");
            }
        }
    }

    #[test]
    fn dark_square_up_left_of_origin() {
        let b = Board::calib_io_18x25_30mm();
        // One px per mm; pixel centre (x0 + c + 0.5) mm.
        let r = render(&b, -30.0, -30.0, 30.0, 30.0, 1.0, None, 1);
        assert_eq!(r.img[[10, 10]], 0.0); // (-19.5, -19.5): dark
        assert_eq!(r.img[[10, 40]], 1.0); // (10.5, -19.5): light
        assert_eq!(r.img[[40, 40]], 0.0); // (10.5, 10.5): dark
    }
}
