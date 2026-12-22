//! The image operations the board fit needs, in pure Rust.
//!
//! Each one reimplements the OpenCV call the reference (`boardfit.py`) made,
//! with the same conventions, so the port can be checked against it number
//! for number: INTER_AREA's cell table, `GaussianBlur`'s kernel-size rule and
//! REFLECT_101 border, and `warpPerspective`'s WARP_INVERSE_MAP with a
//! constant border. tests/checkerboard_opencv.rs holds them to OpenCV 5.1's
//! output (float warps there use unrounded coordinates, as these do).

use nalgebra::Matrix3;
use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

/// A single-channel float image, `(rows, cols)`.
pub type Img = Array2<f32>;

/// `cvRound`: round half to even, as `lrint` does.
pub(crate) fn cv_round(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// One source index and its weight in a destination cell.
type Tap = (usize, f32);

/// OpenCV's `computeResizeAreaTab`: the source taps of each destination cell
/// along one axis, for a cell `scale` source pixels wide.
fn area_tab(ssize: usize, dsize: usize, scale: f64) -> Vec<Vec<Tap>> {
    let s = ssize as i64;
    (0..dsize)
        .map(|dx| {
            let fsx1 = dx as f64 * scale;
            let fsx2 = fsx1 + scale;
            let cell = scale.min(ssize as f64 - fsx1);
            let sx2 = (fsx2.floor() as i64).min(s - 1);
            let sx1 = (fsx1.ceil() as i64).min(sx2);
            let mut taps = Vec::new();
            if sx1 as f64 - fsx1 > 1e-3 {
                taps.push(((sx1 - 1) as usize, ((sx1 as f64 - fsx1) / cell) as f32));
            }
            for sx in sx1..sx2 {
                taps.push((sx as usize, (1.0 / cell) as f32));
            }
            if fsx2 - sx2 as f64 > 1e-3 {
                let a = (fsx2 - sx2 as f64).min(1.0).min(cell) / cell;
                taps.push((sx2 as usize, a as f32));
            }
            taps
        })
        .collect()
}

/// `cv2.resize(src, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)`
/// for a shrink (`scale < 1`): the output is `round(size * scale)` and each
/// output pixel is the area-weighted mean of the `1/scale`-wide cell it covers.
pub fn resize_area(src: ArrayView2<f32>, scale: f64) -> Img {
    let (h, w) = src.dim();
    let dw = cv_round(w as f64 * scale).max(1) as usize;
    let dh = cv_round(h as f64 * scale).max(1) as usize;
    let tx = area_tab(w, dw, 1.0 / scale);
    let ty = area_tab(h, dh, 1.0 / scale);
    // Horizontal pass over every source row, then vertical; rows in parallel.
    let mut horiz = Array2::<f64>::zeros((h, dw));
    horiz
        .as_slice_mut()
        .expect("fresh array")
        .par_chunks_mut(dw)
        .enumerate()
        .for_each(|(y, hr)| {
            let row = src.row(y);
            for (dx, taps) in tx.iter().enumerate() {
                hr[dx] = taps.iter().map(|&(sx, a)| row[sx] as f64 * a as f64).sum();
            }
        });
    let mut out = Img::zeros((dh, dw));
    out.as_slice_mut()
        .expect("fresh array")
        .par_chunks_mut(dw)
        .zip(ty.par_iter())
        .for_each(|(o, taps)| {
            for &(sy, a) in taps {
                let hr = horiz.row(sy);
                for dx in 0..dw {
                    o[dx] += (hr[dx] * a as f64) as f32;
                }
            }
        });
    out
}

/// The uint8 form: an INTER_AREA shrink of a uint8 image comes back uint8,
/// so each output is rounded to the nearest integer.
pub fn resize_area_u8(src: ArrayView2<u8>, scale: f64) -> Img {
    resize_area(src.mapv(|v| v as f32).view(), scale)
        .mapv(|v| v.round_ties_even().clamp(0.0, 255.0))
}

/// `getGaussianKernel(n, sigma)`: the fixed small kernels when `sigma <= 0`
/// and `n <= 7`, otherwise the sampled Gaussian, normalised.
fn gaussian_kernel(n: usize, sigma: f64) -> Vec<f64> {
    const SMALL: [&[f64]; 4] = [
        &[1.0],
        &[0.25, 0.5, 0.25],
        &[0.0625, 0.25, 0.375, 0.25, 0.0625],
        &[
            0.03125, 0.109375, 0.21875, 0.28125, 0.21875, 0.109375, 0.03125,
        ],
    ];
    if n % 2 == 1 && n <= 7 && sigma <= 0.0 {
        return SMALL[n / 2].to_vec();
    }
    let sig = if sigma > 0.0 {
        sigma
    } else {
        ((n as f64 - 1.0) * 0.5 - 1.0) * 0.3 + 0.8
    };
    let s2 = -0.5 / (sig * sig);
    let k: Vec<f64> = (0..n)
        .map(|i| {
            let x = i as f64 - (n as f64 - 1.0) * 0.5;
            (s2 * x * x).exp()
        })
        .collect();
    let sum: f64 = k.iter().sum();
    k.into_iter().map(|v| v / sum).collect()
}

/// REFLECT_101 index (`gfedcb|abcdefgh|gfedcba`).
#[inline]
fn reflect101(i: isize, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    let n = n as isize;
    let mut i = i;
    loop {
        if i < 0 {
            i = -i;
        } else if i >= n {
            i = 2 * n - 2 - i;
        } else {
            return i as usize;
        }
    }
}

/// Separable correlation with kernels `kx` (along a row) and `ky` (down a
/// column), REFLECT_101 border: `sepFilter2D` / `GaussianBlur` / `filter2D`.
pub fn sep_filter(src: ArrayView2<f32>, kx: &[f64], ky: &[f64]) -> Img {
    let (h, w) = src.dim();
    let rx = (kx.len() / 2) as isize;
    let ry = (ky.len() / 2) as isize;
    let mut tmp = Array2::<f64>::zeros((h, w));
    tmp.as_slice_mut()
        .expect("fresh array")
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, trow)| {
            let row = src.row(y);
            for x in 0..w {
                let mut acc = 0.0;
                for (i, &k) in kx.iter().enumerate() {
                    if k != 0.0 {
                        acc += k * row[reflect101(x as isize + i as isize - rx, w)] as f64;
                    }
                }
                trow[x] = acc;
            }
        });
    let mut out = Img::zeros((h, w));
    out.as_slice_mut()
        .expect("fresh array")
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, o)| {
            for (i, &k) in ky.iter().enumerate() {
                if k == 0.0 {
                    continue;
                }
                let t = tmp.row(reflect101(y as isize + i as isize - ry, h));
                for x in 0..w {
                    o[x] += (k * t[x]) as f32;
                }
            }
        });
    out
}

/// `cv2.GaussianBlur(src, (0, 0), sigma)` on a float image: kernel size
/// `cvRound(sigma * 8 + 1) | 1`.
pub fn gaussian_blur(src: ArrayView2<f32>, sigma: f64) -> Img {
    let n = (cv_round(sigma * 8.0 + 1.0) | 1) as usize;
    let k = gaussian_kernel(n, sigma);
    sep_filter(src, &k, &k)
}

/// `cv2.GaussianBlur(src, (n, n), 0)`: the kernel-size form ECC uses.
pub fn gaussian_blur_ksize(src: ArrayView2<f32>, n: usize) -> Img {
    if n <= 1 {
        return src.to_owned();
    }
    let k = gaussian_kernel(n, 0.0);
    sep_filter(src, &k, &k)
}

/// Sample `src` at `(x, y)` bilinearly; a neighbour outside the image reads
/// `border` (so a NaN border poisons any pixel that touches the edge, as in
/// OpenCV, even at zero weight).
#[inline]
pub fn sample_bilinear(src: &ArrayView2<f32>, x: f64, y: f64, border: f32) -> f32 {
    let (h, w) = src.dim();
    let x0 = x.floor();
    let y0 = y.floor();
    let ax = (x - x0) as f32;
    let ay = (y - y0) as f32;
    let (xi, yi) = (x0 as i64, y0 as i64);
    let get = |yy: i64, xx: i64| -> f32 {
        if xx >= 0 && yy >= 0 && (xx as usize) < w && (yy as usize) < h {
            src[[yy as usize, xx as usize]]
        } else {
            border
        }
    };
    if xi >= 0 && yi >= 0 && ((xi + 1) as usize) < w && ((yi + 1) as usize) < h {
        let (xu, yu) = (xi as usize, yi as usize);
        let v00 = src[[yu, xu]];
        let v01 = src[[yu, xu + 1]];
        let v10 = src[[yu + 1, xu]];
        let v11 = src[[yu + 1, xu + 1]];
        return (v00 * (1.0 - ax) + v01 * ax) * (1.0 - ay) + (v10 * (1.0 - ax) + v11 * ax) * ay;
    }
    if xi + 1 < 0 || yi + 1 < 0 || xi >= w as i64 || yi >= h as i64 {
        return border;
    }
    (get(yi, xi) * (1.0 - ax) + get(yi, xi + 1) * ax) * (1.0 - ay)
        + (get(yi + 1, xi) * (1.0 - ax) + get(yi + 1, xi + 1) * ax) * ay
}

/// Map a destination pixel through `m` (destination -> source).
#[inline]
fn map_point(m: &Matrix3<f64>, x: f64, y: f64) -> (f64, f64) {
    let wz = m[(2, 0)] * x + m[(2, 1)] * y + m[(2, 2)];
    let wz = if wz != 0.0 { 1.0 / wz } else { 0.0 };
    (
        (m[(0, 0)] * x + m[(0, 1)] * y + m[(0, 2)]) * wz,
        (m[(1, 0)] * x + m[(1, 1)] * y + m[(1, 2)]) * wz,
    )
}

/// `cv2.warpPerspective(src, m, (w, h), INTER_LINEAR | WARP_INVERSE_MAP,
/// BORDER_CONSTANT, border)`: `m` maps destination pixels to source pixels.
pub fn warp_inverse(
    src: ArrayView2<f32>,
    m: &Matrix3<f64>,
    w: usize,
    h: usize,
    border: f32,
) -> Img {
    let mut out = Img::zeros((h, w));
    for y in 0..h {
        for x in 0..w {
            let (sx, sy) = map_point(m, x as f64, y as f64);
            out[[y, x]] = sample_bilinear(&src, sx, sy, border);
        }
    }
    out
}

/// Nearest-neighbour form of [`warp_inverse`] for 0/1 masks (border 0).
pub fn warp_inverse_nearest(
    src: ArrayView2<u8>,
    m: &Matrix3<f64>,
    w: usize,
    h: usize,
) -> Array2<u8> {
    let (sh, sw) = src.dim();
    let mut out = Array2::<u8>::zeros((h, w));
    for y in 0..h {
        for x in 0..w {
            let (sx, sy) = map_point(m, x as f64, y as f64);
            let (xi, yi) = (cv_round(sx), cv_round(sy));
            if xi >= 0 && yi >= 0 && (xi as usize) < sw && (yi as usize) < sh {
                out[[y, x]] = src[[yi as usize, xi as usize]];
            }
        }
    }
    out
}

/// `cv2.warpAffine(src, m[:2], (w, h))` with a forward map (source ->
/// destination), border 0.
pub fn warp_forward(src: ArrayView2<f32>, m: &Matrix3<f64>, w: usize, h: usize) -> Img {
    let inv = m.try_inverse().unwrap_or_else(Matrix3::zeros);
    warp_inverse(src, &inv, w, h, 0.0)
}

/// `cv2.copyMakeBorder(..., BORDER_REPLICATE)` of the window `[y0, y1) x [x0, x1)`
/// of `src`, where the window may extend past the image: outside pixels copy
/// the nearest edge pixel.
pub fn crop_replicate(src: ArrayView2<f32>, x0: i64, y0: i64, x1: i64, y1: i64) -> Img {
    let (h, w) = src.dim();
    let (ow, oh) = ((x1 - x0).max(0) as usize, (y1 - y0).max(0) as usize);
    let mut out = Img::zeros((oh, ow));
    for y in 0..oh {
        let sy = (y0 + y as i64).clamp(0, h as i64 - 1) as usize;
        for x in 0..ow {
            let sx = (x0 + x as i64).clamp(0, w as i64 - 1) as usize;
            out[[y, x]] = src[[sy, sx]];
        }
    }
    out
}

/// Pad by `p` on every side with a constant.
pub fn pad_constant(src: ArrayView2<f32>, p: usize, value: f32) -> Img {
    let (h, w) = src.dim();
    let mut out = Img::from_elem((h + 2 * p, w + 2 * p), value);
    out.slice_mut(ndarray::s![p..p + h, p..p + w]).assign(&src);
    out
}

/// `cv2.rotate(src, ROTATE_90_CLOCKWISE)`.
pub fn rotate90_cw(src: ArrayView2<f32>) -> Img {
    let (h, w) = src.dim();
    Img::from_shape_fn((w, h), |(r, c)| src[[h - 1 - c, r]])
}

/// Median of the values (mean of the middle two for an even count), as
/// `np.median`; NaNs are skipped, so this is also `np.nanmedian`. `None` when
/// there are no finite values.
pub fn nan_median(values: impl IntoIterator<Item = f64>) -> Option<f64> {
    let mut v: Vec<f64> = values.into_iter().filter(|x| !x.is_nan()).collect();
    if v.is_empty() {
        return None;
    }
    let n = v.len();
    let mid = n / 2;
    let (_, hi, _) = v.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let hi = *hi;
    if n % 2 == 1 {
        return Some(hi);
    }
    let lo = v[..mid].iter().copied().fold(f64::NEG_INFINITY, f64::max);
    Some(0.5 * (lo + hi))
}

/// Project points through a homography, `cv2.perspectiveTransform`.
pub fn project(h: &Matrix3<f64>, x: f64, y: f64) -> [f64; 2] {
    let wz = h[(2, 0)] * x + h[(2, 1)] * y + h[(2, 2)];
    [
        (h[(0, 0)] * x + h[(0, 1)] * y + h[(0, 2)]) / wz,
        (h[(1, 0)] * x + h[(1, 1)] * y + h[(1, 2)]) / wz,
    ]
}

/// `cv2.isContourConvex` for a closed polygon: every turn the same strict
/// direction (a straight or zero-length edge counts as not convex).
pub fn is_convex(q: &[[f64; 2]]) -> bool {
    let n = q.len();
    let mut orientation = 0u8;
    for i in 0..n {
        let a = q[(i + n - 1) % n];
        let b = q[i];
        let c = q[(i + 1) % n];
        let (dx0, dy0) = (b[0] - a[0], b[1] - a[1]);
        let (dx, dy) = (c[0] - b[0], c[1] - b[1]);
        let (dxdy0, dydx0) = (dx * dy0, dy * dx0);
        orientation |= if dydx0 > dxdy0 {
            1
        } else if dydx0 < dxdy0 {
            2
        } else {
            3
        };
        if orientation == 3 {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn area_resize_integer_factor_is_block_mean() {
        let src = Img::from_shape_fn((8, 8), |(r, c)| (r * 8 + c) as f32);
        let out = resize_area(src.view(), 0.25);
        assert_eq!(out.dim(), (2, 2));
        // Block (0..4, 0..4): mean of r*8+c = 1.5*8 + 1.5.
        assert!((out[[0, 0]] - 13.5).abs() < 1e-5);
        assert!((out[[1, 1]] - (5.5 * 8.0 + 5.5)).abs() < 1e-5);
    }

    #[test]
    fn area_resize_fractional_keeps_mean_of_constant() {
        let src = Img::from_elem((30, 41), 3.0);
        let out = resize_area(src.view(), 0.37);
        assert_eq!(
            out.dim(),
            (
                cv_round(30.0 * 0.37) as usize,
                cv_round(41.0 * 0.37) as usize
            )
        );
        for v in out.iter() {
            assert!((v - 3.0).abs() < 1e-4, "{v}");
        }
    }

    #[test]
    fn gaussian_kernel_size_rule_matches_opencv() {
        // sigma 1 -> 9 taps, 1.2 -> 11.
        assert_eq!((cv_round(1.0 * 8.0 + 1.0) | 1), 9);
        assert_eq!((cv_round(1.2 * 8.0 + 1.0) | 1), 11);
        let k = gaussian_kernel(9, 1.0);
        assert!((k.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(k[4] > k[3] && (k[3] - k[5]).abs() < 1e-15);
    }

    #[test]
    fn reflect101_border() {
        assert_eq!(reflect101(-1, 5), 1);
        assert_eq!(reflect101(-2, 5), 2);
        assert_eq!(reflect101(5, 5), 3);
        assert_eq!(reflect101(6, 5), 2);
    }

    #[test]
    fn warp_identity_and_nan_border() {
        let src = array![[1.0f32, 2.0], [3.0, 4.0]];
        let id = Matrix3::identity();
        let out = warp_inverse(src.view(), &id, 2, 2, f32::NAN);
        // The last row/column touches the outside neighbour, which is NaN.
        assert_eq!(out[[0, 0]], 1.0);
        assert!(out[[1, 1]].is_nan());
        let half = Matrix3::new(1.0, 0.0, 0.5, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
        let out = warp_inverse(src.view(), &half, 1, 1, 0.0);
        assert!((out[[0, 0]] - 1.5).abs() < 1e-6);
    }

    #[test]
    fn rotate_cw() {
        let src = array![[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let r = rotate90_cw(src.view());
        assert_eq!(r, array![[4.0f32, 1.0], [5.0, 2.0], [6.0, 3.0]]);
    }

    #[test]
    fn median_even_and_odd() {
        assert_eq!(nan_median([3.0, 1.0, 2.0]), Some(2.0));
        assert_eq!(nan_median([4.0, 1.0, f64::NAN, 2.0, 3.0]), Some(2.5));
        assert_eq!(nan_median([f64::NAN]), None);
    }

    #[test]
    fn convexity() {
        assert!(is_convex(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]));
        assert!(!is_convex(&[
            [0.0, 0.0],
            [1.0, 1.0],
            [1.0, 0.0],
            [0.0, 1.0]
        ]));
    }
}
