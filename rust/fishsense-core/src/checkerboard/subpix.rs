//! `cv2.cornerSubPix` for one corner, zero zone off.
//!
//! Iterates `q <- (sum G)^-1 sum G p` over a Gaussian-weighted
//! `(2 win + 1)^2` window, where `G` is the structure tensor of the gradient
//! at each pixel `p`: the point where every gradient in the window is
//! orthogonal to the line from it, i.e. the crossing of the edges.

use ndarray::ArrayView2;

/// `getRectSubPix`-style bilinear read with edge replication.
#[inline]
fn sample(img: &ArrayView2<u8>, x: f64, y: f64) -> f64 {
    let (h, w) = img.dim();
    let x0 = x.floor();
    let y0 = y.floor();
    let (ax, ay) = (x - x0, y - y0);
    let cx = |v: f64| v.clamp(0.0, (w - 1) as f64) as usize;
    let cy = |v: f64| v.clamp(0.0, (h - 1) as f64) as usize;
    let (xa, xb, ya, yb) = (cx(x0), cx(x0 + 1.0), cy(y0), cy(y0 + 1.0));
    let g = |yy: usize, xx: usize| img[[yy, xx]] as f64;
    (g(ya, xa) * (1.0 - ax) + g(ya, xb) * ax) * (1.0 - ay)
        + (g(yb, xa) * (1.0 - ax) + g(yb, xb) * ax) * ay
}

/// Refine `start` (x, y) with a `win`-half-width window; at most `max_iter`
/// iterations, stopping when a step moves less than `eps` px. A result more
/// than `win` from the start reverts to the start, as in OpenCV.
pub fn corner_subpix(
    img: ArrayView2<u8>,
    start: [f64; 2],
    win: usize,
    max_iter: usize,
    eps: f64,
) -> [f64; 2] {
    let (h, w) = img.dim();
    let n = 2 * win + 1;
    let weights: Vec<f64> = (0..n)
        .map(|i| {
            let t = (i as f64 - win as f64) / win as f64;
            (-t * t).exp()
        })
        .collect();
    let max_iter = max_iter.clamp(1, 100);
    let eps2 = eps * eps;
    let inside = |p: [f64; 2]| p[0] >= 0.0 && p[1] >= 0.0 && p[0] < w as f64 && p[1] < h as f64;
    let mut c = start;
    let mut buf = vec![0f64; (n + 2) * (n + 2)];
    for _ in 0..max_iter {
        // (n + 2)^2 patch centred on c, so each window pixel has neighbours.
        let ox = c[0] - (n + 1) as f64 * 0.5;
        let oy = c[1] - (n + 1) as f64 * 0.5;
        for i in 0..n + 2 {
            for j in 0..n + 2 {
                buf[i * (n + 2) + j] = sample(&img, ox + j as f64, oy + i as f64);
            }
        }
        let (mut a, mut b, mut cc, mut bb1, mut bb2) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for i in 0..n {
            let py = i as f64 - win as f64;
            for j in 0..n {
                let m = weights[i] * weights[j];
                let at = |di: isize, dj: isize| {
                    buf[((i as isize + 1 + di) as usize) * (n + 2) + (j as isize + 1 + dj) as usize]
                };
                let tgx = at(0, 1) - at(0, -1);
                let tgy = at(1, 0) - at(-1, 0);
                let (gxx, gxy, gyy) = (tgx * tgx * m, tgx * tgy * m, tgy * tgy * m);
                let px = j as f64 - win as f64;
                a += gxx;
                b += gxy;
                cc += gyy;
                bb1 += gxx * px + gxy * py;
                bb2 += gxy * px + gyy * py;
            }
        }
        let det = a * cc - b * b;
        if det.abs() <= f64::EPSILON * f64::EPSILON {
            break;
        }
        let s = 1.0 / det;
        let next = [
            c[0] + cc * s * bb1 - b * s * bb2,
            c[1] - b * s * bb1 + a * s * bb2,
        ];
        let err = (next[0] - c[0]).powi(2) + (next[1] - c[1]).powi(2);
        if !inside(next) {
            break;
        }
        c = next;
        if err <= eps2 {
            break;
        }
    }
    if (c[0] - start[0]).abs() > win as f64 || (c[1] - start[1]).abs() > win as f64 {
        return start;
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn finds_a_blurred_checker_crossing() {
        // Four squares meeting at (40.3, 37.6), area-sampled so the edges are
        // sub-pixel accurate.
        let (cx, cy) = (40.3, 37.6);
        let ss = 8;
        let img = Array2::<u8>::from_shape_fn((80, 80), |(y, x)| {
            let mut acc = 0.0;
            for a in 0..ss {
                for b in 0..ss {
                    let u = x as f64 + (b as f64 + 0.5) / ss as f64 - 0.5;
                    let v = y as f64 + (a as f64 + 0.5) / ss as f64 - 0.5;
                    acc += f64::from(u8::from((u < cx) == (v < cy)));
                }
            }
            (40.0 + 160.0 * acc / (ss * ss) as f64).round() as u8
        });
        let c = corner_subpix(img.view(), [38.0, 39.0], 8, 100, 1e-4);
        assert!(
            (c[0] - cx).abs() < 0.05 && (c[1] - cy).abs() < 0.05,
            "{c:?}"
        );
    }
}
