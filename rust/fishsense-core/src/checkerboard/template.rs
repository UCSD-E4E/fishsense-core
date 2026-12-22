//! `cv2.matchTemplate(..., TM_CCOEFF_NORMED[, mask])` by FFT.
//!
//! The score at each offset is the Pearson correlation between the template
//! and the image window, over the template's mask (all of it when there is
//! none). With `I` the image, `M` the 0/1 mask, `T' = M (T - mean_M T)` and
//! `n = sum M`, that is
//!
//! ```text
//! r = corr(I, T') / ( ||T'|| sqrt(corr(I^2, M) - corr(I, M)^2 / n) )
//! ```
//!
//! — OpenCV's masked formula, with three cross-correlations, each one an FFT
//! product. An image is transformed once ([`ImageSpectrum`]) and matched
//! against many templates, which is how the board search uses it.
//!
//! Departure from OpenCV's *masked* path, which has no guard: a window whose
//! variance is at rounding level (a constant region, such as the padding the
//! whole-image search adds) scores 0, by the rule OpenCV's unmasked path
//! applies, instead of a ratio of two rounding errors.

use std::sync::Arc;

use ndarray::{Array2, ArrayView2};
use rustfft::num_complex::Complex64;
use rustfft::{Fft, FftPlanner};

use super::imgproc::Img;

/// The smallest `m >= n` whose only prime factors are 2, 3 and 5.
fn fast_len(n: usize) -> usize {
    let mut m = n.max(1);
    loop {
        let mut k = m;
        for p in [2, 3, 5] {
            while k.is_multiple_of(p) {
                k /= p;
            }
        }
        if k == 1 {
            return m;
        }
        m += 1;
    }
}

/// A 2-D FFT of a fixed size. The spectrum is kept in transposed layout
/// (`w` rows of `h`), which is all elementwise products need and saves a
/// transpose each way.
struct Fft2 {
    h: usize,
    w: usize,
    fw: Arc<dyn Fft<f64>>,
    fh: Arc<dyn Fft<f64>>,
    iw: Arc<dyn Fft<f64>>,
    ih: Arc<dyn Fft<f64>>,
}

fn transpose(src: &[Complex64], rows: usize, cols: usize) -> Vec<Complex64> {
    let mut out = vec![Complex64::new(0.0, 0.0); rows * cols];
    const B: usize = 32;
    for r0 in (0..rows).step_by(B) {
        for c0 in (0..cols).step_by(B) {
            for r in r0..(r0 + B).min(rows) {
                for c in c0..(c0 + B).min(cols) {
                    out[c * rows + r] = src[r * cols + c];
                }
            }
        }
    }
    out
}

impl Fft2 {
    fn new(h: usize, w: usize) -> Self {
        let mut p = FftPlanner::<f64>::new();
        Self {
            h,
            w,
            fw: p.plan_fft_forward(w),
            fh: p.plan_fft_forward(h),
            iw: p.plan_fft_inverse(w),
            ih: p.plan_fft_inverse(h),
        }
    }

    /// Row-major `h x w` in, transposed spectrum out.
    fn forward(&self, mut buf: Vec<Complex64>) -> Vec<Complex64> {
        self.fw.process(&mut buf);
        let mut t = transpose(&buf, self.h, self.w);
        self.fh.process(&mut t);
        t
    }

    /// Transposed spectrum in, row-major `h x w` out (scaled by `1/(h w)`).
    fn inverse(&self, mut spec: Vec<Complex64>) -> Vec<Complex64> {
        self.ih.process(&mut spec);
        let mut t = transpose(&spec, self.w, self.h);
        self.iw.process(&mut t);
        let s = 1.0 / (self.h * self.w) as f64;
        for v in t.iter_mut() {
            *v *= s;
        }
        t
    }

    /// Split the spectrum of `a + i b` (both real) into the spectra of `a` and
    /// `b`, using `F[a](-k) = conj F[a](k)`.
    fn split(&self, z: &[Complex64]) -> (Vec<Complex64>, Vec<Complex64>) {
        let (h, w) = (self.h, self.w);
        let mut a = vec![Complex64::new(0.0, 0.0); h * w];
        let mut b = vec![Complex64::new(0.0, 0.0); h * w];
        for kx in 0..w {
            let nkx = (w - kx) % w;
            for ky in 0..h {
                let nky = (h - ky) % h;
                let zk = z[kx * h + ky];
                let zn = z[nkx * h + nky].conj();
                a[kx * h + ky] = (zk + zn) * 0.5;
                // (zk - zn) / (2i) = -i (zk - zn) / 2
                let d = zk - zn;
                b[kx * h + ky] = Complex64::new(d.im * 0.5, -d.re * 0.5);
            }
        }
        (a, b)
    }

    /// Pack two real `rows x cols` arrays (top-left aligned, zero-padded) as
    /// `a + i b`.
    fn pack(&self, a: &ArrayView2<f64>, b: &ArrayView2<f64>) -> Vec<Complex64> {
        let mut buf = vec![Complex64::new(0.0, 0.0); self.h * self.w];
        let (rows, cols) = a.dim();
        for r in 0..rows {
            for c in 0..cols {
                buf[r * self.w + c] = Complex64::new(a[[r, c]], b[[r, c]]);
            }
        }
        buf
    }
}

/// An image, transformed once, to match many templates against.
pub struct ImageSpectrum {
    fft: Fft2,
    rows: usize,
    cols: usize,
    fi: Vec<Complex64>,
    fi2: Vec<Complex64>,
}

impl ImageSpectrum {
    pub fn new(img: ArrayView2<f32>) -> Self {
        let (rows, cols) = img.dim();
        let fft = Fft2::new(fast_len(rows), fast_len(cols));
        let a = img.mapv(|v| v as f64);
        let a2 = a.mapv(|v| v * v);
        let z = fft.forward(fft.pack(&a.view(), &a2.view()));
        let (fi, fi2) = fft.split(&z);
        Self {
            fft,
            rows,
            cols,
            fi,
            fi2,
        }
    }

    /// The normalised correlation coefficient at every offset where the
    /// template fits wholly inside the image: `(rows - th + 1, cols - tw + 1)`.
    /// `mask` (non-zero = use) restricts both sides to the template's mask.
    /// Empty if the template does not fit.
    pub fn match_template(&self, templ: ArrayView2<f32>, mask: Option<ArrayView2<u8>>) -> Img {
        let (th, tw) = templ.dim();
        if th > self.rows || tw > self.cols || th == 0 || tw == 0 {
            return Img::zeros((0, 0));
        }
        let m: Array2<f64> = match mask {
            Some(mk) => mk.mapv(|v| if v > 0 { 1.0 } else { 0.0 }),
            None => Array2::ones((th, tw)),
        };
        let n: f64 = m.sum();
        let (oh, ow) = (self.rows - th + 1, self.cols - tw + 1);
        if n <= 0.0 {
            return Img::from_elem((oh, ow), f32::NAN);
        }
        let t = templ.mapv(|v| v as f64);
        let tmean = (&t * &m).sum() / n;
        let tz = (&t - tmean) * &m;
        let t_norm = tz.mapv(|v| v * v).sum().sqrt();
        let t_sum = tz.sum();

        let z = self.fft.forward(self.fft.pack(&tz.view(), &m.view()));
        let (ft, fm) = self.fft.split(&z);
        // corr(I, T') + i corr(I, M) in one inverse; corr(I^2, M) in another.
        let p12: Vec<Complex64> = (0..ft.len())
            .map(|k| {
                let p1 = self.fi[k] * ft[k].conj();
                let p2 = self.fi[k] * fm[k].conj();
                p1 + Complex64::new(-p2.im, p2.re)
            })
            .collect();
        let p3: Vec<Complex64> = (0..fm.len()).map(|k| self.fi2[k] * fm[k].conj()).collect();
        let c12 = self.fft.inverse(p12);
        let c3 = self.fft.inverse(p3);

        let masked = mask.is_some();
        let w = self.fft.w;
        Img::from_shape_fn((oh, ow), |(y, x)| {
            let c1 = c12[y * w + x].re;
            let c2 = c12[y * w + x].im;
            let s2 = c3[y * w + x].re;
            let num = c1 - c2 * t_sum / n;
            let diff2 = (s2 - c2 * c2 / n).max(0.0);
            let floor = if masked {
                10.0 * f32::EPSILON as f64 * s2
            } else {
                (10.0 * f32::EPSILON as f64 * s2).min(0.5)
            };
            let t = if diff2 <= floor {
                0.0
            } else {
                diff2.sqrt() * t_norm
            };
            let r = if num.abs() < t {
                num / t
            } else if num.abs() < t * 1.125 {
                num.signum()
            } else {
                0.0
            };
            r as f32
        })
    }
}

/// One-shot form of [`ImageSpectrum::match_template`].
pub fn match_template(
    img: ArrayView2<f32>,
    templ: ArrayView2<f32>,
    mask: Option<ArrayView2<u8>>,
) -> Img {
    ImageSpectrum::new(img).match_template(templ, mask)
}

/// `cv2.minMaxLoc`'s maximum: value and `(x, y)` of the first maximum in
/// row-major order. NaN is read as -1, as the reference's `nan_to_num` did.
pub fn max_loc(r: &Img) -> (f64, usize, usize) {
    let mut best = (f64::NEG_INFINITY, 0, 0);
    for ((y, x), &v) in r.indexed_iter() {
        let v = if v.is_finite() { v as f64 } else { -1.0 };
        if v > best.0 {
            best = (v, x, y);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Direct (spatial) masked CCOEFF_NORMED, the definition.
    fn direct(img: &Img, t: &Img, m: &Array2<u8>) -> Img {
        let (h, w) = img.dim();
        let (th, tw) = t.dim();
        Img::from_shape_fn((h - th + 1, w - tw + 1), |(y, x)| {
            let mut n = 0.0;
            let (mut si, mut st) = (0.0, 0.0);
            for i in 0..th {
                for j in 0..tw {
                    if m[[i, j]] > 0 {
                        n += 1.0;
                        si += img[[y + i, x + j]] as f64;
                        st += t[[i, j]] as f64;
                    }
                }
            }
            let (mi, mt) = (si / n, st / n);
            let (mut a, mut b, mut c) = (0.0, 0.0, 0.0);
            for i in 0..th {
                for j in 0..tw {
                    if m[[i, j]] > 0 {
                        let di = img[[y + i, x + j]] as f64 - mi;
                        let dt = t[[i, j]] as f64 - mt;
                        a += di * dt;
                        b += di * di;
                        c += dt * dt;
                    }
                }
            }
            (a / (b * c).sqrt()) as f32
        })
    }

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32) / (1u64 << 31) as f32
    }

    #[test]
    fn fft_matches_direct_definition() {
        let mut s = 7u64;
        let img = Img::from_shape_fn((23, 31), |_| lcg(&mut s));
        let t = Img::from_shape_fn((6, 9), |_| lcg(&mut s));
        let m = Array2::<u8>::from_shape_fn((6, 9), |(i, j)| u8::from((i + 2 * j) % 5 != 0));
        let ones = Array2::<u8>::ones((6, 9));
        for mask in [&m, &ones] {
            let got = match_template(img.view(), t.view(), Some(mask.view()));
            let want = direct(&img, &t, mask);
            for (a, b) in got.iter().zip(want.iter()) {
                assert!((a - b).abs() < 1e-5, "{a} vs {b}");
            }
        }
        let got = match_template(img.view(), t.view(), None);
        let want = direct(&img, &t, &ones);
        for (a, b) in got.iter().zip(want.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn constant_window_scores_zero() {
        let mut s = 3u64;
        let img = Img::from_elem((20, 20), 0.5);
        let t = Img::from_shape_fn((5, 5), |_| lcg(&mut s));
        let r = match_template(
            img.view(),
            t.view(),
            Some(Array2::<u8>::ones((5, 5)).view()),
        );
        assert!(r.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn finds_embedded_template() {
        let mut s = 11u64;
        let img = Img::from_shape_fn((40, 50), |_| lcg(&mut s));
        let t = img.slice(ndarray::s![12..20, 30..41]).to_owned();
        let r = match_template(img.view(), t.view(), None);
        let (v, x, y) = max_loc(&r);
        assert_eq!((x, y), (30, 12));
        assert!((v - 1.0).abs() < 1e-5);
    }

    #[test]
    fn fast_len_smooth() {
        assert_eq!(fast_len(7), 8);
        assert_eq!(fast_len(11), 12);
        assert_eq!(fast_len(1001), 1024);
    }
}
