//! `cv2.findTransformECCWithMask`, affine and homography motion.
//!
//! Enhanced correlation coefficient alignment (Evangelidis & Psarakis 2008),
//! following OpenCV 5's `ecc.cpp` step for step: both images smoothed by a
//! `gauss_filt_size` kernel, image gradients by `[-0.5, 0, 0.5]`, each
//! iteration warps the image, its gradients and its mask back onto the
//! template, solves the Gauss-Newton step for the correlation coefficient
//! with its illumination-compensating `lambda`, and stops on `max_iter` or
//! when the coefficient changes by less than `eps`. Masks are eroded the way
//! OpenCV erodes them (blurred by the same kernel, kept where >= 0.95).
//!
//! One difference, numerical: the small linear algebra is f64 (OpenCV's
//! Hessian and its inverse are f32).

use nalgebra::{Matrix3, SMatrix, SVector};
use ndarray::{Array2, ArrayView2, Zip};

use rayon::prelude::*;

use super::imgproc::{gaussian_blur_ksize, sep_filter};

/// Rows per parallel work unit.
const CHUNK_ROWS: usize = 16;

/// One chunk's share of the Gauss-Newton sums.
struct Accum {
    hess: [f64; 64],
    ip: [f64; 8],
    tp: [f64; 8],
    corr: f64,
}

impl Default for Accum {
    fn default() -> Self {
        Self {
            hess: [0.0; 64],
            ip: [0.0; 8],
            tp: [0.0; 8],
            corr: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Motion {
    Affine,
    Homography,
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum EccError {
    #[error("ECC: NaN encountered (no overlap)")]
    NoOverlap,
    #[error("ECC: the correlation would be minimised (images uncorrelated or non-overlapped)")]
    Diverged,
}

/// Blur a 0/1 mask by the ECC kernel and keep pixels whose blurred value is
/// above 0.95 (`* 0.5/0.95`, then rounded to uint8).
fn erode_mask(mask: ArrayView2<u8>, gfs: usize) -> Array2<u8> {
    let f = mask.mapv(|v| if v > 0 { 1.0f32 } else { 0.0 });
    let b = gaussian_blur_ksize(f.view(), gfs);
    b.mapv(|v| {
        ((v as f64) * (0.5 / 0.95))
            .round_ties_even()
            .clamp(0.0, 255.0) as u8
    })
}

/// Align `templ` to `input`. `warp` maps template pixels to input pixels
/// (for [`Motion::Affine`] its last row must be `[0, 0, 1]`; for a
/// homography, `warp[(2, 2)]` must be 1) and is updated in place. Returns the
/// correlation coefficient measured at the start of the last iteration, as
/// OpenCV does.
#[allow(clippy::too_many_arguments)] // OpenCV's signature
pub fn find_transform_ecc(
    templ: ArrayView2<f32>,
    input: ArrayView2<f32>,
    templ_mask: Option<ArrayView2<u8>>,
    input_mask: Option<ArrayView2<u8>>,
    warp: &mut Matrix3<f64>,
    motion: Motion,
    max_iter: usize,
    eps: f64,
    gauss_filt_size: usize,
) -> Result<f64, EccError> {
    let (hs, ws) = templ.dim();
    let (hd, wd) = input.dim();
    let template_f = gaussian_blur_ksize(templ, gauss_filt_size)
        .as_standard_layout()
        .into_owned();
    let tf = template_f.as_slice().expect("standard layout");
    let image_f = gaussian_blur_ksize(input, gauss_filt_size);
    let d = [-0.5, 0.0, 0.5];
    let mut grad_x = sep_filter(image_f.view(), &d, &[1.0]);
    let mut grad_y = sep_filter(image_f.view(), &[1.0], &d);

    let t_mask = templ_mask.map(|m| erode_mask(m, gauss_filt_size));
    let pre_mask = match input_mask {
        None => Array2::<u8>::ones((hd, wd)),
        Some(m) => {
            let pm = erode_mask(m, gauss_filt_size);
            if t_mask.is_none() {
                Zip::from(&mut grad_x)
                    .and(&mut grad_y)
                    .and(&pm)
                    .for_each(|gx, gy, &k| {
                        if k == 0 {
                            *gx = 0.0;
                            *gy = 0.0;
                        }
                    });
            }
            pm
        }
    };

    let np = match motion {
        Motion::Affine => 6,
        Motion::Homography => 8,
    };
    let n_px = hs * ws;
    let mut iw = vec![0f32; n_px];
    let mut gxw = vec![0f32; n_px];
    let mut gyw = vec![0f32; n_px];
    let mut msk = vec![0u8; n_px];
    // Image and gradients interleaved, so one bilinear read serves all three.
    let planes: Vec<[f32; 3]> = image_f
        .iter()
        .zip(grad_x.iter())
        .zip(grad_y.iter())
        .map(|((&a, &b), &c)| [a, b, c])
        .collect();
    let pre = pre_mask.as_standard_layout();
    let pre = pre.as_slice().expect("standard layout");
    let tm = t_mask.as_ref().map(|m| m.as_standard_layout().into_owned());
    let tm = tm
        .as_ref()
        .map(|m| m.as_slice().expect("standard layout").to_vec());

    let mut rho = -1.0f64;
    let mut last_rho = -eps;
    let mut i = 1;
    // Rows are processed in fixed chunks, in parallel; partial sums are added
    // in chunk order, so the result does not depend on the thread count.
    let chunk = CHUNK_ROWS * ws;
    let n_chunks = hs.div_ceil(CHUNK_ROWS);
    while i <= max_iter && (rho - last_rho).abs() >= eps {
        let m = *warp;
        // Warp image, gradients (bilinear, border 0) and mask (nearest).
        iw.par_chunks_mut(chunk)
            .zip(gxw.par_chunks_mut(chunk))
            .zip(gyw.par_chunks_mut(chunk))
            .zip(msk.par_chunks_mut(chunk))
            .enumerate()
            .for_each(|(ci, (((iwc, gxc), gyc), mc))| {
                for (j, ((iv, gx), (gy, mk))) in iwc
                    .iter_mut()
                    .zip(gxc.iter_mut())
                    .zip(gyc.iter_mut().zip(mc.iter_mut()))
                    .enumerate()
                {
                    let k = ci * chunk + j;
                    let (y, x) = (k / ws, k % ws);
                    let (xf, yf) = (x as f64, y as f64);
                    let wz = match motion {
                        Motion::Affine => 1.0,
                        Motion::Homography => {
                            let wz = m[(2, 0)] * xf + m[(2, 1)] * yf + m[(2, 2)];
                            if wz != 0.0 { 1.0 / wz } else { 0.0 }
                        }
                    };
                    let sx = (m[(0, 0)] * xf + m[(0, 1)] * yf + m[(0, 2)]) * wz;
                    let sy = (m[(1, 0)] * xf + m[(1, 1)] * yf + m[(1, 2)]) * wz;
                    let [a, b, c] = sample3(&planes, wd, hd, sx, sy);
                    (*iv, *gx, *gy) = (a, b, c);
                    let (xi, yi) = (sx.round_ties_even() as i64, sy.round_ties_even() as i64);
                    *mk = if xi >= 0 && yi >= 0 && (xi as usize) < wd && (yi as usize) < hd {
                        pre[yi as usize * wd + xi as usize]
                    } else {
                        0
                    };
                    if let Some(tm) = &tm {
                        *mk &= tm[k];
                        if *mk == 0 {
                            *gx = 0.0;
                            *gy = 0.0;
                        }
                    }
                }
            });

        // Masked means and (population) standard deviations.
        let stats: Vec<[f64; 5]> = (0..n_chunks)
            .into_par_iter()
            .map(|ci| {
                let mut s = [0f64; 5];
                for k in ci * chunk..((ci + 1) * chunk).min(n_px) {
                    if msk[k] != 0 {
                        let (a, b) = (iw[k] as f64, tf[k] as f64);
                        s[0] += 1.0;
                        s[1] += a;
                        s[2] += a * a;
                        s[3] += b;
                        s[4] += b * b;
                    }
                }
                s
            })
            .collect();
        let [nf, si, si2, st, st2] = stats
            .iter()
            .fold([0f64; 5], |acc, s| std::array::from_fn(|j| acc[j] + s[j]));
        let (img_mean, tmp_mean) = if nf > 0.0 {
            (si / nf, st / nf)
        } else {
            (0.0, 0.0)
        };
        let img_var = if nf > 0.0 {
            (si2 / nf - img_mean * img_mean).max(0.0)
        } else {
            0.0
        };
        let tmp_var = if nf > 0.0 {
            (st2 / nf - tmp_mean * tmp_mean).max(0.0)
        } else {
            0.0
        };
        let img_norm = (nf * img_var).sqrt();
        let tmp_norm = (nf * tmp_var).sqrt();

        // One pass: Hessian, correlation, and the two projections.
        let parts: Vec<Accum> = (0..n_chunks)
            .into_par_iter()
            .map(|ci| {
                let mut acc = Accum::default();
                let mut jac = [0f64; 8];
                for k in ci * chunk..((ci + 1) * chunk).min(n_px) {
                    let inside = msk[k] != 0;
                    let iv = if inside {
                        iw[k] as f64 - img_mean
                    } else {
                        iw[k] as f64
                    };
                    let tv = if inside { tf[k] as f64 - tmp_mean } else { 0.0 };
                    acc.corr += tv * iv;
                    let (gx, gy) = (gxw[k] as f64, gyw[k] as f64);
                    if gx == 0.0 && gy == 0.0 {
                        continue;
                    }
                    let (xf, yf) = ((k % ws) as f64, (k / ws) as f64);
                    match motion {
                        Motion::Affine => {
                            jac[..6].copy_from_slice(&[gx * xf, gy * xf, gx * yf, gy * yf, gx, gy]);
                        }
                        Motion::Homography => {
                            let den = xf * m[(2, 0)] + yf * m[(2, 1)] + 1.0;
                            let hat_x = -(xf * m[(0, 0)] + yf * m[(0, 1)] + m[(0, 2)]) / den;
                            let hat_y = -(xf * m[(1, 0)] + yf * m[(1, 1)] + m[(1, 2)]) / den;
                            let (gxd, gyd) = (gx / den, gy / den);
                            let t = hat_x * gxd + hat_y * gyd;
                            jac = [
                                gxd * xf,
                                gyd * xf,
                                t * xf,
                                gxd * yf,
                                gyd * yf,
                                t * yf,
                                gxd,
                                gyd,
                            ];
                        }
                    }
                    for a in 0..np {
                        let ja = jac[a];
                        acc.ip[a] += ja * iv;
                        acc.tp[a] += ja * tv;
                        for (b, jb) in jac.iter().enumerate().take(np).skip(a) {
                            acc.hess[a * 8 + b] += ja * jb;
                        }
                    }
                }
                acc
            })
            .collect();
        let mut hess = vec![0f64; np * np];
        let mut img_proj = vec![0f64; np];
        let mut tmp_proj = vec![0f64; np];
        let mut correlation = 0f64;
        for p in &parts {
            correlation += p.corr;
            for a in 0..np {
                img_proj[a] += p.ip[a];
                tmp_proj[a] += p.tp[a];
                for b in a..np {
                    hess[a * np + b] += p.hess[a * 8 + b];
                }
            }
        }
        for a in 0..np {
            for b in 0..a {
                hess[a * np + b] = hess[b * np + a];
            }
        }

        last_rho = rho;
        rho = correlation / (img_norm * tmp_norm);
        if rho.is_nan() {
            return Err(EccError::NoOverlap);
        }

        let delta = solve_step(&hess, &img_proj, &tmp_proj, np, img_norm, correlation)?;
        // Parameter order (OpenCV's): affine [m00 m10 m01 m11 m02 m12],
        // homography [m00 m10 m20 m01 m11 m21 m02 m12].
        match motion {
            Motion::Affine => {
                warp[(0, 0)] += delta[0];
                warp[(1, 0)] += delta[1];
                warp[(0, 1)] += delta[2];
                warp[(1, 1)] += delta[3];
                warp[(0, 2)] += delta[4];
                warp[(1, 2)] += delta[5];
            }
            Motion::Homography => {
                warp[(0, 0)] += delta[0];
                warp[(1, 0)] += delta[1];
                warp[(2, 0)] += delta[2];
                warp[(0, 1)] += delta[3];
                warp[(1, 1)] += delta[4];
                warp[(2, 1)] += delta[5];
                warp[(0, 2)] += delta[6];
                warp[(1, 2)] += delta[7];
            }
        }
        i += 1;
    }
    Ok(rho)
}

/// Bilinear read of the interleaved planes at `(x, y)`; neighbours outside
/// the image read 0 (BORDER_CONSTANT).
#[inline]
fn sample3(p: &[[f32; 3]], w: usize, h: usize, x: f64, y: f64) -> [f32; 3] {
    let (x0, y0) = (x.floor(), y.floor());
    let (ax, ay) = ((x - x0) as f32, (y - y0) as f32);
    let (xi, yi) = (x0 as i64, y0 as i64);
    let wts = [
        (1.0 - ax) * (1.0 - ay),
        ax * (1.0 - ay),
        (1.0 - ax) * ay,
        ax * ay,
    ];
    let mut out = [0f32; 3];
    if xi >= 0 && yi >= 0 && ((xi + 1) as usize) < w && ((yi + 1) as usize) < h {
        let k = yi as usize * w + xi as usize;
        let n = [p[k], p[k + 1], p[k + w], p[k + w + 1]];
        for c in 0..3 {
            out[c] = (n[0][c] * (1.0 - ax) + n[1][c] * ax) * (1.0 - ay)
                + (n[2][c] * (1.0 - ax) + n[3][c] * ax) * ay;
        }
        return out;
    }
    for (i, (dx, dy)) in [(0, 0), (1, 0), (0, 1), (1, 1)].into_iter().enumerate() {
        let (xx, yy) = (xi + dx, yi + dy);
        if xx >= 0 && yy >= 0 && (xx as usize) < w && (yy as usize) < h {
            let v = p[yy as usize * w + xx as usize];
            for c in 0..3 {
                out[c] += v[c] * wts[i];
            }
        }
    }
    out
}

/// `deltaP = H^-1 (lambda * J'T - J'I)`, with `lambda` the illumination
/// gain. A singular Hessian inverts to zero, as `Mat::inv` does, so the warp
/// stays put.
fn solve_step(
    hess: &[f64],
    img_proj: &[f64],
    tmp_proj: &[f64],
    np: usize,
    img_norm: f64,
    correlation: f64,
) -> Result<Vec<f64>, EccError> {
    fn go<const N: usize>(
        hess: &[f64],
        ip: &[f64],
        tp: &[f64],
        img_norm: f64,
        correlation: f64,
    ) -> Result<Vec<f64>, EccError> {
        let h = SMatrix::<f64, N, N>::from_row_slice(hess);
        let hinv = h.try_inverse().unwrap_or_else(SMatrix::zeros);
        let ip = SVector::<f64, N>::from_column_slice(ip);
        let tp = SVector::<f64, N>::from_column_slice(tp);
        let iph = hinv * ip;
        let lambda_n = img_norm * img_norm - ip.dot(&iph);
        let lambda_d = correlation - tp.dot(&iph);
        if lambda_d <= 0.0 {
            return Err(EccError::Diverged);
        }
        let lambda = lambda_n / lambda_d;
        let err_proj = tp * lambda - ip;
        Ok((hinv * err_proj).iter().copied().collect())
    }
    match np {
        6 => go::<6>(hess, img_proj, tmp_proj, img_norm, correlation),
        _ => go::<8>(hess, img_proj, tmp_proj, img_norm, correlation),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkerboard::imgproc::{Img, gaussian_blur, warp_inverse};

    fn scene() -> Img {
        // A smooth, textured scene: blurred checker-ish pattern.
        let raw = Img::from_shape_fn((120, 160), |(y, x)| {
            let a = ((x / 13) + (y / 11)) % 2;
            let b = ((x as f32 * 0.21).sin() + (y as f32 * 0.17).cos()) * 0.1;
            a as f32 * 0.8 + 0.1 + b
        });
        gaussian_blur(raw.view(), 1.5)
    }

    #[test]
    fn recovers_a_known_homography() {
        let img = scene();
        // The template is the scene seen through `truth` (template -> image).
        let truth = Matrix3::new(1.02, 0.03, 20.3, -0.02, 0.99, 15.7, 1e-4, -5e-5, 1.0);
        let templ = warp_inverse(img.view(), &truth, 100, 80, 0.0);
        let mut w = Matrix3::new(1.0, 0.0, 19.0, 0.0, 1.0, 17.0, 0.0, 0.0, 1.0);
        let rho = find_transform_ecc(
            templ.view(),
            img.view(),
            None,
            None,
            &mut w,
            Motion::Homography,
            200,
            1e-9,
            1,
        )
        .unwrap();
        assert!(rho > 0.999, "rho {rho}");
        for (x, y) in [(0.0, 0.0), (99.0, 0.0), (0.0, 79.0), (99.0, 79.0)] {
            let a = crate::checkerboard::imgproc::project(&w, x, y);
            let b = crate::checkerboard::imgproc::project(&truth, x, y);
            assert!((a[0] - b[0]).hypot(a[1] - b[1]) < 0.05, "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn recovers_an_affine_shift_with_gain() {
        let img = scene();
        let truth = Matrix3::new(0.97, 0.02, 30.4, -0.01, 1.01, 22.2, 0.0, 0.0, 1.0);
        // Gain and offset change: ECC is invariant to both.
        let templ = warp_inverse(img.view(), &truth, 90, 70, 0.0).mapv(|v| 0.4 * v + 0.2);
        let mut w = Matrix3::new(1.0, 0.0, 29.0, 0.0, 1.0, 23.0, 0.0, 0.0, 1.0);
        let mask = Array2::<u8>::ones((70, 90));
        find_transform_ecc(
            templ.view(),
            img.view(),
            Some(mask.view()),
            None,
            &mut w,
            Motion::Affine,
            200,
            1e-9,
            3,
        )
        .unwrap();
        let a = crate::checkerboard::imgproc::project(&w, 45.0, 35.0);
        let b = crate::checkerboard::imgproc::project(&truth, 45.0, 35.0);
        assert!((a[0] - b[0]).hypot(a[1] - b[1]) < 0.05, "{a:?} vs {b:?}");
    }
}
