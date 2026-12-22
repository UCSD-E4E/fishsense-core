//! Model-based checkerboard fit: render the known board and align it to the
//! photo, instead of finding corners bottom-up.
//!
//! Ported from `2026-12-20_checkerboard_calibration/scripts/boardfit.py`
//! (pass 3 of that study), function for function:
//!
//! 1. **Locate** the board: an outline template match on a 1/8 image
//!    ([`locate`]) and a whole-image search for the checker pattern itself
//!    over size and coarse orientation ([`locate_checker`]).
//! 2. **Search** around each rough pose over scale, in-plane rotation (90°
//!    turns included), aspect and 180° flip ([`checker_search`]), to ~1/4
//!    square.
//! 3. **Align** coarse-to-fine by ECC on the whole sheet ([`ecc_global`]),
//!    affine while squares are small, homography after.
//! 4. **Resolve the lattice**: a checker pattern is invariant to whole-square
//!    shifts and 90° turns, so try each and keep the one the full sheet,
//!    margins included, explains best ([`lattice_disambiguate`]).
//!    Not in the reference: after step 7, the margin is read again where the
//!    corners say it is, and a numbering it contradicts is moved onto the
//!    printed squares and the corners refitted; see `numbering_offset`.
//! 5. **Accept** the pose only if the pattern scores far better than the same
//!    board shifted one square ([`checker_specificity`]: real boards
//!    0.64-1.8, clutter <= 0.14).
//! 6. **Refine each corner** by masked homography ECC on a 4 x 4-square patch
//!    ([`refine_corners`]): squares that do not show the expected shade are
//!    masked out (surface reflection, hands, off-frame), corners grow outward
//!    from trusted seeds predicted from their neighbours (which follows lens
//!    distortion), and corners off their neighbours' prediction by > 5% of a
//!    square are dropped.
//!    Not in the reference: each patch fit is checked for pixels the board
//!    cannot explain (glare, a hand, a cable, a reflection) and refit without
//!    them; see `occluded_pixels`.
//! 7. **Shift onto the visible corner**: a patch fit lands on the blur's
//!    centroid, and this camera's blur is lopsided, so a smooth quadratic
//!    field fitted to cornerSubPix minus the patch fit moves every corner onto
//!    the edge crossing, shrunk toward zero where it is not clearly above its
//!    own noise.
//!
//! Departures: the whole-sheet ECC runs on a crop around the board (half the
//! board's size again on every side) rather than the full frame; small
//! linear algebra is f64. One fix: a pose whose one-square-shifted model is
//! mostly off the frame has no specificity (the reference scored the shifted
//! model -1 and subtracted it, so a degenerate sliver of a pose could
//! outscore the real board; see [`checker_specificity`]). And one guard: a pose
//! whose sheet is stretched more than 4:1 against the board's own aspect is
//! implausible (see `plausible`); OpenCV's ECC happened to diverge past the
//! reference's size check on the faint frame where this port's stopped short.
//! And one addition, the occlusion refit in step 6: the reference masked
//! only whole squares, and a printed-light square under glare passes as
//! visible (it is lighter than its neighbours), so glare, a hand over the
//! edge or a reflection over the margin pulled nearby corners up to 1.7 px.
//! On synthetic boards with known truth the refit takes glare from 1.71 to
//! 0.36 px worst and a hand from 0.77 to 0.35, and changes nothing on a
//! clean board; on real frames it moves corners next to occluders (median
//! agreement with the reference 0.0004-0.03 px instead of <= 0.004).
//! And one more fix, to the numbering: a 180° turn plus a one-square shift
//! puts every square on one of its own shade, so only the margin tells it
//! from the printed numbering, and at step 4's 5 px per square the margin is
//! one blurred pixel that lens distortion moves by a third of a square. The
//! reference numbered FSL-07's P1290002 that way (and lost a row), and this
//! port did the same to the raw decode of P1290003 (and lost a column), both
//! still `anchored`. `numbering_offset` reads the margin at full resolution,
//! placed by the corners themselves. A renumbering is kept only if the new
//! pose is plausible, clears the specificity bar, loses no corner and the
//! margin then agrees; else the original stands, unanchored. On the 9
//! frames it changes P1290002 alone (408 corners, the reference's 387
//! under the index map (15 - r, 23 - c), median 0.11 px apart), and
//! drops `anchored` on P1290008, whose top row is lost in the surface.
//! The reference's disabled step 5 (`polish`) is not
//! ported. The independent searches run in parallel, with ties broken in the
//! reference's loop order, so results do not depend on thread count.

use std::f64::consts::PI;

use nalgebra::{DMatrix, Matrix3};
use ndarray::{Array2, ArrayView2, s};
use rayon::prelude::*;

use super::board::{Board, render};
use super::ecc::{Motion, find_transform_ecc};
use super::imgproc::{
    Img, crop_replicate, cv_round, gaussian_blur, is_convex, nan_median, pad_constant, project,
    resize_area, resize_area_u8, rotate90_cw, warp_forward, warp_inverse,
};
use super::subpix::corner_subpix;
use super::template::{ImageSpectrum, max_loc};

/// A rough or precise starting pose for [`fit`].
#[derive(Clone, Debug)]
pub struct Init {
    pub label: String,
    /// Board mm -> image px.
    pub h: Matrix3<f64>,
    /// `true` for a rough pose (a locator's), which goes through
    /// [`checker_search`] first; `false` for a detection good to a fraction of
    /// a square, which goes straight to ECC along with its 180° twin.
    pub rough: bool,
}

/// A candidate pose from a locator.
#[derive(Clone, Debug)]
pub struct Candidate {
    pub score: f64,
    pub h: Matrix3<f64>,
}

/// The refined corners of an accepted fit.
#[derive(Clone, Debug)]
pub struct Corners {
    /// Every corner's image position, row-major `(row, col)`; corners that
    /// were not accepted hold the global model's prediction.
    pub points: Vec<[f64; 2]>,
    /// Which corners were measured and passed every check.
    pub ok: Vec<bool>,
    /// Each corner's last local ECC correlation (-1 if never fitted).
    pub local_corr: Vec<f64>,
    /// Whether the numbering is the printed one: an outer ring of squares is
    /// visible, and the margin beyond the board's edges was read and agrees
    /// (`numbering_offset`). If not (a board larger than the frame, or one
    /// edge hidden), indices are only relative: fine for calibration, where
    /// a whole-square offset only changes the pose.
    pub anchored: bool,
    /// Per-square visibility, `(rows + 2, cols + 2)`, the outer ring included.
    pub visible: Array2<bool>,
}

impl Corners {
    /// The accepted corners' positions, `None` where not accepted.
    fn accepted(&self) -> Vec<Option<[f64; 2]>> {
        self.points
            .iter()
            .zip(&self.ok)
            .map(|(p, &ok)| ok.then_some(*p))
            .collect()
    }
}

/// The result of [`fit`].
#[derive(Clone, Debug)]
pub struct BoardFit {
    /// Which init won, with `+flip` / `+lattice` / `+margin` if those
    /// changed it.
    pub init: String,
    /// Board mm -> image px.
    pub h: Matrix3<f64>,
    /// [`checker_specificity`] of `h`.
    pub specificity: f64,
    /// Below the acceptance threshold: no board.
    pub rejected: bool,
    pub corners: Option<Corners>,
}

/// A candidate pose and its label, scored.
type Scored = (f64, (String, Matrix3<f64>));

/// Specificity a fit must reach to count as a board.
pub const ACCEPT: f64 = 0.2;

fn translate(dx: f64, dy: f64) -> Matrix3<f64> {
    Matrix3::new(1.0, 0.0, dx, 0.0, 1.0, dy, 0.0, 0.0, 1.0)
}

fn diag(sx: f64, sy: f64) -> Matrix3<f64> {
    Matrix3::new(sx, 0.0, 0.0, 0.0, sy, 0.0, 0.0, 0.0, 1.0)
}

fn normalized(m: Matrix3<f64>) -> Matrix3<f64> {
    m / m[(2, 2)]
}

/// Image px per board mm at the centre of the squares.
pub fn px_per_mm(b: &Board, h: &Matrix3<f64>) -> f64 {
    let at = [
        b.cols as f64 * b.square / 2.0,
        b.rows as f64 * b.square / 2.0,
    ];
    let p0 = project(h, at[0], at[1]);
    let px = project(h, at[0] + 1.0, at[1]);
    let py = project(h, at[0], at[1] + 1.0);
    0.5 * ((px[0] - p0[0]).hypot(px[1] - p0[1]) + (py[0] - p0[0]).hypot(py[1] - p0[1]))
}

/// The same pose rotated 180° in the board plane.
pub fn flip180(b: &Board, h: &Matrix3<f64>) -> Matrix3<f64> {
    let [cx, cy] = b.center();
    h * Matrix3::new(-1.0, 0.0, 2.0 * cx, 0.0, -1.0, 2.0 * cy, 0.0, 0.0, 1.0)
}

fn to_float(g: ArrayView2<u8>) -> Img {
    g.mapv(|v| v as f32 / 255.0)
}

fn shrink(gf: &Img, s: f64) -> Img {
    if s < 1.0 {
        resize_area(gf.view(), s)
    } else {
        gf.clone()
    }
}

// ------------------------------------------------------------------ locate

/// Template-match a blurred rendered sheet (bright, on a dark surround) at
/// many sizes, upright and portrait, on a 1/8 image. Up to `k` distinct
/// `(score, pose)`, best first.
pub fn locate(b: &Board, g: ArrayView2<u8>, k: usize) -> Vec<Candidate> {
    let sc = 0.125;
    let small = gaussian_blur(resize_area_u8(g, sc).view(), 1.0);
    let (sh, sw) = small.dim();
    let [sx0, sy0, sx1, sy1] = b.sheet;
    let band = 0.35 * b.sheet_w();
    let mut jobs = Vec::new();
    for rot in [0u32, 90] {
        let mut wpx = 24.0;
        while wpx < 0.95 * (sw as f64).min(sh as f64 * 1.5) {
            jobs.push((rot, wpx));
            wpx *= 1.12;
        }
    }
    let spec = ImageSpectrum::new(small.view());
    // (score, x, y, ppm, rot, (th, tw), band)
    type Hit = (f64, usize, usize, f64, u32, (usize, usize), f64);
    let per_job: Vec<Vec<Hit>> = jobs
        .par_iter()
        .map(|&(rot, wpx)| {
            let ppm = wpx / b.sheet_w();
            let mut bb = band;
            if (b.sheet_w() + 2.0 * bb) * ppm >= sw as f64
                || (b.sheet_h() + 2.0 * bb) * ppm >= sh as f64
            {
                bb = 0.06 * b.sheet_w(); // close boards: only a thin surround
            }
            let t = render(b, sx0 - bb, sy0 - bb, sx1 + bb, sy1 + bb, ppm, Some(0.0), 2).img;
            let mut t = gaussian_blur(t.view(), 1.0);
            if rot == 90 {
                t = rotate90_cw(t.view());
            }
            let (th, tw) = t.dim();
            let mut hits = Vec::new();
            if th < sh && tw < sw {
                let mut r = spec.match_template(t.view(), None);
                let (rh, rw) = r.dim();
                for _ in 0..3 {
                    let (mx, x, y) = max_loc(&r);
                    hits.push((mx, x, y, ppm, rot, (th, tw), bb));
                    let (x0, x1) = (
                        (x as i64 - (tw / 2) as i64).max(0),
                        (x as i64 + (tw / 2) as i64).min(rw as i64 - 1),
                    );
                    let (y0, y1) = (
                        (y as i64 - (th / 2) as i64).max(0),
                        (y as i64 + (th / 2) as i64).min(rh as i64 - 1),
                    );
                    if x0 <= x1 && y0 <= y1 {
                        r.slice_mut(s![y0 as usize..=y1 as usize, x0 as usize..=x1 as usize])
                            .fill(-1.0);
                    }
                }
            }
            hits
        })
        .collect();
    let mut cands: Vec<Hit> = per_job.into_iter().flatten().collect();
    cands.sort_by(|a, c| c.0.total_cmp(&a.0));
    let mut out = Vec::new();
    let mut centers: Vec<(f64, f64)> = Vec::new();
    for (mx, x, y, ppm, rot, (th, tw), bb) in cands {
        let cx = (x as f64 + tw as f64 / 2.0) / sc;
        let cy = (y as f64 + th as f64 / 2.0) / sc;
        if centers
            .iter()
            .any(|&(a, c)| (cx - a).hypot(cy - c) < 0.4 * (tw.max(th) as f64) / sc)
        {
            continue;
        }
        centers.push((cx, cy));
        let (x, y) = (x as f64, y as f64);
        let a = if rot == 0 {
            Matrix3::new(
                ppm / sc,
                0.0,
                (x - (sx0 - bb) * ppm) / sc,
                0.0,
                ppm / sc,
                (y - (sy0 - bb) * ppm) / sc,
                0.0,
                0.0,
                1.0,
            )
        } else {
            // Template rotated clockwise: unrotated (u, v) -> (h0 - 1 - v, u).
            let th0 = tw as f64;
            let r = Matrix3::new(0.0, -1.0, th0 - 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0);
            Matrix3::new(1.0 / sc, 0.0, x / sc, 0.0, 1.0 / sc, y / sc, 0.0, 0.0, 1.0)
                * r
                * Matrix3::new(
                    ppm,
                    0.0,
                    -(sx0 - bb) * ppm,
                    0.0,
                    ppm,
                    -(sy0 - bb) * ppm,
                    0.0,
                    0.0,
                    1.0,
                )
        };
        out.push(Candidate { score: mx, h: a });
        if out.len() >= k {
            break;
        }
    }
    out
}

/// Board mm -> template px affine for a board at `ppm`, rotated `theta`,
/// stretched `sqrt(aspect)` along x and shrunk along y, optionally turned
/// 180°, translated so the sheet's bounding box starts at (0, 0).
fn affine_board(
    b: &Board,
    ppm: f64,
    theta: f64,
    aspect: f64,
    flip: bool,
) -> (Matrix3<f64>, (usize, usize)) {
    let [cx, cy] = b.center();
    let f = if flip {
        Matrix3::new(-1.0, 0.0, 2.0 * cx, 0.0, -1.0, 2.0 * cy, 0.0, 0.0, 1.0)
    } else {
        Matrix3::identity()
    };
    let (c, s_) = (theta.cos(), theta.sin());
    let l = Matrix3::new(c, -s_, 0.0, s_, c, 0.0, 0.0, 0.0, 1.0)
        * diag(ppm * aspect.sqrt(), ppm / aspect.sqrt());
    let a = l * f;
    let q: Vec<[f64; 2]> = b
        .sheet_quad()
        .iter()
        .map(|p| project(&a, p[0], p[1]))
        .collect();
    let (xmin, xmax) = q.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |m, p| {
        (m.0.min(p[0]), m.1.max(p[0]))
    });
    let (ymin, ymax) = q.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |m, p| {
        (m.0.min(p[1]), m.1.max(p[1]))
    });
    let a = translate(-xmin, -ymin) * a;
    (
        a,
        (
            (xmax - xmin).ceil() as usize + 1,
            (ymax - ymin).ceil() as usize + 1,
        ),
    )
}

/// The search grid's parameters: scale factor, rotation offset, aspect, flip.
#[derive(Clone, Copy, Debug)]
struct GridParams {
    k: f64,
    th: f64,
    a: f64,
    flip: bool,
}

/// The rendered sheet the checker searches warp into their templates.
struct HiRes {
    img: Img,
    mask: Img,
    t: Matrix3<f64>,
}

fn hi_res(b: &Board, tsq: f64) -> HiRes {
    let r = render(
        b,
        b.sheet[0],
        b.sheet[1],
        b.sheet[2],
        b.sheet[3],
        4.0 * tsq / b.square,
        None,
        2,
    );
    HiRes {
        img: gaussian_blur(r.img.view(), 1.2),
        mask: r.mask.mapv(f32::from),
        t: r.t,
    }
}

/// The inner search. For each (scale, rotation, aspect, flip) template,
/// matchTemplate over a window around `c0` (or, with `pad`, over the whole
/// image padded by half a board so boards running off the frame still
/// match). One best `(score, H, params)` per template, in loop order.
#[allow(clippy::too_many_arguments)]
fn grid(
    b: &Board,
    gf: &Img,
    c0: Option<[f64; 2]>,
    theta0: f64,
    ppm0: f64,
    hi: &HiRes,
    tsq: f64,
    win: f64,
    scales: &[f64],
    rots: &[f64],
    aspects: &[f64],
    flips: &[bool],
) -> Vec<(f64, Matrix3<f64>, GridParams)> {
    let diag_mm = b.sheet_w().hypot(b.sheet_h());
    let per_scale: Vec<Vec<(f64, Matrix3<f64>, GridParams)>> = scales
        .par_iter()
        .map(|&k| {
            let ppm_img = k * ppm0;
            let s = (tsq / (ppm_img * b.square)).min(1.0);
            let ppm_t = ppm_img * s;
            let im = shrink(gf, s);
            let (region, x0, y0) = match c0 {
                None => {
                    let p = (0.5 * diag_mm * ppm_t) as usize;
                    let med = nan_median(im.iter().map(|&v| v as f64)).unwrap_or(0.0) as f32;
                    (pad_constant(im.view(), p, med), -(p as i64), -(p as i64))
                }
                Some(c0) => {
                    let half = ((1.0 + win) * 0.5 * diag_mm * ppm_t) as i64;
                    let (cx, cy) = ((c0[0] * s) as i64, (c0[1] * s) as i64);
                    let (ih, iw) = (im.nrows() as i64, im.ncols() as i64);
                    let (x0, y0) = ((cx - half).max(0), (cy - half).max(0));
                    let (x1, y1) = ((cx + half).min(iw), (cy + half).min(ih));
                    if x1 <= x0 || y1 <= y0 {
                        return Vec::new();
                    }
                    (
                        im.slice(s![y0 as usize..y1 as usize, x0 as usize..x1 as usize])
                            .to_owned(),
                        x0,
                        y0,
                    )
                }
            };
            let (rh, rw) = region.dim();
            let mut combos = Vec::new();
            for &th in rots {
                for &a in aspects {
                    for &flip in flips {
                        combos.push(GridParams { k, th, a, flip });
                    }
                }
            }
            let spec = std::sync::OnceLock::new();
            combos
                .par_iter()
                .filter_map(|&p| {
                    let (a, (w, h)) = affine_board(b, ppm_t, theta0 + p.th, p.a, p.flip);
                    if w >= rw || h >= rh || w < 16 || h < 12 {
                        return None;
                    }
                    let m = a * hi.t;
                    let tmpl = warp_forward(hi.img.view(), &m, w, h);
                    let msk = warp_forward(hi.mask.view(), &m, w, h).mapv(|v| u8::from(v > 0.99));
                    let spec: &ImageSpectrum =
                        spec.get_or_init(|| ImageSpectrum::new(region.view()));
                    let r = spec.match_template(tmpl.view(), Some(msk.view()));
                    let (mx, lx, ly) = max_loc(&r);
                    let hc = diag(1.0 / s, 1.0 / s)
                        * translate(lx as f64 + x0 as f64, ly as f64 + y0 as f64)
                        * a;
                    Some((mx, hc, p))
                })
                .collect()
        })
        .collect();
    per_scale.into_iter().flatten().collect()
}

/// First maximum in order (strict `>`), as the reference's loops pick it.
fn first_best<T: Clone>(items: &[(f64, T)]) -> Option<(f64, T)> {
    let mut best: Option<(f64, T)> = None;
    for (s, t) in items {
        if best.as_ref().is_none_or(|b| *s > b.0) {
            best = Some((*s, t.clone()));
        }
    }
    best
}

fn arange(start: f64, stop: f64, step: f64) -> Vec<f64> {
    let n = ((stop - start) / step).ceil().max(0.0) as usize;
    (0..n).map(|i| start + i as f64 * step).collect()
}

/// Exhaustive search, around a rough pose `h0`, for the pose whose rendered
/// checker pattern (squares ~4 px) best correlates with the image: scale x
/// in-plane rotation (and +90°) x aspect (tilt) x 180° flip, translation by
/// matchTemplate; then a finer pass around the optimum. A board -> image
/// affine good to ~1/4 square, or `None` if no template fit the window.
pub fn checker_search(b: &Board, gf: &Img, h0: &Matrix3<f64>) -> Option<(f64, Matrix3<f64>)> {
    let tsq = 4.0;
    let [cx, cy] = b.center();
    let c0 = project(h0, cx, cy);
    let ex = project(h0, cx + 1.0, cy);
    let theta0 = (ex[1] - c0[1]).atan2(ex[0] - c0[0]);
    let ppm0 = px_per_mm(b, h0);
    let hi = hi_res(b, tsq);
    let rots_deg = arange(-9.0, 9.1, 3.0);
    let rots: Vec<f64> = rots_deg
        .iter()
        .map(|d| d.to_radians())
        .chain(rots_deg.iter().map(|d| PI / 2.0 + d.to_radians()))
        .collect();
    let scales = arange(0.70, 1.31, 0.04);
    let coarse = grid(
        b,
        gf,
        Some(c0),
        theta0,
        ppm0,
        &hi,
        tsq,
        0.6,
        &scales,
        &rots,
        &[0.93, 1.0, 1.07],
        &[false, true],
    );
    let (sc, (hc, p)) = first_best(
        &coarse
            .into_iter()
            .map(|(s, h, p)| (s, (h, p)))
            .collect::<Vec<_>>(),
    )?;
    // Fine pass: 3° steps leave the end columns up to ~1/3 square off.
    let fs: Vec<f64> = arange(0.97, 1.031, 0.01).iter().map(|v| p.k * v).collect();
    let fr: Vec<f64> = arange(-1.5, 1.6, 0.5)
        .iter()
        .map(|d| p.th + d.to_radians())
        .collect();
    let fa: Vec<f64> = [0.96, 0.98, 1.0, 1.02, 1.04]
        .iter()
        .map(|v| p.a * v)
        .collect();
    let fine = grid(
        b,
        gf,
        Some(c0),
        theta0,
        ppm0,
        &hi,
        tsq,
        0.6,
        &fs,
        &fr,
        &fa,
        &[p.flip],
    );
    match first_best(&fine.into_iter().map(|(s, h, _)| (s, h)).collect::<Vec<_>>()) {
        Some((sc2, hc2)) if sc2 > sc => Some((sc2, hc2)),
        _ => Some((sc, hc)),
    }
}

/// Whole-image search for the checker pattern (squares ~4 px) over board
/// widths of 300-8000 px and coarse orientations: finds boards the outline
/// locator misses (close boards, boards beside bright clutter, boards running
/// off the frame). Up to `k` distinct `(score, pose)`.
pub fn locate_checker(b: &Board, gf: &Img, k: usize) -> Vec<Candidate> {
    let tsq = 4.0;
    let hi = hi_res(b, tsq);
    let widths: Vec<f64> = arange(300f64.ln(), 8000f64.ln(), 1.1f64.ln())
        .iter()
        .map(|v| v.exp())
        .collect();
    let scales: Vec<f64> = widths.iter().map(|w| w / b.sheet_w()).collect();
    let base = [-6.0f64, -3.0, 0.0, 3.0, 6.0];
    let rots: Vec<f64> = base
        .iter()
        .map(|d| d.to_radians())
        .chain(base.iter().map(|d| PI / 2.0 + d.to_radians()))
        .collect();
    let mut res = grid(
        b,
        gf,
        None,
        0.0,
        1.0,
        &hi,
        tsq,
        0.0,
        &scales,
        &rots,
        &[1.0],
        &[false, true],
    );
    res.sort_by(|a, c| c.0.total_cmp(&a.0));
    let [cx, cy] = b.center();
    let mut out = Vec::new();
    let mut centers: Vec<([f64; 2], f64)> = Vec::new();
    for (sc, h, _) in res {
        let c = project(&h, cx, cy);
        let wpx = px_per_mm(b, &h) * b.sheet_w();
        if centers
            .iter()
            .any(|(c2, w2)| (c[0] - c2[0]).hypot(c[1] - c2[1]) < 0.3 * wpx.max(*w2))
        {
            continue;
        }
        centers.push((c, wpx));
        out.push(Candidate { score: sc, h });
        if out.len() >= k {
            break;
        }
    }
    out
}

// ------------------------------------------------------------------ global fit

/// The projected sheet must be a convex quad of sane size, opposite sides
/// within 2x of each other, and its width:height within 4x of the printed
/// sheet's. The last is not in the reference: a diverging ECC can end on a
/// sliver (on FSL-07 frame 016, 63:1 for a 1.34:1 sheet) that passes the
/// other tests, and the reference rejected its own only because it happened
/// to be a little longer than the size limit. A 60° tilt changes the ratio
/// about 2x.
pub(crate) fn plausible(b: &Board, h: &Matrix3<f64>, shape: (usize, usize)) -> bool {
    let q: Vec<[f64; 2]> = b
        .sheet_quad()
        .iter()
        .map(|p| project(h, p[0], p[1]))
        .collect();
    if q.iter().any(|p| !p[0].is_finite() || !p[1].is_finite()) || !is_convex(&q) {
        return false;
    }
    let l: Vec<f64> = (0..4)
        .map(|i| (q[i][0] - q[(i + 1) % 4][0]).hypot(q[i][1] - q[(i + 1) % 4][1]))
        .collect();
    let lmin = l.iter().copied().fold(f64::INFINITY, f64::min);
    let lmax = l.iter().copied().fold(0.0, f64::max);
    if lmin < 20.0
        || l[0] / l[2] > 2.0
        || l[2] / l[0] > 2.0
        || l[1] / l[3] > 2.0
        || l[3] / l[1] > 2.0
    {
        return false;
    }
    let aspect = (0.5 * (l[0] + l[2])) / (0.5 * (l[1] + l[3])) / (b.sheet_w() / b.sheet_h());
    if !(0.25..=4.0).contains(&aspect) {
        return false;
    }
    lmax < 6.0 * shape.0.max(shape.1) as f64
}

/// Coarse-to-fine ECC on the checker pattern from a pose already good to
/// ~1/4 square: affine below 10 px squares (perspective poorly
/// constrained), homography above. A level that fails keeps the previous
/// estimate. `None` if the starting pose is implausible.
pub fn ecc_global(
    b: &Board,
    gf: &Img,
    h: &Matrix3<f64>,
    levels: &[f64],
    iters: usize,
) -> Option<(Matrix3<f64>, f64)> {
    if !plausible(b, h, gf.dim()) {
        return None;
    }
    let mut h = *h;
    let mut corr = -1.0;
    let [sx0, sy0, sx1, sy1] = b.sheet;
    for &tsq in levels {
        let ppm_img = px_per_mm(b, &h);
        let s = (tsq / (ppm_img * b.square)).min(1.0);
        let im = shrink(gf, s);
        let r = render(b, sx0, sy0, sx1, sy1, ppm_img * s, None, 4);
        let sm = diag(s, s);
        let w0 = normalized(sm * h * r.t);
        let motion = if tsq < 10.0 {
            Motion::Affine
        } else {
            Motion::Homography
        };
        // Crop the input around the board: the ECC only reads where the
        // template lands, and the full frame costs 12 MP per level.
        let (th, tw) = r.img.dim();
        let pts: Vec<[f64; 2]> = [
            (0.0, 0.0),
            (tw as f64, 0.0),
            (0.0, th as f64),
            (tw as f64, th as f64),
        ]
        .iter()
        .map(|&(x, y)| project(&w0, x, y))
        .collect();
        let (bx0, bx1) = pts.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |m, p| {
            (m.0.min(p[0]), m.1.max(p[0]))
        });
        let (by0, by1) = pts.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |m, p| {
            (m.0.min(p[1]), m.1.max(p[1]))
        });
        let margin = (0.5 * (bx1 - bx0).max(by1 - by0)).max(32.0);
        let (ih, iw) = im.dim();
        let cx0 = ((bx0 - margin).floor().max(0.0) as usize).min(iw.saturating_sub(1));
        let cy0 = ((by0 - margin).floor().max(0.0) as usize).min(ih.saturating_sub(1));
        let cx1 = ((bx1 + margin).ceil().max(0.0) as usize).clamp(cx0 + 1, iw);
        let cy1 = ((by1 + margin).ceil().max(0.0) as usize).clamp(cy0 + 1, ih);
        let crop = im.slice(s![cy0..cy1, cx0..cx1]);
        let to_crop = translate(-(cx0 as f64), -(cy0 as f64));
        for gfs in [1usize, 3] {
            let mut w = to_crop * w0;
            if motion == Motion::Affine {
                w[(2, 0)] = 0.0;
                w[(2, 1)] = 0.0;
                w[(2, 2)] = 1.0;
            }
            let Ok(c) = find_transform_ecc(
                r.img.view(),
                crop,
                Some(r.mask.view()),
                None,
                &mut w,
                motion,
                iters,
                1e-6,
                gfs,
            ) else {
                continue;
            };
            let w = translate(cx0 as f64, cy0 as f64) * w;
            let (Some(si), Some(ti)) = (sm.try_inverse(), r.t.try_inverse()) else {
                continue;
            };
            let hn = normalized(si * w * ti);
            if plausible(b, &hn, gf.dim()) {
                h = hn;
                corr = c;
                break;
            }
        }
        if s >= 1.0 {
            break;
        }
    }
    Some((h, corr))
}

/// Pearson correlation of `tmpl` with the image warped onto it by `w`
/// (template px -> image px), over the mask where the image is defined;
/// `None` if that is under max(50, 20% of the mask) pixels (a pose mostly off
/// the frame can correlate by chance over a few).
fn masked_corr(tmpl: &Img, mask: &Array2<u8>, im: &Img, w: &Matrix3<f64>) -> Option<f64> {
    let imv = im.view();
    let (th, tw) = tmpl.dim();
    let (mut n, mut nm) = (0usize, 0usize);
    let (mut st, mut si, mut stt, mut sii, mut sti) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for y in 0..th {
        for x in 0..tw {
            if mask[[y, x]] == 0 {
                continue;
            }
            nm += 1;
            let p = project(w, x as f64, y as f64);
            let v = super::imgproc::sample_bilinear(&imv, p[0], p[1], f32::NAN);
            if !v.is_finite() {
                continue;
            }
            let (a, c) = (tmpl[[y, x]] as f64, v as f64);
            n += 1;
            st += a;
            si += c;
            stt += a * a;
            sii += c * c;
            sti += a * c;
        }
    }
    if (n as f64) < 50f64.max(0.2 * nm as f64) {
        return None;
    }
    let nf = n as f64;
    let cov = sti - st * si / nf;
    let vt = (stt - st * st / nf).max(0.0);
    let vi = (sii - si * si / nf).max(0.0);
    Some(cov / ((vt * vi).sqrt() + 1e-9))
}

/// How well `h` explains the checker pattern: the sheet-only model's
/// correlation with the image at ~`tsq` px squares.
fn board_score(b: &Board, gf: &Img, h: &Matrix3<f64>, tsq: f64) -> Option<f64> {
    let ppm = px_per_mm(b, h);
    let s = (tsq / (ppm * b.square)).min(1.0);
    let im = shrink(gf, s);
    let [sx0, sy0, sx1, sy1] = b.sheet;
    let r = render(b, sx0, sy0, sx1, sy1, ppm * s, None, 4);
    masked_corr(&r.img, &r.mask, &im, &normalized(diag(s, s) * h * r.t))
}

/// [`board_score`] minus its mean with the model shifted one square in x and
/// in y. The shift swaps dark and light but barely moves the outline, so a
/// real board swings from +c to about -c (specificity ~2c), while a bright
/// blob that merely resembles the outline scores ~0.
///
/// `None` when any of the three cannot be measured (too little of the model
/// on the frame). The reference scored those -1 and subtracted it like a
/// correlation, so a degenerate pose (a sliver mostly off the frame) whose
/// shifted copies fell off the frame scored a specificity of ~1.4, above real
/// boards; on FSL-07 frame 014 an ECC run that diverged into such a pose won.
pub fn checker_specificity(b: &Board, gf: &Img, h: &Matrix3<f64>) -> Option<f64> {
    let tsq = 5.0;
    let sq = b.square;
    let scores: Vec<Option<f64>> = [Matrix3::identity(), translate(sq, 0.0), translate(0.0, sq)]
        .par_iter()
        .map(|t| board_score(b, gf, &(h * t), tsq))
        .collect();
    Some(scores[0]? - 0.5 * (scores[1]? + scores[2]?))
}

/// The checker pattern alone is invariant to 90° turns about a lattice point
/// and to whole-square shifts, so a fit can lock on transposed or shifted and
/// still match most squares. Try every such symmetry (that still overlaps the
/// fitted lattice) and keep the one whose full model (squares, margins,
/// outline) best explains the image. Returns the pose, its score, and
/// whether it changed.
pub fn lattice_disambiguate(b: &Board, gf: &Img, h: &Matrix3<f64>) -> (Matrix3<f64>, f64, bool) {
    let (max_shift, tsq) = (20i64, 5.0);
    let sq = b.square;
    let ppm = px_per_mm(b, h);
    let s = (tsq / (ppm * sq)).min(1.0);
    let im = shrink(gf, s);
    let [sx0, sy0, sx1, sy1] = b.sheet;
    let r = render(b, sx0, sy0, sx1, sy1, ppm * s, None, 4);
    let sm = diag(s, s);
    let [cx, cy] = b.center();
    let (nc, nr) = (b.cols as f64, b.rows as f64);
    let mut ms = Vec::new();
    for k in 0..4 {
        let (c, sn) = ([1.0, 0.0, -1.0, 0.0][k], [0.0, 1.0, 0.0, -1.0][k]);
        let rot = Matrix3::new(c, -sn, 0.0, sn, c, 0.0, 0.0, 0.0, 1.0);
        for dx in -max_shift..=max_shift {
            for dy in -max_shift..=max_shift {
                let m = rot * translate(dx as f64 * sq, dy as f64 * sq);
                let q = project(&m, cx, cy);
                if (-sq * 4.0..=(nc + 3.0) * sq).contains(&q[0])
                    && (-sq * 4.0..=(nr + 3.0) * sq).contains(&q[1])
                {
                    ms.push((k == 0 && dx == 0 && dy == 0, m));
                }
            }
        }
    }
    let scores: Vec<f64> = ms
        .par_iter()
        .map(|(_, m)| {
            masked_corr(&r.img, &r.mask, &im, &normalized(sm * h * m * r.t)).unwrap_or(-1.0)
        })
        .collect();
    let mut best = (-2.0, *h, false);
    for ((ident, m), sc) in ms.iter().zip(scores) {
        if sc > best.0 {
            best = (sc, h * m, !ident);
        }
    }
    (best.1, best.0, best.2)
}

// ------------------------------------------------------------------ corners

/// Is each printed square where `h` says, with the expected shade? The
/// central half of every square (outer ring included) against its four
/// neighbours: a visible square is lighter (or darker) than them as printed.
/// Returns `vis[(row + 1), (col + 1)]` and the median contrast it was judged
/// against.
fn square_visibility(b: &Board, gf: &Img, h: &Matrix3<f64>) -> (Array2<bool>, f64) {
    let ppc = 12usize;
    let (nc, nr) = (b.cols + 1, b.rows + 1);
    let sq = b.square;
    let ppm_w = ppc as f64 / sq;
    let t = Matrix3::new(
        1.0 / ppm_w,
        0.0,
        -sq + 0.5 / ppm_w,
        0.0,
        1.0 / ppm_w,
        -sq + 0.5 / ppm_w,
        0.0,
        0.0,
        1.0,
    );
    let wp = super::imgproc::warp_inverse(gf.view(), &(h * t), nc * ppc, nr * ppc, f32::NAN);
    let q = ppc / 4;
    let mut valid = Array2::<bool>::from_elem((nr, nc), false);
    let mut m = Array2::<f64>::from_elem((nr, nc), f64::NAN);
    for r in 0..nr {
        for c in 0..nc {
            let cell = wp.slice(s![
                r * ppc + q..r * ppc + ppc - q,
                c * ppc + q..c * ppc + ppc - q
            ]);
            let fin: Vec<f64> = cell
                .iter()
                .filter(|v| v.is_finite())
                .map(|&v| v as f64)
                .collect();
            if fin.len() as f64 / cell.len() as f64 > 0.3 {
                valid[[r, c]] = true;
                m[[r, c]] = fin.iter().sum::<f64>() / fin.len() as f64;
            }
        }
    }
    let at = |r: i64, c: i64| -> f64 {
        if r < 0 || c < 0 || r >= nr as i64 || c >= nc as i64 {
            f64::NAN
        } else {
            m[[r as usize, c as usize]]
        }
    };
    let mut sc = Array2::<f64>::from_elem((nr, nc), f64::NAN);
    for r in 0..nr {
        for c in 0..nc {
            let (ri, ci) = (r as i64, c as i64);
            let nb: Vec<f64> = [
                at(ri - 1, ci),
                at(ri + 1, ci),
                at(ri, ci - 1),
                at(ri, ci + 1),
            ]
            .into_iter()
            .filter(|v| !v.is_nan())
            .collect();
            let nbm = if nb.is_empty() {
                f64::NAN
            } else {
                nb.iter().sum::<f64>() / nb.len() as f64
            };
            let light = ((ri - 1) + (ci - 1)).rem_euclid(2) == 1;
            sc[[r, c]] = (m[[r, c]] - nbm) * if light { 1.0 } else { -1.0 };
        }
    }
    let rf = nan_median(
        sc.iter()
            .zip(valid.iter())
            .filter(|(_, v)| **v)
            .map(|(s, _)| *s),
    )
    .unwrap_or(f64::NAN);
    let vis = Array2::from_shape_fn((nr, nc), |(r, c)| {
        valid[[r, c]] && sc[[r, c]].is_finite() && sc[[r, c]] > 0.35 * rf
    });
    (vis, rf)
}

/// [`square_visibility`] for one square (col `i`, row `j`; -1 = the outer
/// ring) under a local affine `l` (board mm -> image px), so it follows lens
/// distortion the global model misses.
fn cell_visible_local(b: &Board, gf: &Img, l: &Matrix3<f64>, i: i64, j: i64, rf: f64) -> bool {
    let (h, w) = gf.dim();
    let n = 5;
    let t: Vec<f64> = (0..n)
        .map(|a| (a as f64 + 0.5) / n as f64 * 0.5 + 0.25)
        .collect();
    let mut means = Vec::with_capacity(5);
    for (di, dj) in [(0i64, 0i64), (-1, 0), (1, 0), (0, -1), (0, 1)] {
        let (mut sum, mut cnt, mut ins) = (0.0, 0usize, 0usize);
        for &vv in &t {
            for &uu in &t {
                let xm = (i + di) as f64 * b.square + uu * b.square;
                let ym = (j + dj) as f64 * b.square + vv * b.square;
                let x = l[(0, 0)] * xm + l[(0, 1)] * ym + l[(0, 2)];
                let y = l[(1, 0)] * xm + l[(1, 1)] * ym + l[(1, 2)];
                if x >= 0.0 && x < (w - 1) as f64 && y >= 0.0 && y < (h - 1) as f64 {
                    ins += 1;
                    sum += gf[[y as usize, x as usize]] as f64;
                    cnt += 1;
                }
            }
        }
        means.push(if (ins as f64) / ((n * n) as f64) < 0.3 {
            f64::NAN
        } else {
            sum / cnt as f64
        });
    }
    if !means[0].is_finite() {
        return false;
    }
    let nb: Vec<f64> = means[1..]
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    if nb.is_empty() {
        return false;
    }
    let nbm = nb.iter().sum::<f64>() / nb.len() as f64;
    let sgn = if (i + j).rem_euclid(2) == 1 {
        1.0
    } else {
        -1.0
    };
    (means[0] - nbm) * sgn > 0.35 * rf
}

/// Affine board mm -> image px from accepted corners within `rad` of
/// `(r0, c0)` (`exclude`: not the corner itself). `None` under 4 corners or
/// when they are collinear.
fn local_affine(
    b: &Board,
    acc: &[Option<[f64; 2]>],
    r0: i64,
    c0: i64,
    rad: i64,
    exclude: bool,
) -> Option<Matrix3<f64>> {
    let mut src: Vec<(i64, i64)> = Vec::new();
    let mut dst: Vec<[f64; 2]> = Vec::new();
    for dr in -rad..=rad {
        for dc in -rad..=rad {
            if exclude && dr == 0 && dc == 0 {
                continue;
            }
            let (r, c) = (r0 + dr, c0 + dc);
            if r < 0 || c < 0 || r >= b.rows as i64 || c >= b.cols as i64 {
                continue;
            }
            if let Some(p) = acc[r as usize * b.cols + c as usize] {
                src.push((c, r));
                dst.push(p);
            }
        }
    }
    if src.len() < 4 {
        return None;
    }
    // Rank < 2 means collinear: exact on the integer grid.
    let (ox, oy) = src[0];
    let first_dir = src
        .iter()
        .find(|&&(x, y)| (x, y) != (ox, oy))
        .map(|&(x, y)| (x - ox, y - oy))?;
    if src
        .iter()
        .all(|&(x, y)| (x - ox) * first_dir.1 - (y - oy) * first_dir.0 == 0)
    {
        return None;
    }
    // Least squares with an intercept, solved centred.
    let n = src.len() as f64;
    let sq = b.square;
    let xs: Vec<[f64; 2]> = src
        .iter()
        .map(|&(c, r)| [c as f64 * sq, r as f64 * sq])
        .collect();
    let mx = [
        xs.iter().map(|p| p[0]).sum::<f64>() / n,
        xs.iter().map(|p| p[1]).sum::<f64>() / n,
    ];
    let md = [
        dst.iter().map(|p| p[0]).sum::<f64>() / n,
        dst.iter().map(|p| p[1]).sum::<f64>() / n,
    ];
    let (mut sxx, mut sxy, mut syy) = (0.0, 0.0, 0.0);
    let mut sxd = [[0.0; 2]; 2]; // [out][in]
    for (p, d) in xs.iter().zip(&dst) {
        let (u, v) = (p[0] - mx[0], p[1] - mx[1]);
        sxx += u * u;
        sxy += u * v;
        syy += v * v;
        for o in 0..2 {
            sxd[o][0] += (d[o] - md[o]) * u;
            sxd[o][1] += (d[o] - md[o]) * v;
        }
    }
    let det = sxx * syy - sxy * sxy;
    if det == 0.0 {
        return None;
    }
    let mut l = Matrix3::identity();
    for o in 0..2 {
        let a = (sxd[o][0] * syy - sxd[o][1] * sxy) / det;
        let c = (sxd[o][1] * sxx - sxd[o][0] * sxy) / det;
        l[(o, 0)] = a;
        l[(o, 1)] = c;
        l[(o, 2)] = md[o] - a * mx[0] - c * mx[1];
    }
    Some(l)
}

fn affine_scale(l: &Matrix3<f64>) -> f64 {
    (l[(0, 0)] * l[(1, 1)] - l[(0, 1)] * l[(1, 0)]).abs().sqrt()
}

/// Quadratic basis in image position, normalised by the frame size.
fn poly2(p: [f64; 2], w: f64, h: f64) -> [f64; 6] {
    let (x, y) = (p[0] / w - 0.5, p[1] / h - 0.5);
    [1.0, x, y, x * x, x * y, y * y]
}

/// The correction to the visible corner: `d(x, y) = cornerSubPix - patch fit`,
/// quadratic in image position, fitted robustly over corners with all four
/// adjacent squares visible whose cornerSubPix moved under 0.1 square, then
/// shrunk toward zero where it is not well above its own uncertainty (on
/// faint boards cornerSubPix is noisy, and an unshrunk field adds error).
/// `None` under 30 such corners.
fn visible_corner_field(
    b: &Board,
    g: ArrayView2<u8>,
    acc: &[Option<[f64; 2]>],
    adj_visible: &dyn Fn(i64, i64) -> usize,
) -> Option<impl Fn([f64; 2]) -> [f64; 2] + use<>> {
    let (h, w) = g.dim();
    let (wf, hf) = (w as f64, h as f64);
    let jobs: Vec<(usize, [f64; 2], usize, f64)> = (0..acc.len())
        .filter_map(|k| {
            let q = acc[k]?;
            let (r, c) = b.rc(k);
            if adj_visible(r as i64, c as i64) < 4 {
                return None;
            }
            let l = local_affine(b, acc, r as i64, c as i64, 1, false)?;
            let sq = affine_scale(&l) * b.square;
            let win = (0.3 * sq).clamp(4.0, 30.0) as usize;
            let wn = win as f64;
            if !(wn + 2.0 < q[0] && q[0] < wf - wn - 3.0 && wn + 2.0 < q[1] && q[1] < hf - wn - 3.0)
            {
                return None;
            }
            Some((k, q, win, sq))
        })
        .collect();
    let found: Vec<Option<([f64; 2], [f64; 2])>> = jobs
        .par_iter()
        .map(|&(_, q, win, sq)| {
            let q32 = [q[0] as f32 as f64, q[1] as f32 as f64];
            let sp = corner_subpix(g, q32, win, 100, 1e-4);
            let d = [sp[0] as f32 as f64 - q[0], sp[1] as f32 as f64 - q[1]];
            (d[0].hypot(d[1]) < (0.1 * sq).min(3.0)).then_some((q, d))
        })
        .collect();
    let (pts, ds): (Vec<[f64; 2]>, Vec<[f64; 2]>) = found.into_iter().flatten().unzip();
    if pts.len() < 30 {
        return None;
    }
    let n = pts.len();
    let a = DMatrix::from_fn(n, 6, |i, j| poly2(pts[i], wf, hf)[j]);
    let d = DMatrix::from_fn(n, 2, |i, j| ds[i][j]);
    let lstsq = |keep: &[bool]| -> DMatrix<f64> {
        let idx: Vec<usize> = (0..n).filter(|&i| keep[i]).collect();
        let ak = a.select_rows(&idx);
        let dk = d.select_rows(&idx);
        ak.svd(true, true)
            .solve(&dk, 1e-12)
            .unwrap_or_else(|_| DMatrix::zeros(6, 2))
    };
    let mut keep = vec![true; n];
    let mut co = DMatrix::zeros(6, 2);
    for _ in 0..3 {
        co = lstsq(&keep);
        let res = &d - &a * &co;
        let r: Vec<f64> = (0..n).map(|i| res[(i, 0)].hypot(res[(i, 1)])).collect();
        let mad = nan_median((0..n).filter(|&i| keep[i]).map(|i| r[i])).unwrap_or(0.0) + 1e-6;
        keep = r.iter().map(|&v| v < 3.0 * mad).collect();
    }
    let idx: Vec<usize> = (0..n).filter(|&i| keep[i]).collect();
    if idx.is_empty() {
        return None;
    }
    let ak = a.select_rows(&idx);
    let res = d.select_rows(&idx) - &ak * &co;
    let sig = 1.4826 * nan_median(res.iter().map(|v| v.abs())).unwrap_or(0.0) + 1e-6;
    let ata = ak.transpose() * &ak;
    let cov = ata.clone().try_inverse().unwrap_or_else(|| {
        ata.pseudo_inverse(1e-15)
            .unwrap_or_else(|_| DMatrix::zeros(6, 6))
    }) * (sig * sig);
    Some(move |q: [f64; 2]| {
        let p = poly2(q, wf, hf);
        let av = DMatrix::from_row_slice(1, 6, &p);
        let f = &av * &co;
        let se2 = (&av * &cov * av.transpose())[(0, 0)];
        let shrink = |f: f64| {
            let den = f * f + 4.0 * se2;
            if den > 0.0 { f * f * f / den } else { 0.0 }
        };
        [shrink(f[(0, 0)]), shrink(f[(0, 1)])]
    })
}

/// Per-corner refinement that copes with occlusion and lens distortion; see
/// the module docs, steps 6-7.
pub fn refine_corners(b: &Board, g: ArrayView2<u8>, gf: &Img, h: &Matrix3<f64>) -> Corners {
    refine_corners_impl(b, g, gf, h, Steps::default())
}

/// A corner patch's ECC: homography first, since on close boards perspective
/// changes the square size across the patch and an affine fit pulls the
/// centre toward the larger squares (3 px on P1290001); affine, restarted
/// from `w0`, if that fails. `None` if both fail.
pub(crate) fn ecc_homography_then_affine(
    w0: Matrix3<f64>,
    mut run: impl FnMut(Motion, &mut Matrix3<f64>) -> Result<f64, super::ecc::EccError>,
) -> Option<(Matrix3<f64>, f64)> {
    let mut w = w0;
    if let Ok(c) = run(Motion::Homography, &mut w) {
        return Some((w, c));
    }
    let mut w = w0;
    run(Motion::Affine, &mut w).ok().map(|c| (w, c))
}

/// Pixels of a fitted corner patch that the board cannot explain: glare,
/// weed, a fish. `templ` is the rendered patch, `mask` the pixels it was fit
/// on, `seen` the image warped into the patch's frame by the fit, `edge_px`
/// each pixel's distance to the nearest printed edge, `band` the blur band
/// around an edge.
///
/// Each pixel's excess: inside a square, its distance from the printed
/// level there (the dark and light levels are medians over the squares'
/// interiors, so the outliers cannot drag them); within the band of an
/// edge, where a blurred or slightly misregistered edge legitimately takes
/// any value between the two levels, how far it lies outside that range.
/// The excess is averaged over a window the band's size, and flagged where
/// that average exceeds a tenth of the board's contrast (or the patch's own
/// typical level plus 6 robust spreads, if more). Averaging is what tells an
/// occluder from texture: glare is a solid region and keeps its level, while
/// print grain, noise and JPEG ringing are scattered pixels and do not (on
/// a clean real board, single pixels pass a tenth of contrast in most
/// patches). Flags are grown by the band, which an occluder's blurred rim
/// spans. `None` when under 20 pixels are flagged.
///
/// Square-level visibility misses these: a printed-light square under glare
/// is lighter than its neighbours, as a light square should be, and half a
/// square can be glare and the other half good.
fn occluded_pixels(
    templ: &Img,
    mask: &Array2<u8>,
    seen: &Img,
    edge_px: &Array2<f32>,
    band: f32,
) -> Option<Array2<bool>> {
    let used = |p: (usize, usize)| mask[p] != 0 && seen[p].is_finite();
    let interior = |p: (usize, usize)| used(p) && edge_px[p] > band;
    let level = |light: bool| {
        nan_median(
            templ
                .indexed_iter()
                .filter(|&(p, &t)| interior(p) && (t >= 0.5) == light)
                .map(|(p, _)| seen[p] as f64),
        )
    };
    let (dark, light) = (level(false)?, level(true)?);
    let gain = light - dark;
    let (lo, hi) = (dark.min(light), dark.max(light));
    let excess = Array2::from_shape_fn(templ.dim(), |p| {
        let v = seen[p] as f64;
        if !used(p) {
            f64::NAN
        } else if edge_px[p] > band {
            (v - gain * templ[p] as f64 - dark).abs()
        } else {
            (v - hi).max(lo - v).max(0.0)
        }
    });
    let r = band.ceil() as usize;
    let smooth = box_mean(&excess, r);
    let typical: Vec<f64> = smooth
        .indexed_iter()
        .filter(|&(p, v)| interior(p) && v.is_finite())
        .map(|(_, &v)| v)
        .collect();
    let base = nan_median(typical.iter().copied())?;
    let spread = 1.4826 * nan_median(typical.iter().map(|v| (v - base).abs()))?;
    let thr = (gain.abs() / 10.0).max(base + 6.0 * spread);
    let flag = Array2::from_shape_fn(templ.dim(), |p| used(p) && smooth[p] > thr);
    if flag.iter().filter(|&&f| f).count() < 20 {
        return None;
    }
    Some(dilate(&flag, r))
}

/// Mean of the finite values in each `(2r + 1)^2` window; NaN where under
/// half the window is finite.
fn box_mean(v: &Array2<f64>, r: usize) -> Array2<f64> {
    let (h, w) = v.dim();
    // Summed-area tables of the values and of the count, one row/col padded.
    let mut sum = Array2::<f64>::zeros((h + 1, w + 1));
    let mut cnt = Array2::<f64>::zeros((h + 1, w + 1));
    for y in 0..h {
        for x in 0..w {
            let (a, c) = if v[[y, x]].is_finite() {
                (v[[y, x]], 1.0)
            } else {
                (0.0, 0.0)
            };
            sum[[y + 1, x + 1]] = a + sum[[y, x + 1]] + sum[[y + 1, x]] - sum[[y, x]];
            cnt[[y + 1, x + 1]] = c + cnt[[y, x + 1]] + cnt[[y + 1, x]] - cnt[[y, x]];
        }
    }
    let rect = |t: &Array2<f64>, y0: usize, y1: usize, x0: usize, x1: usize| {
        t[[y1, x1]] - t[[y0, x1]] - t[[y1, x0]] + t[[y0, x0]]
    };
    Array2::from_shape_fn((h, w), |(y, x)| {
        let (y0, y1) = (y.saturating_sub(r), (y + r + 1).min(h));
        let (x0, x1) = (x.saturating_sub(r), (x + r + 1).min(w));
        let n = rect(&cnt, y0, y1, x0, x1);
        if 2.0 * n < ((y1 - y0) * (x1 - x0)) as f64 {
            f64::NAN
        } else {
            rect(&sum, y0, y1, x0, x1) / n
        }
    })
}

/// Per pixel, how many of `m` are set in its `(2r + 1)^2` window (clipped to
/// the image), and how many cells that window has: a summed-area table, so
/// the cost does not grow with `r`.
fn window_counts(m: &Array2<bool>, r: usize) -> Array2<(u32, u32)> {
    let (h, w) = m.dim();
    let mut sat = Array2::<u32>::zeros((h + 1, w + 1));
    for y in 0..h {
        for x in 0..w {
            sat[[y + 1, x + 1]] =
                u32::from(m[[y, x]]) + sat[[y, x + 1]] + sat[[y + 1, x]] - sat[[y, x]];
        }
    }
    Array2::from_shape_fn((h, w), |(y, x)| {
        let (y0, y1) = (y.saturating_sub(r), (y + r + 1).min(h));
        let (x0, x1) = (x.saturating_sub(r), (x + r + 1).min(w));
        let set = sat[[y1, x1]] + sat[[y0, x0]] - sat[[y0, x1]] - sat[[y1, x0]];
        (set, ((y1 - y0) * (x1 - x0)) as u32)
    })
}

/// Grow `m` by a `(2r + 1)^2` square.
fn dilate(m: &Array2<bool>, r: usize) -> Array2<bool> {
    window_counts(m, r).mapv(|(set, _)| set > 0)
}

/// Morphological opening of `m` by a `(2r + 1)^2` square: what is left of
/// it after removing everything narrower than the square.
fn open_bool(m: &Array2<bool>, r: usize) -> Array2<bool> {
    let eroded = window_counts(m, r).mapv(|(set, cells)| set == cells);
    dilate(&eroded, r)
}

/// Is the crossing at `c` (patch px) pinned from both sides under `mask`:
/// each of the four edge arms leaving it (the patch is axis-aligned with
/// the board) at least 40% unmasked between 0.15 and 1 square (`sq_px`)
/// out? Then an occluder across the crossing leaves it interpolated between
/// the edges beyond, as a cable does; one over it and one side of it (glare
/// reaching past the crossing) would leave it extrapolated, and it is not
/// measured.
fn arms_seen(mask: &Array2<u8>, c: [f64; 2], sq_px: f64) -> bool {
    let (h, w) = mask.dim();
    [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)]
        .iter()
        .all(|&(dx, dy): &(f64, f64)| {
            let (mut n, mut seen) = (0usize, 0usize);
            let steps = sq_px.ceil() as usize;
            for i in 0..=steps {
                let t = i as f64;
                if t < 0.15 * sq_px {
                    continue;
                }
                for o in -2i32..=2 {
                    let (x, y) = (c[0] + dx * t - dy * o as f64, c[1] + dy * t + dx * o as f64);
                    let (xi, yi) = (x.round(), y.round());
                    if xi < 0.0 || yi < 0.0 || xi >= w as f64 || yi >= h as f64 {
                        continue;
                    }
                    n += 1;
                    seen += usize::from(mask[[yi as usize, xi as usize]] != 0);
                }
            }
            n > 0 && seen as f64 >= 0.4 * n as f64
        })
}

/// Optional steps of [`refine_corners`], switchable for tests: the occlusion
/// refit in each corner fit (see `occluded_pixels`) and step 7, the
/// visible-corner shift.
#[derive(Clone, Copy)]
pub(crate) struct Steps {
    pub occlusion: bool,
    pub field: bool,
}

impl Default for Steps {
    fn default() -> Self {
        Self {
            occlusion: true,
            field: true,
        }
    }
}

/// [`refine_corners`] with its optional steps chosen.
pub(crate) fn refine_corners_impl(
    b: &Board,
    g: ArrayView2<u8>,
    gf: &Img,
    h: &Matrix3<f64>,
    steps: Steps,
) -> Corners {
    let Steps { occlusion, field } = steps;
    let (half_sq, min_corr, rel_corr, seed_move, grow_move, max_dev) =
        (2i64, 0.2f64, 0.5, 0.15, 0.15, 0.05);
    let (ih, iw) = gf.dim();
    let n = b.n_corners();
    let sq = b.square;
    let (nc, nr) = (b.cols as i64, b.rows as i64);
    let (mut vis, vref) = square_visibility(b, gf, h);
    let mut cc = vec![-1.0f64; n];

    let adj = |vis: &Array2<bool>, ri: i64, ci: i64| -> usize {
        [(-1, -1), (-1, 0), (0, -1), (0, 0)]
            .iter()
            .filter(|(dr, dc)| vis[[(ri + dr + 1) as usize, (ci + dc + 1) as usize]])
            .count()
    };

    // ECC of corner k's (2 hs)^2-square patch from local map `l`:
    // (point, corr, square size px).
    let fit_one = |vis: &Array2<bool>,
                   k: usize,
                   l: &Matrix3<f64>|
     -> Option<([f64; 2], f64, f64)> {
        let r = half_sq as f64 * sq;
        let [x, y] = b.obj(k);
        let ppm = affine_scale(l);
        let pb = cv_round(ppm.ln() / 0.03);
        let ppm_q = (pb as f64 * 0.03).exp();
        let rend = render(b, x - r, y - r, x + r, y + r, ppm_q, None, 4);
        let (th, tw) = rend.img.dim();
        // Patch mask: on the sheet, and the square under each pixel visible.
        let col_of = |px: usize| -> usize {
            let u = x - r + (px as f64 + 0.5) / ppm_q;
            (((u / sq).floor() as i64).clamp(-1, nc - 1) + 1) as usize
        };
        let row_of = |py: usize| -> usize {
            let v = y - r + (py as f64 + 0.5) / ppm_q;
            (((v / sq).floor() as i64).clamp(-1, nr - 1) + 1) as usize
        };
        let cols: Vec<usize> = (0..tw).map(col_of).collect();
        let rows: Vec<usize> = (0..th).map(row_of).collect();
        let tmask = Array2::from_shape_fn((th, tw), |(py, px)| {
            rend.mask[[py, px]] & u8::from(vis[[rows[py], cols[px]]])
        });
        if (tmask.iter().map(|&v| v as usize).sum::<usize>() as f64) < 0.25 * (th * tw) as f64 {
            return None;
        }
        let a3 = l * rend.t;
        let corners: Vec<[f64; 2]> = [
            (0.0, 0.0),
            (tw as f64, 0.0),
            (0.0, th as f64),
            (tw as f64, th as f64),
        ]
        .iter()
        .map(|&(u, v)| project(&a3, u, v))
        .collect();
        let ctr = project(l, x, y);
        let edge = 0.4 * ppm * sq;
        if ctr[0] < edge
            || ctr[1] < edge
            || ctr[0] > (iw - 1) as f64 - edge
            || ctr[1] > (ih - 1) as f64 - edge
        {
            return None;
        }
        let pad = 0.5 * ppm * sq + 4.0;
        let xmin = corners.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
        let xmax = corners
            .iter()
            .map(|p| p[0])
            .fold(f64::NEG_INFINITY, f64::max);
        let ymin = corners.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
        let ymax = corners
            .iter()
            .map(|p| p[1])
            .fold(f64::NEG_INFINITY, f64::max);
        let (bx0, by0) = ((xmin - pad) as i64, (ymin - pad) as i64);
        let (bx1, by1) = ((xmax + pad) as i64, (ymax + pad) as i64);
        let crop = crop_replicate(gf.view(), bx0, by0, bx1, by1);
        let imask = Array2::from_shape_fn(crop.dim(), |(py, px)| {
            let (gx, gy) = (bx0 + px as i64, by0 + py as i64);
            u8::from(gx >= 0 && gy >= 0 && gx < iw as i64 && gy < ih as i64)
        });
        let w0 = translate(-(bx0 as f64), -(by0 as f64)) * a3;
        let ecc = |tmask: &Array2<u8>| {
            ecc_homography_then_affine(w0, |motion, w| {
                find_transform_ecc(
                    rend.img.view(),
                    crop.view(),
                    Some(tmask.view()),
                    Some(imask.view()),
                    w,
                    motion,
                    80,
                    1e-5,
                    1,
                )
            })
        };
        let (mut w, mut c) = ecc(&tmask)?;
        // Refit without what the board cannot explain (see
        // `occluded_pixels`); twice, as the first refit can expose more.
        let band = (2.5f64).max(0.15 * ppm_q * sq) as f32;
        let edge_px = Array2::from_shape_fn((th, tw), |(py, px)| {
            let to_line = |v: f64, lo: f64, hi: f64| {
                let g = (v / sq - (v / sq).round()).abs() * sq;
                g.min((v - lo).abs()).min((v - hi).abs())
            };
            let u = x - r + (px as f64 + 0.5) / ppm_q;
            let v = y - r + (py as f64 + 0.5) / ppm_q;
            let [sx0, sy0, sx1, sy1] = b.sheet;
            (to_line(u, sx0, sx1).min(to_line(v, sy0, sy1)) * ppm_q) as f32
        });
        let ct = project(&rend.t.try_inverse()?, x, y); // the corner, in patch px
        let mut tmask = tmask;
        let mut occluded = false;
        for _ in 0..if occlusion { 2 } else { 0 } {
            let seen = warp_inverse(crop.view(), &w, tw, th, f32::NAN);
            let Some(occ) = occluded_pixels(&rend.img, &tmask, &seen, &edge_px, band) else {
                break;
            };
            occluded = true;
            tmask.zip_mut_with(&occ, |m, &o| *m &= u8::from(!o));
            if (tmask.iter().map(|&v| v as usize).sum::<usize>() as f64) < 0.25 * (th * tw) as f64 {
                return None;
            }
            (w, c) = ecc(&tmask)?;
        }
        // With part of the patch occluded, the corner must be pinned by
        // edges on all four sides of it, not extrapolated from one (see
        // `arms_seen`). Only occluders wider than a square count: a cable
        // across the crossing leaves it interpolated, and well measured.
        if occluded {
            let gone = Array2::from_shape_fn(tmask.dim(), |p| rend.mask[p] != 0 && tmask[p] == 0);
            let wide = open_bool(&gone, (0.5 * ppm_q * sq).round() as usize);
            if !arms_seen(&wide.mapv(|o| u8::from(!o)), ct, ppm_q * sq) {
                return None;
            }
        }
        let q = project(&w, ct[0], ct[1]);
        Some(([q[0] + bx0 as f64, q[1] + by0 as f64], c, ppm * sq))
    };

    // 1-2. Seeds from the global model.
    let seeds: Vec<Option<([f64; 2], f64, f64)>> = (0..n)
        .into_par_iter()
        .map(|k| {
            let (ri, ci) = b.rc(k);
            if adj(&vis, ri as i64, ci as i64) < 3 {
                return None;
            }
            let [x, y] = b.obj(k);
            let p0 = project(h, x, y);
            let px = project(h, x + 1.0, y);
            let py = project(h, x, y + 1.0);
            let (a, bb, c, d) = (px[0] - p0[0], py[0] - p0[0], px[1] - p0[1], py[1] - p0[1]);
            let l = Matrix3::new(
                a,
                bb,
                p0[0] - a * x - bb * y,
                c,
                d,
                p0[1] - c * x - d * y,
                0.0,
                0.0,
                1.0,
            );
            let (q, corr, sqpx) = fit_one(&vis, k, &l)?;
            Some((q, corr, (q[0] - p0[0]).hypot(q[1] - p0[1]) / sqpx))
        })
        .collect();
    let projected: Vec<[f64; 2]> = (0..n)
        .map(|k| project(h, b.obj(k)[0], b.obj(k)[1]))
        .collect();
    if seeds.iter().all(Option::is_none) {
        return Corners {
            points: projected,
            ok: vec![false; n],
            local_corr: cc,
            anchored: false,
            visible: vis,
        };
    }
    for (k, s) in seeds.iter().enumerate() {
        if let Some((_, c, _)) = s {
            cc[k] = *c;
        }
    }
    let good: Vec<f64> = seeds
        .iter()
        .flatten()
        .filter(|s| s.2 <= seed_move)
        .map(|s| s.1)
        .collect();
    let thr = nan_median(good.iter().copied()).map_or(1.0, |m| min_corr.max(rel_corr * m));
    let mut acc: Vec<Option<[f64; 2]>> = seeds
        .iter()
        .map(|s| s.and_then(|(q, c, mv)| (c >= thr && mv <= seed_move).then_some(q)))
        .collect();

    // 3. Grow along the lattice from accepted corners.
    let mut tried = std::collections::HashSet::new();
    let mut changed = true;
    while changed {
        changed = false;
        for k in 0..n {
            if acc[k].is_some() {
                continue;
            }
            let (ri, ci) = b.rc(k);
            let (ri, ci) = (ri as i64, ci as i64);
            let Some(l) = local_affine(b, &acc, ri, ci, 2, true) else {
                continue;
            };
            // Re-judge the patch's squares with the local model: the global
            // one drifts off at the periphery of a distorted image.
            for dj in -half_sq..half_sq {
                for di in -half_sq..half_sq {
                    let (ii, jj) = (ci + di, ri + dj);
                    if (-1..=nc - 1).contains(&ii)
                        && (-1..=nr - 1).contains(&jj)
                        && !vis[[(jj + 1) as usize, (ii + 1) as usize]]
                    {
                        vis[[(jj + 1) as usize, (ii + 1) as usize]] =
                            cell_visible_local(b, gf, &l, ii, jj, vref);
                    }
                }
            }
            if adj(&vis, ri, ci) < 3 {
                continue;
            }
            let [x, y] = b.obj(k);
            let pred = project(&l, x, y);
            let sig = (
                ri,
                ci,
                (pred[0] / 2.0).floor() as i64,
                (pred[1] / 2.0).floor() as i64,
            );
            if !tried.insert(sig) {
                continue;
            }
            let Some((q, c, sqpx)) = fit_one(&vis, k, &l) else {
                continue;
            };
            cc[k] = c;
            if c >= thr && (q[0] - pred[0]).hypot(q[1] - pred[1]) <= grow_move * sqpx {
                acc[k] = Some(q);
                changed = true;
            }
        }
    }

    // 4. Neighbour consistency, twice: dropping one corner changes its
    // neighbours' predictions.
    for _ in 0..2 {
        let drop: Vec<usize> = (0..n)
            .filter(|&k| {
                let Some(q) = acc[k] else { return false };
                let (ri, ci) = b.rc(k);
                let Some(l) = local_affine(b, &acc, ri as i64, ci as i64, 2, true) else {
                    return false;
                };
                let [x, y] = b.obj(k);
                let pred = project(&l, x, y);
                (q[0] - pred[0]).hypot(q[1] - pred[1]) > max_dev * affine_scale(&l) * sq
            })
            .collect();
        for k in drop {
            acc[k] = None;
        }
    }

    // 7. Adopt the visible-corner definition.
    let vis_ref = &vis;
    let adj_now = |ri: i64, ci: i64| adj(vis_ref, ri, ci);
    let field = if field {
        visible_corner_field(b, g, &acc, &adj_now)
    } else {
        None
    };
    if let Some(field) = field {
        for q in acc.iter_mut().flatten() {
            let d = field(*q);
            q[0] += d[0];
            q[1] += d[1];
        }
    }
    let mut points = projected;
    let mut ok = vec![false; n];
    for k in 0..n {
        if let Some(q) = acc[k] {
            points[k] = q;
            ok[k] = true;
        }
    }
    // Indices are anchored if a visible board edge (the outer ring) fixes them.
    let (vr, vc) = vis.dim();
    let ring = vis
        .indexed_iter()
        .filter(|&((r, c), &v)| v && (r == 0 || c == 0 || r == vr - 1 || c == vc - 1))
        .count();
    Corners {
        points,
        ok,
        local_corr: cc,
        anchored: ring >= 3,
        visible: vis,
    }
}

// ------------------------------------------------------------------ numbering

/// Mean of `gf` over the box of half-side `hw` px about `p`; NaN if the box
/// leaves the frame.
fn box_at(gf: &Img, p: [f64; 2], hw: f64) -> f64 {
    let (h, w) = gf.dim();
    let (x0, x1) = ((p[0] - hw).round(), (p[0] + hw).round());
    let (y0, y1) = ((p[1] - hw).round(), (p[1] + hw).round());
    if !(x0 >= 0.0 && y0 >= 0.0 && x1 < w as f64 && y1 < h as f64) || x1 < x0 || y1 < y0 {
        return f64::NAN;
    }
    let v = gf.slice(s![y0 as usize..=y1 as usize, x0 as usize..=x1 as usize]);
    v.iter().map(|&x| x as f64).sum::<f64>() / v.len() as f64
}

/// Where the printed squares end, read off the frame: the whole-square shift
/// `(dx, dy)` that moves the corner numbering onto the board as printed, or
/// `None` if the frame does not show enough of the board's edges to say.
///
/// The squares run from column -1 to `cols - 1` (row -1 to `rows - 1`), and past them
/// the margin is plain white. So the squares in the column just beyond each
/// side are a checker column under a wrong numbering and blank under the right
/// one. Each column (row) of squares is read at its squares' centres, each
/// placed by an affine fitted to the accepted corners nearest it, so the read
/// follows lens distortion that the one homography cannot: on raw frames that
/// error reaches a third of a square at the board's edge, enough to read the
/// margin off the sheet. A column's checker strength is the median, over its
/// squares, of each square's mean minus its two neighbours' along the column,
/// signed by the printed parity, as a fraction of the interior columns'.
///
/// A turn of 180° plus a one-square shift lands every square on one of its own
/// shade, and only the margin tells the two apart: on raw frame P1290003 the
/// lattice step took it (see `raw_frame_is_numbered_as_printed`).
fn numbering_offset(b: &Board, gf: &Img, acc: &[Option<[f64; 2]>]) -> Option<(i64, i64)> {
    let sq = b.square;
    let (nc, nr) = (b.cols as i64, b.rows as i64);
    let mut affines: std::collections::HashMap<(i64, i64), Option<Matrix3<f64>>> =
        std::collections::HashMap::new();
    let mut read = |i: i64, j: i64| -> f64 {
        // Square (i, j) spans [i, i + 1] x [j, j + 1] squares; place it by the
        // accepted corners about its nearest corner.
        let key = (j.clamp(0, nr - 1), i.clamp(0, nc - 1));
        let a = *affines.entry(key).or_insert_with(|| {
            local_affine(b, acc, key.0, key.1, 2, false)
                .or_else(|| local_affine(b, acc, key.0, key.1, 3, false))
        });
        let Some(a) = a else { return f64::NAN };
        let p = project(&a, (i as f64 + 0.5) * sq, (j as f64 + 0.5) * sq);
        let side = (a[(0, 0)].hypot(a[(1, 0)]) * sq).min(a[(0, 1)].hypot(a[(1, 1)]) * sq);
        box_at(gf, p, 0.2 * side)
    };
    // Checker strength of the line of squares `line` (columns when `along_x`,
    // else rows), running over `span`.
    let mut strength = |along_x: bool, line: i64, span: std::ops::RangeInclusive<i64>| -> f64 {
        let s: Vec<(i64, f64)> = span
            .map(|k| {
                (
                    k,
                    if along_x {
                        read(line, k)
                    } else {
                        read(k, line)
                    },
                )
            })
            .collect();
        let mut t = Vec::new();
        for w in s.windows(3) {
            let (k, v) = w[1];
            let d = v - 0.5 * (w[0].1 + w[2].1);
            let light = (line + k).rem_euclid(2) == 1;
            t.push(if light { d } else { -d });
        }
        if t.iter().filter(|v| v.is_finite()).count() < 3 {
            f64::NAN
        } else {
            nan_median(t).unwrap_or(f64::NAN)
        }
    };
    let mut axis = |along_x: bool| -> Option<i64> {
        let (n, m) = if along_x { (nc, nr) } else { (nr, nc) };
        // Interior lines set the scale.
        let inner: Vec<f64> = (1..n - 1)
            .step_by(3)
            .map(|l| strength(along_x, l, -1..=m - 1))
            .collect();
        let scale = nan_median(inner)?;
        if scale <= 0.0 {
            return None;
        }
        // Edge lines -2, -1, n - 1, n (n - 1 = cols - 1: the last square column).
        let edge: Vec<(i64, f64)> = [-2, -1, n - 1, n]
            .into_iter()
            .map(|l| (l, (strength(along_x, l, -1..=m - 1) / scale).abs()))
            .filter(|(_, v)| v.is_finite())
            .collect();
        if edge.len() < 2 {
            return None;
        }
        // Squares run over [-1 + d, n - 1 + d]; score each d against what is read.
        let err = |d: i64| -> f64 {
            edge.iter()
                .map(|&(l, v)| {
                    let want = if (-1 + d..=n - 1 + d).contains(&l) {
                        1.0
                    } else {
                        0.0
                    };
                    (v.min(1.5) - want).powi(2)
                })
                .sum()
        };
        let mut e: Vec<(f64, i64)> = (-1..=1).map(|d| (err(d), d)).collect();
        e.sort_by(|x, y| x.0.total_cmp(&y.0));
        let per = e[0].0 / edge.len() as f64;
        (per < 0.15 && e[1].0 - e[0].0 > 0.5).then_some(e[0].1)
    };
    Some((axis(true)?, axis(false)?))
}

// ------------------------------------------------------------------ pipeline

/// Fit the board from each init and keep the pose with the best
/// [`checker_specificity`]; refine its corners if it clears [`ACCEPT`].
/// `None` if no init produced a plausible pose.
pub fn fit(b: &Board, g: ArrayView2<u8>, inits: &[Init]) -> Option<BoardFit> {
    let gf = to_float(g);
    let per_init: Vec<Vec<Scored>> = inits
        .par_iter()
        .map(|init| {
            let starts: Vec<(String, Matrix3<f64>)> = if init.rough {
                match checker_search(b, &gf, &init.h) {
                    Some((_, hs)) => vec![(init.label.clone(), hs)],
                    None => vec![],
                }
            } else {
                vec![
                    (init.label.clone(), init.h),
                    (format!("{}+flip", init.label), flip180(b, &init.h)),
                ]
            };
            starts
                .into_par_iter()
                .filter_map(|(mut tag, h)| {
                    let (mut hf, _) = ecc_global(b, &gf, &h, &[5.0, 10.0, 20.0], 150)?;
                    let (hd, _, changed) = lattice_disambiguate(b, &gf, &hf);
                    if changed {
                        tag.push_str("+lattice");
                        hf = ecc_global(b, &gf, &hd, &[10.0, 20.0], 150).map_or(hd, |r| r.0);
                    }
                    Some((checker_specificity(b, &gf, &hf)?, (tag, hf)))
                })
                .collect()
        })
        .collect();
    let all: Vec<Scored> = per_init.into_iter().flatten().collect();
    let (spec, (init, h)) = first_best(&all)?;
    if spec < ACCEPT {
        return Some(BoardFit {
            init,
            h,
            specificity: spec,
            rejected: true,
            corners: None,
        });
    }
    let (init, h, spec, corners) = settle_numbering(b, g, &gf, init, h, spec, |c| {
        numbering_offset(b, &gf, &c.accepted())
    });
    Some(BoardFit {
        init,
        h,
        specificity: spec,
        rejected: false,
        corners: Some(corners),
    })
}

/// Refine the corners under `h`, read the margin with `read` (in [`fit`],
/// [`numbering_offset`]; a test can force a misread), and renumber if it
/// disagrees. Returns the init label, pose, specificity and corners kept.
#[allow(clippy::too_many_arguments)]
fn settle_numbering(
    b: &Board,
    g: ArrayView2<u8>,
    gf: &Img,
    init: String,
    h: Matrix3<f64>,
    spec: f64,
    read: impl Fn(&Corners) -> Option<(i64, i64)>,
) -> (String, Matrix3<f64>, f64, Corners) {
    let mut corners = refine_corners(b, g, gf, &h);
    let offset = read(&corners);
    if let Some((dx, dy)) = offset
        && (dx, dy) != (0, 0)
    {
        // Shift the numbering onto the printed squares; an odd shift swaps
        // the shades, which the 180° turn (odd 25 + 18 squares) swaps back.
        let sq = b.square;
        let mut m = translate(dx as f64 * sq, dy as f64 * sq);
        if (dx + dy).rem_euclid(2) == 1 {
            m = flip180(b, &m);
        }
        let hm = h * m;
        let h2 = ecc_global(b, gf, &hm, &[10.0, 20.0], 150).map_or(hm, |r| r.0);
        // A misread margin (glare, texture) must not trade a good fit for a
        // worse one: keep the renumbered fit only if it is a plausible board,
        // the margin now agrees, and no corner is lost. Otherwise keep the
        // original, unanchored (`offset` still disagrees).
        let spec2 = plausible(b, &h2, gf.dim())
            .then(|| checker_specificity(b, gf, &h2))
            .flatten()
            .filter(|&s| s >= ACCEPT);
        if let Some(spec2) = spec2 {
            let corners2 = refine_corners(b, g, gf, &h2);
            let offset2 = read(&corners2);
            let n_ok = |c: &Corners| c.ok.iter().filter(|&&k| k).count();
            if offset2 == Some((0, 0)) && n_ok(&corners2) >= n_ok(&corners) {
                return (format!("{init}+margin"), h2, spec2, corners2);
            }
        }
    }
    // Anchored only if the margin was read and agrees with the numbering.
    corners.anchored &= offset == Some((0, 0));
    (init, h, spec, corners)
}

/// Find and fit the board with no prior: the outline locator's and the
/// checker locator's three best poses each, plus any caller `extra` inits
/// (tried first, so they win ties).
pub fn detect(b: &Board, g: ArrayView2<u8>, extra: &[Init]) -> Option<BoardFit> {
    let gf = to_float(g);
    let (loc, chk) = rayon::join(|| locate(b, g, 3), || locate_checker(b, &gf, 3));
    let mut inits: Vec<Init> = extra.to_vec();
    inits.extend(loc.into_iter().enumerate().map(|(i, c)| Init {
        label: format!("loc{i}"),
        h: c.h,
        rough: true,
    }));
    inits.extend(chk.into_iter().enumerate().map(|(i, c)| Init {
        label: format!("locchk{i}"),
        h: c.h,
        rough: true,
    }));
    fit(b, g, &inits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkerboard::imgproc::warp_inverse;

    /// A synthetic frame: the board rendered through `h` onto a mid-grey
    /// background, low contrast, blurred, with deterministic noise.
    pub(crate) fn synth(
        b: &Board,
        h: &Matrix3<f64>,
        w: usize,
        hh: usize,
        contrast: f32,
    ) -> Array2<u8> {
        let ppm = 4.0;
        let [sx0, sy0, sx1, sy1] = b.sheet;
        let r = render(b, sx0, sy0, sx1, sy1, ppm, None, 4);
        let t = h * r.t; // template px -> image px
        let ti = t.try_inverse().unwrap();
        let board = warp_inverse(r.img.view(), &ti, w, hh, f32::NAN);
        let blurred = gaussian_blur(
            board.mapv(|v| if v.is_nan() { 0.35 } else { v }).view(),
            1.0,
        );
        let mut seed = 99u64;
        blurred.mapv(|v| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let nz = ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0;
            (100.0 + contrast * (v - 0.35) + nz)
                .round()
                .clamp(0.0, 255.0) as u8
        })
    }

    #[test]
    fn fits_a_synthetic_board_from_a_rough_init() {
        let b = Board::calib_io_18x25_30mm();
        // ~25 px squares, slight rotation and perspective, in a 1400 x 1000 frame.
        let truth = Matrix3::new(0.82, 0.08, 330.0, -0.06, 0.80, 260.0, 2e-5, 1e-5, 1.0);
        let g = synth(&b, &truth, 1400, 1000, 120.0);
        let gf = to_float(g.view());
        // Rough init: right place, 10% scale and 4° off.
        let rough = truth * Matrix3::new(1.08, -0.07, 20.0, 0.07, 1.08, -15.0, 0.0, 0.0, 1.0);
        let res = fit(
            &b,
            g.view(),
            &[Init {
                label: "loc0".into(),
                h: rough,
                rough: true,
            }],
        )
        .expect("a fit");
        assert!(!res.rejected, "specificity {}", res.specificity);
        let c = res.corners.unwrap();
        let n_ok = c.ok.iter().filter(|&&v| v).count();
        assert!(n_ok >= 400, "only {n_ok} corners");
        let mut worst: f64 = 0.0;
        for k in 0..b.n_corners() {
            if c.ok[k] {
                let [x, y] = b.obj(k);
                let t = project(&truth, x, y);
                worst = worst.max((c.points[k][0] - t[0]).hypot(c.points[k][1] - t[1]));
            }
        }
        assert!(worst < 0.25, "worst corner error {worst} px");
        assert!(c.anchored);
        let _ = gf;
    }

    #[test]
    fn rejects_a_frame_with_no_board() {
        let b = Board::calib_io_18x25_30mm();
        let mut seed = 5u64;
        let g = Array2::<u8>::from_shape_fn((600, 800), |(y, x)| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (110.0
                + 30.0 * ((x as f64 / 90.0).sin() * (y as f64 / 70.0).cos())
                + ((seed >> 60) as f64)) as u8
        });
        let res = detect(&b, g.view(), &[]);
        assert!(res.is_none_or(|r| r.rejected));
    }

    /// The board's base model is 21% on the frame; shifted one square it is
    /// 17%, under the 20% masked_corr needs. Specificity must be unmeasured,
    /// not `base - 0.5 * (-1 + ...)`, which read as a strong board.
    #[test]
    fn specificity_is_none_when_a_shifted_model_is_off_frame() {
        let b = Board::calib_io_18x25_30mm();
        let k = 1000.0 / 300.0; // px per mm: 100 px squares, 2680 px sheet
        let x0 = 1000.0 - 0.21 * b.sheet_w() * k;
        let h = Matrix3::new(
            k,
            0.0,
            x0 - b.sheet[0] * k,
            0.0,
            k,
            100.0 - b.sheet[1] * k,
            0.0,
            0.0,
            1.0,
        );
        let g = synth(&b, &h, 1000, 2200, 120.0);
        let gf = to_float(g.view());
        assert!(board_score(&b, &gf, &h, 5.0).is_some());
        assert!(board_score(&b, &gf, &(h * translate(b.square, 0.0)), 5.0).is_none());
        assert_eq!(checker_specificity(&b, &gf, &h), None);
    }

    /// The pose a diverging ECC reached on the FSL-07 frame 016 crop (875 x 790):
    /// convex, opposite sides equal, under the size limit, but a 63:1 sliver.
    #[test]
    fn a_sliver_pose_is_implausible() {
        let b = Board::calib_io_18x25_30mm();
        let sliver = Matrix3::new(
            -0.002684465802855657,
            7.82395388338507,
            -3770.5652593595837,
            -0.09412520894206465,
            -1.1811354472276523,
            999.3942777490253,
            0.0,
            0.0,
            1.0,
        );
        assert!(!plausible(&b, &sliver, (790, 875)));
        // The pose the checker search had found there, before ECC, is fine.
        let good = Matrix3::new(0.457, 0.0163, 276.4, -0.0160, 0.466, 288.4, 0.0, 0.0, 1.0);
        assert!(plausible(&b, &good, (790, 875)));
        // So is a board tilted 60° about either axis.
        assert!(plausible(&b, &(good * diag(0.5, 1.0)), (790, 875)));
        assert!(plausible(&b, &(good * diag(1.0, 0.5)), (790, 875)));
    }

    #[test]
    fn lattice_finds_the_true_indexing() {
        let b = Board::calib_io_18x25_30mm();
        let truth = Matrix3::new(0.9, 0.0, 300.0, 0.0, 0.9, 200.0, 0.0, 0.0, 1.0);
        let g = synth(&b, &truth, 1200, 900, 120.0);
        let gf = to_float(g.view());
        // Shifted by two squares: the checker part still matches.
        let off = truth * translate(2.0 * b.square, 0.0);
        let (hd, _, changed) = lattice_disambiguate(&b, &gf, &off);
        assert!(changed);
        let p = project(&hd, 0.0, 0.0);
        let t = project(&truth, 0.0, 0.0);
        assert!((p[0] - t[0]).hypot(p[1] - t[1]) < 1.0, "{p:?} vs {t:?}");
    }

    /// Turned 180° and shifted a square, every square lands on one of its
    /// own shade: only the margin says which numbering is printed.
    #[test]
    fn the_margin_fixes_a_turned_and_shifted_numbering() {
        let b = Board::calib_io_18x25_30mm();
        let truth = Matrix3::new(0.9, 0.0, 300.0, 0.0, 0.9, 200.0, 0.0, 0.0, 1.0);
        let g = synth(&b, &truth, 1200, 900, 120.0);
        let gf = to_float(g.view());
        let right = refine_corners(&b, g.view(), &gf, &truth);
        assert_eq!(numbering_offset(&b, &gf, &right.accepted()), Some((0, 0)));

        let wrong = flip180(&b, &(truth * translate(b.square, 0.0)));
        let turned = refine_corners(&b, g.view(), &gf, &wrong);
        assert!(turned.ok.iter().filter(|&&k| k).count() > 300);
        let (dx, dy) = numbering_offset(&b, &gf, &turned.accepted()).unwrap();
        assert_eq!((dx, dy), (1, 0));
        let fixed = flip180(&b, &(wrong * translate(dx as f64 * b.square, 0.0)));
        for (x, y) in [(0.0, 0.0), (690.0, 480.0)] {
            let (p, t) = (project(&fixed, x, y), project(&truth, x, y));
            assert!((p[0] - t[0]).hypot(p[1] - t[1]) < 1e-6, "{p:?} vs {t:?}");
        }
    }

    /// A margin misread (glare or texture beyond an edge reading as squares)
    /// must not trade a good fit for a turned one: the renumbered pose is
    /// kept only if the margin then agrees and it loses no corners.
    #[test]
    fn a_misread_margin_keeps_the_original_fit() {
        let b = Board::calib_io_18x25_30mm();
        let truth = Matrix3::new(0.9, 0.0, 300.0, 0.0, 0.9, 200.0, 0.0, 0.0, 1.0);
        let g = synth(&b, &truth, 1200, 900, 120.0);
        let gf = to_float(g.view());
        let before = refine_corners(&b, g.view(), &gf, &truth);
        let calls = std::cell::Cell::new(0);
        let (init, h, spec, c) = settle_numbering(&b, g.view(), &gf, "t".into(), truth, 1.0, |c| {
            calls.set(calls.get() + 1);
            if calls.get() == 1 {
                Some((1, 0))
            } else {
                numbering_offset(&b, &gf, &c.accepted())
            }
        });
        assert_eq!(init, "t");
        assert_eq!(h, truth);
        assert_eq!(spec, 1.0);
        assert_eq!(c.ok, before.ok);
        assert_eq!(c.points, before.points);
        assert!(
            !c.anchored,
            "the margin disagreed, so the numbering is not confirmed"
        );
    }

    /// The renumbering itself still goes through when the margin is right.
    #[test]
    fn a_turned_numbering_is_settled_onto_the_print() {
        let b = Board::calib_io_18x25_30mm();
        let truth = Matrix3::new(0.9, 0.0, 300.0, 0.0, 0.9, 200.0, 0.0, 0.0, 1.0);
        let g = synth(&b, &truth, 1200, 900, 120.0);
        let gf = to_float(g.view());
        let wrong = flip180(&b, &(truth * translate(b.square, 0.0)));
        let (init, h, spec, c) = settle_numbering(&b, g.view(), &gf, "t".into(), wrong, 1.0, |c| {
            numbering_offset(&b, &gf, &c.accepted())
        });
        assert_eq!(init, "t+margin");
        assert!(spec >= ACCEPT);
        assert!(c.anchored);
        for (x, y) in [(0.0, 0.0), (690.0, 480.0)] {
            let (p, t) = (project(&h, x, y), project(&truth, x, y));
            assert!((p[0] - t[0]).hypot(p[1] - t[1]) < 0.5, "{p:?} vs {t:?}");
        }
    }

    /// With the board running off the frame on every side, nothing says
    /// where the squares end.
    #[test]
    fn no_margin_in_view_reads_as_unknown() {
        let b = Board::calib_io_18x25_30mm();
        let truth = Matrix3::new(3.0, 0.0, -400.0, 0.0, 3.0, -300.0, 0.0, 0.0, 1.0);
        let g = synth(&b, &truth, 1200, 900, 120.0);
        let gf = to_float(g.view());
        let c = refine_corners(&b, g.view(), &gf, &truth);
        assert!(c.ok.iter().filter(|&&k| k).count() > 50);
        assert_eq!(numbering_offset(&b, &gf, &c.accepted()), None);
    }
}
