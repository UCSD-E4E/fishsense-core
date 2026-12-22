//! Synthetic boards for the cases the fit exists for: faint and small boards,
//! glare over squares, boards running off the frame or larger than it,
//! rotated boards, a lopsided blur, and ECC's failure paths. Each scene is
//! area-sampled from the true geometry, so every corner's true position is
//! known exactly.

use nalgebra::Matrix3;
use ndarray::Array2;

use super::board::Board;
use super::boardfit::*;
use super::ecc::{EccError, Motion, find_transform_ecc};
use super::imgproc::{Img, gaussian_blur, project, sep_filter};
use super::subpix::corner_subpix;

#[derive(Clone)]
struct Scene {
    /// Gaussian blur sigma, px.
    blur: f64,
    /// Add a one-sided smear along +x on top of the blur.
    lopsided: bool,
    /// Grey levels between dark and light squares.
    contrast: f32,
    /// Noise standard deviation, grey levels.
    noise: f32,
    /// Bright glare disks: centre (px), radius (px).
    glare: Vec<([f64; 2], f64)>,
}

impl Default for Scene {
    fn default() -> Self {
        Self {
            blur: 1.0,
            lopsided: false,
            contrast: 120.0,
            noise: 1.0,
            glare: vec![],
        }
    }
}

const BACKGROUND: f64 = 0.35;

/// The board's reflectance at board point (mm): 1 light, 0 dark, background
/// off the sheet.
fn reflectance(b: &Board, x: f64, y: f64) -> f64 {
    let [sx0, sy0, sx1, sy1] = b.sheet;
    if !(x >= sx0 && x < sx1 && y >= sy0 && y < sy1) {
        return BACKGROUND;
    }
    let sq = b.square;
    let in_sq = x >= -sq && x < b.cols as f64 * sq && y >= -sq && y < b.rows as f64 * sq;
    let dark = in_sq && ((x / sq).floor() + (y / sq).floor()).rem_euclid(2.0) == 0.0;
    if dark { 0.0 } else { 1.0 }
}

/// Render the scene: `h` maps board mm to image px (pixel centres at
/// integers), each pixel the mean of 4 x 4 samples.
fn paint(b: &Board, h: &Matrix3<f64>, w: usize, hh: usize, sc: &Scene) -> Array2<u8> {
    let hi = h.try_inverse().unwrap();
    let ss = 4;
    let mut img = Img::from_shape_fn((hh, w), |(y, x)| {
        let mut acc = 0.0;
        for i in 0..ss {
            for j in 0..ss {
                let u = x as f64 - 0.5 + (j as f64 + 0.5) / ss as f64;
                let v = y as f64 - 0.5 + (i as f64 + 0.5) / ss as f64;
                let p = project(&hi, u, v);
                acc += reflectance(b, p[0], p[1]);
            }
        }
        (acc / (ss * ss) as f64) as f32
    });
    for &(c, r) in &sc.glare {
        for ((y, x), v) in img.indexed_iter_mut() {
            if (x as f64 - c[0]).hypot(y as f64 - c[1]) < r {
                *v = 1.15;
            }
        }
    }
    let mut img = gaussian_blur(img.view(), sc.blur);
    if sc.lopsided {
        // A skewed PSF: an exponential tail toward +x and, weaker, +y. Its
        // mean (where a patch fit lands) sits off its mode (where the edges
        // visibly cross).
        let tail = |scale: f64| {
            let mut k = [0.0; 25];
            for i in 0..13 {
                k[12 + i] = (-(i as f64) / scale).exp();
            }
            let s: f64 = k.iter().sum();
            k.iter().map(|v| v / s).collect::<Vec<_>>()
        };
        img = sep_filter(img.view(), &tail(2.5), &tail(1.5));
    }
    let mut seed = 0x9e3779b97f4a7c15u64;
    let a = sc.noise * 3f32.sqrt();
    img.mapv(|v| {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = (seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0;
        (110.0 + sc.contrast * (v - 0.5) + a * u)
            .round()
            .clamp(0.0, 255.0) as u8
    })
}

/// Board mm -> px: `sq_px` px squares, rotated `deg`, board centre at
/// `(cx, cy)`, with a little perspective.
fn pose(b: &Board, sq_px: f64, deg: f64, cx: f64, cy: f64) -> Matrix3<f64> {
    let s = sq_px / b.square;
    let (c, sn) = (deg.to_radians().cos(), deg.to_radians().sin());
    let [mx, my] = b.center();
    let t = |x: f64, y: f64| Matrix3::new(1.0, 0.0, x, 0.0, 1.0, y, 0.0, 0.0, 1.0);
    let r = Matrix3::new(c, -sn, 0.0, sn, c, 0.0, 0.0, 0.0, 1.0);
    let persp = Matrix3::new(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0e-4, -0.6e-4, 1.0);
    let h =
        t(cx, cy) * r * Matrix3::new(s, 0.0, 0.0, 0.0, s, 0.0, 0.0, 0.0, 1.0) * persp * t(-mx, -my);
    // Keep the board centre at (cx, cy) after the perspective term.
    let p = project(&h, mx, my);
    t(cx - p[0], cy - p[1]) * h
}

/// Errors of the accepted corners against the truth at the same index.
fn errors(b: &Board, c: &Corners, truth: &Matrix3<f64>) -> Vec<f64> {
    (0..b.n_corners())
        .filter(|&k| c.ok[k])
        .map(|k| {
            let [x, y] = b.obj(k);
            let t = project(truth, x, y);
            (c.points[k][0] - t[0]).hypot(c.points[k][1] - t[1])
        })
        .collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n == 0 {
        return f64::NAN;
    }
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn max(v: &[f64]) -> f64 {
    v.iter().copied().fold(0.0, f64::max)
}

fn n_ok(c: &Corners) -> usize {
    c.ok.iter().filter(|&&v| v).count()
}

// ------------------------------------------------------------- whole boards

/// The study's synthetic check, from no prior: square size x contrast
/// (contrast 6 is the faint frame 016's). Every condition must be found,
/// with every corner on its own index, to a fraction of a pixel.
#[test]
fn faint_and_small_boards_are_found_and_indexed() {
    let b = Board::calib_io_18x25_30mm();
    let mut report = Vec::new();
    for sq_px in [14.0, 20.0, 30.0] {
        for contrast in [6.0, 25.0, 80.0] {
            let truth = pose(&b, sq_px, 4.0, 700.0, 500.0);
            let g = paint(
                &b,
                &truth,
                1400,
                1000,
                &Scene {
                    contrast,
                    ..Scene::default()
                },
            );
            let res = detect(&b, g.view(), &[]).expect("a pose");
            assert!(
                !res.rejected,
                "{sq_px} px, contrast {contrast}: rejected ({})",
                res.specificity
            );
            let c = res.corners.unwrap();
            let e = errors(&b, &c, &truth);
            report.push(format!(
                "{sq_px} px c{contrast}: {} ok, median {:.3}, max {:.3}",
                n_ok(&c),
                median(e.clone()),
                max(&e)
            ));
            assert!(c.anchored);
            assert!(n_ok(&c) >= 400, "{}", report.last().unwrap());
            let (med_lim, max_lim) = if contrast < 10.0 {
                (0.3, 1.0)
            } else {
                (0.1, 0.3)
            };
            assert!(
                median(e.clone()) < med_lim && max(&e) < max_lim,
                "{}",
                report.last().unwrap()
            );
        }
    }
    eprintln!("{}", report.join("\n"));
}

/// Glare over a patch of squares: the corners under it are dropped, and the
/// corners clear of it are unaffected.
///
/// Known limitation, inherited: corners within about a square of the
/// glare's edge are kept (local_corr ~0.95) but pulled up to 1.7 px toward
/// it, and so is one corner 20 px inside it. The reference's
/// `refine_corners` does exactly the same on this image (same 398 corners,
/// same 26 over 0.3 px, the two within 0.001 px), so this pins the port, not
/// a fix; the bound below only catches it getting worse.
#[test]
fn glare_drops_the_corners_under_it() {
    let b = Board::calib_io_18x25_30mm();
    let truth = pose(&b, 25.0, -3.0, 700.0, 500.0);
    // Over corner (8, 12) (row, col), radius 2.2 squares.
    let (centre, radius) = (project(&truth, 12.0 * b.square, 8.0 * b.square), 55.0);
    let sc = Scene {
        glare: vec![(centre, radius)],
        ..Scene::default()
    };
    let g = paint(&b, &truth, 1400, 1000, &sc);
    let res = detect(&b, g.view(), &[]).expect("a pose");
    assert!(!res.rejected);
    let c = res.corners.unwrap();
    let (mut near, mut far) = (vec![], vec![]);
    for k in 0..b.n_corners() {
        let t = project(&truth, b.obj(k)[0], b.obj(k)[1]);
        let dist = (t[0] - centre[0]).hypot(t[1] - centre[1]);
        if dist < radius - 25.0 {
            assert!(
                !c.ok[k],
                "corner {:?}, deep under the glare, was accepted",
                b.rc(k)
            );
        }
        if c.ok[k] {
            let e = (c.points[k][0] - t[0]).hypot(c.points[k][1] - t[1]);
            if dist > radius + 2.0 * 25.0 {
                far.push(e)
            } else {
                near.push(e)
            }
        }
    }
    assert!(max(&far) < 0.3, "clear of the glare: max {}", max(&far));
    assert!(
        max(&near) < 2.0,
        "next to the glare: max {} (measured 1.71)",
        max(&near)
    );
    assert!((368..408).contains(&n_ok(&c)), "{} ok", n_ok(&c));
}

/// A board running a quarter of its width off the frame: the visible part
/// is fitted, nothing off the frame is claimed, and the indices hold.
#[test]
fn board_running_off_the_frame() {
    let b = Board::calib_io_18x25_30mm();
    let truth = pose(&b, 30.0, 2.0, 1200.0, 500.0); // sheet ~804 px wide, right quarter off
    let g = paint(&b, &truth, 1400, 1000, &Scene::default());
    let res = detect(&b, g.view(), &[]).expect("a pose");
    assert!(!res.rejected);
    let c = res.corners.unwrap();
    assert!(c.anchored, "the left edge is visible");
    let e = errors(&b, &c, &truth);
    assert!(max(&e) < 0.3, "max {}", max(&e));
    let visible = (0..b.n_corners())
        .filter(|&k| {
            let p = project(&truth, b.obj(k)[0], b.obj(k)[1]);
            p[0] < 1399.0
        })
        .count();
    assert!(visible < 408);
    for k in 0..b.n_corners() {
        if c.ok[k] {
            assert!(c.points[k][0] < 1400.0);
        }
    }
    assert!(
        n_ok(&c) + 30 >= visible,
        "{} ok of {visible} visible",
        n_ok(&c)
    );
}

/// A board larger than the frame shows no edge, so its indices cannot be
/// anchored: the fit must say so, and the corners must still be one lattice
/// (true positions up to a whole-square renumbering). Like the reference on
/// P1290001, this needs a prior pose.
#[test]
fn board_larger_than_the_frame_is_unanchored_but_consistent() {
    let b = Board::calib_io_18x25_30mm();
    // Sheet ~2400 x 1800 px in 1200 x 900: every edge square is off the frame.
    let truth = pose(&b, 90.0, 3.0, 600.0, 450.0);
    let g = paint(&b, &truth, 1200, 900, &Scene::default());
    let t = Matrix3::new(1.0, 0.0, 6.0, 0.0, 1.0, -5.0, 0.0, 0.0, 1.0);
    let init = Init {
        label: "prior".into(),
        h: truth * t,
        rough: false,
    };
    let res = fit(&b, g.view(), &[init]).expect("a pose");
    assert!(!res.rejected, "specificity {}", res.specificity);
    let c = res.corners.unwrap();
    assert!(!c.anchored);
    assert!(n_ok(&c) >= 60, "{} ok", n_ok(&c));
    // Each accepted corner lies on a true corner ...
    let hi = truth.try_inverse().unwrap();
    let mut pairs = vec![];
    for k in 0..b.n_corners() {
        if c.ok[k] {
            let m = project(&hi, c.points[k][0], c.points[k][1]);
            let (tr, tc) = ((m[1] / b.square).round(), (m[0] / b.square).round());
            let t = project(&truth, tc * b.square, tr * b.square);
            let e = (c.points[k][0] - t[0]).hypot(c.points[k][1] - t[1]);
            assert!(
                e < 0.3,
                "corner {:?}: {e} px from the nearest true corner",
                b.rc(k)
            );
            let (r, cc) = b.rc(k);
            pairs.push(([r as i64, cc as i64], [tr as i64, tc as i64]));
        }
    }
    // ... and one rigid renumbering (a shift, possibly with a quarter or half
    // turn: what an edgeless lattice cannot tell apart) maps the fit's
    // indices to the true ones.
    let (p0, q0) = pairs[0];
    let turns = [[1, 0, 0, 1], [0, -1, 1, 0], [-1, 0, 0, -1], [0, 1, -1, 0]];
    let consistent = turns.iter().any(|a| {
        pairs.iter().all(|(p, q)| {
            let d = [p[0] - p0[0], p[1] - p0[1]];
            [a[0] * d[0] + a[1] * d[1], a[2] * d[0] + a[3] * d[1]] == [q[0] - q0[0], q[1] - q0[1]]
        })
    });
    assert!(
        consistent,
        "the accepted corners are not one renumbered lattice"
    );
}

/// Portrait and upside-down boards: the 90° branches of the locators and the
/// lattice step must recover the board's own numbering (row 0 next to the
/// top margin, a dark square up-left of corner (0, 0)).
#[test]
fn rotated_boards_keep_their_own_numbering() {
    let b = Board::calib_io_18x25_30mm();
    for (deg, w, hh) in [(90.0, 1000, 1400), (180.0, 1400, 1000), (-90.0, 1000, 1400)] {
        let truth = pose(&b, 25.0, deg + 2.0, w as f64 / 2.0, hh as f64 / 2.0);
        let g = paint(&b, &truth, w, hh, &Scene::default());
        let res = detect(&b, g.view(), &[]).expect("a pose");
        assert!(!res.rejected, "{deg}°: rejected");
        let c = res.corners.unwrap();
        let e = errors(&b, &c, &truth);
        assert!(n_ok(&c) >= 400, "{deg}°: {} ok", n_ok(&c));
        assert!(max(&e) < 0.3, "{deg}°: max {} (misnumbered?)", max(&e));
    }
}

// ------------------------------------------------------------- locators

#[test]
fn locators_put_a_candidate_on_the_board() {
    let b = Board::calib_io_18x25_30mm();
    let truth = pose(&b, 22.0, 5.0, 650.0, 520.0);
    let g = paint(
        &b,
        &truth,
        1400,
        1000,
        &Scene {
            contrast: 40.0,
            ..Scene::default()
        },
    );
    let gf = g.mapv(|v| v as f32 / 255.0);
    let [cx, cy] = b.center();
    let tc = project(&truth, cx, cy);
    let tppm = px_per_mm(&b, &truth);
    let near = |cands: &[Candidate]| {
        cands.iter().any(|c| {
            let p = project(&c.h, cx, cy);
            (p[0] - tc[0]).hypot(p[1] - tc[1]) < 0.25 * b.sheet_w() * tppm
                && (px_per_mm(&b, &c.h) / tppm - 1.0).abs() < 0.25
        })
    };
    assert!(near(&locate(&b, g.view(), 3)), "outline locator missed");
    assert!(near(&locate_checker(&b, &gf, 3)), "checker locator missed");
}

#[test]
fn locators_find_nothing_convincing_on_texture() {
    let b = Board::calib_io_18x25_30mm();
    // No board in frame: a pose far outside the image.
    let truth = pose(&b, 25.0, 0.0, 5000.0, 5000.0);
    let g = paint(
        &b,
        &truth,
        900,
        700,
        &Scene {
            noise: 8.0,
            ..Scene::default()
        },
    );
    let res = detect(&b, g.view(), &[]);
    assert!(res.is_none_or(|r| r.rejected));
}

// ------------------------------------------------------------- step 7

/// Fit the same scene with and without step 7; return, per accepted corner,
/// the distance to cornerSubPix for each, and the shift step 7 applied.
fn field_effect(sc: &Scene) -> (f64, f64, f64) {
    let b = Board::calib_io_18x25_30mm();
    let truth = pose(&b, 30.0, 3.0, 700.0, 500.0);
    let g = paint(&b, &truth, 1400, 1000, sc);
    let gf = g.mapv(|v| v as f32 / 255.0);
    let on = refine_corners_impl(&b, g.view(), &gf, &truth, true);
    let off = refine_corners_impl(&b, g.view(), &gf, &truth, false);
    let (mut d_on, mut d_off, mut shift) = (vec![], vec![], vec![]);
    for k in 0..b.n_corners() {
        if on.ok[k] && off.ok[k] {
            let sp = corner_subpix(g.view(), off.points[k], 9, 100, 1e-4);
            d_on.push((on.points[k][0] - sp[0]).hypot(on.points[k][1] - sp[1]));
            d_off.push((off.points[k][0] - sp[0]).hypot(off.points[k][1] - sp[1]));
            shift.push(
                (on.points[k][0] - off.points[k][0]).hypot(on.points[k][1] - off.points[k][1]),
            );
        }
    }
    assert!(shift.len() >= 380, "{} corners", shift.len());
    (median(d_on), median(d_off), median(shift))
}

/// Under a lopsided blur the patch fit and the visible crossing part ways;
/// step 7 moves the corners onto the crossing (where cornerSubPix lands).
#[test]
fn lopsided_blur_is_corrected_onto_the_visible_crossing() {
    let (d_on, d_off, shift) = field_effect(&Scene {
        lopsided: true,
        ..Scene::default()
    });
    eprintln!("lopsided: to cornerSubPix {d_off:.3} -> {d_on:.3} px, shift {shift:.3}");
    assert!(
        d_off > 0.1,
        "the blur should separate the two definitions ({d_off})"
    );
    assert!(d_on < 0.5 * d_off, "{d_off} -> {d_on}");
}

/// Under a symmetric blur there is nothing to correct, and the shrinkage
/// keeps step 7 from adding cornerSubPix's noise.
#[test]
fn symmetric_blur_is_left_alone() {
    let (_, _, shift) = field_effect(&Scene {
        noise: 3.0,
        ..Scene::default()
    });
    eprintln!("symmetric: shift {shift:.3}");
    assert!(
        shift < 0.03,
        "step 7 moved corners {shift} px with nothing to correct"
    );
}

// ------------------------------------------------------------- ECC paths

fn textured(w: usize, h: usize) -> Img {
    let raw = Img::from_shape_fn((h, w), |(y, x)| {
        (((x / 9) + (y / 7)) % 2) as f32 * 0.7
            + 0.1
            + ((x as f32 * 0.3).sin() * (y as f32 * 0.2).cos()) * 0.1
    });
    gaussian_blur(raw.view(), 1.2)
}

#[test]
fn ecc_reports_no_overlap() {
    let img = textured(120, 100);
    let templ = img.slice(ndarray::s![10..40, 10..50]).to_owned();
    // The template lands wholly outside the image.
    let mut w = Matrix3::new(1.0, 0.0, 500.0, 0.0, 1.0, 500.0, 0.0, 0.0, 1.0);
    let r = find_transform_ecc(
        templ.view(),
        img.view(),
        None,
        None,
        &mut w,
        Motion::Affine,
        50,
        1e-6,
        1,
    );
    assert_eq!(r, Err(EccError::NoOverlap));
}

#[test]
fn ecc_refuses_to_minimise_an_anticorrelated_template() {
    let img = textured(120, 100);
    // The template is the photographic negative of where it starts: ECC
    // would have to minimise the correlation.
    let templ = img.slice(ndarray::s![20..60, 30..80]).mapv(|v| 1.0 - v);
    let mut w = Matrix3::new(1.0, 0.0, 30.0, 0.0, 1.0, 20.0, 0.0, 0.0, 1.0);
    let r = find_transform_ecc(
        templ.view(),
        img.view(),
        None,
        None,
        &mut w,
        Motion::Homography,
        50,
        1e-6,
        1,
    );
    assert_eq!(r, Err(EccError::Diverged));
}

#[test]
fn corner_ecc_falls_back_to_affine_from_the_start() {
    let w0 = Matrix3::new(1.0, 0.0, 5.0, 0.0, 1.0, 7.0, 0.0, 0.0, 1.0);
    let mut seen = vec![];
    let got = ecc_homography_then_affine(w0, |m, w| {
        seen.push((m, *w));
        match m {
            Motion::Homography => {
                w[(0, 2)] += 100.0; // a failed run leaves the warp wherever it got to
                Err(EccError::Diverged)
            }
            Motion::Affine => {
                w[(0, 2)] += 0.5;
                Ok(0.9)
            }
        }
    });
    assert_eq!(seen.len(), 2);
    assert_eq!(
        seen[1],
        (Motion::Affine, w0),
        "the affine retry must restart from w0"
    );
    let (w, c) = got.unwrap();
    assert_eq!(c, 0.9);
    assert_eq!(w[(0, 2)], 5.5);
    // Homography success: no retry.
    let got = ecc_homography_then_affine(w0, |m, _| {
        if m == Motion::Homography {
            Ok(0.8)
        } else {
            unreachable!()
        }
    });
    assert_eq!(got.map(|g| g.1), Some(0.8));
    // Both fail.
    assert!(ecc_homography_then_affine(w0, |_, _| Err(EccError::NoOverlap)).is_none());
}
