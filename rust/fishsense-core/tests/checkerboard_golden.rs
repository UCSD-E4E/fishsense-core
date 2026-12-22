//! The board fit against its reference implementation, on real frames.
//!
//! Each fixture is a crop of an FSL-07 laser-calibration JPEG and the corners
//! the reference (`boardfit.py`, 2026-12-20_checkerboard_calibration) found
//! on exactly those pixels from its own locators; `generate.py` beside them
//! regenerates them. The port must reach the same verdict, accept the same
//! corners, and put them where the reference did, except next to
//! occluders: there its occlusion refit (`occluded_pixels` in boardfit.rs)
//! deliberately moves them, to where synthetic boards with known truth say
//! they belong. Without that refit the port matched the reference on 9 full
//! frames to 0.004 px median; with it, 0.0004-0.03 px median, single
//! corners beside a hand, cable or the surface moving up to 2.2 px. Frame
//! P1290002 the reference numbered turned and shifted; the port's margin
//! check renumbers it (see `numbering_offset` in boardfit.rs).
//!
//! `p1290006_surface`: the top row runs into the water surface (corners there
//! are masked or dropped) and the pose needs the lattice correction.
//! `p1290016_faint`: the faintest board the reference accepts, 14 px squares.
//!
//! The `raw_` fixtures (`generate_raw.py`) are frames decoded from the ORF by
//! core's linear decode, as a calibration caller would, against the study's
//! fit of them, numbered as printed. Barrel distortion is strongest there.

use std::path::PathBuf;

use fishsense_core::checkerboard::{Board, detect};
use ndarray::{Array1, Array2};
use ndarray_npy::read_npy;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/checkerboard_golden")
        .join(name)
}

fn load_gray(case: &str) -> Array2<u8> {
    let png = fixture(&format!("{case}.png"));
    let path = if png.exists() {
        png
    } else {
        fixture(&format!("{case}.jpg"))
    };
    let img = image::open(&path).expect("fixture image").to_luma8();
    let (w, h) = img.dimensions();
    Array2::from_shape_vec((h as usize, w as usize), img.into_raw()).unwrap()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// `max_differ`: corners whose acceptance may differ from the reference's.
/// On a faint board a few edge corners sit right at the acceptance thresholds.
fn check(case: &str, max_px: f64, max_differ: usize) {
    let meta: serde_json::Value =
        serde_json::from_reader(std::fs::File::open(fixture(&format!("{case}.json"))).unwrap())
            .unwrap();
    let want_pts: Array2<f64> = read_npy(fixture(&format!("{case}_points.npy"))).unwrap();
    let want_ok: Array1<u8> = read_npy(fixture(&format!("{case}_ok.npy"))).unwrap();
    let g = load_gray(case);
    let b = Board::calib_io_18x25_30mm();

    let res = detect(&b, g.view(), &[]).expect("a pose");
    assert!(
        !res.rejected,
        "{case}: rejected, specificity {}",
        res.specificity
    );
    let spec = meta["specificity"].as_f64().unwrap();
    assert!(
        (res.specificity - spec).abs() < 0.01,
        "{case}: specificity {} vs {spec}",
        res.specificity
    );
    let c = res.corners.expect("corners");
    assert_eq!(
        c.anchored,
        meta["anchored"].as_bool().unwrap(),
        "{case}: anchored"
    );

    let got_ok: Vec<bool> = c.ok.clone();
    let want_ok: Vec<bool> = want_ok.iter().map(|&v| v != 0).collect();
    let differ: Vec<usize> = (0..got_ok.len())
        .filter(|&k| got_ok[k] != want_ok[k])
        .collect();
    assert!(
        differ.len() <= max_differ,
        "{case}: accepted corners differ at {differ:?}"
    );

    let d: Vec<f64> = (0..got_ok.len())
        .filter(|&k| got_ok[k] && want_ok[k])
        .map(|k| (c.points[k][0] - want_pts[[k, 0]]).hypot(c.points[k][1] - want_pts[[k, 1]]))
        .collect();
    let (med, max) = (median(d.clone()), d.iter().copied().fold(0.0, f64::max));
    assert!(med < 0.01, "{case}: median {med} px");
    assert!(max < max_px, "{case}: max {max} px");
}

#[test]
fn matches_reference_on_surface_frame() {
    // Measured: 16 corners next to the surface and the hand move, up to 0.57
    // px; the rest agree.
    check("p1290006_surface", 0.6, 0);
}

#[test]
fn matches_reference_on_faint_frame() {
    // Measured: row 0, cols 21-22 (the top edge) differ; 401 agree.
    check("p1290016_faint", 0.3, 4);
}

/// Work is split across threads with ties broken in the reference's loop order
/// and sums added in a fixed order, so the thread count must not change a bit.
#[test]
fn result_does_not_depend_on_thread_count() {
    let g = load_gray("p1290016_faint");
    let b = Board::calib_io_18x25_30mm();
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| detect(&b, g.view(), &[]))
    };
    let (one, many) = (run(2).unwrap(), run(8).unwrap());
    assert_eq!(one.init, many.init);
    assert_eq!(one.h, many.h);
    assert_eq!(one.specificity.to_bits(), many.specificity.to_bits());
    let (c1, c4) = (one.corners.unwrap(), many.corners.unwrap());
    assert_eq!(c1.ok, c4.ok);
    for (p, q) in c1.points.iter().zip(&c4.points) {
        assert_eq!(p[0].to_bits(), q[0].to_bits());
        assert_eq!(p[1].to_bits(), q[1].to_bits());
    }
}

/// A raw frame (`generate_raw.py`) against the study's correctly numbered
/// fit of it: every corner the port accepts must sit on the study's corner
/// *of the same index*, so a board numbered turned or shifted fails by whole
/// squares, not fractions of a pixel. Positions differ by the study's
/// lossless decode vs this fixture, and the port's occlusion refit.
fn check_raw(case: &str, min_ok: usize, max_med: f64, max_px: f64) {
    let want_pts: Array2<f64> = read_npy(fixture(&format!("{case}_points.npy"))).unwrap();
    let want_ok: Array1<u8> = read_npy(fixture(&format!("{case}_ok.npy"))).unwrap();
    let g = load_gray(case);
    let b = Board::calib_io_18x25_30mm();
    let res = detect(&b, g.view(), &[]).expect("a pose");
    assert!(
        !res.rejected,
        "{case}: rejected, specificity {}",
        res.specificity
    );
    let c = res.corners.expect("corners");
    assert!(
        c.anchored,
        "{case}: the margins are in view, so the numbering is absolute"
    );
    let n_ok = c.ok.iter().filter(|&&v| v).count();
    let d: Vec<f64> = (0..c.ok.len())
        .filter(|&k| c.ok[k] && want_ok[k] != 0)
        .map(|k| (c.points[k][0] - want_pts[[k, 0]]).hypot(c.points[k][1] - want_pts[[k, 1]]))
        .collect();
    let (med, max) = (median(d.clone()), d.iter().copied().fold(0.0, f64::max));
    eprintln!("{case}: {n_ok} ok, vs the study at the same index: median {med:.3} max {max:.3} px");
    assert!(
        med < max_med && max < max_px,
        "{case}: same-index distance median {med} max {max} px"
    );
    assert!(n_ok >= min_ok, "{case}: {n_ok} corners");
}

/// FSL-07 raw 003: the lattice step numbered this board turned 180° and one
/// column over (corner (r, c) at the true (16 - r, 24 - c)), lost the column
/// that fell on the margin, and still reported `anchored` (PR #118 review).
/// The margin check fixes it: 408 corners, median 0.031 max 0.575 px.
#[test]
fn raw_frame_is_numbered_as_printed() {
    check_raw("raw_p1290003", 405, 0.05, 0.8);
}

/// FSL-07 raw 016: the far, faint board, in the frame geometry callers pass
/// (406 corners, median 0.010 max 0.305 px).
#[test]
fn raw_far_frame_matches_the_study() {
    check_raw("raw_p1290016_far", 403, 0.03, 0.5);
}
