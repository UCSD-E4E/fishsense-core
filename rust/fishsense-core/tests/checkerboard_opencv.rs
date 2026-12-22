//! The image operations in `checkerboard/` against OpenCV's own output.
//!
//! The port reimplements the handful of OpenCV calls the board fit makes;
//! `fixtures/checkerboard_opencv/generate.py` records what OpenCV (5.1.0)
//! returns for each, called as `boardfit.py` calls it. Measured: everything
//! agrees to float rounding (<= 2.4e-6, ECC and cornerSubPix in px).

use std::path::PathBuf;

use fishsense_core::checkerboard::ecc::{Motion, find_transform_ecc};
use fishsense_core::checkerboard::imgproc::{
    gaussian_blur, gaussian_blur_ksize, project, resize_area, resize_area_u8, warp_inverse,
};
use fishsense_core::checkerboard::subpix::corner_subpix;
use fishsense_core::checkerboard::template::match_template;
use nalgebra::Matrix3;
use ndarray::{Array1, Array2, ArrayView2};
use ndarray_npy::{ReadableElement, read_npy};

fn load<T: ReadableElement>(name: &str) -> Array2<T> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/checkerboard_opencv")
        .join(format!("{name}.npy"));
    read_npy(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

fn mat3(a: &Array2<f64>) -> Matrix3<f64> {
    Matrix3::from_fn(|r, c| a[[r, c]])
}

/// Largest |got - want|; NaN must sit in the same places (counted, not
/// compared, as `nan_mismatch`).
fn diff(got: ArrayView2<f32>, want: ArrayView2<f32>) -> (f64, usize) {
    assert_eq!(got.dim(), want.dim(), "shape");
    let mut worst = 0.0f64;
    let mut nan_mismatch = 0;
    for (g, w) in got.iter().zip(want.iter()) {
        match (g.is_nan(), w.is_nan()) {
            (true, true) => {}
            (false, false) => worst = worst.max((g - w).abs() as f64),
            _ => nan_mismatch += 1,
        }
    }
    (worst, nan_mismatch)
}

#[test]
fn resize_area_matches_opencv() {
    let src: Array2<f32> = load("src_f32");
    let (d, _) = diff(
        resize_area(src.view(), 0.37).view(),
        load::<f32>("resize_037").view(),
    );
    assert!(d < 1e-6, "float, x0.37: {d}");
    let src_u8: Array2<u8> = load("src_u8");
    let want = load::<u8>("resize_u8_0125").mapv(|v| v as f32);
    let (d, _) = diff(resize_area_u8(src_u8.view(), 0.125).view(), want.view());
    assert_eq!(d, 0.0, "uint8, x1/8");
}

#[test]
fn gaussian_blur_matches_opencv() {
    let src: Array2<f32> = load("src_f32");
    let (d, _) = diff(
        gaussian_blur(src.view(), 1.2).view(),
        load::<f32>("blur_s12").view(),
    );
    assert!(d < 1e-6, "sigma 1.2: {d}");
    let (d, _) = diff(
        gaussian_blur_ksize(src.view(), 5).view(),
        load::<f32>("blur_k5").view(),
    );
    assert!(d < 1e-6, "5x5: {d}");
}

#[test]
fn warp_matches_opencv() {
    let src: Array2<f32> = load("src_f32");
    let h = mat3(&load("warp_h"));
    let want: Array2<f32> = load("warp");
    let (hh, w) = want.dim();
    let got = warp_inverse(src.view(), &h, w, hh, f32::NAN);
    let (d, nan_mismatch) = diff(got.view(), want.view());
    assert!(d < 1e-6, "{d}");
    // A pixel is NaN when any bilinear neighbour is off the image.
    assert_eq!(nan_mismatch, 0, "pixels NaN in one only");
}

#[test]
fn match_template_matches_opencv() {
    let src: Array2<f32> = load("src_f32");
    let templ: Array2<f32> = load("templ");
    let mask: Array2<u8> = load("templ_mask");
    let (d, _) = diff(
        match_template(src.view(), templ.view(), None).view(),
        load::<f32>("match_plain").view(),
    );
    assert!(d < 1e-5, "plain: {d}");
    let got = match_template(src.view(), templ.view(), Some(mask.view()));
    let (d, _) = diff(got.view(), load::<f32>("match_masked").view());
    assert!(d < 1e-5, "masked: {d}");
}

#[test]
fn ecc_matches_opencv() {
    let src: Array2<f32> = load("src_f32");
    let templ: Array2<f32> = load("ecc_templ");
    let tmask: Array2<u8> = load("ecc_tmask");
    let imask = Array2::<u8>::ones(src.dim());
    let want = mat3(&load("ecc_w"));
    let mut w = mat3(&load("ecc_w0"));
    let rho = find_transform_ecc(
        templ.view(),
        src.view(),
        Some(tmask.view()),
        Some(imask.view()),
        &mut w,
        Motion::Homography,
        100,
        1e-6,
        1,
    )
    .expect("converges");
    let want_rho = read_npy::<_, Array1<f64>>(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/checkerboard_opencv/ecc_rho.npy"),
    )
    .unwrap()[0];
    assert!((rho - want_rho).abs() < 1e-6, "rho {rho} vs {want_rho}");
    // Compare where the two warps put the template's corners.
    let (th, tw) = templ.dim();
    for (x, y) in [
        (0.0, 0.0),
        (tw as f64, 0.0),
        (0.0, th as f64),
        (tw as f64, th as f64),
    ] {
        let (a, b) = (project(&w, x, y), project(&want, x, y));
        let e = (a[0] - b[0]).hypot(a[1] - b[1]);
        assert!(e < 1e-4, "template corner ({x}, {y}): {e} px");
    }
}

#[test]
fn corner_subpix_matches_opencv() {
    let img: Array2<u8> = load("subpix_img");
    let starts: Array2<f64> = load("subpix_starts");
    let want: Array2<f64> = load("subpix");
    for i in 0..starts.nrows() {
        let got = corner_subpix(img.view(), [starts[[i, 0]], starts[[i, 1]]], 7, 100, 1e-4);
        let e = (got[0] - want[[i, 0]]).hypot(got[1] - want[[i, 1]]);
        assert!(e < 1e-4, "start {i}: {got:?} vs {:?}", want.row(i));
    }
}
