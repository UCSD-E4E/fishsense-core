use fishsense_core::checkerboard::{Board, boardfit};
use nalgebra::Matrix3;
use ndarray::{Array1, Array2};
use numpy::{IntoPyArray, PyReadonlyArray2};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyDict};

fn to_matrix3(a: &PyReadonlyArray2<'_, f64>, name: &str) -> PyResult<Matrix3<f64>> {
    let a = a.as_array();
    if a.dim() != (3, 3) {
        return Err(PyValueError::new_err(format!(
            "{name} must be 3x3, got {:?}",
            a.dim()
        )));
    }
    Ok(Matrix3::from_fn(|r, c| a[[r, c]]))
}

/// Fit the board to a grey uint8 image. `inits` are optional precise poses
/// (label, 3x3 board-mm -> image-px homography), e.g. from another detector,
/// tried before the built-in locators. Returns None when no pose was
/// plausible, else a dict; `rejected` is True when the best pose's checker
/// specificity was under the acceptance threshold, and then there are no
/// corners.
#[pyfunction]
#[pyo3(signature = (image, cols, rows, square_mm, sheet_mm, inits=None))]
fn fit_board<'py>(
    py: Python<'py>,
    image: PyReadonlyArray2<'py, u8>,
    cols: usize,
    rows: usize,
    square_mm: f64,
    sheet_mm: [f64; 4],
    inits: Option<Vec<(String, PyReadonlyArray2<'py, f64>)>>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    if cols < 2 || rows < 2 || square_mm.is_nan() || square_mm <= 0.0 {
        return Err(PyValueError::new_err(
            "need cols, rows >= 2 and square_mm > 0",
        ));
    }
    let (h, w) = image.as_array().dim();
    if h < 64 || w < 64 {
        return Err(PyValueError::new_err(format!("image too small: {w} x {h}")));
    }
    let board = Board {
        cols,
        rows,
        square: square_mm,
        sheet: sheet_mm,
    };
    let extra = inits
        .unwrap_or_default()
        .iter()
        .map(|(label, hm)| {
            Ok(boardfit::Init {
                label: label.clone(),
                h: to_matrix3(hm, "init homography")?,
                rough: false,
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let g: Array2<u8> = image.as_array().to_owned();
    let res = py.detach(|| boardfit::detect(&board, g.view(), &extra));
    let Some(res) = res else { return Ok(None) };
    let d = PyDict::new(py);
    d.set_item("init", &res.init)?;
    d.set_item(
        "homography",
        Array2::from_shape_fn((3, 3), |(r, c)| res.h[(r, c)]).into_pyarray(py),
    )?;
    d.set_item("specificity", res.specificity)?;
    d.set_item("rejected", res.rejected)?;
    if let Some(c) = res.corners {
        let n = c.points.len();
        d.set_item(
            "points",
            Array2::from_shape_fn((n, 2), |(k, j)| c.points[k][j]).into_pyarray(py),
        )?;
        d.set_item("ok", Array1::from_vec(c.ok).into_pyarray(py))?;
        d.set_item(
            "local_corr",
            Array1::from_vec(c.local_corr).into_pyarray(py),
        )?;
        d.set_item("anchored", c.anchored)?;
        d.set_item("visible", c.visible.into_pyarray(py))?;
    }
    Ok(Some(d))
}

pub fn register(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(fit_board, m)?)?;
    Ok(())
}
