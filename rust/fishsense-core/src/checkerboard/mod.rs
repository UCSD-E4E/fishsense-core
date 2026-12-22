//! Checkerboard corners by fitting the known board to the image.
//!
//! [`boardfit`] is the pipeline (see its docs); the other modules are the
//! image operations it needs, written in Rust so the crate links no OpenCV.

pub mod board;
pub mod boardfit;
pub mod ecc;
pub mod imgproc;
pub mod subpix;
pub mod template;

#[cfg(test)]
mod tests;

pub use board::Board;
pub use boardfit::{BoardFit, Corners, Init, detect, fit};
