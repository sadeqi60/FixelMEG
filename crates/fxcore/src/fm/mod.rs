//! Brain foundation models: weight loading, CPU inference kernels and the
//! model implementations (each validated against its PyTorch reference).
pub mod ops;
pub mod st;
pub mod ubm;
pub mod pt;
pub mod brainomni;
pub mod analysis;
pub mod eegfm;
pub mod fslr;
pub mod sleepfm;
pub mod onnx;
pub mod siglip;
mod simd;
pub mod biomedclip;
