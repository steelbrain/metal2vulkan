//! Programmable sample positions: where a multisample pass's samples lie in each pixel
//! (`MTLRenderPassDescriptor`'s `setSamplePositions:count:`).

/// `MTLSamplePosition`: where a sample lies in its pixel, from the pixel's top-left corner, each
/// coordinate in `[0, 1)`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SamplePosition {
    /// `x`, rightward.
    pub x: f32,
    /// `y`, downward.
    pub y: f32,
}

impl SamplePosition {
    /// `MTLSamplePositionMake(x, y)`.
    pub fn new(x: f32, y: f32) -> SamplePosition {
        SamplePosition { x, y }
    }
}
