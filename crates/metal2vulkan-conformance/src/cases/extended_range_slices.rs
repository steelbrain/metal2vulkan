//! Kernel writes and reads of one slice of an array of Apple's two-plane extended-range format.
//!
//! The owned fixture `xr_two_plane_arrays` writes a buffer's `float4` values to one slice of a
//! `texture2d_array<float>` and reads one slice back. A case is a format, `RGB10A8_2P_XR10` or its
//! sRGB twin, over an array of three slices: one compute pass writes the last, the first and the
//! middle one, each its own values, and then reads all three. So a slice whose second plane lies
//! where another slice's does, or a write that reaches a neighbour, leaves values of the wrong
//! slice.
//!
//! The values run past what the format holds at both ends. Every answer compares exactly.
//!
//! Nothing here can fault a GPU: six dispatches of one thread a texel inside the texture, no loop
//! and no sampling.

use crate::case::{made, Abort, Case, Failure, Input, MetalSource, Side};
use crate::compute_pass::{ComputePass, ComputeStep, Dispatching};
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::texture::TextureRequest;
use crate::transcript::{ByteLayout, Element, Gaps, Node, Observed, Sites};
use metal2vulkan::metal::{PixelFormat, TextureType, TextureUsage};

/// The kernel that writes a slice.
const WRITE: &str = "xr2pa_write_float";
/// The kernel that reads one.
const READ: &str = "xr2pa_read_float";
const FIXTURE: Fixture = Fixture::new("xr_two_plane_arrays");
/// Each slice's texels.
const SIZE: [u32; 2] = [16, 4];
/// The slices, in the order they are written.
const WRITTEN: [u32; 3] = [2, 0, 1];
/// The bytes of a slice's `float4` values.
const LENGTH: usize = (SIZE[0] * SIZE[1] * 16) as usize;

/// One format's case.
pub struct ExtendedRangeSlices {
    name: &'static str,
    format: PixelFormat,
}

/// Both formats.
pub fn all() -> Vec<ExtendedRangeSlices> {
    vec![
        ExtendedRangeSlices {
            name: "xr-slices-rgb10a8-2p-xr10",
            format: PixelFormat::RGB10A82PXR10,
        },
        ExtendedRangeSlices {
            name: "xr-slices-rgb10a8-2p-xr10-srgb",
            format: PixelFormat::RGB10A82PXR10SRGB,
        },
    ]
}

/// What slice `slice` is written with: sixteenths from -1 up, each slice from another start.
fn values(slice: u32) -> Vec<u8> {
    (0..SIZE[0] * SIZE[1] * 4)
        .map(|lane| ((lane * 5 + slice * 17) % 48) as f32 / 16.0 - 1.0)
        .flat_map(f32::to_le_bytes)
        .collect()
}

/// The kernels' constants: the row width and the slice.
fn constants(slice: u32) -> Vec<u8> {
    [SIZE[0], slice]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect()
}

impl Case for ExtendedRangeSlices {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        FIXTURE.shaders(&[WRITE, READ])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = FIXTURE.inputs()?;
        inputs.push(Input::bytes("format", &self.format.as_raw().to_le_bytes()));
        for slice in WRITTEN {
            inputs.push(Input::bytes(format!("slice {slice}"), &values(slice)));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = FIXTURE.library(side, sites, "library")?;
        let write = side.compute_pipeline(library, WRITE);
        let write = made(sites, "pipeline to write", write)?;
        let read = made(
            sites,
            "pipeline to read",
            side.compute_pipeline(library, READ),
        )?;
        let texture = TextureRequest {
            texture_type: TextureType::Type2DArray,
            slices: WRITTEN.len() as u32,
            usage: TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE,
            ..TextureRequest::read_2d(self.format.as_raw(), SIZE[0], SIZE[1])
        };
        let texture = made(sites, "texture", side.texture(&texture))?;

        let mut steps = vec![ComputeStep::Texture { texture, index: 0 }];
        let mut pass = |pipeline, buffer, slice| {
            steps.extend([
                ComputeStep::Pipeline(pipeline),
                ComputeStep::Buffer {
                    buffer,
                    offset: 0,
                    index: 0,
                },
                ComputeStep::Bytes {
                    bytes: constants(slice),
                    index: 1,
                },
                ComputeStep::DispatchThreads {
                    grid: [SIZE[0], SIZE[1], 1],
                    threads: [8, 4, 1],
                },
            ]);
        };
        for slice in WRITTEN {
            let from = made(
                sites,
                &format!("values of slice {slice}"),
                side.buffer(&values(slice)),
            )?;
            pass(write, from, slice);
        }
        let mut into = Vec::new();
        for slice in 0..WRITTEN.len() as u32 {
            let buffer = made(
                sites,
                &format!("answer of slice {slice}"),
                side.zeroed_buffer(LENGTH),
            )?;
            pass(read, buffer, slice);
            into.push((slice, buffer));
        }
        let outcome = side.compute_pass(&ComputePass {
            dispatching: Dispatching::Serial,
            steps: &steps,
        });
        let outcome = made(sites, "pass", outcome)?;
        if let Some((at, failure)) = outcome.first_refusal() {
            return Err(Abort {
                at: format!("step {at}"),
                failure: failure.clone(),
            });
        }
        if let Some(error) = outcome.error {
            return Err(Abort {
                at: "pass".to_owned(),
                failure: Failure::named("CommandBufferError", format!("{error:?}")),
            });
        }
        sites.push(Node::leaf("status", Observed::value(outcome.status)));
        for (slice, buffer) in into {
            let at = format!("slice {slice}");
            let bytes = made(
                sites,
                &format!("read of slice {slice}"),
                side.read_buffer(buffer, 0, LENGTH),
            )?;
            let across = SIZE[0] * 4;
            let layout =
                ByteLayout::rows(SIZE[1], Element::F32, across, across * 4, Gaps::Compared);
            sites.push(Node::leaf(at, Observed::bytes(bytes, layout)));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No two slices are written the same, so an answer names the slice it came from.
    #[test]
    fn each_slice_has_values_of_its_own() {
        for (at, one) in WRITTEN.iter().enumerate() {
            for other in &WRITTEN[at + 1..] {
                assert_ne!(values(*one), values(*other), "slices {one} and {other}");
            }
        }
    }
}
