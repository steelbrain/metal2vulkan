//! The samples of a target of several, for the cases that ask what each holds.
//!
//! Neither side copies such a target, so a kernel of `engine/sample_fill` reads one sample a
//! threadgroup, through a view whose texels are words of the same bytes.

use crate::case::{Abort, Handle};
use crate::render::{Dispatch, Plane, RenderWork};
use crate::scene::Bench;
use crate::texture_views::{ParentShape, ViewCall, ViewRequest};
use metal2vulkan::metal::{PixelFormat, TextureType};

const FIXTURE: &str = "engine/sample_fill";

/// What reads one plane of one target.
pub(super) struct SampleWords {
    pipeline: Handle,
    view: Handle,
    /// The words the kernel stores of a sample, and the bytes of them the sample has.
    words: u32,
    width: usize,
}

impl SampleWords {
    /// The samples of `plane` of `target`, a 2D multisample texture made with a shader read and a
    /// pixel format view, `width` bytes each.
    pub(super) fn of(
        b: &mut Bench<'_>,
        target: Handle,
        (plane, width): (Plane, usize),
    ) -> Result<SampleWords, Abort> {
        let (entry, format) = match (plane, width) {
            (Plane::Depth, _) => ("sample_read_depth", None),
            (Plane::Stencil, _) => ("sample_read_stencil", Some(PixelFormat::X32Stencil8)),
            (_, 1) => ("sample_read_color", Some(PixelFormat::R8Uint)),
            (_, 2) => ("sample_read_color", Some(PixelFormat::R16Uint)),
            (_, 4) => ("sample_read_color", Some(PixelFormat::R32Uint)),
            (_, 8) => ("sample_read_color", Some(PixelFormat::RG32Uint)),
            _ => ("sample_read_color", Some(PixelFormat::RGBA32Uint)),
        };
        let pipeline = b.kernel(FIXTURE, entry)?;
        let view = match format {
            None => target,
            Some(format) => {
                let mut shape = ParentShape::texture_2d(format, 1);
                shape.texture_type = TextureType::Type2DMultisample;
                let request = ViewRequest::whole(ViewCall::PixelFormat, &shape, format);
                b.view(target, &request)?
            }
        };
        let words = (width as u32).div_ceil(4);
        Ok(SampleWords {
            pipeline,
            view,
            words,
            width,
        })
    }

    /// The bytes of each sample of the first `size` texels, a texel's `samples` one after another.
    pub(super) fn read(
        &self,
        b: &mut Bench<'_>,
        [across, down]: [u32; 2],
        samples: u32,
    ) -> Result<Vec<u8>, Abort> {
        let length = (across * down * samples * self.words * 4) as usize;
        let into = b.zeroed(length)?;
        let shape = b.words(&[across, samples, self.words])?;
        b.render(&[RenderWork::Dispatch(Dispatch {
            pipeline: self.pipeline,
            buffers: vec![(into, 0), (shape, 0)],
            textures: vec![self.view],
            grid: [across, down, samples],
            threads: [1; 3],
        })])?;
        let bytes = b.read(into, length)?;
        // A sample of fewer bytes than its words fills the first of them.
        let each = bytes.chunks(self.words as usize * 4);
        Ok((each.flat_map(|sample| &sample[..self.width]).copied()).collect())
    }
}
