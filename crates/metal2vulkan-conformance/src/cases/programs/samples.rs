//! The multisample textures a row's kernel reads, filled sample by sample.
//!
//! Neither API uploads to a multisample texture, so a draw writes it: the fixture `sample_fill`
//! draws one triangle over a slice, and its fragment function writes each sample from a buffer. A
//! colour goes through a view of the texture as an unsigned integer format of its texel's size, so
//! its bits cross as they are; a depth is written as the depth it is.

use super::{stated, Kind, Texture};
use crate::case::{Answer, Handle, Side};
use crate::render::{
    AttachmentPlace, ColorState, PassColor, PassDepth, RenderPass, RenderPipelineSpec, RenderStep,
    RenderWork, TargetShape, TargetSpec,
};
use crate::texture_views::{ParentShape, ViewCall, ViewRequest};
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{PixelFormat, PrimitiveType, TextureType};

/// The fixture that fills a slice.
pub(in super::super) const FIXTURE: &str = "engine/sample_fill";

/// The functions of [`FIXTURE`] the rows run.
pub(in super::super) const ENTRIES: [&str; 3] = [VERTEX, COLOR, DEPTH];
const VERTEX: &str = "sample_fill_vertex";
const COLOR: &str = "sample_fill_color";
const DEPTH: &str = "sample_fill_depth";

/// A multisample texture to fill.
pub(in super::super) struct Filled {
    pub(in super::super) format: PixelFormat,
    pub(in super::super) size: [u32; 2],
    pub(in super::super) samples: u32,
    /// The slices of an array; `None` for a texture that is none.
    pub(in super::super) slices: Option<u32>,
}

/// `texture` on `side`: each slice drawn whole by `library`'s functions from its own bytes.
pub(super) fn made(side: &mut dyn Side, texture: &Texture, library: Handle) -> Answer<Handle> {
    let ([width, height, _], slices) = texture.texture_type.extent(texture.dimensions, 0);
    let filled = Filled {
        format: texture.format().map_err(stated)?,
        size: [width, height],
        samples: texture.sample_count,
        slices: matches!(texture.texture_type, Kind::D2MultisampleArray).then_some(slices),
    };
    filled.made(side, texture.start.bytes().map_err(stated)?, library)
}

impl Filled {
    /// The texture, each slice drawn whole by `library`'s functions from its part of `bytes`, which
    /// hold a pixel's samples one after another, then the row's pixels, then the slices.
    pub(in super::super) fn made(
        &self,
        side: &mut dyn Side,
        bytes: &[u8],
        library: Handle,
    ) -> Answer<Handle> {
        let (format, samples, [width, height]) = (self.format, self.samples, self.size);
        let slices = self.slices.unwrap_or(1);
        let pixels = (width * height * samples * slices) as usize;
        let texel = bytes.len() / pixels;
        let depth = format == PixelFormat::Depth32Float;
        // The unsigned format of the colour's texel, and the bytes of one of its channels.
        let (raw, channel) = match (depth, texel) {
            (true, 4) => (format, 4),
            (false, 4) => (PixelFormat::R32Uint, 4),
            (false, 8) => (PixelFormat::RGBA16Uint, 2),
            (false, 16) => (PixelFormat::RGBA32Uint, 4),
            _ => return Err(stated(format!("samples of {format:?}"))),
        };
        let mut spec = TargetSpec::read(format, self.size).multisampled(samples);
        let mut shape = ParentShape {
            texture_type: TextureType::Type2DMultisample,
            slices: slices.into(),
            ..ParentShape::texture_2d(format, 1)
        };
        if self.slices.is_some() {
            spec = spec.shaped(TargetShape::multisample_array(slices));
            shape.texture_type = TextureType::Type2DMultisampleArray;
        }
        let viewed = raw != format;
        let target = side.target(&if viewed { spec.viewed() } else { spec })?;
        let drawn = match viewed {
            false => target,
            true => {
                let request = ViewRequest::whole(ViewCall::PixelFormat, &shape, raw);
                side.texture_view(target, &request)?
            }
        };
        let colors = [Some(ColorState::new(raw))];
        let mut pipeline = match depth {
            true => RenderPipelineSpec::new(VERTEX, DEPTH, &[]),
            false => RenderPipelineSpec::new(VERTEX, COLOR, &colors),
        };
        pipeline.depth_format = depth.then_some(format);
        pipeline.samples = samples;
        let pipeline = side.render_pipeline(library, &pipeline)?;
        let words =
            |of: &[u32]| -> Vec<u8> { of.iter().flat_map(|word| word.to_le_bytes()).collect() };
        let fill = side.buffer(&words(&[width, samples, 1]))?;

        let slice = (width * height * samples) as usize * texel;
        let mut passes = Vec::new();
        for (at, texels) in (0..slices).zip(bytes.chunks_exact(slice)) {
            // The fragment function reads a depth as a word, and a colour as four, one a channel.
            let mut wide = Vec::new();
            for texel in texels.chunks_exact(texel) {
                let mut held = [0; 16];
                for (word, value) in
                    (held.as_chunks_mut::<4>().0.iter_mut()).zip(texel.chunks_exact(channel))
                {
                    word[..channel].copy_from_slice(value);
                }
                wide.extend(&held[..if depth { 4 } else { 16 }]);
            }
            let texels = side.buffer(&wide)?;
            let mut steps = vec![RenderStep::Pipeline(pipeline)];
            if depth {
                let mut state = DepthStencilDescriptor::default();
                state.depth_write_enabled = true;
                steps.push(RenderStep::DepthStencilState(
                    side.depth_stencil_state(&state)?,
                ));
            }
            steps.extend((0..).zip([texels, fill]).map(|(index, buffer)| {
                RenderStep::FragmentBuffer {
                    buffer,
                    offset: 0,
                    index,
                }
            }));
            steps.push(RenderStep::Draw {
                primitive: PrimitiveType::Triangle,
                first: 0,
                count: 3,
                instances: 1,
            });
            let place = AttachmentPlace::slice(at);
            let pass = match depth {
                true => RenderPass::clearing(Vec::new())
                    .with_depth(PassDepth::cleared(target, 0.0).placed(place)),
                false => {
                    RenderPass::clearing(vec![PassColor::cleared(drawn, [0.0; 4]).placed(place)])
                }
            };
            passes.push(RenderWork::Pass(pass.drawing(steps)));
        }
        let outcome = side.render(&passes)?;
        match (0..passes.len()).find_map(|piece| outcome.refusal(piece)) {
            Some(failure) => Err(failure.clone()),
            None => Ok(target),
        }
    }
}
