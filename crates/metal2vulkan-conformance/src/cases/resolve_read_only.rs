//! **A resolve into a shader-read-only texture over a buffer**: the whole buffer after it.
//!
//! A resolve texture is not a target a pass renders to, and Metal resolves into one whose usage
//! names `MTLTextureUsageShaderRead` alone. Laid over a buffer
//! (`newTextureWithDescriptor:offset:bytesPerRow:`), such a texture has its texels in memory the
//! host reads whole. So a venue that keeps it as an image of its usage alone must resolve into that
//! image or beside it, and must leave the resolved texels, and nothing else, in the buffer. Every
//! other family's resolve texture names the render target usage.
//!
//! One command buffer a layout: a pass clears an `RGBA16Float` attachment of four samples and
//! eight rows to `(0.25, 0.5, 0.75, 1)`, draws white into each cell of a four by four grid of it
//! under a sample mask of the cell's own index (cell 0 keeps the clear), and resolves into the
//! texture; then a blit reads the texture into a second buffer. The two layouts put rows 256 bytes
//! apart, which some devices' own linear images cannot do behind a short row:
//!
//! - `padded`: rows of 8 texels, 64 bytes, so 192 bytes no texel covers follow each;
//! - `tight`: rows of 32 texels, all 256 bytes.
//!
//! The case compares both buffers of each:
//!
//! - `buffer`: every byte of the texture's buffer, which held `0xa5` before the pass: the 256 bytes
//!   before the texture, the texels, the bytes between its rows and the 256 or more after them;
//! - `texels`: the blit's read, which a program reads in the same command buffer.
//!
//! `resolve-into-view-over-buffer` resolves into, and reads, a view of such a texture in its own
//! format.
//!
//! The sample mask decides which samples a draw writes, so no cell rests on where the device puts a
//! sample, and every average of four of the case's values is a multiple of a sixteenth, exact in
//! `half`, so none rests on a rounding ([`super::resolve_then_load`] states both).
//!
//! Nothing here can fault a GPU: two passes over attachments of the case's own extents, fifteen
//! draws of three vertices each with no loop in either stage, and one blit each inside its buffer.

use crate::case::{call, made, Abort, Case, Handle, Input, MetalSource, Side};
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, OverBuffer, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep,
    RenderWork, ScissorBox, TargetSpec,
};
use crate::texture::TextureRequest;
use crate::transcript::{Aspect, ByteLayout, Element, Gaps, Node, Observed, Region, Sites, Value};
use metal2vulkan::metal::PixelFormat;

use super::extended_range_targets::{fixture, fixture_inputs, program, shader_refs};

/// The cases' names: their recordings' file names and their rows in the report.
const NAME: &str = "resolve-into-read-only-over-buffer";
const VIEW: &str = "resolve-into-view-over-buffer";

/// The owned fixture the resolve families share: the fullscreen triangle at vertex buffer 0's
/// depth, and white under fragment buffer 0's sample mask.
const DRAWS: &str = "rt6_resolves";
const VERTEX: &str = "rt6_resolve_full";
const FRAGMENT: &str = "rt6_resolve_masked";

/// The attachment's format and the resolve texture's, and its bytes a texel.
const FORMAT: PixelFormat = PixelFormat::RGBA16Float;
const TEXEL: u32 = 8;

/// The rows of every texture, and the cells along each axis.
const ROWS: u32 = 8;
const GRID: u32 = 4;

/// The two layouts: the site's name and the texels of a row.
const LAYOUTS: [(&str, u32); 2] = [("padded", 8), ("tight", 32)];

/// The attachment's samples.
const SAMPLES: u32 = 4;

/// The texture's place in its buffer: its first byte, and how far apart its rows lie.
const OFFSET: u32 = 256;
const PITCH: u32 = 256;

/// The buffer's bytes: a row's distance past the texture's last row.
const LENGTH: u32 = OFFSET + PITCH * (ROWS + 1);

/// What every byte of the buffer holds before the pass.
const PATTERN: u8 = 0xa5;

/// The attachment's clear: quarters, each exact in `half`.
const CLEAR: [f64; 4] = [0.25, 0.5, 0.75, 1.0];

/// The depth the triangle is drawn at; the pass has no depth attachment.
const Z: f32 = 0.5;

/// The attachment of `width` texels a row: four samples.
fn attachment(width: u32) -> TargetSpec {
    TargetSpec::plain(FORMAT, [width, ROWS]).multisampled(SAMPLES)
}

/// The resolve texture of `width` texels a row over `buffer`: shader read, and no render target
/// usage.
fn resolved(width: u32, buffer: Handle) -> TargetSpec {
    TargetSpec::read(FORMAT, [width, ROWS])
        .unrendered()
        .over_buffer(OverBuffer::new(
            buffer,
            u64::from(OFFSET),
            u64::from(PITCH),
            u64::from(width * TEXEL),
        ))
}

/// The one colour state the pipeline holds.
fn colors() -> [Option<ColorState>; 1] {
    [Some(ColorState::new(FORMAT))]
}

/// The pass over `width` texels a row: the clear, a draw into each cell but the first under its index as the mask, and the
/// resolve.
fn pass(width: u32, attachment: Handle, resolved: Handle, pipeline: Handle) -> RenderPass {
    let mut steps = vec![
        RenderStep::Pipeline(pipeline),
        RenderStep::VertexBytes {
            bytes: Z.to_le_bytes().to_vec(),
            index: 0,
        },
    ];
    for at in 1..GRID * GRID {
        let [across, down] = [width / GRID, ROWS / GRID];
        steps.extend([
            RenderStep::FragmentBytes {
                bytes: at.to_le_bytes().to_vec(),
                index: 0,
            },
            RenderStep::Scissor(ScissorBox::new(
                u64::from(at % GRID * across),
                u64::from(at / GRID * down),
                u64::from(across),
                u64::from(down),
            )),
            RenderStep::triangle(),
        ]);
    }
    RenderPass::clearing(vec![
        PassColor::cleared(attachment, CLEAR).resolving(resolved)
    ])
    .drawing(steps)
}

/// The layout the whole buffer is compared under: `half`s, end to end.
fn buffer_layout() -> ByteLayout {
    ByteLayout {
        region: Region::Buffer {
            offset: 0,
            length: u64::from(LENGTH),
        },
        element: Element::F16,
        row_offset: 0,
        row_elements: PITCH / 2,
        row_pitch: PITCH,
        rows: LENGTH / PITCH,
        image_pitch: LENGTH,
        images: 1,
        gaps: Gaps::Compared,
    }
}

/// The layout the blit's read is compared under: packed rows.
fn texels_layout(width: u32) -> ByteLayout {
    ByteLayout::image(
        Aspect::Color,
        [width, ROWS],
        Element::F16,
        width * 4,
        width * TEXEL,
        Gaps::Compared,
    )
}

/// The view of a resolve texture of `width` texels a row, in its own format.
fn view(width: u32, texture: Handle) -> TextureRequest<'static> {
    TextureRequest::read_2d(FORMAT.as_raw(), width, ROWS).viewing(texture)
}

/// One case: the resolve into the texture, or into a view of it.
pub struct ResolveReadOnly {
    view: bool,
}

/// Every case of the family.
pub fn all() -> [ResolveReadOnly; 2] {
    [false, true].map(|view| ResolveReadOnly { view })
}

impl Case for ResolveReadOnly {
    fn name(&self) -> &'static str {
        match self.view {
            false => NAME,
            true => VIEW,
        }
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        shader_refs(DRAWS, &[VERTEX, FRAGMENT])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let zero = Handle(0);
        let mut inputs = fixture_inputs("draws", DRAWS)?;
        inputs.extend([
            Input::bytes(
                "render-pipeline",
                &RenderPipelineSpec::new(VERTEX, FRAGMENT, &colors())
                    .multisampled(SAMPLES)
                    .words(),
            ),
            Input::bytes("buffer", &[PATTERN; LENGTH as usize]),
        ]);
        for (name, width) in LAYOUTS {
            let resolved = resolved(width, zero).words();
            inputs.extend([
                Input::bytes(format!("target:{name}"), &attachment(width).words()),
                Input::bytes(format!("target:resolve:{name}"), &resolved),
                Input::bytes(
                    format!("pass:{name}"),
                    &pass(width, zero, zero, zero).words(),
                ),
            ]);
            if self.view {
                let view = view(width, zero).words();
                inputs.push(Input::bytes(format!("view:{name}"), &view));
            }
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = fixture(DRAWS, VERTEX).library(side, sites, "library")?;
        let colors = colors();
        let pipeline = made(
            sites,
            "render-pipeline",
            side.render_pipeline(
                library,
                &RenderPipelineSpec::new(VERTEX, FRAGMENT, &colors).multisampled(SAMPLES),
            ),
        )?;
        for (name, width) in LAYOUTS {
            let at = |what: &str| format!("{what}/{name}");
            let buffer = made(
                sites,
                &at("buffer"),
                side.buffer(&[PATTERN; LENGTH as usize]),
            )?;
            let texture = made(
                sites,
                &at("target/resolve"),
                side.target(&resolved(width, buffer)),
            )?;
            let texture = match self.view {
                false => texture,
                true => made(sites, &at("view"), side.texture(&view(width, texture)))?,
            };
            let samples = made(sites, &at("target"), side.target(&attachment(width)))?;
            let bytes = (width * TEXEL * ROWS) as usize;
            let into = made(sites, &at("buffer/texels"), side.zeroed_buffer(bytes))?;
            let work = vec![
                RenderWork::Pass(pass(width, samples, texture, pipeline)),
                RenderWork::ReadTexture {
                    texture,
                    into,
                    offset: 0,
                    row_pitch: width * TEXEL,
                    size: [width, ROWS],
                    plane: Plane::Whole,
                    at: ReadAt::BASE,
                },
            ];
            let outcome = call(sites, &at("render"), side.render(&work), |_| Value::Absent)?;
            program(sites, &at("program"), &outcome, &work);
            for (site, buffer, length, layout) in [
                ("buffer", buffer, LENGTH as usize, buffer_layout()),
                ("texels", into, bytes, texels_layout(width)),
            ] {
                let read = call(
                    sites,
                    &format!("read-back/{name}/{site}"),
                    side.read_buffer(buffer, 0, length),
                    |_| Value::Absent,
                )?;
                sites.push(Node::leaf(
                    format!("{name}/{site}"),
                    Observed::bytes(read, layout),
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every layout's rows lie inside the buffer with bytes before and after them, one's fill
    /// their distance and the other's do not, the grid divides them, and the layout the buffer is
    /// compared under covers all of it.
    #[test]
    fn one_layout_pads_its_rows_and_every_byte_of_the_buffer_is_compared() {
        for (name, width) in LAYOUTS {
            assert_eq!(width * TEXEL < PITCH, name == "padded", "{name}");
            assert!(width * TEXEL <= PITCH, "{name}");
            assert_eq!((width % GRID, ROWS % GRID), (0, 0), "{name}");
        }
        const { assert!(OFFSET > 0 && OFFSET + PITCH * ROWS < LENGTH) };
        let layout = buffer_layout();
        assert_eq!(layout.row_pitch * layout.rows, LENGTH);
        assert_eq!(layout.row_elements * 2, layout.row_pitch);
    }

    /// Every average of four samples of the clear and white is a multiple of a sixteenth, exact in
    /// `half`.
    #[test]
    fn every_average_is_exact_in_half() {
        for channel in CLEAR {
            for covered in 0..=SAMPLES {
                let average = (channel * f64::from(SAMPLES - covered) + f64::from(covered)) / 4.0;
                assert_eq!((average * 16.0).fract(), 0.0, "{channel} by {covered}");
            }
        }
    }
}
