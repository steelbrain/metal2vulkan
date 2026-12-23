//! A draw that reads one texture over a buffer while its pass renders another over other bytes of
//! the same buffer.
//!
//! | case | what the pass renders | what its draw reads |
//! |---|---|---|
//! | `buffer-sibling-read` | a target of render-target usage alone | a texture of shader-read usage alone |
//! | `buffer-sibling-read-both-usages` | a target of both usages | another of both |
//! | `buffer-sibling-read-two-targets` | two targets of both usages, the second loaded and never drawn into | a third of both |
//! | `buffer-sibling-read-between-rows` | a target of both usages, its rows 512 bytes apart | another of both, whose rows lie between the target's |
//!
//! Every texture is `BGRA8Unorm`, 64 x 64, so a row is 256 bytes. In the first three cases the
//! rows are contiguous and each texture starts where the one before it ends. The buffer holds a
//! code of its own in every eight rows of every texture before the pass. The pass clears its first target and draws a rectangle inside its edges with the owned fixture
//! `psb_reads`' `psb_read`, which writes the read texel's channels as `(b, r, g)`, opaque. So a
//! texel the draw wrote says which texture's row it read, and the read of the target's clear, or
//! of the bytes the clear covered, would be another texel.
//!
//! The answer is each texture's texels as the CPU reads them in the buffer after the pass, as
//! their runs of equal rows ([`super::pass_start_reads`]).

use super::pass_start_reads::{corners, texel_rows};
use crate::case::{call, made, Abort, Case, Failure, Handle, Input, MetalSource, Side};
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, OverBuffer, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    ScissorBox, TargetSpec,
};
use crate::transcript::{Digest, Node, Observed, Sites, Value};
use metal2vulkan::metal::{ColorWriteMask, PixelFormat, PrimitiveType};

/// The owned fixture of the rectangle and the read, and the two functions of it.
const FIXTURE: &str = "psb_reads";
const RECT: &str = "psb_rect";
const READ: &str = "psb_read";

/// The format of every texture, and the bytes of a texel of it.
const FORMAT: PixelFormat = PixelFormat::BGRA8Unorm;
const TEXEL: usize = 4;

/// Every texture's side in texels, and the bytes of a row.
const SIDE: u32 = 64;
const ROW: u64 = 256;

/// The rows of a texture of one code.
const BAND: u32 = 8;

/// The pass's clear of its first target. Each channel is a whole code over 255.
const CLEAR: [f64; 4] = [200.0 / 255.0, 40.0 / 255.0, 120.0 / 255.0, 160.0 / 255.0];

/// The pixels the draw covers: inside the target, off its edges.
const AREA: ScissorBox = ScissorBox::new(8, 6, 40, 50);

/// The runs record mode takes each case over.
const RUNS: u32 = 3;

/// The texel every pixel of row `y` of texture `at` holds before the pass, no two textures' and
/// no two bands' alike.
fn held(at: usize, y: u32) -> [u8; TEXEL] {
    let band = (y / BAND) as u8;
    [band + 1, 0x60 + 0x20 * at as u8, 0xff - band, 0xf0]
}

/// A row of the family.
struct Row {
    case: &'static str,
    /// The targets the pass renders: the buffer's first textures. The draw reads the next one.
    targets: usize,
    /// Every texture has both usages, else each the one its use needs.
    both: bool,
    /// The bytes from a row's start to the next's.
    pitch: u64,
    /// The bytes from a texture's start to the next's.
    step: u64,
}

impl Row {
    /// A row of the textures that follow one another, their rows contiguous.
    const fn contiguous(case: &'static str, targets: usize, both: bool) -> Row {
        let step = ROW * SIDE as u64;
        Row {
            case,
            targets,
            both,
            pitch: ROW,
            step,
        }
    }
}

const ROWS: [Row; 4] = [
    Row::contiguous("buffer-sibling-read", 1, false),
    Row::contiguous("buffer-sibling-read-both-usages", 1, true),
    Row::contiguous("buffer-sibling-read-two-targets", 2, true),
    Row {
        case: "buffer-sibling-read-between-rows",
        targets: 1,
        both: true,
        pitch: 2 * ROW,
        step: ROW,
    },
];

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    ROWS.iter()
        .map(|row| Box::new(BufferSiblingRead { row }) as _)
        .collect()
}

/// A case: one row.
pub struct BufferSiblingRead {
    row: &'static Row,
}

impl Row {
    /// The buffer's textures: the targets, then the one the draw reads.
    const fn textures(&self) -> usize {
        self.targets + 1
    }

    /// The buffer's bytes: to the end of the last texture's last row.
    const fn len(&self) -> usize {
        (self.targets as u64 * self.step + (SIDE as u64 - 1) * self.pitch + ROW) as usize
    }

    /// The bytes in the buffer of row `y` of texture `at`.
    fn row(&self, at: usize, y: u32) -> std::ops::Range<usize> {
        let start = (at as u64 * self.step + u64::from(y) * self.pitch) as usize;
        start..start + ROW as usize
    }

    /// The buffer's bytes before the pass.
    fn bytes(&self) -> Vec<u8> {
        let mut bytes = vec![0; self.len()];
        for at in 0..self.textures() {
            for y in 0..SIDE {
                bytes[self.row(at, y)].copy_from_slice(&held(at, y).repeat(SIDE as usize));
            }
        }
        bytes
    }

    /// Texture `at` of the buffer.
    fn texture(&self, buffer: Handle, at: usize) -> TargetSpec {
        let size = [SIDE; 2];
        let spec = match (self.both, at < self.targets) {
            (true, _) => TargetSpec::read(FORMAT, size),
            (false, true) => TargetSpec::plain(FORMAT, size),
            (false, false) => TargetSpec::read(FORMAT, size).unrendered(),
        };
        spec.over_buffer(OverBuffer::new(
            buffer,
            at as u64 * self.step,
            self.pitch,
            ROW,
        ))
    }

    /// The pipeline's colour attachments: the first written, the second not.
    fn colors(&self) -> Vec<Option<ColorState>> {
        let second = ColorState::new(FORMAT).masked(ColorWriteMask::NONE);
        [ColorState::new(FORMAT), second]
            .into_iter()
            .take(self.targets)
            .map(Some)
            .collect()
    }

    /// The pass, over `textures` in the buffer's order.
    fn pass(&self, pipeline: Handle, textures: &[Handle]) -> RenderPass {
        let colors = (textures.iter().take(self.targets).enumerate())
            .map(|(at, target)| match at {
                0 => PassColor::cleared(*target, CLEAR),
                _ => PassColor::loaded(*target),
            })
            .collect();
        let whole = ScissorBox::new(0, 0, u64::from(SIDE), u64::from(SIDE));
        RenderPass::clearing(colors).drawing(vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::VertexBytes {
                bytes: corners([SIDE; 2], whole),
                index: 0,
            },
            RenderStep::FragmentTexture {
                texture: textures[self.targets],
                index: 0,
            },
            RenderStep::Scissor(AREA),
            RenderStep::Draw {
                primitive: PrimitiveType::Triangle,
                first: 0,
                count: 6,
                instances: 1,
            },
        ])
    }
}

impl Case for BufferSiblingRead {
    fn name(&self) -> &'static str {
        self.row.case
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn record_runs(&self) -> u32 {
        RUNS
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let fixture = Fixture::new(FIXTURE);
        let mut shaders = Vec::new();
        for extension in [RUNTIME_TEXT, METAL_TEXT] {
            shaders.push(ShaderRef {
                fixture: format!("{FIXTURE}{extension}"),
                entry: format!("{RECT}+{READ}"),
                source_sha256: crate::sha256_hex(fixture.text(extension)?.as_bytes()),
            });
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let fixture = Fixture::new(FIXTURE);
        let row = self.row;
        let mut inputs = vec![
            Input {
                name: format!("air:{FIXTURE}"),
                digest: Digest::sha256(fixture.text(RUNTIME_TEXT)?.as_bytes()),
            },
            Input {
                name: format!("air-typed:{FIXTURE}"),
                digest: Digest::sha256(fixture.text(METAL_TEXT)?.as_bytes()),
            },
            Input::bytes("buffer", &row.bytes()),
            Input::bytes(
                "pipeline",
                &RenderPipelineSpec::new(RECT, READ, &row.colors()).words(),
            ),
        ];
        // A handle's number is a side's own: a placeholder stands in for each.
        for at in 0..row.textures() {
            let spec = row.texture(Handle(0), at);
            inputs.push(Input::bytes(format!("texture:{at}"), &spec.words()));
        }
        let pass = row.pass(Handle(0), &vec![Handle(0); row.textures()]);
        inputs.push(Input::bytes("pass", &pass.words()));
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let row = self.row;
        let loaded = Fixture::new(FIXTURE).loaded().map_err(|why| Abort {
            at: format!("library:{FIXTURE}"),
            failure: Failure::named("FixtureNotRead", why),
        })?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let colors = row.colors();
        let pipeline = made(
            sites,
            "pipeline",
            side.render_pipeline(library, &RenderPipelineSpec::new(RECT, READ, &colors)),
        )?;
        let buffer = made(sites, "buffer", side.buffer(&row.bytes()))?;
        let mut textures = Vec::new();
        for at in 0..row.textures() {
            let spec = row.texture(buffer, at);
            textures.push(made(sites, &format!("texture:{at}"), side.target(&spec))?);
        }
        let work = vec![RenderWork::Pass(row.pass(pipeline, &textures))];
        let outcome = call(sites, "render", side.render(&work), |outcome| {
            outcome.status.clone()
        })?;
        // The pass's own answer, so a refused draw is named rather than read as a difference in
        // the texels.
        let refused = outcome.refused.first().and_then(Option::as_ref);
        sites.push(Node::leaf(
            "pass",
            Observed::value(match refused {
                Some(failure) => failure.recorded(),
                None => Value::ok(Value::Absent),
            }),
        ));
        if let Some(failure) = refused {
            return Err(Abort {
                at: "pass".into(),
                failure: failure.clone(),
            });
        }
        let bytes = call(
            sites,
            "read-back",
            side.read_buffer(buffer, 0, row.len()),
            |_| Value::Absent,
        )?;
        for at in 0..row.textures() {
            let texels: Vec<u8> = (0..SIDE)
                .flat_map(|y| bytes[row.row(at, y)].iter().copied())
                .collect();
            sites.push(Node::leaf(
                format!("texels-{at}"),
                Observed::value(texel_rows(&texels, SIDE)),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::pass_start_reads::texel;
    use super::*;
    use std::collections::BTreeSet;

    /// What the draw writes for the texel `seen`, as `psb_read` reorders its channels.
    fn read([b, g, r, _]: [u8; TEXEL]) -> [u8; TEXEL] {
        [g, r, b, 255]
    }

    /// Each texel the draw can write says which texture and band it read: the read texture's, its
    /// target's bytes from before the pass, or the clear. None of them is a texel the pass leaves
    /// where the draw is not.
    #[test]
    fn a_read_of_each_texture_writes_a_texel_of_its_own() {
        for row in &ROWS {
            let mut seen: Vec<[u8; TEXEL]> = (0..row.textures())
                .flat_map(|at| (0..SIDE / BAND).map(move |band| held(at, band * BAND)))
                .collect();
            seen.push(texel(CLEAR));
            let written: BTreeSet<_> = seen.iter().map(|t| read(*t)).collect();
            assert_eq!(written.len(), seen.len(), "{}", row.case);
            for texel in &seen {
                assert!(!written.contains(texel), "{}: {texel:?}", row.case);
            }
        }
    }

    /// No two rows of a case's textures have a byte in common, and none asks Metal for the pitch
    /// that ends its process.
    #[test]
    fn the_rows_of_a_cases_textures_lie_apart() {
        for row in &ROWS {
            let mut held = vec![false; row.len()];
            for at in 0..row.textures() {
                let over = row.texture(Handle(0), at).over_buffer;
                let stride = over.expect("over the buffer").unsafe_stride();
                assert_eq!(stride, None, "{}", row.case);
                for y in 0..SIDE {
                    for byte in &mut held[row.row(at, y)] {
                        assert!(!*byte, "{}: texture {at}, row {y}", row.case);
                        *byte = true;
                    }
                }
            }
        }
    }
}
