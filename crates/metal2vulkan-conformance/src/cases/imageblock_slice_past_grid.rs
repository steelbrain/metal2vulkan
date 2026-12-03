//! A kernel's explicit imageblock written through a slice from a partial threadgroup: what the
//! cells of the threads past the grid hold.
//!
//! The owned fixture `tib_imageblock_slices`'s `tib_slot_half_slice` (its source says what each
//! thread does) runs as one compute pass: the encoder sets a 4 by 4 imageblock, then
//! `dispatchThreads:threadsPerThreadgroup:` runs a grid of 6 by 7 threads in 4 by 4 threadgroups,
//! so three of the four threadgroups are partial: one in x, one in y and the corner. Each thread
//! stores its value in its own cell, and after the imageblock barrier the threadgroup's first
//! thread writes the whole 4 by 4 slice at its threadgroup's origin of an 8 by 8 `RGBA16Float`
//! texture, so every slice lies inside it.
//!
//! Metal's documentation says nothing of what a slice holds at the cells of threads a partial
//! threadgroup does not run. This case carries the answer the Apple M3 Max recorded, and claims no
//! more than that: every such cell's texel is zero, as a texel the slice did not write would keep
//! [`SENTINEL`] and a cell some thread stored would hold that thread's value.
//!
//! Every texel holds [`SENTINEL`] before the dispatch, and the texture is compared whole. Every
//! value is exact in a half. Nothing here can fault a GPU: one pass of one dispatch, four
//! threadgroups of at most 16 threads, loop-free, every cell a thread stores its own and every
//! slice inside the texture.

use crate::case::{
    call, made, Abort, Case, Failure, Handle, Input, MetalSource, Side, TextureRole, TextureSpec,
};
use crate::compute_pass::{ComputePass, ComputeStep, Dispatching};
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::transcript::{
    Aspect, ByteLayout, Digest, Element, Gaps, Node, Observed, Region, Sites, Value,
};
use metal2vulkan::metal::PixelFormat;

/// The case.
pub struct ImageblockSlicePastGrid;

/// The case's name.
pub const NAME: &str = "compute-imageblock-slice-past-the-grid";

/// The fixture and the kernel the case runs.
const FIXTURE: Fixture = Fixture {
    name: "tib_imageblock_slices",
    entry: "tib_slot_half_slice",
};

/// A threadgroup's threads along x and y, which is the imageblock's extent too.
const GROUP: u32 = 4;

/// The grid, in threads: not a whole number of threadgroups along either axis.
const GRID: [u32; 3] = [6, 7, 1];

/// The texture's extent: the grid's threadgroups, whole.
const SIZE: [u32; 2] = [8, 8];

/// Bytes of one `RGBA16Float` texel.
const TEXEL: u32 = 8;

/// The half every channel of every texel holds before the dispatch: -1.
pub const SENTINEL: u16 = 0xbc00;

/// The texture's bytes before the dispatch.
fn fill() -> Vec<u8> {
    SENTINEL
        .to_le_bytes()
        .repeat((SIZE[0] * SIZE[1] * 4) as usize)
}

fn spec() -> TextureSpec {
    TextureSpec::new(
        PixelFormat::RGBA16Float,
        SIZE,
        SIZE[0] * TEXEL,
        TextureRole::Write,
    )
}

/// The layout the texels are compared under: one row a texel, a half a channel, so a difference
/// names the texel (`y * 8 + x`) and the channel.
fn layout() -> ByteLayout {
    let texels = SIZE[0] * SIZE[1];
    ByteLayout {
        region: Region::Texture {
            level: 0,
            slice: 0,
            aspect: Aspect::Color,
            sample: 0,
            origin: [0, 0, 0],
            size: [SIZE[0], SIZE[1], 1],
        },
        element: Element::U16,
        row_offset: 0,
        row_elements: 4,
        row_pitch: TEXEL,
        rows: texels,
        image_pitch: texels * TEXEL,
        images: 1,
        // A row is one texel's channels and the texels abut, so there is no byte outside one.
        gaps: Gaps::Ignored,
    }
}

/// The pass: the texture at slot 0, the imageblock's size, one dispatch of the grid.
fn steps(pipeline: Handle, texture: Handle) -> Vec<ComputeStep> {
    vec![
        ComputeStep::Pipeline(pipeline),
        ComputeStep::Texture { texture, index: 0 },
        ComputeStep::ImageblockSize {
            width: GROUP,
            height: GROUP,
        },
        ComputeStep::DispatchThreads {
            grid: GRID,
            threads: [GROUP, GROUP, 1],
        },
    ]
}

impl Case for ImageblockSlicePastGrid {
    fn name(&self) -> &'static str {
        NAME
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = Vec::new();
        for extension in [RUNTIME_TEXT, METAL_TEXT] {
            shaders.push(ShaderRef {
                fixture: format!("{}{extension}", FIXTURE.name),
                entry: FIXTURE.entry.to_owned(),
                source_sha256: crate::sha256_hex(FIXTURE.text(extension)?.as_bytes()),
            });
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let steps = steps(Handle(0), Handle(0));
        Ok(vec![
            Input {
                name: "air".to_owned(),
                digest: Digest::sha256(FIXTURE.text(RUNTIME_TEXT)?.as_bytes()),
            },
            Input {
                name: "air-typed".to_owned(),
                digest: Digest::sha256(FIXTURE.text(METAL_TEXT)?.as_bytes()),
            },
            Input::bytes("entry", FIXTURE.entry.as_bytes()),
            Input::bytes("texture:fill", &fill()),
            // The pass, with its grid and threadgroup: a case re-pointed at another grid is
            // another question, so its recording cannot stand for this one.
            Input::bytes(
                "pass",
                &ComputePass {
                    dispatching: Dispatching::Serial,
                    steps: &steps,
                }
                .words(),
            ),
        ])
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let loaded = FIXTURE.loaded().map_err(|why| Abort {
            at: "library".to_owned(),
            failure: Failure::named("FixtureNotRead", why),
        })?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let pipeline = made(
            sites,
            "pipeline",
            side.compute_pipeline(library, loaded.entry),
        )?;
        let texture = made(sites, "texture", side.texture_2d_in_role(&spec(), &fill()))?;
        let steps = steps(pipeline, texture);
        let outcome = made(
            sites,
            "pass",
            side.compute_pass(&ComputePass {
                dispatching: Dispatching::Serial,
                steps: &steps,
            }),
        )?;
        sites.push(outcome.node("outcome", &steps));
        if let Some((at, failure)) = outcome.first_refusal() {
            return Err(Abort {
                at: format!("outcome/step/{at}/{}", steps[at].call()),
                failure: failure.clone(),
            });
        }
        let stored = call(
            sites,
            "read-back",
            side.read_texture(texture, SIZE, SIZE[0] * TEXEL),
            |_| Value::Absent,
        )?;
        sites.push(Node::leaf("texels", Observed::bytes(stored, layout())));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The half of `x`, which must be a normal value a half holds exactly.
    fn half(x: f32) -> u16 {
        let bits = x.to_bits();
        let exponent = ((bits >> 23) & 0xff) as u16 - (127 - 15);
        assert_eq!(bits & 0x1fff, 0, "{x} is not exact in a half");
        (exponent << 10) | ((bits >> 13) & 0x3ff) as u16
    }

    /// The texels Metal's recording holds: at a grid position, the fixture's value
    /// `(1 + x + 8 * y) / 64` and three zeros; at a position past the grid, inside a partial
    /// threadgroup's slice, four zeros.
    fn recorded() -> Vec<u8> {
        let mut bytes = Vec::new();
        for y in 0..SIZE[1] {
            for x in 0..SIZE[0] {
                let first = match x < GRID[0] && y < GRID[1] {
                    true => half((1 + x + 8 * y) as f32 / 64.0),
                    false => 0,
                };
                for channel in [first, 0, 0, 0] {
                    bytes.extend(channel.to_le_bytes());
                }
            }
        }
        bytes
    }

    /// Metal's recorded answer: every grid thread's texel is its own value, and every cell past
    /// the grid is zero, neither the sentinel nor any thread's value.
    #[test]
    fn metal_recorded_zero_past_the_grid() {
        let recording =
            crate::recording::read(NAME).unwrap_or_else(|e| panic!("{NAME}: no recording: {e}"));
        let want = recorded();
        let mut answers = 0;
        for metal in &recording.answers {
            for outcome in &metal.outcomes {
                answers += 1;
                let got = outcome
                    .transcript
                    .root
                    .child("texels")
                    .map(|n| &n.observed.value);
                assert!(
                    matches!(got, Some(Value::Bytes(b)) if *b == want),
                    "{NAME}: Metal's bytes are {got:?}"
                );
            }
        }
        assert!(answers > 0, "{NAME}: no Metal answer");
    }

    /// The grid leaves a partial threadgroup in x, one in y and the corner, every slice lies
    /// inside the texture, and the sentinel is none of the answers.
    #[test]
    fn the_grid_holds_each_partial_threadgroup_inside_the_texture() {
        let groups = GRID.map(|n| n.div_ceil(GROUP));
        assert_eq!(groups, [2, 2, 1]);
        assert!(!GRID[0].is_multiple_of(GROUP) && !GRID[1].is_multiple_of(GROUP));
        assert_eq!(SIZE, [groups[0] * GROUP, groups[1] * GROUP]);
        assert_ne!(SENTINEL, 0);
        assert!((0..64u32).all(|k| half((1 + k) as f32 / 64.0) != SENTINEL));
    }
}
