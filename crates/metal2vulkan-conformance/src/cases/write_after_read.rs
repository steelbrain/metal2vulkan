//! A draw that writes colour 0 after a draw that read it at its fragments' own pixels: whether the
//! earlier draw reads what lay there before the later one's colour.
//!
//! | case | the reading draw |
//! |---|---|
//! | `write-after-read-fetch-beside` | reads `[[color(0)]]` and writes it to colour 1 |
//! | `write-after-read-fetch-beside-early` | the same, `[[early_fragment_tests]]` |
//! | `write-after-read-fetch-stored` | reads `[[color(0)]]` and stores it in a buffer, no colour written |
//! | `write-after-read-fetch-stored-early` | the same, `[[early_fragment_tests]]` |
//! | `write-after-read-fetch-masked` | reads `[[color(0)]]` and stores it in a buffer and in colour 1, whose write mask is none |
//! | `write-after-read-texture-beside` | reads colour 0's texture at its own pixel and writes it to colour 1; a barrier over the render targets, after and before the fragment stage, stands between the draws |
//!
//! Each case is 32 passes over a 256x256 `RGBA8Unorm` target loaded from the pass before.
//! In each, the reading draw covers the target, its function reading after a loop of 2,048
//! steps, and a draw of one colour, another in each pass, then covers it too. No draw that reads
//! colour 0 writes it. The functions are the owned fixture `slow_reads`.
//!
//! The site is the count of the pixels of every pass that read the pass before's colour (`before`),
//! the later draw's (`later`), or any other (`other`). Metal orders a pixel's colour reads and
//! writes by draw, so `before` is every pixel in the fetching rows.

use crate::allowance::Allowance;
use crate::case::{call, made, Abort, Case, Failure, Handle, Input, MetalSource, Side};
use crate::degradation::Degradation;
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    TargetSpec,
};
use crate::transcript::{Digest, Node, Observed, Sites, Value};
use metal2vulkan::metal::{BarrierScope, ColorWriteMask, PixelFormat, PrimitiveType, RenderStages};

/// The owned fixture of the reads and the writes.
const FIXTURE: &str = "slow_reads";

/// The fixture's vertex function, over the whole target, and its one colour.
const WHOLE: &str = "slow_whole";
const SOLID: &str = "slow_solid";

/// The format of both colours.
const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;

/// The targets' side.
const SIDE: u32 = 256;

/// Bytes both colours' texels take, one pass's.
const BYTES: usize = SIDE as usize * SIDE as usize * 4;

/// The passes of a case, each one reading draw and one draw of a colour.
const PASSES: u32 = 32;

/// The reading functions' loop length.
const ROUNDS: u32 = 2048;

/// The runs record mode takes each case over.
const RUNS: u32 = 3;

/// Both colours written, and colour 1's write mask none.
const WRITTEN: [Option<ColorState>; 2] = [Some(ColorState::new(FORMAT)); 2];
const MASKED: [Option<ColorState>; 2] = [
    Some(ColorState::new(FORMAT)),
    Some(ColorState::new(FORMAT).masked(ColorWriteMask::NONE)),
];

/// A draw over the whole target.
const DRAW: RenderStep = RenderStep::Draw {
    primitive: PrimitiveType::Triangle,
    first: 0,
    count: 3,
    instances: 1,
};

/// A case: the reading function, whether it stores into the buffer, whether colour 1's write mask
/// is none, and whether it reads colour 0's texture.
pub struct WriteAfterRead {
    case: &'static str,
    reader: &'static str,
    stores: bool,
    masked: bool,
    texture: bool,
}

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    let row = |case, reader, [stores, masked, texture]: [bool; 3]| -> Box<dyn Case> {
        Box::new(WriteAfterRead {
            case,
            reader,
            stores,
            masked,
            texture,
        })
    };
    let (beside, stored) = ([false; 3], [true, false, false]);
    vec![
        row("write-after-read-fetch-beside", "slow_fetch_beside", beside),
        row(
            "write-after-read-fetch-beside-early",
            "slow_fetch_beside_early",
            beside,
        ),
        row("write-after-read-fetch-stored", "slow_fetch_stored", stored),
        row(
            "write-after-read-fetch-stored-early",
            "slow_fetch_stored_early",
            stored,
        ),
        row(
            "write-after-read-fetch-masked",
            "slow_fetch_both",
            [true, true, false],
        ),
        row(
            "write-after-read-texture-beside",
            "slow_read_beside",
            [false, false, true],
        ),
    ]
}

/// The handles a case's work names.
struct Handles {
    reader: Handle,
    writer: Handle,
    target: Handle,
    beside: Handle,
    /// What the reading draw of each pass read, [`BYTES`] a pass.
    seen: Handle,
}

impl Handles {
    /// Placeholders: the work's shape with no side's handles, for the input fingerprint.
    const PLACEHOLDERS: Handles = Handles {
        reader: Handle(0),
        writer: Handle(0),
        target: Handle(0),
        beside: Handle(0),
        seen: Handle(0),
    };
}

/// The colour pass `pass` writes, of two passes in a row never one: pass 0's is what the first
/// reading draw reads.
fn written(pass: u32) -> [u8; 4] {
    [(pass * 37 % 256) as u8, pass as u8, 255, 255]
}

/// [`written`] as a clear's or a function's colour.
fn color(pass: u32) -> [f64; 4] {
    written(pass).map(|byte| f64::from(byte) / 255.0)
}

fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

impl WriteAfterRead {
    fn reading(&self) -> RenderPipelineSpec<'static> {
        let colors = match self.masked {
            true => &MASKED,
            false => &WRITTEN,
        };
        RenderPipelineSpec::new(WHOLE, self.reader, colors)
    }

    fn writing(&self) -> RenderPipelineSpec<'static> {
        RenderPipelineSpec::new(WHOLE, SOLID, &WRITTEN)
    }

    fn target(&self) -> TargetSpec {
        TargetSpec::read(FORMAT, [SIDE; 2])
    }

    fn work(&self, h: &Handles) -> Vec<RenderWork> {
        let mut work = vec![RenderWork::Pass(RenderPass::clearing(vec![
            PassColor::cleared(h.target, color(0)),
            PassColor::cleared(h.beside, [0.0; 4]),
        ]))];
        for pass in 1..=PASSES {
            let offset = u64::from(pass - 1) * BYTES as u64;
            let mut steps = vec![
                RenderStep::Pipeline(h.reader),
                RenderStep::FragmentBytes {
                    bytes: words(&[ROUNDS, 0]),
                    index: 0,
                },
            ];
            if self.stores {
                steps.push(RenderStep::FragmentBytes {
                    bytes: words(&[SIDE]),
                    index: 1,
                });
                steps.push(RenderStep::FragmentBuffer {
                    buffer: h.seen,
                    offset,
                    index: 2,
                });
            }
            if self.texture {
                steps.push(RenderStep::FragmentTexture {
                    texture: h.target,
                    index: 0,
                });
            }
            steps.push(DRAW);
            if self.texture {
                steps.push(RenderStep::BarrierScope {
                    scope: BarrierScope::RENDER_TARGETS,
                    after: RenderStages::FRAGMENT,
                    before: RenderStages::FRAGMENT,
                });
            }
            let solid = color(pass).map(|channel| channel as f32);
            steps.extend([
                RenderStep::Pipeline(h.writer),
                RenderStep::FragmentBytes {
                    bytes: solid.iter().flat_map(|c| c.to_le_bytes()).collect(),
                    index: 0,
                },
                DRAW,
            ]);
            work.push(RenderWork::Pass(
                RenderPass::clearing(vec![
                    PassColor::loaded(h.target),
                    PassColor::loaded(h.beside),
                ])
                .drawing(steps),
            ));
            if !self.stores {
                work.push(RenderWork::ReadTexture {
                    texture: h.beside,
                    into: h.seen,
                    offset,
                    row_pitch: SIDE * 4,
                    size: [SIDE; 2],
                    plane: Plane::Whole,
                    at: ReadAt::BASE,
                });
            }
        }
        work
    }
}

impl Case for WriteAfterRead {
    fn name(&self) -> &'static str {
        self.case
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn record_runs(&self) -> u32 {
        RUNS
    }

    fn allowances(&self) -> Vec<Allowance> {
        // The notice set alone: every texel still compares exactly. A venue without the pixel
        // interlock orders a fetch between draws alone and announces
        // `unordered-fetch-within-draw`, a precision note of what it leaves unordered: overlapping
        // fragments of one draw. Each draw here is one fullscreen triangle, which overlaps itself
        // nowhere. The case that reads through a texture fetches nothing.
        match self.texture {
            true => Vec::new(),
            false => vec![crate::replay::notice_allowance(
                Degradation::UnorderedFetchWithinDraw.code(),
            )],
        }
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let fixture = Fixture::new(FIXTURE);
        let mut shaders = Vec::new();
        for extension in [RUNTIME_TEXT, METAL_TEXT] {
            shaders.push(ShaderRef {
                fixture: format!("{FIXTURE}{extension}"),
                entry: [WHOLE, self.reader, SOLID].join("+"),
                source_sha256: crate::sha256_hex(fixture.text(extension)?.as_bytes()),
            });
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let fixture = Fixture::new(FIXTURE);
        let mut inputs = vec![
            Input {
                name: format!("air:{FIXTURE}"),
                digest: Digest::sha256(fixture.text(RUNTIME_TEXT)?.as_bytes()),
            },
            Input {
                name: format!("air-typed:{FIXTURE}"),
                digest: Digest::sha256(fixture.text(METAL_TEXT)?.as_bytes()),
            },
            Input::bytes("pipeline:reading", &self.reading().words()),
            Input::bytes("pipeline:writing", &self.writing().words()),
            Input::bytes("targets", &self.target().words()),
        ];
        for (at, piece) in self.work(&Handles::PLACEHOLDERS).iter().enumerate() {
            if let RenderWork::Pass(pass) = piece {
                inputs.push(Input::bytes(format!("pass:{at}"), &pass.words()));
            }
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let loaded = Fixture::new(FIXTURE).loaded().map_err(|why| Abort {
            at: format!("library:{FIXTURE}"),
            failure: Failure::named("FixtureNotRead", why),
        })?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let reader = side.render_pipeline(library, &self.reading());
        let reader = made(sites, "pipeline:reading", reader)?;
        let writer = side.render_pipeline(library, &self.writing());
        let writer = made(sites, "pipeline:writing", writer)?;
        let target = made(sites, "target:0", side.target(&self.target()))?;
        let beside = made(sites, "target:1", side.target(&self.target()))?;
        let length = PASSES as usize * BYTES;
        let seen = made(sites, "buffer:seen", side.zeroed_buffer(length))?;
        let work = self.work(&Handles {
            reader,
            writer,
            target,
            beside,
            seen,
        });
        let outcome = call(sites, "render", side.render(&work), |outcome| {
            outcome.status.clone()
        })?;
        if let Some((at, failure)) = (outcome.refused.iter().enumerate())
            .find_map(|(at, refused)| Some((at, refused.as_ref()?)))
        {
            return Err(Abort {
                at: format!("pieces/{at}"),
                failure: failure.clone(),
            });
        }
        let bytes = call(sites, "read", side.read_buffer(seen, 0, length), |_| {
            Value::Absent
        })?;
        let mut counts = [0u64; 3];
        for (pass, texels) in (1..).zip(bytes.as_chunks::<BYTES>().0) {
            for &texel in texels.as_chunks::<4>().0 {
                counts[match texel {
                    _ if texel == written(pass - 1) => 0,
                    _ if texel == written(pass) => 1,
                    _ => 2,
                }] += 1;
            }
        }
        let mut read = Node::branch("read-by-the-earlier-draw", Vec::new());
        for (name, count) in ["before", "later", "other"].into_iter().zip(counts) {
            read = read.with(Node::leaf(name, Observed::value(Value::Uint(count))));
        }
        sites.push(read);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No two passes in a row write one colour, nor 0, what a texel no draw reached holds.
    #[test]
    fn every_pass_writes_a_colour_the_pass_before_did_not() {
        for pass in 1..=PASSES {
            assert_ne!(written(pass), written(pass - 1));
            assert_ne!(written(pass), [0; 4]);
        }
    }
}
