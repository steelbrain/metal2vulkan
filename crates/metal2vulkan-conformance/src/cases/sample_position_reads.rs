//! Where a pass's samples lie as its fragment function asks: `get_sample_position()`.
//!
//! One case a sample count, 1, 2 and 4. One render pipeline state draws in passes of one command
//! buffer that differ in their positions alone: none set, where the count takes custom ones two sets
//! off Metal's grid, and none set again. The owned fixture `sample_position_reads` covers a target of
//! one pixel, and its fragment function writes each sample's position, asked by an index the draw
//! gives, and sample 1's, asked by a constant, into the pass's own buffer. Each pass's floats are a
//! site, compared by their bits.
//!
//! Every descriptor is one Metal documents as valid: as many positions as samples, each coordinate
//! in `[0, 1)`, and no position in a pass of one sample. No index past the samples is asked (the
//! constant 1 in a pass of one sample answers undefined memory on Metal, so that site stops at sample
//! 0). The M3 Max renders no 8 samples, so no row asks for them.

use crate::allowance::Allowance;
use crate::case::{made, Abort, Case, Failure, Input, MetalSource, Side};
use crate::degradation::Degradation;
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork, TargetSpec,
};
use crate::transcript::{ByteLayout, Digest, Element, Observed, Sites, Value};
use crate::values::SamplePosition;
use metal2vulkan::metal::PixelFormat;

const FIXTURE: &str = "sample_position_reads";
const VERTEX: &str = "sample_position_vertex";
const FRAGMENT: &str = "sample_position_reads";
const COLOR: PixelFormat = PixelFormat::RGBA8Unorm;
/// The bytes the fragment function writes: nine positions of two floats.
const WRITTEN: usize = 72;
/// The byte each buffer holds before its pass.
const UNWRITTEN: u8 = 0xee;

/// A position at `(x, y)`.
const fn at(x: f32, y: f32) -> SamplePosition {
    SamplePosition { x, y }
}

/// A row: its pass's samples and each pass's positions, none for the default ones.
struct Shape {
    name: &'static str,
    samples: u32,
    passes: &'static [&'static [SamplePosition]],
}

const SHAPES: &[Shape] = &[
    Shape {
        name: "sample-position-reads-1x",
        samples: 1,
        passes: &[&[]],
    },
    Shape {
        name: "sample-position-reads-2x",
        samples: 2,
        passes: &[
            &[],
            &[at(0.53, 0.97), at(0.55, 0.99)],
            &[at(0.99, 0.97), at(0.01, 0.53125)],
            &[],
        ],
    },
    Shape {
        name: "sample-position-reads-4x",
        samples: 4,
        passes: &[
            &[],
            &[
                at(0.53, 0.97),
                at(0.55, 0.99),
                at(0.53125, 0.01),
                at(0.97, 0.03125),
            ],
            &[
                at(0.99, 0.97),
                at(0.01, 0.53125),
                at(0.03125, 0.55),
                at(0.3, 0.53),
            ],
            &[],
        ],
    },
];

impl Shape {
    /// The bytes of a pass's buffer Metal defines: every position written, or in a pass of one
    /// sample its own alone.
    fn read(&self) -> usize {
        match self.samples {
            1 => 8,
            _ => WRITTEN,
        }
    }
}

/// The one colour state of the pipeline.
fn colors() -> [Option<ColorState>; 1] {
    [Some(ColorState::new(COLOR))]
}

fn pipeline_spec<'a>(shape: &Shape, colors: &'a [Option<ColorState>]) -> RenderPipelineSpec<'a> {
    RenderPipelineSpec::new(VERTEX, FRAGMENT, colors).multisampled(shape.samples)
}

fn target_spec(shape: &Shape) -> TargetSpec {
    let spec = TargetSpec::plain(COLOR, [1, 1]);
    match shape.samples {
        1 => spec,
        samples => spec.multisampled(samples),
    }
}

/// The handles a pass names.
#[derive(Clone, Copy)]
struct Handles {
    target: crate::case::Handle,
    pipeline: crate::case::Handle,
    count: crate::case::Handle,
    written: crate::case::Handle,
}

/// The pass that draws at `positions` and writes them into `handles.written`.
fn pass(positions: &[SamplePosition], handles: Handles) -> RenderPass {
    RenderPass::clearing(vec![PassColor::cleared(handles.target, [0.0; 4])])
        .drawing(vec![
            RenderStep::Pipeline(handles.pipeline),
            RenderStep::fragment_buffer(handles.written, 0),
            RenderStep::fragment_buffer(handles.count, 1),
            RenderStep::triangle(),
        ])
        .at(positions.to_vec())
}

/// One row of the family.
pub struct Reads {
    shape: &'static Shape,
}

impl Case for Reads {
    fn name(&self) -> &'static str {
        self.shape.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // A fragment function that writes memory in a multisampled pass runs as often as the device
        // runs it. Each run writes the same positions, so every site is compared exactly.
        match self.shape.samples {
            1 => Vec::new(),
            _ => vec![crate::replay::notice_allowance(
                Degradation::DeviceFragmentRuns.code(),
            )],
        }
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let fixture = Fixture::new(FIXTURE);
        [RUNTIME_TEXT, METAL_TEXT]
            .into_iter()
            .map(|extension| {
                Ok(ShaderRef {
                    fixture: format!("{FIXTURE}{extension}"),
                    entry: format!("{VERTEX}+{FRAGMENT}"),
                    source_sha256: crate::sha256_hex(fixture.text(extension)?.as_bytes()),
                })
            })
            .collect()
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let fixture = Fixture::new(FIXTURE);
        let states = colors();
        let zero = crate::case::Handle(0);
        let handles = Handles {
            target: zero,
            pipeline: zero,
            count: zero,
            written: zero,
        };
        let mut inputs = vec![
            Input {
                name: "air".to_owned(),
                digest: Digest::sha256(fixture.text(RUNTIME_TEXT)?.as_bytes()),
            },
            Input {
                name: "air-typed".to_owned(),
                digest: Digest::sha256(fixture.text(METAL_TEXT)?.as_bytes()),
            },
            Input::bytes(
                "render-pipeline",
                &pipeline_spec(self.shape, &states).words(),
            ),
            Input::bytes("target", &target_spec(self.shape).words()),
            Input::bytes("count", &self.shape.samples.to_le_bytes()),
        ];
        for (n, positions) in self.shape.passes.iter().enumerate() {
            inputs.push(Input::bytes(
                format!("pass-{n}"),
                &pass(positions, handles).words(),
            ));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let shape = self.shape;
        let loaded = Fixture::new(FIXTURE).loaded().map_err(|why| Abort {
            at: "library".to_owned(),
            failure: Failure::named("FixtureNotRead", why),
        })?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let states = colors();
        let pipeline = made(
            sites,
            "render-pipeline",
            side.render_pipeline(library, &pipeline_spec(shape, &states)),
        )?;
        let target = made(sites, "target", side.target(&target_spec(shape)))?;
        let count = made(sites, "count", side.buffer(&shape.samples.to_le_bytes()))?;
        let mut work = Vec::with_capacity(shape.passes.len());
        let mut buffers = Vec::with_capacity(shape.passes.len());
        for (n, positions) in shape.passes.iter().enumerate() {
            let written = made(
                sites,
                &format!("written-{n}"),
                side.buffer(&[UNWRITTEN; WRITTEN]),
            )?;
            buffers.push(written);
            let handles = Handles {
                target,
                pipeline,
                count,
                written,
            };
            work.push(RenderWork::Pass(pass(positions, handles)));
        }
        let outcome = side.render(&work).map_err(|failure| Abort {
            at: "render".to_owned(),
            failure,
        })?;
        if let Some((n, failure)) = (outcome.refused.iter().enumerate())
            .find_map(|(n, refused)| refused.as_ref().map(|failure| (n, failure)))
        {
            return Err(Abort {
                at: format!("pass-{n}"),
                failure: failure.clone(),
            });
        }
        sites.leaf("status", Observed::value(Value::ok(outcome.status.clone())));
        for (n, buffer) in buffers.into_iter().enumerate() {
            let site = format!("positions-{n}");
            let bytes = side
                .read_buffer(buffer, 0, shape.read())
                .map_err(|failure| Abort {
                    at: site.clone(),
                    failure,
                })?;
            let layout = ByteLayout::buffer(0, shape.read() as u64, Element::F32);
            sites.leaf(site, Observed::bytes(bytes, layout));
        }
        Ok(())
    }
}

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    (SHAPES.iter())
        .map(|shape| Box::new(Reads { shape }) as Box<dyn Case>)
        .collect()
}
