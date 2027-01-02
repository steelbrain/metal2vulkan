//! What a `Counting` visibility result counts where the fragment function writes several colours,
//! none that the pass keeps, a depth or a buffer: the samples that pass, once each.
//!
//! One case over the owned fixture `color_groups`, whose vertex function covers the target with one
//! triangle. Each row is a pass of its own over an 8 by 8 target, and its site is the count of one
//! draw, then of two draws under one mode. The rows are the colours the function writes (two, five
//! and seven), the colours the pipeline names and the pass attaches (all of them, the first alone),
//! colour write masks that keep every colour but the first, four samples, a depth attachment tested
//! and written, a depth and a sample mask the function writes, and a write to a buffer beside the
//! colours. The colours themselves are
//! [`crate::cases::pass_unattached_between`]'s and other cases' to compare.
//!
//! Vulkan does not hold a device to one count ("Occlusion Queries"), and
//! `metal2vulkan-degrade-device-occlusion-count` (`docs/PRECISION-NOTES.md`) says what may differ:
//! one device counts a sample once for each colour the function writes, and the ledger holds its
//! counts.
//!
//! Nothing here can fault a GPU: two draws of one triangle a pass, no loop.

use crate::allowance::Allowance;
use crate::case::{call, drawn_or_refused, made, Abort, Case, Handle, Input, MetalSource, Side};
use crate::degradation::Degradation;
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, PassColor, PassDepth, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    TargetSpec,
};
use crate::replay::notice_allowance;
use crate::transcript::{Node, Observed, Sites, Value};
use crate::values::VisibilityResultMode;
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{ColorWriteMask, CompareFunction, PixelFormat};

/// The case's name.
const NAME: &str = "visibility-counting-targets";

/// The fixture every function comes from.
const FIXTURE: Fixture = Fixture {
    name: "color_groups",
    entry: "cg_cover",
};

/// The targets' side in pixels.
const SIDE: u32 = 8;

const COLOR: PixelFormat = PixelFormat::RGBA8Unorm;
const DEPTH: PixelFormat = PixelFormat::Depth32Float;

/// The draws under each of a row's two modes.
const DRAWS: [usize; 2] = [1, 2];

/// Bytes of the visibility buffer a row takes.
const ROW_BYTES: usize = 8 * DRAWS.len();

/// One pass.
struct Row {
    name: &'static str,
    fragment: &'static str,
    /// The colours the pipeline names and the pass attaches, by index.
    colors: &'static [usize],
    /// Whether every colour past the first keeps what it holds, by its write mask.
    masked: bool,
    samples: u32,
    /// Whether the pass has a depth attachment, tested `LessEqual` and written.
    depth: bool,
}

impl Row {
    /// `fragment` over the attached `colors`, one sample a pixel, no depth.
    const fn new(name: &'static str, fragment: &'static str, colors: &'static [usize]) -> Self {
        Self {
            name,
            fragment,
            colors,
            masked: false,
            samples: 1,
            depth: false,
        }
    }

    /// The pipeline's colours, by index.
    fn color_states(&self) -> Vec<Option<ColorState>> {
        let count = self.colors.last().map_or(0, |last| last + 1);
        (0..count)
            .map(|index| {
                let state = ColorState::new(COLOR);
                self.colors.contains(&index).then(|| {
                    if self.masked && index > 0 {
                        state.masked(ColorWriteMask::NONE)
                    } else {
                        state
                    }
                })
            })
            .collect()
    }

    fn pipeline<'a>(&self, colors: &'a [Option<ColorState>]) -> RenderPipelineSpec<'a> {
        RenderPipelineSpec::new(FIXTURE.entry, self.fragment, colors)
            .multisampled(self.samples)
            .depth_stencil(self.depth.then_some(DEPTH), None)
    }

    fn target(&self, format: PixelFormat) -> TargetSpec {
        let spec = TargetSpec::plain(format, [SIDE; 2]);
        if self.samples == 1 {
            spec
        } else {
            spec.multisampled(self.samples)
        }
    }

    /// The words the case's fingerprint covers.
    fn words(&self) -> Vec<u8> {
        let mut bytes = self.name.as_bytes().to_vec();
        bytes.extend(self.pipeline(&self.color_states()).words());
        bytes.extend(self.target(COLOR).words());
        if self.depth {
            bytes.extend(self.target(DEPTH).words());
        }
        bytes
    }
}

/// The rows of the case.
fn rows() -> Vec<Row> {
    const FIVE: &[usize] = &[0, 1, 2, 3, 4];
    vec![
        Row::new("two", "cg_sparse", &[0, 5]),
        Row::new("five", "cg_five", FIVE),
        Row::new("seven", "cg_seven", &[0, 1, 2, 3, 4, 5, 6]),
        Row::new("five/first-attached", "cg_five", &[0]),
        Row {
            masked: true,
            ..Row::new("five/first-written", "cg_five", FIVE)
        },
        Row {
            samples: 4,
            ..Row::new("five/four-samples", "cg_five", FIVE)
        },
        Row {
            depth: true,
            ..Row::new("five/depth-tested", "cg_five", FIVE)
        },
        Row {
            depth: true,
            ..Row::new("five/depth-and-mask-written", "cg_depth", FIVE)
        },
        Row::new("five/buffer-written", "cg_counts", FIVE),
    ]
}

/// The state of a row's draws: the depth tested `LessEqual` and written.
fn depth_state() -> DepthStencilDescriptor {
    let mut state = DepthStencilDescriptor::default();
    state.depth_compare_function = CompareFunction::LessEqual;
    state.depth_write_enabled = true;
    state
}

/// The case.
pub struct VisibilityTargets;

/// The family.
pub fn all() -> Vec<VisibilityTargets> {
    vec![VisibilityTargets]
}

impl VisibilityTargets {
    /// The pass of `row`, whose counts are row `at` of `counts`.
    fn pass(
        side: &mut dyn Side,
        sites: &mut Sites,
        row: &Row,
        at: usize,
        held: &Held,
    ) -> Result<RenderPass, Abort> {
        let site = |what: &str| format!("{}/{what}", row.name);
        let states = row.color_states();
        let pipeline = made(
            sites,
            &site("pipeline"),
            side.render_pipeline(held.library, &row.pipeline(&states)),
        )?;
        let mut colors = Vec::with_capacity(states.len());
        for (index, state) in states.iter().enumerate() {
            colors.push(if state.is_some() {
                let target = side.target(&row.target(COLOR));
                PassColor::cleared(
                    made(sites, &site(&format!("target/{index}")), target)?,
                    [0.0; 4],
                )
            } else {
                PassColor::none()
            });
        }
        let mut steps = vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::fragment_buffer(held.written, 0),
        ];
        let mut pass = RenderPass::clearing(colors).counting_into(held.counts);
        if row.depth {
            let target = made(
                sites,
                &site("target/depth"),
                side.target(&row.target(DEPTH)),
            )?;
            pass = pass.with_depth(PassDepth::cleared(target, 1.0));
            steps.push(RenderStep::DepthStencilState(held.state));
        }
        for (mode, draws) in DRAWS.into_iter().enumerate() {
            steps.push(RenderStep::VisibilityResultMode {
                mode: VisibilityResultMode::Counting,
                offset: (at * ROW_BYTES + 8 * mode) as u64,
            });
            steps.extend((0..draws).map(|_| RenderStep::triangle()));
        }
        Ok(pass.drawing(steps))
    }
}

/// What every row draws with.
struct Held {
    library: Handle,
    state: Handle,
    counts: Handle,
    /// The word `cg_counts` counts its invocations in, which no site compares: how often a
    /// fragment function runs is the device's.
    written: Handle,
}

impl Case for VisibilityTargets {
    fn name(&self) -> &'static str {
        NAME
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    /// The varying every colour takes is the device's own interpolation; no site compares a colour.
    fn allowances(&self) -> Vec<Allowance> {
        vec![notice_allowance(Degradation::DeviceInterpolation.code())]
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        FIXTURE.shaders(&[
            "cg_cover",
            "cg_sparse",
            "cg_five",
            "cg_seven",
            "cg_depth",
            "cg_counts",
        ])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = FIXTURE.inputs()?;
        let rows: Vec<u8> = rows().iter().flat_map(Row::words).collect();
        let draws = DRAWS.map(|draws| draws as u8);
        inputs.extend([Input::bytes("rows", &rows), Input::bytes("draws", &draws)]);
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let rows = rows();
        let length = rows.len() * ROW_BYTES;
        let held = Held {
            library: FIXTURE.library(side, sites, "library")?,
            state: made(
                sites,
                "depth-state",
                side.depth_stencil_state(&depth_state()),
            )?,
            counts: made(sites, "buffer/counts", side.zeroed_buffer(length))?,
            written: made(sites, "buffer/written", side.zeroed_buffer(4))?,
        };
        let mut work = Vec::with_capacity(rows.len());
        for (at, row) in rows.iter().enumerate() {
            work.push(RenderWork::Pass(Self::pass(side, sites, row, at, &held)?));
        }
        let outcome = call(sites, "render", side.render(&work), |outcome| {
            outcome.status.clone()
        })?;
        let counted = call(
            sites,
            "counted",
            side.read_buffer(held.counts, 0, length),
            |_| Value::Absent,
        )?;
        for (at, (row, counts)) in rows.iter().zip(counted.chunks(ROW_BYTES)).enumerate() {
            let mut node = Node::branch(row.name, Vec::new());
            for (draws, count) in DRAWS.into_iter().zip(counts.as_chunks::<8>().0) {
                node = node.with(Node::leaf(
                    format!("draws-{draws}"),
                    Observed::value(Value::Uint(u64::from_le_bytes(*count))),
                ));
            }
            sites.push(drawn_or_refused(node, outcome.refusal(at)));
        }
        Ok(())
    }
}
