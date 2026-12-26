//! What a kernel reads of each sample of a multisampled texture and of a layer of a multisampled
//! array, of every type of texel, at 32-bit and at 16-bit coordinates.
//!
//! Each row is one format. A full-screen triangle that runs at sample rate gives every sample of
//! the plain texture and of each layer of the array a value that names its pixel, its sample and
//! its layer, and a kernel stores what it reads of them.
//!
//! Nothing here can fault a GPU: one triangle a pass over 4 by 4 targets, and every read inside its
//! texture.

use crate::allowance::Allowance;
use crate::case::{made, Abort, Case, Handle, Input, MetalSource, Side};
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::render::{
    AttachmentPlace, ColorState, Dispatch, PassColor, PassDepth, RenderPass, RenderPipelineSpec,
    RenderStep, RenderWork, StageFunction, TargetShape, TargetSpec,
};
use crate::transcript::{ByteLayout, Element, Node, Observed, Sites};
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{CompareFunction, PixelFormat};

use super::extended_range_targets::{fixture_inputs, program};

const FIXTURE: &str = "forms/multisample_reads";
const VERTEX: &str = "msr_whole";
const SIDE: u32 = 4;
const SAMPLES: u32 = 4;
const LAYERS: u32 = 2;
/// The bytes a kernel stores: four `int4` a sample of the plain texture.
const BYTES: usize = (SIDE * SIDE * SAMPLES * 4 * 16) as usize;

/// One format: its row, the fragment function that draws it and the kernel that reads it.
struct Row {
    name: &'static str,
    format: PixelFormat,
    fragment: &'static str,
    kernel: &'static str,
}

const ROWS: [Row; 7] = [
    row(
        "half",
        PixelFormat::RGBA16Float,
        "msr_float",
        "msr_reads_half",
    ),
    row(
        "float",
        PixelFormat::RGBA32Float,
        "msr_float",
        "msr_reads_float",
    ),
    row(
        "short",
        PixelFormat::RGBA16Sint,
        "msr_int",
        "msr_reads_short",
    ),
    row(
        "ushort",
        PixelFormat::RGBA16Uint,
        "msr_uint",
        "msr_reads_ushort",
    ),
    row("int", PixelFormat::RGBA32Sint, "msr_int", "msr_reads_int"),
    row(
        "uint",
        PixelFormat::RGBA32Uint,
        "msr_uint",
        "msr_reads_uint",
    ),
    row(
        "depth",
        PixelFormat::Depth32Float,
        "msr_depth",
        "msr_reads_depth",
    ),
];

const fn row(
    name: &'static str,
    format: PixelFormat,
    fragment: &'static str,
    kernel: &'static str,
) -> Row {
    Row {
        name,
        format,
        fragment,
        kernel,
    }
}

impl Row {
    fn is_depth(&self) -> bool {
        self.format == PixelFormat::Depth32Float
    }

    /// The plain texture, and the array.
    fn targets(&self) -> [TargetSpec; 2] {
        let plain = TargetSpec::read(self.format, [SIDE; 2]).multisampled(SAMPLES);
        [plain, plain.shaped(TargetShape::multisample_array(LAYERS))]
    }

    fn pipeline<'a>(&self, color: &'a [Option<ColorState>]) -> RenderPipelineSpec<'a> {
        let fragment = Some(StageFunction::named(self.fragment));
        let spec = RenderPipelineSpec::of(StageFunction::named(VERTEX), fragment, color)
            .multisampled(SAMPLES);
        match self.is_depth() {
            true => spec.depth_stencil(Some(self.format), None),
            false => spec,
        }
    }

    /// The pass that draws layer `layer` of `target`.
    fn pass(&self, target: Handle, layer: u32, pipeline: Handle, state: Handle) -> RenderPass {
        let place = AttachmentPlace {
            slice: layer,
            ..AttachmentPlace::BASE
        };
        let mut steps = vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::FragmentBytes {
                bytes: layer.to_le_bytes().to_vec(),
                index: 0,
            },
            RenderStep::triangle(),
        ];
        if self.is_depth() {
            steps.insert(1, RenderStep::DepthStencilState(state));
        }
        match self.is_depth() {
            true => RenderPass::clearing(Vec::new())
                .with_depth(PassDepth::cleared(target, 1.0).placed(place)),
            false => RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4]).placed(place)]),
        }
        .drawing(steps)
    }
}

/// Writes every depth it is given.
fn state() -> DepthStencilDescriptor {
    let mut state = DepthStencilDescriptor::default();
    state.depth_compare_function = CompareFunction::Always;
    state.depth_write_enabled = true;
    state
}

/// The case.
#[derive(Clone, Copy)]
pub struct MultisampleReads;

/// Every case of this module.
pub fn all() -> Vec<MultisampleReads> {
    vec![MultisampleReads]
}

impl Case for MultisampleReads {
    fn name(&self) -> &'static str {
        "multisample-reads-of-every-type"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        Vec::new()
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut entries = vec![VERTEX, "msr_float", "msr_int", "msr_uint", "msr_depth"];
        entries.extend(ROWS.iter().map(|row| row.kernel));
        Fixture::new(FIXTURE).shaders(&entries)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = fixture_inputs("reads", FIXTURE)?;
        for row in &ROWS {
            let color = [Some(ColorState::new(row.format))];
            let color = if row.is_depth() { &[][..] } else { &color[..] };
            let mut words = row.pipeline(color).words();
            for target in row.targets() {
                words.extend(target.words());
            }
            for layer in 0..LAYERS {
                words.extend(row.pass(Handle(0), layer, Handle(0), Handle(0)).words());
            }
            inputs.push(Input::bytes(row.name, &words));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = Fixture::new(FIXTURE).library(side, sites, "library")?;
        let state = made(sites, "state", side.depth_stencil_state(&state()))?;
        for row in &ROWS {
            let name = row.name;
            let color = [Some(ColorState::new(row.format))];
            let color = if row.is_depth() { &[][..] } else { &color[..] };
            let pipeline = side.render_pipeline(library, &row.pipeline(color));
            let pipeline = made(sites, &format!("{name}/pipeline"), pipeline)?;
            let kernel = side.compute_pipeline(library, row.kernel);
            let kernel = made(sites, &format!("{name}/kernel"), kernel)?;
            let mut textures = Vec::new();
            for (spec, at) in row.targets().iter().zip(["plain", "array"]) {
                textures.push(made(sites, &format!("{name}/{at}"), side.target(spec))?);
            }
            let into = side.zeroed_buffer(BYTES);
            let into = made(sites, &format!("{name}/buffer"), into)?;
            let mut work = vec![RenderWork::Pass(row.pass(textures[0], 0, pipeline, state))];
            for layer in 0..LAYERS {
                let pass = row.pass(textures[1], layer, pipeline, state);
                work.push(RenderWork::Pass(pass));
            }
            work.push(RenderWork::Dispatch(Dispatch {
                pipeline: kernel,
                buffers: vec![(into, 0)],
                textures,
                grid: [SIDE, SIDE, SAMPLES],
                threads: [SIDE, SIDE, 1],
            }));
            let outcome = made(sites, &format!("{name}/render"), side.render(&work))?;
            program(sites, &format!("{name}/program"), &outcome, &work);
            let bytes = side.read_buffer(into, 0, BYTES);
            let bytes = made(sites, &format!("{name}/read-back"), bytes)?;
            let layout = ByteLayout::buffer(0, BYTES as u64, Element::I32);
            let held = Observed::bytes(bytes, layout);
            sites.push(Node::leaf(format!("{name}/samples"), held));
        }
        Ok(())
    }
}
