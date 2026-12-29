//! What a draw's stages read and write, a pixel a word: post-tessellation vertex functions'
//! inputs, and fragment functions that write a buffer.
//!
//! A case is a list of rows over one fixture, and a row is one render pass (`Drawn`): a pipeline,
//! the buffers its stages read, one draw into cleared targets, then the texels of each target and
//! the words of the buffer the fragment function writes.
//!
//! - `tessellation-patch-words`: triangle patches of three control points, each on its own tile of
//!   an 8 by 8 target, whose fragment function writes `[[primitive_id]]` behind a post-tessellation
//!   function, the patch, the instance and `[[base_instance]]`, and the attributes: one of a
//!   `Constant` layout, which each control point reads of element 0, one of each control point's
//!   own and one of the patch, in 8- and 16-bit integer formats the `float` attributes convert.
//!   Two rows, the second from a patch start and a base instance.
//! - `tessellation-patch-steps`: the same patches from a base instance, whose own attribute's layout
//!   steps per instance, by two and by three instances. A tile shows the last of its instances.
//! - `tessellation-control-point-steps`: the same patches, whose control points' layout steps per
//!   instance and per patch, which Metal documents for a patch's data alone.
//! - `fragment-buffer-words`: 64 small triangles whose edges cross quads. Float atomics count the
//!   pixels up and down, which the helpers of a quad and the pixels a function discarded do not
//!   take part in; a SIMD-group barrier names device memory, which each pixel wrote its word of.
//! - `drawn-converter-forms`: a vertex function that builds its result in a stack slot and loads it
//!   whole, before flat inputs that state a centre key too, in either order; and a post-tessellation
//!   function whose attributes carry a user key. Compilers of AIR other than Metal's front end
//!   write them.
//!
//! `render-packed-10-bit-pipelines` makes four pipelines and draws nothing: a colour attachment of
//! `R10Unorm_PACKED` and of `RG10Unorm_PACKED`, with blending off and on. A pass into the first
//! hangs Metal's GPU, so no case may render into either.
//!
//! Every value is a small integer, exact in a `float`, and every triangle's edges miss the pixel
//! centres, so each texel and word compares exactly.
//!
//! Nothing here can fault a GPU: one draw a row, of at most 192 vertices or eight patches at factor
//! 1, targets of at most 64 by 64, no loop, and every fetch and store inside its buffer.

use super::tessellation_sweeps::{tessellation_notices, Domain};
use crate::allowance::Allowance;
use crate::case::{call, drawn_or_refused, made, Abort, Case, Input, MetalSource, Side};
use crate::degradation::Degradation;
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::render::{
    Blend, ColorState, PassColor, Plane, ReadAt, RenderPass, RenderPipelineSpec, RenderStep,
    RenderWork, StageFunction, TargetSpec, TessellationState, VertexAttribute, VertexBufferLayout,
    VertexLayout, VertexStride,
};
use crate::replay::notice_allowance;
use crate::transcript::{Aspect, ByteLayout, Element, Gaps, Node, Observed, Sites, Value};
use metal2vulkan::metal::{
    BlendFactor, PixelFormat, PrimitiveType, TessellationFactorStepFunction,
    TessellationPartitionMode, VertexFormat, VertexStepFunction,
};

/// One case: its fixture, its rows, and the notices the runtime announces for them.
#[derive(Clone, Copy)]
pub struct DrawnWords {
    name: &'static str,
    fixture: &'static str,
    rows: fn() -> Vec<Drawn>,
    allowances: fn() -> Vec<Allowance>,
}

/// The cases of this module.
const CASES: [DrawnWords; 5] = [
    DrawnWords {
        name: "tessellation-patch-words",
        fixture: "shader_programs/patch_words",
        rows: patches,
        allowances: tessellation_notices,
    },
    DrawnWords {
        name: "tessellation-patch-steps",
        fixture: "shader_programs/patch_words",
        rows: patch_steps,
        allowances: tessellation_notices,
    },
    DrawnWords {
        name: "tessellation-control-point-steps",
        fixture: "shader_programs/patch_words",
        rows: control_point_steps,
        allowances: tessellation_notices,
    },
    DrawnWords {
        name: "fragment-buffer-words",
        fixture: "shader_programs/fragment_words",
        rows: fragments,
        allowances: fragment_notices,
    },
    DrawnWords {
        name: "drawn-converter-forms",
        fixture: "shader_programs/converter_forms",
        rows: converted,
        allowances: tessellation_notices,
    },
];

/// The notices of a fragment input's plain centre value, which the device's own interpolation gives,
/// and of a quad's words read in a loop on a device without maximal reconvergence.
fn fragment_notices() -> Vec<Allowance> {
    vec![
        notice_allowance(Degradation::DeviceInterpolation.code()),
        notice_allowance(Degradation::DeviceReconvergence.code()),
    ]
}

/// Every case of this module.
pub fn all() -> [DrawnWords; 5] {
    CASES
}

/// Whether pipelines of the packed 10-bit colour formats are made.
pub struct PackedPipelines;

impl PackedPipelines {
    const FIXTURE: Fixture = Fixture {
        name: "shader_programs/converter_forms",
        entry: "cv_stack",
    };
    const FRAGMENT: &'static str = "cv_flat";

    /// Each row's name and its one attachment.
    fn rows() -> [(&'static str, [Option<ColorState>; 1]); 4] {
        let over = Blend::added(BlendFactor::SourceAlpha, BlendFactor::OneMinusSourceAlpha);
        let (r, rg) = (
            ColorState::new(PixelFormat::R10UnormPACKED),
            ColorState::new(PixelFormat::RG10UnormPACKED),
        );
        [
            ("r10", [Some(r)]),
            ("r10-blended", [Some(r.blended(over))]),
            ("rg10", [Some(rg)]),
            ("rg10-blended", [Some(rg.blended(over))]),
        ]
    }

    fn pipeline(colors: &[Option<ColorState>]) -> RenderPipelineSpec<'_> {
        RenderPipelineSpec::of(
            StageFunction::named(Self::FIXTURE.entry),
            Some(StageFunction::named(Self::FRAGMENT)),
            colors,
        )
    }
}

impl Case for PackedPipelines {
    fn name(&self) -> &'static str {
        "render-packed-10-bit-pipelines"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        Self::FIXTURE.shaders(&[Self::FIXTURE.entry, Self::FRAGMENT])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = Self::FIXTURE.inputs()?;
        for (name, colors) in Self::rows() {
            let words = Self::pipeline(&colors).words();
            inputs.push(Input::bytes(format!("row:{name}"), &words));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = Self::FIXTURE.library(side, sites, "library")?;
        for (name, colors) in Self::rows() {
            let made = match side.render_pipeline(library, &Self::pipeline(&colors)) {
                Ok(_) => Value::Bool(true),
                Err(failure) => failure.recorded(),
            };
            sites.push(Node::leaf(name, Observed::value(made)));
        }
        Ok(())
    }
}

/// One render pass, and what is compared after it.
struct Drawn {
    /// The row's site.
    name: &'static str,
    vertex: &'static str,
    fragment: &'static str,
    /// The targets, by their format and the element its texels are compared as, 16 bytes a texel.
    targets: &'static [(PixelFormat, Element)],
    /// The targets' side in texels.
    side: u32,
    patches: Option<Patches>,
    /// The words of the fragment function's buffer 0, zeros before the pass, and what they are
    /// compared as.
    words: Option<(usize, Element)>,
    draw: RenderStep,
}

/// What a post-tessellation vertex function reads.
struct Patches {
    attributes: &'static [VertexAttribute],
    layouts: &'static [VertexBufferLayout],
    /// Each layout's buffer, in the layouts' order.
    buffers: Vec<Vec<u8>>,
    /// The factor records, one a patch from patch 0.
    factors: Vec<u8>,
}

impl Drawn {
    /// The pipeline, with `colors` the row's targets' states.
    fn pipeline<'a>(&self, colors: &'a [Option<ColorState>]) -> RenderPipelineSpec<'a> {
        let mut spec = RenderPipelineSpec::of(
            StageFunction::named(self.vertex),
            Some(StageFunction::named(self.fragment)),
            colors,
        );
        if let Some(patches) = &self.patches {
            spec.vertex_layout = Some(VertexLayout::new(patches.attributes, patches.layouts));
            let mut state =
                TessellationState::new().partitioned(TessellationPartitionMode::Integer);
            state.factor_step = TessellationFactorStepFunction::PerPatch;
            spec.tessellation = Some(state);
        }
        spec
    }

    /// The colour states of the row's targets.
    fn colors(&self) -> Vec<Option<ColorState>> {
        (self.targets.iter())
            .map(|(format, _)| Some(ColorState::new(*format)))
            .collect()
    }

    /// The bytes one target's texels take.
    fn target_bytes(&self) -> usize {
        (self.side * self.side * TEXEL) as usize
    }
}

/// The bytes one texel takes, of every target here.
const TEXEL: u32 = 16;

/// The control points' and the patch's attributes: `float4`s of `UChar4` and `UShort4`, and a
/// `float2` of `Short2`.
const ATTRIBUTES: [VertexAttribute; 3] = [
    VertexAttribute::new(0, VertexFormat::UChar4, 0, 0),
    VertexAttribute::new(1, VertexFormat::Short2, 0, 1),
    VertexAttribute::new(2, VertexFormat::UShort4, 0, 2),
];

/// One element for every control point, one a control point, and one a patch.
const LAYOUTS: [VertexBufferLayout; 3] = [
    layout(0, 4, VertexStepFunction::Constant, 0),
    layout(1, 4, VertexStepFunction::PerPatchControlPoint, 1),
    layout(2, 8, VertexStepFunction::PerPatch, 1),
];

/// [`LAYOUTS`] with the patch's own stepping by `rate` instances.
const fn stepped_by(rate: u32) -> [VertexBufferLayout; 3] {
    let [one, points, _] = LAYOUTS;
    let step = VertexStepFunction::PerInstance;
    [one, points, layout(2, 8, step, rate)]
}

/// [`LAYOUTS`] with the control points' own of step function `step`.
const fn points_by(step: VertexStepFunction) -> [VertexBufferLayout; 3] {
    let [one, _, patch] = LAYOUTS;
    [one, layout(1, 4, step, 1), patch]
}

const fn layout(
    index: u32,
    stride: u32,
    step: VertexStepFunction,
    rate: u32,
) -> VertexBufferLayout {
    VertexBufferLayout {
        index,
        stride: VertexStride::Bytes(stride),
        step,
        rate,
    }
}

/// The patches a buffer holds elements for.
const PATCHES: u32 = 5;

/// A `float4` of `UChar4` a control point, and one of `UShort4` a patch.
const KEYED: [VertexAttribute; 2] = [
    VertexAttribute::new(0, VertexFormat::UChar4, 0, 0),
    VertexAttribute::new(1, VertexFormat::UShort4, 0, 1),
];
const KEYED_LAYOUTS: [VertexBufferLayout; 2] = [
    layout(0, 4, VertexStepFunction::PerPatchControlPoint, 1),
    layout(1, 8, VertexStepFunction::PerPatch, 1),
];

/// One target of `float4` texels.
const FLOATS: [(PixelFormat, Element); 1] = [(PixelFormat::RGBA32Float, Element::F32)];

/// `count` factor records of a triangle patch, every factor 1.
fn factors(count: u32) -> Vec<u8> {
    (0..count)
        .flat_map(|_| Domain::Triangle.factors([1.0; 4], [1.0; 2]))
        .collect()
}

/// A draw of `count` triangle patches from `first`, of `instances` instances from `base_instance`,
/// whose attributes step by `layouts`; the patch's own buffer holds `elements` elements.
fn patch_row(
    name: &'static str,
    layouts: &'static [VertexBufferLayout; 3],
    elements: u32,
    [first, count]: [u32; 2],
    [base_instance, instances]: [u32; 2],
) -> Drawn {
    let shorts = |count: u32, value: fn(u32) -> u32| -> Vec<u8> {
        (0..count)
            .flat_map(|k| (value(k) as u16).to_le_bytes())
            .collect()
    };
    Drawn {
        name,
        vertex: "pw_patch",
        fragment: "pw_fragment",
        targets: &[
            (PixelFormat::RGBA32Uint, Element::U32),
            (PixelFormat::RGBA32Float, Element::F32),
            (PixelFormat::RGBA32Float, Element::F32),
            (PixelFormat::RGBA32Float, Element::F32),
        ],
        side: 8,
        patches: Some(Patches {
            attributes: &ATTRIBUTES,
            layouts,
            buffers: vec![
                // Elements past the first, which no control point of a `Constant` layout reads.
                (0..4 * 3 * PATCHES).map(|k| (200 + 7 * k) as u8).collect(),
                // Every other one negative.
                shorts(2 * 3 * PATCHES, |k| match k % 2 {
                    0 => 1000 + k,
                    _ => 0u32.wrapping_sub(2000 + k),
                }),
                shorts(4 * elements, |k| 65_535 - 11 * k),
            ],
            factors: factors(PATCHES),
        }),
        words: None,
        draw: RenderStep::DrawPatches {
            control_points: 3,
            first,
            count,
            patch_indices: None,
            patch_index_offset: 0,
            instances,
            base_instance,
        },
    }
}

/// What a post-tessellation vertex function and the fragment function behind it read.
fn patches() -> Vec<Drawn> {
    vec![
        patch_row("from-zero", &LAYOUTS, PATCHES, [0, 4], [0, 2]),
        patch_row("from-a-base", &LAYOUTS, PATCHES, [1, 4], [5, 2]),
    ]
}

/// Four instances from the fifth: the last two are on top, a step apart by three instances and of
/// one step by two.
fn patch_steps() -> Vec<Drawn> {
    /// More elements than any instance's index names.
    const ELEMENTS: u32 = 12;
    const BY_TWO: [VertexBufferLayout; 3] = stepped_by(2);
    const BY_THREE: [VertexBufferLayout; 3] = stepped_by(3);
    vec![
        patch_row("by-two", &BY_TWO, ELEMENTS, [0, 4], [5, 4]),
        patch_row("by-three", &BY_THREE, ELEMENTS, [0, 4], [5, 4]),
    ]
}

fn control_point_steps() -> Vec<Drawn> {
    const BY_INSTANCE: [VertexBufferLayout; 3] = points_by(VertexStepFunction::PerInstance);
    const BY_PATCH: [VertexBufferLayout; 3] = points_by(VertexStepFunction::PerPatch);
    vec![
        patch_row("by-instance", &BY_INSTANCE, PATCHES, [0, 4], [5, 2]),
        patch_row("by-patch", &BY_PATCH, PATCHES, [1, 4], [0, 2]),
    ]
}

/// Fragment functions that write their buffer.
fn fragments() -> Vec<Drawn> {
    let row = |name, fragment, words| Drawn {
        name,
        vertex: "fw_cells",
        fragment,
        targets: &FLOATS,
        side: 64,
        patches: None,
        words: Some(words),
        draw: RenderStep::Draw {
            primitive: PrimitiveType::Triangle,
            first: 0,
            count: 3 * 64,
            instances: 1,
        },
    };
    vec![
        row("atomics", "fw_atomics", (2, Element::F32)),
        row("discarded", "fw_discarded", (2, Element::F32)),
        row("barrier", "fw_barrier", (64 * 64, Element::U32)),
    ]
}

/// The forms of a converter's vertex, fragment and post-tessellation functions, each drawn once
/// over its whole target.
fn converted() -> Vec<Drawn> {
    let row = |name, vertex, fragment, patches, draw| Drawn {
        name,
        vertex,
        fragment,
        targets: &FLOATS,
        side: 8,
        patches,
        words: None,
        draw,
    };
    let keyed = Patches {
        attributes: &KEYED,
        layouts: &KEYED_LAYOUTS,
        buffers: vec![
            (0..12_u8).map(|k| 3 + 20 * k).collect(),
            [7_u16, 80, 900, 10_000]
                .iter()
                .flat_map(|word| word.to_le_bytes())
                .collect(),
        ],
        factors: factors(1),
    };
    vec![
        row(
            "stacked",
            "cv_stack",
            "cv_flat",
            None,
            RenderStep::Draw {
                primitive: PrimitiveType::Triangle,
                first: 0,
                count: 3,
                instances: 1,
            },
        ),
        row(
            "keyed",
            "cv_patch",
            "cv_patch_words",
            Some(keyed),
            RenderStep::DrawPatches {
                control_points: 3,
                first: 0,
                count: 1,
                patch_indices: None,
                patch_index_offset: 0,
                instances: 1,
                base_instance: 0,
            },
        ),
    ]
}

impl DrawnWords {
    /// The fixture's functions the rows name, once each.
    fn entries(&self) -> Vec<&'static str> {
        let mut entries = Vec::new();
        for row in (self.rows)() {
            for entry in [row.vertex, row.fragment] {
                if !entries.contains(&entry) {
                    entries.push(entry);
                }
            }
        }
        entries
    }

    /// The fixture, by the first function the rows name.
    fn fixture(&self) -> Fixture {
        Fixture {
            name: self.fixture,
            entry: self.entries()[0],
        }
    }
}

impl Case for DrawnWords {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        (self.allowances)()
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        self.fixture().shaders(&self.entries())
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = self.fixture().inputs()?;
        for row in (self.rows)() {
            let mut words = row.pipeline(&row.colors()).words();
            let draw = RenderPass::clearing(Vec::new()).drawing(vec![row.draw.clone()]);
            words.extend(draw.words());
            words.extend(row.side.to_le_bytes());
            words.extend((row.words.map_or(0, |(count, _)| count) as u64).to_le_bytes());
            inputs.push(Input::bytes(format!("row:{}", row.name), &words));
            if let Some(patches) = &row.patches {
                for (n, bytes) in patches.buffers.iter().enumerate() {
                    inputs.push(Input::bytes(format!("row:{}:buffer:{n}", row.name), bytes));
                }
                let factors = format!("row:{}:factors", row.name);
                inputs.push(Input::bytes(factors, &patches.factors));
            }
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = self.fixture().library(side, sites, "library")?;
        for row in (self.rows)() {
            row.run(side, sites, library)?;
        }
        Ok(())
    }
}

impl Drawn {
    /// Draw the row, and emit its texels and words.
    fn run(
        &self,
        side: &mut dyn Side,
        sites: &mut Sites,
        library: crate::case::Handle,
    ) -> Result<(), Abort> {
        let at = |what: &str| format!("{}/{what}", self.name);
        let colors = self.colors();
        let pipeline = made(
            sites,
            &at("pipeline"),
            side.render_pipeline(library, &self.pipeline(&colors)),
        )?;
        let mut steps = vec![RenderStep::Pipeline(pipeline)];
        if let Some(patches) = &self.patches {
            for (layout, bytes) in patches.layouts.iter().zip(&patches.buffers) {
                let of = at(&format!("buffer/{}", layout.index));
                steps.push(RenderStep::VertexBuffer {
                    buffer: made(sites, &of, side.buffer(bytes))?,
                    offset: 0,
                    index: layout.index,
                });
            }
            let factors = made(sites, &at("factors"), side.buffer(&patches.factors))?;
            steps.push(RenderStep::TessellationFactorBuffer {
                buffer: Some(factors),
                offset: 0,
                instance_stride: 0,
            });
        }
        let words = match self.words {
            Some((count, element)) => {
                let buffer = made(sites, &at("words"), side.zeroed_buffer(4 * count))?;
                steps.push(RenderStep::FragmentBuffer {
                    buffer,
                    offset: 0,
                    index: 0,
                });
                Some((buffer, 4 * count, element))
            }
            None => None,
        };
        steps.push(self.draw.clone());
        let mut targets = Vec::new();
        for (n, (format, _)) in self.targets.iter().enumerate() {
            let spec = TargetSpec::read(*format, [self.side, self.side]);
            targets.push(made(
                sites,
                &at(&format!("target/{n}")),
                side.target(&spec),
            )?);
        }
        let bytes = self.target_bytes();
        let read_back = made(
            sites,
            &at("read-back"),
            side.zeroed_buffer(targets.len() * bytes),
        )?;
        let cleared = (targets.iter())
            .map(|target| PassColor::cleared(*target, [7.0; 4]))
            .collect();
        let mut work = vec![RenderWork::Pass(
            RenderPass::clearing(cleared).drawing(steps),
        )];
        for (n, target) in targets.iter().enumerate() {
            work.push(RenderWork::ReadTexture {
                texture: *target,
                into: read_back,
                offset: (n * bytes) as u64,
                row_pitch: self.side * TEXEL,
                size: [self.side, self.side],
                plane: Plane::Whole,
                at: ReadAt::BASE,
            });
        }
        let outcome = call(sites, &at("render"), side.render(&work), |outcome| {
            outcome.status.clone()
        })?;
        let texels = call(
            sites,
            &at("texels"),
            side.read_buffer(read_back, 0, targets.len() * bytes),
            |_| Value::Absent,
        )?;
        let mut node = Node::branch(self.name, Vec::new());
        for (n, ((_, element), texels)) in (self.targets.iter())
            .zip(texels.chunks_exact(bytes))
            .enumerate()
        {
            let layout = ByteLayout::image(
                Aspect::Color,
                [self.side, self.side],
                *element,
                self.side * 4,
                self.side * TEXEL,
                Gaps::Compared,
            );
            node = node.with(Node::leaf(
                format!("target/{n}"),
                Observed::bytes(texels.to_vec(), layout),
            ));
        }
        if let Some((buffer, length, element)) = words {
            let left = call(
                sites,
                &at("words-read"),
                side.read_buffer(buffer, 0, length),
                |_| Value::Absent,
            )?;
            let layout = ByteLayout::buffer(0, length as u64, element);
            node = node.with(Node::leaf("words", Observed::bytes(left, layout)));
        }
        let refused = (0..work.len()).find_map(|piece| outcome.refusal(piece));
        sites.push(drawn_or_refused(node, refused));
        Ok(())
    }
}
