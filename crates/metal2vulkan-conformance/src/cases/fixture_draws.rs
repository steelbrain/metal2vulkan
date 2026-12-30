//! Draws of the committed fixtures' vertex and fragment functions that only Rust tests ran, over
//! inputs written here.
//!
//! `fixture-draws.jsonl` holds the rows, one JSON object a line, values written as
//! [`super::fixture_programs`] writes them. A row is one render pass and what it leaves:
//!
//! * `size` is the targets', and `raster_sample_count` their samples (1 where it is not stated);
//! * `render_targets` states each colour target: its `index`, its `format`, and either `clear`, four
//!   channels, or its first texels as values. A target of several samples clears, and is resolved,
//!   or where it says `"samples": true` each of its samples is read. `"answer": false` keeps it out
//!   of the comparison, and `"interpolated"` states how far a channel may lie from Metal's, in the
//!   format's own numbers, where the device's interpolation decides its last bits
//!   ([`Degradation::DeviceInterpolation`], which the run must have announced);
//! * `depth` and `stencil` state the depth and the stencil target, each by its format and `clear`, or
//!   its first texels. One format of both is one texture, which `depth` states, with the stencil's
//!   clear as `clear_stencil`;
//! * `draws` are drawn in order. A draw names its `vertex` and `fragment` function by entry point, or
//!   as an object: `entry`, `fixture` where it is another's, `function_constants`, and the resources
//!   an authored case of a stage states, by the same names. A draw without one takes the draw
//!   before's. `"rasterize": false` draws with no fragment function and no rasterization;
//! * a buffer with a `name` is one object wherever a later buffer says `"same"` of that name, and
//!   `answer` compares it as a kernel's;
//! * `targets` states the pipeline's `blend` of each colour target (six words: the source and
//!   destination factor and the operation of the colour, then the alpha's) and its `write` mask;
//! * `layers` makes each target an array of so many slices, each of them read, and the pass renders
//!   them all; `rate_map` states the pass's rasterization rate map: its `screen` size and its
//!   `layers`, each the rates along the two axes; a draw's `amplification` states, for each
//!   amplification, the viewport and the slice its view mapping adds;
//! * a draw of a `tile` function dispatches `threads_per_tile` over the pass's `tiles`, which state
//!   the tiles' `size`, `imageblock_sample_length` and `threadgroup_memory_length`; a draw's
//!   `threadgroup_memory` places its functions' arguments there;
//! * a tile function's `visible` names the `functions` of another `fixture` its state links, and the
//!   `binding` of the table that holds an entry of each; a buffer of `argument_buffer_buffers` takes a
//!   `name` and an `answer` as a bound one does;
//! * `state` is the depth and stencil state, by the authored cases' names, with `cull`.
//!
//! * a target of several samples may state its first value of each, `depth` and `stencil` one value
//!   of all; `viewport` is the pass's own where it is not the targets' size, and `patches` draws
//!   patches in place of vertices.
//!
//! What a pass leaves in its targets and buffers is compared exactly, an `interpolated` target
//! apart.

use super::fixture_programs::written_out;
use super::programs::{
    answer, samples, stated, Bench, Bound, BoundMember, Bytes, Constant, Output, Placed, Resources,
    Row, Sampler, Texture,
};
use crate::allowance::{Allowance, Justification, Loosening};
use crate::authored_names as names;
use crate::case::{
    Abort, Answer, Case, Failure, Handle, Input, MetalSource, RateMapLayer, RateMapRequest, Side,
    TilePipelineSpec,
};
use crate::compute_pass::PassResource;
use crate::degradation::Degradation;
use crate::fixture::Fixture;
use crate::function_facts::ConstantValue;
use crate::recording::ShaderRef;
use crate::render::{
    Blend, ColorState, Dispatch, LodClamp, PassColor, PassDepth, PassStencil, Plane, ReadAt,
    RenderPass, RenderPipelineSpec, RenderStep, RenderWork, StageFunction, StepResource,
    TargetShape, TargetSpec, TessellationState, Tiles, VertexAttribute, VertexBufferLayout,
    VertexLayout, VertexStride, ViewportRect,
};
use crate::replay::notice_allowance;
use crate::texture_views::{ParentShape, ViewCall, ViewRequest};
use crate::transcript::{ByteLayout, Element, Gaps, Node, Observed, Sites};
use crate::values::{LoadAction, StoreAction};
use metal2vulkan::metal::format::byte_format;
use metal2vulkan::metal::state::{DepthStencilDescriptor, StencilDescriptor};
use metal2vulkan::metal::{
    ColorWriteMask, IndexType, PixelFormat, PrimitiveTopologyClass, PrimitiveType, ResourceUsage,
    TessellationFactorStepFunction, TextureType, VertexStepFunction,
};
use serde::Deserialize;
use serde_json::{Map, Value};
use std::borrow::Cow;
use std::collections::BTreeMap;

/// The rows.
const LIST: &str = include_str!("../../fixture-draws.jsonl");

/// The notices a case's pipelines or textures announce beside the device's own arithmetic
/// ([`crate::replay::NATIVE_NOTES`]), by the cases that provoke them. None loosens an answer; a
/// target's `interpolated` does.
const NOTICES: &[(Degradation, &[&str])] = &[
    (
        Degradation::ArgumentPixelSamplerScaling,
        &[
            "drawn-abt-descriptor-sets",
            "drawn-air-2-4-front-end",
            "drawn-held-members-macos11",
            "drawn-held-members-macos26",
            "drawn-pdc-compare-clamp",
            "drawn-resident-draws",
            "drawn-sas-slot-argument-sampler",
        ],
    ),
    (
        Degradation::ClippedCoverageSplit,
        &[
            "drawn-coverage-loop",
            "drawn-coverage-outputs",
            "drawn-lost-writes",
            "drawn-pdc-post-depth-coverage",
        ],
    ),
    (
        Degradation::CubeGradientFootprint,
        &["drawn-rtl-cube-grad-fragment"],
    ),
    (
        Degradation::DeviceFragmentRuns,
        &[
            "drawn-coverage-loop",
            "drawn-coverage-outputs",
            "drawn-fragment-rog",
            "drawn-lost-writes",
        ],
    ),
    (
        Degradation::DeviceInterpolation,
        &[
            "drawn-abt-descriptor-sets",
            "drawn-air-1-11-front-end",
            "drawn-air-1-8-front-end",
            "drawn-air-2-1-front-end",
            "drawn-air-2-2-texture-status",
            "drawn-air-2-4-front-end",
            "drawn-alv-levels",
            "drawn-bary-weights",
            "drawn-color-groups-fetch",
            "drawn-debug-locals",
            "drawn-debug-locals-g",
            "drawn-dfk-dead-group",
            "drawn-dfk-dead-rog",
            "drawn-dic-post-process",
            "drawn-dsx-int-attributes",
            "drawn-fca-vertex-unread-attribute",
            "drawn-fold-config-direct",
            "drawn-fold-config-struct",
            "drawn-fold-loop-extract",
            "drawn-fold-loop-extract-baked",
            "drawn-fragment-discard",
            "drawn-fragment-discard-msl22",
            "drawn-fragment-rog",
            "drawn-fragment-rog-msl22",
            "drawn-gated-draws-macos12",
            "drawn-gated-draws-macos26",
            "drawn-held-members-macos11",
            "drawn-held-members-macos26",
            "drawn-hnq-half-layer-composite",
            "drawn-hpr-reads",
            "drawn-icb-linked-arguments",
            "drawn-interpolants-chosen-a-pixel",
            "drawn-lost-writes",
            "drawn-multisample",
            "drawn-nested-stage-members",
            "drawn-patch-open-count",
            "drawn-patch-quad-buffer",
            "drawn-placed-by-constants-macos12",
            "drawn-placed-by-constants-macos26",
            "drawn-pull-model-interpolants",
            "drawn-pull-model-selected",
            "drawn-rch-vertex-math",
            "drawn-render",
            "drawn-rt6-private-types",
            "drawn-rt6-provoking",
            "drawn-sfd-discard-fetch",
            "drawn-small-draws",
            "drawn-smooth-or-level-members",
            "drawn-stage-io",
            "drawn-stage-io-tail",
            "drawn-tgp-composite",
            "drawn-zwd-shapes",
            "patch-points-drawn-by-lot",
            "patch-points-drawn-by-lot-without-optimization",
            "stages-linked-by-lot",
            "stages-linked-by-lot-without-optimization",
        ],
    ),
    (
        Degradation::DeviceInterpolationOffset,
        &[
            "drawn-interpolants-chosen-a-pixel",
            "drawn-pull-model-interpolants",
            "stages-linked-by-lot",
            "stages-linked-by-lot-without-optimization",
        ],
    ),
    (
        Degradation::DevicePointSize,
        &[
            "drawn-gated-draws-macos12",
            "drawn-gated-draws-macos26",
            "drawn-icb-linked-arguments",
            "drawn-icb-vertex-encode-indexed",
            "drawn-rt6-first-vertex",
            "drawn-runtime-examples",
            "drawn-stage-io",
            "stages-linked-by-lot",
            "stages-linked-by-lot-without-optimization",
        ],
    ),
    (
        Degradation::ExtrapolatedInterpolation,
        &[
            "drawn-interpolants-chosen-a-pixel",
            "drawn-pull-model-interpolants",
            "stages-linked-by-lot",
            "stages-linked-by-lot-without-optimization",
        ],
    ),
    (
        Degradation::FragmentSimdgroupGrouping,
        &[
            "drawn-fragment-discard-counts",
            "drawn-fragment-discard-msl22",
            "drawn-fragment-rog",
        ],
    ),
    (
        Degradation::GradFromBias,
        &["drawn-handles", "drawn-sampling-completion"],
    ),
    (
        Degradation::HalfOutputFastMathBlend,
        &[
            "drawn-dcs-dont-care-split",
            "drawn-dfk-dead-fetch",
            "drawn-dic-post-process",
            "drawn-dsx-coverage-chain",
            "drawn-dsx-int-attributes",
            "drawn-fbl-fetch-blend16",
            "drawn-fbl-fetch-blend16-narrow",
            "drawn-fbl-fetch-blend8",
            "drawn-fbl-fetch-dual",
            "drawn-fragment-imageblock-views",
            "drawn-half-word-shapes",
            "drawn-hnq-half-layer-composite",
            "drawn-icb-vertex-encode-indexed",
            "drawn-lost-writes",
            "drawn-ncw-constant-colors",
            "drawn-rch-late-discard",
            "drawn-resident-draws",
            "drawn-resident-draws-later",
            "drawn-rt6-samples",
            "drawn-runtime-examples",
            "drawn-sfd-discard-fetch",
            "drawn-stage-io",
            "drawn-tgp-composite",
            "drawn-xrb-color2",
            "stages-linked-by-lot",
            "stages-linked-by-lot-without-optimization",
        ],
    ),
    (
        Degradation::HalfOutputPrecision,
        &[
            "drawn-fbl-fetch-blend16-safe",
            "drawn-fbl-fetch-blend8-safe",
            "drawn-half-word-shapes",
        ],
    ),
    (
        Degradation::MultisamplePosition,
        &["drawn-multisample", "drawn-multisample-fetch"],
    ),
    (
        Degradation::PixelSamplerScaling,
        &[
            "drawn-air-2-1-front-end",
            "drawn-air-2-2-texture-status",
            "drawn-alv-levels",
            "drawn-device-level",
            "drawn-dic-post-process",
            "drawn-dsx-int-attributes",
            "drawn-fold-config-direct",
            "drawn-fold-config-struct",
            "drawn-fold-loop-extract",
            "drawn-fold-loop-extract-baked",
            "drawn-gated-draws-macos12",
            "drawn-gated-draws-macos26",
            "drawn-handles",
            "drawn-hnq-half-layer-composite",
            "drawn-hpr-reads",
            "drawn-icb-direct-arguments",
            "drawn-icb-linked-arguments",
            "drawn-level-queries",
            "drawn-minimum-level",
            "drawn-patch-nil-textures",
            "drawn-rch-uniform-branch",
            "drawn-render",
            "drawn-sampling",
            "drawn-sampling-completion",
            "drawn-sas-slot-argument-sampler",
            "drawn-sfd-discard-fetch",
            "drawn-small-draws",
            "drawn-tgp-composite",
            "drawn-unbound-handles",
            "drawn-zwd-shapes",
        ],
    ),
    (
        Degradation::QuadsSplitByClipping,
        &[
            "drawn-fragment-discard-counts",
            "drawn-fragment-discard-msl22",
            "drawn-fragment-rog",
            "drawn-rch-helper-tangle",
        ],
    ),
    (
        Degradation::ReductionOrder,
        &["drawn-fragment-discard-msl22", "drawn-fragment-rog"],
    ),
    (
        Degradation::RestrictedDepthRange,
        &[
            "drawn-abt-descriptor-sets",
            "drawn-air-2-2-texture-status",
            "drawn-pdc-compare-clamp",
        ],
    ),
    (
        Degradation::RestrictedDepthUpload,
        &[
            "drawn-abt-descriptor-sets",
            "drawn-air-2-2-texture-status",
            "drawn-handles",
            "drawn-pdc-compare-clamp",
            "drawn-psc-sample-coverage",
            "drawn-rfb-viewports",
        ],
    ),
    (Degradation::SharedExponentKept, &["drawn-half-word-shapes"]),
    (
        Degradation::TessellationFactorEdgeCases,
        &[
            "drawn-patch-base-instance",
            "drawn-patch-nil-textures",
            "drawn-patch-open-count",
            "drawn-patch-points-unread",
            "drawn-patch-positions",
            "drawn-patch-quad-buffer",
            "drawn-patch-short-ids",
            "patch-points-drawn-by-lot",
            "patch-points-drawn-by-lot-without-optimization",
        ],
    ),
    (
        Degradation::TessellationTriangleOrder,
        &[
            "drawn-patch-base-instance",
            "drawn-patch-nil-textures",
            "drawn-patch-open-count",
            "drawn-patch-points-unread",
            "drawn-patch-positions",
            "drawn-patch-quad-buffer",
            "drawn-patch-short-ids",
            "patch-points-drawn-by-lot",
            "patch-points-drawn-by-lot-without-optimization",
        ],
    ),
    (
        Degradation::TessellationWinding,
        &[
            "drawn-patch-base-instance",
            "drawn-patch-nil-textures",
            "drawn-patch-open-count",
            "drawn-patch-points-unread",
            "drawn-patch-positions",
            "drawn-patch-quad-buffer",
            "drawn-patch-short-ids",
            "patch-points-drawn-by-lot",
            "patch-points-drawn-by-lot-without-optimization",
        ],
    ),
    (
        Degradation::UnorderedFetchWithinDraw,
        &[
            "drawn-color-groups-fetch",
            "drawn-con-fetch-coverage",
            "drawn-dcs-dont-care-split",
            "drawn-dfk-dead-fetch",
            "drawn-dfk-dead-group",
            "drawn-dfk-dead-rog",
            "drawn-dsx-coverage-chain",
            "drawn-dsx-fetch-returned-depth",
            "drawn-dsx-fetch-returned-stencil",
            "drawn-dvp-rog-coherence",
            "drawn-fbl-fetch-blend16",
            "drawn-fbl-fetch-blend16-narrow",
            "drawn-fbl-fetch-blend16-safe",
            "drawn-fbl-fetch-blend8",
            "drawn-fbl-fetch-blend8-safe",
            "drawn-fbl-fetch-dual",
            "drawn-fold-config-direct",
            "drawn-fold-config-struct",
            "drawn-fold-loop-extract",
            "drawn-fragment-fetch",
            "drawn-function-constant-interface",
            "drawn-gated-draws-macos12",
            "drawn-gated-draws-macos26",
            "drawn-ido-draw-order",
            "drawn-ipo-primitive-order",
            "drawn-mli-memoryless-step",
            "drawn-multisample-fetch",
            "drawn-output-forms-macos26",
            "drawn-placed-by-constants-macos12",
            "drawn-placed-by-constants-macos26",
            "drawn-rch-late-discard",
            "drawn-sfd-discard-fetch",
            "drawn-sfo-split-fetch",
            "drawn-smooth-or-level-members",
            "drawn-tgp-composite",
            "drawn-tsw-fetch-discard",
            "drawn-wlk-readers",
            "drawn-xrb-color2",
            "drawn-zws-compositor",
            "stages-linked-by-lot",
            "stages-linked-by-lot-without-optimization",
            "pixels-drawn-by-lot",
            "pixels-drawn-by-lot-without-optimization",
        ],
    ),
];

/// What names a row.
#[derive(Clone, Copy, Debug, Deserialize)]
pub(super) struct Named {
    pub(super) case: &'static str,
    pub(super) fixture: &'static str,
    pub(super) row: &'static str,
}

/// Where a row's line stands.
#[derive(Clone, Copy, Debug)]
pub(super) enum Text {
    Listed(&'static str),
    /// It is written from the authored case of the kernels' list ([`super::authored_draws`]).
    Authored(Row),
}

impl Text {
    fn line(&self) -> Result<Cow<'static, str>, String> {
        match self {
            Text::Listed(line) => Ok(Cow::Borrowed(line)),
            Text::Authored(row) => super::authored_draws::line(row).map(Cow::Owned),
        }
    }
}

/// The draws of one fixture, over the rows the list holds for it.
pub struct FixtureDraws {
    rows: Vec<(Named, Text)>,
}

/// The family's cases, in the list's order.
pub fn all() -> Vec<FixtureDraws> {
    let mut cases: Vec<FixtureDraws> = Vec::new();
    for line in LIST.lines() {
        let named = serde_json::from_str::<Named>(line)
            .unwrap_or_else(|error| panic!("fixture-draws.jsonl: {error}: {line}"));
        FixtureDraws::push(&mut cases, named, Text::Listed(line));
    }
    cases
}

/// What a row states.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Drawn {
    size: [u32; 2],
    #[serde(default = "one")]
    raster_sample_count: u32,
    #[serde(default)]
    render_targets: Vec<Target>,
    #[serde(default)]
    depth: Option<DepthTarget>,
    #[serde(default)]
    stencil: Option<DepthTarget>,
    draws: Vec<Draw>,
    #[serde(default)]
    tiles: Option<TileShape>,
    #[serde(default)]
    layers: Option<u32>,
    #[serde(default)]
    rate_map: Option<RateMap>,
    /// The size of the pass's one viewport, where it is not the targets'.
    #[serde(default)]
    viewport: Option<[u32; 2]>,
}

/// A rasterization rate map.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RateMap {
    screen: [u32; 2],
    layers: Vec<Rates>,
}

/// A layer's rates along each axis.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Rates {
    horizontal: Vec<f32>,
    vertical: Vec<f32>,
}

/// What a pass states of its tiles.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TileShape {
    size: [u32; 2],
    #[serde(default)]
    imageblock_sample_length: u32,
    #[serde(default)]
    threadgroup_memory_length: u32,
}

/// Where in a tile's threadgroup memory an argument lies.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TileMemory {
    binding: u32,
    #[serde(default)]
    offset: u32,
    length: u32,
}

const fn one() -> u32 {
    1
}

const fn yes() -> bool {
    true
}

/// A resource's first bytes, where it has any.
#[derive(Debug, Deserialize)]
#[serde(transparent)]
struct Texels(#[serde(with = "crate::base64_bytes")] Vec<u8>);

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Target {
    index: usize,
    format: String,
    #[serde(default)]
    clear: Option<[f64; 4]>,
    #[serde(default)]
    bytes_b64: Option<Texels>,
    #[serde(default = "yes")]
    answer: bool,
    /// Whether the answer is each sample's rather than the resolved texels.
    #[serde(default)]
    samples: bool,
    /// How far each channel may lie from Metal's on a device that interpolates otherwise.
    #[serde(default)]
    interpolated: Option<f64>,
    /// The first texels that are the answer, where it is not the whole target.
    #[serde(default)]
    answer_size: Option<[u32; 2]>,
}

/// The fixture whose kernels read each sample of a target, and whose draw gives each its first
/// value.
const SAMPLES: &str = samples::FIXTURE;

/// The kernel that reads each sample of a target's plane.
fn sampling(plane: Plane) -> &'static str {
    match plane {
        Plane::Depth => "sample_read_depth",
        Plane::Stencil => "sample_read_stencil",
        _ => "sample_read_color",
    }
}

/// The depth target or the stencil one.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct DepthTarget {
    format: String,
    #[serde(default)]
    clear: Option<f64>,
    #[serde(default)]
    clear_stencil: Option<u32>,
    #[serde(default)]
    bytes_b64: Option<Texels>,
    #[serde(default = "yes")]
    answer: bool,
    /// Whether the answer is each sample's.
    #[serde(default)]
    samples: bool,
}

impl DepthTarget {
    /// The first texels a blit writes: a target of several samples clears to their one value.
    fn start(&self, drawn: &Drawn) -> Option<&Texels> {
        (self.bytes_b64.as_ref()).filter(|_| drawn.raster_sample_count == 1)
    }

    /// What a target of several samples clears to: `clear`, or the one value of all its first
    /// texels, `texel` bytes each.
    fn cleared(&self, drawn: &Drawn, texel: usize) -> Result<Option<f64>, String> {
        let begun = (self.bytes_b64.as_ref()).filter(|_| drawn.raster_sample_count > 1);
        let Some(Texels(bytes)) = begun else {
            return Ok(self.clear);
        };
        let first = bytes.get(..texel).ok_or("a target of no texel")?;
        if bytes.chunks(texel).any(|of| of != first) {
            return Err("a depth or stencil target whose samples begin apart".to_owned());
        }
        Ok(Some(match first {
            [stencil] => f64::from(*stencil),
            _ => f64::from(f32::from_le_bytes(first.try_into().map_err(|_| "no f32")?)),
        }))
    }
}

/// A draw of patches: how many of how many control points, their factors, `half`s read for each
/// patch, and what the pipeline makes of them.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Patches {
    control_points: u32,
    count: u32,
    factors: Factors,
    partition: String,
    winding: String,
    instances: u32,
    #[serde(default)]
    base_instance: u32,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Factors {
    bytes_b64: Texels,
}

impl Patches {
    /// The pipeline's tessellation, of factors of at most 64.
    fn state(&self) -> Result<TessellationState, String> {
        Ok(TessellationState::new()
            .partitioned(names::partition_mode(&self.partition)?)
            .stepping(TessellationFactorStepFunction::PerPatch)
            .clamped_to(64)
            .wound(names::winding(&self.winding)?))
    }

    fn steps(&self, side: &mut dyn Side) -> Answer<[RenderStep; 2]> {
        let factors = side.buffer(&self.factors.bytes_b64.0)?;
        Ok([
            RenderStep::TessellationFactorBuffer {
                buffer: Some(factors),
                offset: 0,
                instance_stride: 0,
            },
            RenderStep::DrawPatches {
                control_points: self.control_points,
                first: 0,
                count: self.count,
                patch_indices: None,
                patch_index_offset: 0,
                instances: self.instances,
                base_instance: self.base_instance,
            },
        ])
    }
}

/// A draw, and what of its pipeline and state it states.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Draw {
    #[serde(default)]
    vertex: Option<Stage>,
    #[serde(default)]
    fragment: Option<Stage>,
    /// A tile function, dispatched in place of a draw.
    #[serde(default)]
    tile: Option<Stage>,
    #[serde(default)]
    threads_per_tile: Option<[u32; 2]>,
    #[serde(default)]
    threadgroup_memory: Vec<TileMemory>,
    #[serde(default = "yes")]
    rasterize: bool,
    #[serde(default)]
    vertex_descriptor: Option<Layout>,
    #[serde(default)]
    targets: BTreeMap<usize, TargetState>,
    #[serde(default)]
    state: Option<State>,
    #[serde(default)]
    alpha_to_coverage: bool,
    #[serde(default)]
    amplification: Vec<[u32; 2]>,
    #[serde(default)]
    primitive: Option<String>,
    /// Whether the pipeline states the class of the primitive, as a layered pass asks.
    #[serde(default)]
    topology: bool,
    /// Patches, drawn in place of vertices.
    #[serde(default)]
    patches: Option<Patches>,
    #[serde(default)]
    vertex_start: u32,
    #[serde(default)]
    vertex_count: u32,
    #[serde(default = "one")]
    instance_count: u32,
    #[serde(default)]
    index_buffer: Option<Indices>,
    #[serde(default)]
    base_vertex: i32,
    #[serde(default)]
    base_instance: u32,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Indices {
    index_type: String,
    #[serde(default)]
    offset: u64,
    bytes_b64: Texels,
}

/// One stage of a draw: its function and what is bound to it.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Stage {
    entry: String,
    #[serde(default)]
    fixture: Option<String>,
    #[serde(default)]
    function_constants: Option<Vec<Constant>>,
    #[serde(default)]
    buffers: Vec<Bytes>,
    /// Beside each buffer of this row's own form, what it is besides its bytes.
    #[serde(default)]
    held: Vec<Held>,
    /// The buffers made before, by their names.
    #[serde(default)]
    same: Vec<Same>,
    #[serde(default)]
    textures: Vec<Texture>,
    #[serde(default)]
    samplers: Vec<Sampler>,
    #[serde(default)]
    argument_buffer_buffers: Vec<Bytes>,
    #[serde(default)]
    argument_buffer_textures: Vec<Texture>,
    #[serde(default)]
    argument_buffer_samplers: Vec<Sampler>,
    #[serde(default)]
    argument_buffer_bound: Vec<BoundMember>,
    /// The buffers of `argument_buffer_buffers` that are answers.
    #[serde(default)]
    pointed: Vec<Pointed>,
    #[serde(default)]
    visible: Option<Visible>,
    /// The textures whose level 0 the pass is to leave as Metal does, by their indices.
    #[serde(default)]
    texture_answers: Vec<Output>,
}

/// A buffer an argument buffer points at, by its place in the stage's list, that is an answer.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Pointed {
    at: usize,
    #[serde(default)]
    name: Option<String>,
    /// The offset and length of the bytes that are the answer.
    answer: [usize; 2],
}

/// The visible functions of `fixture` a tile function's state links, and the buffer index of the
/// table that holds one entry of each.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Visible {
    fixture: String,
    functions: Vec<String>,
    binding: u32,
}

/// What a buffer states beside its bytes.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Held {
    binding: u32,
    #[serde(default)]
    name: Option<String>,
    /// The offset and length of the bytes that are an answer.
    #[serde(default)]
    answer: Option<[usize; 2]>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Same {
    binding: u32,
    same: String,
    #[serde(default)]
    offset: u64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Layout {
    attributes: Vec<Attribute>,
    layouts: Vec<BufferLayout>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Attribute {
    index: u32,
    format: String,
    #[serde(default)]
    offset: u32,
    buffer: u32,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct BufferLayout {
    buffer: u32,
    stride: u32,
    /// Whether the encoder states the stride in the layout's place.
    #[serde(default)]
    dynamic: bool,
    #[serde(default)]
    step: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TargetState {
    #[serde(default)]
    blend: Option<[String; 6]>,
    /// The channels written, of `rgba`; all of them where it is not stated.
    #[serde(default)]
    write: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct State {
    #[serde(default)]
    depth_compare: Option<String>,
    #[serde(default)]
    depth_write: bool,
    #[serde(default)]
    front: Option<Face>,
    #[serde(default)]
    back: Option<Face>,
    #[serde(default)]
    front_reference: u32,
    #[serde(default)]
    back_reference: u32,
    #[serde(default)]
    front_facing_winding: Option<String>,
    #[serde(default)]
    cull: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Face {
    compare: String,
    stencil_failure: String,
    depth_failure: String,
    depth_stencil_pass: String,
    #[serde(default = "all_bits")]
    read_mask: u32,
    #[serde(default = "all_bits")]
    write_mask: u32,
}

const fn all_bits() -> u32 {
    0xff
}

impl Face {
    fn metal(&self) -> Result<StencilDescriptor, String> {
        let mut face = StencilDescriptor::default();
        face.stencil_compare_function = names::compare_function(&self.compare)?;
        face.stencil_failure_operation = names::stencil_operation(&self.stencil_failure)?;
        face.depth_failure_operation = names::stencil_operation(&self.depth_failure)?;
        face.depth_stencil_pass_operation = names::stencil_operation(&self.depth_stencil_pass)?;
        face.read_mask = self.read_mask;
        face.write_mask = self.write_mask;
        Ok(face)
    }
}

impl TargetState {
    fn metal(&self, format: PixelFormat) -> Result<ColorState, String> {
        let mut state = ColorState::new(format);
        if let Some([rgb, to_rgb, of_rgb, alpha, to_alpha, of_alpha]) = &self.blend {
            state = state.blended(Blend {
                source_rgb: names::blend_factor(rgb)?,
                destination_rgb: names::blend_factor(to_rgb)?,
                rgb: names::blend_operation(of_rgb)?,
                source_alpha: names::blend_factor(alpha)?,
                destination_alpha: names::blend_factor(to_alpha)?,
                alpha: names::blend_operation(of_alpha)?,
            });
        }
        if let Some(channels) = &self.write {
            let mut mask = ColorWriteMask::empty();
            for channel in channels.chars() {
                mask |= match channel {
                    'r' => ColorWriteMask::RED,
                    'g' => ColorWriteMask::GREEN,
                    'b' => ColorWriteMask::BLUE,
                    'a' => ColorWriteMask::ALPHA,
                    other => return Err(format!("no channel is {other}")),
                };
            }
            state = state.masked(mask);
        }
        Ok(state)
    }
}

/// The JSON `line` with its values as bytes and its shorter forms written out.
fn plain(line: &str) -> Result<Value, String> {
    let mut row: Map<String, Value> =
        serde_json::from_str(line).map_err(|error| error.to_string())?;
    for name in ["case", "fixture", "row", "why"] {
        row.remove(name);
    }
    for draw in (row.get_mut("draws").and_then(Value::as_array_mut))
        .into_iter()
        .flatten()
    {
        for name in ["vertex", "fragment", "tile"] {
            let Some(stage) = draw.get_mut(name) else {
                continue;
            };
            if let Some(entry) = stage.as_str() {
                *stage = serde_json::json!({ "entry": entry });
            }
            stage_written_out(stage.as_object_mut().ok_or("a stage is an object")?)?;
        }
    }
    let mut row = Value::from(row);
    values_written_out(&mut row)?;
    Ok(row)
}

/// `stage` with its buffers' names, shares and answers apart from their bytes, and its textures'
/// answers as outputs.
fn stage_written_out(stage: &mut Map<String, Value>) -> Result<(), String> {
    let (mut buffers, mut held, mut same) = (Vec::new(), Vec::<Value>::new(), Vec::new());
    if let Some(Value::Array(stated)) = stage.remove("buffers") {
        for mut buffer in stated {
            if buffer.get("same").is_some() {
                same.push(buffer);
                continue;
            }
            written_out(&mut buffer)?;
            let answer = super::fixture_programs::answered("buffers", &mut buffer)?;
            let of = buffer.as_object_mut().ok_or("a buffer is an object")?;
            let mut besides = Map::new();
            besides.insert("binding".to_owned(), of["binding"].clone());
            if let Some(name) = of.remove("name") {
                besides.insert("name".to_owned(), name);
            }
            if let Some(answer) = answer {
                let part = Value::from(vec![answer["offset"].clone(), answer["length"].clone()]);
                besides.insert("answer".to_owned(), part);
            }
            held.push(besides.into());
            buffers.push(buffer);
        }
    }
    let mut answers = Vec::new();
    for texture in (stage.get_mut("textures").and_then(Value::as_array_mut))
        .into_iter()
        .flatten()
    {
        written_out(texture)?;
        answers.extend(super::fixture_programs::answered("textures", texture)?);
    }
    let mut pointed = Vec::<Value>::new();
    for (at, buffer) in (stage.get_mut("argument_buffer_buffers"))
        .and_then(Value::as_array_mut)
        .into_iter()
        .flatten()
        .enumerate()
    {
        written_out(buffer)?;
        let answer = super::fixture_programs::answered("buffers", buffer)?;
        let of = buffer.as_object_mut().ok_or("a buffer is an object")?;
        let name = of.remove("name");
        if let Some(answer) = answer {
            of.insert("role".to_owned(), "in_out".into());
            let mut held = Map::new();
            held.insert("at".to_owned(), at.into());
            let part = Value::from(vec![answer["offset"].clone(), answer["length"].clone()]);
            held.insert("answer".to_owned(), part);
            held.extend(name.map(|name| ("name".to_owned(), name)));
            pointed.push(held.into());
        }
    }
    if !pointed.is_empty() {
        stage.insert("pointed".to_owned(), pointed.into());
    }
    stage.insert("buffers".to_owned(), buffers.into());
    stage.insert("held".to_owned(), held.into());
    stage.insert("same".to_owned(), same.into());
    stage.insert("texture_answers".to_owned(), answers.into());
    Ok(())
}

/// What [`stage_written_out`] has written out already, and what holds no values.
const WRITTEN: [&str; 6] = [
    "argument_buffer_bound",
    "held",
    "pointed",
    "same",
    "texture_answers",
    "visible",
];

/// `value` with every list of values in it, however deep, as `bytes_b64`.
fn values_written_out(value: &mut Value) -> Result<(), String> {
    match value {
        Value::Array(items) => items.iter_mut().try_for_each(values_written_out),
        Value::Object(_) => {
            written_out(value)?;
            let fields = value.as_object_mut().expect("an object");
            (fields.iter_mut())
                .filter(|(name, _)| !WRITTEN.contains(&name.as_str()))
                .try_for_each(|(_, field)| values_written_out(field))
        }
        _ => Ok(()),
    }
}

impl Drawn {
    /// What `line` states.
    fn of(line: &str) -> Result<Self, String> {
        let drawn: Self =
            serde_json::from_value(plain(line)?).map_err(|error| error.to_string())?;
        drawn.check()?;
        Ok(drawn)
    }

    /// Why the family cannot run the row, if it cannot.
    fn check(&self) -> Result<(), String> {
        let answers = (self.render_targets.iter()).any(|target| target.answer)
            || self.depth.iter().chain(&self.stencil).any(|of| of.answer);
        let mut stages = Vec::new();
        for draw in &self.draws {
            stages.extend(draw.stages());
            let vertices = draw.vertex_count != 0 || draw.patches.is_some();
            if draw.tile.is_some() == vertices {
                return Err("a draw draws vertices or dispatches a tile function".to_owned());
            }
            if draw.tile.is_some() && self.tiles.is_none() {
                return Err("a tile function in a pass without `tiles`".to_owned());
            }
            let links = |stage: &Stage| stage.visible.is_some();
            if draw.vertex.iter().chain(&draw.fragment).any(links) {
                return Err("only a tile function links visible functions".to_owned());
            }
        }
        let written = |stage: &&Stage| {
            stage.held.iter().any(|held| held.answer.is_some())
                || !stage.pointed.is_empty()
                || !stage.texture_answers.is_empty()
        };
        if !answers && !stages.iter().any(written) {
            return Err("nothing is an answer".to_owned());
        }
        for stage in stages {
            stage.resources().check()?;
        }
        let loose = |of: &&Target| of.interpolated.is_some();
        if (self.render_targets.iter().filter(loose)).any(|of| !of.answer || of.samples)
            || (self.layers.is_some() && self.render_targets.iter().any(|of| loose(&of)))
        {
            return Err("an interpolated target is an answer of one slice, resolved".to_owned());
        }
        let begun = self.render_targets.iter().any(|of| of.bytes_b64.is_some());
        if self.layers.is_some_and(|layers| layers > 1 && begun)
            || (self.layers.is_some() && self.raster_sample_count > 1)
        {
            return Err("a target of several slices clears, at one sample".to_owned());
        }
        Ok(())
    }

    /// Every fixture and entry point the row names, `own` where a stage names none.
    fn functions(&self, own: &'static str) -> Vec<(&'static str, String)> {
        let aspects = [(&self.depth, Plane::Depth), (&self.stencil, Plane::Stencil)];
        let read = (self.render_targets.iter())
            .filter(|target| target.answer && target.samples)
            .map(|_| Plane::Whole)
            .chain(aspects.into_iter().filter_map(|(target, plane)| {
                target.as_ref().filter(|of| of.answer && of.samples)?;
                Some(plane)
            }))
            .map(sampling);
        let begun = self.raster_sample_count > 1
            && self.render_targets.iter().any(|of| of.bytes_b64.is_some());
        let filled = samples::ENTRIES.into_iter().filter(|_| begun);
        (self.draws.iter())
            .flat_map(Draw::stages)
            .flat_map(|stage| {
                let links = stage.visible.iter().flat_map(|of| {
                    let fixture = listed(&of.fixture);
                    of.functions.iter().map(move |name| (fixture, name.clone()))
                });
                std::iter::once((stage.of(own), stage.entry.clone())).chain(links)
            })
            .chain(read.chain(filled).map(|entry| (SAMPLES, entry.to_owned())))
            .collect()
    }
}

/// `name` as a slice of the list that holds it, this one or the authored cases'.
fn listed(name: &str) -> &'static str {
    let slice = |list: &'static str| Some(&list[list.find(name)?..][..name.len()]);
    (slice(LIST).or_else(|| slice(super::programs::LIST))).unwrap_or_default()
}

impl Stage {
    fn resources(&self) -> Resources<'_> {
        Resources {
            buffers: &self.buffers,
            textures: &self.textures,
            samplers: &self.samplers,
            argument_buffer_buffers: &self.argument_buffer_buffers,
            argument_buffer_textures: &self.argument_buffer_textures,
            argument_buffer_samplers: &self.argument_buffer_samplers,
            argument_buffer_bound: &self.argument_buffer_bound,
        }
    }

    /// The stage's fixture, `own` where it names none.
    fn of(&self, own: &'static str) -> &'static str {
        self.fixture.as_deref().map_or(own, listed)
    }

    fn constants(&self) -> Result<Option<Vec<ConstantValue>>, String> {
        (self.function_constants.as_ref())
            .map(|held| held.iter().map(Constant::value).collect())
            .transpose()
    }
}

/// Which of an encoder's two sets of calls binds a stage's resources.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Of {
    Vertex,
    Fragment,
    Tile,
}

impl Of {
    /// The call that binds `bound`; a tile function's row states no sampler.
    fn step(self, bound: Bound) -> Answer<RenderStep> {
        Ok(match (bound, self) {
            (
                Bound::Buffer {
                    buffer,
                    offset,
                    index,
                },
                Of::Tile,
            ) => RenderStep::TileBuffer {
                buffer,
                offset,
                index,
            },
            (Bound::Texture { texture, index }, Of::Tile) => {
                RenderStep::TileTexture { texture, index }
            }
            (Bound::Sampler { .. }, Of::Tile) => {
                return Err(stated("a sampler of a tile function".to_owned()))
            }
            (
                Bound::Buffer {
                    buffer,
                    offset,
                    index,
                },
                Of::Vertex,
            ) => RenderStep::VertexBuffer {
                buffer,
                offset,
                index,
            },
            (
                Bound::Buffer {
                    buffer,
                    offset,
                    index,
                },
                Of::Fragment,
            ) => RenderStep::FragmentBuffer {
                buffer,
                offset,
                index,
            },
            (Bound::Texture { texture, index }, Of::Vertex) => {
                RenderStep::VertexTexture { texture, index }
            }
            (Bound::Texture { texture, index }, Of::Fragment) => {
                RenderStep::FragmentTexture { texture, index }
            }
            (
                Bound::Sampler {
                    sampler,
                    clamps,
                    index,
                },
                of,
            ) => match (clamps, of) {
                (None, Of::Vertex) => RenderStep::VertexSampler { sampler, index },
                (None, _) => RenderStep::FragmentSampler { sampler, index },
                (Some([min, max]), Of::Vertex) => RenderStep::VertexSamplerClamped {
                    sampler,
                    clamp: LodClamp { min, max },
                    index,
                },
                (Some([min, max]), _) => RenderStep::FragmentSamplerClamped {
                    sampler,
                    clamp: LodClamp { min, max },
                    index,
                },
            },
            (Bound::Used { resource, written }, _) => RenderStep::UseResource {
                resource: match resource {
                    PassResource::Buffer(buffer) => StepResource::Buffer(buffer),
                    PassResource::Texture(texture) => StepResource::Texture(texture),
                    PassResource::Commands(commands) => StepResource::Commands(commands),
                },
                usage: match written {
                    true => ResourceUsage::READ | ResourceUsage::WRITE,
                    false => ResourceUsage::READ,
                },
            },
        })
    }
}

/// A stage of the draws, its resources made, and the calls that bind them.
struct Standing<'a> {
    stage: &'a Stage,
    constants: Option<Vec<ConstantValue>>,
    library: Handle,
}

/// What a row's run holds.
struct Running<'a, 's> {
    side: &'s mut dyn Side,
    libraries: &'s mut BTreeMap<&'static str, Bench>,
    own: &'static str,
    named: BTreeMap<&'a str, Handle>,
    /// The buffers and textures to read once the pass has run: the site's name and the read.
    reads: Vec<(String, Read<'a>)>,
}

enum Read<'a> {
    Buffer(Handle, [usize; 2]),
    Texture(&'a Output, &'a Texture, Handle, Option<Handle>),
}

impl<'a> Running<'a, '_> {
    /// `stage`'s library and the steps that bind its resources.
    fn stage(
        &mut self,
        stage: &'a Stage,
        of: Of,
        steps: &mut Vec<RenderStep>,
    ) -> Answer<Standing<'a>> {
        let bench = (self.libraries.get(stage.of(self.own)))
            .ok_or_else(|| stated(format!("no library of {}", stage.of(self.own))))?;
        let library = bench.library;
        let Placed {
            bound,
            buffers,
            textures,
            pointed,
            ..
        } = bench.place(self.side, stage.resources())?;
        for bound in bound {
            steps.push(of.step(bound)?);
        }
        for same in &stage.same {
            let buffer = *(self.named.get(same.same.as_str()))
                .ok_or_else(|| stated(format!("no buffer is named {}", same.same)))?;
            steps.push(of.step(Bound::Buffer {
                buffer,
                offset: same.offset,
                index: same.binding,
            })?);
        }
        let which = match of {
            Of::Vertex => "vertex",
            Of::Fragment => "fragment",
            Of::Tile => "tile",
        };
        for held in &stage.held {
            let (_, buffer) = *(buffers.iter())
                .find(|(index, _)| *index == held.binding)
                .expect("each buffer the row states is made");
            if let Some(name) = &held.name {
                self.named.insert(name, buffer);
            }
            if let Some(part) = held.answer {
                let name = held.name.clone();
                let name = name.unwrap_or_else(|| format!("{which} buffer {}", held.binding));
                self.reads.push((name, Read::Buffer(buffer, part)));
            }
        }
        for of in &stage.pointed {
            let name = of.name.clone();
            let name =
                name.unwrap_or_else(|| format!("{which} argument buffer's buffer {}", of.at));
            (self.reads).push((name, Read::Buffer(pointed[of.at], of.answer)));
        }
        for output in &stage.texture_answers {
            let Output::Texture { binding, .. } = output else {
                continue;
            };
            for (texture, held, under) in &textures {
                if texture.place.binding == *binding {
                    let read = Read::Texture(output, texture, *held, *under);
                    (self.reads).push((format!("{which} texture {binding}"), read));
                }
            }
        }
        Ok(Standing {
            stage,
            constants: stage.constants().map_err(stated)?,
            library,
        })
    }
}

/// The bytes of one texel of `format`, a depth and stencil one's of the one aspect a plane reads.
fn texel(format: PixelFormat, plane: Plane) -> Result<u32, String> {
    match (plane, format) {
        (Plane::Stencil, _) | (_, PixelFormat::Stencil8) => Ok(1),
        (_, PixelFormat::Depth16Unorm) => Ok(2),
        (Plane::Depth, _) | (_, PixelFormat::Depth32Float) => Ok(4),
        _ => (byte_format(format).and_then(|held| held.block()))
            .map(|block| block.size)
            .ok_or_else(|| format!("no texel of {format:?}")),
    }
}

/// The numbers a texel of `format` holds, one a channel, which an interpolated target compares.
fn channel(format: PixelFormat) -> Result<Element, String> {
    use PixelFormat as P;
    match format {
        P::R8Unorm | P::RG8Unorm | P::RGBA8Unorm | P::BGRA8Unorm => Ok(Element::U8),
        P::R16Float | P::RG16Float | P::RGBA16Float => Ok(Element::F16),
        P::R32Float | P::RG32Float | P::RGBA32Float => Ok(Element::F32),
        _ => Err(format!("no channel of {format:?} is told apart")),
    }
}

/// What is read of a multisampled colour target: the view whose texels are words, and the words of
/// one.
struct Sampled {
    name: String,
    view: Handle,
    words: u32,
    /// The kernel that reads it.
    entry: &'static str,
}

impl Sampled {
    /// The samples of one aspect of `texture`, read as itself.
    fn aspect(name: String, texture: Handle, plane: Plane) -> Self {
        Self {
            name,
            view: texture,
            words: 1,
            entry: sampling(plane),
        }
    }

    /// The samples of `texture`, whose texels hold `texel` bytes.
    fn of(side: &mut dyn Side, name: String, texture: Handle, texel: u32) -> Answer<Self> {
        let (format, words) = match texel {
            1 => (PixelFormat::R8Uint, 1),
            2 => (PixelFormat::R16Uint, 1),
            4 => (PixelFormat::R32Uint, 1),
            8 => (PixelFormat::RG32Uint, 2),
            _ => (PixelFormat::RGBA32Uint, 4),
        };
        let mut shape = ParentShape::texture_2d(format, 1);
        shape.texture_type = TextureType::Type2DMultisample;
        let request = ViewRequest::whole(ViewCall::PixelFormat, &shape, format);
        let view = side.texture_view(texture, &request)?;
        Ok(Self {
            name,
            view,
            words,
            entry: sampling(Plane::Whole),
        })
    }

    /// The dispatch that copies every sample of `drawn`'s target into a buffer, that buffer, and
    /// how its bytes are laid out.
    fn read(
        &self,
        side: &mut dyn Side,
        pipeline: Handle,
        drawn: &Drawn,
    ) -> Answer<(RenderWork, Handle, ByteLayout)> {
        let ([width, height], samples) = (drawn.size, drawn.raster_sample_count);
        let across = width * samples * self.words;
        let into = side.zeroed_buffer((across * height * 4) as usize)?;
        let shape: Vec<u8> = [width, samples, self.words]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let shape = side.buffer(&shape)?;
        let dispatch = RenderWork::Dispatch(Dispatch {
            pipeline,
            buffers: vec![(into, 0), (shape, 0)],
            textures: vec![self.view],
            grid: [width, height, samples],
            threads: [1; 3],
        });
        let layout = ByteLayout::rows(height, Element::U32, across, across * 4, Gaps::Compared);
        Ok((dispatch, into, layout))
    }
}

/// A target made, and how the pass takes it up.
struct Made {
    texture: Handle,
    resolve: Option<Handle>,
    format: PixelFormat,
}

impl Made {
    /// The target of `format`, `drawn`'s size and samples, its first texels `start` blitted in, or
    /// drawn by `fill`'s functions into one of several samples.
    fn of(
        side: &mut dyn Side,
        drawn: &Drawn,
        format: &str,
        (start, resolved, fill): (Option<&Texels>, bool, Option<Handle>),
        work: &mut Vec<RenderWork>,
    ) -> Answer<Self> {
        let format = names::pixel_format(format).map_err(stated)?;
        let samples = drawn.raster_sample_count;
        if let (Some(Texels(bytes)), true) = (start, samples > 1) {
            let filled = samples::Filled {
                format,
                size: drawn.size,
                samples,
                slices: None,
            };
            let fill = fill.ok_or_else(|| stated("no library fills a target".to_owned()))?;
            return Ok(Self {
                texture: filled.made(side, bytes, fill)?,
                resolve: None,
                format,
            });
        }
        let mut spec = TargetSpec::read(format, drawn.size);
        if let Some(layers) = drawn.layers {
            spec = spec.shaped(TargetShape::array(layers));
        }
        let texture = match resolved || samples == 1 {
            true => side.target(&spec.multisampled(samples))?,
            false => side.target(&spec.multisampled(samples).viewed())?,
        };
        if let Some(Texels(bytes)) = start {
            let from = side.buffer(bytes)?;
            work.push(RenderWork::WriteTexture {
                from,
                offset: 0,
                row_pitch: drawn.size[0] * texel(format, Plane::Whole).map_err(stated)?,
                size: drawn.size,
                texture,
            });
        }
        let resolve = match resolved && samples > 1 {
            false => None,
            true => Some(side.target(&spec)?),
        };
        Ok(Self {
            texture,
            resolve,
            format,
        })
    }

    /// The texture that holds what the pass leaves.
    fn left(&self) -> Handle {
        self.resolve.unwrap_or(self.texture)
    }
}

/// Run what `drawn` states over `libraries`, `own` the row's fixture.
fn run(
    side: &mut dyn Side,
    libraries: &mut BTreeMap<&'static str, Bench>,
    own: &'static str,
    drawn: &Drawn,
) -> Answer<Vec<Node>> {
    let mut work = Vec::new();
    let fill = libraries.get(SAMPLES).map(|bench| bench.library);
    let mut shown: Vec<(String, Handle, PixelFormat, Plane)> = Vec::new();
    let mut sizes: BTreeMap<usize, [u32; 2]> = BTreeMap::new();
    let mut sampled: Vec<Sampled> = Vec::new();
    let mut interpolated = BTreeMap::new();

    let mut colors: Vec<PassColor> = Vec::new();
    let mut formats: Vec<Option<PixelFormat>> = Vec::new();
    for target in &drawn.render_targets {
        let made = Made::of(
            side,
            drawn,
            &target.format,
            (
                target.bytes_b64.as_ref(),
                target.answer && !target.samples,
                fill,
            ),
            &mut work,
        )?;
        let mut color = match (&target.bytes_b64, target.clear) {
            (Some(_), _) => PassColor::loaded(made.texture),
            (None, Some(clear)) => PassColor::cleared(made.texture, clear),
            (None, None) => PassColor::discarded(made.texture),
        };
        if let Some(resolve) = made.resolve {
            color = color
                .resolving(resolve)
                .stored(StoreAction::MultisampleResolve);
        }
        while colors.len() <= target.index {
            colors.push(PassColor::none());
            formats.push(None);
        }
        (colors[target.index], formats[target.index]) = (color, Some(made.format));
        let name = format!("color {}", target.index);
        if target.interpolated.is_some() {
            interpolated.insert(name.clone(), channel(made.format).map_err(stated)?);
        }
        if target.answer && target.samples {
            let texel = texel(made.format, Plane::Whole).map_err(stated)?;
            sampled.push(Sampled::of(side, name, made.texture, texel)?);
        } else if target.answer {
            sizes.extend(target.answer_size.map(|size| (shown.len(), size)));
            shown.push((name, made.left(), made.format, Plane::Whole));
        }
    }
    let mut pass = RenderPass::clearing(colors);
    let (mut depth_format, mut stencil_format) = (None, None);
    if let Some(target) = &drawn.depth {
        let made = Made::of(
            side,
            drawn,
            &target.format,
            (target.start(drawn), target.answer && !target.samples, None),
            &mut work,
        )?;
        let both = target.clear_stencil.is_some();
        let clear = target.cleared(drawn, 4).map_err(stated)?;
        let mut depth = PassDepth::cleared(made.texture, clear.unwrap_or(1.0));
        if target.start(drawn).is_some() {
            depth.load = LoadAction::Load;
        }
        if let Some(resolve) = made.resolve {
            depth = depth
                .resolving(resolve, depth.filter)
                .stored(StoreAction::MultisampleResolve);
        }
        depth_format = Some(made.format);
        pass = pass.with_depth(depth);
        let plane = |of| if both { of } else { Plane::Whole };
        if target.answer && target.samples {
            let name = "depth".to_owned();
            sampled.push(Sampled::aspect(name, made.texture, Plane::Depth));
        } else if target.answer {
            let name = "depth".to_owned();
            shown.push((name, made.left(), made.format, plane(Plane::Depth)));
        }
        if let Some(clear) = target.clear_stencil {
            let mut stencil = PassStencil::cleared(made.texture, clear);
            if let Some(resolve) = made.resolve {
                stencil = stencil
                    .resolving(resolve, stencil.filter)
                    .stored(StoreAction::MultisampleResolve);
            }
            stencil_format = Some(made.format);
            pass = pass.with_stencil(stencil);
            if target.answer {
                let name = "stencil".to_owned();
                shown.push((name, made.left(), made.format, Plane::Stencil));
            }
        }
    }
    if let Some(target) = &drawn.stencil {
        let made = Made::of(
            side,
            drawn,
            &target.format,
            (target.start(drawn), target.answer && !target.samples, None),
            &mut work,
        )?;
        let clear = target.cleared(drawn, 1).map_err(stated)?;
        let mut stencil = PassStencil::cleared(made.texture, clear.unwrap_or(0.0) as u32);
        if target.start(drawn).is_some() {
            stencil.load = LoadAction::Load;
        }
        if let Some(resolve) = made.resolve {
            stencil = stencil
                .resolving(resolve, stencil.filter)
                .stored(StoreAction::MultisampleResolve);
        }
        stencil_format = Some(made.format);
        pass = pass.with_stencil(stencil);
        let name = "stencil".to_owned();
        if target.answer && target.samples {
            sampled.push(Sampled::aspect(name, made.texture, Plane::Stencil));
        } else if target.answer {
            shown.push((name, made.left(), made.format, Plane::Whole));
        }
    }
    if pass.colors.is_empty() && pass.depth.is_none() && pass.stencil.is_none() {
        pass.size = Some(drawn.size);
        pass.raster_samples = drawn.raster_sample_count;
    }

    pass.array_length = drawn.layers.unwrap_or(0);
    if let Some(map) = &drawn.rate_map {
        let layers: Vec<RateMapLayer> = (map.layers.iter())
            .map(|of| RateMapLayer {
                horizontal: of.horizontal.clone(),
                vertical: of.vertical.clone(),
            })
            .collect();
        pass.rate_map = Some(side.rate_map(&RateMapRequest::new(map.screen, &layers))?);
    }
    pass.tiles = drawn.tiles.map(|of| Tiles {
        size: of.size,
        imageblock_sample_length: of.imageblock_sample_length,
        threadgroup_memory_length: of.threadgroup_memory_length,
    });

    let mut running = Running {
        side,
        libraries,
        own,
        named: BTreeMap::new(),
        reads: Vec::new(),
    };
    let mut steps = Vec::new();
    if let Some([width, height]) = drawn.viewport {
        let [width, height] = [width, height].map(f64::from);
        steps.push(RenderStep::Viewport(ViewportRect::new(
            [0.0, 0.0],
            [width, height],
        )));
    }
    let (mut vertex, mut fragment): (Option<Standing<'_>>, Option<Standing<'_>>) = (None, None);
    for draw in &drawn.draws {
        for memory in &draw.threadgroup_memory {
            steps.push(RenderStep::TileThreadgroupMemory {
                length: memory.length,
                offset: memory.offset,
                index: memory.binding,
            });
        }
        if let Some(stage) = &draw.tile {
            let tile = running.stage(stage, Of::Tile, &mut steps)?;
            let targets: Vec<PixelFormat> = formats.iter().flatten().copied().collect();
            let [width, height] = draw.threads_per_tile.unwrap_or([1, 1]);
            let mut spec = TilePipelineSpec::new(&stage.entry, &targets, width * height);
            spec.threadgroup_size_matches_tile_size =
                drawn.tiles.map(|of| of.size) == draw.threads_per_tile;
            spec.constants = tile.constants.as_deref();
            let names: Vec<&str> = (stage.visible.iter())
                .flat_map(|of| of.functions.iter().map(String::as_str))
                .collect();
            let linked = (stage.visible.as_ref())
                .map(|of| {
                    let held = running.libraries.get(listed(&of.fixture));
                    let held =
                        held.ok_or_else(|| stated(format!("no library of {}", of.fixture)))?;
                    Ok::<_, Failure>((held.library, of))
                })
                .transpose()?;
            spec.linked = linked.map(|(library, _)| (library, names.as_slice()));
            let pipeline = running.side.tile_pipeline(tile.library, &spec)?;
            steps.push(RenderStep::Pipeline(pipeline));
            if let Some((library, of)) = linked {
                steps.push(RenderStep::TileFunctionTable {
                    state: pipeline,
                    library,
                    names: of.functions.clone(),
                    index: of.binding,
                });
            }
            steps.push(RenderStep::DispatchThreadsPerTile([width, height, 1]));
            continue;
        }
        if let Some(stage) = &draw.vertex {
            vertex = Some(running.stage(stage, Of::Vertex, &mut steps)?);
        }
        if let Some(stage) = &draw.fragment {
            fragment = Some(running.stage(stage, Of::Fragment, &mut steps)?);
        }
        let first = vertex
            .as_ref()
            .ok_or_else(|| stated("a draw with no vertex function".to_owned()))?;
        let mut states = Vec::new();
        for (index, format) in formats.iter().enumerate() {
            let state = |format| match draw.targets.get(&index) {
                Some(state) => state.metal(format),
                None => Ok(ColorState::new(format)),
            };
            states.push(format.map(state).transpose().map_err(stated)?);
        }
        let layout = draw.vertex_descriptor.as_ref().map(Layout::metal);
        let layout = layout.transpose().map_err(stated)?;
        let function = |standing: &'_ Standing<'_>| StageFunction {
            library: Some(standing.library),
            entry: "",
            constants: None,
        };
        let mut of_vertex = function(first);
        (of_vertex.entry, of_vertex.constants) = (&first.stage.entry, first.constants.as_deref());
        let of_fragment = (fragment.as_ref().filter(|_| draw.rasterize)).map(|held| {
            let mut of = function(held);
            (of.entry, of.constants) = (&held.stage.entry, held.constants.as_deref());
            of
        });
        let mut spec = RenderPipelineSpec::of(of_vertex, of_fragment, &states)
            .multisampled(drawn.raster_sample_count)
            .depth_stencil(depth_format, stencil_format);
        spec.rasterization = draw.rasterize;
        spec.alpha_to_coverage = draw.alpha_to_coverage;
        spec.amplification = (draw.amplification.len() as u32).max(1);
        // A pass of an array renders into the slice its vertex function names, which Metal takes of
        // a pipeline that states its topology's class alone.
        if draw.topology || drawn.layers.is_some() {
            spec = spec.topology_class(draw.class().map_err(stated)?);
        }
        spec.tessellation = (draw.patches.as_ref())
            .map(Patches::state)
            .transpose()
            .map_err(stated)?;
        spec.vertex_layout = layout.as_ref().map(|(attributes, layouts)| VertexLayout {
            attributes,
            layouts,
        });
        let pipeline = running.side.render_pipeline(first.library, &spec)?;
        steps.push(RenderStep::Pipeline(pipeline));
        if let Some(state) = &draw.state {
            state.steps(running.side, &mut steps)?;
        }
        for of in (draw.vertex_descriptor.iter()).flat_map(|of| &of.layouts) {
            if of.dynamic {
                steps.push(RenderStep::VertexBufferOffsetWithStride {
                    offset: 0,
                    stride: of.stride.into(),
                    index: of.buffer,
                });
            }
        }
        if let Some(patches) = &draw.patches {
            steps.extend(patches.steps(running.side)?);
            continue;
        }
        if !draw.amplification.is_empty() {
            steps.push(RenderStep::VertexAmplification(draw.amplification.clone()));
        }
        steps.push(draw.step(running.side)?);
    }
    work.push(RenderWork::Pass(pass.drawing(steps)));

    let mut read = Vec::new();
    for (at, (name, texture, format, plane)) in shown.into_iter().enumerate() {
        let texel = texel(format, plane).map_err(stated)?;
        let size = sizes.get(&at).copied().unwrap_or(drawn.size);
        let row_pitch = size[0] * texel;
        let length = (row_pitch * size[1]) as usize;
        for slice in 0..drawn.layers.unwrap_or(1) {
            let into = running.side.zeroed_buffer(length)?;
            work.push(RenderWork::ReadTexture {
                texture,
                into,
                offset: 0,
                row_pitch,
                size,
                plane,
                at: ReadAt::new(0, slice),
            });
            let name = match drawn.layers {
                Some(_) => format!("{name} slice {slice}"),
                None => name.clone(),
            };
            read.push((name, into, size, texel));
        }
    }
    let Running {
        side,
        reads,
        libraries,
        ..
    } = running;
    let mut each_sample = Vec::new();
    if let Some(bench) = libraries.get(SAMPLES).filter(|_| !sampled.is_empty()) {
        for of in &sampled {
            let pipeline = side.compute_pipeline(bench.library, of.entry)?;
            let (dispatch, into, layout) = of.read(side, pipeline, drawn)?;
            work.push(dispatch);
            each_sample.push((of.name.clone(), into, layout));
        }
    }
    let outcome = side.render(&work)?;
    if let Some(failure) = outcome.refused.iter().flatten().next() {
        return Err(failure.clone());
    }
    if let Some(error) = outcome.error {
        return Err(Failure::named("CommandBufferError", format!("{error:?}")));
    }
    let mut answers = vec![Node::leaf("status", Observed::value(outcome.status))];
    for (name, into, [width, height], texel) in read {
        let bytes = side.read_buffer(into, 0, (width * height * texel) as usize)?;
        let element = match (interpolated.get(&name), texel) {
            (Some(element), _) => *element,
            (None, 1) => Element::U8,
            (None, 2) => Element::U16,
            (None, _) => Element::U32,
        };
        let (across, pitch) = (width * texel / element.size(), width * texel);
        let layout = ByteLayout::rows(height, element, across, pitch, Gaps::Compared);
        answers.push(Node::leaf(name, Observed::bytes(bytes, layout)));
    }
    for (name, into, layout) in each_sample {
        let bytes = side.read_buffer(into, 0, (layout.rows * layout.row_pitch) as usize)?;
        answers.push(Node::leaf(name, Observed::bytes(bytes, layout)));
    }
    for (name, read) in reads {
        let observed = match read {
            Read::Buffer(buffer, [offset, length]) => answer(
                side,
                &Output::Buffer {
                    binding: 0,
                    offset,
                    length,
                },
                &[(0, buffer)],
                &[],
            )?,
            Read::Texture(output, texture, held, under) => {
                answer(side, output, &[], &[(texture, held, under)])?
            }
        };
        answers.push(Node::leaf(name, observed));
    }
    Ok(answers)
}

type Vertices = (Vec<VertexAttribute>, Vec<VertexBufferLayout>);

impl Layout {
    fn metal(&self) -> Result<Vertices, String> {
        let attributes = (self.attributes.iter()).map(|of| {
            Ok(VertexAttribute {
                index: of.index,
                format: names::vertex_format(&of.format)?,
                offset: of.offset,
                buffer: of.buffer,
            })
        });
        let layouts = (self.layouts.iter()).map(|of| {
            Ok(VertexBufferLayout {
                index: of.buffer,
                stride: match of.dynamic {
                    true => VertexStride::Dynamic,
                    false => VertexStride::Bytes(of.stride),
                },
                step: match &of.step {
                    Some(step) => names::vertex_step(step)?,
                    None => VertexStepFunction::PerVertex,
                },
                rate: 1,
            })
        });
        Ok((
            attributes.collect::<Result<_, String>>()?,
            layouts.collect::<Result<_, String>>()?,
        ))
    }
}

impl State {
    fn steps(&self, side: &mut dyn Side, steps: &mut Vec<RenderStep>) -> Answer<()> {
        let mut spec = DepthStencilDescriptor::default();
        spec.depth_write_enabled = self.depth_write;
        if let Some(compare) = &self.depth_compare {
            spec.depth_compare_function = names::compare_function(compare).map_err(stated)?;
        }
        if let Some(face) = &self.front {
            spec.front_face_stencil = face.metal().map_err(stated)?;
        }
        if let Some(face) = &self.back {
            spec.back_face_stencil = face.metal().map_err(stated)?;
        }
        steps.push(RenderStep::DepthStencilState(
            side.depth_stencil_state(&spec)?,
        ));
        steps.push(RenderStep::StencilReferences {
            front: self.front_reference,
            back: self.back_reference,
        });
        if let Some(winding) = &self.front_facing_winding {
            let winding = names::winding(winding).map_err(stated)?;
            steps.push(RenderStep::FrontFacing(winding));
        }
        if let Some(cull) = &self.cull {
            steps.push(RenderStep::Cull(names::cull_mode(cull).map_err(stated)?));
        }
        Ok(())
    }
}

impl Draw {
    fn stages(&self) -> impl Iterator<Item = &Stage> {
        self.vertex.iter().chain(&self.fragment).chain(&self.tile)
    }

    fn primitive(&self) -> Result<PrimitiveType, String> {
        names::primitive_type(self.primitive.as_deref().unwrap_or("triangle"))
    }

    /// The class of the draw's primitive.
    fn class(&self) -> Result<PrimitiveTopologyClass, String> {
        Ok(match self.primitive()? {
            PrimitiveType::Point => PrimitiveTopologyClass::Point,
            PrimitiveType::Line | PrimitiveType::LineStrip => PrimitiveTopologyClass::Line,
            PrimitiveType::Triangle | PrimitiveType::TriangleStrip => {
                PrimitiveTopologyClass::Triangle
            }
        })
    }

    fn step(&self, side: &mut dyn Side) -> Answer<RenderStep> {
        let primitive = self.primitive().map_err(stated)?;
        let Some(indices) = &self.index_buffer else {
            if self.base_vertex != 0 {
                return Err(stated("a base vertex of a draw without indices".to_owned()));
            }
            if self.base_instance != 0 {
                // The suite's direct draw has no base instance, which an indirect one states.
                let arguments: Vec<u8> = [
                    self.vertex_count,
                    self.instance_count,
                    self.vertex_start,
                    self.base_instance,
                ]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect();
                return Ok(RenderStep::DrawIndirect {
                    primitive,
                    arguments: side.buffer(&arguments)?,
                    offset: 0,
                });
            }
            return Ok(RenderStep::Draw {
                primitive,
                first: self.vertex_start,
                count: self.vertex_count,
                instances: self.instance_count,
            });
        };
        Ok(RenderStep::DrawIndexed {
            primitive,
            count: self.vertex_count,
            index_type: match indices.index_type.as_str() {
                "u16" | "uint16" => IndexType::UInt16,
                "u32" | "uint32" => IndexType::UInt32,
                other => return Err(stated(format!("no index is an {other}"))),
            },
            indices: side.buffer(&indices.bytes_b64.0)?,
            offset: indices.offset,
            instances: self.instance_count,
            base_vertex: self.base_vertex,
            base_instance: self.base_instance,
        })
    }
}

impl FixtureDraws {
    /// Append the row `named` to the last of `cases`, or to a new one where that is another's.
    pub(super) fn push(cases: &mut Vec<Self>, named: Named, text: Text) {
        match cases.last_mut() {
            Some(case) if case.rows[0].0.case == named.case => case.rows.push((named, text)),
            _ => cases.push(Self {
                rows: vec![(named, text)],
            }),
        }
    }

    fn fixture(&self) -> &'static str {
        self.rows[0].0.fixture
    }

    /// Every row, read.
    fn drawn(&self) -> Result<Vec<(Named, Drawn)>, String> {
        (self.rows.iter())
            .map(|(named, text)| {
                let drawn =
                    Drawn::of(&text.line()?).map_err(|why| format!("{}: {why}", named.row))?;
                Ok((*named, drawn))
            })
            .collect()
    }

    /// The case's functions, by their fixtures.
    fn functions(&self) -> Result<BTreeMap<&'static str, Vec<String>>, String> {
        let mut functions: BTreeMap<&'static str, Vec<String>> = BTreeMap::new();
        for (_, drawn) in self.drawn()? {
            for (fixture, entry) in drawn.functions(self.fixture()) {
                let held = functions.entry(fixture).or_default();
                if !held.contains(&entry) {
                    held.push(entry);
                }
            }
        }
        Ok(functions)
    }
}

impl Case for FixtureDraws {
    fn name(&self) -> &'static str {
        self.rows[0].0.case
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = Vec::new();
        for (fixture, entries) in self.functions()? {
            let entries: Vec<&str> = entries.iter().map(String::as_str).collect();
            shaders.extend(Fixture::new(fixture).shaders(&entries)?);
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = Vec::new();
        for fixture in self.functions()?.into_keys() {
            for mut input in Fixture::new(fixture).inputs()? {
                input.name = format!("{}:{fixture}", input.name);
                inputs.push(input);
            }
        }
        for (named, text) in &self.rows {
            let line = plain(&text.line()?)?.to_string();
            // An authored case's title may begin as an AIR text's input does.
            let name = match text {
                Text::Authored(_) => format!("row {}", named.row),
                _ => named.row.to_owned(),
            };
            inputs.push(Input::bytes(name, line.as_bytes()));
        }
        Ok(inputs)
    }

    fn allowances(&self) -> Vec<Allowance> {
        let rows = self.drawn().unwrap_or_default();
        let interpolated = rows.iter().map(|(named, drawn)| {
            (drawn.render_targets.iter()).filter_map(|target| {
                Some(Allowance::new(
                    format!("case/{}/color {}", named.row, target.index),
                    Loosening::Absolute(target.interpolated?),
                    Justification::notice(Degradation::DeviceInterpolation),
                ))
            })
        });
        (NOTICES.iter().chain(super::authored_draws::NOTICES))
            .filter(|(_, cases)| cases.contains(&self.name()))
            .map(|(kind, _)| notice_allowance(kind.code()))
            .chain(interpolated.flatten())
            .collect()
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let not_read = |why: String| Abort {
            at: self.name().to_owned(),
            failure: Failure::named("RowNotRead", why),
        };
        let mut libraries = BTreeMap::new();
        for fixture in self.functions().map_err(not_read)?.into_keys() {
            let at = format!("library {fixture}");
            let bench = Bench::at(&at, Fixture::new(fixture), side, sites)?;
            libraries.insert(fixture, bench);
        }
        for (named, drawn) in self.drawn().map_err(not_read)? {
            match run(side, &mut libraries, self.fixture(), &drawn) {
                Ok(answers) => sites.push(Node::branch(named.row, answers)),
                Err(failure) => super::programs::refused_row(sites, named.row, failure),
            }
        }
        Ok(())
    }
}

#[cfg(test)]
impl FixtureDraws {
    /// Every row states a pass the family runs, under a name of its own and of fixtures that hold
    /// the functions it names; the case's name begins with `prefix`.
    pub(super) fn states_what_runs(&self, prefix: &str) {
        assert!(self.name().starts_with(prefix), "{}", self.name());
        let mut rows = std::collections::BTreeSet::new();
        let drawn = self.drawn();
        for (named, _) in drawn.unwrap_or_else(|why| panic!("{}: {why}", self.name())) {
            assert!(rows.insert(named.row), "{named:?}");
            assert_eq!(named.fixture, self.fixture(), "{named:?}");
        }
        for (fixture, entries) in self.functions().expect("read above") {
            for text in [crate::fixture::RUNTIME_TEXT, crate::fixture::METAL_TEXT] {
                let text = Fixture::new(fixture)
                    .text(text)
                    .expect("a committed fixture");
                for entry in &entries {
                    assert!(crate::fixture::defines(&text, entry), "{fixture}: {entry}");
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::programs::{undefined_reads, with_constants};
    use super::*;
    use std::collections::BTreeSet;

    /// Every line states a pass the family runs, of fixtures that hold its entry points, and no two
    /// rows of a case or two cases share a name.
    #[test]
    fn every_line_states_a_pass_the_family_runs() {
        let mut cases = BTreeSet::new();
        for case in all() {
            assert!(
                cases.insert(case.name()),
                "{} is in two places",
                case.name()
            );
            // A case of functions a script draws is named as the other cases drawn by lot are.
            let by_lot = case.name().contains("-by-lot");
            case.states_what_runs(if by_lot { "" } else { "drawn-" });
        }
        let authored = super::super::authored_draws::all();
        cases.extend(authored.iter().map(|case| case.name()));
        for (kind, named) in NOTICES.iter().chain(super::super::authored_draws::NOTICES) {
            for case in *named {
                assert!(cases.contains(case), "{}: {case} is no case", kind.code());
            }
        }
    }

    /// No stage of a row reads a function constant its row gives no value ([`undefined_reads`]). A
    /// stage that states no constants at all is made by `newFunctionWithName:`, and Metal refuses its
    /// pipeline where it needs one.
    #[test]
    fn every_constant_a_stage_reads_has_a_value() {
        let mut held = BTreeMap::new();
        let mut left_out = Vec::new();
        for case in all() {
            for (named, drawn) in case.drawn().expect("a line of the list") {
                for stage in drawn.draws.iter().flat_map(Draw::stages) {
                    let Some(given) = stage.constants().expect("a row's constants") else {
                        continue;
                    };
                    let fixture = stage.of(case.fixture());
                    let decoded = (held.entry(fixture))
                        .or_insert_with(|| with_constants(Fixture::new(fixture)));
                    let Some(library) = decoded else { continue };
                    let reads = undefined_reads(library, &stage.entry, &given);
                    if !reads.is_empty() {
                        left_out.push(format!("{named:?}, {}: {reads:?}", stage.entry));
                    }
                }
            }
        }
        assert!(left_out.is_empty(), "{}", left_out.join("\n"));
    }

    /// The cases that upload 32-bit float depths, and no others, declare the upload's notice, which
    /// a device without an unrestricted depth range alone announces.
    #[test]
    fn a_case_that_uploads_a_float_depth_declares_its_notice() {
        fn uploads(value: &Value) -> bool {
            match value {
                Value::Object(of) => {
                    let depth = of.get("format").and_then(Value::as_str);
                    depth.is_some_and(|f| f.starts_with("depth32_float")) && of.contains_key("f32")
                        || of.values().any(uploads)
                }
                Value::Array(of) => of.iter().any(uploads),
                _ => false,
            }
        }
        let uploading: BTreeSet<String> = (LIST.lines())
            .map(|line| serde_json::from_str::<Value>(line).expect("a line of JSON"))
            .filter(uploads)
            .map(|line| line["case"].as_str().expect("a case").to_owned())
            .collect();
        let declared = (NOTICES.iter())
            .find(|(kind, _)| *kind == Degradation::RestrictedDepthUpload)
            .map(|(_, cases)| cases.iter().map(|&case| case.to_owned()).collect());
        assert_eq!(declared, Some(uploading));
    }
}
