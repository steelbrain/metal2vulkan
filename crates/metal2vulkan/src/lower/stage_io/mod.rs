//! `lower::stage_io`: vertex fetch, varyings, stage builtins, fragment inputs and outputs.
//!
//! A kernel has no stage interface beyond its dispatch builtins (`lower::dispatch`), so
//! [`plan_entry`] accepts it without outputs. Its `[[stage_in]]` attributes are fetched at entry
//! like pulled vertex attributes, under its compute pipeline's stage-input descriptor, and its
//! `[[grid_origin]]` and `[[grid_size]]` read the stage-in region (its `stage_in` module).
//!
//! For vertex and fragment functions this family plans one Vulkan interface object per stage
//! input or output ([`IoObject`], planned in its `plan` module) and links every used parameter and every output to
//! one ([`Link`]):
//!
//! - User interface variables (vertex attributes, varyings, color outputs) carry a relocatable
//!   `Location` keyed by a [`VaryingKey`] whose role the artifact states
//!   ([`crate::pipeline::stage_io::StageIo`]); link numbers them. Every one is 32-bit: integers are
//!   declared `uint` (held zero-extended), narrow floats `float` (held widened), a `half` color
//!   output among them. An integer color output to a signed-integer attachment
//!   (`LoweringInputs::signed_color_attachments`) is declared `int` and stored by `OpBitcast`, a
//!   narrow one sign-extended.
//! - Builtins map one to one (`vertex_id` → `VertexIndex`, `[[position]]` → `Position` /
//!   `FragCoord`, ...), each checked against the profile feature its capability needs. A fragment
//!   `PrimitiveId`, `Layer`, or `ViewportIndex` input is declared through the first of its
//!   enabling capabilities the profile enables (`requirements::builtin_enablers`);
//!   `[[barycentric_coord]]` reads `BaryCoordKHR` or `BaryCoordNoPerspKHR`, a `float` or `float2`
//!   its leading lanes, a `float3` its first two lanes and `1 - (x + y)` of them as the third,
//!   Metal's third weight. On a device without `fragmentShaderBarycentric` it is refused needing
//!   the feature.
//! - On a device that enables neither of `PrimitiveId`'s capabilities (`geometryShader`,
//!   `tessellationShader`), `[[primitive_id]]` reads a flat `uint` varying (`IoRole::PrimitiveId`)
//!   that no plain vertex function writes, so a pipeline of the two is refused
//!   `NotImplemented(PrimitiveId)`. Behind a post-tessellation vertex function every device reads
//!   it from that varying, which the function, compiled under
//!   `LoweringInputs::primitive_id_varying`, writes at each return: the patch's position in its
//!   draw ([`store_primitive_id`]).
//! - A `bool` varying (a vertex output or a fragment input) is a flat `uint` variable: written as
//!   1 or 0, read as `!= 0`. A `bool` attribute is the lowest bit of the integer its format holds.
//! - Vertex amplification: `[[amplification_id]]` is `ViewIndex` (the consumer's view mask makes
//!   view `a` amplification `a`; without multiview both are 0), `[[amplification_count]]` the
//!   `SpecKey::AmplificationCount` constant (default 1), and a `[[shared]]` output (`air.shared`)
//!   is stored like any other: each view computes it again. A vertex function that writes
//!   `[[render_target_array_index]]` is never drawn amplified in views (a multiview pipeline cannot
//!   declare `Layer`), so its `[[amplification_id]]` is 0, not `ViewIndex`: SPIRV-Cross gives a
//!   vertex function that reads `ViewIndex` a second `[[render_target_array_index]]` output, which
//!   Metal refuses.
//! - A vertex function's `[[render_target_array_index]]` selects a slice only in a render pass of
//!   at least two layers. The function depends on the pass's length
//!   (`PushField::RenderTargetArrayLength`) and stores `Layer` as `index < length ? index : 0`, as
//!   Metal renders the pass's first layer for an index at or past it (Metal probes on an M4), where
//!   Vulkan leaves the layer undefined; in a pass of at most one layer every index renders slice 0.
//!   Metal's fragment function reads the index as written, so the vertex function also writes it to
//!   a flat `uint` varying (`IoRole::RenderTargetArrayIndex`), which a fragment function compiled
//!   under `LoweringInputs::render_target_array_index_varying` reads as its
//!   `[[render_target_array_index]]`; any other fragment function reads `Layer` (0 when no stage
//!   writes it).
//! - A vertex function's `[[viewport_array_index]]` selects a viewport only below the draw's
//!   viewport count (`setViewports:count:`): Metal draws an index at or past it through viewport 0
//!   (Metal probes on the M3 Max and an M4), where Vulkan leaves the viewport undefined. The
//!   function depends on the count (`PushField::ViewportCount`) and stores `ViewportIndex` as
//!   `index < count ? index : 0`. Metal's fragment function reads the index as written, so the
//!   vertex function also writes it to a flat `uint` varying (`IoRole::ViewportIndex`), which a
//!   fragment function compiled under `LoweringInputs::viewport_index_varying` reads as its
//!   `[[viewport_array_index]]`; any other fragment function reads `ViewportIndex` (0 when no stage
//!   writes it).
//! - A vertex function stores `Layer` or `ViewportIndex` as it writes the index, where the device
//!   stores the builtin from a vertex function (`shaderOutputLayer`, `shaderOutputViewportIndex`);
//!   on a device without the output it is refused needing it (`plan::index_store`). Metal requires
//!   the same value at every vertex of a primitive, and Vulkan the same of `Layer` and
//!   `ViewportIndex` (VUID-VkPipelineShaderStageCreateInfo-stage-02596 and -02597); where a
//!   function breaks that, Metal gives no answer, and the slice or viewport is the device's choice.
//!   An index the function declares and never writes (`undef` or `poison` at every return,
//!   [`returns_undefined`]) has no value in Metal; it is stored as 0, the same at every vertex
//!   (`PlannedOutput::unwritten`). On a device without `multiViewport` a draw has one viewport, so
//!   every index selects viewport 0 and no `ViewportIndex` is stored at all: the raw varying alone.
//!   A fragment function that reads an index no stage can have written (no varying input names it,
//!   and the device declares neither builtin) reads 0, Metal's value with no vertex write
//!   (`StageIo::zero_indices`).
//!
//! Reading an input ([`param_value`]) loads the variable and brings it to the parameter's lowered
//! representation: a narrow integer is masked to its width (a signed-integer attribute format
//! sign-extends), a `half` is rounded to the format (an interpolated or fetched `float` is not a
//! `half` value). Writing outputs ([`emit_return`]) takes the returned value (the output itself,
//! or a struct with one member per output) apart and stores each part. A vertex function without
//! a point-size output writes `PointSize = 1.0`; one with it stores a size past Metal's largest
//! point, 511 pixels, as 511 ([`metal_point_size`]), where a Vulkan device clamps only to its own
//! `pointSizeRange`. Fragment functions declare `OriginUpperLeft` (Vulkan's only origin; the
//! consumer flips y with a negative viewport) and their depth and stencil modes.
//!
//! A vertex function's position is decorated `Invariant`, `[[invariant]]` in Metal or not: every
//! pipeline that draws a vertex function computes its position the same way, so a draw run
//! through more than one variant of its pipeline (each color group's) rasterizes the same
//! positions in each.
//!
//! A fragment function compiled for a render pipeline that rasterizes more than one sample
//! (`LoweringInputs::multisampled`) reads what Metal reads at the pixel center in every invocation
//! there ([`Source::PixelCenter`]): `[[position]]`'s x and y as `floor(FragCoord.xy) + 0.5`, and,
//! where the profile has interpolation functions (`sampleRateShading`, and on a portability-subset
//! device `shaderSampleRateInterpolationFunctions`) whose offset reads from the pixel center
//! (`VkProperty::InterpolateAtOffsetCentered`), each center-sampled float varying through
//! `InterpolateAtOffset` at offset 0. Its interface records both, and whether it may read
//! `[[position]]`'s z or w, which have no such form (`StageIo::{multisampled, varyings_at_pixel,
//! position_depth}`): those read where Vulkan evaluates them, a sample's under sample shading, and
//! the compile layer notes `PrecisionNote::MultisamplePosition`; link refuses a center varying a
//! sample-rate invocation would read elsewhere.
//!
//! A pulled vertex attribute (`VertexFetch::Pulled`) has no interface variable: its value is
//! fetched from its source buffer once, in the function's first block before any instruction of the
//! body ([`emit_entry`]), through the slot the access family chose for that buffer
//! (`access::pulled`), and every use reads that value. Metal's attribute is an input fetched before
//! the body runs, so no write of the body, through any pointer to the source buffer's memory,
//! changes it.
//!
//! A color output in a raster order group is stored like any other: the fragment family runs the
//! whole body inside the interlock.
//!
//! An `interpolant` fragment input (Metal's pull-model interpolation) is a float varying of its
//! form and perspective, which only its interpolation functions read ([`Source::Interpolant`],
//! [`interpolate`]): `interpolate_at_center` as a center varying is read (through its pixel-center
//! form where one is), `interpolate_at_centroid`, `_sample` and `_offset` through `GLSL.std.450`'s
//! `InterpolateAtCentroid`, `InterpolateAtSample` (the index masked to the pipeline's sample count,
//! as Metal reads sample `i mod n`; under `LoweringInputs::placed_samples` an
//! `InterpolateAtOffset` at that sample's pushed position, [`at_sample`]) and
//! `InterpolateAtOffset` (the offset, which Metal measures
//! from the pixel's corner at any distance, moved to the device's origin and clamped to its range:
//! `PrecisionNote::DeviceInterpolationOffset`). `lower::fragment`'s `interpolate` states Metal's
//! measured answers.
//!
//! Refused as `NotImplemented`: array varyings, an `interpolant` used other than as the operand of
//! its interpolation functions (one chosen at run time), and a fragment position sampled other than
//! at the pixel center. A 64-bit interface value is invalid input. A post-tessellation vertex
//! function's inputs are `lower::tessellation`'s; its outputs are planned here.
//!
//! Its hooks into `select` and `lower::emit`: the entry ([`plan_entry`], [`finish`]), stage-IO
//! parameters ([`select_param`], [`param_value`]), the work before the body ([`emit_entry`]), the
//! entry's returned value ([`select_return`], [`emit_return`]; `fragment::emit_return` then ends
//! the function), and the interface variables and execution modes ([`declare`]).

pub(crate) mod color_write;
pub(crate) mod extended_color;
pub(crate) mod extended_unorm_color;
pub mod fetch;
mod plan;
pub mod record;
pub(crate) mod stage_in;
pub(crate) mod word_color;

use std::collections::{BTreeMap, BTreeSet};

use crate::air::abi::{Builtin, ParamBinding, ParamRole};
use crate::air::ir::{ArgIdx, InstId, Value, ValueId};
use crate::error::{Error, StageIoCause, Unsupported};
use crate::lower::arith::{narrow, ops, FloatFmt, Form, Held};
use crate::lower::emit::EmitCx;
use crate::lower::select::{Plan, SelectCx};
use crate::pipeline::interface::PushLoc;
use crate::pipeline::stage_io::{IoNumeric, StageIo};
use crate::pipeline::sym::{PushField, SpecKey, Stage, VaryingKey};
use crate::spirv::builder::constructs::{ArmEnd, ArmFn, KillForm};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{GlobalId, TypeId, Value as SValue};
use crate::spirv::ir::{
    BinOp, ConstBits, ConvOp, ExecMode, IoDecor, IoDir, MemAccess, StorageClass, Type as SType,
};

pub(crate) use plan::{
    draw_bases_enabled, index_form, note_device_point_size, reads_at_a_sample,
    stencil_export_refused, view_index_enabled,
};
pub use plan::{Link, Place, Shape};

/// The stage interface's refusal of the structure `cause` names.
fn refuse(cause: StageIoCause) -> Error {
    Unsupported::stage_io(cause).into()
}

/// A Vulkan interface object of the stage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IoObject {
    /// A user variable: `Location` relocated by `key`.
    User {
        key: VaryingKey,
        dir: IoDir,
        /// `components` lanes of `float`, `uint`, or (a color output to a signed-integer
        /// attachment) `int`.
        numeric: IoNumeric,
        components: u8,
        deco: IoDecor,
    },
    /// A builtin variable.
    Builtin {
        builtin: crate::spv::BuiltIn,
        dir: IoDir,
        shape: Shape,
        /// The enabling capability chosen among the builtin's alternatives
        /// (`requirements::builtin_enablers`); `None` for a builtin without any.
        enabler: Option<crate::spv::Capability>,
    },
}

/// Where a used stage-IO parameter's value comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Source {
    /// An interface variable (a builtin, a fixed-function attribute, a varying).
    Io(Link),
    /// An interface variable read at the pixel center whatever samples the invocation shades, as
    /// Metal reads it in every invocation of a multisampled pipeline
    /// (`LoweringInputs::multisampled`): `FragCoord` with x and y `floor(..) + 0.5`, or a
    /// center-sampled float varying through `InterpolateAtOffset` at offset 0, which
    /// `GLSL.std.450` defines as the center of the pixel.
    PixelCenter(Link),
    /// A pulled vertex attribute, fetched from its source buffer once at entry.
    Pulled(fetch::PulledRead),
    /// `[[sample_id]]` of a function looping over its covered samples, into an integer of this
    /// form: the sample of the loop's pass, the fragment family's `loop_sample`.
    LoopSample(Form),
    /// A sample-qualified float varying of a function looping over its covered samples: the
    /// variable, declared without `Sample`, interpolated at the loop's pass's sample
    /// ([`at_sample`]).
    AtLoopSample(Link),
    /// `[[amplification_count]]` into an integer of this form: the `SpecKey::AmplificationCount`
    /// specialization constant.
    AmplificationCount(Form),
    /// `[[amplification_id]]` of a vertex function that writes its render target slice, which is
    /// never drawn amplified: 0, an integer of this form.
    Unamplified(Form),
    /// A fragment function's stage input its pipeline's linking drops and no vertex output writes
    /// (`LoweringInputs::absent_varyings`): zero of this lowered form, no interface variable.
    Absent(Form),
    /// A kernel's `[[grid_origin]]` (`size` false) or `[[grid_size]]` (`size` true): the
    /// stage-in region's, at `PushField::StageInRegionAddress`, projected like a dispatch builtin.
    StageInRegion {
        size: bool,
        projection: crate::lower::dispatch::Projection,
        form: Form,
    },
    /// A `float` or `half` varying the fragment function reads flat because its vertex function
    /// writes it the same at every vertex of a primitive (`LoweringInputs::uniform_varyings`):
    /// the variable, declared `Flat`, read as Metal's interpolation returns such a value
    /// ([`metal_interpolated_constant`]).
    Uniform(Link),
    /// An `interpolant` (Metal's pull-model interpolation): the variable, which has no value of
    /// its own and which only the interpolation functions read ([`interpolate`]);
    /// `interpolate_at_center` through its pixel-center form where `at_pixel`
    /// ([`Source::PixelCenter`]'s), else as it is. One its mesh function writes per primitive is
    /// `flat`: every function reads the variable as it is.
    Interpolant {
        link: Link,
        at_pixel: bool,
        flat: bool,
    },
}

/// One used stage-IO parameter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedParam {
    /// The LLVM parameter index.
    pub param: u32,
    pub source: Source,
}

/// The shape of an entry's returned value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Returned {
    /// `void`: the entry has no outputs.
    #[default]
    Void,
    /// The entry returns its single output itself.
    Value,
    /// A struct with one field per decoded output (a single output may also come as a
    /// one-field struct).
    Struct,
}

impl Returned {
    /// Field `field` of the returned value `x`: the value itself where the entry returns no struct.
    fn field(self, fb: &mut FunctionBuilder<'_>, x: SValue, field: u32) -> BResult<SValue> {
        match self {
            Returned::Struct => fb.composite_extract(x, &[field]),
            Returned::Value | Returned::Void => Ok(x),
        }
    }
}

/// One output the entry stores: the returned value's field that holds it and its interface
/// object. A gated-off output's field has none.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PlannedOutput {
    /// The field of a returned struct ([`Returned::Struct`]); 0 for a returned value itself.
    pub field: u32,
    pub link: Link,
    /// The count push field the part is stored below, and 0 where it is at or past it: a vertex
    /// function's `ViewportIndex` below `PushField::ViewportCount`, its `Layer` below
    /// `PushField::RenderTargetArrayLength`.
    pub below: Option<PushField>,
    /// The color attachment a fragment function's output of dual-source index 0 writes, whose
    /// lanes [`StageIoPlan::rounded`] may round.
    pub color: Option<u32>,
    /// A fragment function's color output, of either dual-source index, to an attachment held
    /// with its channels rotated (`ColorForm::Rotated`): its four lanes are stored
    /// rotated (`metal::format::to_rotated_image`), after their conversion.
    pub rotated: bool,
    /// A [`rotated`](Self::rotated) output to an attachment whose image holds Metal's alpha in
    /// red (`ColorForm::Rotated::alpha_in_red`): the image's alpha lane holds Metal's alpha
    /// too, not Metal's blue, so alpha to coverage reads Metal's alpha (the image keeps only its
    /// red).
    pub alpha_red: bool,
    /// A fragment function's color output, of either dual-source index, to an attachment held
    /// in its RGBA twin (`ColorForm::XChannel`): its fourth channel is its green one, so the store
    /// writes X as the bits of the green field, as Metal's does.
    pub x_channel: bool,
    /// A fragment function's first output to color 0, whose alpha Metal's alpha to one replaces
    /// before the function converts, rotates or blends it (`LoweringInputs::opaque_color`).
    pub opaque: bool,
    /// A vertex function's viewport or render target slice index it never writes
    /// ([`returns_undefined`]): the part is 0, the index Metal gives no value, so `Layer` and
    /// `ViewportIndex` hold the same value at every vertex of a primitive, as Vulkan asks
    /// (VUID-VkPipelineShaderStageCreateInfo-stage-02596 and -02597).
    pub unwritten: bool,
}

/// The `ViewportIndex` a vertex function compiled under `LoweringInputs::region_viewports` stores:
/// interface objects `draw_index`, the `DrawIndex` input, and `viewport`, the `ViewportIndex`
/// output.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RegionViewport {
    pub draw_index: usize,
    pub viewport: usize,
}

/// The private alpha test a fragment function compiled under `LoweringInputs::alpha_test` runs
/// at each return ([`alpha_test`]): the returned field of its color 0, four `float` lanes (a
/// `half` output held widened), and the comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AlphaTest {
    /// The field of a returned struct ([`Returned::Struct`]); 0 for a returned value itself.
    pub field: u32,
    pub function: crate::metal::CompareFunction,
}

/// The stage-IO part of the per-function plan (`select::FamilyPlans`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StageIoPlan {
    /// Every interface object, in declaration order.
    pub objects: Vec<IoObject>,
    /// Every used stage-IO parameter.
    pub params: Vec<PlannedParam>,
    /// One per output of the specialized entry, in output order (a gated-off output is not
    /// one); a vertex function's `[[viewport_array_index]]` is two, its `ViewportIndex` and then
    /// the raw varying, and its `[[render_target_array_index]]` two, its `Layer` and then the raw
    /// varying.
    pub outputs: Vec<PlannedOutput>,
    /// A vertex function compiled under `LoweringInputs::region_viewports` that returns outputs:
    /// its `DrawIndex` input, which it stores to its `ViewportIndex` output at every return.
    pub region_viewport: Option<RegionViewport>,
    /// A vertex function compiled under `LoweringInputs::indirect_range`: its test of its command
    /// against the execution range in its first block ([`emit_draw_entry`]), and its `Position`
    /// object, where it returns one, which an invocation outside the range stores outside every
    /// clip volume before it returns.
    pub indirect_range: Option<Option<usize>>,
    /// The buffers whose stride is the command's (`LoweringInputs::command_strides`,
    /// [`record::strides`]).
    pub command_strides: BTreeSet<u32>,
    /// A function compiled under `LoweringInputs::indirect_records`: what it reads of its command's
    /// record ([`record`]).
    pub record: Option<record::CommandRecord>,
    /// The varying objects a vertex function compiled under `LoweringInputs::widened_varyings`
    /// declares wider than it writes them: [`store`] writes the value's lanes and 0 in every lane
    /// past them.
    pub widened: BTreeSet<usize>,
    /// The shape of the returned value.
    pub returned: Returned,
    /// The `PointSize` object a vertex function without a point-size output writes 1.0 to.
    pub point_size_default: Option<usize>,
    /// The `Position` object of a vertex function, decorated `Invariant`.
    pub invariant: Option<usize>,
    /// The entry's execution modes (fragment origin, early tests, depth and stencil modes).
    pub modes: Vec<ExecMode>,
    /// The artifact's stage-IO interface.
    pub interface: StageIo,
    /// The Metal buffer indices pulled attributes read, a kernel's stage-in attributes and index
    /// buffer included. Their slots are the access family's (`access::pulled`).
    pub buffers: BTreeSet<u32>,
    /// Whether a kernel's stage-in attribute steps by thread position in the grid, which the
    /// dispatch family then derives (`dispatch::plan_kernel`).
    pub reads_grid_position: bool,
    /// The lanes of each color attachment's output a fragment function rounds itself
    /// (`color_write`), through an output variable: each by its rule, a
    /// half-float channel's under `TextureWriteRoundingMode::NearestEven`.
    pub rounded: BTreeMap<u32, [Option<crate::pipeline::lower_inputs::ChannelWrite>; 4]>,
    /// The extended-range color attachments whose `float` or `half` output each return stores
    /// as the raw texel Metal stores (`extended_color::encode`), with the form each is held in
    /// (and, a bfloat one's rounding).
    pub extended: BTreeMap<u32, crate::pipeline::lower_inputs::ExtendedRangeColor>,
    /// The `BGR10_XR` and `BGRA10_XR` attachments whose `float` or `half` output each return
    /// stores as the codes' fractions, or the corrected source of their blend
    /// (`extended_unorm_color::encode`).
    pub extended_unorm: BTreeMap<u32, crate::pipeline::lower_inputs::ExtendedUnormColor>,
    /// The attachments of `extended_unorm` whose blend the function computes on the profile
    /// (`pipeline::extended_blend::takes_shader_blend`), which `extended_unorm_color::encode`
    /// stores as the code of the blend's result.
    pub shader_blends: BTreeMap<u32, crate::pipeline::extended_blend::ShaderBlend>,
    /// Those of `shader_blends` whose color equation reads the destination alpha an
    /// `RGB10A8_2P_XR10` attachment's alpha plane holds
    /// (`pipeline::extended_blend::reads_alpha_plane`), with where it reads it.
    pub blended_planes: BTreeMap<u32, crate::lower::fragment::AlphaPlane>,
    /// The word attachments whose `float` or `half` output each return stores as the word Metal
    /// stores (`word_color::encode`), with each word's layout.
    pub words_written: BTreeMap<u32, crate::metal::format::WordAttachment>,
    /// A fragment function's depth output, its `FragDepth` object: each return drops a positive
    /// NaN stored there, as Metal's depth test does (`drop_nan_depth`).
    pub depth: Option<usize>,
    /// A vertex function compiled under `LoweringInputs::depth_range_fold` that stores its
    /// position: the fold each return applies to it (`fold_depth_range`).
    pub depth_fold: Option<DepthFold>,
    /// The `Position` object of a vertex function compiled under `LoweringInputs::viewport_fold`:
    /// each return stores its x and y through the draw's viewport map (`fold_viewport`).
    pub viewport_fold: Option<usize>,
    /// Under `LoweringInputs::depth_range_fold`, the function's own `ClipDistance` object and
    /// how many of its elements the function writes, the fold's two following them.
    pub own_clip: Option<(usize, u32)>,
    /// The render pipeline's private masks a fragment function applies itself
    /// (`LoweringInputs::sample_mask`), which each return ANDs into the function's own
    /// `[[sample_mask]]` output or stores as it.
    pub private_mask: Option<PrivateMask>,
    /// The function's returns store the `SampleMask` output: its own mask, or the private one. False
    /// where the output is the loop's over the covered samples alone (`fragment::coverage`).
    pub stores_sample_mask: bool,
    /// The render pipeline's private alpha test the fragment function runs at each return
    /// (`LoweringInputs::alpha_test`).
    pub alpha_test: Option<AlphaTest>,
    /// A fragment function's `[[stencil]]` output on a device without stencil export
    /// (`RuntimeFact::StencilBitDraws`): the field of a returned struct (0 for a returned value
    /// itself) whose bit `PushField::StencilBit` each return tests ([`stencil_bit`]).
    pub stencil_bits: Option<u32>,
    /// A fragment function's `[[stencil]]` output on a device without stencil export that goes to a
    /// color location (`RuntimeFact::StencilValues`): exactly one of this and `stencil_bits`.
    pub stencil_value: Option<StencilValue>,
    /// The second outputs a fragment function writes for attachments held with their channels
    /// rotated (`HeldColor::factors`), each beside its first output there.
    pub rotated_seconds: Vec<RotatedSecond>,
    /// The alpha planes a fragment function writes for its `RGB10A8_2P_XR10` attachments
    /// (`ExtendedUnormColor::plane`), each beside its first output there.
    pub alpha_planes: Vec<AlphaPlane>,
    /// By object, the interpolants a fragment function reads at a run-time sample index where
    /// some of the quad may have left, and the most samples a pipeline of the device may have:
    /// the entry reads each at every sample into its `Private` array
    /// ([`read_interpolants_at_every_sample`]), and each such read takes its element
    /// ([`interpolate_at_every_sample`]).
    pub every_sample: BTreeMap<usize, u32>,
    /// A fragment function compiled under `LoweringInputs::placed_samples` that interpolates at a
    /// sample: each such read is at the position the consumer pushes for the sample
    /// ([`at_sample`]).
    pub placed_samples: bool,
    /// By object, the interpolants a fragment function reads at an offset where some of the quad
    /// may have left ([`InterpolantAt::Plane`]), and whether each is interpolated with
    /// perspective: the entry reads their planes ([`read_planes`]).
    pub planes: BTreeMap<usize, bool>,
    /// The `FragCoord` input's object, whose `w` is the divisor of `planes`' perspective ones.
    pub plane_coord: Option<usize>,
    /// The `IoRole::PrimitiveId` varying's object, to which a post-tessellation vertex function
    /// compiled under `LoweringInputs::primitive_id_varying` writes the patch's position in its
    /// draw at each return ([`store_primitive_id`]).
    pub primitive_id: Option<usize>,
}

/// The second output (`[[color(n), index(1)]]`) a fragment function writes for an attachment held
/// with its channels rotated (`HeldColor::factors`): beside its first output there,
/// the returned value's field `field` (0 for a returned value itself), whose channels or
/// constants `lanes` copies into the image's channels, in the object of `link` and its form.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RotatedSecond {
    pub field: u32,
    /// The first output's alpha is one ([`PlannedOutput::opaque`]).
    pub opaque: bool,
    pub link: Link,
    pub lanes: [crate::pipeline::lower_inputs::FactorLane; 4],
}

/// How a plan takes a fragment function's `[[stencil]]` output on a device without stencil export,
/// where the function writes no color and each of its returns can kill the fragment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StencilForm {
    /// Its draws are repeated for each stencil bit (`RuntimeFact::StencilBitDraws`).
    ByBits,
    /// The value goes to a color location (`RuntimeFact::StencilValues`), as any other such
    /// function's does: this one writes memory, as its module drawn by bits showed, so a repeated
    /// draw would write it again.
    AtColor,
}

/// The color output a fragment function's `[[stencil]]` output goes to on a device without stencil
/// export (`RuntimeFact::StencilValues`): the field of a returned struct (0 for a returned value
/// itself), whose low 8 bits each return stores in the object of `link`, four `float`s, as
/// `PushField::StencilFaces` says of the face the built-in object `front` reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StencilValue {
    pub field: u32,
    pub front: usize,
    pub link: Link,
}

/// The output a fragment function writes to an `RGB10A8_2P_XR10` attachment's alpha plane, a color
/// attachment of its own at Vulkan's place `e.plane` (`ExtendedUnormColor::plane`): beside its
/// first output there, the returned value's field `field` (0 for a returned value itself), whose
/// alpha `extended_unorm_color::plane_value` stores in every lane of the object of `link`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AlphaPlane {
    pub field: u32,
    /// The first output's alpha is one ([`PlannedOutput::opaque`]).
    pub opaque: bool,
    pub form: crate::lower::arith::Form,
    pub link: Link,
    pub e: crate::pipeline::lower_inputs::ExtendedUnormColor,
}

/// How a vertex function compiled under `LoweringInputs::depth_range_fold` stores its position
/// (`fold_depth_range`): its `Position` object, whose z each return stores as
/// `znear * w + (zfar - znear) * z` (`PushField::DepthRangeFold`), and its `ClipDistance` object,
/// whose elements `first` and `first + 1` it stores `z` and `w - z` to, of the z it returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DepthFold {
    pub position: usize,
    pub clip: usize,
    pub first: u32,
}

impl StageIoPlan {
    /// The index of an object equal to `o`, adding it when there is none.
    fn object(&mut self, o: IoObject) -> usize {
        match self.objects.iter().position(|x| *x == o) {
            Some(i) => i,
            None => {
                self.objects.push(o);
                self.objects.len() - 1
            }
        }
    }
}

/// The stage interface's module-scope objects: one global per planned object.
#[derive(Clone, Debug, Default)]
pub struct Declared {
    pub globals: Vec<GlobalId>,
    /// By object, the `Private` array a sample-qualified varying of a function looping over its
    /// covered samples is read into at every sample before the loop, where the driver's
    /// interpolation needs the whole quad ([`read_at_every_sample`]), or an interpolant read at a
    /// run-time sample index where some of the quad may have left is read into at the entry
    /// ([`read_interpolants_at_every_sample`]).
    pub at_samples: BTreeMap<usize, GlobalId>,
    /// By object, the `Private` array of three an interpolant's plane is read into at the entry
    /// ([`read_planes`]).
    pub planes: BTreeMap<usize, GlobalId>,
    /// The `Private` array of three `f32`s the plane of `1 / w` is read into there.
    pub plane_w: Option<GlobalId>,
}

/// Plan the entry's stage interface: its outputs and execution modes. A kernel has none (and a
/// kernel with outputs is refused); a post-tessellation vertex function's outputs are a vertex
/// function's (its inputs are `lower::tessellation`'s). `stencil` is the form of a `[[stencil]]`
/// output on a device without stencil export, where the function may take either.
pub fn plan_entry(cx: &mut SelectCx<'_>, stencil: StencilForm) -> Result<(), Error> {
    match cx.stage {
        // An object or mesh function returns nothing; a mesh function's outputs are its mesh
        // handle's.
        Stage::Kernel | Stage::Object | Stage::Mesh if cx.entry.ep.outputs.is_empty() => Ok(()),
        // The AIR ABI refuses an output of these stages (`AbiError::SignatureMismatch`).
        Stage::Kernel | Stage::Object | Stage::Mesh => {
            Err(cx.invariant("an output of a kernel, object or mesh function"))
        }
        Stage::Vertex | Stage::Fragment => plan::entry(cx, stencil),
    }
}

/// Plan a used stage-IO parameter (`stage_in`, vertex and fragment inputs, patch inputs) or a
/// builtin of a vertex or fragment entry.
pub fn select_param(cx: &mut SelectCx<'_>, b: &ParamBinding) -> Result<(), Error> {
    match (&b.role, cx.stage) {
        (ParamRole::StageIn { location }, Stage::Kernel) => stage_in::param(cx, b, location),
        (ParamRole::Builtin(Builtin::StageInGridOrigin), Stage::Kernel) => {
            stage_in::region_param(cx, b, false)
        }
        (ParamRole::Builtin(Builtin::StageInGridSize), Stage::Kernel) => {
            stage_in::region_param(cx, b, true)
        }
        (ParamRole::StageIn { .. }, _) => {
            Err(cx.invariant("a stage-in parameter outside a kernel"))
        }
        // An object or mesh function's amplification is a render stage's.
        (
            ParamRole::Builtin(Builtin::AmplificationId | Builtin::AmplificationCount),
            Stage::Object | Stage::Mesh,
        ) => plan::param(cx, b),
        // Their other builtins are `lower::dispatch`'s, and the AIR ABI refuses a vertex, fragment
        // or patch input in them (`AbiError::UnknownKey`).
        (_, Stage::Kernel | Stage::Object | Stage::Mesh) => Err(cx.invariant(
            "a stage input or builtin of a kernel, object or mesh function routed to stage IO",
        )),
        _ => plan::param(cx, b),
    }
}

/// Check the entry's return at instruction `at`, of value `v` when the entry returns one (its
/// stage outputs): its type is the one [`plan_entry`] planned the outputs from. A value whose
/// every output is gated off is stored nowhere.
pub fn select_return(cx: &mut SelectCx<'_>, _at: InstId, v: Option<Value>) -> Result<(), Error> {
    let void = cx.families.stage_io.returned == Returned::Void;
    match v {
        None if void => Ok(()),
        None => Err(cx.invariant("an entry with outputs returns no value")),
        Some(_) if void => Err(cx.invariant("an entry without outputs returns a value")),
        Some(_) if cx.families.stage_io.outputs.is_empty() => Ok(()),
        Some(v) => {
            let ty = cx
                .value_ty(v)
                .ok_or_else(|| cx.invariant("a returned value without a type"))?;
            // The representation the planned outputs take apart must be the value's.
            cx.lowered_repr(v, ty).map(|_| ())
        }
    }
}

/// Whether every value the entry returns holds output field `field` (the whole value where it
/// returns no struct) as a constant none of whose lanes is a NaN (`texture::holds_no_nan`): a
/// field built by an insertion of such a constant into the returned struct, or a member of a
/// constant struct. The output then stores no NaN, so no device's encoding of one can show. Any
/// other value may hold one, and so may an entry that returns none.
pub(crate) fn returns_no_nan(cx: &SelectCx<'_>, field: u32) -> bool {
    returns_every(
        cx.entry,
        field,
        |m| matches!(m, Some(Member::Held(v)) if crate::lower::texture::holds_no_nan(cx, v)),
    )
}

/// Whether entry `e` writes no value to output field `field` (the whole value where it returns no
/// struct) at any return: every value it returns holds the field as `undef` or `poison`
/// ([`Member::Undefined`]). Metal gives such an output no value.
pub(crate) fn returns_undefined(e: &crate::air::Entry, field: u32) -> bool {
    returns_every(e, field, |m| matches!(m, Some(Member::Undefined)))
}

/// What a value an entry returns holds as one output field ([`returned_member`]).
enum Member {
    /// A value: the one an insertion into the returned struct writes there, or a member of a
    /// constant struct.
    Held(Value),
    /// No value: an `undef` or `poison` constant inserted there, a member of one, or a member of
    /// one no insertion writes.
    Undefined,
}

/// Whether entry `e`'s function returns a struct.
fn returns_struct(e: &crate::air::Entry) -> bool {
    use crate::air::ir::Type;
    let types = e.module.types();
    e.module
        .func(e.func)
        .and_then(|f| match types.get(f.ty) {
            Some(Type::Function { ret, .. }) => types.get(*ret),
            _ => None,
        })
        .is_some_and(|t| matches!(t, Type::Struct { .. }))
}

/// Whether entry `e` returns at least one value and every value it returns holds output field
/// `field` as `holds` accepts ([`returned_member`]; `None` where its insertions or its constant
/// do not state it).
fn returns_every(
    e: &crate::air::Entry,
    field: u32,
    holds: impl Fn(Option<Member>) -> bool,
) -> bool {
    use crate::air::ir::InstKind;
    let Some(func) = e.module.func(e.func) else {
        return false;
    };
    let Some(body) = func.body.as_ref() else {
        return false;
    };
    let returns_struct = returns_struct(e);
    let mut returns = 0;
    for inst in body.insts.values() {
        let InstKind::Ret(returned) = &inst.kind else {
            continue;
        };
        let member = (*returned).and_then(|v| returned_member(e, body, returns_struct, v, field));
        if !holds(member) {
            return false;
        }
        returns += 1;
    }
    returns > 0
}

/// What field `field` of value `v` that entry `e` (whose body is `body`, returning a struct where
/// `returns_struct`) returns holds, where its insertions or its constant state it: `None` for a
/// field written in part, or computed by any other instruction.
fn returned_member(
    e: &crate::air::Entry,
    body: &crate::air::ir::Body,
    returns_struct: bool,
    mut v: Value,
    field: u32,
) -> Option<Member> {
    use crate::air::ir::{Const, InstKind};
    let consts = e.module.consts();
    let undefined = |c| {
        matches!(
            consts.get(c).map(|k| &k.value),
            Some(Const::Undef | Const::Poison)
        )
    };
    let held = |v: Value| match v {
        Value::Const(c) if undefined(c) => Member::Undefined,
        v => Member::Held(v),
    };
    if !returns_struct {
        return Some(held(v));
    }
    for _ in 0..=body.insts.len() {
        match v {
            Value::Inst(i) => match body.insts.get(i).map(|x| &x.kind) {
                Some(InstKind::InsertValue { agg, val, indices }) => match indices[..] {
                    [f] if f == field => return Some(held(*val)),
                    [f, ..] if f == field => return None,
                    _ => v = *agg,
                },
                _ => return None,
            },
            Value::Const(c) if undefined(c) => return Some(Member::Undefined),
            Value::Const(c) => {
                return match consts.get(c).map(|k| &k.value) {
                    Some(Const::Aggregate(elems)) => {
                        elems.get(field as usize).map(|&k| held(Value::Const(k)))
                    }
                    _ => None,
                };
            }
            Value::Arg(_) => return None,
        }
    }
    None
}

/// Returns whether `e` is a vertex function with a body and at least one user varying output
/// that [`uniform_varyings`] may need to analyze.
pub(crate) fn has_uniform_varying_candidates(e: &crate::air::Entry) -> bool {
    use crate::air::abi::{OutputRole, Stage as AirStage};

    matches!(e.ep.stage, AirStage::Vertex { .. })
        && e.module
            .func(e.func)
            .and_then(|f| f.body.as_ref())
            .is_some()
        && e.ep
            .outputs
            .iter()
            .any(|o| matches!(o.role, OutputRole::VertexOutput(_)))
}

/// Returns the parameter indices of `e`'s vertex inputs fetched at `PerInstance` or `Constant`
/// step under `inputs` (either fixed-function or pulled).
pub(crate) fn uniform_varyings_stepped(
    e: &crate::air::Entry,
    inputs: &crate::lower::select::LowerInputs,
) -> Vec<u32> {
    use crate::air::abi::AbiInt;
    use crate::metal::VertexStepFunction as Step;
    use crate::pipeline::lower_inputs::VertexFetch;

    e.ep.params
        .iter()
        .filter(|b| match &b.role {
            ParamRole::VertexInput { location } => match location.index {
                AbiInt::Const(index) => match inputs
                    .vertex_fetch
                    .as_ref()
                    .and_then(|p| p.attributes.get(&index))
                {
                    Some(VertexFetch::Pulled { step_function, .. }) => {
                        matches!(step_function, Step::PerInstance | Step::Constant)
                    }
                    _ => inputs.instanced_attributes.contains(&index),
                },
                AbiInt::Global(_) => false,
            },
            _ => false,
        })
        .map(|b| b.param)
        .collect()
}

/// The user varyings vertex function `e`, compiled under `inputs`, writes the same value at every
/// vertex of a primitive (`StageIo::uniform_outputs`), sorted. At each return, in a block every
/// vertex of a primitive reaches alike, the varying's field of the returned value is uniform
/// among those vertices (`simd::uniform::Among::Primitive`), computed only from constants,
/// `constant` memory read through uniform pointers, the draw's instance, base vertex, base
/// instance, amplification and patch, and the vertex attributes `inputs` fetches per instance or
/// at a constant step. Decided from the structure of the specialized entry alone, never from a
/// name. Empty for every other stage.
pub(crate) fn uniform_varyings(
    e: &crate::air::Entry,
    inputs: &crate::lower::select::LowerInputs,
    m: &mut crate::budget::Meter,
) -> Result<BTreeSet<VaryingKey>, Error> {
    use crate::air::abi::{OutputRole, Stage as AirStage};
    use crate::air::ir::InstKind;
    use crate::lower::simd::uniform::Uniformity;

    let mut out = BTreeSet::new();
    if !matches!(e.ep.stage, AirStage::Vertex { .. }) {
        return Ok(out);
    }
    let fields: Vec<(u32, VaryingKey)> =
        e.ep.outputs
            .iter()
            .filter_map(|o| match &o.role {
                OutputRole::VertexOutput(key) => Some((o.field, VaryingKey::user(&key.0))),
                _ => None,
            })
            .collect();
    let func = e.module.func(e.func);
    let Some(body) = func.and_then(|f| f.body.as_ref()) else {
        return Ok(out);
    };
    if fields.is_empty() {
        return Ok(out);
    }
    // The attributes the vertices of one instance read alike: pulled at a per-instance or
    // constant step, or fetched in fixed function from a layout stepped per instance.
    let stepped = uniform_varyings_stepped(e, inputs);
    let returns_struct = returns_struct(e);
    let mut returns = Vec::new();
    for (b, block) in body.blocks.iter() {
        for id in block.inst_ids() {
            m.tick(1)?;
            if let Some(InstKind::Ret(Some(v))) = body.insts.get(id).map(|i| &i.kind) {
                returns.push((b, *v));
            }
        }
    }
    if returns.is_empty() {
        return Ok(out);
    }
    let u = Uniformity::among_primitive(e, body, &stepped, m)?;
    let consts = e.module.consts();
    // Whether member `field` of the value `v` returns is uniform: the insertions that build it,
    // or the whole value.
    let member = |mut v: crate::air::ir::Value, field: u32| -> bool {
        use crate::air::ir::{Const, Value};
        if !returns_struct {
            return u.is_uniform_value(e, v);
        }
        for _ in 0..=body.insts.len() {
            match v {
                Value::Inst(i) => match body.insts.get(i).map(|x| &x.kind) {
                    Some(InstKind::InsertValue { agg, val, indices }) => {
                        match indices.split_first() {
                            Some((&f, rest)) if f == field => {
                                if !u.is_uniform_value(e, *val) {
                                    return false;
                                }
                                if rest.is_empty() {
                                    return true;
                                }
                                v = *agg;
                            }
                            Some(_) => v = *agg,
                            None => return false,
                        }
                    }
                    _ => return u.is_uniform_value(e, v),
                },
                Value::Const(c) => {
                    return match consts.get(c).map(|k| &k.value) {
                        Some(Const::Aggregate(elems)) => elems
                            .get(field as usize)
                            .is_some_and(|&k| u.is_uniform_value(e, Value::Const(k))),
                        Some(Const::Null) => true,
                        _ => false,
                    };
                }
                Value::Arg(_) => return u.is_uniform_value(e, v),
            }
        }
        false
    };
    for (field, key) in fields {
        if returns
            .iter()
            .all(|&(b, v)| u.is_uniform(b) && member(v, field))
        {
            out.insert(key);
        }
    }
    m.release(u.ledger_bytes());
    Ok(out)
}

/// Complete the stage-IO plan once every instruction and parameter is selected: the per-stage
/// interface limits.
pub fn finish(cx: &mut SelectCx<'_>) -> Result<(), Error> {
    plan::finish(cx)
}

/// Plan the fragment's `FragCoord` input for a family that reads the invocation's pixel (the
/// fragment imageblock): the index of its object, shared with a `[[position]]` input.
pub fn frag_coord(cx: &mut SelectCx<'_>) -> usize {
    plan::builtin(
        &mut cx.families.stage_io,
        crate::spv::BuiltIn::FragCoord,
        IoDir::Input,
        Shape::FVec(4),
        crate::pipeline::stage_io::StageBuiltin::FragCoord,
    )
}

/// Plan the fragment's `SampleId` input for a family that reads the invocation's sample
/// (framebuffer fetch in a multisampled pass): the index of its object, shared with a
/// `[[sample_id]]` input. Its stage interface states `SampleId`, so the function runs once per
/// covered sample (link's sample invocations); the caller checked `sampleRateShading`.
pub fn sample_id(cx: &mut SelectCx<'_>) -> usize {
    plan::builtin(
        &mut cx.families.stage_io,
        crate::spv::BuiltIn::SampleId,
        IoDir::Input,
        Shape::U32,
        crate::pipeline::stage_io::StageBuiltin::SampleId,
    )
}

/// Plan the fragment's `Layer` input for a family that reads the layer the invocation renders
/// (framebuffer fetch of an arrayed attachment): the index of its object, shared with a
/// `[[render_target_array_index]]` input. `None` where the profile cannot declare it
/// (`shaderOutputLayer`, `geometryShader`): no vertex function of such a device names a layer.
pub fn layer(cx: &mut SelectCx<'_>) -> Option<usize> {
    plan::layer(cx)
}

/// The global [`declare`] declared for planned object `i`.
pub fn object_global(cx: &mut EmitCx<'_>, i: usize) -> BResult<GlobalId> {
    global(cx, i)
}

/// The global of object `i`.
fn global(cx: &mut EmitCx<'_>, i: usize) -> BResult<GlobalId> {
    match cx.decl.families.stage_io.globals.get(i).copied() {
        Some(g) => Ok(g),
        None => Err(cx.fail(format!("stage-IO object {i} is not declared"))),
    }
}

/// A pointer to the variable of `link` (element 0 of an array object for `Place::Element0`).
fn pointer(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, link: &Link) -> BResult<SValue> {
    let g = global(cx, link.object)?;
    let base = fb.module().global_value(g)?;
    match link.place {
        Place::Whole | Place::Weights { .. } => Ok(base),
        Place::Element0 | Place::Spread(_) => {
            let zero = fb.u32_value(0)?;
            fb.access_chain(base, &[zero])
        }
    }
}

/// Whether `link` is a user variable holding a `bool` value: the interface carries it as an
/// integer, a varying's as a `uint` 0 or 1 (a `bool` has no interface type).
fn bool_as_integer(cx: &EmitCx<'_>, link: &Link) -> bool {
    link.form.held == Held::Bool
        && matches!(
            cx.plan.families.stage_io.objects.get(link.object),
            Some(IoObject::User { .. })
        )
}

/// Whether `link` is a `bool` builtin (`FrontFacing`) read into an integer argument, as an older
/// front end's ABI passes `[[front_facing]]` (`i8`): the argument holds 1 or 0.
fn bool_builtin_as_int(cx: &EmitCx<'_>, link: &Link) -> bool {
    matches!(link.form.held, Held::Int { .. })
        && matches!(
            cx.plan.families.stage_io.objects.get(link.object),
            Some(IoObject::Builtin {
                shape: Shape::Bool,
                ..
            })
        )
}

/// The `uint` form with the lanes of `form`.
fn uint_lanes(form: Form) -> Form {
    form.with(Held::Int {
        bits: 32,
        container: 32,
    })
}

/// `x`, a value loaded through `link`, as the lowered representation of its form: a narrow
/// integer masked to its width, a narrow float rounded to its format, a `bool` carried as an
/// integer compared with 0 (an attribute's by its lowest bit), a `bool` builtin read into an integer
/// as 1 or 0, the weights of a [`Place::Weights`] read, a variable declared `int` read
/// as its bits by `OpBitcast`.
fn to_lowered(
    cx: &EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    link: &Link,
    x: SValue,
) -> BResult<SValue> {
    let form = link.form;
    let x = placed(fb, link, x)?;
    if bool_builtin_as_int(cx, link) {
        let one = ops::splat(fb, form, 1)?;
        let zero = ops::splat(fb, form, 0)?;
        return fb.select(x, one, zero);
    }
    // A variable declared `int` (a signed format's fixed-function attribute): its bits, held
    // unsigned.
    let x = if let Some(IoObject::User {
        numeric: IoNumeric::Sint,
        components,
        ..
    }) = cx.plan.families.stage_io.objects.get(link.object)
    {
        let components = *components;
        let elem = io_elem(fb.module(), IoNumeric::Uint)?;
        let ty = if components == 1 {
            elem
        } else {
            fb.module().ty(SType::Vector {
                elem,
                len: components,
            })?
        };
        let x = fb.convert(ConvOp::Bitcast, x, ty)?;
        if form.is_bool() {
            let one = ops::splat(fb, uint_lanes(form), 1)?;
            fb.binary(BinOp::BitwiseAnd, x, one)?
        } else {
            x
        }
    } else {
        x
    };
    if bool_as_integer(cx, link) {
        let zero = ops::splat(fb, uint_lanes(form), 0)?;
        return fb.binary(BinOp::INotEqual, x, zero);
    }
    let x = ops::mask(fb, form, x)?;
    narrow::round(fb, form, x)
}

/// The value `x` loaded through `link` holds at its place: the leading barycentric weights, or
/// the whole.
fn placed(fb: &mut FunctionBuilder<'_>, link: &Link, x: SValue) -> BResult<SValue> {
    let Place::Weights { lanes } = link.place else {
        return Ok(x);
    };
    Ok(match lanes {
        1 => fb.composite_extract(x, &[0])?,
        2 => fb.vector_shuffle(x, x, &[0, 1])?,
        _ => weights(fb, x)?,
    })
}

/// `1 - (x + y)` of `x` and `y`, each operation rounded on its own (`NoContraction`), so no
/// device fuses or reorders it.
fn one_less_sum(fb: &mut FunctionBuilder<'_>, x: SValue, y: SValue) -> BResult<SValue> {
    use crate::lower::arith::FloatFmt;
    let sum = fb.binary_no_contraction(BinOp::FAdd, x, y)?;
    let f32_ = Form {
        held: Held::Float(FloatFmt::F32),
        lanes: 1,
    };
    let one = ops::splat(fb, f32_, u64::from(1.0f32.to_bits()))?;
    fb.binary_no_contraction(BinOp::FSub, one, sum)
}

/// The three barycentric weights of `x`, a `float3` (`BaryCoordKHR`) whose first two lanes are the
/// first two weights: those, and
/// `1 - (x + y)` as the third, Metal's (`plan::input_builtin`).
fn weights(fb: &mut FunctionBuilder<'_>, x: SValue) -> BResult<SValue> {
    let f32_ty = fb.f32_ty()?;
    let ty = fb.module().ty(SType::Vector {
        elem: f32_ty,
        len: 3,
    })?;
    let first = fb.composite_extract(x, &[0])?;
    let second = fb.composite_extract(x, &[1])?;
    let third = one_less_sum(fb, first, second)?;
    fb.composite_construct(ty, &[first, second, third])
}

/// `x`, the `f32` lanes (of a `float` or `half` form `form`) of a varying the fragment function
/// reads flat because its vertex function writes it the same at every vertex of a primitive
/// ([`Source::Uniform`]), as Metal's interpolation returns such a value, measured on the M3 Max
/// in every qualifier (`center`, `centroid` and `sample`, with and without perspective): a zero or
/// subnormal as `+0`, an infinity as the largest finite value of its sign,
/// a NaN as `+FLT_MAX`, and every other value as it is. (Metal's word for a NaN under
/// perspective varies by pixel; `+FLT_MAX` is its word without perspective.) Computed on the
/// bits, so no device's float controls touch it; a `half` form's rounding then gives Metal's
/// `half` (an infinity from `FLT_MAX`).
fn metal_interpolated_constant(
    fb: &mut FunctionBuilder<'_>,
    form: Form,
    x: SValue,
) -> BResult<SValue> {
    let u = uint_lanes(form);
    let ut = ops::ty(fb, u)?;
    let b = fb.convert(ConvOp::Bitcast, x, ut)?;
    let exponent = ops::splat(fb, u, 0x7F80_0000)?;
    let e = fb.binary(BinOp::BitwiseAnd, b, exponent)?;
    let zero = ops::splat(fb, u, 0)?;
    let tiny = fb.binary(BinOp::IEqual, e, zero)?;
    let special = fb.binary(BinOp::IEqual, e, exponent)?;
    let magnitude = ops::splat(fb, u, 0x7FFF_FFFF)?;
    let m = fb.binary(BinOp::BitwiseAnd, b, magnitude)?;
    let nan = fb.binary(BinOp::UGreaterThan, m, exponent)?;
    let sign = ops::splat(fb, u, 0x8000_0000)?;
    let s = fb.binary(BinOp::BitwiseAnd, b, sign)?;
    let max = ops::splat(fb, u, 0x7F7F_FFFF)?;
    let signed_max = fb.binary(BinOp::BitwiseOr, s, max)?;
    let big = fb.select(nan, max, signed_max)?;
    let r = fb.select(special, big, b)?;
    let r = fb.select(tiny, zero, r)?;
    let ft = ops::ty(
        fb,
        form.with(Held::Float(crate::lower::arith::FloatFmt::F32)),
    )?;
    fb.convert(ConvOp::Bitcast, r, ft)
}

/// Find what the invocation draws, before any entry hook reads an index: whether its command lies
/// in the execution range.
pub fn emit_draw_entry(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<()> {
    record::store_command(cx, fb)?;
    // An invocation of a command outside the execution range draws nothing, before anything
    // else the function reads or writes.
    if let Some(position) = cx.plan.families.stage_io.indirect_range {
        indirect_range(cx, fb, position)?;
    }
    record::strides(cx, fb)?;
    record::command_builtins(cx, fb)
}

/// The execution range test of a vertex function compiled under `LoweringInputs::indirect_range`:
/// the range's location and length, two `u32`s at `PushField::IndirectRange`, and where the
/// command (`PushField::IndirectSequence` plus `PushField::IndirectBase`, or the one whose record
/// the function reads, [`record`]) less the location is the
/// length or more, in `u32`, the
/// invocation stores `(2, 2, 2, 1)` as its `Position` object `position`, outside every clip volume
/// (`x > w`), the same at every vertex of the command, and returns. A command outside the range
/// draws no primitive and runs none of the body.
fn indirect_range(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    position: Option<usize>,
) -> BResult<()> {
    let range = cx.push_field(fb, PushField::IndirectRange)?;
    let command = record::executed(cx, fb)?;
    let u32_ = fb.uint_ty(32)?;
    let read = MemAccess {
        aligned: Some(4),
        ..MemAccess::default()
    };
    let at = fb.device_place_read_only(range, u32_)?;
    let location = fb.load(at, read)?;
    let four = fb.u64_value(4)?;
    let next = fb.binary(BinOp::IAdd, range, four)?;
    let at = fb.device_place_read_only(next, u32_)?;
    let length = fb.load(at, read)?;
    let into = fb.binary(BinOp::ISub, command, location)?;
    let outside = fb.binary(BinOp::UGreaterThanEqual, into, length)?;
    let position = match position {
        Some(object) => Some(global(cx, object)?),
        None => None,
    };
    let leave: ArmFn<'_, ()> = Box::new(move |fb, _| {
        if let Some(g) = position {
            let f32_ = fb.f32_ty()?;
            let mut lanes = [None; 4];
            for (lane, x) in lanes.iter_mut().zip([2.0f32, 2.0, 2.0, 1.0]) {
                let c = fb.module().scalar_const(f32_, u64::from(x.to_bits()))?;
                *lane = Some(fb.module().const_value(c)?);
            }
            let vec4 = fb.module().ty(SType::Vector { elem: f32_, len: 4 })?;
            let lanes: Vec<SValue> = lanes.into_iter().flatten().collect();
            let v = fb.composite_construct(vec4, &lanes)?;
            let p = fb.module().global_value(g)?;
            fb.store(p, v, MemAccess::default())?;
        }
        fb.ret(None)?;
        Ok(ArmEnd::Exits)
    });
    fb.if_(&mut (), outside, leave, None)?;
    Ok(())
}

/// Fetch every pulled attribute at entry, after [`emit_draw_entry`] found what the invocation
/// draws and before the walk emits any instruction of the body, and hold each value for all its
/// uses. The block it emits in dominates every block, and the fetch is straight-line code, so each
/// value is defined in a block every use follows; the body's writes, through the source buffer's
/// slot or any other pointer to its memory, come after it in program order and never reach it, as
/// Metal's attribute is fetched before its function runs.
pub fn emit_entry(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<()> {
    let pulled: Vec<(u32, fetch::PulledRead)> = cx
        .plan
        .families
        .stage_io
        .params
        .iter()
        .filter_map(|p| match p.source {
            Source::Pulled(read) => Some((p.param, read)),
            Source::Io(_)
            | Source::PixelCenter(_)
            | Source::LoopSample(_)
            | Source::AtLoopSample(_)
            | Source::AmplificationCount(_)
            | Source::Unamplified(_)
            | Source::Absent(_)
            | Source::StageInRegion { .. }
            | Source::Uniform(_)
            | Source::Interpolant { .. } => None,
        })
        .collect();
    for (param, read) in pulled {
        let Some(v) = cx.plan.values.id(Value::Arg(ArgIdx::new(param))) else {
            return Err(cx.fail(format!("pulled parameter {param} is out of range")));
        };
        let x = fetch::emit(cx, fb, &read)?;
        cx.hold(v, x);
    }
    Ok(())
}

/// The value of stage-IO parameter `b` in its lowered representation, loaded at each use (the
/// use may sit in a construct whose values do not dominate the rest of the block). A pulled
/// attribute's value is the one [`emit_entry`] holds, so it never reaches here.
pub fn param_value(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    b: &ParamBinding,
) -> BResult<SValue> {
    let planned = cx
        .plan
        .families
        .stage_io
        .params
        .iter()
        .find(|p| p.param == b.param)
        .map(|p| p.source);
    let link = match planned {
        Some(Source::Io(link)) => link,
        Some(Source::PixelCenter(link)) => return pixel_center(cx, fb, &link),
        Some(Source::LoopSample(form)) => {
            let s = loop_sample(cx, fb)?;
            return ops::mask(fb, form, s);
        }
        Some(Source::AtLoopSample(link)) => return at_loop_sample(cx, fb, &link),
        Some(Source::AmplificationCount(form)) => return amplification_count(fb, form),
        Some(Source::Unamplified(_)) => return unamplified_id(fb),
        Some(Source::Absent(form)) => return absent_zero(cx, fb, form, "input"),
        Some(Source::StageInRegion {
            size,
            projection,
            form,
        }) => {
            return stage_in::region_value(cx, fb, size, (projection, form));
        }
        Some(Source::Pulled(_)) => {
            return Err(cx.fail(format!(
                "pulled parameter {} was not fetched at entry",
                b.param
            )))
        }
        Some(Source::Uniform(link)) => {
            let p = pointer(cx, fb, &link)?;
            let x = fb.load(p, MemAccess::default())?;
            let x = placed(fb, &link, x)?;
            let x = metal_interpolated_constant(fb, link.form, x)?;
            return narrow::round(fb, link.form, x);
        }
        Some(Source::Interpolant { .. }) => {
            return Err(cx.fail(format!(
                "interpolant {} read other than by an interpolation function",
                b.param
            )))
        }
        None => return Err(cx.fail(format!("parameter {} has no stage-IO value", b.param))),
    };
    if let Some(x) = record::builtin_value(cx, fb, link.object)? {
        return to_lowered(cx, fb, &link, x);
    }
    let x = match link.place {
        Place::Element0 if is_coverage_input(cx, link.object) => coverage_in(cx, fb, link.object)?,
        _ => {
            let p = pointer(cx, fb, &link)?;
            fb.load(p, MemAccess::default())?
        }
    };
    to_lowered(cx, fb, &link, x)
}

/// Whether planned object `i` is the `SampleMask` input.
fn is_coverage_input(cx: &EmitCx<'_>, i: usize) -> bool {
    matches!(
        cx.plan.families.stage_io.objects.get(i),
        Some(IoObject::Builtin {
            builtin: crate::spv::BuiltIn::SampleMask,
            dir: IoDir::Input,
            ..
        })
    )
}

/// The invocation's coverage word, `SampleMask[0]` of the input object `i`, loaded: from the copy
/// the entry stores before it calls the body, where the entry wraps the body, which SPIRV-Cross
/// (MoltenVK) cannot pass the input array to; else from the variable.
pub fn coverage_in(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, i: usize) -> BResult<SValue> {
    if let Some(copy) = cx.decl.families.fragment.coverage_copy {
        let p = fb.module().global_value(copy)?;
        return fb.load(p, MemAccess::default());
    }
    let g = global(cx, i)?;
    let base = fb.module().global_value(g)?;
    let zero = fb.u32_value(0)?;
    let word = fb.access_chain(base, &[zero])?;
    fb.load(word, MemAccess::default())
}

/// The value of `link`'s variable at the pixel center ([`Source::PixelCenter`]), in its lowered
/// representation. `FragCoord`'s x and y are the shaded location's, a sample's under sample
/// shading, which lies in the pixel `[x, x + 1) × [y, y + 1)` (sample locations lie in the unit
/// square); `floor(..) + 0.5` is that pixel's center, exact in `float` for every framebuffer
/// coordinate. A varying is interpolated at offset `(0, 0)`, which `GLSL.std.450`'s
/// `InterpolateAtOffset` defines as the center of the pixel.
fn pixel_center(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, link: &Link) -> BResult<SValue> {
    use crate::lower::arith::FloatFmt;
    use crate::spirv::ir::GlslOp;
    let f32_lanes = |lanes| Form {
        held: Held::Float(FloatFmt::F32),
        lanes,
    };
    let p = pointer(cx, fb, link)?;
    let x = match cx.plan.families.stage_io.objects.get(link.object) {
        Some(IoObject::Builtin {
            builtin: crate::spv::BuiltIn::FragCoord,
            ..
        }) => {
            let v = fb.load(p, MemAccess::default())?;
            let floor = fb.glsl(GlslOp::Floor, &[v])?;
            let half = ops::splat(fb, f32_lanes(4), u64::from(0.5f32.to_bits()))?;
            let center = fb.binary(BinOp::FAdd, floor, half)?;
            // The center's x and y, the shaded location's z and w.
            fb.vector_shuffle(center, v, &[0, 1, 6, 7])?
        }
        Some(IoObject::User {
            numeric: IoNumeric::Float,
            ..
        }) => {
            let zero = ops::splat(fb, f32_lanes(2), 0)?;
            fb.glsl(GlslOp::InterpolateAtOffset, &[p, zero])?
        }
        _ => {
            return Err(cx.fail(format!(
                "stage-IO object {} is read at the pixel center",
                link.object
            )))
        }
    };
    to_lowered(cx, fb, link, x)
}

/// Where an interpolation function reads its interpolant (`lower::fragment`'s `Interpolate`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InterpolantAt {
    /// `interpolate_at_center()`: as a center-sampled varying is read.
    Center,
    /// `interpolate_at_centroid()`: `InterpolateAtCentroid`.
    Centroid,
    /// `interpolate_at_sample(index)`: the read at sample `index & (n - 1)` ([`at_sample`]), `n`
    /// the pipeline's sample count (`SpecKey::SampleCount`, a power of two), the sample Metal reads
    /// for any index (Metal probes on the Apple M3 Max, macOS 27.0.1: at 1, 2 and 4 samples every
    /// index to 16, 100, `2^31 - 1` and `2^32 - 1` read sample `index mod n`; on an AMD Radeon Pro
    /// 5300M, macOS 26.7.1, at 1, 2, 4 and 8 samples, indices 0 to 9, 15, 16, 100, `2^31 - 1` and
    /// `2^32 - 1` read sample `index mod n`), where Vulkan leaves the position of a sample the
    /// pipeline lacks undefined.
    Sample(ValueId),
    /// `interpolate_at_offset(offset)`: `InterpolateAtOffset` at `offset`, Metal's offset from the
    /// pixel's upper-left corner, moved to the device's origin ([`CENTER_ORIGIN`]) and clamped to
    /// `[min, max]`, the device's `[minInterpolationOffset, maxInterpolationOffset]` (each the
    /// `f32`'s bits; a NaN to `min`), as Vulkan requires
    /// (`PrecisionNote::DeviceInterpolationOffset`).
    Offset { offset: ValueId, min: u32, max: u32 },
    /// `interpolate_at_offset(offset)` where some of the quad may have left: the interpolant's
    /// plane, which the entry read where every invocation of the quad runs ([`read_planes`]),
    /// evaluated at `offset`, moved to the pixel's center ([`CENTER_ORIGIN`]).
    Plane(ValueId),
}

/// Metal's offset origin in the coordinates of `InterpolateAtOffset` on a device that reads from
/// the pixel center: `(0.5, 0.5)` from the corner.
const CENTER_ORIGIN: f32 = 0.5;

/// One interpolation function's read of the interpolant parameter `param`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InterpolantRead {
    pub param: u32,
    pub at: InterpolantAt,
}

impl InterpolantRead {
    /// Whether it evaluates the plane the entry read ([`InterpolantAt::Plane`]).
    pub(crate) fn on_plane(&self) -> bool {
        matches!(self.at, InterpolantAt::Plane(_))
    }
}

/// The zero of form `form` an absent `what` reads ([`Source::Absent`]).
fn absent_zero(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    form: Form,
    what: &str,
) -> BResult<SValue> {
    use crate::lower::arith::legal;
    let Some(k) = legal::zero(&form.demote()) else {
        return Err(cx.fail(format!("an absent {what} of a type without a zero")));
    };
    legal::materialize(fb, &k)?
        .ok_or_else(|| cx.fail(format!("an absent {what}'s zero does not materialize")))
}

/// The value interpolation function `read` returns, in its lowered representation (the
/// interpolant's form): its variable read where the function says, or zero for an interpolant
/// no vertex output writes ([`Source::Absent`]).
pub fn interpolate(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    read: &InterpolantRead,
) -> BResult<SValue> {
    use crate::lower::arith::FloatFmt;
    use crate::spirv::ir::GlslOp;
    let planned = cx
        .plan
        .families
        .stage_io
        .params
        .iter()
        .find(|p| p.param == read.param)
        .map(|p| p.source);
    let (link, at_pixel) = match planned {
        Some(Source::Interpolant { link, at_pixel, .. }) => (link, at_pixel),
        Some(Source::Absent(form)) => return absent_zero(cx, fb, form, "interpolant"),
        _ => {
            return Err(cx.fail(format!(
                "parameter {} is interpolated but no interpolant",
                read.param
            )))
        }
    };
    let f32x2 = Form {
        held: Held::Float(FloatFmt::F32),
        lanes: 2,
    };
    let x = match read.at {
        InterpolantAt::Center if at_pixel => return pixel_center(cx, fb, &link),
        InterpolantAt::Center => {
            let p = pointer(cx, fb, &link)?;
            fb.load(p, MemAccess::default())?
        }
        InterpolantAt::Centroid => {
            let p = pointer(cx, fb, &link)?;
            fb.glsl(GlslOp::InterpolateAtCentroid, &[p])?
        }
        InterpolantAt::Sample(index) => {
            let i = cx.operand(fb, index)?;
            let s = sample_below_count(fb, i)?;
            let positions = placed_samples(cx, fb)?;
            let p = pointer(cx, fb, &link)?;
            at_sample(fb, p, s, positions)?
        }
        InterpolantAt::Offset { offset, min, max } => {
            let o = cx.operand(fb, offset)?;
            let origin = ops::splat(fb, f32x2, u64::from(CENTER_ORIGIN.to_bits()))?;
            let moved = fb.binary(BinOp::FSub, o, origin)?;
            let min = ops::splat(fb, f32x2, u64::from(min))?;
            let max = ops::splat(fb, f32x2, u64::from(max))?;
            let v = fb.glsl(GlslOp::NClamp, &[moved, min, max])?;
            let p = pointer(cx, fb, &link)?;
            fb.glsl(GlslOp::InterpolateAtOffset, &[p, v])?
        }
        InterpolantAt::Plane(offset) => {
            let o = cx.operand(fb, offset)?;
            let origin = ops::splat(fb, f32x2, u64::from(CENTER_ORIGIN.to_bits()))?;
            let moved = fb.binary(BinOp::FSub, o, origin)?;
            on_plane(cx, fb, link.object, moved)?
        }
    };
    to_lowered(cx, fb, &link, x)
}

/// Plan the read of interpolant `object`'s plane at the entry ([`StageIoPlan::planes`]).
pub(crate) fn read_plane(cx: &mut SelectCx<'_>, object: usize) {
    use crate::spirv::ir::Interpolation;
    let perspective = matches!(
        cx.families.stage_io.objects.get(object),
        Some(IoObject::User { deco, .. }) if deco.interpolation != Interpolation::NoPerspective
    );
    if perspective && cx.families.stage_io.plane_coord.is_none() {
        cx.families.stage_io.plane_coord = Some(frag_coord(cx));
    }
    cx.families.stage_io.planes.insert(object, perspective);
}

/// The `Private` variable of a plane of values of type `ty`: at the pixel's center, and its
/// steps a pixel to the right and a pixel down.
fn plane_of(mb: &mut ModuleBuilder, ty: TypeId) -> BResult<GlobalId> {
    let u32_ = mb.uint_ty(32)?;
    let len = mb.scalar_const(u32_, 3)?;
    let array = mb.ty(SType::Array {
        elem: ty,
        len,
        stride: None,
    })?;
    mb.plain_global(StorageClass::Private, array, None)
}

/// The variable of a plane the plan reads and no declaration holds.
fn undeclared() -> crate::spirv::error::BuildError {
    use crate::spirv::error::{BuildError, Dangling};
    BuildError::Dangling(Dangling::Value(SValue::new(u32::MAX)))
}

/// `x`, an `f32`, in each lane of a value of `like`'s type.
fn widened(fb: &mut FunctionBuilder<'_>, x: SValue, like: SValue) -> BResult<SValue> {
    let ty = fb.value_ty(like)?;
    let lanes = match fb.module().types().get(ty)? {
        SType::Vector { len, .. } => usize::from(*len),
        _ => return Ok(x),
    };
    fb.composite_construct(ty, &vec![x; lanes])
}

/// Read the plane of each interpolant a fragment function reads at an offset where some of the
/// quad may have left ([`StageIoPlan::planes`]) into its variable ([`Declared::planes`]), where
/// every invocation of the quad runs. An interpolant without perspective is linear in the
/// window: its value at the pixel's center and its derivatives there are its plane. One with
/// perspective is the quotient of two that are, its product with `1 / w` and `1 / w`, which
/// `FragCoord.w` is at the location the invocation shades: the product's plane is kept in the
/// interpolant's variable, and `1 / w`'s, moved to the center, in [`Declared::plane_w`].
pub(crate) fn read_planes(
    fb: &mut FunctionBuilder<'_>,
    sp: &StageIoPlan,
    d: &Declared,
) -> BResult<()> {
    use crate::spirv::ir::{DerivOp, GlslOp};
    if sp.planes.is_empty() {
        return Ok(());
    }
    let f32x2 = Form {
        held: Held::Float(FloatFmt::F32),
        lanes: 2,
    };
    let variable = |fb: &mut FunctionBuilder<'_>, object: usize| {
        let g = d.globals.get(object).copied().ok_or_else(undeclared)?;
        fb.module().global_value(g)
    };
    let keep = |fb: &mut FunctionBuilder<'_>, into: Option<GlobalId>, parts: [SValue; 3]| {
        let base = fb.module().global_value(into.ok_or_else(undeclared)?)?;
        for (k, part) in (0..).zip(parts) {
            let at = fb.u32_value(k)?;
            let place = fb.access_chain(base, &[at])?;
            fb.store(place, part, MemAccess::default())?;
        }
        Ok::<(), crate::spirv::error::BuildError>(())
    };
    let w = match sp.plane_coord {
        None => None,
        Some(object) => {
            let coord = variable(fb, object)?;
            let coord = fb.load(coord, MemAccess::default())?;
            let w = fb.composite_extract(coord, &[3])?;
            let dx = fb.derivative(DerivOp::DPdx, w)?;
            let dy = fb.derivative(DerivOp::DPdy, w)?;
            let at = fb.vector_shuffle(coord, coord, &[0, 1])?;
            let at = fb.glsl(GlslOp::Fract, &[at])?;
            let half = ops::splat(fb, f32x2, u64::from(CENTER_ORIGIN.to_bits()))?;
            let back = fb.binary(BinOp::FSub, half, at)?;
            let w = stepped(fb, [w, dx, dy], back)?;
            keep(fb, d.plane_w, [w, dx, dy])?;
            Some(w)
        }
    };
    let center = ops::splat(fb, f32x2, 0)?;
    for (&object, &perspective) in &sp.planes {
        let p = variable(fb, object)?;
        let x = fb.glsl(GlslOp::InterpolateAtOffset, &[p, center])?;
        let x = match (perspective, w) {
            (false, _) => x,
            (true, Some(w)) => {
                let w = widened(fb, w, x)?;
                fb.binary(BinOp::FMul, x, w)?
            }
            (true, None) => return Err(undeclared()),
        };
        let dx = fb.derivative(DerivOp::DPdx, x)?;
        let dy = fb.derivative(DerivOp::DPdy, x)?;
        keep(fb, d.planes.get(&object).copied(), [x, dx, dy])?;
    }
    Ok(())
}

/// The value of a plane (at a location, and its steps a pixel right and a pixel down) `by` pixels
/// from there.
fn stepped(fb: &mut FunctionBuilder<'_>, [x, dx, dy]: [SValue; 3], by: SValue) -> BResult<SValue> {
    let mut sum = x;
    for (axis, step) in (0..).zip([dx, dy]) {
        let along = fb.composite_extract(by, &[axis])?;
        let along = widened(fb, along, step)?;
        let moved = fb.binary(BinOp::FMul, step, along)?;
        sum = fb.binary(BinOp::FAdd, sum, moved)?;
    }
    Ok(sum)
}

/// Interpolant `object` `by` pixels from the pixel's center: its plane there, over that of
/// `1 / w` with perspective ([`read_planes`]).
fn on_plane(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    object: usize,
    by: SValue,
) -> BResult<SValue> {
    let at = |fb: &mut FunctionBuilder<'_>, plane: Option<GlobalId>| {
        let base = fb.module().global_value(plane.ok_or_else(undeclared)?)?;
        let mut part = |k| {
            let k = fb.u32_value(k)?;
            let place = fb.access_chain(base, &[k])?;
            fb.load(place, MemAccess::default())
        };
        let parts = [part(0)?, part(1)?, part(2)?];
        stepped(fb, parts, by)
    };
    let d = &cx.decl.families.stage_io;
    let x = at(fb, d.planes.get(&object).copied())?;
    match cx.plan.families.stage_io.planes.get(&object) {
        Some(false) => Ok(x),
        _ => {
            let w = at(fb, d.plane_w)?;
            let w = widened(fb, w, x)?;
            fb.binary(BinOp::FDiv, x, w)
        }
    }
}

/// The sample of the pass of the loop over the covered samples: the fragment family's
/// `loop_sample`, a `u32`.
fn loop_sample(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<SValue> {
    let Some(g) = cx.decl.families.fragment.loop_sample else {
        return Err(cx.fail("a loop sample read without the loop"));
    };
    let p = fb.module().global_value(g)?;
    fb.load(p, MemAccess::default())
}

/// The value of `link`'s variable, a sample-qualified float varying declared without `Sample`,
/// at the sample of the loop's pass, in its lowered representation: read at [`loop_sample`]
/// ([`at_sample`]), or, where the entry read the varying at every sample before the loop
/// ([`read_at_every_sample`]), that sample's element of its array.
fn at_loop_sample(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    link: &Link,
) -> BResult<SValue> {
    let s = loop_sample(cx, fb)?;
    let x = match cx
        .decl
        .families
        .stage_io
        .at_samples
        .get(&link.object)
        .copied()
    {
        Some(array) => {
            let base = fb.module().global_value(array)?;
            let element = fb.access_chain(base, &[s])?;
            fb.load(element, MemAccess::default())?
        }
        None => {
            let positions = placed_samples(cx, fb)?;
            let p = pointer(cx, fb, link)?;
            at_sample(fb, p, s, positions)?
        }
    };
    to_lowered(cx, fb, link, x)
}

/// The sample count of the pipeline (`SpecKey::SampleCount`), a `u32`.
fn sample_count(fb: &mut FunctionBuilder<'_>) -> BResult<SValue> {
    let u32_ = fb.uint_ty(32)?;
    let count = fb.module().spec(SpecKey::SampleCount, u32_, ConstBits(1))?;
    fb.module().const_value(count)
}

/// Sample index `index` (a `u32`) held below the pipeline's sample count `n`, a power of two:
/// `index & (n - 1)`.
fn sample_below_count(fb: &mut FunctionBuilder<'_>, index: SValue) -> BResult<SValue> {
    let count = sample_count(fb)?;
    let one = fb.u32_value(1)?;
    let mask = fb.binary(BinOp::ISub, count, one)?;
    fb.binary(BinOp::BitwiseAnd, index, mask)
}

/// The value of `PushField::SamplePositions` in a function whose reads at a sample are at the
/// sample's pushed position ([`StageIoPlan::placed_samples`]); `None` in one that reads a sample by
/// its number.
fn placed_samples(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<Option<SValue>> {
    match cx.plan.families.stage_io.placed_samples {
        true => cx.push_field(fb, PushField::SamplePositions).map(Some),
        false => Ok(None),
    }
}

/// Input `var` interpolated at sample `index`, a `u32` below the pipeline's sample count: through
/// `InterpolateAtSample`, or, with the pushed `positions` ([`placed_samples`]), through
/// `InterpolateAtOffset` at the sample's own ([`sample_offset`]), as Vulkan forbids the first in a
/// pipeline drawn at sample locations of its own.
fn at_sample(
    fb: &mut FunctionBuilder<'_>,
    var: SValue,
    index: SValue,
    positions: Option<SValue>,
) -> BResult<SValue> {
    use crate::spirv::ir::GlslOp;
    match positions {
        Some(positions) => {
            let at = sample_offset(fb, positions, index)?;
            fb.glsl(GlslOp::InterpolateAtOffset, &[var, at])
        }
        None => fb.glsl(GlslOp::InterpolateAtSample, &[var, index]),
    }
}

/// Where sample `index` of the pass, a `u32`, lies from the pixel's center, a 2-vector of `f32`,
/// from `positions`, the value of `PushField::SamplePositions`: the place the pass rasterizes it
/// at, each coordinate a sixteenth of a pixel in `[-0.5, 0.4375]`. `get_sample_position()` answers
/// 1.0 for a position that rounds to the pixel's far edge, where the sample itself lies at 15/16,
/// the last place in the pixel.
fn sample_offset(
    fb: &mut FunctionBuilder<'_>,
    positions: SValue,
    index: SValue,
) -> BResult<SValue> {
    use crate::spirv::ir::GlslOp;
    let (lanes, byte) = crate::lower::fragment::sample_sixteenths(fb, positions, index)?;
    let f32x = |lanes| Form {
        held: Held::Float(FloatFmt::F32),
        lanes,
    };
    let f32_ = fb.f32_ty()?;
    let last = fb.u32_value(15)?;
    let mut place = Vec::with_capacity(2);
    for lane in lanes {
        let units = fb.binary(BinOp::BitwiseAnd, lane, byte)?;
        let units = fb.glsl(GlslOp::UMin, &[units, last])?;
        place.push(fb.convert(ConvOp::ConvertUToF, units, f32_)?);
    }
    let v2 = fb.module().ty(SType::Vector { elem: f32_, len: 2 })?;
    let units = fb.composite_construct(v2, &place)?;
    let sixteenth = ops::fsplat(fb, f32x(2), 0.0625)?;
    let at = fb.binary(BinOp::FMul, units, sixteenth)?;
    let origin = ops::splat(fb, f32x(2), u64::from(CENTER_ORIGIN.to_bits()))?;
    fb.binary(BinOp::FSub, at, origin)
}

/// Read input `var` at each sample `k` from 0 to `n` less one into element `k` of `array`
/// ([`at_sample`] under `positions`), each `k` but 0 under `count > k`. Where `end_first`, sample
/// 0's read ends its block in an `OpBranch` to the block of the first test.
fn store_every_sample(
    fb: &mut FunctionBuilder<'_>,
    (var, array): (SValue, SValue),
    (count, n): (SValue, u32),
    positions: Option<SValue>,
    end_first: bool,
) -> BResult<()> {
    for k in 0..n {
        let at = fb.u32_value(k)?;
        let read = move |fb: &mut FunctionBuilder<'_>| -> BResult<()> {
            let x = at_sample(fb, var, at, positions)?;
            let element = fb.access_chain(array, &[at])?;
            fb.store(element, x, MemAccess::default())
        };
        if k == 0 {
            read(fb)?;
            if end_first && n > 1 {
                fb.branch_to_new_block()?;
            }
            continue;
        }
        let has = fb.binary(BinOp::UGreaterThan, count, at)?;
        fb.if_(
            &mut (),
            has,
            Box::new(move |fb: &mut FunctionBuilder<'_>, _: &mut ()| {
                read(fb)?;
                Ok(ArmEnd::FallThrough(Vec::new()))
            }),
            None,
        )?;
    }
    Ok(())
}

/// Read each sample-qualified varying of a function looping over its covered samples, and each
/// interpolant it reads at a sample ([`StageIoPlan::every_sample`]), into its
/// array ([`Declared::at_samples`]) at every sample before the loop, in the open block of the
/// entry `fb` builds, on every device: the helper invocations of a partly covered quad leave the
/// loop at once, and a device's interpolation at a sample may read the quad's other invocations
/// (RADV's reads garbage where they have left), so the reads come first, where every invocation of
/// the quad runs. Sample `k` is read by the
/// constant `k`, for `k` from 0 to the most samples a pipeline of the device may have less one,
/// each `k` but 0 under `SampleCount > k`, the pipeline's count, so no read names a sample the
/// pipeline lacks; that condition is the same in every invocation.
pub fn read_at_every_sample(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
) -> Result<(), Error> {
    let Some(n) = cx
        .plan
        .families
        .fragment
        .coverage
        .and_then(|c| c.samples_before_loop)
    else {
        return Ok(());
    };
    let declared = &cx.decl.families.stage_io;
    if declared.at_samples.is_empty() {
        return Ok(());
    }
    if cx.plan.families.stage_io.placed_samples {
        cx.open_wrapper(fb)?;
    }
    let positions = placed_samples(cx, fb)?;
    let count = sample_count(fb)?;
    for (&object, &array) in &declared.at_samples {
        let Some(var) = declared.globals.get(object).copied() else {
            return Err(crate::error::invariant(
                "a varying read at every sample without its variable",
            ));
        };
        let var = fb.module().global_value(var)?;
        let array = fb.module().global_value(array)?;
        store_every_sample(fb, (var, array), (count, n), positions, false)?;
    }
    Ok(())
}

/// Read each interpolant a fragment function reads at a run-time sample index where some of the
/// quad may have left ([`StageIoPlan::every_sample`]) into its array ([`Declared::at_samples`])
/// at every sample, in the function's first block before any instruction of the body, where every
/// invocation of the quad runs, on every device: a device's interpolation at a sample may read the
/// quad's other invocations (RADV's are not the input's where some have left). Sample `k` is read
/// by the constant `k`, for `k` from 0 to the most samples a pipeline of the device may have less
/// one, each `k` but 0 under `SampleCount > k`, the pipeline's count, so a pipeline reads its own
/// samples alone. Sample 0's read ends its block in an `OpBranch` to the block of the first test,
/// so no read shares a block with a conditional branch ([`crate::lower::fragment::end_entry`]).
pub fn read_interpolants_at_every_sample(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
) -> BResult<()> {
    // A looping function's are read before the loop ([`read_at_every_sample`]).
    if crate::lower::fragment::loops(cx.plan) {
        return Ok(());
    }
    let every: Vec<(usize, u32)> = (cx.plan.families.stage_io.every_sample.iter())
        .map(|(&object, &n)| (object, n))
        .collect();
    if every.is_empty() {
        return Ok(());
    }
    let positions = placed_samples(cx, fb)?;
    let count = sample_count(fb)?;
    for (object, n) in every {
        let Some(array) = cx.decl.families.stage_io.at_samples.get(&object).copied() else {
            return Err(cx.fail(format!("interpolant {object} has no array of its samples")));
        };
        let var = global(cx, object)?;
        let var = fb.module().global_value(var)?;
        let array = fb.module().global_value(array)?;
        store_every_sample(fb, (var, array), (count, n), positions, true)?;
    }
    Ok(())
}

/// The value interpolation function `read`, at a run-time sample index where some of the quad may
/// have left, returns, in its lowered representation: element `index & (n - 1)` of the
/// interpolant's array, `n` the pipeline's sample count, which the entry filled at every sample
/// ([`read_interpolants_at_every_sample`]).
pub fn interpolate_at_every_sample(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    read: &InterpolantRead,
) -> BResult<SValue> {
    let planned = (cx.plan.families.stage_io.params.iter())
        .find(|p| p.param == read.param)
        .map(|p| p.source);
    let (Some(Source::Interpolant { link, .. }), InterpolantAt::Sample(index)) = (planned, read.at)
    else {
        return Err(cx.fail(format!(
            "parameter {} is read at every sample but no interpolant read at a sample",
            read.param
        )));
    };
    let Some(array) = cx
        .decl
        .families
        .stage_io
        .at_samples
        .get(&link.object)
        .copied()
    else {
        return Err(cx.fail(format!(
            "interpolant {} has no array of its samples",
            link.object
        )));
    };
    let i = cx.operand(fb, index)?;
    let s = sample_below_count(fb, i)?;
    let array = fb.module().global_value(array)?;
    let element = fb.access_chain(array, &[s])?;
    let x = fb.load(element, MemAccess::default())?;
    to_lowered(cx, fb, &link, x)
}

/// `[[amplification_count]]` into an integer of `form`: the `SpecKey::AmplificationCount`
/// specialization constant, default 1 (Metal's count without amplification), which the consumer
/// sets to the encoder's count. The count is at most 8 (Metal's largest), so a `ushort` holds it;
/// the mask keeps the narrow representation whatever the value.
pub(crate) fn amplification_count(fb: &mut FunctionBuilder<'_>, form: Form) -> BResult<SValue> {
    let u32_ = fb.uint_ty(32)?;
    let c = fb
        .module()
        .spec(SpecKey::AmplificationCount, u32_, ConstBits(1))?;
    let x = fb.module().const_value(c)?;
    ops::mask(fb, form, x)
}

/// `[[amplification_id]]` of a vertex function that is never drawn amplified: 0, in the 32-bit
/// container of every amplification id form (no mask needed).
fn unamplified_id(fb: &mut FunctionBuilder<'_>) -> BResult<SValue> {
    let u32_ = fb.uint_ty(32)?;
    fb.scalar_value(u32_, 0)
}

/// The render pipeline's private masks a fragment function applies itself
/// (`LoweringInputs::sample_mask`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrivateMask {
    /// The `SampleMask` output's object.
    pub object: usize,
    /// The masks by the window pixel's place in its 2x2 quad, index `(x & 1) | (y & 1) << 1`.
    pub masks: [u32; 4],
    /// The `FragCoord` input's object, whose pixel picks the mask, where the masks differ
    /// between the places; `None` where they are alike.
    pub coord: Option<usize>,
}

/// The private mask `m` of the fragment's pixel: the one mask where the masks are alike, else
/// picked by the window pixel's coordinates modulo 2 from the masks packed a byte each (a
/// mask that differs between places is Metal's sample coverage, at 4 samples or fewer).
fn private_mask_value(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    m: PrivateMask,
) -> BResult<SValue> {
    let Some(coord) = m.coord else {
        return fb.u32_value(m.masks[0]);
    };
    if m.masks.iter().any(|&mask| mask > 0xff) {
        return Err(cx.fail("a per-pixel private mask past 8 samples"));
    }
    let packed = m
        .masks
        .iter()
        .enumerate()
        .fold(0u32, |packed, (i, &mask)| packed | mask << (8 * i));
    let u32_ = fb.uint_ty(32)?;
    let g = global(cx, coord)?;
    let p = fb.module().global_value(g)?;
    let frag = fb.load(p, MemAccess::default())?;
    // `FragCoord` is the pixel's center (or a sample's position inside the pixel): its integer
    // part is the window pixel.
    let fx = fb.composite_extract(frag, &[0])?;
    let fy = fb.composite_extract(frag, &[1])?;
    let x = fb.convert(ConvOp::ConvertFToU, fx, u32_)?;
    let y = fb.convert(ConvOp::ConvertFToU, fy, u32_)?;
    let one = fb.u32_value(1)?;
    let x = fb.binary(BinOp::BitwiseAnd, x, one)?;
    let y = fb.binary(BinOp::BitwiseAnd, y, one)?;
    let y = fb.binary(BinOp::ShiftLeftLogical, y, one)?;
    let place = fb.binary(BinOp::BitwiseOr, x, y)?;
    let three = fb.u32_value(3)?;
    let shift = fb.binary(BinOp::ShiftLeftLogical, place, three)?;
    let packed = fb.u32_value(packed)?;
    let mask = fb.binary(BinOp::ShiftRightLogical, packed, shift)?;
    let byte = fb.u32_value(0xff)?;
    fb.binary(BinOp::BitwiseAnd, mask, byte)
}

/// Store the entry's returned value `v` into its stage outputs, before the return terminator
/// (`fragment::emit_return`), and write the default point size. A gated-off output's field is
/// not stored. A fragment function compiled under `LoweringInputs::sample_mask` ANDs its pixel's
/// mask into its `[[sample_mask]]` output, or stores it as that output.
pub fn emit_return(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    v: Option<ValueId>,
) -> BResult<()> {
    let plan = &cx.plan.families.stage_io;
    let (outputs, returned, point) = (plan.outputs.clone(), plan.returned, plan.point_size_default);
    let seconds = plan.rotated_seconds.clone();
    let planes = plan.alpha_planes.clone();
    let depth = plan.depth;
    let depth_fold = plan.depth_fold;
    let viewport_fold = plan.viewport_fold;
    let selects =
        selects_viewport(plan).filter(|_| depth_fold.is_some() || viewport_fold.is_some());
    let (stencil_bits, stencil) = (plan.stencil_bits, plan.stencil_value);
    let primitive_id = plan.primitive_id;
    // The private masks: the pixel's ANDed into the function's own `[[sample_mask]]` output
    // where this return stores one, else stored as that output.
    let private_mask = plan.private_mask;
    let mut masked = false;
    // The private alpha test, before any output is stored: a failing fragment is killed there.
    if let (Some(v), Some(test)) = (v, plan.alpha_test) {
        let x = cx.operand(fb, v)?;
        alpha_test(cx, fb, test, x, returned)?;
    }
    // The stencil output's bit, before any output is stored: a fragment the draw does not keep
    // is killed.
    if let (Some(v), Some(field)) = (v, stencil_bits) {
        let x = cx.operand(fb, v)?;
        stencil_bit(cx, fb, field, x, returned)?;
    }
    // Or its value, which a function may write alone.
    if let (Some(v), Some(value)) = (v, stencil) {
        let x = cx.operand(fb, v)?;
        let output = returned.field(fb, x, value.field)?;
        let stored = stencil_value(cx, fb, output, value.front)?;
        store(cx, fb, &value.link, stored)?;
    }
    match (v, returned) {
        (None, Returned::Void) => {}
        (None, _) => return Err(cx.fail("an entry with outputs returns no value")),
        (Some(v), Returned::Void) => {
            return Err(cx.fail(format!("the entry returns {v:?} without outputs")))
        }
        // Every output is gated off: the value is stored nowhere.
        (Some(_), _) if outputs.is_empty() => {}
        (Some(v), _) => {
            let x = cx.operand(fb, v)?;
            // The function's point size, which its position reads too.
            let size = outputs
                .iter()
                .find(|o| point_size_object(&cx.plan.families.stage_io.objects, o.link.object));
            let size = match size {
                Some(o) => Some(output_part(cx, fb, x, returned, o)?),
                None => None,
            };
            // The viewport the vertex selects, whose folds its position takes.
            let folds = match &selects {
                Some(o) => {
                    let index = output_part(cx, fb, x, returned, o)?;
                    Some(viewport_folds(cx, fb, index)?)
                }
                None => None,
            };
            for o in &outputs {
                let part = output_part(cx, fb, x, returned, o)?;
                let part =
                    match point_size_object(&cx.plan.families.stage_io.objects, o.link.object) {
                        true => vertex_point_size(fb, part)?,
                        false => part,
                    };
                if depth == Some(o.link.object) {
                    if let Some(drop) = nan_drop(cx)? {
                        drop_nan_depth(fb, part, drop)?;
                    }
                }
                let part = match depth_fold.filter(|f| f.position == o.link.object) {
                    Some(f) => fold_depth_range(cx, fb, part, f, folds)?,
                    None => part,
                };
                let part = match viewport_fold == Some(o.link.object) {
                    true => fold_viewport(cx, fb, part, folds)?,
                    false => part,
                };
                let object = cx.plan.families.stage_io.objects.get(o.link.object);
                let part = match (size, object) {
                    (
                        Some(size),
                        Some(IoObject::Builtin {
                            builtin: crate::spv::BuiltIn::Position,
                            dir: IoDir::Output,
                            ..
                        }),
                    ) => sized_position(fb, part, size)?,
                    _ => part,
                };
                let part = match private_mask.filter(|m| m.object == o.link.object) {
                    Some(m) => {
                        masked = true;
                        let mask = private_mask_value(cx, fb, m)?;
                        fb.binary(BinOp::BitwiseAnd, part, mask)?
                    }
                    None => part,
                };
                store(cx, fb, &o.link, part)?;
            }
            for s in &seconds {
                let first = returned.field(fb, x, s.field)?;
                let first = match s.opaque {
                    true => opaque(fb, s.link.form, first)?,
                    false => first,
                };
                let second = rotated_second(fb, s, first)?;
                store(cx, fb, &s.link, second)?;
            }
            for plane in &planes {
                let first = returned.field(fb, x, plane.field)?;
                let first = match plane.opaque {
                    true => opaque(fb, plane.form, first)?,
                    false => first,
                };
                let alpha = extended_unorm_color::plane_value(fb, plane.e, plane.form, first)?;
                store(cx, fb, &plane.link, alpha)?;
            }
        }
    }
    if let Some(m) = private_mask.filter(|_| !masked) {
        let link = Link {
            object: m.object,
            place: Place::Element0,
            form: fetch::u32_scalar(),
        };
        let mask = private_mask_value(cx, fb, m)?;
        store(cx, fb, &link, mask)?;
    }
    // The primitive ID of the primitive the vertex provokes, wherever the function returns its
    // outputs.
    if let (Some(_), Some(p)) = (v, primitive_id) {
        store_primitive_id(cx, fb, p)?;
    }
    // A rate-mapped pass's region drawn among others: its draw's index selects its viewport.
    if let (Some(_), Some(r)) = (v, cx.plan.families.stage_io.region_viewport) {
        let index = fetch::load_raw_builtin(cx, fb, r.draw_index)?;
        let link = Link {
            object: r.viewport,
            place: Place::Whole,
            form: fetch::u32_scalar(),
        };
        store(cx, fb, &link, index)?;
    }
    if let Some(i) = point {
        let g = global(cx, i)?;
        let p = fb.module().global_value(g)?;
        let f32_ = fb.f32_ty()?;
        let one = fb.scalar_value(f32_, u64::from(1.0f32.to_bits()))?;
        fb.store(p, one, MemAccess::default())?;
    }
    Ok(())
}

/// Metal's largest point, in pixels: a `[[point_size]]` past it draws as this size (an Apple M4;
/// bracketed in `(510.996, 511.004]`), where a Vulkan device clamps only to its own
/// `pointSizeRange`, up to 2047.94 on the RTX 5080 and 8191.875 on RADV.
pub(crate) const METAL_POINT_SIZE_LIMIT: f32 = 511.0;

/// Whether interface object `object` of `objects` is the `PointSize` output, whose stores take
/// Metal's largest point ([`metal_point_size`]).
fn point_size_object(objects: &[IoObject], object: usize) -> bool {
    matches!(
        objects.get(object),
        Some(IoObject::Builtin {
            builtin: crate::spv::BuiltIn::PointSize,
            dir: IoDir::Output,
            ..
        })
    )
}

/// The point size `size` (an `f32`) a vertex or mesh function stores to `PointSize`, as Metal
/// draws it: [`METAL_POINT_SIZE_LIMIT`] where `size` is past it (an infinity too), `size` itself
/// where it is greater than 0 and at most the limit, and 1.0 where it is not greater than 0: a
/// zero, a negative or a NaN, which fails the ordered comparison. Vulkan's points take a
/// `PointSize` greater than zero alone ("The value written to PointSize must be greater than
/// zero"), and 1.0 is the size every device draws, the one a function without `[[point_size]]`
/// writes. A vertex function's point of such a size draws nothing all the same
/// ([`sized_position`]).
pub(crate) fn metal_point_size(fb: &mut FunctionBuilder<'_>, size: SValue) -> BResult<SValue> {
    let f32_ = fb.f32_ty()?;
    let mut float =
        |value: f32| -> BResult<SValue> { fb.scalar_value(f32_, u64::from(value.to_bits())) };
    let limit = float(METAL_POINT_SIZE_LIMIT)?;
    let zero = float(0.0)?;
    let one = float(1.0)?;
    let past = fb.binary(BinOp::FOrdGreaterThan, size, limit)?;
    let held = fb.select(past, limit, size)?;
    let positive = fb.binary(BinOp::FOrdGreaterThan, size, zero)?;
    fb.select(positive, held, one)
}

/// The point size a vertex function stores of its `[[point_size]]` `size`: [`metal_point_size`]'s
/// for a pipeline that draws points, and 1.0 for one that draws a triangle's vertices as points
/// (`VK_POLYGON_MODE_POINT`), which Vulkan sizes by the same output and Metal draws one pixel wide
/// whatever the function writes (an Apple M3 Max). `SpecKey::PolygonPoints` names the second; a
/// function that states 1.0 needs neither.
fn vertex_point_size(fb: &mut FunctionBuilder<'_>, size: SValue) -> BResult<SValue> {
    let stored = metal_point_size(fb, size)?;
    let stated = fb.member_source(size).unwrap_or(size);
    let one = u64::from(1.0f32.to_bits());
    if fb.const_scalar(stated)? == Some(one) {
        return Ok(stored);
    }
    let f32_ = fb.f32_ty()?;
    let one = fb.scalar_value(f32_, one)?;
    let bool_ = fb.module().ty(SType::Bool)?;
    let polygons = (fb.module()).spec(SpecKey::PolygonPoints, bool_, ConstBits(0))?;
    let polygons = fb.module().const_value(polygons)?;
    fb.select(polygons, one, stored)
}

/// The clip-space x of a point that draws nothing ([`sized_position`]), at a w of 1: outside the
/// clip volume, where Vulkan discards a point (`VK_POINT_CLIPPING_BEHAVIOR_ALL_CLIP_PLANES`), and,
/// where a device clips points by the function's own clip distances alone, 65536 widths of the
/// viewport past its left edge, outside every render area.
const NO_PLACE: f32 = 131072.0;

/// The `float4` position a vertex function stores beside the point size `size` (an `f32`), as
/// Metal places a point of it: `position` itself where `size` is greater than 0, and where it is
/// not, a place outside every viewport, so the point draws nothing, as an Apple M3 Max draws one
/// of size 0. A negative or a NaN size draws nothing too; what the M3 Max draws for those does not
/// follow the point's place, and Metal documents neither.
///
/// Only a pipeline that draws points moves a vertex (`SpecKey::PointClass`): the module does not
/// know its topology, and the same function's lines and triangles have no size. The function's
/// other outputs and its writes to memory keep their values.
fn sized_position(fb: &mut FunctionBuilder<'_>, position: SValue, size: SValue) -> BResult<SValue> {
    // The function's own value of the member, where the returned struct shows it.
    let size = fb.member_source(size).unwrap_or(size);
    let stated = fb.const_scalar(size)?;
    if stated.is_some_and(|bits| f32::from_bits(bits as u32) > 0.0) {
        return Ok(position);
    }
    let f32_ = fb.f32_ty()?;
    let mut float =
        |value: f32| -> BResult<SValue> { fb.scalar_value(f32_, u64::from(value.to_bits())) };
    let (far, zero, one) = (float(NO_PLACE)?, float(0.0)?, float(1.0)?);
    let float4 = fb.value_ty(position)?;
    let away = fb.composite_construct(float4, &[far, zero, zero, one])?;
    let positive = fb.binary(BinOp::FOrdGreaterThan, size, zero)?;
    let placed = fb.select(positive, position, away)?;
    let bool_ = fb.module().ty(SType::Bool)?;
    let points = (fb.module()).spec(SpecKey::PointClass, bool_, ConstBits(0))?;
    let points = fb.module().const_value(points)?;
    fb.select(points, placed, position)
}

/// Store the patch's position in its draw, the patch input the control stage writes
/// (`lower::tessellation`), to the primitive ID's varying `object`: the same at every vertex the
/// tessellator makes of the patch, so each fragment of each of its triangles reads it.
fn store_primitive_id(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    object: usize,
) -> BResult<()> {
    let link = Link {
        object,
        place: Place::Whole,
        form: fetch::u32_scalar(),
    };
    let id = crate::lower::tessellation::patch_position(cx, fb)?;
    store(cx, fb, &link, id)
}

/// Output `o`'s part of the returned value `x`, as it is stored: its field, held below its
/// count, and a color's rounding.
fn output_part(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    x: SValue,
    returned: Returned,
    o: &PlannedOutput,
) -> BResult<SValue> {
    let part = match returned {
        _ if o.unwritten => ops::splat(fb, o.link.form, 0)?,
        // A `bool` vector field is held as `u32` lanes of 0 and 1.
        Returned::Struct if o.link.form.is_bool() && o.link.form.lanes > 1 => {
            let x = fb.composite_extract(x, &[o.field])?;
            ops::member_to_bools(fb, x, o.link.form.lanes)?
        }
        // A scalar colour inserted in a returned struct can go straight to the store.
        // A later insert of another field leaves that value unchanged. Keep the extract
        // where no dominating source supplies the whole member.
        Returned::Struct if o.color.is_some() && o.link.form.lanes == 1 => {
            let field = fb.composite_extract(x, &[o.field])?;
            fb.member_source(field).unwrap_or(field)
        }
        returned => returned.field(fb, x, o.field)?,
    };
    let part = match o.below {
        Some(count) => below_count(cx, fb, part, count)?,
        None => part,
    };
    // A rotated output's alpha is replaced as its channels rotate, below.
    let form = o.link.form;
    let part = match o.opaque && !o.rotated {
        true => opaque(fb, form, part)?,
        false => part,
    };
    let part = match o.color {
        Some(color) => match (
            cx.plan.families.stage_io.words_written.get(&color).copied(),
            cx.plan.families.stage_io.extended.get(&color).copied(),
            cx.plan
                .families
                .stage_io
                .extended_unorm
                .get(&color)
                .copied(),
        ) {
            (Some(w), _, _) => word_color::encode(fb, w, (form, part))?,
            (None, Some(e), _) => extended_color::encode(fb, e, form, part)?,
            (None, None, Some(e)) => extended_unorm_color::encode(cx, fb, color, e, form, part)?,
            (None, None, None) => color_write::round(cx, fb, color, form, part)?,
        },
        None => part,
    };
    // An RGBX attachment (`ColorForm::XChannel`): the store writes X as the bits of the green
    // field they store, so the image's fourth channel takes the green one's, after conversion.
    let part = match o.x_channel {
        true => fb.vector_shuffle(part, part, &[0, 1, 2, 1])?,
        false => part,
    };
    // Metal's red, green, blue and alpha, held as the image's green, blue, alpha and red; an
    // image holding Metal's alpha in red takes that alpha in its alpha lane as well. Under alpha to
    // one the image's red takes one, and that alpha lane the function's alpha, which alpha to
    // coverage reads.
    let (red, alpha) = match o.opaque {
        true => (ops::splat(fb, form, one_bits(form))?, 4),
        false => (part, 3),
    };
    let part = match (o.rotated, o.alpha_red) {
        (true, false) => fb.vector_shuffle(part, red, &[alpha, 0, 1, 2])?,
        (true, true) => fb.vector_shuffle(part, red, &[alpha, 0, 1, 3])?,
        (false, _) => part,
    };
    Ok(part)
}

/// The bits [`ops::splat`] takes for 1 in a floating-point `form`.
fn one_bits(form: Form) -> u64 {
    match form.float_fmt() {
        Some(crate::lower::arith::FloatFmt::F64) => 1.0f64.to_bits(),
        _ => u64::from(1.0f32.to_bits()),
    }
}

/// The color output `x` of `form` with Metal's alpha to one applied. An output of fewer lanes than
/// four returns no alpha: the formats that take one fill it with one as they store
/// (`extended_color::four_lanes`).
fn opaque(fb: &mut FunctionBuilder<'_>, form: Form, x: SValue) -> BResult<SValue> {
    if form.lanes != 4 {
        return Ok(x);
    }
    let ones = ops::splat(fb, form, one_bits(form))?;
    fb.vector_shuffle(x, ones, &[0, 1, 2, 7])
}

/// The second output `s` holds beside the first output `first`, as the function returns it
/// (`HeldColor::factors`): each channel of the image a copy of one of `first`'s
/// channels, or `0` or `1`, so the blend's `SRC1` factors read the values Metal's factors read.
fn rotated_second(
    fb: &mut FunctionBuilder<'_>,
    s: &RotatedSecond,
    first: SValue,
) -> BResult<SValue> {
    use crate::pipeline::lower_inputs::FactorLane;
    if s.lanes == [FactorLane::Output(3); 4] {
        let form = s.link.form;
        if form.lanes == 3 {
            return ops::splat(fb, Form { lanes: 4, ..form }, one_bits(form));
        }
        return fb.vector_shuffle(first, first, &[3; 4]);
    }
    // `(0, 1, 0, 0)`, whose first two lanes the shuffle below reads as 4 and 5.
    let zero = ops::splat(fb, s.link.form, 0)?;
    let ones = ops::splat(fb, s.link.form, one_bits(s.link.form))?;
    let constants = fb.vector_shuffle(zero, ones, &[0, 4, 0, 0])?;
    let lanes = s.lanes.map(|l| match l {
        FactorLane::Zero => 4,
        FactorLane::One => 5,
        FactorLane::Output(m) => u32::from(m),
    });
    fb.vector_shuffle(first, constants, &lanes)
}

/// How a return drops a positive NaN depth, which fails Metal's depth test (`drop_nan_depth`).
#[derive(Clone, Copy, Debug)]
enum NanDrop {
    /// Kill the invocation there (`FragmentPlan::return_kill`).
    Kill(KillForm),
    /// Inside an interlocked body, record it in the `discarded` predicate: the writes at the
    /// return skip it, and the entry kills it after the critical section, as Vulkan's tests would
    /// drop an output.
    Record(GlobalId),
}

/// Kill the fragment whose returned value `x` fails the pipeline's private alpha test `test`
/// (`LoweringInputs::alpha_test`), as Metal tests it after the function runs (probes on an
/// Apple M3 Max): color 0's alpha and the encoder's reference are each clamped to `[0, 1]`, a NaN
/// taken as 0, and converted to an 8-bit unorm code from the exact product with 255 rounded to
/// nearest, as Metal stores an 8-bit unorm channel, whatever the attachment's format; the codes
/// are compared, and a fragment whose comparison fails writes nothing and counts no visibility.
/// The reference's code is `PushField::AlphaTestReference`, which the consumer converts
/// (`bind::alpha_test_code`); `Never` kills every fragment and reads no reference. Inside an
/// interlocked body the failure is recorded in the `discarded` predicate, as a NaN depth's is
/// ([`nan_drop`]).
fn alpha_test(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    test: AlphaTest,
    x: SValue,
    returned: Returned,
) -> BResult<()> {
    use crate::metal::CompareFunction as F;
    let Some(drop) = nan_drop(cx)? else {
        return Err(cx.fail("an alpha test in a function that loops over its covered samples"));
    };
    let fails = match test.function {
        F::Never => {
            let bool_ = fb.module().ty(SType::Bool)?;
            fb.scalar_value(bool_, 1)?
        }
        function => {
            let color = returned.field(fb, x, test.field)?;
            let alpha = fb.composite_extract(color, &[3])?;
            let scalar = Form {
                held: Held::Float(FloatFmt::F32),
                lanes: 1,
            };
            let code = crate::lower::arith::color_write::unorm8_code(fb, scalar, alpha)?;
            let u32_ = fb.uint_ty(32)?;
            let code = fb.convert(ConvOp::ConvertFToU, code, u32_)?;
            let reference = cx.push_field(fb, PushField::AlphaTestReference)?;
            let op = match function {
                F::Less => BinOp::UGreaterThanEqual,
                F::Equal => BinOp::INotEqual,
                F::LessEqual => BinOp::UGreaterThan,
                F::Greater => BinOp::ULessThanEqual,
                F::NotEqual => BinOp::IEqual,
                F::GreaterEqual => BinOp::ULessThan,
                _ => return Err(cx.fail("an alpha test of a comparison that tests nothing")),
            };
            fb.binary(op, code, reference)?
        }
    };
    match drop {
        NanDrop::Kill(form) => crate::lower::fragment::kill_if(fb, fails, form),
        NanDrop::Record(discarded) => {
            let p = fb.module().global_value(discarded)?;
            let was = fb.load(p, MemAccess::default())?;
            let now = fb.binary(BinOp::LogicalOr, was, fails)?;
            fb.store(p, now, MemAccess::default())
        }
    }
}

/// A fragment function's `[[stencil]]` output on a device without stencil export
/// (`RuntimeFact::StencilBitDraws`), field `field` of the returned `x`: where the draw's
/// `PushField::StencilBit` `k` is below 8 and bit `k` of the output is 0, the fragment is killed,
/// and at 8 or more every fragment is kept. The shift takes `k`'s low 3 bits, so no shift reaches
/// the value's width.
fn stencil_bit(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    field: u32,
    x: SValue,
    returned: Returned,
) -> BResult<()> {
    let Some(form) = cx.plan.families.fragment.return_kill() else {
        return Err(
            cx.fail("a stencil output drawn by bits in a function whose returns cannot kill")
        );
    };
    let value = returned.field(fb, x, field)?;
    let bit = cx.push_field(fb, PushField::StencilBit)?;
    let low = fb.u32_value(7)?;
    let shift = fb.binary(BinOp::BitwiseAnd, bit, low)?;
    let shifted = fb.binary(BinOp::ShiftRightLogical, value, shift)?;
    let one = fb.u32_value(1)?;
    let held = fb.binary(BinOp::BitwiseAnd, shifted, one)?;
    let zero = fb.u32_value(0)?;
    let lacks = fb.binary(BinOp::IEqual, held, zero)?;
    let eight = fb.u32_value(8)?;
    let tested = fb.binary(BinOp::ULessThan, bit, eight)?;
    let kill = fb.binary(BinOp::LogicalAnd, tested, lacks)?;
    crate::lower::fragment::kill_if(fb, kill, form)
}

/// What a fragment whose `[[stencil]]` output is `output` stores at its color location
/// (`RuntimeFact::StencilValues`): the output's bits that its face's half of
/// `PushField::StencilFaces` names over 255, which an 8-bit unsigned normalized component holds as
/// that code; 1, where a fragment wrote; 0; and, as the blend's weight, 1 where the half says the
/// face writes, else 0.
fn stencil_value(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    output: SValue,
    front: usize,
) -> BResult<SValue> {
    let faces = cx.push_field(fb, PushField::StencilFaces)?;
    let front = fetch::load_raw_builtin(cx, fb, front)?;
    let (none, half) = (fb.u32_value(0)?, fb.u32_value(16)?);
    let past = fb.select(front, none, half)?;
    let face = fb.binary(BinOp::ShiftRightLogical, faces, past)?;
    let kept = fb.binary(BinOp::BitwiseAnd, output, face)?;
    let byte = fb.u32_value(0xff)?;
    let code = fb.binary(BinOp::BitwiseAnd, kept, byte)?;
    let float = fb.module().f32_ty()?;
    let code = fb.convert(ConvOp::ConvertUToF, code, float)?;
    let most = fb.f32_value(255.0)?;
    let value = fb.binary(BinOp::FDiv, code, most)?;
    let written = fb.u32_value(0x100)?;
    let writes = fb.binary(BinOp::BitwiseAnd, face, written)?;
    let writes = fb.binary(BinOp::INotEqual, writes, none)?;
    let (zero, one) = (fb.f32_value(0.0)?, fb.f32_value(1.0)?);
    let weight = fb.select(writes, one, zero)?;
    let vec4 = fb.module().ty(SType::Vector {
        elem: float,
        len: 4,
    })?;
    fb.composite_construct(vec4, &[value, one, zero, weight])
}

/// How the entry's returns drop a positive NaN depth, or `None` in a function looping over its
/// covered samples, where a kill would drop every sample's outputs.
fn nan_drop(cx: &mut EmitCx<'_>) -> BResult<Option<NanDrop>> {
    let fragment = &cx.plan.families.fragment;
    if let Some(form) = fragment.return_kill() {
        return Ok(Some(NanDrop::Kill(form)));
    }
    if fragment.interlock.is_none() {
        return Ok(None);
    }
    match cx.decl.families.fragment.discarded {
        Some(discarded) => Ok(Some(NanDrop::Record(discarded))),
        None => Err(cx.fail("an interlocked depth output without its discard predicate")),
    }
}

/// Drop the invocation where `depth`, a fragment function's depth output, is a positive NaN, by
/// `drop` ([`nan_drop`]). Metal stores a depth through any viewport by its bits (Metal probes, an
/// M3 Max and an M4 alike): a value with the sign bit set (a negative value, -0, a negative
/// denormal, -inf, a negative NaN) as +0, one past 1 up to +inf as 1, and any other unchanged.
/// Nothing here clamps a depth, and Vulkan clamps one only under depth clamp, to the viewport's
/// depth range. Without it "If zf is not in the range [zmin, zmax], then zf is undefined following
/// this step" ("Depth Clamping and Range Adjustment"), the range the viewport's, so a depth past
/// it is the device's; only `depthClampZeroOne`, which no profile enables, states Metal's clamp to
/// `[0, 1]`. A positive NaN fails Metal's depth test, `Always` included:
/// neither depth nor color is written and no sample counts, which the drop gives too, though Metal
/// also runs the stencil's depth-fail operation. The drop is capability on every profile: no device
/// has a defined form, since a NaN lies in no range and a clamp of one is not stated either, and a
/// device that clamps the depth itself stores a NaN as anything (ANV: 0, its color written).
fn drop_nan_depth(fb: &mut FunctionBuilder<'_>, depth: SValue, drop: NanDrop) -> BResult<()> {
    let u32_ = fb.uint_ty(32)?;
    let bits = fb.convert(ConvOp::Bitcast, depth, u32_)?;
    let sign = fb.u32_value(0x8000_0000)?;
    let inf = fb.u32_value(f32::INFINITY.to_bits())?;
    let past_inf = fb.binary(BinOp::UGreaterThan, bits, inf)?;
    let positive = fb.binary(BinOp::ULessThan, bits, sign)?;
    let nan = fb.binary(BinOp::LogicalAnd, past_inf, positive)?;
    match drop {
        NanDrop::Kill(form) => crate::lower::fragment::kill_if(fb, nan, form),
        NanDrop::Record(discarded) => {
            let p = fb.module().global_value(discarded)?;
            let was = fb.load(p, MemAccess::default())?;
            let now = fb.binary(BinOp::LogicalOr, was, nan)?;
            fb.store(p, now, MemAccess::default())
        }
    }
}

/// The output of a vertex function's plan that selects its viewport: its `ViewportIndex`, 0 at or
/// past the draw's count.
fn selects_viewport(plan: &StageIoPlan) -> Option<PlannedOutput> {
    let selects = |o: &&PlannedOutput| o.below == Some(PushField::ViewportCount);
    plan.outputs.iter().find(selects).copied()
}

/// The device address (a `u64`, a multiple of 32) of the folds of viewport `index` in
/// `PushField::ViewportFolds`, which lies in the stage's parameter block: its depth range's `uvec4`
/// and, 16 bytes past it, its map's. `index` is below the draw's viewport count, or 0.
fn viewport_folds(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    index: SValue,
) -> BResult<SValue> {
    let placed = cx.plan.push.fields.iter().find_map(|f| match f.loc {
        PushLoc::ArgumentTable { offset } if f.field == PushField::ViewportFolds => Some(offset),
        _ => None,
    });
    let Some(offset) = placed else {
        return Err(cx.fail("the viewports' folds outside the parameter block"));
    };
    let block = cx.push_field(fb, PushField::ArgumentTableAddress)?;
    let u64_ = fb.uint_ty(64)?;
    let index = fb.convert(ConvOp::UConvert, index, u64_)?;
    let size = fb.u64_value(32)?;
    let past = fb.binary(BinOp::IMul, index, size)?;
    let first = fb.u64_value(u64::from(offset))?;
    let first = fb.binary(BinOp::IAdd, block, first)?;
    fb.binary(BinOp::IAdd, first, past)
}

/// The four words of a fold of the vertex's position: `pushed`'s, or, at `folds`, the address of
/// the folds of the viewport the vertex selects ([`viewport_folds`]), the `uvec4` `at` bytes past
/// it.
fn fold_words(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    pushed: PushField,
    folds: Option<(SValue, u32)>,
) -> BResult<[SValue; 4]> {
    let (words, path): (SValue, &[u32]) = match folds {
        Some((folds, at)) => {
            let u32_ = fb.uint_ty(32)?;
            let uvec4 = fb.module().ty(SType::Vector { elem: u32_, len: 4 })?;
            let at = fb.u64_value(u64::from(at))?;
            let at = fb.binary(BinOp::IAdd, folds, at)?;
            let place = fb.device_place_read_only(at, uvec4)?;
            let aligned = MemAccess {
                aligned: Some(16),
                ..MemAccess::default()
            };
            (fb.load(place, aligned)?, &[])
        }
        None => (cx.push_field(fb, pushed)?, &[0]),
    };
    let mut word = |i: u32| fb.composite_extract(words, &[path, &[i]].concat());
    Ok([word(0)?, word(1)?, word(2)?, word(3)?])
}

/// The position `position` (a `float4`) of a vertex function compiled under
/// `LoweringInputs::depth_range_fold`, its z folded through the draw's viewport depth range
/// (`DepthFold`): `znear * w + (zfar - znear) * z`, `[znear, zfar - znear]` the bits of
/// `PushField::DepthRangeFold`, so a viewport of depths `[0, 1]` maps it to Metal's window z,
/// `znear + z / w * (zfar - znear)`. It stores `z` and `w - z`, of the z the function returned,
/// to the fold's two clip distances, which clip the draw to Metal's `0 <= z <= w` where the
/// consumer's depth clamping leaves z unclipped, and 0 to both, which clip nothing, where the
/// field's third word is 0. A function that selects its viewport reads the field's words for that
/// one at `folds` ([`viewport_folds`]). The arithmetic is the device's
/// (`PrecisionNote::DeviceArithmetic`).
fn fold_depth_range(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    position: SValue,
    fold: DepthFold,
    folds: Option<SValue>,
) -> BResult<SValue> {
    let f32_ = fb.f32_ty()?;
    let folds = folds.map(|folds| (folds, 0));
    let [near, span, clips, _] = fold_words(cx, fb, PushField::DepthRangeFold, folds)?;
    let near = fb.convert(ConvOp::Bitcast, near, f32_)?;
    let span = fb.convert(ConvOp::Bitcast, span, f32_)?;
    let z = fb.composite_extract(position, &[2])?;
    let w = fb.composite_extract(position, &[3])?;
    let at_near = fb.binary(BinOp::FMul, near, w)?;
    let across = fb.binary(BinOp::FMul, span, z)?;
    let folded = fb.binary(BinOp::FAdd, at_near, across)?;
    let g = global(cx, fold.clip)?;
    let base = fb.module().global_value(g)?;
    let below_w = fb.binary(BinOp::FSub, w, z)?;
    let none = fb.u32_value(0)?;
    let clipped = fb.binary(BinOp::INotEqual, clips, none)?;
    let kept = fb.f32_value(0.0)?;
    for (k, distance) in [(fold.first, z), (fold.first + 1, below_w)] {
        let distance = fb.select(clipped, distance, kept)?;
        let at = fb.u32_value(k)?;
        let p = fb.access_chain(base, &[at])?;
        fb.store(p, distance, MemAccess::default())?;
    }
    fb.composite_insert(folded, position, &[2])
}

/// The position `position` (a `float4`) of a vertex function compiled under
/// `LoweringInputs::viewport_fold`, its x and y through the map of the draw's viewport:
/// `sx * x + tx * w` and `sy * y + ty * w`, `[sx, tx, sy, ty]` the bits of
/// `PushField::ViewportFold`, or of the viewport it selects at `folds` ([`viewport_folds`]). The
/// arithmetic is the device's (`PrecisionNote::DeviceArithmetic`).
fn fold_viewport(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    position: SValue,
    folds: Option<SValue>,
) -> BResult<SValue> {
    let f32_ = fb.f32_ty()?;
    let folds = folds.map(|folds| (folds, 16));
    let map = fold_words(cx, fb, PushField::ViewportFold, folds)?;
    let w = fb.composite_extract(position, &[3])?;
    let mut folded = position;
    let [sx, tx, sy, ty] = map;
    for (axis, [scale, offset]) in (0..).zip([[sx, tx], [sy, ty]]) {
        let scale = fb.convert(ConvOp::Bitcast, scale, f32_)?;
        let offset = fb.convert(ConvOp::Bitcast, offset, f32_)?;
        let at = fb.composite_extract(position, &[axis])?;
        let scaled = fb.binary(BinOp::FMul, scale, at)?;
        let moved = fb.binary(BinOp::FMul, offset, w)?;
        let sum = fb.binary(BinOp::FAdd, scaled, moved)?;
        folded = fb.composite_insert(sum, folded, &[axis])?;
    }
    Ok(folded)
}

/// A vertex function's index `index` (an integer held zero-extended in its 32-bit container)
/// where it is below the `u32` count push field `count`, and 0 where it is not:
///
/// - the viewport index below the draw's viewport count (`PushField::ViewportCount`), as Metal
///   draws an index at or past it through viewport 0. A count of 0, which the consumer writes for
///   an encoder whose viewports were never set, keeps every index 0, as Metal's one default
///   viewport does;
/// - the render target slice index below the pass's `renderTargetArrayLength`
///   (`PushField::RenderTargetArrayLength`), as Metal renders the pass's first layer for an index
///   at or past it. Only a pass of at least two layers runs the variant that reads it.
fn below_count(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    index: SValue,
    count: PushField,
) -> BResult<SValue> {
    let count = cx.push_field(fb, count)?;
    let below = fb.binary(BinOp::ULessThan, index, count)?;
    let zero = fb.u32_value(0)?;
    fb.select(below, index, zero)
}

/// The element type of a user variable of class `numeric`: 32-bit.
fn io_elem(mb: &mut ModuleBuilder, numeric: IoNumeric) -> BResult<TypeId> {
    match numeric {
        IoNumeric::Float => mb.f32_ty(),
        IoNumeric::Uint => mb.uint_ty(32),
        IoNumeric::Sint => mb.ty(SType::Int {
            width: 32,
            signed: true,
        }),
    }
}

/// Store output part `x` (in its lowered representation, which is the interface type, except a
/// `bool`, carried as `uint` 1 or 0, and an integer declared `int`, whose bits are stored by
/// `OpBitcast`, a narrow one's sign-extended) through `link`.
fn store(cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>, link: &Link, x: SValue) -> BResult<()> {
    let x = if bool_as_integer(cx, link) {
        let one = ops::splat(fb, uint_lanes(link.form), 1)?;
        let zero = ops::splat(fb, uint_lanes(link.form), 0)?;
        fb.select(x, one, zero)?
    } else if let Some(IoObject::User {
        numeric: IoNumeric::Sint,
        components,
        ..
    }) = cx.plan.families.stage_io.objects.get(link.object)
    {
        let components = *components;
        let elem = io_elem(fb.module(), IoNumeric::Sint)?;
        let ty = if components == 1 {
            elem
        } else {
            fb.module().ty(SType::Vector {
                elem,
                len: components,
            })?
        };
        let narrow = u64::from(32u8.saturating_sub(link.form.bits()));
        if narrow == 0 {
            fb.convert(ConvOp::Bitcast, x, ty)?
        } else {
            // Held zero-extended: its sign bit to the top, and back down.
            let by = ops::splat(fb, uint_lanes(link.form), narrow)?;
            let up = fb.binary(BinOp::ShiftLeftLogical, x, by)?;
            let up = fb.convert(ConvOp::Bitcast, up, ty)?;
            fb.binary(BinOp::ShiftRightArithmetic, up, by)?
        }
    } else {
        x
    };
    // A varying declared wider than the value (`LoweringInputs::widened_varyings`): its lanes
    // first, 0 in every lane past them.
    let sp = &cx.plan.families.stage_io;
    let widened = match sp.objects.get(link.object) {
        Some(&IoObject::User {
            numeric,
            components,
            ..
        }) if sp.widened.contains(&link.object) => Some((numeric, components)),
        _ => None,
    };
    let x = match widened {
        Some((numeric, components)) if components > link.form.lanes => {
            let elem = io_elem(fb.module(), numeric)?;
            let zero = fb.scalar_value(elem, 0)?;
            let ty = fb.module().ty(SType::Vector {
                elem,
                len: components,
            })?;
            let mut parts = vec![x];
            parts.resize(usize::from(components - link.form.lanes) + 1, zero);
            fb.composite_construct(ty, &parts)?
        }
        Some(_) => return Err(cx.fail("a varying widened to no more lanes than it holds")),
        None => x,
    };
    match link.place {
        Place::Weights { .. } => Err(cx.fail("an output stored through the barycentric weights")),
        Place::Whole | Place::Element0 => {
            let p = pointer(cx, fb, link)?;
            fb.store(p, x, MemAccess::default())
        }
        Place::Spread(n) => {
            let g = global(cx, link.object)?;
            let base = fb.module().global_value(g)?;
            for k in 0..n {
                let e = fb.composite_extract(x, &[k])?;
                let kc = fb.u32_value(k)?;
                let p = fb.access_chain(base, &[kc])?;
                fb.store(p, e, MemAccess::default())?;
            }
            Ok(())
        }
    }
}

/// Declare the stage interface's variables and add its entry execution modes to `modes`.
pub fn declare(
    mb: &mut ModuleBuilder,
    plan: &Plan,
    modes: &mut Vec<ExecMode>,
) -> BResult<Declared> {
    let sp = &plan.families.stage_io;
    let mut d = Declared::default();
    if sp.plane_coord.is_some() {
        let f32_ = mb.f32_ty()?;
        d.plane_w = Some(plane_of(mb, f32_)?);
    }
    // The sample-qualified varyings a looping entry reads at every sample before the loop, and
    // how many samples.
    let before_loop = plan
        .families
        .fragment
        .coverage
        .and_then(|c| c.samples_before_loop);
    let read_before_loop: BTreeSet<usize> = sp
        .params
        .iter()
        .filter_map(|p| match p.source {
            Source::AtLoopSample(link) if before_loop.is_some() => Some(link.object),
            _ => None,
        })
        .collect();
    for (i, o) in sp.objects.iter().enumerate() {
        let g = match o {
            IoObject::User {
                key,
                dir,
                numeric,
                components,
                deco,
            } => {
                let elem = io_elem(mb, *numeric)?;
                let ty = if *components == 1 {
                    elem
                } else {
                    mb.ty(SType::Vector {
                        elem,
                        len: *components,
                    })?
                };
                let at_every_sample = match (before_loop, read_before_loop.contains(&i)) {
                    (Some(n), true) => Some(n),
                    _ => sp.every_sample.get(&i).copied(),
                };
                if let Some(n) = at_every_sample {
                    let u32_ = mb.uint_ty(32)?;
                    let len = mb.scalar_const(u32_, u64::from(n))?;
                    let array = mb.ty(SType::Array {
                        elem: ty,
                        len,
                        stride: None,
                    })?;
                    d.at_samples
                        .insert(i, mb.plain_global(StorageClass::Private, array, None)?);
                }
                if sp.planes.contains_key(&i) {
                    d.planes.insert(i, plane_of(mb, ty)?);
                }
                let g = mb.io(key.clone(), *dir, ty, *deco)?;
                // An input of a key the mesh function writes per primitive.
                if *dir == IoDir::Input && sp.interface.primitive_inputs.binary_search(key).is_ok()
                {
                    mb.per_primitive(g)?;
                }
                g
            }
            IoObject::Builtin {
                builtin,
                dir,
                shape,
                enabler,
            } => {
                let ty = shape.spirv_type(mb)?;
                let g = mb.builtin(*builtin, *dir, ty)?;
                if let Some(cap) = enabler {
                    mb.enable_builtin(g, *cap)?;
                }
                g
            }
        };
        d.globals.push(g);
    }
    if let Some(g) = sp.invariant.and_then(|i| d.globals.get(i)) {
        mb.invariant(*g)?;
    }
    modes.extend(sp.modes.iter().copied());
    Ok(d)
}
