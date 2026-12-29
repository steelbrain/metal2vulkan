//! What the commands a function encodes into an indirect command buffer draw and compute.
//!
//! The function reaches the buffer through its `gpuResourceID`, the `command_buffer` member of an
//! argument buffer, and writes a command as the host does. The encoding, any reset and the
//! execution lie in one command buffer. Each scene draws triangles, patches or points whose texels
//! name the command, the vertex and the instance that drew them, so a command that kept another's
//! buffer, index or base reads as another word.
//!
//! | case | what its functions encode |
//! |---|---|
//! | [`DEPTH_PREPASS`] | a culled depth pass: the kept chunks' indexed draws, counted into the range the execution reads, at a vertex stride of the layout or of the command |
//! | [`READ_BUFFERS`] | a draw whose counts the kernel reads from the very buffers it binds to it |
//! | [`READ_INDICES`] | indexed triangles and patches whose counts the kernel reads from the buffers of their indices and factors |
//! | [`EXTRAS`] | resets of commands the host encoded; and what a host's command binds: a buffer read before its address, and fourteen buffers |
//! | [`HOST_LINES`] | resets of two commands of a buffer in which the host encoded draws of lines too |
//! | [`ARGUMENTS`], [`INHERITED_ARGUMENTS`] | indexed draws whose fragment function reads an argument buffer, over buffers of their own and over the encoder's |
//! | [`ATTRIBUTES`] | draws whose vertex function fetches its attributes: lists, a strip, indexed lists and a stride of the command's own |
//! | [`PATCH_SCALE`] | patch draws, each at a tessellation factor scale of its own |
//! | [`TYPED`] | draws whose primitive type the kernel reads from memory |
//! | [`SEVERAL`] | draws of points, lines and triangles in one buffer, in order over one another, by a range a buffer holds, over and beside the host's strips, and encoded again between two executions |
//! | [`ROUTED`] | commands of a buffer beside the pipeline state they set, both of one argument buffer |
//! | [`HOSTS`] | commands beside what only the host sets: copies of commands that each have a pipeline state, and draws into a buffer that holds a strip |
//! | [`COPIED`] | copies of draws with what the host set of them beside their buffers: beside another program's buffer whose commands each have a pipeline state, each with one state, and of three primitive types |
//! | [`STRIPS`] | copies of draws of indexed strips, whose indices each lie at a place of their own |
//! | [`BESIDE_MESHES`] | copies of draws by an encoder that declares a buffer of mesh draws written beside theirs |
//! | [`RESTARTS`] | draws of indexed strips of 16-bit and of 32-bit indices in one buffer, of a type the kernel names or reads and as copies of the host's, those that inherit the encoder's pipeline state and those that have each their own, some of which restart: side by side and over one another |
//! | [`TEXTURED`] | draws a vertex function encodes, each with an argument buffer of its own |
//! | [`VERTEX_TYPES`] | draws of points, lines and strips that vertex functions encode, the buffer declared ahead of the first of them |
//! | [`DISPATCHES`] | dispatches that inherit the encoder's kernel and buffers, and the host's of a kernel that reports its region |
//!
//! # Why this family is safe
//!
//! Every buffer holds at most eight commands, or 96 of one patch, each of at most twelve vertices,
//! two patches or 256 threads. Each count a kernel reads is one this file writes, inside its buffer, and a range the
//! GPU writes counts at most the buffer's commands. No fixture loops.

use crate::case::{Abort, ArgumentSlot, Case, Handle, STAGE_FRAGMENT, STAGE_VERTEX};
use crate::compute_pass::{ComputeStep, Dispatching, PassResource, USAGE_READ, USAGE_WRITE};
use crate::degradation::Degradation;
use crate::indirect_commands::{
    ComputeCommandStep, EncodedCommand, IcbDescriptor, RenderCommandStep,
};
use crate::render::{
    Blend, ColorState, Dispatch, PassColor, PassDepth, RenderPass, RenderPipelineSpec, RenderStep,
    RenderWork, StageFunction, StepResource, TargetSpec, TessellationState, VertexAttribute,
    VertexBufferLayout, VertexLayout, VertexStride,
};
use crate::scene::{Bench, Scene};
use crate::shader_programs::{answer, given, Row, ShaderPrograms};
use crate::texture::{TextureRequest, Upload};
use crate::transcript::Element;
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{
    BlendFactor, ColorWriteMask, CompareFunction, IndexType, IndirectCommandType, PixelFormat,
    PrimitiveType, RenderStages, ResourceUsage, TessellationControlPointIndexType, VertexFormat,
    VertexStepFunction,
};

/// The cases' names.
pub const DEPTH_PREPASS: &str = "kernel-commands-depth-prepass";
pub const READ_BUFFERS: &str = "kernel-commands-of-read-buffers";
pub const READ_INDICES: &str = "kernel-commands-of-read-indices";
pub const EXTRAS: &str = "kernel-commands-resets-and-slots";
pub const HOST_LINES: &str = "kernel-commands-beside-the-hosts-lines";
pub const ARGUMENTS: &str = "kernel-commands-argument-buffers";
pub const INHERITED_ARGUMENTS: &str = "kernel-commands-inherited-argument-buffers";
pub const ATTRIBUTES: &str = "kernel-commands-vertex-attributes";
pub const PATCH_SCALE: &str = "kernel-commands-patch-factor-scales";
pub const TYPED: &str = "kernel-commands-of-read-types";
pub const SEVERAL: &str = "kernel-commands-of-several-types";
pub const ROUTED: &str = "kernel-commands-beside-their-states";
pub const HOSTS: &str = "kernel-commands-beside-the-hosts";
pub const COPIED: &str = "kernel-commands-copied-as-the-host-set-them";
pub const STRIPS: &str = "kernel-commands-copies-of-indexed-strips";
pub const BESIDE_MESHES: &str = "kernel-commands-copied-beside-mesh-draws";
pub const RESTARTS: &str = "kernel-commands-strips-that-restart";
pub const TEXTURED: &str = "vertex-commands-textured";
pub const VERTEX_TYPES: &str = "vertex-commands-of-several-types";
pub const DISPATCHES: &str = "kernel-commands-dispatches";

/// The case of the same kernels, dispatched by an encoder.
pub const REGIONS: &str = "shader-dispatch-regions";

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    vec![
        Box::new(Scene::new(DEPTH_PREPASS, depth_prepass)),
        Box::new(Scene::new(READ_BUFFERS, read_buffers)),
        Box::new(Scene::new(READ_INDICES, read_indices).announcing(&TESSELLATED)),
        Box::new(Scene::new(EXTRAS, extras)),
        Box::new(Scene::new(HOST_LINES, host_lines)),
        Box::new(Scene::new(ARGUMENTS, |b| arguments(b, "ica_own"))),
        Box::new(Scene::new(INHERITED_ARGUMENTS, |b| {
            arguments(b, "ica_inherited")
        })),
        Box::new(Scene::new(ATTRIBUTES, attributes)),
        Box::new(Scene::new(PATCH_SCALE, patch_scales).announcing(&TESSELLATED)),
        Box::new(Scene::new(TYPED, typed).announcing(&BLENDED_POINTS)),
        // The vertex function of these draws writes `[[point_size]]`.
        Box::new(Scene::new(SEVERAL, several).announcing(&[Degradation::DevicePointSize])),
        // Beside it, its fragment's color is a `half4` the state blends.
        Box::new(Scene::new(ROUTED, routed).announcing(&BLENDED_POINTS)),
        Box::new(Scene::new(HOSTS, hosts).announcing(&[Degradation::DevicePointSize])),
        Box::new(Scene::new(COPIED, copied).announcing(&[Degradation::DevicePointSize])),
        Box::new(Scene::new(STRIPS, strips).announcing(&[Degradation::DevicePointSize])),
        Box::new(
            Scene::new(BESIDE_MESHES, beside_meshes).announcing(&[Degradation::DevicePointSize]),
        ),
        Box::new(Scene::new(RESTARTS, restarts)),
        Box::new(Scene::new(TEXTURED, textured).announcing(&BLENDED_POINTS)),
        Box::new(
            Scene::new(VERTEX_TYPES, vertex_types).announcing(&[Degradation::DevicePointSize]),
        ),
        Box::new(Scene::new(DISPATCHES, dispatches)),
        Box::new(ShaderPrograms {
            name: REGIONS,
            rows: regions,
            allowances: Vec::new,
        }),
    ]
}

/// The notices of draws whose vertex function writes `[[point_size]]` and whose fragment's color is a
/// `half4` the state blends.
const BLENDED_POINTS: [Degradation; 2] = [
    Degradation::HalfOutputFastMathBlend,
    Degradation::DevicePointSize,
];

/// The notices a pipeline that tessellates for commands announces, each of which states a scale.
const TESSELLATED: [Degradation; 4] = [
    Degradation::TessellationWinding,
    Degradation::TessellationFactorEdgeCases,
    Degradation::TessellationFactorScale,
    Degradation::TessellationTriangleOrder,
];

/// The target of the draws whose fragments are their words.
const SIZE: [u32; 2] = [16, 8];
/// The rows an instance lies below the one before it.
const ROWS: u32 = 4;
/// What those draws read of the target: its size and that step, in pixels.
const FRAME: [f32; 4] = [SIZE[0] as f32, SIZE[1] as f32, ROWS as f32, 0.0];
/// The commands of the buffers whose draws lie side by side, four pixels each.
const N: u32 = 4;

/// The pixel positions of the triangle of cell `i`, whose hypotenuse passes between pixel centres.
fn cell(i: u32) -> [f32; 6] {
    let x = (4 * i) as f32;
    [x + 0.25, 0.25, x + 3.25, 0.25, x + 0.25, 3.25]
}

/// The positions of every cell's triangle, in order.
fn cells() -> Vec<f32> {
    (0..N).flat_map(cell).collect()
}

/// The steps that make `buffers` resident for the vertex and fragment functions of commands.
fn using(buffers: &[Handle]) -> Vec<RenderStep> {
    (buffers.iter())
        .map(|&buffer| RenderStep::UseBuffer {
            buffer,
            write: false,
            stages: STAGE_VERTEX | STAGE_FRAGMENT,
        })
        .collect()
}

/// A descriptor of `types` whose commands inherit the pipeline state and bind up to `vertex` and
/// `fragment` buffers of their own.
fn own_buffers(types: IndirectCommandType, vertex: u32, fragment: u32) -> IcbDescriptor {
    IcbDescriptor {
        command_types: types,
        inherit_pipeline_state: true,
        max_vertex_buffer_bind_count: vertex,
        max_fragment_buffer_bind_count: fragment,
        ..IcbDescriptor::new()
    }
}

/// A descriptor of `types` whose commands inherit the pipeline state and the buffers.
fn inherited(types: IndirectCommandType) -> IcbDescriptor {
    IcbDescriptor {
        inherit_buffers: true,
        ..own_buffers(types, 0, 0)
    }
}

/// `count` commands the host leaves as they are made.
fn blank(count: u32) -> Vec<EncodedCommand> {
    (0..count)
        .map(|_| EncodedCommand::Render(Vec::new()))
        .collect()
}

/// The kernel `pipeline` over `threads` threads, one a command, `buffers` from index 0.
fn encoding(pipeline: Handle, buffers: Vec<(Handle, u64)>, threads: u32) -> RenderWork {
    RenderWork::Dispatch(Dispatch {
        pipeline,
        buffers,
        textures: Vec::new(),
        grid: [threads, 1, 1],
        threads: [1, 1, 1],
    })
}

/// The execution of `count` commands from `first`.
fn executing(commands: Handle, first: u32, count: u32) -> RenderStep {
    RenderStep::ExecuteCommands {
        commands,
        first: u64::from(first),
        count: u64::from(count),
    }
}

/// A target of four words a texel, cleared to 0.
fn words_target(b: &mut Bench<'_>) -> Result<(Handle, RenderPass), Abort> {
    let target = b.target(&TargetSpec::plain(PixelFormat::RGBA32Uint, SIZE))?;
    let pass = RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]);
    Ok((target, pass))
}

/// The color of the word targets.
const WORDS: [Option<ColorState>; 1] = [Some(ColorState::new(PixelFormat::RGBA32Uint))];

// ---- A depth prepass -----------------------------------------------------------------------------

fn depth_prepass(b: &mut Bench<'_>) {
    const FIXTURE: &str = "icb_depth_indexed_encode";
    const SIDE: [u32; 2] = [8, 8];
    // Quads by left, top, right, bottom and depth, in clip space: chunk 1 lies before chunk 0 and
    // chunk 3 behind it but for its last two columns; chunk 2, which no row keeps, before all.
    const QUADS: [[f32; 5]; 4] = [
        [-1.0, 1.0, 0.5, -1.0, 0.5],
        [-1.0, 1.0, 0.0, 0.0, 0.25],
        [-1.0, 1.0, 1.0, -1.0, 0.0],
        [0.0, 0.5, 1.0, -0.5, 0.75],
    ];
    let depth = PixelFormat::Depth32Float;
    for (name, entry, visible) in [
        ("kept", "dio_encode", 0b1011),
        ("strided", "dio_encode_strided", 0b1011),
        ("one", "dio_encode", 0b1000),
        ("none", "dio_encode", 0),
    ] {
        b.row(name, |b| {
            let reset = b.kernel(FIXTURE, "dio_reset")?;
            let encode = b.kernel(FIXTURE, entry)?;
            let strided = entry == "dio_encode_strided";
            let attributes = [VertexAttribute::new(0, VertexFormat::Float3, 0, 0)];
            let layouts = [match strided {
                true => VertexBufferLayout::dynamic_stride(0),
                false => VertexBufferLayout::per_vertex(0, 12),
            }];
            let mut spec = RenderPipelineSpec::of(StageFunction::named("dio_vertex"), None, &[])
                .depth_stencil(Some(depth), None)
                .for_indirect_commands();
            spec.vertex_layout = Some(VertexLayout::new(&attributes, &layouts));
            let pipeline = b.pipeline(FIXTURE, &spec)?;
            let mut state = DepthStencilDescriptor::default();
            state.depth_compare_function = CompareFunction::Less;
            state.depth_write_enabled = true;
            let state = b.depth_state(&state)?;
            let positions: Vec<f32> = (QUADS.iter())
                .flat_map(|&[left, top, right, bottom, z]| {
                    [
                        left, top, z, right, top, z, left, bottom, z, right, bottom, z,
                    ]
                })
                .collect();
            let positions = b.floats(&positions)?;
            let indices: Vec<u8> = (0..4u16)
                .flat_map(|quad| [0, 1, 2, 2, 1, 3].map(|corner| 4 * quad + corner))
                .flat_map(u16::to_le_bytes)
                .collect();
            let indices = b.buffer(&indices)?;
            let camera = b.floats(&[0.5, 0.125])?;
            let range = b.words(&[7, 7])?;
            let visible = b.words(&[visible])?;
            let commands = b.commands(
                &IcbDescriptor {
                    support_dynamic_attribute_stride: strided,
                    ..own_buffers(IndirectCommandType::DRAW_INDEXED, 2, 0)
                },
                &blank(4),
            )?;
            let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
            let depths = b.target(&TargetSpec::plain(depth, SIDE))?;
            let mut steps = vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::DepthStencilState(state),
            ];
            steps.extend(using(&[positions, indices, camera]));
            steps.push(RenderStep::ExecuteCommandsOfRange {
                commands,
                range,
                offset: 0,
            });
            b.render(&[
                encoding(reset, vec![(range, 0)], 1),
                encoding(
                    encode,
                    vec![
                        (table, 0),
                        (positions, 0),
                        (indices, 0),
                        (camera, 0),
                        (range, 4),
                        (visible, 0),
                    ],
                    4,
                ),
                RenderWork::Pass(
                    RenderPass::clearing(Vec::new())
                        .with_depth(PassDepth::cleared(depths, 1.0))
                        .drawing(steps),
                ),
            ])?;
            let held = b.read(range, 8)?;
            b.shows("range", held, Element::U32, 2);
            b.shows_texels("depth", depths, SIDE, Element::F32, 1)
        });
    }
}

// ---- Buffers a kernel reads and binds ------------------------------------------------------------

/// The kernels that read what they bind.
const READING: &str = "icb_encodes_read_buffers";

fn read_buffers(b: &mut Bench<'_>) {
    const FIXTURE: &str = READING;
    b.row("vertices", |b| {
        const SIDE: [u32; 2] = [8, 8];
        let encode = b.kernel(FIXTURE, "icb_reads_drawn_buffers")?;
        // Two triangles, by the clip-space corners `at` gives of pixels: the first three corners
        // and the kernel's own count behind the fourth, whose word is the fifth's x, about 0.
        let at = |x: f32, y: f32, z: f32| [x / 4.0 - 1.0, 1.0 - y / 4.0, z, 0.0].map(f32::to_bits);
        let mut frame: Vec<u32> = [
            at(0.25, 0.25, 0.25),
            at(3.25, 0.25, 0.25),
            at(0.25, 3.25, 0.25),
            at(7.25, 4.25, 0.5),
            at(4.0, 4.25, 0.5),
            at(4.0, 7.25, 0.5),
        ]
        .concat();
        frame[16] = 1;
        let frame = b.words(&frame)?;
        // `marks` begins at word 4: the word before it and its first are the depths' scale and
        // offset, and its words 4 and 5 are in the vertex count.
        let mut marks = [0; 12];
        marks[3] = 0.5f32.to_bits();
        marks[4] = 0.125f32.to_bits();
        [marks[8], marks[9]] = [1, 2];
        let marks = b.words(&marks)?;
        let mut tint = [0; 20];
        tint[..4].copy_from_slice(&[0.125f32, 0.25, 0.0625, 0.5].map(f32::to_bits));
        tint[16] = 2;
        let tint = b.words(&tint)?;
        let (color, depth) = (PixelFormat::RGBA16Float, PixelFormat::Depth32Float);
        let colors = [Some(
            ColorState::new(color).blended(Blend::added(BlendFactor::One, BlendFactor::One)),
        )];
        let vertex = b.library("icb_depth_indexed_encode")?;
        let fragment = b.library("a2c_coverage")?;
        let attributes = [VertexAttribute::new(0, VertexFormat::Float3, 0, 0)];
        let layouts = [VertexBufferLayout::per_vertex(0, 16)];
        let mut spec = RenderPipelineSpec::of(
            StageFunction::of(vertex, "dio_vertex"),
            Some(StageFunction::of(fragment, "a2c_color")),
            &colors,
        )
        .depth_stencil(Some(depth), None)
        .for_indirect_commands();
        spec.vertex_layout = Some(VertexLayout::new(&attributes, &layouts));
        let pipeline = b.pipeline(FIXTURE, &spec)?;
        let mut state = DepthStencilDescriptor::default();
        state.depth_write_enabled = true;
        let state = b.depth_state(&state)?;
        let commands = b.commands(&own_buffers(IndirectCommandType::DRAW, 2, 1), &blank(1))?;
        let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
        let drawn = b.target(&TargetSpec::plain(color, SIDE))?;
        let depths = b.target(&TargetSpec::plain(depth, SIDE))?;
        let mut steps = vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::DepthStencilState(state),
        ];
        steps.extend(using(&[frame, marks, tint]));
        steps.push(executing(commands, 0, 1));
        b.render(&[
            encoding(
                encode,
                vec![(table, 0), (frame, 0), (marks, 16), (tint, 0)],
                1,
            ),
            RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(drawn, [0.0; 4])])
                    .with_depth(PassDepth::cleared(depths, 1.0))
                    .drawing(steps),
            ),
        ])?;
        b.shows_texels("color", drawn, SIDE, Element::F16, 4)?;
        b.shows_texels("depth", depths, SIDE, Element::F32, 1)
    });
}

fn read_indices(b: &mut Bench<'_>) {
    const FIXTURE: &str = READING;
    b.row("indices", |b| {
        let encode = b.kernel(FIXTURE, "icb_reads_drawn_indices")?;
        let merged = b.library("icb_merged_indexed")?;
        let spec = RenderPipelineSpec::of(
            StageFunction::of(merged, "icb_indexed_vertex"),
            Some(StageFunction::of(merged, "icb_indexed_fragment")),
            &WORDS,
        )
        .for_indirect_commands();
        let pipeline = b.pipeline(FIXTURE, &spec)?;
        let mut indices = [0; 17];
        indices[..6].copy_from_slice(&[6, 7, 8, 0, 1, 2]);
        indices[16] = 6;
        let indices = b.words(&indices)?;
        let [mark, tint] = [b.words(&[71])?, b.words(&[72])?];
        let (frame, xy) = (b.floats(&FRAME)?, b.floats(&cells())?);
        let commands = b.commands(&inherited(IndirectCommandType::DRAW_INDEXED), &blank(1))?;
        let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
        let (target, pass) = words_target(b)?;
        let mut steps = vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::vertex_buffer(mark, 0),
            RenderStep::vertex_buffer(frame, 1),
            RenderStep::vertex_buffer(xy, 2),
            RenderStep::fragment_buffer(tint, 0),
        ];
        steps.extend(using(&[indices]));
        steps.push(executing(commands, 0, 1));
        b.render(&[
            encoding(encode, vec![(table, 0), (indices, 0)], 1),
            RenderWork::Pass(pass.drawing(steps)),
        ])?;
        b.shows_texels("words", target, SIZE, Element::U32, 4)
    });
    b.row("patches", |b| {
        let encode = b.kernel(FIXTURE, "icb_reads_drawn_patches")?;
        let merged = b.library("icb_merged_ipatches")?;
        let attributes = [VertexAttribute::new(0, VertexFormat::Float2, 0, 2)];
        let layouts = [VertexBufferLayout {
            index: 2,
            stride: VertexStride::Bytes(8),
            step: VertexStepFunction::PerPatchControlPoint,
            rate: 1,
        }];
        let mut spec = RenderPipelineSpec::of(
            StageFunction::of(merged, "icb_merged_ipatch_vertex"),
            Some(StageFunction::of(merged, "icb_merged_ipatch_fragment")),
            &WORDS,
        )
        .for_indirect_commands();
        spec.vertex_layout = Some(VertexLayout::new(&attributes, &layouts));
        spec.tessellation =
            Some(TessellationState::new().indexed_by(TessellationControlPointIndexType::UInt16));
        let pipeline = b.pipeline(FIXTURE, &spec)?;
        // Patches 2 and 0 of three, one instance from base instance 1: whole cells of the second
        // instance's rows. The control points of a patch are stored last to first.
        let patches = b.words(&[2, 0, 0, 0, 0, 0, 0, 0, 2])?;
        let mut points: Vec<u16> = (0..16).map(|at| at / 4 * 4 + 3 - at % 4).collect();
        points.push(1);
        let points: Vec<u8> = points.into_iter().flat_map(u16::to_le_bytes).collect();
        let points = b.buffer(&points)?;
        const HALF_ONE: u16 = 0x3c00;
        let factors: Vec<u8> = [HALF_ONE; 6 * 4]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        let factors = b.buffer(&factors)?;
        let corners: Vec<f32> = (0..4u32)
            .flat_map(|patch| {
                let x = (4 * patch) as f32;
                [x + 4.0, 4.0, x, 4.0, x + 4.0, 0.0, x, 0.0]
            })
            .collect();
        let corners = b.floats(&corners)?;
        let (mark, frame) = (b.words(&[73])?, b.floats(&FRAME)?);
        let commands = b.commands(
            &inherited(IndirectCommandType::DRAW_INDEXED_PATCHES),
            &blank(1),
        )?;
        let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
        let (target, pass) = words_target(b)?;
        let mut steps = vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::vertex_buffer(mark, 0),
            RenderStep::vertex_buffer(frame, 1),
            RenderStep::vertex_buffer(corners, 2),
        ];
        steps.extend(using(&[patches, points, factors]));
        steps.push(executing(commands, 0, 1));
        b.render(&[
            encoding(
                encode,
                vec![(table, 0), (patches, 0), (points, 0), (factors, 0)],
                1,
            ),
            RenderWork::Pass(pass.drawing(steps)),
        ])?;
        b.shows_texels("words", target, SIZE, Element::U32, 4)
    });
}

// ---- Resets, a buffer read before its address, and fourteen buffers ------------------------------

fn extras(b: &mut Bench<'_>) {
    const FIXTURE: &str = "icb_indexed_extras";
    /// The host's draws of the cells' triangles: `buffers` of each, and its first vertex.
    fn draws(
        buffers: impl Fn(u32) -> Vec<RenderCommandStep>,
        first: fn(u32) -> u32,
    ) -> Vec<EncodedCommand> {
        (0..N)
            .map(|i| {
                let mut steps = buffers(i);
                steps.push(RenderCommandStep::Draw {
                    primitive: PrimitiveType::Triangle,
                    first: first(i),
                    count: 3,
                    instances: 1 + i % 2,
                    base_instance: 0,
                });
                EncodedCommand::Render(steps)
            })
            .collect()
    }
    let bound = |buffer, offset, index| RenderCommandStep::VertexBuffer {
        buffer,
        offset,
        index,
    };
    // The first command a kernel resets and its threads; or a counter, from which the kernel of
    // `resident_draws` resets command 0 where it holds all ones.
    const GUARDED: &str = "resident_draws";
    for (name, fixture, word, count) in [
        ("reset-two", FIXTURE, 1, 2),
        ("reset-last", FIXTURE, 3, 1),
        ("reset-all", FIXTURE, 0, N),
        ("reset-under-a-count-kept", GUARDED, 5, 1),
        ("reset-under-a-count-reached", GUARDED, u32::MAX, 1),
    ] {
        b.row(name, |b| {
            let guarded = fixture == GUARDED;
            let entry = if guarded {
                "rd_encode"
            } else {
                "icb_extras_reset"
            };
            let reset = b.kernel(fixture, entry)?;
            let merged = b.library("icb_merged_indexed")?;
            let spec = RenderPipelineSpec::of(
                StageFunction::of(merged, "icb_indexed_vertex"),
                Some(StageFunction::of(merged, "icb_indexed_fragment")),
                &WORDS,
            )
            .for_indirect_commands();
            let pipeline = b.pipeline(FIXTURE, &spec)?;
            let marks = b.words(&[10, 11, 12, 13])?;
            let tints = b.words(&[20, 21, 22, 23])?;
            let (frame, xy) = (b.floats(&FRAME)?, b.floats(&cells())?);
            let encoded = draws(
                |i| {
                    vec![
                        bound(marks, u64::from(4 * i), 0),
                        bound(frame, 0, 1),
                        bound(xy, 0, 2),
                        RenderCommandStep::FragmentBuffer {
                            buffer: tints,
                            offset: u64::from(4 * i),
                            index: 0,
                        },
                    ]
                },
                |i| 3 * i,
            );
            let commands = b.commands(&own_buffers(IndirectCommandType::DRAW, 3, 1), &encoded)?;
            let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
            let params = b.words(&[word])?;
            let (target, pass) = words_target(b)?;
            let mut steps = vec![RenderStep::Pipeline(pipeline)];
            steps.extend(using(&[marks, tints, frame, xy]));
            steps.push(executing(commands, 0, N));
            b.render(&[
                encoding(
                    reset,
                    match guarded {
                        true => vec![(params, 0), (table, 0)],
                        false => vec![(table, 0), (params, 0)],
                    },
                    count,
                ),
                RenderWork::Pass(pass.drawing(steps)),
            ])?;
            b.shows_texels("words", target, SIZE, Element::U32, 4)?;
            if guarded {
                let counted = b.read(params, 4)?;
                b.shows("count", counted, Element::U32, 1);
            }
            Ok(())
        });
    }
    b.row("read-before-the-address", |b| {
        let spec =
            RenderPipelineSpec::new("icb_extras_back_vertex", "icb_extras_back_fragment", &WORDS)
                .for_indirect_commands();
        let pipeline = b.pipeline(FIXTURE, &spec)?;
        let marks = b.words(&[10, 11, 12, 13])?;
        let tints = b.words(&[20, 21, 22, 23])?;
        let (frame, xy) = (b.floats(&FRAME)?, b.floats(&cells())?);
        // Vertex `v` reads element `v - 4` of buffer 2, whose address is element 4 of the cells
        // for the first two commands and element 6 for the others.
        let encoded = draws(
            |i| {
                vec![
                    bound(marks, u64::from(4 * i), 0),
                    bound(frame, 0, 1),
                    bound(xy, if i < 2 { 32 } else { 48 }, 2),
                    RenderCommandStep::FragmentBuffer {
                        buffer: tints,
                        offset: u64::from(4 * i),
                        index: 0,
                    },
                ]
            },
            |i| if i < 2 { 3 * i } else { 3 * i - 2 },
        );
        let commands = b.commands(&own_buffers(IndirectCommandType::DRAW, 3, 1), &encoded)?;
        let (target, pass) = words_target(b)?;
        let mut steps = vec![RenderStep::Pipeline(pipeline)];
        steps.extend(using(&[marks, tints, frame, xy]));
        steps.push(executing(commands, 0, N));
        b.render(&[RenderWork::Pass(pass.drawing(steps))])?;
        b.shows_texels("words", target, SIZE, Element::U32, 4)
    });
    b.row("fourteen-buffers", |b| {
        let spec = RenderPipelineSpec::new("icb_extras_wide_vertex", "icb_extras_fragment", &WORDS)
            .for_indirect_commands();
        let pipeline = b.pipeline(FIXTURE, &spec)?;
        // Clip-space corners a quarter left and below their place, where the first command's
        // thirteen words sum to 1/4. The second's sum to 3/4: four pixels right and two up.
        let corners = [[0.25f32, 4.25], [3.25, 4.25], [0.25, 7.25]];
        let xy: Vec<f32> = (corners.iter())
            .flat_map(|[x, y]| [x / 8.0 - 1.25, 0.75 - y / 4.0])
            .collect();
        let xy = b.floats(&xy)?;
        let mut held = vec![xy];
        for at in 1..14u32 {
            let part = if at == 13 { 1.0 / 16.0 } else { 1.0 / 64.0 };
            let step = if at == 7 { 0.5 } else { 0.0 };
            held.push(b.floats(&[part, part + step])?);
        }
        let encoded: Vec<EncodedCommand> = (0..2u64)
            .map(|i| {
                let mut steps: Vec<RenderCommandStep> = (0..14u32)
                    .map(|at| bound(held[at as usize], if at == 0 { 0 } else { 4 * i }, 2 * at))
                    .collect();
                steps.push(RenderCommandStep::Draw {
                    primitive: PrimitiveType::Triangle,
                    first: 0,
                    count: 3,
                    instances: 1,
                    base_instance: 0,
                });
                EncodedCommand::Render(steps)
            })
            .collect();
        let commands = b.commands(&own_buffers(IndirectCommandType::DRAW, 27, 0), &encoded)?;
        let (target, pass) = words_target(b)?;
        let mut steps = vec![RenderStep::Pipeline(pipeline)];
        steps.extend(using(&held));
        steps.push(executing(commands, 0, 2));
        b.render(&[RenderWork::Pass(pass.drawing(steps))])?;
        b.shows_texels("words", target, SIZE, Element::U32, 4)
    });
}

// ---- An argument buffer of textures --------------------------------------------------------------

/// The attributes of the two attribute fixtures: a pixel position and a mark.
const POSITION_AND_MARK: [VertexAttribute; 2] = [
    VertexAttribute::new(0, VertexFormat::Float2, 0, 0),
    VertexAttribute::new(1, VertexFormat::UInt, 0, 1),
];

fn arguments(b: &mut Bench<'_>, entry: &'static str) {
    const FIXTURE: &str = "icb_merged_arguments";
    // First index, index count, instances, base vertex and base instance of each command.
    const DRAWS: [[u32; 5]; N as usize] = [
        [0, 3, 2, 0, 0],
        [3, 3, 1, 0, 1],
        [0, 0, 1, 0, 0],
        [3, 3, 1, 6, 0],
    ];
    b.row("draws", |b| {
        let encode = b.kernel(FIXTURE, entry)?;
        let own = entry == "ica_own";
        let layouts = [
            VertexBufferLayout::per_vertex(0, 8),
            VertexBufferLayout::per_vertex(1, 4),
        ];
        let mut spec =
            RenderPipelineSpec::new("ica_vertex", "ica_fragment", &WORDS).for_indirect_commands();
        spec.vertex_layout = Some(VertexLayout::new(&POSITION_AND_MARK, &layouts));
        let pipeline = b.pipeline(FIXTURE, &spec)?;
        let mut textures = [Handle(0); 2];
        for (at, texture) in (0u8..).zip(&mut textures) {
            let texels: Vec<u8> = (0..4u8)
                .flat_map(|x| [10 + 40 * at + x, 0, 0, 255])
                .collect();
            let upload = [Upload::level_0([4, 1], 16, 1, &texels)];
            let mut request = TextureRequest::read_2d(PixelFormat::RGBA8Unorm.as_raw(), 4, 1);
            request.uploads = &upload;
            *texture = b.texture(&request)?;
        }
        let words = b.words(&[301, 302, 303, 304])?;
        let table = b.arguments(&[
            ArgumentSlot::Texture(textures[0]),
            ArgumentSlot::Texture(textures[1]),
            ArgumentSlot::Address {
                buffer: words,
                offset: 0,
            },
        ])?;
        let draws = b.words(&DRAWS.concat())?;
        let xy = b.floats(&cells())?;
        let marks: Vec<u32> = (0..3 * N).map(|vertex| 100 + 5 * vertex).collect();
        let marks = b.words(&marks)?;
        let frame = b.floats(&FRAME)?;
        let tints = b.words(&[1000, 2000, 3000, 4000])?;
        let indices = b.words(&[0, 1, 2, 3, 4, 5])?;
        let types = IndirectCommandType::DRAW_INDEXED;
        let descriptor = match own {
            true => own_buffers(types, 3, 2),
            false => inherited(types),
        };
        // The host's draw of command 2, which the kernel resets.
        let mut encoded = blank(N);
        encoded[2] = EncodedCommand::Render(vec![RenderCommandStep::DrawIndexed {
            primitive: PrimitiveType::Triangle,
            count: 3,
            index_type: IndexType::UInt32,
            indices,
            offset: 0,
            instances: 1,
            base_vertex: 6,
            base_instance: 0,
        }]);
        let commands = b.commands(&descriptor, &encoded)?;
        let encoder = b.arguments(&[ArgumentSlot::Commands(commands)])?;
        let (target, pass) = words_target(b)?;
        let mut steps = vec![RenderStep::Pipeline(pipeline)];
        if !own {
            steps.extend([
                RenderStep::vertex_buffer(xy, 0),
                RenderStep::vertex_buffer(marks, 1),
                RenderStep::vertex_buffer(frame, 2),
                RenderStep::fragment_buffer(table, 0),
                RenderStep::fragment_buffer(tints, 1),
            ]);
        }
        steps.extend(using(&[xy, marks, frame, table, tints, words, indices]));
        steps.extend(textures.map(|texture| RenderStep::UseResourceInStages {
            resource: StepResource::Texture(texture),
            usage: ResourceUsage::READ,
            stages: RenderStages::FRAGMENT,
        }));
        steps.push(executing(commands, 0, N));
        let buffers = [encoder, draws, xy, marks, frame, table, tints, indices];
        let buffers = buffers.map(|buffer| (buffer, 0)).to_vec();
        b.render(&[
            encoding(encode, buffers, N),
            RenderWork::Pass(pass.drawing(steps)),
        ])?;
        b.shows_texels("words", target, SIZE, Element::U32, 4)
    });
}

// ---- Attributes ----------------------------------------------------------------------------------

fn attributes(b: &mut Bench<'_>) {
    const FIXTURE: &str = "icb_merged_attributes";
    // Of each command: first vertex or index, count, instances, base vertex, base instance, the
    // byte its positions and its marks begin at, and its positions' stride.
    let lists = [
        [0, 3, 2, 0, 0, 0, 0, 0],
        [3, 3, 1, 0, 1, 0, 0, 0],
        [0, 3, 1, 0, 0, 48, 24, 0],
        [9, 3, 1, 0, 0, 0, 0, 0],
    ];
    let strips = [
        [0, 4, 1, 0, 0, 96, 48, 0],
        [0, 3, 1, 0, 1, 24, 12, 0],
        [0, 3, 1, 0, 0, 0, 0, 0],
        [9, 3, 1, 0, 0, 0, 0, 0],
    ];
    let indexed = [
        [0, 3, 1, 0, 0, 0, 0, 0],
        [3, 3, 2, 0, 0, 0, 0, 0],
        [0, 3, 1, 3, 1, 0, 12, 0],
        [0, 3, 1, 9, 0, 0, 0, 0],
    ];
    // The second reads every second position of a list whose others lie in the last cell.
    let strided = [
        [0, 3, 1, 0, 0, 0, 0, 8],
        [0, 3, 1, 0, 1, 128, 12, 16],
        [0, 3, 1, 0, 0, 48, 24, 8],
        [9, 3, 1, 0, 0, 0, 0, 8],
    ];
    for (name, entry, draws) in [
        ("lists", "ima_draws", lists),
        ("strips", "ima_strips", strips),
        ("indexed", "ima_indexed", indexed),
        ("strided", "ima_strided", strided),
    ] {
        b.row(name, |b| {
            let encode = b.kernel(FIXTURE, entry)?;
            let strided = entry == "ima_strided";
            let layouts = [
                match strided {
                    true => VertexBufferLayout::dynamic_stride(0),
                    false => VertexBufferLayout::per_vertex(0, 8),
                },
                VertexBufferLayout::per_vertex(1, 4),
            ];
            let mut spec = RenderPipelineSpec::new("ima_vertex", "ima_fragment", &WORDS)
                .for_indirect_commands();
            spec.vertex_layout = Some(VertexLayout::new(&POSITION_AND_MARK, &layouts));
            let pipeline = b.pipeline(FIXTURE, &spec)?;
            // The cells' twelve positions, a strip of four, and three of cell 1 each before one of
            // the last cell's.
            let mut xy = cells();
            xy.extend([8.25, 0.25, 11.25, 0.25, 8.25, 3.25, 11.25, 3.25]);
            for corner in 0..3 {
                xy.extend_from_slice(&cell(1)[2 * corner..2 * corner + 2]);
                xy.extend_from_slice(&cell(3)[2 * corner..2 * corner + 2]);
            }
            let xy = b.floats(&xy)?;
            let marks: Vec<u32> = (0..24).map(|vertex| 100 + 5 * vertex).collect();
            let marks = b.words(&marks)?;
            let frame = b.floats(&FRAME)?;
            let indices = b.words(&[2, 0, 1, 7, 8, 6])?;
            let draws = b.words(&draws.concat())?;
            let types = match entry {
                "ima_indexed" => IndirectCommandType::DRAW_INDEXED,
                _ => IndirectCommandType::DRAW,
            };
            let descriptor = IcbDescriptor {
                support_dynamic_attribute_stride: strided,
                ..own_buffers(types, 3, 0)
            };
            let commands = b.commands(&descriptor, &blank(N))?;
            let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
            let (target, pass) = words_target(b)?;
            let mut steps = vec![RenderStep::Pipeline(pipeline)];
            steps.extend(using(&[xy, marks, frame, indices]));
            steps.push(executing(commands, 0, N));
            let mut buffers = vec![(table, 0), (draws, 0), (xy, 0), (marks, 0), (frame, 0)];
            if entry == "ima_indexed" {
                buffers.push((indices, 0));
            }
            b.render(&[
                encoding(encode, buffers, N),
                RenderWork::Pass(pass.drawing(steps)),
            ])?;
            b.shows_texels("words", target, SIZE, Element::U32, 4)
        });
    }
}

// ---- Patches -------------------------------------------------------------------------------------

/// A command's marks of `icb_render_patch_template`, a patch and an instance of the first: a grid
/// of 5 by 5, in 32 words.
const GRID: u32 = 32;
/// The words of a grid, which the template's patches and instances lie apart.
const CELLS: u32 = 25;

/// How [`patch_scales`]' rows execute their commands.
#[derive(Clone, Copy, PartialEq)]
enum Over {
    /// Each by a range the encoder states.
    Ranges,
    /// Each by a range a buffer holds.
    HeldRanges,
    /// All of them at once, over the same marks: each command draws a patch and an instance of its
    /// own, of the template's first 8 of each.
    Whole,
}

/// The marks of `count` commands of one patch, `encode`d in the same command buffer, over a
/// pipeline of control-point indices of `index_type`: a grid a command, or of the 8 instances of 8
/// patches where the commands run at once.
fn patch_marks(
    b: &mut Bench<'_>,
    index_type: TessellationControlPointIndexType,
    (commands, count): (Handle, u32),
    (encode, read): (RenderWork, &[Handle]),
    over: Over,
) -> Result<Vec<u8>, Abort> {
    const TEMPLATE: &str = "icb_render_patch_template";
    // Metal makes no pipeline for commands whose factors an encoder scales
    // (`tessellationFactorScaleEnabled`), so the scale is each command's own argument alone.
    let spec = RenderPipelineSpec::tessellating(
        StageFunction::named(TEMPLATE),
        VertexLayout::new(&[], &[]),
        TessellationState::new().indexed_by(index_type),
    )
    .for_indirect_commands();
    let pipeline = b.pipeline(TEMPLATE, &spec)?;
    let size = match over {
        Over::Whole => (4 * CELLS * 64) as usize,
        _ => (4 * GRID * count) as usize,
    };
    let marks = b.zeroed(size)?;
    let ranges: Vec<u32> = (0..count).flat_map(|at| [at, 1]).collect();
    let ranges = match over {
        Over::Ranges | Over::Whole => None,
        Over::HeldRanges => Some(b.words(&ranges)?),
    };
    let mut steps = vec![RenderStep::Pipeline(pipeline)];
    steps.extend(using(read));
    steps.push(RenderStep::UseBuffer {
        buffer: marks,
        write: true,
        stages: STAGE_VERTEX,
    });
    let (executions, each) = match over {
        Over::Whole => (1, count),
        _ => (count, 1),
    };
    for i in 0..executions {
        steps.push(RenderStep::VertexBuffer {
            buffer: marks,
            offset: u64::from(4 * GRID * i),
            index: 0,
        });
        steps.push(match ranges {
            None => executing(commands, i, each),
            Some(range) => RenderStep::ExecuteCommandsOfRange {
                commands,
                range,
                offset: u64::from(8 * i),
            },
        });
    }
    b.render(&[
        encode,
        RenderWork::Pass(RenderPass::sized([1, 1]).drawing(steps)),
    ])?;
    b.read(marks, size)
}

/// Factors of `factor`, a half, for one patch.
fn patch_factors(b: &mut Bench<'_>, factor: u16) -> Result<Handle, Abort> {
    let bytes: Vec<u8> = [factor; 4].into_iter().flat_map(u16::to_le_bytes).collect();
    b.buffer(&bytes)
}

fn patch_scales(b: &mut Bench<'_>) {
    const HALF_ONE: u16 = 0x3c00;
    const HALF_TWO: u16 = 0x4000;
    // Factors of 2: a scale of 1/2 leaves the patch's corners, 2 divides each edge in four, and a
    // scale that is no positive number draws no patch.
    const SCALES: [f32; 6] = [1.0, 0.5, 2.0, 0.0, -1.0, f32::NAN];
    // Factors of 1, whose level goes up to the next power of two: scales a rounding to `half`
    // takes to 1, to 2 and to nothing, the least it keeps of these, and one past every level.
    const ROUNDED: [f32; 5] = [
        1.0004,
        2.0009,
        1.0 / 1_073_741_824.0,
        1.0 / 32_768.0,
        f32::INFINITY,
    ];
    for (name, factor, scales, over) in [
        ("scales", HALF_TWO, SCALES.as_slice(), Over::Ranges),
        (
            "scales-over-held-ranges",
            HALF_TWO,
            &SCALES,
            Over::HeldRanges,
        ),
        ("scales-rounded", HALF_ONE, &ROUNDED, Over::Ranges),
    ] {
        b.row(name, |b| {
            const FIXTURE: &str = "icb_render_patch_scale";
            let encode = b.kernel(FIXTURE, FIXTURE)?;
            let factors = patch_factors(b, factor)?;
            let scales_held = b.floats(scales)?;
            let count = scales.len() as u32;
            let commands =
                b.commands(&inherited(IndirectCommandType::DRAW_PATCHES), &blank(count))?;
            let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
            let buffers = vec![(table, 0), (factors, 0), (scales_held, 0)];
            let held = patch_marks(
                b,
                TessellationControlPointIndexType::None,
                (commands, count),
                (encoding(encode, buffers, count), &[factors]),
                over,
            )?;
            b.shows("marks", held, Element::U32, GRID);
            Ok(())
        });
    }
    // Three commands a scale, of indices in device memory, in constant memory, and of none of the
    // patches.
    b.row("scales-of-indexed-patches", |b| {
        const FIXTURE: &str = "icb_render_ipatch_encode";
        const COUNT: u32 = 3;
        let encode = b.kernel(FIXTURE, FIXTURE)?;
        let factors = patch_factors(b, HALF_TWO)?;
        // Patch 0 and control point 0, wherever a command's indices lie.
        let indices = b.words(&[0; 4])?;
        let mut all = Vec::new();
        for scale in SCALES {
            // A `Draw` of one patch of one control point of one instance.
            let draw = [1, 0, 1, 1, 0, 0, 0, 0, scale.to_bits()];
            let draws = b.words(&[draw; COUNT as usize].concat())?;
            let unread = b.zeroed(4)?;
            let commands = b.commands(
                &inherited(IndirectCommandType::DRAW_INDEXED_PATCHES),
                &blank(COUNT),
            )?;
            let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
            let buffers = [
                table, indices, indices, factors, draws, indices, indices, factors, unread,
            ];
            let buffers = buffers.map(|buffer| (buffer, 0)).to_vec();
            all.extend(patch_marks(
                b,
                TessellationControlPointIndexType::UInt16,
                (commands, COUNT),
                (encoding(encode, buffers, COUNT), &[indices, factors]),
                Over::Ranges,
            )?);
        }
        b.shows("marks", all, Element::U32, GRID);
        Ok(())
    });
    // More commands in one execution than some drivers generate at once, whose scales repeat every
    // three commands: a command that took the scale of one 32 or 64 before it marks other cells.
    // The first 32 draw nothing, and the last 32 draw in their places.
    b.row("scales-of-one-execution", |b| {
        const FIXTURE: &str = "icb_render_ipatch_encode";
        const COUNT: u32 = 96;
        let encode = b.kernel(FIXTURE, FIXTURE)?;
        // A patch's factors lie at its index.
        let bytes = [HALF_TWO; 4 * 8].map(u16::to_le_bytes).concat();
        let factors = b.buffer(&bytes)?;
        let indices = b.words(&[0; 4])?;
        let draws: Vec<u32> = (0..COUNT)
            .flat_map(|i| {
                let scale = match i {
                    0..32 => -1.0,
                    _ => [0.5f32, 1.0, 2.0][i as usize % 3],
                };
                // A `Draw` of one control point, of patch `i % 8` and of one instance.
                [1, i % 8, 1, 1, i / 8 % 8, 0, 0, 0, scale.to_bits()]
            })
            .collect();
        let draws = b.words(&draws)?;
        let unread = b.zeroed(4)?;
        let commands = b.commands(
            &inherited(IndirectCommandType::DRAW_INDEXED_PATCHES),
            &blank(COUNT),
        )?;
        let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
        let buffers = [
            table, indices, indices, factors, draws, indices, indices, factors, unread,
        ];
        let buffers = buffers.map(|buffer| (buffer, 0)).to_vec();
        let held = patch_marks(
            b,
            TessellationControlPointIndexType::UInt16,
            (commands, COUNT),
            (encoding(encode, buffers, COUNT), &[indices, factors]),
            Over::Whole,
        )?;
        b.shows("marks", held, Element::U32, CELLS);
        Ok(())
    });
}

// ---- A type read from memory ---------------------------------------------------------------------

/// The pipeline that places `icb_routed_writes`' points, four pixels wide, in green.
fn points(b: &mut Bench<'_>, fixture: &'static str) -> Result<Handle, Abort> {
    let routed = b.library("icb_routed_writes")?;
    let colors = [Some(ColorState::new(PixelFormat::RGBA8Unorm))];
    let spec = RenderPipelineSpec::of(
        StageFunction::of(routed, "irw_point_vertex"),
        Some(StageFunction::of(routed, "irw_fragment")),
        &colors,
    )
    .for_indirect_commands();
    b.pipeline(fixture, &spec)
}

/// The clip-space corners of the pixels `at` of an 8 by 8 target.
fn corners(at: &[[f32; 2]]) -> Vec<f32> {
    (at.iter())
        .flat_map(|[x, y]| [x / 4.0 - 1.0, 1.0 - y / 4.0, 0.0, 1.0])
        .collect()
}

/// Four draws of the host's, the even ones a line of two pixels' centres and the odd ones a
/// triangle, of which a kernel resets the two in the middle.
fn host_lines(b: &mut Bench<'_>) {
    const FIXTURE: &str = "icb_indexed_extras";
    b.row("drawn", |b| {
        let reset = b.kernel(FIXTURE, "icb_extras_reset")?;
        let merged = b.library("icb_merged_indexed")?;
        let spec = RenderPipelineSpec::of(
            StageFunction::of(merged, "icb_indexed_vertex"),
            Some(StageFunction::of(merged, "icb_indexed_fragment")),
            &WORDS,
        )
        .for_indirect_commands();
        let pipeline = b.pipeline(FIXTURE, &spec)?;
        let [mark, tint] = [b.words(&[10])?, b.words(&[20])?];
        let (frame, xy) = (b.floats(&FRAME)?, b.floats(&cells())?);
        let encoded: Vec<EncodedCommand> = (0..N)
            .map(|i| {
                let (primitive, count) = match i % 2 {
                    0 => (PrimitiveType::Line, 2),
                    _ => (PrimitiveType::Triangle, 3),
                };
                EncodedCommand::Render(vec![RenderCommandStep::Draw {
                    primitive,
                    first: 3 * i,
                    count,
                    instances: 1,
                    base_instance: 0,
                }])
            })
            .collect();
        let commands = b.commands(&inherited(IndirectCommandType::DRAW), &encoded)?;
        let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
        let params = b.words(&[1])?;
        let (target, pass) = words_target(b)?;
        let steps = vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::vertex_buffer(mark, 0),
            RenderStep::vertex_buffer(frame, 1),
            RenderStep::vertex_buffer(xy, 2),
            RenderStep::fragment_buffer(tint, 0),
            executing(commands, 0, N),
        ];
        let bound = |buffer, index| ComputeStep::Buffer {
            buffer,
            offset: 0,
            index,
        };
        b.compute(&[
            ComputeStep::Pipeline(reset),
            bound(table, 0),
            bound(params, 1),
            ComputeStep::UseResource {
                resource: PassResource::Commands(commands),
                usage: USAGE_WRITE,
            },
            ComputeStep::DispatchThreads {
                grid: [2, 1, 1],
                threads: [1; 3],
            },
        ])?;
        b.render(&[RenderWork::Pass(pass.drawing(steps))])?;
        b.shows_texels("words", target, SIZE, Element::U32, 4)
    });
}

fn typed(b: &mut Bench<'_>) {
    const FIXTURE: &str = "icb_render_typed_encode";
    const SIDE: [u32; 2] = [8, 8];
    for (name, primitive) in [
        ("points", PrimitiveType::Point),
        ("triangles", PrimitiveType::Triangle),
        ("strips", PrimitiveType::TriangleStrip),
    ] {
        b.row(name, |b| {
            let encode = b.kernel(FIXTURE, FIXTURE)?;
            let pipeline = points(b, FIXTURE)?;
            let places = corners(&[
                [2.0, 2.0],
                [5.25, 2.0],
                [2.0, 5.25],
                [6.0, 6.0],
                [2.75, 6.0],
                [6.0, 2.75],
            ]);
            let places = b.floats(&places)?;
            let mut held = vec![primitive.as_raw(), 0, 0, 0];
            held.extend(
                [0u32, 1, 2, 3, 4, 5]
                    .chunks(2)
                    .map(|pair| pair[0] | pair[1] << 16),
            );
            let held = b.words(&held)?;
            let params = b.words(&[0])?;
            let bound: Vec<EncodedCommand> = (0..2)
                .map(|_| {
                    EncodedCommand::Render(vec![RenderCommandStep::VertexBuffer {
                        buffer: places,
                        offset: 0,
                        index: 0,
                    }])
                })
                .collect();
            let types = IndirectCommandType::DRAW.union(IndirectCommandType::DRAW_INDEXED);
            let commands = b.commands(&own_buffers(types, 1, 0), &bound)?;
            let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
            let mut work = vec![encoding(
                encode,
                vec![(table, 0), (params, 0), (held, 0)],
                2,
            )];
            let mut targets = Vec::new();
            for i in 0..2 {
                let target = b.target(&TargetSpec::plain(PixelFormat::RGBA8Unorm, SIDE))?;
                let mut steps = vec![RenderStep::Pipeline(pipeline)];
                steps.extend(using(&[places, held]));
                steps.push(executing(commands, i, 1));
                let clear = PassColor::cleared(target, [0.0; 4]);
                work.push(RenderWork::Pass(
                    RenderPass::clearing(vec![clear]).drawing(steps),
                ));
                targets.push(target);
            }
            b.render(&work)?;
            b.shows_texels("drawn", targets[0], SIDE, Element::U8, 4)?;
            b.shows_texels("drawn-indexed", targets[1], SIDE, Element::U8, 4)
        });
    }
}

// ---- Commands of several primitive types ---------------------------------------------------------

/// What the commands of [`several`]'s rows draw, whichever kernel or host encodes them.
struct Shapes {
    pipeline: Handle,
    marks: Handle,
    frame: Handle,
    xy: Handle,
}

impl Shapes {
    /// The first vertex of the segment of cell `i`, a row of its pixels' centres.
    const SEGMENTS: u32 = 4 * N;
    /// The first vertex of the dots, one a cell, each a pixel centre under the cell's triangle.
    const DOTS: u32 = Self::SEGMENTS + 2 * N;

    /// The four corners of each cell, as a strip takes them, then the segments and the dots.
    fn new(b: &mut Bench<'_>) -> Result<Shapes, Abort> {
        let colors = [Some(ColorState::new(PixelFormat::RGBA32Uint))];
        let spec = RenderPipelineSpec::new("icb_merged_vertex", "icb_merged_fragment", &colors);
        let pipeline = b.pipeline(MERGED, &spec.for_indirect_commands())?;
        let left = |i: u32| (4 * i) as f32;
        let mut xy: Vec<f32> = Vec::new();
        for x in (0..N).map(left) {
            for [across, down] in [[0.25, 0.25], [3.25, 0.25], [0.25, 3.25], [3.25, 3.25]] {
                xy.extend([x + across, down]);
            }
        }
        for x in (0..N).map(left) {
            xy.extend([x + 0.5, 1.5, x + 3.5, 1.5]);
        }
        for x in (0..N).map(left) {
            xy.extend([x + 0.5, 2.5]);
        }
        Ok(Shapes {
            pipeline,
            marks: b.words(&[31, 32, 33, 34])?,
            frame: b.floats(&FRAME)?,
            xy: b.floats(&xy)?,
        })
    }

    /// Kernel `entry` over the first `threads` commands of `table`'s buffer, command `i` drawing
    /// `draws`' `i`th: its first vertex, vertices, instances and base instance.
    fn encode(
        &self,
        b: &mut Bench<'_>,
        table: Handle,
        entry: &'static str,
        draws: &[[u32; 4]],
    ) -> Result<RenderWork, Abort> {
        let kernel = b.kernel(MERGED, entry)?;
        let threads = draws.len() as u32;
        let draws = b.words(draws.as_flattened())?;
        let buffers = [table, draws, self.marks, self.frame, self.xy];
        let buffers = buffers.map(|buffer| (buffer, 0)).to_vec();
        Ok(encoding(kernel, buffers, threads))
    }

    /// What the host binds to command `i`, as the kernels do.
    fn bound(&self, i: u32) -> Vec<RenderCommandStep> {
        [
            (self.marks, u64::from(4 * i)),
            (self.frame, 0),
            (self.xy, 0),
        ]
        .into_iter()
        .zip(0..)
        .map(
            |((buffer, offset), index)| RenderCommandStep::VertexBuffer {
                buffer,
                offset,
                index,
            },
        )
        .collect()
    }

    /// The steps before an execution, `also` the buffers its commands read beside these.
    fn before(&self, also: &[Handle]) -> Vec<RenderStep> {
        let mut steps = vec![RenderStep::Pipeline(self.pipeline)];
        steps.extend(using(&[self.marks, self.frame, self.xy]));
        steps.extend(using(also));
        steps
    }
}

const MERGED: &str = "icb_merged_draws";

fn several(b: &mut Bench<'_>) {
    let cells = |first: u32, vertices: u32, instances: u32, each: u32| {
        move |i: u32| [first + each * i, vertices, instances, i]
    };
    let triangles = cells(0, 3, 1, 4);
    let lines = cells(Shapes::SEGMENTS, 2, 2, 2);
    let dots = cells(Shapes::DOTS, 1, 2, 1);
    let of = |count: u32, draw: &dyn Fn(u32) -> [u32; 4]| (0..count).map(draw).collect::<Vec<_>>();
    // Command 0 a dot, 1 and 2 lines, 3 a triangle: each kernel over the commands of the next.
    let types = |b: &mut Bench<'_>, shapes: &Shapes, table: Handle| {
        Ok(vec![
            shapes.encode(b, table, "icb_merged_triangles", &of(N, &triangles))?,
            shapes.encode(b, table, "icb_merged_lines", &of(3, &lines))?,
            shapes.encode(b, table, "icb_merged_points", &of(1, &dots))?,
        ])
    };
    for (name, held) in [("side-by-side", None), ("over-a-held-range", Some([1, 3]))] {
        b.row(name, |b| {
            let shapes = Shapes::new(b)?;
            let commands = b.commands(&own_buffers(IndirectCommandType::DRAW, 3, 0), &blank(N))?;
            let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
            let mut work = types(b, &shapes, table)?;
            let (target, pass) = words_target(b)?;
            let mut steps = shapes.before(&[]);
            steps.push(match held {
                None => executing(commands, 0, N),
                Some(range) => RenderStep::ExecuteCommandsOfRange {
                    commands,
                    range: b.words(&range)?,
                    offset: 0,
                },
            });
            work.push(RenderWork::Pass(pass.drawing(steps)));
            b.render(&work)?;
            b.shows_texels("texels", target, SIZE, Element::U32, 4)
        });
    }
    // A triangle, two lines across it and a dot in it: each later one over what it covers.
    b.row("over-one-another", |b| {
        let shapes = Shapes::new(b)?;
        let commands = b.commands(&own_buffers(IndirectCommandType::DRAW, 3, 0), &blank(N))?;
        let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
        let here = |first: u32, vertices: u32| move |i: u32| [first, vertices, 1, i];
        let mut work = vec![
            shapes.encode(
                b,
                table,
                "icb_merged_points",
                &of(N, &here(Shapes::DOTS, 1)),
            )?,
            shapes.encode(
                b,
                table,
                "icb_merged_lines",
                &of(3, &here(Shapes::SEGMENTS, 2)),
            )?,
            shapes.encode(b, table, "icb_merged_triangles", &of(1, &here(0, 3)))?,
        ];
        let (target, pass) = words_target(b)?;
        let mut steps = shapes.before(&[]);
        steps.push(executing(commands, 0, N));
        work.push(RenderWork::Pass(pass.drawing(steps)));
        b.render(&work)?;
        b.shows_texels("texels", target, SIZE, Element::U32, 4)
    });
    // The host's strips: a plain and an indexed one a kernel encodes over, then a line strip and an
    // indexed strip that restarts, which stay.
    b.row("over-and-beside-the-hosts", |b| {
        let shapes = Shapes::new(b)?;
        let halves = [12u32, 13, 14, 15, 0xffff, 8, 9, 10];
        let halves: Vec<u32> = halves
            .chunks(2)
            .map(|pair| pair[0] | pair[1] << 16)
            .collect();
        let indices = b.words(&halves)?;
        let plain = |primitive, first, count| RenderCommandStep::Draw {
            primitive,
            first,
            count,
            instances: 1,
            base_instance: 7,
        };
        let strip = |count| RenderCommandStep::DrawIndexed {
            primitive: PrimitiveType::TriangleStrip,
            count,
            index_type: IndexType::UInt16,
            indices,
            offset: 0,
            instances: 1,
            base_vertex: 0,
            base_instance: 9,
        };
        let draws = [
            plain(PrimitiveType::TriangleStrip, 0, 4),
            strip(4),
            plain(PrimitiveType::LineStrip, Shapes::SEGMENTS, 4),
            strip(8),
        ];
        let encoded: Vec<EncodedCommand> = (0..)
            .zip(draws)
            .map(|(i, draw)| {
                let mut steps = shapes.bound(i);
                steps.push(draw);
                EncodedCommand::Render(steps)
            })
            .collect();
        let both = IndirectCommandType::DRAW.union(IndirectCommandType::DRAW_INDEXED);
        let commands = b.commands(&own_buffers(both, 3, 0), &encoded)?;
        let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
        let mut work = vec![
            shapes.encode(b, table, "icb_merged_triangles", &of(2, &triangles))?,
            shapes.encode(b, table, "icb_merged_lines", &of(1, &lines))?,
        ];
        let (target, pass) = words_target(b)?;
        let mut steps = shapes.before(&[indices]);
        steps.push(executing(commands, 0, N));
        work.push(RenderWork::Pass(pass.drawing(steps)));
        b.render(&work)?;
        b.shows_texels("texels", target, SIZE, Element::U32, 4)
    });
    b.row("encoded-again", |b| {
        let shapes = Shapes::new(b)?;
        let commands = b.commands(&own_buffers(IndirectCommandType::DRAW, 3, 0), &blank(N))?;
        let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
        let (first, first_pass) = words_target(b)?;
        let (second, second_pass) = words_target(b)?;
        let execute = |pass: RenderPass| {
            let mut steps = shapes.before(&[]);
            steps.push(executing(commands, 0, N));
            RenderWork::Pass(pass.drawing(steps))
        };
        let every = shapes.encode(b, table, "icb_merged_triangles", &of(N, &triangles))?;
        let again = shapes.encode(b, table, "icb_merged_points", &of(2, &dots))?;
        b.render(&[every, execute(first_pass), again, execute(second_pass)])?;
        b.shows_texels("first", first, SIZE, Element::U32, 4)?;
        b.shows_texels("second", second, SIZE, Element::U32, 4)
    });
}

// ---- Commands beside a pipeline state ------------------------------------------------------------

fn routed(b: &mut Bench<'_>) {
    const FIXTURE: &str = "icb_routed_writes";
    const SIDE: [u32; 2] = [8, 8];
    let color = PixelFormat::RGBA8Unorm;
    b.row("draw", |b| {
        let encode = b.kernel(FIXTURE, "irw_encode_draw")?;
        let colors = [Some(ColorState::new(color))];
        let spec =
            RenderPipelineSpec::new("irw_vertex", "irw_fragment", &colors).for_indirect_commands();
        let pipeline = b.pipeline(FIXTURE, &spec)?;
        let descriptor = IcbDescriptor {
            inherit_pipeline_state: false,
            ..own_buffers(IndirectCommandType::DRAW, 1, 0)
        };
        let commands = b.commands(&descriptor, &blank(1))?;
        let table = b.arguments(&[
            ArgumentSlot::Commands(commands),
            ArgumentSlot::RenderPipeline(pipeline),
        ])?;
        let places = b.floats(&corners(&[[0.25, 0.25], [7.25, 0.25], [0.25, 7.25]]))?;
        let target = b.target(&TargetSpec::plain(color, SIDE))?;
        let mut steps = using(&[places]);
        steps.push(executing(commands, 0, 1));
        b.render(&[
            encoding(encode, vec![(table, 0), (places, 0)], 1),
            RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]).drawing(steps),
            ),
        ])?;
        b.shows_texels("texels", target, SIDE, Element::U8, 4)
    });
    b.row("point", |b| {
        let encode = b.kernel(FIXTURE, "irw_encode_point")?;
        let pipeline = points(b, FIXTURE)?;
        let commands = b.commands(&own_buffers(IndirectCommandType::DRAW, 1, 0), &blank(1))?;
        let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
        let place = b.floats(&corners(&[[5.0, 3.0]]))?;
        let target = b.target(&TargetSpec::plain(color, SIDE))?;
        let mut steps = vec![RenderStep::Pipeline(pipeline)];
        steps.extend(using(&[place]));
        steps.push(executing(commands, 0, 1));
        b.render(&[
            encoding(encode, vec![(table, 0), (place, 0)], 1),
            RenderWork::Pass(
                RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]).drawing(steps),
            ),
        ])?;
        b.shows_texels("texels", target, SIDE, Element::U8, 4)
    });
    b.row("dispatch", |b| {
        let encode = b.kernel(FIXTURE, "irw_encode_dispatch")?;
        let mark = b.kernel_for_commands(FIXTURE, "irw_mark")?;
        let descriptor = IcbDescriptor {
            command_types: IndirectCommandType::CONCURRENT_DISPATCH,
            max_kernel_buffer_bind_count: 1,
            ..IcbDescriptor::new()
        };
        let commands = b.commands(&descriptor, &[EncodedCommand::Compute(Vec::new())])?;
        let table = b.arguments(&[
            ArgumentSlot::Commands(commands),
            ArgumentSlot::ComputePipeline(mark),
        ])?;
        let out = b.zeroed(32)?;
        b.render(&[
            encoding(encode, vec![(table, 0), (out, 0)], 1),
            RenderWork::ComputeCommands {
                commands,
                first: 0,
                count: 1,
                used: vec![(out, true)],
            },
        ])?;
        let held = b.read(out, 32)?;
        b.shows("words", held, Element::U32, 8);
        Ok(())
    });
}

// ---- Commands beside the host's ------------------------------------------------------------------

fn hosts(b: &mut Bench<'_>) {
    const FIXTURE: &str = "icb_merged_draws";
    let draw = |primitive, first| RenderCommandStep::Draw {
        primitive,
        first,
        count: 4,
        instances: 1,
        base_instance: 0,
    };
    // Each command's own mark, the frame and the corners of its cell, as the kernels bind them.
    let bound = |marks, frame, corners, i: u32| {
        [(marks, u64::from(4 * i)), (frame, 0), (corners, 0)]
            .into_iter()
            .zip(0..)
            .map(
                |((buffer, offset), index)| RenderCommandStep::VertexBuffer {
                    buffer,
                    offset,
                    index,
                },
            )
            .collect::<Vec<_>>()
    };
    // The four corners of each cell, as a strip takes them.
    let quads: Vec<f32> = (0..N)
        .flat_map(|i| {
            let x = (4 * i) as f32;
            [
                x + 0.25,
                0.25,
                x + 3.25,
                0.25,
                x + 0.25,
                3.25,
                x + 3.25,
                3.25,
            ]
        })
        .collect();
    b.row("copies-of-commands-with-pipelines", |b| {
        let copy = b.kernel("icb_command_copies", "icb_copies_render")?;
        let mut pipelines = Vec::new();
        for mask in [ColorWriteMask::ALL, ColorWriteMask::RED] {
            let colors = [Some(ColorState::new(PixelFormat::RGBA32Uint).masked(mask))];
            let spec = RenderPipelineSpec::new("icb_merged_vertex", "icb_merged_fragment", &colors);
            pipelines.push(b.pipeline(FIXTURE, &spec.for_indirect_commands())?);
        }
        let marks = b.words(&[11, 12, 13, 14])?;
        let frame = b.floats(&FRAME)?;
        let corners = b.floats(&quads)?;
        let descriptor = IcbDescriptor {
            inherit_pipeline_state: false,
            ..own_buffers(IndirectCommandType::DRAW, 3, 0)
        };
        let encoded: Vec<EncodedCommand> = (0..N)
            .map(|i| {
                let state = pipelines[(i % 2) as usize];
                let mut steps = vec![RenderCommandStep::Pipeline(state)];
                steps.extend(bound(marks, frame, corners, i));
                steps.push(draw(PrimitiveType::Triangle, 4 * i));
                EncodedCommand::Render(steps)
            })
            .collect();
        let from = b.commands(&descriptor, &encoded)?;
        let into = b.commands(&descriptor, &blank(N))?;
        let table = b.arguments(&[ArgumentSlot::Commands(into), ArgumentSlot::Commands(from)])?;
        // Each command to another place, of the other pipeline.
        let copies = b.words(&[0, 3, 1, 2, 2, 1, 3, 0])?;
        let (target, pass) = words_target(b)?;
        let mut steps = using(&[marks, frame, corners]);
        steps.push(executing(into, 0, N));
        b.render(&[
            encoding(copy, vec![(table, 0), (copies, 0)], N),
            RenderWork::Pass(pass.drawing(steps)),
        ])?;
        b.shows_texels("texels", target, SIZE, Element::U32, 4)
    });
    b.row("draws-beside-a-strip", |b| {
        let encode = b.kernel(FIXTURE, "icb_merged_triangles")?;
        let colors = [Some(ColorState::new(PixelFormat::RGBA32Uint))];
        let spec = RenderPipelineSpec::new("icb_merged_vertex", "icb_merged_fragment", &colors);
        let pipeline = b.pipeline(FIXTURE, &spec.for_indirect_commands())?;
        let marks = b.words(&[21, 22, 23, 24])?;
        let frame = b.floats(&FRAME)?;
        let corners = b.floats(&quads)?;
        // The host encodes the last command, a strip; the kernel the others.
        let mut encoded = blank(N);
        let mut steps = bound(marks, frame, corners, N - 1);
        steps.push(draw(PrimitiveType::TriangleStrip, 4 * (N - 1)));
        encoded[N as usize - 1] = EncodedCommand::Render(steps);
        let commands = b.commands(&own_buffers(IndirectCommandType::DRAW, 3, 0), &encoded)?;
        let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
        let draws: Vec<u32> = (0..N).flat_map(|i| [4 * i, 3, 1, i]).collect();
        let draws = b.words(&draws)?;
        let (target, pass) = words_target(b)?;
        let mut steps = vec![RenderStep::Pipeline(pipeline)];
        steps.extend(using(&[marks, frame, corners]));
        steps.push(executing(commands, 0, N));
        let bound = vec![(table, 0), (draws, 0), (marks, 0), (frame, 0), (corners, 0)];
        b.render(&[
            encoding(encode, bound, N - 1),
            RenderWork::Pass(pass.drawing(steps)),
        ])?;
        b.shows_texels("texels", target, SIZE, Element::U32, 4)
    });
}

// ---- Copies of commands as the host set them ------------------------------------------------------

/// One row: the host's commands, copied each to another place by a kernel and executed there.
struct Copied {
    name: &'static str,
    /// Whether the commands set the pipeline state, or inherit the encoder's.
    own: bool,
    /// The primitive type of each command.
    types: [PrimitiveType; N as usize],
}

fn copied(b: &mut Bench<'_>) {
    const FIXTURE: &str = "icb_merged_draws";
    use PrimitiveType::{Point, Triangle, TriangleStrip};
    // The four corners of each command's cell, as a strip takes them.
    let corners: Vec<f32> = (0..N)
        .flat_map(|i| {
            let x = (4 * i) as f32;
            [
                [x + 0.25, 0.25],
                [x + 3.25, 0.25],
                [x + 0.25, 3.25],
                [x + 3.25, 3.25],
            ]
        })
        .flatten()
        .collect();
    let plain = |name| Copied {
        name,
        own: false,
        types: [Triangle; N as usize],
    };
    for row in [
        plain("inheriting"),
        Copied {
            own: true,
            ..plain("of-one-pipeline")
        },
        Copied {
            types: [Point, TriangleStrip, Triangle, Point],
            ..plain("of-three-types")
        },
        Copied {
            own: true,
            types: [Triangle, TriangleStrip, Triangle, Point],
            ..plain("of-one-pipeline-and-three-types")
        },
    ] {
        b.row(row.name, |b| {
            let copy = b.kernel("icb_command_copies", "icb_copies_render")?;
            let mut pipelines = Vec::new();
            for mask in [ColorWriteMask::ALL, ColorWriteMask::RED] {
                let color = ColorState::new(PixelFormat::RGBA32Uint).masked(mask);
                let colors = [Some(color)];
                let spec =
                    RenderPipelineSpec::new("icb_merged_vertex", "icb_merged_fragment", &colors);
                pipelines.push(b.pipeline(FIXTURE, &spec.for_indirect_commands())?);
            }
            let marks = b.words(&[31, 32, 33, 34])?;
            let frame = b.floats(&FRAME)?;
            let corners = b.floats(&corners)?;
            let descriptor = |own: bool| IcbDescriptor {
                inherit_pipeline_state: !own,
                ..own_buffers(IndirectCommandType::DRAW, 3, 0)
            };
            // Commands of two states in a buffer the kernel does not reach.
            let others: Vec<_> = (pipelines.iter())
                .map(|&state| EncodedCommand::Render(vec![RenderCommandStep::Pipeline(state)]))
                .collect();
            b.commands(&descriptor(true), &others)?;
            let encoded: Vec<EncodedCommand> = (0..N)
                .map(|i| {
                    let mut steps = Vec::new();
                    if row.own {
                        steps.push(RenderCommandStep::Pipeline(pipelines[1]));
                    }
                    let bound = [(marks, u64::from(4 * i)), (frame, 0), (corners, 0)];
                    for ((buffer, offset), index) in bound.into_iter().zip(0..) {
                        steps.push(RenderCommandStep::VertexBuffer {
                            buffer,
                            offset,
                            index,
                        });
                    }
                    let primitive = row.types[i as usize];
                    steps.push(RenderCommandStep::Draw {
                        primitive,
                        first: 4 * i,
                        count: if primitive == Triangle { 3 } else { 4 },
                        instances: 1,
                        base_instance: i,
                    });
                    EncodedCommand::Render(steps)
                })
                .collect();
            let from = b.commands(&descriptor(row.own), &encoded)?;
            let into = b.commands(&descriptor(row.own), &blank(N))?;
            let table =
                b.arguments(&[ArgumentSlot::Commands(into), ArgumentSlot::Commands(from)])?;
            let copies = b.words(&[0, 3, 1, 2, 2, 1, 3, 0])?;
            let (target, pass) = words_target(b)?;
            let mut steps = Vec::new();
            if !row.own {
                steps.push(RenderStep::Pipeline(pipelines[0]));
            }
            steps.extend(using(&[marks, frame, corners]));
            // The last command's copy is not executed: its cell stays as it was cleared.
            steps.push(executing(into, 0, N - 1));
            b.render(&[
                encoding(copy, vec![(table, 0), (copies, 0)], N),
                RenderWork::Pass(pass.drawing(steps)),
            ])?;
            b.shows_texels("texels", target, SIZE, Element::U32, 4)
        });
    }
}

fn strips(b: &mut Bench<'_>) {
    b.row("to-other-places", |b| {
        let copy = b.kernel("icb_command_copies", "icb_copies_render")?;
        let spec = RenderPipelineSpec::new("icb_merged_vertex", "icb_merged_fragment", &WORDS);
        let pipeline = b.pipeline("icb_merged_draws", &spec.for_indirect_commands())?;
        let marks = b.words(&[41, 42, 43, 44])?;
        let frame = b.floats(&FRAME)?;
        // The four corners of each command's cell, and their indices as a strip takes them.
        let corners: Vec<f32> = (0..N)
            .flat_map(|i| {
                let x = (4 * i) as f32;
                let (left, right) = (x + 0.25, x + 3.25);
                [left, 0.25, right, 0.25, left, 3.25, right, 3.25]
            })
            .collect();
        let corners = b.floats(&corners)?;
        let indices = b.words(&(0..4 * N).collect::<Vec<_>>())?;
        let encoded: Vec<EncodedCommand> = (0..N)
            .map(|i| {
                let bound = [(marks, u64::from(4 * i)), (frame, 0), (corners, 0)];
                let mut steps: Vec<_> = (bound.into_iter().zip(0..))
                    .map(
                        |((buffer, offset), index)| RenderCommandStep::VertexBuffer {
                            buffer,
                            offset,
                            index,
                        },
                    )
                    .collect();
                steps.push(RenderCommandStep::DrawIndexed {
                    primitive: PrimitiveType::TriangleStrip,
                    count: 4,
                    index_type: IndexType::UInt32,
                    indices,
                    offset: u64::from(16 * i),
                    instances: 1,
                    base_vertex: 0,
                    base_instance: 0,
                });
                EncodedCommand::Render(steps)
            })
            .collect();
        let descriptor = own_buffers(IndirectCommandType::DRAW_INDEXED, 3, 0);
        let from = b.commands(&descriptor, &encoded)?;
        let into = b.commands(&descriptor, &blank(N))?;
        let table = b.arguments(&[ArgumentSlot::Commands(into), ArgumentSlot::Commands(from)])?;
        let copies = b.words(&[0, 3, 1, 2, 2, 1, 3, 0])?;
        let (target, pass) = words_target(b)?;
        let mut steps = vec![RenderStep::Pipeline(pipeline)];
        steps.extend(using(&[marks, frame, corners, indices]));
        // The last command's copy is not executed: its cell stays as it was cleared.
        steps.push(executing(into, 0, N - 1));
        b.render(&[
            encoding(copy, vec![(table, 0), (copies, 0)], N),
            RenderWork::Pass(pass.drawing(steps)),
        ])?;
        b.shows_texels("texels", target, SIZE, Element::U32, 4)
    });
}

/// The copies of [`strips`], of draws without indices, by an encoder that says it writes a buffer of
/// mesh draws too, which its kernel does not reach.
fn beside_meshes(b: &mut Bench<'_>) {
    b.row("draws", |b| {
        let copy = b.kernel("icb_command_copies", "icb_copies_render")?;
        let spec = RenderPipelineSpec::new("icb_merged_vertex", "icb_merged_fragment", &WORDS);
        let pipeline = b.pipeline("icb_merged_draws", &spec.for_indirect_commands())?;
        let marks = b.words(&[51, 52, 53, 54])?;
        let frame = b.floats(&FRAME)?;
        let corners = b.floats(&cells())?;
        let encoded: Vec<EncodedCommand> = (0..N)
            .map(|i| {
                let bound = [(marks, u64::from(4 * i)), (frame, 0), (corners, 0)];
                let mut steps: Vec<_> = (bound.into_iter().zip(0..))
                    .map(
                        |((buffer, offset), index)| RenderCommandStep::VertexBuffer {
                            buffer,
                            offset,
                            index,
                        },
                    )
                    .collect();
                steps.push(RenderCommandStep::Draw {
                    primitive: PrimitiveType::Triangle,
                    first: 3 * i,
                    count: 3,
                    instances: 1,
                    base_instance: 0,
                });
                EncodedCommand::Render(steps)
            })
            .collect();
        let descriptor = own_buffers(IndirectCommandType::DRAW, 3, 0);
        let from = b.commands(&descriptor, &encoded)?;
        let into = b.commands(&descriptor, &blank(N))?;
        let meshes = IcbDescriptor {
            max_mesh_buffer_bind_count: 1,
            ..own_buffers(IndirectCommandType::DRAW_MESH_THREADGROUPS, 0, 0)
        };
        let meshes = b.commands(&meshes, &blank(1))?;
        let table = b.arguments(&[ArgumentSlot::Commands(into), ArgumentSlot::Commands(from)])?;
        let copies = b.words(&[0, 3, 1, 2, 2, 1, 3, 0])?;
        let mut copying = vec![ComputeStep::Pipeline(copy)];
        for (buffer, index) in [(table, 0), (copies, 1)] {
            copying.push(ComputeStep::Buffer {
                buffer,
                offset: 0,
                index,
            });
        }
        for (commands, usage) in [
            (into, USAGE_WRITE),
            (from, USAGE_READ),
            (meshes, USAGE_WRITE),
        ] {
            copying.push(ComputeStep::UseResource {
                resource: PassResource::Commands(commands),
                usage,
            });
        }
        copying.push(ComputeStep::DispatchThreads {
            grid: [N, 1, 1],
            threads: [1; 3],
        });
        let (target, pass) = words_target(b)?;
        let mut steps = vec![RenderStep::Pipeline(pipeline)];
        steps.extend(using(&[marks, frame, corners]));
        // The last command's copy is not executed: its cell stays as it was cleared.
        steps.push(executing(into, 0, N - 1));
        b.render(&[
            RenderWork::Compute {
                dispatching: Dispatching::Serial,
                steps: copying,
            },
            RenderWork::Pass(pass.drawing(steps)),
        ])?;
        b.shows_texels("texels", target, SIZE, Element::U32, 4)
    });
}

/// Strips of indices of either width, some of which restart, by a kernel's draws and by its copies.
fn restarts(b: &mut Bench<'_>) {
    const FIXTURE: &str = "shader_programs/strip_restarts";
    const SIDE: [u32; 2] = [32, 8];
    /// The places of two triangles, one over the other, of a segment in each, and of the vertex that
    /// 65535 is of 32-bit indices: the first triangle's, across its hypotenuse.
    const PLACES: [[f32; 2]; 16] = {
        let mut places = [[0.0; 2]; 16];
        places[0] = [0.25, 0.25];
        places[1] = [3.25, 0.25];
        places[2] = [0.25, 3.25];
        places[3] = [0.25, 4.25];
        places[4] = [3.25, 4.25];
        places[5] = [0.25, 7.25];
        places[6] = [0.5, 1.5];
        places[7] = [3.5, 1.5];
        places[8] = [0.5, 5.5];
        places[9] = [3.5, 5.5];
        places[15] = [3.25, 3.25];
        places
    };
    /// Where the indices of either width restart, and the runs the plans draw of them.
    const RESTART: u32 = u32::MAX;
    const INDICES: [u32; 15] = [
        0, 1, 2, RESTART, 3, 4, 5, // Both triangles, apart.
        1, 2, 65535, // Of 32 bits, a third.
        6, 7, RESTART, 8, 9, // Both segments, apart.
    ];
    const LINES: PrimitiveType = PrimitiveType::LineStrip;
    const TRIANGLES: PrimitiveType = PrimitiveType::TriangleStrip;
    const LIST: PrimitiveType = PrimitiveType::Triangle;
    /// A draw's type, whether its indices are of 32 bits, the first of them and their count.
    type Plan = (PrimitiveType, bool, u32, u32);
    const APART: [Plan; 7] = [
        (TRIANGLES, false, 0, 7),
        (TRIANGLES, true, 0, 7),
        (TRIANGLES, true, 7, 3),
        (LINES, false, 10, 5),
        (LINES, true, 10, 5),
        (LIST, false, 0, 3),
        (LIST, true, 4, 3),
    ];
    /// Each covers some of the ones before it, of the other width but for the list's.
    const OVER: [Plan; 7] = [
        (TRIANGLES, true, 0, 7),
        (TRIANGLES, false, 4, 3),
        (TRIANGLES, true, 7, 3),
        (LIST, false, 0, 3),
        (LINES, true, 10, 5),
        (LINES, false, 10, 2),
        (TRIANGLES, true, 4, 3),
    ];
    for (row, by, own) in [
        ("named", Some("srs_named"), false),
        ("read", Some("srs_read"), false),
        ("copied", None, false),
        ("copied-with-their-states", None, true),
    ] {
        for (how, plans, across) in [("apart", APART, 4.0), ("over-one-another", OVER, 0.0)] {
            b.row(&format!("{row}/{how}"), |b| {
                let count = plans.len() as u32;
                let mut pipelines = Vec::new();
                for fragment in ["srs_fragment", "srs_fragment_beyond"] {
                    let spec = RenderPipelineSpec::new("srs_vertex", fragment, &WORDS);
                    pipelines.push(b.pipeline(FIXTURE, &spec.for_indirect_commands())?);
                }
                let places = b.floats(&PLACES.concat())?;
                let across = b.floats(&[across])?;
                let narrow: Vec<u8> = (INDICES.iter())
                    .flat_map(|&index| (index as u16).to_le_bytes())
                    .collect();
                let narrow = b.buffer(&narrow)?;
                let wide = b.words(&INDICES)?;
                let descriptor = IcbDescriptor {
                    inherit_pipeline_state: !own,
                    ..inherited(IndirectCommandType::DRAW_INDEXED)
                };
                let into = b.commands(&descriptor, &blank(count))?;
                let work = match by {
                    Some(entry) => {
                        let words: Vec<u32> = (plans.iter())
                            .flat_map(|&(of, wide, first, count)| {
                                [of.as_raw(), u32::from(wide), first, count]
                            })
                            .collect();
                        let buffers = vec![
                            (b.arguments(&[ArgumentSlot::Commands(into)])?, 0),
                            (b.words(&words)?, 0),
                            (narrow, 0),
                            (wide, 0),
                        ];
                        encoding(b.kernel(FIXTURE, entry)?, buffers, count)
                    }
                    None => {
                        let encoded: Vec<EncodedCommand> = (plans.iter().zip(0..))
                            .map(|(&(primitive, is_wide, first, count), at)| {
                                let (index_type, indices, size) = match is_wide {
                                    true => (IndexType::UInt32, wide, 4),
                                    false => (IndexType::UInt16, narrow, 2),
                                };
                                let state = pipelines[at as usize % 2];
                                let mut steps = match own {
                                    true => vec![RenderCommandStep::Pipeline(state)],
                                    false => Vec::new(),
                                };
                                steps.push(RenderCommandStep::DrawIndexed {
                                    primitive,
                                    count,
                                    index_type,
                                    indices,
                                    offset: u64::from(size * first),
                                    instances: 1,
                                    base_vertex: 0,
                                    base_instance: at,
                                });
                                EncodedCommand::Render(steps)
                            })
                            .collect();
                        let from = b.commands(&descriptor, &encoded)?;
                        let held = [ArgumentSlot::Commands(into), ArgumentSlot::Commands(from)];
                        let table = b.arguments(&held)?;
                        // Command `i` into place `i`.
                        let copies: Vec<u32> = (0..count).flat_map(|i| [i, i]).collect();
                        let buffers = vec![(table, 0), (b.words(&copies)?, 0)];
                        encoding(
                            b.kernel("icb_command_copies", "icb_copies_render")?,
                            buffers,
                            count,
                        )
                    }
                };
                let target = b.target(&TargetSpec::plain(PixelFormat::RGBA32Uint, SIDE))?;
                let mut steps = vec![
                    RenderStep::Pipeline(pipelines[0]),
                    RenderStep::VertexBuffers {
                        buffers: vec![(places, 0), (across, 0)],
                        first: 0,
                    },
                    // The first triangle in the encoder's own draw, past the commands' cells or below
                    // them all: Metal's validation layer calls a binding that only commands read unused.
                    RenderStep::DrawIndexed {
                        primitive: LIST,
                        count: 3,
                        index_type: IndexType::UInt32,
                        indices: wide,
                        offset: 0,
                        instances: 1,
                        base_vertex: 0,
                        base_instance: count,
                    },
                ];
                steps.extend(using(&[narrow, wide]));
                steps.push(executing(into, 0, count));
                let clear = PassColor::cleared(target, [0.0; 4]);
                b.render(&[
                    work,
                    RenderWork::Pass(RenderPass::clearing(vec![clear]).drawing(steps)),
                ])?;
                b.shows_texels("texels", target, SIDE, Element::U32, 4)
            });
        }
    }
}

// ---- Commands a vertex function encodes ----------------------------------------------------------

fn textured(b: &mut Bench<'_>) {
    const FIXTURE: &str = "icb_vertex_encode_textured";
    /// The commands: the type of command `i` is `i % 5`, a point, a line, a line strip, a triangle
    /// and a triangle strip. The rows execute no line.
    const COMMANDS: u32 = 6;
    // A grid point is a pixel's centre on 8 by 8 pixels, and a pixel's corner on 16 by 16, where
    // the long side of each triangle passes between centres.
    for (name, side, executed) in [("points", 8, [0, 5]), ("triangles", 16, [3, 4])] {
        b.row(name, |b| {
            let encoder = RenderPipelineSpec::converting(
                StageFunction::named("ivt_encode"),
                VertexLayout::new(&[], &[]),
            );
            let encoder = b.pipeline(FIXTURE, &encoder)?;
            let color = PixelFormat::RGBA8Unorm;
            let colors = [Some(ColorState::new(color))];
            let spec = RenderPipelineSpec::new("ivt_vertex", "ivt_fragment", &colors)
                .for_indirect_commands();
            let pipeline = b.pipeline(FIXTURE, &spec)?;
            // Points of the first and the last command, and the triangles of commands 3 and 4.
            let grid = |x: u16, y: u16| 8 * y + x;
            let indices: [[u16; 6]; COMMANDS as usize] = [
                [0, 1, 2, 9, 18, 27],
                [0; 6],
                [0; 6],
                [
                    grid(0, 0),
                    grid(3, 0),
                    grid(0, 2),
                    grid(4, 0),
                    grid(7, 0),
                    grid(4, 2),
                ],
                [
                    grid(0, 4),
                    grid(3, 4),
                    grid(0, 6),
                    grid(3, 6),
                    grid(3, 6),
                    grid(3, 6),
                ],
                [63, 62, 61, 54, 45, 36],
            ];
            let indices: Vec<u8> = (indices.concat().into_iter())
                .flat_map(u16::to_le_bytes)
                .collect();
            let indices = b.buffer(&indices)?;
            let (mut entries, mut textures) = (Vec::new(), Vec::new());
            for i in 0..COMMANDS as u8 {
                let texel = [40 * i + 5, 255 - 40 * i, 10 * i, 255];
                let upload = [Upload::level_0([1, 1], 4, 1, &texel)];
                let mut request = TextureRequest::read_2d(color.as_raw(), 1, 1);
                request.uploads = &upload;
                let texture = b.texture(&request)?;
                textures.push(texture);
                entries.push(b.arguments(&[ArgumentSlot::Texture(texture)])?);
            }
            let slots: Vec<ArgumentSlot> = (entries.iter())
                .map(|&buffer| ArgumentSlot::Address { buffer, offset: 0 })
                .collect();
            let slots = b.arguments(&slots)?;
            let descriptor = own_buffers(IndirectCommandType::DRAW_INDEXED, 0, 1);
            let commands = b.commands(&descriptor, &blank(COMMANDS))?;
            let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
            let size = [side; 2];
            let target = b.target(&TargetSpec::plain(color, size))?;
            // What the vertex function's table names, and what those name.
            let reached = |stages| {
                let textures =
                    textures
                        .iter()
                        .map(move |&texture| RenderStep::UseResourceInStages {
                            resource: StepResource::Texture(texture),
                            usage: ResourceUsage::READ,
                            stages,
                        });
                using(&entries).into_iter().chain(textures)
            };
            let mut encoding = vec![
                RenderStep::Pipeline(encoder),
                RenderStep::vertex_buffer(table, 0),
                RenderStep::vertex_buffer(indices, 1),
                RenderStep::vertex_buffer(slots, 2),
                RenderStep::UseResourceInStages {
                    resource: StepResource::Commands(commands),
                    usage: ResourceUsage::WRITE,
                    stages: RenderStages::VERTEX,
                },
                RenderStep::DrawInstanced {
                    primitive: PrimitiveType::Point,
                    first: 0,
                    count: 1,
                    instances: COMMANDS,
                },
            ];
            encoding.splice(1..1, reached(RenderStages::VERTEX));
            let encoded = RenderPass::sized([1, 1]).drawing(encoding);
            let mut steps = vec![RenderStep::Pipeline(pipeline)];
            steps.extend(using(&[indices]));
            steps.extend(reached(RenderStages::FRAGMENT));
            steps.extend(executed.map(|i| executing(commands, i, 1)));
            b.render(&[
                RenderWork::Pass(encoded),
                RenderWork::Pass(
                    RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]).drawing(steps),
                ),
            ])?;
            b.shows_texels("texels", target, size, Element::U8, 4)
        });
    }
}

/// Vertex functions encode commands of a buffer the encoder declares once, ahead of them all: every
/// command a strip, of whose two triangles a list would draw one, and strips beside lines and a dot.
/// One draw writes a command, as nothing orders what the draws of a pass write.
fn vertex_types(b: &mut Bench<'_>) {
    const FIXTURE: &str = "forms/icb_vertex_encode_types";
    // Instances count from the base instance, so a base of 1 is the target's lower half.
    let strip = |i: u32| [4 * i, 4, 1, i % 2];
    let line = [Shapes::SEGMENTS + 4, 2, 2, 0];
    let dot = [Shapes::DOTS + 3, 1, 2, 0];
    // Each command's draw, and the functions with the commands each encodes: the first, and how many.
    let rows = [
        (
            "strips",
            [strip(0), strip(1), strip(2), strip(3)],
            vec![("ivy_encode_strips", 0, N)],
        ),
        (
            "strips-lines-and-a-dot",
            [strip(0), strip(1), line, dot],
            vec![
                ("ivy_encode_strips", 0, 2),
                ("ivy_encode_lines", 2, 1),
                ("ivy_encode_points", 3, 1),
            ],
        ),
    ];
    for (name, draws, functions) in rows {
        b.row(name, |b| {
            let shapes = Shapes::new(b)?;
            let commands = b.commands(&own_buffers(IndirectCommandType::DRAW, 3, 0), &blank(N))?;
            let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
            let draws = b.words(draws.as_flattened())?;
            let mut encode = vec![RenderStep::UseResourceInStages {
                resource: StepResource::Commands(commands),
                usage: ResourceUsage::WRITE,
                stages: RenderStages::VERTEX,
            }];
            let bound = [table, draws, shapes.marks, shapes.frame, shapes.xy];
            encode.extend(
                (0..)
                    .zip(bound)
                    .map(|(index, buffer)| RenderStep::vertex_buffer(buffer, index)),
            );
            for &(entry, first, count) in &functions {
                let encoder = RenderPipelineSpec::converting(
                    StageFunction::named(entry),
                    VertexLayout::new(&[], &[]),
                );
                encode.push(RenderStep::Pipeline(b.pipeline(FIXTURE, &encoder)?));
                encode.push(RenderStep::DrawInstanced {
                    primitive: PrimitiveType::Point,
                    first,
                    count,
                    instances: 1,
                });
            }
            let (target, pass) = words_target(b)?;
            let mut steps = shapes.before(&[]);
            steps.push(executing(commands, 0, N));
            b.render(&[
                RenderWork::Pass(RenderPass::sized([1, 1]).drawing(encode)),
                RenderWork::Pass(pass.drawing(steps)),
            ])?;
            b.shows_texels("texels", target, SIZE, Element::U32, 4)
        });
    }
}

// ---- Dispatches ----------------------------------------------------------------------------------

/// The kernel that reports the region its thread runs in, and the words it adds them to.
const TEMPLATE: &str = "a27_icb_replay_grid_template";
/// Its entry.
const TEMPLATE_ENTRY: &str = "icb_replay_grid_template";
/// The words a dispatch adds its threads' sums to.
const SLOTS: u32 = 8;
/// The dispatches of the template: the grid in threads, and the threadgroup's threads, some of
/// which the grid does not fill.
const GRIDS: [([u32; 3], [u32; 3]); 4] = [
    ([8, 1, 1], [4, 1, 1]),
    ([6, 4, 1], [3, 2, 1]),
    ([7, 3, 1], [4, 2, 1]),
    ([5, 2, 2], [2, 2, 1]),
];

fn dispatches(b: &mut Bench<'_>) {
    b.row("inherited", |b| {
        const FIXTURE: &str = "icb_inherited_dispatches";
        const COMMANDS: u32 = 6;
        let encode = b.kernel(FIXTURE, "cid_encode")?;
        let count = b.kernel_for_commands(FIXTURE, "cid_count")?;
        let descriptor = IcbDescriptor {
            command_types: IndirectCommandType::CONCURRENT_DISPATCH,
            inherit_pipeline_state: true,
            inherit_buffers: true,
            ..IcbDescriptor::new()
        };
        let blank: Vec<EncodedCommand> = (0..COMMANDS)
            .map(|_| EncodedCommand::Compute(Vec::new()))
            .collect();
        let commands = b.commands(&descriptor, &blank)?;
        let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
        let input = b.words(&(0..256).map(|at| 3 * at + 1).collect::<Vec<u32>>())?;
        let sums = b.zeroed(4 * 257)?;
        let (multiplier, bias) = (b.words(&[7])?, b.words(&[11])?);
        b.render(&[
            encoding(encode, vec![(table, 0)], COMMANDS),
            RenderWork::InheritedComputeCommands {
                pipeline: count,
                buffers: vec![(input, 0), (sums, 0), (multiplier, 0), (bias, 0)],
                commands,
                first: 0,
                count: u64::from(COMMANDS),
            },
        ])?;
        let held = b.read(sums, 4 * 257)?;
        b.shows("sum", held[..4].to_vec(), Element::U32, 1);
        b.shows("counts", held[4..].to_vec(), Element::U32, 64);
        Ok(())
    });
    b.row("regions", |b| {
        let template = b.kernel_for_commands(TEMPLATE, TEMPLATE_ENTRY)?;
        let descriptor = IcbDescriptor {
            command_types: IndirectCommandType::CONCURRENT_DISPATCH_THREADS,
            max_kernel_buffer_bind_count: 2,
            max_kernel_threadgroup_memory_bind_count: 1,
            ..IcbDescriptor::new()
        };
        let params = b.words(&[100, SLOTS])?;
        let count = GRIDS.len() as u32;
        let out = b.zeroed((4 * SLOTS * count) as usize)?;
        let encoded: Vec<EncodedCommand> = (0..)
            .zip(GRIDS)
            .map(|(i, (threads, per_group))| {
                EncodedCommand::Compute(vec![
                    ComputeCommandStep::Pipeline(template),
                    ComputeCommandStep::KernelBuffer {
                        buffer: params,
                        offset: 0,
                        index: 0,
                    },
                    ComputeCommandStep::KernelBuffer {
                        buffer: out,
                        offset: i * u64::from(4 * SLOTS),
                        index: 1,
                    },
                    ComputeCommandStep::ThreadgroupMemoryLength {
                        length: 64,
                        index: 0,
                    },
                    ComputeCommandStep::DispatchThreads { threads, per_group },
                ])
            })
            .collect();
        let commands = b.commands(&descriptor, &encoded)?;
        b.render(&[RenderWork::ComputeCommands {
            commands,
            first: 0,
            count: u64::from(count),
            used: vec![(params, false), (out, true)],
        }])?;
        let held = b.read(out, (4 * SLOTS * count) as usize)?;
        b.shows("sums", held, Element::U32, SLOTS);
        Ok(())
    });
}

/// The same kernels under an encoder's own dispatches.
fn regions() -> Vec<Row> {
    let mut rows: Vec<Row> = (GRIDS.into_iter())
        .map(|(grid, threads)| {
            let name = format!("{}x{}x{}", grid[0], grid[1], grid[2]);
            Row::new(name, TEMPLATE, &[TEMPLATE_ENTRY], 1)
                .over(grid, threads)
                .threadgroup_memory(64)
                .buffers([
                    given(0, [100, SLOTS]),
                    answer(1, SLOTS as usize, Element::U32),
                ])
        })
        .collect();
    rows.push(
        Row::new("counted", "icb_inherited_dispatches", &["cid_count"], 1)
            .over([192, 1, 1], [64, 1, 1])
            .buffers([
                given(0, (0..192).map(|at| 3 * at + 1)),
                answer(1, 193, Element::U32),
                given(2, [7]),
                given(3, [11]),
            ]),
    );
    rows
}
