//! What the commands of the fixtures whose encoding functions no other case runs draw and compute,
//! and what those functions read of a command buffer.
//!
//! | case | what its rows run |
//! |---|---|
//! | [`DRAWS`] | points, lines and 32-bit indexed triangles a kernel encodes, each command with buffers of its own |
//! | [`WORDS`] | the sizes a kernel reads of two command buffers, dispatches copied from one to another, and buffers a vertex function binds by the addresses behind its argument buffer's fields |
//! | [`MESHES`] | mesh draws a kernel encodes: two pipelines, a barrier between a writer and a reader, both forms of the draw, one reset; and whether Metal makes the state of a fragment function that reads what the mesh function does not write |
//! | [`MESH_BUFFERS`] | mesh draws a kernel encodes over commands whose pipeline state the host set, each with object buffers and object threadgroup memory of its own, one of no threadgroup |
//! | [`MESH_LENGTHS`] | the same commands, of which a kernel then gives one a threadgroup memory length and a threadgroup size that it reads from a buffer |
//!
//! A command lies in the command buffer its function wrote it in, as
//! [`super::kernel_encoded_commands`] has it.
//!
//! # Why this family is safe
//!
//! A buffer holds at most five commands, each of at most six vertices, two instances or twelve mesh
//! threadgroups. Every index and count a kernel reads is written here, inside its buffer, and a
//! command buffer takes commands of the type it was made for alone. No fixture loops but
//! `mesh_object_lengths`, whose loops are bounded by the threadgroup memory's words.

use crate::case::{
    Abort, ArgumentSlot, Case, Handle, MeshFunctions, STAGE_FRAGMENT, STAGE_MESH, STAGE_OBJECT,
    STAGE_VERTEX,
};
use crate::degradation::Degradation;
use crate::indirect_commands::{
    ComputeCommandStep, EncodedCommand, IcbDescriptor, RenderCommandStep,
};
use crate::render::{
    ColorState, Dispatch, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork,
    StageFunction, StepResource, TargetSpec, VertexLayout,
};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{
    IndirectCommandType, PixelFormat, PrimitiveType, RenderStages, ResourceUsage,
};

/// The cases' names.
pub const DRAWS: &str = "kernel-commands-points-and-lines";
pub const WORDS: &str = "shader-commands-sizes-and-copies";
pub const MESHES: &str = "kernel-commands-mesh-draws";
pub const MESH_BUFFERS: &str = "kernel-commands-mesh-buffers";
pub const MESH_LENGTHS: &str = "kernel-commands-mesh-lengths-read";

/// The notice of a fragment function that blends a half color.
const BLENDED: [Degradation; 1] = [Degradation::HalfOutputFastMathBlend];

/// Every case.
pub fn all() -> Vec<Box<dyn Case>> {
    vec![
        // The vertex function of these draws writes `[[point_size]]`.
        Box::new(Scene::new(DRAWS, draws).announcing(&[Degradation::DevicePointSize])),
        Box::new(Scene::new(WORDS, words).announcing(&BLENDED)),
        Box::new(Scene::new(MESHES, meshes)),
        Box::new(Scene::new(MESH_BUFFERS, |b| mesh_buffers(b, false))),
        // Row: Indirect command buffers containing mesh draws, from Apple9
        Box::new(Scene::new(MESH_LENGTHS, |b| mesh_buffers(b, true))),
    ]
}

/// The color of the targets, whose texels are a fragment function's words.
const COLOR: ColorState = ColorState::new(PixelFormat::RGBA32Uint);

/// `count` render commands the host leaves as they are made.
fn blank(count: u32) -> Vec<EncodedCommand> {
    (0..count)
        .map(|_| EncodedCommand::Render(Vec::new()))
        .collect()
}

/// The kernel `pipeline` over `threads` threads of one threadgroup each, `buffers` from index 0.
fn encoding(pipeline: Handle, buffers: Vec<(Handle, u64)>, threads: u32) -> RenderWork {
    RenderWork::Dispatch(Dispatch {
        pipeline,
        buffers,
        textures: Vec::new(),
        grid: [threads, 1, 1],
        threads: [1; 3],
    })
}

/// The execution of the first `count` commands.
fn executing(commands: Handle, count: u32) -> RenderStep {
    RenderStep::ExecuteCommands {
        commands,
        first: 0,
        count: u64::from(count),
    }
}

/// The steps that make `buffers` resident for `stages`.
fn using(buffers: &[Handle], write: bool, stages: u64) -> impl Iterator<Item = RenderStep> + '_ {
    buffers.iter().map(move |&buffer| RenderStep::UseBuffer {
        buffer,
        write,
        stages,
    })
}

// ---- Points, lines and indexed triangles ---------------------------------------------------------

fn draws(b: &mut Bench<'_>) {
    const SIZE: [u32; 2] = [16, 8];
    /// The rows an instance lies below the one before it.
    const ROWS: f32 = 4.0;
    const N: u32 = 3;
    const FRAME: [f32; 4] = [SIZE[0] as f32, SIZE[1] as f32, ROWS, 0.0];
    /// The vertices' places, in pixels: pixel centres of the first row for the points, and the ends
    /// of rows 1 to 3 for the lines, each from inside its first pixel to just inside the pixel after
    /// its last, which the diamond a line leaves and the box it fills agree on.
    const PLACES: [[f32; 2]; 12] = [
        [0.5, 0.5],
        [3.5, 0.5],
        [9.5, 0.5],
        [12.5, 2.5],
        [14.5, 3.5],
        [6.5, 1.5],
        [1.25, 1.5],
        [5.125, 1.5],
        [7.25, 2.5],
        [12.125, 2.5],
        [2.25, 3.5],
        [15.125, 3.5],
    ];
    // Each command's first vertex, vertices, instances and base instance, which `instance_id`
    // counts from: the last command's one instance is the second.
    for (name, entry, drawn) in [
        (
            "points",
            "icb_merged_points",
            [[0, 3, 1, 0], [3, 2, 2, 0], [5, 1, 1, 1]],
        ),
        (
            "lines",
            "icb_merged_lines",
            [[6, 2, 1, 0], [8, 2, 2, 0], [10, 2, 1, 1]],
        ),
    ] {
        const FIXTURE: &str = "icb_merged_draws";
        b.row(name, |b| {
            let encode = b.kernel(FIXTURE, entry)?;
            let spec =
                RenderPipelineSpec::new("icb_merged_vertex", "icb_merged_fragment", &[Some(COLOR)])
                    .for_indirect_commands();
            let pipeline = b.pipeline(FIXTURE, &spec)?;
            let drawn = b.words(&drawn.concat())?;
            let marks = b.words(&[101, 102, 103])?;
            let frame = b.floats(&FRAME)?;
            let places = b.floats(&PLACES.concat())?;
            executed(
                b,
                (IndirectCommandType::DRAW, N),
                (encode, pipeline),
                &[drawn, marks, frame, places],
                SIZE,
            )
        });
    }
    b.row("indexed-32", |b| {
        const FIXTURE: &str = "icb_merged_indexed";
        /// The pixel positions of a triangle at column `x`, whose long side passes between centres.
        fn at(x: f32) -> [[f32; 2]; 3] {
            [[x + 0.25, 0.25], [x + 3.25, 0.25], [x + 0.25, 3.25]]
        }
        let encode = b.kernel(FIXTURE, "icb_indexed_32")?;
        let spec =
            RenderPipelineSpec::new("icb_indexed_vertex", "icb_indexed_fragment", &[Some(COLOR)])
                .for_indirect_commands();
        let pipeline = b.pipeline(FIXTURE, &spec)?;
        // The first index, the indices, the instances, the base vertex and the base instance. The
        // last command's indices are past 16 bits, less the base vertex that brings them back.
        let far = 70_000u32;
        let drawn = b.words(
            &[
                [0, 3, 1, 0, 0],
                [3, 3, 2, 3, 0],
                [6, 3, 1, 0u32.wrapping_sub(far), 1],
            ]
            .concat(),
        )?;
        let marks = b.words(&[101, 102, 103])?;
        let frame = b.floats(&FRAME)?;
        let places = b.floats(&[at(0.0), at(4.0), at(8.0)].concat().concat())?;
        let tints = b.words(&[11, 12, 13])?;
        let indices = b.words(&[0, 1, 2, 0, 1, 2, far + 6, far + 7, far + 8])?;
        executed(
            b,
            (IndirectCommandType::DRAW_INDEXED, N),
            (encode, pipeline),
            &[drawn, marks, frame, places, tints, indices],
            SIZE,
        )
    });
}

/// Emit the texels of `count` commands of `types` that the kernel encodes over `buffers`, from its
/// buffer 1, for the pipeline the commands inherit.
fn executed(
    b: &mut Bench<'_>,
    (types, count): (IndirectCommandType, u32),
    (encode, pipeline): (Handle, Handle),
    buffers: &[Handle],
    size: [u32; 2],
) -> Result<(), Abort> {
    let commands = b.commands(
        &IcbDescriptor {
            command_types: types,
            inherit_pipeline_state: true,
            max_vertex_buffer_bind_count: 3,
            max_fragment_buffer_bind_count: 1,
            ..IcbDescriptor::new()
        },
        &blank(count),
    )?;
    let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
    let target = b.target(&TargetSpec::plain(PixelFormat::RGBA32Uint, size))?;
    let mut bound = vec![(table, 0)];
    bound.extend(buffers.iter().map(|&buffer| (buffer, 0)));
    let mut steps = vec![RenderStep::Pipeline(pipeline)];
    steps.extend(using(buffers, false, STAGE_VERTEX | STAGE_FRAGMENT));
    steps.push(executing(commands, count));
    let clear = PassColor::cleared(target, [0.0; 4]);
    b.render(&[
        encoding(encode, bound, count),
        RenderWork::Pass(RenderPass::clearing(vec![clear]).drawing(steps)),
    ])?;
    b.shows_texels("texels", target, size, Element::U32, 4)
}

// ---- Sizes, copies and addresses -----------------------------------------------------------------

/// `count` dispatches of `irw_mark`, command `i` of `i + 1` threads into the eight words of `out`
/// from `8 * i`; none is encoded where `mark` is absent.
fn marking(count: u32, mark: Option<(Handle, Handle)>) -> Vec<EncodedCommand> {
    (0..count)
        .map(|i| {
            EncodedCommand::Compute(mark.map_or_else(Vec::new, |(pipeline, out)| {
                vec![
                    ComputeCommandStep::Pipeline(pipeline),
                    ComputeCommandStep::KernelBuffer {
                        buffer: out,
                        offset: u64::from(32 * i),
                        index: 0,
                    },
                    ComputeCommandStep::DispatchThreads {
                        threads: [i + 1, 1, 1],
                        per_group: [i + 1, 1, 1],
                    },
                ]
            }))
        })
        .collect()
}

fn words(b: &mut Bench<'_>) {
    const DISPATCHES: IcbDescriptor = IcbDescriptor {
        command_types: IndirectCommandType::CONCURRENT_DISPATCH_THREADS,
        max_kernel_buffer_bind_count: 1,
        ..IcbDescriptor::new()
    };
    b.row("sizes", |b| {
        let sizes = b.kernel("icb_command_buffer_size", "icb_sizes")?;
        let into = b.commands(&DISPATCHES, &marking(5, None))?;
        let from = b.commands(&DISPATCHES, &marking(3, None))?;
        let table = b.arguments(&[ArgumentSlot::Commands(into), ArgumentSlot::Commands(from)])?;
        let out = b.zeroed(16)?;
        b.render(&[encoding(sizes, vec![(table, 0), (out, 0)], 2)])?;
        let held = b.read(out, 16)?;
        b.shows("sizes", held, Element::U32, 2);
        Ok(())
    });
    b.row("dispatches-copied", |b| {
        const FROM: u32 = 4;
        const INTO: u32 = 3;
        let copy = b.kernel("icb_command_copies", "icb_copies_compute")?;
        let mark = b.kernel_for_commands("icb_routed_writes", "irw_mark")?;
        let out = b.zeroed(32 * FROM as usize)?;
        let from = b.commands(&DISPATCHES, &marking(FROM, Some((mark, out))))?;
        let into = b.commands(&DISPATCHES, &marking(INTO, None))?;
        let table = b.arguments(&[ArgumentSlot::Commands(into), ArgumentSlot::Commands(from)])?;
        // The destination and the source of each thread: every command but the third is copied.
        let copies = b.words(&[0, 3, 1, 0, 2, 1])?;
        b.render(&[
            encoding(copy, vec![(table, 0), (copies, 0)], INTO),
            RenderWork::ComputeCommands {
                commands: into,
                first: 0,
                count: u64::from(INTO),
                used: vec![(out, true)],
            },
        ])?;
        let held = b.read(out, 32 * FROM as usize)?;
        b.shows("marks", held, Element::U32, 8);
        Ok(())
    });
    b.row("buffers-by-address", |b| {
        const COMMANDS: u32 = 2;
        const SIZE: [u32; 2] = [8, 8];
        const DRAWN: &str = "icb_routed_writes";
        let encoder = RenderPipelineSpec::converting(
            StageFunction::named("tail_bind"),
            VertexLayout::new(&[], &[]),
        );
        let encoder = b.pipeline("icb_encoder_tail", &encoder)?;
        let color = PixelFormat::RGBA8Unorm;
        let colors = [Some(ColorState::new(color))];
        let spec =
            RenderPipelineSpec::new("irw_vertex", "irw_fragment", &colors).for_indirect_commands();
        let pipeline = b.pipeline(DRAWN, &spec)?;
        // The host's half of each command is its draw, the vertex function's its buffers.
        let drawn = RenderCommandStep::Draw {
            primitive: PrimitiveType::Triangle,
            first: 0,
            count: 3,
            instances: 1,
            base_instance: 0,
        };
        let host = vec![EncodedCommand::Render(vec![drawn]); COMMANDS as usize];
        let descriptor = IcbDescriptor {
            command_types: IndirectCommandType::DRAW,
            inherit_pipeline_state: true,
            max_vertex_buffer_bind_count: 1,
            max_fragment_buffer_bind_count: 1,
            ..IcbDescriptor::new()
        };
        let commands = b.commands(&descriptor, &host)?;
        let corners = |x: f32, y: f32| {
            [[x, y], [x + 3.0, y], [x, y + 3.0]]
                .map(|[x, y]| [x / 4.0 - 1.0, 1.0 - y / 4.0, 0.0, 1.0])
                .concat()
        };
        let mut placed = Vec::new();
        for (x, y) in [(0.25, 0.25), (4.25, 4.25)] {
            placed.push(b.floats(&corners(x, y))?);
        }
        let unread = b.zeroed(16)?;
        // The entries of each command lie `counts[0]` apart, its vertex buffer's address first.
        let table = b.arguments(&[
            ArgumentSlot::Commands(commands),
            ArgumentSlot::Plain(3),
            ArgumentSlot::Address {
                buffer: placed[0],
                offset: 0,
            },
            ArgumentSlot::Address {
                buffer: unread,
                offset: 0,
            },
            ArgumentSlot::Plain(0),
            ArgumentSlot::Address {
                buffer: placed[1],
                offset: 0,
            },
            ArgumentSlot::Address {
                buffer: unread,
                offset: 0,
            },
        ])?;
        let mut encoding = vec![
            RenderStep::Pipeline(encoder),
            RenderStep::vertex_buffer(table, 0),
            RenderStep::UseResourceInStages {
                resource: StepResource::Commands(commands),
                usage: ResourceUsage::WRITE,
                stages: RenderStages::VERTEX,
            },
        ];
        encoding.extend(using(&[placed[0], placed[1], unread], false, STAGE_VERTEX));
        encoding.push(RenderStep::DrawInstanced {
            primitive: PrimitiveType::Point,
            first: 0,
            count: 1,
            instances: COMMANDS,
        });
        let encoded = RenderPass::sized([1, 1]).drawing(encoding);
        let target = b.target(&TargetSpec::plain(color, SIZE))?;
        let mut steps = vec![RenderStep::Pipeline(pipeline)];
        steps.extend(using(&placed, false, STAGE_VERTEX));
        steps.extend(using(&[unread], false, STAGE_FRAGMENT));
        steps.push(executing(commands, COMMANDS));
        let clear = PassColor::cleared(target, [0.0; 4]);
        b.render(&[
            RenderWork::Pass(encoded),
            RenderWork::Pass(RenderPass::clearing(vec![clear]).drawing(steps)),
        ])?;
        b.shows_texels("texels", target, SIZE, Element::U8, 4)
    });
}

// ---- Mesh draws ----------------------------------------------------------------------------------

/// The kernels of the mesh draws.
const ENCODERS: &str = "mesh_commands";
/// The functions whose texels name their threadgroup, its grid and its threads.
const GRIDS: &str = "mesh_draws";
/// The side of the mesh draws' targets: a threadgroup covers one pixel's centre.
const SIDE: [u32; 2] = [8, 8];

/// The mesh render pipeline of `object`, `mesh` and `fragment` over `attachments` word targets, for
/// commands.
fn mesh_pipeline(
    b: &mut Bench<'_>,
    fixture: &'static str,
    (object, mesh, fragment): (Option<&str>, &str, &str),
    attachments: u32,
) -> Result<Handle, Abort> {
    b.mesh_pipeline_for_commands(
        fixture,
        &MeshFunctions {
            object,
            mesh,
            fragment,
            attachments,
            depth: false,
            constants: None,
        },
    )
}

/// Emit the texels `attachments` targets hold after `count` commands of `table`'s first slot, which
/// `encode` writes over `table` and `buffers`, run behind `before`.
fn meshed(
    b: &mut Bench<'_>,
    (encode, commands, count): (Handle, Handle, u32),
    (states, buffers): (&[Handle], &[Handle]),
    (before, attachments): (Vec<RenderStep>, u32),
    threads: u32,
) -> Result<(), Abort> {
    let mut slots = vec![ArgumentSlot::Commands(commands)];
    slots.extend(
        states
            .iter()
            .map(|&state| ArgumentSlot::RenderPipeline(state)),
    );
    let table = b.arguments(&slots)?;
    let mut bound = vec![(table, 0)];
    bound.extend(buffers.iter().map(|&buffer| (buffer, 0)));
    let (mut targets, mut colors) = (Vec::new(), Vec::new());
    for _ in 0..attachments {
        let target = b.target(&TargetSpec::plain(PixelFormat::RGBA32Uint, SIDE))?;
        targets.push(target);
        colors.push(PassColor::cleared(target, [0.0; 4]));
    }
    let mut steps = before;
    steps.push(executing(commands, count));
    b.render(&[
        encoding(encode, bound, threads),
        RenderWork::Pass(RenderPass::clearing(colors).drawing(steps)),
    ])?;
    for (i, target) in targets.into_iter().enumerate() {
        b.shows_texels(&format!("color-{i}"), target, SIDE, Element::U32, 4)?;
    }
    Ok(())
}

fn meshes(b: &mut Bench<'_>) {
    const GROUPS: IndirectCommandType = IndirectCommandType::DRAW_MESH_THREADGROUPS;
    const THREADS: IndirectCommandType = IndirectCommandType::DRAW_MESH_THREADS;
    const FRAGMENT: &str = "mesh_draws_fragment";
    let inherited = |types| IcbDescriptor {
        command_types: types,
        inherit_pipeline_state: true,
        ..IcbDescriptor::new()
    };
    let setting = |types| IcbDescriptor {
        command_types: types,
        max_object_buffer_bind_count: 1,
        max_mesh_buffer_bind_count: 1,
        ..IcbDescriptor::new()
    };
    b.row("own-states", |b| {
        let encode = b.kernel(ENCODERS, "enc_own")?;
        let object = (Some("mesh_draws_object"), "mesh_draws_mesh", FRAGMENT);
        let object = mesh_pipeline(b, GRIDS, object, 2)?;
        let grid = mesh_pipeline(b, GRIDS, (None, "mesh_draws_grid", FRAGMENT), 2)?;
        let control = b.words(&[2, 1, 0, 0])?;
        let commands = b.commands(&setting(GROUPS.union(THREADS)), &blank(2))?;
        meshed(
            b,
            (encode, commands, 2),
            (&[object, grid], &[control]),
            (using(&[control], false, STAGE_OBJECT).collect(), 2),
            2,
        )
    });
    b.row("behind-a-barrier", |b| {
        const FIXTURE: &str = "mesh_barrier";
        const FRAGMENT: &str = "mesh_barrier_fragment";
        let encode = b.kernel(ENCODERS, "enc_barrier")?;
        let writer = mesh_pipeline(b, FIXTURE, (None, "mesh_barrier_writer", FRAGMENT), 1)?;
        let reader = (Some("mesh_barrier_object"), "mesh_barrier_mesh", FRAGMENT);
        let reader = mesh_pipeline(b, FIXTURE, reader, 1)?;
        let control = b.zeroed(16)?;
        let barrier = b.words(&[1])?;
        let commands = b.commands(&setting(GROUPS), &blank(2))?;
        meshed(
            b,
            (encode, commands, 2),
            (&[writer, reader], &[control, barrier]),
            (
                using(&[control], true, STAGE_OBJECT | STAGE_MESH).collect(),
                1,
            ),
            1,
        )
    });
    // The kernel's draws, for the pipeline the encoder sets.
    for (name, entry, types, count) in [
        ("threadgroups", "enc_groups", GROUPS, 1),
        ("threads", "enc_threads", THREADS, 1),
        ("one-reset", "enc_reset", GROUPS.union(THREADS), 2),
    ] {
        b.row(name, |b| {
            let encode = b.kernel(ENCODERS, entry)?;
            let grid = mesh_pipeline(b, GRIDS, (None, "mesh_draws_grid", FRAGMENT), 2)?;
            let commands = b.commands(&inherited(types), &blank(count))?;
            let set = vec![RenderStep::Pipeline(grid)];
            meshed(b, (encode, commands, count), (&[], &[]), (set, 2), 1)
        });
    }
    b.row("a-varying-nothing-writes", |b| {
        const FIXTURE: &str = "examples/icb_linked_arguments";
        b.library(FIXTURE)?;
        b.shows_whether_made("made", |b| {
            b.mesh_pipeline_for_commands(
                FIXTURE,
                &MeshFunctions {
                    object: None,
                    mesh: "position_mesh",
                    fragment: "mesh_varying_fragment",
                    attachments: 0,
                    depth: true,
                    constants: None,
                },
            )
        })
    });
    b.row("points-of-a-vertex-function", |b| {
        let encode = b.kernel(ENCODERS, "enc_draw")?;
        let marking = RenderPipelineSpec::converting(
            StageFunction::named("vtx"),
            VertexLayout::new(&[], &[]),
        )
        .for_indirect_commands();
        let marking = b.pipeline(ENCODERS, &marking)?;
        let marks = b.zeroed(32)?;
        let descriptor = IcbDescriptor {
            inherit_buffers: true,
            ..inherited(IndirectCommandType::DRAW)
        };
        let commands = b.commands(&descriptor, &blank(1))?;
        let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
        let pass = RenderPass::sized([1, 1]).drawing(vec![
            RenderStep::Pipeline(marking),
            RenderStep::vertex_buffer(marks, 2),
            executing(commands, 1),
        ]);
        b.render(&[
            encoding(encode, vec![(table, 0)], 1),
            RenderWork::Pass(pass),
        ])?;
        let held = b.read(marks, 32)?;
        b.shows("marks", held, Element::U32, 8);
        Ok(())
    });
}

// ---- Mesh draws with buffers and threadgroup memory of a kernel's --------------------------------

/// The kernel's commands with constant lengths, and where `read`, its last command set again by a
/// kernel that reads its length and sizes.
fn mesh_buffers(b: &mut Bench<'_>, read: bool) {
    /// The object threadgroups of each command.
    const GROUPS: [u32; 4] = [2, 0, 1, 3];
    /// The words each command's object function uses of its two threadgroup memory arguments, of
    /// the 512 and 256 bytes the kernel gives it, its first record and the row it fills.
    const USES: [[u32; 4]; 4] = [
        [128, 64, 0, 0],
        [128, 64, 2, 1],
        [64, 32, 3, 2],
        [16, 16, 4, 3],
    ];
    /// What the other kernel reads: 48 object threads, and 1,024 bytes; 16 threads to an object
    /// threadgroup, and index 0 of the memory; one thread to a mesh threadgroup.
    const DRAW: [[u32; 4]; 3] = [[48, 1, 1, 1024], [16, 1, 1, 0], [1, 1, 1, 0]];
    /// The command it sets, and the slots of its object, mesh and fragment buffers.
    const AT: [u32; 4] = [3, 1, 0, 0];
    const RECORDS: usize = 8;
    let row = if read {
        "a-length-and-sizes-read"
    } else {
        "lengths-and-buffers"
    };
    b.row(row, |b| {
        let encode = b.kernel("icb_mesh_buffers", "icb_mesh_lengths")?;
        let functions = (Some("mol_object"), "mol_mesh", "mol_fragment");
        let state = mesh_pipeline(b, "mesh_object_lengths", functions, 1)?;
        let mut used = USES;
        if read {
            // All the memory of the longer length.
            used[3][0] = DRAW[0][3] / 4;
        }
        let uses = b.words(&used.concat())?;
        let out = b.zeroed(16 * RECORDS)?;
        let grids = b.words(&GROUPS.map(|n| [n, 1, 1, 0]).concat())?;
        let descriptor = IcbDescriptor {
            command_types: IndirectCommandType::DRAW_MESH_THREADGROUPS,
            max_object_buffer_bind_count: 2,
            max_mesh_buffer_bind_count: u32::from(read),
            max_fragment_buffer_bind_count: u32::from(read),
            max_object_threadgroup_memory_bind_count: 2,
            ..IcbDescriptor::new()
        };
        let stated: Vec<EncodedCommand> = GROUPS
            .iter()
            .map(|_| EncodedCommand::Render(vec![RenderCommandStep::Pipeline(state)]))
            .collect();
        let commands = b.commands(&descriptor, &stated)?;
        let mut before: Vec<RenderStep> = using(&[uses], false, STAGE_OBJECT).collect();
        before.extend(using(&[out], true, STAGE_OBJECT));
        let count = GROUPS.len() as u32;
        let (mut encode, mut buffers, mut threads) = (encode, vec![uses, out, grids], count);
        if read {
            let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
            let bound = [table, uses, out, grids].map(|buffer| (buffer, 0));
            b.render(&[encoding(encode, bound.to_vec(), count)])?;
            let (draw, at) = (b.words(&DRAW.concat())?, b.words(&AT)?);
            let unread = b.zeroed(16)?;
            encode = b.kernel("icb_mesh_buffers", "icb_mesh_slots")?;
            before.extend(using(&[unread], false, STAGE_MESH | STAGE_FRAGMENT));
            (buffers, threads) = (vec![draw, at, out, unread, unread], 1);
        }
        meshed(
            b,
            (encode, commands, count),
            (&[], &buffers),
            (before, 1),
            threads,
        )?;
        let held = b.read(out, 16 * RECORDS)?;
        b.shows("records", held, Element::U32, 4);
        Ok(())
    });
}
