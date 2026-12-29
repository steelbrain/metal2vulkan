//! What the commands that a shader sets in part leave, the host having set the rest or the encoder
//! that runs them binding it.
//!
//! | case | what its rows run |
//! |---|---|
//! | [`DISPATCHES`] | dispatches whose kernel sets every state, only buffers, buffers of two command buffers, only the dispatch, an imageblock size or a stage-in region; copies within, between and into command buffers; a reset; the words behind an encoder |
//! | [`DRAWS`] | draws whose kernel or vertex function sets only vertex buffers, only the draw, an indexed draw or a patch draw |
//! | [`PRIMITIVES`] | indexed draws of each primitive type a vertex function sets, over a target |
//! | [`MESHES`] | mesh draws a kernel sets, and one an encoder draws |
//! | [`BESIDE`] | what a kernel writes beside the commands it sets, which nothing runs |
//!
//! # Why this family is safe
//!
//! Every count, index and offset a shader reads is written here and lies inside its buffer, a
//! command buffer takes the types it was made for alone, and no command draws more than ten
//! vertices or dispatches more than 128 threads. No fixture loops.

use crate::case::{
    Abort, ArgumentSlot, Case, Handle, StageInAttribute, StageInLayout, StageInput, STAGE_FRAGMENT,
    STAGE_MESH, STAGE_OBJECT, STAGE_VERTEX,
};
use crate::degradation::Degradation;
use crate::indirect_commands::{
    ComputeCommandStep, EncodedCommand, IcbDescriptor, RenderCommandStep,
};
use crate::render::{
    ColorState, Dispatch, MeshPipelineSpec, PassColor, RenderPass, RenderPipelineSpec, RenderStep,
    RenderWork, StageFunction, StepResource, TargetSpec, TessellationState, VertexLayout,
};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{
    AttributeFormat, IndexType, IndirectCommandType, PixelFormat, PrimitiveType, RenderStages,
    ResourceUsage, StepFunction, TessellationFactorStepFunction, TessellationPartitionMode,
};

/// The cases' names.
pub const DISPATCHES: &str = "shader-commands-dispatches-in-part";
pub const DRAWS: &str = "shader-commands-draws-in-part";
pub const PRIMITIVES: &str = "shader-commands-primitives";
pub const MESHES: &str = "shader-commands-mesh-writes";
pub const BESIDE: &str = "shader-commands-beside-an-answer";

/// The notices of draws whose vertex function writes `[[point_size]]` and whose fragment's color is a
/// `half4` the state blends.
const POINTS: [Degradation; 2] = [
    Degradation::HalfOutputFastMathBlend,
    Degradation::DevicePointSize,
];

/// The notices of a draw of patches: Vulkan's own tessellator.
const PATCHES: [Degradation; 4] = [
    Degradation::TessellationFactorEdgeCases,
    Degradation::TessellationFactorScale,
    Degradation::TessellationTriangleOrder,
    Degradation::TessellationWinding,
];

/// Every case.
pub fn all() -> Vec<Box<dyn Case>> {
    vec![
        Box::new(Scene::new(DISPATCHES, dispatches)),
        Box::new(Scene::new(DRAWS, draws).announcing(&PATCHES)),
        Box::new(Scene::new(PRIMITIVES, primitives).announcing(&POINTS)),
        Box::new(Scene::new(MESHES, meshes)),
        Box::new(Scene::new(BESIDE, beside)),
    ]
}

/// The words of a window: a shader places command `i`'s buffers 256 bytes times `i` in.
const WINDOW: usize = 64;

/// The kernel that writes `params[0]` times its thread's number and `params[1]` through threadgroup
/// memory, and the vertex function that does over its vertex and instance.
const TEMPLATE: &str = "icb_replay_template";
const DRAWN: &str = "icb_render_replay_template";
/// The kernel that adds what its thread reads of its dispatch to one of `params[1]` words.
const GRID: &str = "icb_replay_grid_template";

/// Both ways to dispatch.
const EITHER: IndirectCommandType = IndirectCommandType::CONCURRENT_DISPATCH
    .union(IndirectCommandType::CONCURRENT_DISPATCH_THREADS);

/// Commands of either dispatch with their own pipeline, two buffers and one threadgroup length.
const OWN: IcbDescriptor = IcbDescriptor {
    command_types: EITHER,
    max_kernel_buffer_bind_count: 2,
    max_kernel_threadgroup_memory_bind_count: 1,
    ..IcbDescriptor::new()
};

/// A window of each pair of words, the rest of it 0.
fn windows(pairs: &[[u32; 2]]) -> Vec<u32> {
    let mut words = vec![0; pairs.len() * WINDOW];
    for (window, pair) in words.as_chunks_mut::<WINDOW>().0.iter_mut().zip(pairs) {
        window[..2].copy_from_slice(pair);
    }
    words
}

/// The bytes before window `i`.
fn at(i: usize) -> u64 {
    (4 * WINDOW * i) as u64
}

/// The compute pass that runs `pipeline` over `threads` threads of one threadgroup, `buffers` bound
/// from index 0.
fn encoding(pipeline: Handle, buffers: &[Handle], threads: u32) -> RenderWork {
    RenderWork::Dispatch(Dispatch {
        pipeline,
        buffers: buffers.iter().map(|&buffer| (buffer, 0)).collect(),
        textures: Vec::new(),
        grid: [threads, 1, 1],
        threads: [threads, 1, 1],
    })
}

/// The first `count` compute commands of `commands`, which read `params` and write `out`.
fn running(commands: Handle, count: u64, (params, out): (Handle, Handle)) -> RenderWork {
    RenderWork::ComputeCommands {
        commands,
        first: 0,
        count,
        used: vec![(params, false), (out, true)],
    }
}

/// Emit the first `windows` windows of `out`.
fn shows_windows(b: &mut Bench<'_>, out: Handle, windows: usize) -> Result<(), Abort> {
    let held = b.read(out, 4 * WINDOW * windows)?;
    b.shows("words", held, Element::U32, WINDOW as u32);
    Ok(())
}

// ---- Dispatches ----------------------------------------------------------------------------------

/// The steps of a host's command: `pipeline`, the windows `i` of `params` and `out`, and the
/// threadgroup `length`.
fn placed(
    pipeline: Handle,
    (params, out): (Handle, Handle),
    i: usize,
    length: u32,
) -> Vec<ComputeCommandStep> {
    vec![
        ComputeCommandStep::Pipeline(pipeline),
        ComputeCommandStep::KernelBuffer {
            buffer: params,
            offset: at(i),
            index: 0,
        },
        ComputeCommandStep::KernelBuffer {
            buffer: out,
            offset: at(i),
            index: 1,
        },
        ComputeCommandStep::ThreadgroupMemoryLength { length, index: 0 },
    ]
}

/// A dispatch of `threads` in threadgroups of `per_group`.
const fn over(threads: [u32; 3], per_group: [u32; 3]) -> ComputeCommandStep {
    ComputeCommandStep::DispatchThreads { threads, per_group }
}

/// The steps of a host's command whose buffers a shader sets: `pipeline`, a threadgroup length of 32
/// bytes and 64 threads in groups of 8.
fn unbound(pipeline: Handle) -> EncodedCommand {
    EncodedCommand::Compute(vec![
        ComputeCommandStep::Pipeline(pipeline),
        ComputeCommandStep::ThreadgroupMemoryLength {
            length: 32,
            index: 0,
        },
        over([64, 1, 1], [8, 1, 1]),
    ])
}

/// `count` commands the host leaves as they are made.
fn unset(count: usize) -> Vec<EncodedCommand> {
    vec![EncodedCommand::Compute(Vec::new()); count]
}

fn dispatches(b: &mut Bench<'_>) {
    const PAIRS: [[u32; 2]; 2] = [[3, 5], [7, 11]];
    b.row("every-state", |b| {
        let encode = b.kernel("icb_replay_encode", "icb_replay_encode")?;
        let template = b.kernel_for_commands(TEMPLATE, TEMPLATE)?;
        let commands = b.commands(&OWN, &unset(2))?;
        let table = b.arguments(&[
            ArgumentSlot::Commands(commands),
            ArgumentSlot::ComputePipeline(template),
        ])?;
        let params = b.words(&windows(&PAIRS))?;
        let out = b.zeroed(4 * WINDOW * 2)?;
        b.render(&[
            encoding(encode, &[table, params, out], 2),
            running(commands, 2, (params, out)),
        ])?;
        shows_windows(b, out, 2)
    });
    b.row("buffers", |b| {
        const ENCODE: &str = "icb_replay_encode_buffers";
        let encode = b.kernel(ENCODE, ENCODE)?;
        let template = b.kernel_for_commands(TEMPLATE, TEMPLATE)?;
        let commands = b.commands(&OWN, &[unbound(template), unbound(template)])?;
        let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
        let params = b.words(&windows(&PAIRS))?;
        let out = b.zeroed(4 * WINDOW * 2)?;
        b.render(&[
            encoding(encode, &[table, params, out], 2),
            running(commands, 2, (params, out)),
        ])?;
        shows_windows(b, out, 2)
    });
    b.row("buffers-of-two-command-buffers", |b| {
        const ENCODE: &str = "icb_replay_encode_buffers_two";
        let encode = b.kernel(ENCODE, ENCODE)?;
        let template = b.kernel_for_commands(TEMPLATE, TEMPLATE)?;
        let host = [unbound(template), unbound(template)];
        let (first, second) = (b.commands(&OWN, &host)?, b.commands(&OWN, &host)?);
        let table = b.arguments(&[
            ArgumentSlot::Commands(first),
            ArgumentSlot::Commands(second),
        ])?;
        let params = b.words(&windows(&PAIRS))?;
        let out = b.zeroed(4 * WINDOW * 4)?;
        b.render(&[
            encoding(encode, &[table, params, out], 2),
            running(first, 2, (params, out)),
            running(second, 2, (params, out)),
        ])?;
        shows_windows(b, out, 4)
    });
    // The pipeline and the buffers are the executing encoder's. A group of 8 by 4 threads takes 128
    // bytes.
    b.row("grids", |b| {
        const ENCODE: &str = "icb_replay_encode_dispatch";
        let encode = b.kernel(ENCODE, ENCODE)?;
        let template = b.kernel_for_commands(GRID, GRID)?;
        let descriptor = IcbDescriptor {
            inherit_pipeline_state: true,
            inherit_buffers: true,
            max_kernel_buffer_bind_count: 0,
            ..OWN
        };
        let commands = b.commands(&descriptor, &unset(3))?;
        let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
        // 16 by 4 threads, 2 by 1 threadgroups, and 10 by 6 threads, whose last groups are cut.
        let grids = b.words(&[[16, 4, 1, 0], [2, 1, 1, 1], [10, 6, 1, 0]].concat())?;
        let params = b.words(&[3, 40])?;
        let out = b.zeroed(4 * WINDOW)?;
        b.render(&[
            encoding(encode, &[table, grids, params, out], 3),
            RenderWork::InheritedComputeCommands {
                pipeline: template,
                buffers: vec![(params, 0), (out, 0)],
                commands,
                first: 0,
                count: 3,
            },
        ])?;
        shows_windows(b, out, 1)
    });
    copied(b);
    b.row("imageblock-sizes", |b| {
        const ENCODE: &str = "icb_imageblock_encode";
        const CELLS: &str = "icb_imageblock_template";
        const COMMANDS: usize = 4;
        let encode = b.kernel(ENCODE, ENCODE)?;
        let template = b.kernel_for_commands(CELLS, CELLS)?;
        let descriptor = IcbDescriptor {
            command_types: IndirectCommandType::CONCURRENT_DISPATCH_THREADS,
            max_kernel_buffer_bind_count: 1,
            ..IcbDescriptor::new()
        };
        let host =
            vec![EncodedCommand::Compute(vec![ComputeCommandStep::Pipeline(template)]); COMMANDS];
        let commands = b.commands(&descriptor, &host)?;
        let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
        // Each command's imageblock and its threadgroup, and its threads.
        let shapes: [[u16; 4]; COMMANDS] = [[4, 2, 4, 2], [8, 4, 2, 2], [16, 2, 8, 1], [1; 4]];
        let shapes: Vec<u8> = (shapes.concat().iter())
            .flat_map(|side| side.to_le_bytes())
            .collect();
        let shapes = b.buffer(&shapes)?;
        let grids = b.words(&[8, 2, 2, 4, 16, 1, 3, 1])?;
        // A command's window is 64 threads' four words; none has more than 16 threads.
        let out = b.zeroed(4 * 1024)?;
        b.render(&[
            encoding(encode, &[table, shapes, grids, out], COMMANDS as u32),
            RenderWork::ComputeCommands {
                commands,
                first: 0,
                count: COMMANDS as u64,
                used: vec![(out, true)],
            },
        ])?;
        let held = b.read(out, 4 * 1024)?;
        for (i, window) in held.as_chunks::<1024>().0.iter().enumerate() {
            let name = format!("command-{i}");
            b.shows(&name, window[..256].to_vec(), Element::U32, 4);
        }
        Ok(())
    });
    b.row("stage-in-regions", |b| {
        const ENCODE: &str = "icb_stage_in_encode";
        const FETCH: &str = "icb_stage_in_template";
        let encode = b.kernel(ENCODE, ENCODE)?;
        // One word a thread of the region's first axis, from buffer 1.
        let fetched = StageInput::new(
            vec![StageInAttribute {
                index: 0,
                format: AttributeFormat::UInt,
                offset: 0,
                buffer_index: 1,
            }],
            vec![StageInLayout {
                buffer_index: 1,
                stride: Some(4),
                step_function: StepFunction::ThreadPositionInGridX,
                step_rate: 1,
            }],
            2,
        );
        let template = b.kernel_for_commands_fetching(FETCH, FETCH, &fetched)?;
        let descriptor = IcbDescriptor {
            command_types: IndirectCommandType::CONCURRENT_DISPATCH_THREADS,
            inherit_pipeline_state: true,
            inherit_buffers: true,
            ..IcbDescriptor::new()
        };
        let commands = b.commands(&descriptor, &unset(3))?;
        let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
        // Each region's origin with the command's threads, and its size with a threadgroup's.
        let origins = b.words(&[[2, 0, 0, 4], [9, 1, 2, 5], [16, 3, 4, 8]].concat())?;
        let sizes = b.words(&[[6, 1, 1, 4], [5, 2, 1, 5], [16, 1, 3, 4]].concat())?;
        let out = b.zeroed(512)?;
        let data: Vec<u32> = (0..32).map(|i| 0x5000 + 3 * i).collect();
        let data = b.words(&data)?;
        b.render(&[
            encoding(encode, &[table, origins, sizes, out, data], 3),
            RenderWork::InheritedComputeCommands {
                pipeline: template,
                buffers: vec![(out, 0), (data, 0)],
                commands,
                first: 0,
                count: 3,
            },
        ])?;
        let held = b.read(out, 512)?;
        b.shows("words", held, Element::U32, 4);
        Ok(())
    });
    b.row("one-reset", |b| {
        let encode = b.kernel("icb_reset_encode", "icb_reset_encode")?;
        let template = b.kernel_for_commands(TEMPLATE, TEMPLATE)?;
        let drawn = b.pipeline(DRAWN, &writing(DRAWN))?;
        let params = b.words(&windows(&[[5, 10], [7, 20], [3, 1], [2, 100], [9, 5]]))?;
        let out = b.zeroed(4 * WINDOW * 5)?;
        let host: Vec<EncodedCommand> = (0..3)
            .map(|i| {
                let mut steps = placed(template, (params, out), i, 32);
                steps.push(over([64, 1, 1], [8, 1, 1]));
                EncodedCommand::Compute(steps)
            })
            .collect();
        let computed = b.commands(&OWN, &host)?;
        let host: Vec<EncodedCommand> = (3..5)
            .map(|i| {
                let mut steps = vec![RenderCommandStep::Pipeline(drawn)];
                steps.extend(bound((params, out), i));
                steps.push(points(0, 4, 2, 0));
                EncodedCommand::Render(steps)
            })
            .collect();
        let descriptor = IcbDescriptor {
            command_types: IndirectCommandType::DRAW,
            max_vertex_buffer_bind_count: 2,
            ..IcbDescriptor::new()
        };
        let rendered = b.commands(&descriptor, &host)?;
        let table = b.arguments(&[
            ArgumentSlot::Commands(computed),
            ArgumentSlot::Commands(rendered),
        ])?;
        let mut steps = reached(&[(params, false), (out, true)], STAGE_VERTEX);
        steps.push(executing(rendered, 0, 2));
        b.render(&[
            encoding(encode, &[table, params, out], 2),
            running(computed, 3, (params, out)),
            RenderWork::Pass(RenderPass::sized([1, 1]).drawing(steps)),
        ])?;
        shows_windows(b, out, 5)
    });
    b.row("words-behind-an-encoder", |b| {
        const THREADS: u32 = 4;
        let count = b.kernel("icb_encoder_tail", "tail_count")?;
        let commands = b.commands(&OWN, &unset(1))?;
        // The structure is the command buffer and two counts, 2 and 7; eight words follow it.
        let pair =
            |low: u32, high: u32| ArgumentSlot::Plain(u64::from(high) << 32 | u64::from(low));
        let mut slots = vec![ArgumentSlot::Commands(commands), pair(2, 7)];
        slots.extend((0..THREADS).map(|i| pair(0x200 * i + 0x55, 0x200 * i + 0x155)));
        let table = b.arguments(&slots)?;
        b.render(&[encoding(count, &[table], THREADS)])?;
        let held = b.read(table, 8 * slots.len())?;
        b.shows("words", held[16..].to_vec(), Element::U32, 2);
        Ok(())
    });
}

/// Copies from one command buffer into another and within it, a buffer set before one and after
/// another, and copies into commands that inherit their pipeline and buffers.
fn copied(b: &mut Bench<'_>) {
    b.row("copies", |b| {
        const PAIRS: [[u32; 2]; 7] = [
            [3, 40],
            [11, 24],
            [5, 17],
            [0, 1],
            [7, 32],
            [13, 20],
            [17, 48],
        ];
        let encode = b.kernel("icb_copy_encode", "icb_copy_encode")?;
        let template = b.kernel_for_commands(GRID, GRID)?;
        let params = b.words(&windows(&PAIRS))?;
        let out = b.zeroed(4 * WINDOW * PAIRS.len())?;
        let host = |window: usize, length: u32, last: &[ComputeCommandStep]| {
            let mut steps = placed(template, (params, out), window, length);
            steps.extend_from_slice(last);
            EncodedCommand::Compute(steps)
        };
        let empty = || EncodedCommand::Compute(Vec::new());
        let into = b.commands(
            &OWN,
            &[
                empty(),
                host(5, 128, &[over([4, 1, 1], [4, 1, 1])]),
                empty(),
                empty(),
                host(4, 128, &[over([8, 8, 1], [8, 1, 1])]),
            ],
        )?;
        let groups = ComputeCommandStep::DispatchThreadgroups {
            groups: [3, 2, 1],
            threads: [4, 2, 1],
        };
        let from = b.commands(
            &OWN,
            &[
                host(
                    0,
                    128,
                    &[over([16, 4, 1], [4, 2, 1]), ComputeCommandStep::Barrier],
                ),
                host(1, 128, &[groups]),
                host(2, 64, &[over([12, 1, 1], [3, 1, 1])]),
                empty(),
            ],
        )?;
        let descriptor = IcbDescriptor {
            inherit_pipeline_state: true,
            inherit_buffers: true,
            max_kernel_buffer_bind_count: 0,
            ..OWN
        };
        let inheriting = b.commands(&descriptor, &unset(3))?;
        let table = b.arguments(&[
            ArgumentSlot::Commands(into),
            ArgumentSlot::Commands(from),
            ArgumentSlot::Commands(inheriting),
        ])?;
        // Each thread's: the copied command and its source, its window, the command copied within
        // and its source, and the inheriting command and its source.
        let copies = b.words(&[[0, 1, 3, 2, 0, 1, 2], [1, 3, 5, 3, 4, 2, 0]].concat())?;
        b.render(&[
            encoding(encode, &[table, copies, params, out], 2),
            running(into, 5, (params, out)),
            RenderWork::InheritedComputeCommands {
                pipeline: template,
                buffers: vec![(params, at(6)), (out, at(6))],
                commands: inheriting,
                first: 1,
                count: 2,
            },
        ])?;
        shows_windows(b, out, PAIRS.len())
    });
}

// ---- Draws ---------------------------------------------------------------------------------------

/// The pipeline of `vertex`, which writes a buffer and no position, for commands.
const fn writing(vertex: &str) -> RenderPipelineSpec<'_> {
    RenderPipelineSpec::converting(StageFunction::named(vertex), VertexLayout::new(&[], &[]))
        .for_indirect_commands()
}

/// The steps of a host's command that bind the windows `i` of `params` and `out`.
fn bound((params, out): (Handle, Handle), i: usize) -> [RenderCommandStep; 2] {
    [params, out].map(|buffer| RenderCommandStep::VertexBuffer {
        buffer,
        offset: at(i),
        index: u32::from(buffer == out),
    })
}

/// A draw of `count` points from `first`, `instances` from `base`.
const fn points(first: u32, count: u32, instances: u32, base: u32) -> RenderCommandStep {
    RenderCommandStep::Draw {
        primitive: PrimitiveType::Point,
        first,
        count,
        instances,
        base_instance: base,
    }
}

/// The steps that make each buffer resident for `stages`, for writing where it says so.
fn reached(buffers: &[(Handle, bool)], stages: u64) -> Vec<RenderStep> {
    (buffers.iter())
        .map(|&(buffer, write)| RenderStep::UseBuffer {
            buffer,
            write,
            stages,
        })
        .collect()
}

/// The execution of `count` commands from `first`.
const fn executing(commands: Handle, first: u64, count: u64) -> RenderStep {
    RenderStep::ExecuteCommands {
        commands,
        first,
        count,
    }
}

/// The pass that draws `count` points with `encoder`, whose vertex function writes `commands` over
/// `buffers`.
fn encoded_by_a_draw(
    encoder: Handle,
    commands: Handle,
    buffers: &[Handle],
    (count, instances): (u32, u32),
) -> RenderWork {
    let mut steps = vec![RenderStep::Pipeline(encoder)];
    steps.extend(
        (0..)
            .zip(buffers)
            .map(|(i, &buffer)| RenderStep::vertex_buffer(buffer, i)),
    );
    steps.push(RenderStep::UseResourceInStages {
        resource: StepResource::Commands(commands),
        usage: ResourceUsage::WRITE,
        stages: RenderStages::VERTEX,
    });
    steps.push(RenderStep::DrawInstanced {
        primitive: PrimitiveType::Point,
        first: 0,
        count,
        instances,
    });
    RenderWork::Pass(RenderPass::sized([1, 1]).drawing(steps))
}

fn draws(b: &mut Bench<'_>) {
    // Vertices 0 and 1 set the buffers of commands 1 and 2, whose draws are the host's; vertex 2 is
    // past the range's length.
    b.row("buffers-a-vertex-function-sets", |b| {
        const ENCODE: &str = "icb_render_replay_encode";
        let encoder = StageFunction::named(ENCODE);
        let encoder = RenderPipelineSpec::converting(encoder, VertexLayout::new(&[], &[]));
        let encoder = b.pipeline(ENCODE, &encoder)?;
        let drawn = b.pipeline(DRAWN, &writing(DRAWN))?;
        let descriptor = IcbDescriptor {
            command_types: IndirectCommandType::DRAW,
            max_vertex_buffer_bind_count: 2,
            max_fragment_buffer_bind_count: 1,
            ..IcbDescriptor::new()
        };
        let host = |draw| EncodedCommand::Render(vec![RenderCommandStep::Pipeline(drawn), draw]);
        let commands = b.commands(
            &descriptor,
            &[
                EncodedCommand::Render(Vec::new()),
                host(points(0, 4, 1, 0)),
                host(points(2, 3, 2, 1)),
            ],
        )?;
        let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
        let params = b.words(&windows(&[[3, 5], [7, 11]]))?;
        let out = b.zeroed(4 * WINDOW * 2)?;
        let range = b.words(&[1, 2])?;
        let mut steps = reached(&[(params, false), (out, true)], STAGE_VERTEX);
        steps.push(executing(commands, 1, 2));
        b.render(&[
            encoded_by_a_draw(encoder, commands, &[table, params, out, range], (3, 1)),
            RenderWork::Pass(RenderPass::sized([1, 1]).drawing(steps)),
        ])?;
        shows_windows(b, out, 2)
    });
    // The pipeline and the buffers are the executing encoder's.
    let inheriting = |types| IcbDescriptor {
        command_types: types,
        inherit_pipeline_state: true,
        inherit_buffers: true,
        ..IcbDescriptor::new()
    };
    b.row("draws", |b| {
        const ENCODE: &str = "icb_render_replay_encode_draw_only";
        const COMMANDS: u32 = 3;
        let encode = b.kernel(ENCODE, ENCODE)?;
        let drawn = b.pipeline(DRAWN, &writing(DRAWN))?;
        let blank = vec![EncodedCommand::Render(Vec::new()); COMMANDS as usize];
        let commands = b.commands(&inheriting(IndirectCommandType::DRAW), &blank)?;
        let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
        let params = b.words(&[3, 20])?;
        let out = b.zeroed(4 * WINDOW)?;
        let steps = vec![
            RenderStep::Pipeline(drawn),
            RenderStep::vertex_buffer(params, 0),
            RenderStep::vertex_buffer(out, 1),
            executing(commands, 0, COMMANDS.into()),
        ];
        b.render(&[
            encoding(encode, &[table, params, out], COMMANDS),
            RenderWork::Pass(RenderPass::sized([1, 1]).drawing(steps)),
        ])?;
        shows_windows(b, out, 1)
    });
    b.row("indexed-draws", |b| {
        const ENCODE: &str = "icb_render_indexed_encode";
        let encode = b.kernel(ENCODE, ENCODE)?;
        let drawn = b.pipeline(DRAWN, &writing(DRAWN))?;
        let params = b.words(&windows(&[[3, 20], [7, 1], [5, 100]]))?;
        let out = b.zeroed(4 * WINDOW * 3)?;
        // Command 0 draws the five after the first, less 2; command 1 the first three words, plus
        // 4; the host's the four from the second word, plus 1.
        let short: Vec<u8> = ([9u16, 2, 7, 3, 5, 11, 4, 0].iter())
            .flat_map(|index| index.to_le_bytes())
            .collect();
        let short = b.buffer(&short)?;
        let wide = b.words(&[6, 0, 11, 2, 9, 1])?;
        let mut host: Vec<Vec<RenderCommandStep>> = (0..3)
            .map(|i| {
                let mut steps = vec![RenderCommandStep::Pipeline(drawn)];
                steps.extend(bound((params, out), i));
                steps
            })
            .collect();
        host[2].push(RenderCommandStep::DrawIndexed {
            primitive: PrimitiveType::Point,
            count: 4,
            index_type: IndexType::UInt32,
            indices: wide,
            offset: 4,
            instances: 1,
            base_vertex: 1,
            base_instance: 1,
        });
        let descriptor = IcbDescriptor {
            command_types: IndirectCommandType::DRAW_INDEXED,
            max_vertex_buffer_bind_count: 2,
            ..IcbDescriptor::new()
        };
        let host: Vec<EncodedCommand> = host.into_iter().map(EncodedCommand::Render).collect();
        let commands = b.commands(&descriptor, &host)?;
        let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
        let used = [(params, false), (short, false), (wide, false), (out, true)];
        let mut steps = reached(&used, STAGE_VERTEX);
        steps.push(executing(commands, 0, 3));
        b.render(&[
            encoding(encode, &[table, short, wide, params, out], 2),
            RenderWork::Pass(RenderPass::sized([1, 1]).drawing(steps)),
        ])?;
        shows_windows(b, out, 3)
    });
    b.row("patch-draws", |b| {
        const ENCODE: &str = "icb_render_patch_encode";
        const PATCH: &str = "icb_render_patch_template";
        const COMMANDS: u32 = 6;
        /// The words of the marks: eight instances of eight patches of a 5 by 5 grid.
        const MARKS: usize = 8 * 8 * 25;
        let encode = b.kernel(ENCODE, ENCODE)?;
        let state = TessellationState::new()
            .partitioned(TessellationPartitionMode::Integer)
            .stepping(TessellationFactorStepFunction::PerPatch);
        let layout = VertexLayout::new(&[], &[]);
        let spec = RenderPipelineSpec::tessellating(StageFunction::named(PATCH), layout, state)
            .for_indirect_commands();
        let drawn = b.pipeline(PATCH, &spec)?;
        let blank = vec![EncodedCommand::Render(Vec::new()); COMMANDS as usize];
        let commands = b.commands(&inheriting(IndirectCommandType::DRAW_PATCHES), &blank)?;
        let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
        let patches = b.words(&[7, 7, 5, 6, 3, 4, 7, 7])?;
        // A triangle's three edge factors and its inside one, as halves: 1, 1, 2, 1, 1.
        let factors = |each: &[u16]| -> Vec<u8> {
            let halves = each.iter().flat_map(|&half| [half; 4]);
            halves.flat_map(u16::to_le_bytes).collect()
        };
        let stepped = b.buffer(&factors(&[0x3c00, 0x3c00, 0x4000, 0x3c00, 0x3c00]))?;
        // Each command draws at the scale it names, though its pipeline scales none (Metal takes
        // no pipeline that does here). A factor of 0, below 0 or NaN draws no patch.
        let scales = b.floats(&[1.0, 2.0, 0.5, 0.0, -1.0, f32::NAN])?;
        let one = b.words(&[2, 0, 0, 0])?;
        let ones = b.buffer(&factors(&[0x3c00; 2]))?;
        let marks = b.zeroed(4 * MARKS)?;
        let used = [
            (patches, false),
            (stepped, false),
            (one, false),
            (ones, false),
        ];
        let mut steps = reached(&used, STAGE_VERTEX);
        steps.extend([
            RenderStep::Pipeline(drawn),
            RenderStep::vertex_buffer(marks, 0),
            executing(commands, 0, COMMANDS.into()),
        ]);
        b.render(&[
            encoding(
                encode,
                &[table, patches, stepped, scales, one, ones, marks],
                COMMANDS,
            ),
            RenderWork::Pass(RenderPass::sized([1, 1]).drawing(steps)),
        ])?;
        let held = b.read(marks, 4 * MARKS)?;
        b.shows("marks", held, Element::U32, 25);
        Ok(())
    });
}

/// One command of each primitive type that takes its indices: points, lines, a line strip and
/// triangles over one target, a triangle strip over another. A vertex lies at the centre of a pixel.
fn primitives(b: &mut Bench<'_>) {
    const FIXTURE: &str = "icb_vertex_encode_indexed";
    const SIZE: [u32; 2] = [8, 8];
    const TYPES: u32 = 5;
    b.row("each-type", |b| {
        let encoder = StageFunction::named("ive_encode");
        let encoder = RenderPipelineSpec::converting(encoder, VertexLayout::new(&[], &[]));
        let encoder = b.pipeline(FIXTURE, &encoder)?;
        let color = PixelFormat::RGBA8Unorm;
        let colors = [Some(ColorState::new(color))];
        let spec =
            RenderPipelineSpec::new("ive_vertex", "ive_fragment", &colors).for_indirect_commands();
        let drawn = b.pipeline(FIXTURE, &spec)?;
        let descriptor = IcbDescriptor {
            command_types: IndirectCommandType::DRAW_INDEXED,
            inherit_pipeline_state: true,
            inherit_buffers: true,
            ..IcbDescriptor::new()
        };
        let blank = vec![EncodedCommand::Render(Vec::new()); TYPES as usize];
        let commands = b.commands(&descriptor, &blank)?;
        let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
        let indices: [[u16; 6]; TYPES as usize] = [
            [0, 1, 2, 3, 5, 7],
            [8, 11, 12, 15, 16, 20],
            [24, 25, 26, 27, 28, 30],
            [32, 35, 56, 36, 39, 60],
            [0, 3, 24, 27, 48, 51],
        ];
        let indices: Vec<u8> = (indices.concat().iter())
            .flat_map(|index| index.to_le_bytes())
            .collect();
        let indices = b.buffer(&indices)?;
        let mut work = vec![encoded_by_a_draw(
            encoder,
            commands,
            &[table, indices],
            (1, TYPES),
        )];
        let mut targets = Vec::new();
        for (first, count) in [(0, 4), (4, 1)] {
            let target = b.target(&TargetSpec::plain(color, SIZE))?;
            let mut steps = vec![RenderStep::Pipeline(drawn)];
            steps.extend(reached(&[(indices, false)], STAGE_VERTEX | STAGE_FRAGMENT));
            steps.push(executing(commands, first, count));
            let clear = PassColor::cleared(target, [0.0; 4]);
            work.push(RenderWork::Pass(
                RenderPass::clearing(vec![clear]).drawing(steps),
            ));
            targets.push(target);
        }
        b.render(&work)?;
        b.shows_texels("four-types", targets[0], SIZE, Element::U8, 4)?;
        b.shows_texels("triangle-strip", targets[1], SIZE, Element::U8, 4)
    });
}

// ---- Mesh draws ----------------------------------------------------------------------------------

fn meshes(b: &mut Bench<'_>) {
    const ENCODERS: &str = "icb_mesh_encode";
    const WRITERS: &str = "icb_mesh_template";
    const GROUPS: IndirectCommandType = IndirectCommandType::DRAW_MESH_THREADGROUPS;
    const THREADS: IndirectCommandType = IndirectCommandType::DRAW_MESH_THREADS;
    /// The marks of a grid of up to seven threadgroups, four words each.
    const MARKS: usize = 4 * 4 * 7;
    let marking = MeshPipelineSpec::writing(StageFunction::named("icb_mesh_marks"));
    b.row("an-encoder's-draw", |b| {
        let pipeline = b.mesh_pipeline_of(WRITERS, &marking)?;
        let marks = b.zeroed(MARKS)?;
        b.render(&[RenderWork::Pass(RenderPass::sized([8, 8]).drawing(vec![
            RenderStep::Pipeline(pipeline),
            RenderStep::MeshBuffer {
                buffer: marks,
                offset: 0,
                index: 0,
            },
            RenderStep::DrawMeshThreadgroups {
                groups: [2, 1, 1],
                mesh: [4, 1, 1],
            },
        ]))])?;
        let held = b.read(marks, MARKS)?;
        b.shows("marks", held, Element::U32, 4);
        Ok(())
    });
    let marking = marking.for_indirect_commands();
    // The mesh buffer is the executing encoder's but for the draw of threads, whose command sets it.
    for (name, entry, types, count, own) in [
        ("threadgroups", "icb_enc_groups", GROUPS, 1, false),
        ("threads", "icb_enc_threads", THREADS, 1, true),
        (
            "one-reset",
            "icb_enc_reset",
            GROUPS.union(THREADS),
            2,
            false,
        ),
    ] {
        b.row(name, |b| {
            let encode = b.kernel(ENCODERS, entry)?;
            let pipeline = b.mesh_pipeline_of(WRITERS, &marking)?;
            let descriptor = IcbDescriptor {
                command_types: types,
                inherit_pipeline_state: true,
                inherit_buffers: !own,
                max_mesh_buffer_bind_count: u32::from(own),
                ..IcbDescriptor::new()
            };
            let blank = vec![EncodedCommand::Render(Vec::new()); count];
            let commands = b.commands(&descriptor, &blank)?;
            let table = b.arguments(&[ArgumentSlot::Commands(commands)])?;
            let marks = b.zeroed(MARKS)?;
            let mut steps = vec![RenderStep::Pipeline(pipeline)];
            match own {
                true => steps.extend(reached(&[(marks, true)], STAGE_MESH)),
                false => steps.push(RenderStep::MeshBuffer {
                    buffer: marks,
                    offset: 0,
                    index: 0,
                }),
            }
            steps.push(executing(commands, 0, count as u64));
            b.render(&[
                encoding(encode, &[table, marks], 1),
                RenderWork::Pass(RenderPass::sized([8, 8]).drawing(steps)),
            ])?;
            let held = b.read(marks, MARKS)?;
            b.shows("marks", held, Element::U32, 4);
            Ok(())
        });
    }
    b.row("an-object-function-behind-a-barrier", |b| {
        let encode = b.kernel(ENCODERS, "icb_enc_stages")?;
        let writer = StageFunction::named("mesh_barrier_writer");
        let writer = MeshPipelineSpec::writing(writer).for_indirect_commands();
        let writer = b.mesh_pipeline_of("mesh_barrier", &writer)?;
        let reader = MeshPipelineSpec::writing(StageFunction::named("icb_mesh_triangle"))
            .launched_by(StageFunction::named("icb_object_reader"))
            .for_indirect_commands();
        let reader = b.mesh_pipeline_of(WRITERS, &reader)?;
        let descriptor = IcbDescriptor {
            command_types: GROUPS.union(THREADS),
            max_object_buffer_bind_count: 1,
            max_mesh_buffer_bind_count: 1,
            ..IcbDescriptor::new()
        };
        let blank = vec![EncodedCommand::Render(Vec::new()); 2];
        let commands = b.commands(&descriptor, &blank)?;
        let table = b.arguments(&[
            ArgumentSlot::Commands(commands),
            ArgumentSlot::RenderPipeline(writer),
            ArgumentSlot::RenderPipeline(reader),
        ])?;
        let control = b.zeroed(32)?;
        let mut steps = reached(&[(control, true)], STAGE_OBJECT | STAGE_MESH);
        steps.push(executing(commands, 0, 2));
        b.render(&[
            encoding(encode, &[table, control], 1),
            RenderWork::Pass(RenderPass::sized([8, 8]).drawing(steps)),
        ])?;
        let held = b.read(control, 32)?;
        b.shows("words", held, Element::U32, 4);
        Ok(())
    });
}

// ---- Beside an answer ----------------------------------------------------------------------------

/// What each kernel writes beside a command buffer it declares or sets, which nothing runs.
fn beside(b: &mut Bench<'_>) {
    const THREADS: u32 = 4;
    /// The answer of `kernel` over the argument buffer of `commands` and `scale`, and `between`.
    fn answers(
        b: &mut Bench<'_>,
        kernel: Handle,
        (commands, scale): (Handle, u64),
        between: Option<Handle>,
    ) -> Result<(), Abort> {
        let table = b.arguments(&[ArgumentSlot::Commands(commands), ArgumentSlot::Plain(scale)])?;
        let out = b.zeroed(4 * THREADS as usize)?;
        let mut buffers = vec![table];
        buffers.extend(between);
        buffers.push(out);
        b.render(&[encoding(kernel, &buffers, THREADS)])?;
        let held = b.read(out, 4 * THREADS as usize)?;
        b.shows("words", held, Element::U32, THREADS);
        Ok(())
    }
    b.row("a-command-buffer-left-alone", |b| {
        const ENTRY: &str = "kernel_icb_declared_handle_is_inert";
        let kernel = b.kernel("./kernel_icb_declared_handle_is_inert", ENTRY)?;
        let commands = b.commands(&OWN, &unset(1))?;
        answers(b, kernel, (commands, 9), None)
    });
    b.row("dispatches", |b| {
        const ENTRY: &str = "kernel_icb_encode_compute_commands";
        let kernel = b.kernel("./kernel_icb_encode_compute_commands", ENTRY)?;
        let descriptor = IcbDescriptor {
            command_types: IndirectCommandType::CONCURRENT_DISPATCH,
            inherit_pipeline_state: true,
            max_kernel_buffer_bind_count: 1,
            max_kernel_threadgroup_memory_bind_count: 1,
            ..IcbDescriptor::new()
        };
        let commands = b.commands(&descriptor, &unset(THREADS as usize))?;
        let data = b.words(&[1, 2, 3, 4])?;
        answers(b, kernel, (commands, 0), Some(data))
    });
    b.row("draws", |b| {
        const ENTRY: &str = "kernel_icb_encode_render_commands";
        let kernel = b.kernel("./kernel_icb_encode_render_commands", ENTRY)?;
        let descriptor = IcbDescriptor {
            command_types: IndirectCommandType::DRAW,
            inherit_pipeline_state: true,
            max_vertex_buffer_bind_count: 1,
            max_fragment_buffer_bind_count: 2,
            ..IcbDescriptor::new()
        };
        let blank = vec![EncodedCommand::Render(Vec::new()); THREADS as usize];
        let commands = b.commands(&descriptor, &blank)?;
        let vertices = b.zeroed(16 * 3 * THREADS as usize)?;
        answers(b, kernel, (commands, 0), Some(vertices))
    });
}
