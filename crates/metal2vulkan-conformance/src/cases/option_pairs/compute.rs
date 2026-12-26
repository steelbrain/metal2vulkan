//! The dispatches of `option-pairs-compute.tsv`.
//!
//! A row's dispatch has a thread for each of 8x8 places. Each takes a word that something before the
//! dispatch wrote and writes what the word hashes to, which something behind the dispatch reads.

use super::render::{
    filled_by_kernel, plain_pass, read_by_kernel, shows_copied, shows_host, stands_after, CLEAR,
    WHOLE,
};
use super::{
    bytes_of, target, uint_at, upload, words_of, Class, Flow, Row, Table, Target, Wanted, Words,
    HEAP, SIDE, SIZE,
};
use crate::case::{Abort, ArgumentSlot, Handle};
use crate::compute_pass::{ComputeStep, Dispatching, PassResource, USAGE_READ, USAGE_WRITE};
use crate::degradation::Degradation;
use crate::function_facts::ConstantValue;
use crate::heap_query::HeapSpec;
use crate::indirect_commands::{ComputeCommandStep, EncodedCommand, IcbDescriptor};
use crate::pipeline_facts::ComputeStateSpec;
use crate::render::{
    BlitStep, ColorState, Dispatch, PassColor, ReadAt, RenderPass, RenderPipelineSpec, RenderStep,
    RenderWork, StepResource, TargetSpec, VertexAttribute, VertexBufferLayout, VertexLayout,
};
use crate::scene::{draw, Bench, Scene};
use crate::texture_query::Storage;
use crate::transcript::Element;
use metal2vulkan::metal::{
    IndexType, IndirectCommandType, PixelFormat, PrimitiveType, RenderStages, VertexFormat,
};
use std::sync::LazyLock;

pub(super) static TABLE: LazyLock<Table> =
    LazyLock::new(|| Table::read(include_str!("../../../option-pairs-compute.tsv")));

/// What the readers that draw points announce.
const POINTS: [Degradation; 1] = [Degradation::DevicePointSize];

/// A case for each reader of what a row writes.
pub(super) fn all() -> Vec<Scene> {
    vec![
        Scene::new("option-pairs-compute-copy", read_by::<0>),
        Scene::new("option-pairs-compute-host", read_by::<1>),
        Scene::new("option-pairs-compute-kernel", read_by::<2>),
        Scene::new("option-pairs-compute-fragment", read_by::<3>),
        Scene::new("option-pairs-compute-vertices", read_by::<4>).announcing(&POINTS),
        Scene::new("option-pairs-compute-indices", read_by::<5>).announcing(&POINTS),
        Scene::new("option-pairs-compute-arguments", read_by::<6>).announcing(&POINTS),
    ]
}

fn read_by<const AT: usize>(b: &mut Bench<'_>) {
    for row in TABLE.rows_of("after", AT) {
        b.row(&row.name(), |b| dispatched(b, &row));
    }
}

const FIXTURE: &str = "forms/option_pairs_compute";
const PLACES: u32 = SIDE * SIDE;
/// The words of each buffer: one a place, and one that every thread adds to.
const WORDS: u32 = PLACES + 1;
const LENGTH: u64 = WORDS as u64 * 4;
/// The words the patterns take: of what the dispatch reads, what it writes over, what another
/// dispatch of its encoder writes there first, and what is read by nothing the row shows.
const GIVEN: u32 = 211;
const OLD: u32 = 31;
const FIRST: u32 = 47;
const STALE: u32 = 5;
/// The byte a fill writes.
const FILL: u8 = 0x5b;
/// `MTLBarrierScopeBuffers | MTLBarrierScopeTextures`.
const EVERYTHING: u64 = 3;

/// What the row's dispatch writes.
enum Output {
    Words(Words),
    Texels(Box<Target>),
}

/// The words `work_fill` writes for `word`, and a last one of 0.
fn hashed(word: u32) -> Vec<u32> {
    let at = |place: u32| super::pair_bits([place % SIDE, place / SIDE], 0, word);
    (0..PLACES).map(at).chain([0]).collect()
}

/// The copy of `words` into `buffer`.
fn written(b: &mut Bench<'_>, words: &[u32], buffer: Handle) -> Result<BlitStep, Abort> {
    Ok(BlitStep::Bytes {
        from: b.words(words)?,
        from_offset: 0,
        into: buffer,
        into_offset: 0,
        length: words.len() as u64 * 4,
    })
}

/// The steps of `dispatch`, one group of its whole grid.
fn steps_of(dispatch: Dispatch) -> Vec<ComputeStep> {
    let mut steps = vec![ComputeStep::Pipeline(dispatch.pipeline)];
    for (index, (buffer, offset)) in (0..).zip(dispatch.buffers) {
        steps.push(ComputeStep::Buffer {
            buffer,
            offset,
            index,
        });
    }
    for (index, texture) in (0..).zip(dispatch.textures) {
        steps.push(ComputeStep::Texture { texture, index });
    }
    steps.push(ComputeStep::DispatchThreads {
        grid: dispatch.grid,
        threads: dispatch.threads,
    });
    steps
}

/// `steps` without a call that binds what its place holds already, which Metal's validation counts as
/// a fault of the program.
fn bound_once(steps: Vec<ComputeStep>) -> Vec<ComputeStep> {
    let mut held: Vec<ComputeStep> = Vec::new();
    let place = |step: &ComputeStep| match step {
        ComputeStep::Pipeline(_) => Some((0, 0)),
        ComputeStep::Buffer { index, .. } => Some((1, *index)),
        ComputeStep::Texture { index, .. } => Some((2, *index)),
        _ => None,
    };
    (steps.into_iter())
        .filter(|step| {
            let Some(at) = place(step) else { return true };
            if held.contains(step) {
                return false;
            }
            held.retain(|other| place(other) != Some(at));
            held.push(step.clone());
            true
        })
        .collect()
}

/// The dispatch of `entry` over `buffers`, a thread a place.
fn over(
    b: &mut Bench<'_>,
    entry: &str,
    small: bool,
    buffers: Vec<(Handle, u64)>,
) -> Result<Dispatch, Abort> {
    let constants = [ConstantValue::bool_at(6, small)];
    let grid = match entry {
        "work_copy" => [PLACES, 1, 1],
        _ => [SIDE, SIDE, 1],
    };
    Ok(Dispatch {
        pipeline: b.kernel_with(FIXTURE, entry, &constants)?,
        buffers,
        textures: Vec::new(),
        grid,
        threads: grid,
    })
}

/// Whether the row's words are the arguments of a draw, which are small.
fn small(row: &Row<'_>) -> bool {
    row.is("after", "arguments")
}

/// The barrier between two dispatches of the row's encoder, where they may overlap.
fn barrier(row: &Row<'_>) -> Option<ComputeStep> {
    (row.is("encoder", "concurrent") || row.is("fence", "fenced"))
        .then_some(ComputeStep::BarrierScope { scope: EVERYTHING })
}

/// The steps that encode the row's own dispatch.
fn own_steps(
    b: &mut Bench<'_>,
    row: &Row<'_>,
    given: Option<PassResource>,
    into: &Output,
) -> Result<Vec<ComputeStep>, Abort> {
    let number = |value: &str, of: [&str; 4]| {
        let at = of.iter().position(|name| *name == value);
        at.expect("the value is one of them") as u32
    };
    let slots = row.is("reach", "slot");
    let local = row.is("local", "threadgroup");
    let plane = match into {
        Output::Words(_) => None,
        Output::Texels(target) => target.plane(0),
    };
    let writes = row.of("writes");
    let constants = [
        uint_at(
            0,
            number(row.of("reads"), ["bytes", "buffer", "texture", "sampled"]),
        ),
        uint_at(
            1,
            number(writes, ["word", "atomic", "texture", "readwrite"]),
        ),
        uint_at(
            2,
            number(row.of("reach"), ["slot", "arguments", "chained", ""]),
        ),
        ConstantValue::bool_at(3, local),
        ConstantValue::bool_at(4, plane.is_some()),
        uint_at(5, plane.unwrap_or(0)),
        ConstantValue::bool_at(6, small(row)),
    ];
    let whole = Class::named(row.of("format")).whole();
    let entry = if whole { "work_uint" } else { "work_float" };
    let commands = row.is("grid", "commands");
    let mut spec = ComputeStateSpec::new(entry).specialized(&constants);
    if commands {
        spec = spec.for_indirect_commands();
    }
    let pipeline = b.kernel_described(FIXTURE, &spec)?;

    let output = match into {
        Output::Words(words) => PassResource::Buffer(words.buffer),
        Output::Texels(target) => PassResource::Texture(target.read[0]),
    };
    let mut steps = Vec::new();
    // What a table holds is reached by its address or its ID: the encoder says what it is.
    let mut table = None;
    if !slots {
        let mut held = [ArgumentSlot::Plain(0); 7];
        match given {
            Some(PassResource::Buffer(buffer)) => {
                held[1] = ArgumentSlot::Address { buffer, offset: 0 };
            }
            Some(PassResource::Texture(texture)) => held[2] = ArgumentSlot::Texture(texture),
            _ => {}
        }
        match output {
            PassResource::Buffer(buffer) => {
                held[0] = ArgumentSlot::Address { buffer, offset: 0 };
            }
            PassResource::Texture(texture) => {
                let place = 3 + 2 * usize::from(writes == "readwrite");
                held[place + usize::from(plane.is_some())] = ArgumentSlot::Texture(texture);
            }
            PassResource::Commands(_) => unreachable!("a row writes words or texels"),
        }
        let mut read = Vec::new();
        let inner = b.arguments(&held)?;
        table = Some(inner);
        if row.is("reach", "chained") {
            read.push(PassResource::Buffer(inner));
            table = Some(b.arguments(&[ArgumentSlot::Address {
                buffer: inner,
                offset: 0,
            }])?);
        }
        read.extend(given);
        if commands {
            read.extend(table.map(PassResource::Buffer));
        }
        if !read.is_empty() {
            steps.push(ComputeStep::UseResources {
                usage: USAGE_READ,
                resources: read,
            });
        }
        steps.push(ComputeStep::UseResources {
            usage: USAGE_READ | USAGE_WRITE,
            resources: vec![output],
        });
    }
    let (groups, threads) = ([2, 2, 1], [4, 4, 1]);
    if commands {
        let descriptor = IcbDescriptor {
            command_types: IndirectCommandType::CONCURRENT_DISPATCH,
            max_kernel_buffer_bind_count: 4,
            max_kernel_threadgroup_memory_bind_count: 1,
            ..IcbDescriptor::new()
        };
        let mut command = vec![
            ComputeCommandStep::Pipeline(pipeline),
            ComputeCommandStep::KernelBuffer {
                buffer: table.expect("a command reaches its resources through a table"),
                offset: 0,
                index: 3,
            },
        ];
        if local {
            command.push(ComputeCommandStep::ThreadgroupMemoryLength {
                length: 256,
                index: 0,
            });
        }
        command.push(ComputeCommandStep::DispatchThreadgroups { groups, threads });
        steps.push(ComputeStep::ExecuteCommands {
            commands: b.commands(&descriptor, &[EncodedCommand::Compute(command)])?,
            first: 0,
            count: 1,
        });
        return Ok(steps);
    }
    steps.push(ComputeStep::Pipeline(pipeline));
    if row.is("reads", "bytes") {
        steps.push(ComputeStep::Bytes {
            bytes: bytes_of(&[GIVEN]),
            index: 0,
        });
    }
    let mut bind = |resource: Option<PassResource>, at: u32| match resource {
        Some(PassResource::Buffer(buffer)) => steps.push(ComputeStep::Buffer {
            buffer,
            offset: 0,
            index: 1 + at,
        }),
        Some(PassResource::Texture(texture)) => {
            steps.push(ComputeStep::Texture { texture, index: at });
        }
        _ => {}
    };
    if slots {
        bind(given, 0);
        bind(Some(output), 1);
    }
    bind(table.map(PassResource::Buffer), 2);
    if local {
        steps.push(ComputeStep::ThreadgroupMemory {
            length: 256,
            index: 0,
        });
    }
    steps.push(match row.of("grid") {
        "groups" => ComputeStep::DispatchThreadgroups { groups, threads },
        "uneven" => ComputeStep::DispatchThreads {
            grid: [SIDE, SIDE, 1],
            threads: [5, 3, 1],
        },
        _ => ComputeStep::DispatchThreadgroupsIndirect {
            buffer: b.words(&[0, 2, 2, 1])?,
            offset: 4,
            threads,
        },
    });
    Ok(steps)
}

/// The pass that draws `count` steps of `entries` over a target whose texels are words, and the
/// target.
fn shown_by_draw(
    b: &mut Bench<'_>,
    (vertex, fragment): (&str, &str),
    layout: Option<VertexLayout<'_>>,
    steps: Vec<RenderStep>,
) -> Result<(RenderPass, Handle), Abort> {
    let colors = [Some(ColorState::new(PixelFormat::RGBA8Unorm))];
    let mut spec = RenderPipelineSpec::new(vertex, fragment, &colors);
    spec.vertex_layout = layout;
    let mut all = vec![RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?)];
    all.extend(steps);
    let answer = b.target(&TargetSpec::plain(PixelFormat::RGBA8Unorm, SIZE))?;
    let color = PassColor::cleared(answer, CLEAR);
    Ok((RenderPass::clearing(vec![color]).drawing(all), answer))
}

pub(super) fn dispatched(b: &mut Bench<'_>, row: &Row<'_>) -> Result<(), Abort> {
    let fenced = row.is("fence", "fenced");
    let small = small(row);
    let words = Class::named("uint32");

    // What the dispatch reads and writes, and what lies there before anything of the row runs.
    let mut stale = Vec::new();
    let mut given_words = None;
    let mut given_texels = None;
    match row.of("reads") {
        "bytes" => {}
        "buffer" => {
            let made = words_of(b, row.of("given"), LENGTH, fenced)?;
            stale.push(written(b, &hashed(STALE), made.buffer)?);
            given_words = Some(made);
        }
        _ => {
            let made = target(
                b,
                Wanted {
                    class: Class::named("uint32"),
                    memory: row.of("given"),
                    place: "base",
                    view: "own",
                    samples: 1,
                    levels: 1,
                    rendered: true,
                    written: row.is("before", "kernel"),
                    fenced,
                    sibling: false,
                },
            )?;
            stale.push(upload(b, &words, STALE, (made.texture, made.parts[0]))?);
            given_texels = Some(made);
        }
    }
    let into = match row.of("writes") {
        "word" | "atomic" => {
            let made = words_of(b, row.of("memory"), LENGTH, fenced)?;
            if let Some(alias) = made.alias {
                stale.push(written(b, &hashed(STALE), alias)?);
            }
            let old = if small {
                vec![0; WORDS as usize]
            } else {
                hashed(OLD)
            };
            stale.push(written(b, &old, made.buffer)?);
            Output::Words(made)
        }
        _ => {
            let made = target(
                b,
                Wanted {
                    class: Class::named(row.of("format")),
                    memory: row.of("memory"),
                    place: row.of("place"),
                    view: row.of("view"),
                    samples: 1,
                    levels: 1,
                    rendered: true,
                    written: true,
                    fenced,
                    sibling: false,
                },
            )?;
            if let Some(alias) = made.alias {
                stale.push(upload(b, &words, STALE, (alias, ReadAt::BASE))?);
            }
            stale.push(upload(b, &made.class, OLD, (made.texture, made.parts[0]))?);
            Output::Texels(Box::new(made))
        }
    };
    let spare = [b.words(&hashed(STALE))?, b.zeroed(LENGTH as usize)?];
    // An encoder each: where a heap's resources lie over each other, the order is what counts. This
    // ends before the row's own work begins, so that a word the row reads out of turn is a word
    // written here and no other.
    let mut before = Flow::new(b, fenced)?;
    for step in stale {
        before.blit(vec![step]);
    }
    before.run(b)?;

    let mut flow = Flow::new(b, fenced)?;
    let dispatching = match row.is("encoder", "serial") {
        true => Dispatching::Serial,
        false => Dispatching::Concurrent,
    };
    // What writes the words the dispatch reads.
    let same = row.is("since", "same");
    let mut steps = Vec::new();
    match (row.of("before"), given_words, &given_texels) {
        (_, None, None) => {}
        ("host", Some(words), _) => flow.put(RenderWork::ModifyBuffer {
            buffer: words.buffer,
            offset: 0,
            bytes: bytes_of(&hashed(GIVEN)),
        }),
        ("host", _, Some(target)) => flow.put(RenderWork::ReplaceSlice {
            texture: target.texture,
            at: target.parts[0],
            size: SIZE,
            row_pitch: SIDE * 4,
            bytes: words.pattern(0, GIVEN, SIDE * 4),
        }),
        ("copy", Some(words), _) => {
            let step = written(b, &hashed(GIVEN), words.buffer)?;
            flow.blit(vec![step]);
        }
        ("copy", _, Some(target)) => {
            let step = upload(b, &words, GIVEN, (target.texture, target.parts[0]))?;
            flow.blit(vec![step]);
        }
        ("fill", Some(words), _) => flow.blit(vec![BlitStep::Fill {
            buffer: words.buffer,
            offset: 0,
            length: LENGTH,
            value: FILL,
        }]),
        ("kernel", held, texels) => {
            let dispatch = match (held, texels) {
                (Some(words), _) => {
                    let word = b.words(&[GIVEN])?;
                    over(b, "work_fill", false, vec![(words.buffer, 0), (word, 0)])?
                }
                (_, Some(target)) => filled_by_kernel(b, target, 0, GIVEN)?,
                _ => unreachable!("the row reads one of them"),
            };
            if same {
                steps.extend(steps_of(dispatch));
                steps.extend(barrier(row));
            } else {
                flow.dispatch(dispatch);
            }
        }
        (_, Some(words), _) => {
            let word = b.words(&[GIVEN])?;
            let bound = vec![
                RenderStep::fragment_buffer(words.buffer, 0),
                RenderStep::fragment_buffer(word, 1),
                RenderStep::triangle(),
            ];
            let colors = [Some(ColorState::new(PixelFormat::RGBA8Unorm))];
            let spec = RenderPipelineSpec::new("work_whole", "work_stored", &colors);
            let mut drawn = vec![RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?)];
            drawn.extend(bound);
            let beside = b.target(&TargetSpec::plain(PixelFormat::RGBA8Unorm, SIZE))?;
            let color = PassColor::cleared(beside, CLEAR);
            flow.pass(RenderPass::clearing(vec![color]).drawing(drawn));
        }
        (_, None, Some(target)) => {
            let color = PassColor::cleared(target.attached, CLEAR);
            let pass = plain_pass(b, &words, 1, color, (WHOLE, GIVEN))?;
            flow.pass(pass);
        }
    }
    if !same {
        flow.relation(row.of("since"));
    }

    // The row's own encoder.
    if row.is("beside", "conflicting") {
        let first = match &into {
            Output::Words(words) => {
                let word = b.words(&[if small { 2 } else { FIRST }])?;
                over(b, "work_fill", small, vec![(words.buffer, 0), (word, 0)])?
            }
            Output::Texels(target) => filled_by_kernel(b, target, 0, FIRST)?,
        };
        steps.extend(steps_of(first));
        steps.extend(barrier(row));
    }
    let given = match (given_words, &given_texels) {
        (Some(words), _) => Some(PassResource::Buffer(words.buffer)),
        (_, Some(target)) => Some(PassResource::Texture(target.read[0])),
        _ => None,
    };
    steps.extend(own_steps(b, row, given, &into)?);
    match row.of("beside") {
        "apart" => {
            let copy = over(b, "work_copy", false, vec![(spare[0], 0), (spare[1], 0)])?;
            steps.extend(steps_of(copy));
        }
        "heapnamed" => {
            let held = match &into {
                Output::Words(words) => words.heap,
                Output::Texels(target) => target.heap,
            };
            let heap = match held {
                Some(heap) => heap,
                None => b.heap(&HeapSpec::placement(HEAP, Storage::Private))?,
            };
            steps.push(ComputeStep::UseHeap { heap });
        }
        "commandsrun" => {
            let constants = [ConstantValue::bool_at(6, false)];
            let spec = ComputeStateSpec::new("work_copy").specialized(&constants);
            let pipeline = b.kernel_described(FIXTURE, &spec.for_indirect_commands())?;
            let descriptor = IcbDescriptor {
                command_types: IndirectCommandType::CONCURRENT_DISPATCH_THREADS,
                max_kernel_buffer_bind_count: 2,
                ..IcbDescriptor::new()
            };
            let bound = |buffer, index| ComputeCommandStep::KernelBuffer {
                buffer,
                offset: 0,
                index,
            };
            let command = EncodedCommand::Compute(vec![
                ComputeCommandStep::Pipeline(pipeline),
                bound(spare[0], 0),
                bound(spare[1], 1),
                ComputeCommandStep::DispatchThreads {
                    threads: [PLACES, 1, 1],
                    per_group: [PLACES, 1, 1],
                },
            ]);
            steps.push(ComputeStep::UseResources {
                usage: USAGE_READ | USAGE_WRITE,
                resources: spare.map(PassResource::Buffer).to_vec(),
            });
            steps.push(ComputeStep::ExecuteCommands {
                commands: b.commands(&descriptor, &[command])?,
                first: 0,
                count: 1,
            });
        }
        _ => {}
    }
    let mut answer = None;
    let mut shown = Vec::new();
    if row.is("until", "same") {
        let read = b.zeroed(LENGTH as usize)?;
        let dispatch = match &into {
            Output::Words(words) => {
                over(b, "work_copy", false, vec![(words.buffer, 0), (read, 0)])?
            }
            Output::Texels(target) => read_by_kernel(b, target, 0, read)?,
        };
        steps.extend(barrier(row));
        steps.extend(steps_of(dispatch));
        answer = Some(read);
    }
    flow.compute(dispatching, bound_once(steps));

    // What reads it.
    if !row.is("until", "same") {
        flow.relation(row.of("until"));
        match &into {
            Output::Texels(target) => {
                let after = match row.of("after") {
                    "fragment" => "sampled",
                    after => after,
                };
                shown = stands_after(b, after, &mut flow, target, SIZE)?;
            }
            Output::Words(words) => answer = Some(words_read(b, row, &mut flow, *words)?),
        }
    }
    flow.run(b)?;
    if let Some(answer) = answer {
        // The host reads the words where they lie; everything else left the answer in a buffer.
        let bytes = b.read(answer, LENGTH as usize)?;
        b.shows("read", bytes[..256].to_vec(), Element::U32, SIDE);
    }
    match &into {
        Output::Texels(target) if row.is("after", "host") => shows_host(b, target, SIZE)?,
        Output::Texels(_) => {}
        // Every word, the one all threads add to among them.
        Output::Words(words) => {
            let kept = b.zeroed(LENGTH as usize)?;
            b.render(&[RenderWork::CopyBuffer {
                from: words.buffer,
                from_offset: 0,
                into: kept,
                into_offset: 0,
                length: LENGTH,
            }])?;
            let bytes = b.read(kept, LENGTH as usize)?;
            b.shows("words", bytes, Element::U32, WORDS);
        }
    }
    shows_copied(b, &Class::named("uint32"), shown, SIZE)?;
    if row.is("beside", "apart") || row.is("beside", "commandsrun") {
        let bytes = b.read(spare[1], 256)?;
        b.shows("beside", bytes, Element::U32, SIDE);
    }
    Ok(())
}

/// What reads the words behind the dispatch, by the row's `after`: the buffer that holds the answer.
fn words_read(
    b: &mut Bench<'_>,
    row: &Row<'_>,
    flow: &mut Flow,
    words: Words,
) -> Result<Handle, Abort> {
    let buffer = words.buffer;
    let into = match row.of("after") {
        "host" => {
            if words.managed {
                let resource = StepResource::Buffer(buffer);
                flow.blit(vec![BlitStep::Synchronize(resource)]);
            }
            return Ok(buffer);
        }
        _ => b.zeroed(LENGTH as usize)?,
    };
    let vertices = RenderStep::vertex_buffer(buffer, 0);
    let places = [VertexAttribute::new(0, VertexFormat::UInt, 0, 0)];
    let layouts = [VertexBufferLayout::per_vertex(0, 4)];
    let (entries, layout, steps) = match row.of("after") {
        "copy" => {
            flow.blit(vec![BlitStep::Bytes {
                from: buffer,
                from_offset: 0,
                into,
                into_offset: 0,
                length: LENGTH,
            }]);
            return Ok(into);
        }
        "kernel" => {
            let copy = over(b, "work_copy", false, vec![(buffer, 0), (into, 0)])?;
            flow.dispatch(copy);
            return Ok(into);
        }
        "fragment" => (
            ("work_whole", "work_words"),
            None,
            vec![
                RenderStep::fragment_buffer(buffer, 0),
                RenderStep::triangle(),
            ],
        ),
        "vertices" => (
            ("work_vertices", "work_shown"),
            Some(VertexLayout::new(&places, &layouts)),
            vec![vertices, draw(PrimitiveType::Point, PLACES)],
        ),
        "indices" => (
            ("work_indices", "work_shown"),
            None,
            vec![RenderStep::DrawIndexedPlain {
                primitive: PrimitiveType::Point,
                count: PLACES,
                index_type: IndexType::UInt32,
                indices: buffer,
                offset: 0,
            }],
        ),
        _ => (
            ("work_indices", "work_shown"),
            None,
            vec![RenderStep::DrawIndirect {
                primitive: PrimitiveType::Point,
                arguments: buffer,
                offset: 16,
            }],
        ),
    };
    let (pass, answer) = shown_by_draw(b, entries, layout, steps)?;
    let reads = match row.of("after") {
        "fragment" => RenderStages::FRAGMENT,
        _ => RenderStages::VERTEX,
    };
    flow.pass_waiting(pass, reads);
    flow.blit(vec![BlitStep::Out {
        from: answer,
        from_place: crate::render::TexelPlace::first(ReadAt::BASE),
        size: SIZE,
        into: crate::render::BufferRows {
            buffer: into,
            offset: 0,
            row_pitch: SIDE * 4,
        },
        plane: crate::render::Plane::Whole,
    }]);
    Ok(into)
}
