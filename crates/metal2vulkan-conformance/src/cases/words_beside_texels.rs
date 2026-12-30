//! What a kernel leaves in a buffer that it writes through its address, while the encoder declares
//! a texture over the same buffer read and written too (`useResource:usage:`), as a program that
//! declares whatever an argument buffer holds does.
//!
//! - `words-beside-a-texture-over-them`: the kernel writes no texel. It reads texels through an
//!   `access::read_write` texture, and writes the words of other rows; or it reaches no texture. A
//!   dispatch, and an indirect command buffer's command.
//!
//! The words are what a copy behind the kernel in its command buffer finds, whole rows and the bytes
//! between two. No two threads reach one element where one of them writes it, no copy runs beside a
//! kernel, and every resource is tracked, so Metal's documentation leaves nothing here open: a
//! texture over a buffer has the buffer's bytes (`newTextureWithDescriptor:offset:bytesPerRow:`).
//!
//! # Why this family is safe
//!
//! A kernel is at most 4,096 threads without a loop, and every index lies inside the buffer by the
//! fixture's constants.

use crate::case::{Abort, ArgumentSlot, Handle};
use crate::compute_pass::{ComputeStep, Dispatching, PassResource, USAGE_READ, USAGE_WRITE};
use crate::indirect_commands::{ComputeCommandStep, EncodedCommand, IcbDescriptor};
use crate::render::{OverBuffer, RenderWork, TargetSpec};
use crate::scene::{Bench, Scene};
use crate::transcript::Element;
use metal2vulkan::metal::{IndirectCommandType, PixelFormat};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        // Row: Argument buffers tier 2, from Apple6
        // Row: Indirect command buffers (compute), from Apple3
        Scene::new("words-beside-a-texture-over-them", |b| {
            for (kernel, entry) in [
                ("reads-the-texture", "wbt_reads"),
                ("no-texture", "wbt_words"),
            ] {
                for (by, commands) in [("a-dispatch", false), ("a-command", true)] {
                    rows(b, &format!("{kernel}/{by}"), entry, commands);
                }
            }
        }),
    ]
}

const FIXTURE: &str = "shader_programs/words_beside_texels";
const SIDE: u32 = 64;
/// The fixture's `PITCH`.
const PITCH: u32 = 84;
const WORDS: u32 = PITCH * SIDE;

/// The threads of a kernel: one for each element it may write.
const GRID: [u32; 3] = [SIDE, SIDE / 2, 1];

/// A row over a shared buffer and one over a managed one.
fn rows(b: &mut Bench<'_>, row: &str, entry: &str, commands: bool) {
    for (storage, managed) in [("shared", false), ("managed", true)] {
        b.row(&format!("{row}/{storage}"), |b| {
            let before: Vec<u32> = (0..WORDS).map(|at| 3 * at + 1).collect();
            let words = match managed {
                true => {
                    let bytes: Vec<u8> = before.iter().flat_map(|w| w.to_le_bytes()).collect();
                    b.managed(&bytes)?
                }
                false => b.words(&before)?,
            };
            let over = OverBuffer::new(words, 0, 4 * u64::from(PITCH), 4 * u64::from(SIDE));
            let spec = TargetSpec::read(PixelFormat::R32Uint, [SIDE; 2]).written();
            let image = b.target(&spec.over_buffer(over))?;
            let held = b.arguments(&[
                ArgumentSlot::Texture(image),
                ArgumentSlot::Address {
                    buffer: words,
                    offset: 0,
                },
            ])?;
            let mut steps = vec![ComputeStep::UseResources {
                usage: USAGE_READ | USAGE_WRITE,
                resources: vec![PassResource::Texture(image), PassResource::Buffer(words)],
            }];
            steps.extend(match commands {
                true => executed(b, entry, held)?,
                false => vec![
                    ComputeStep::Pipeline(b.kernel(FIXTURE, entry)?),
                    ComputeStep::Buffer {
                        buffer: held,
                        offset: 0,
                        index: 0,
                    },
                    ComputeStep::DispatchThreads {
                        grid: GRID,
                        threads: [8, 8, 1],
                    },
                ],
            });
            let length = 4 * WORDS as usize;
            let found = b.zeroed(length)?;
            b.render(&[
                RenderWork::Compute {
                    dispatching: Dispatching::Serial,
                    steps,
                },
                RenderWork::CopyBuffer {
                    from: words,
                    from_offset: 0,
                    into: found,
                    into_offset: 0,
                    length: length as u64,
                },
            ])?;
            let found = b.read(found, length)?;
            b.shows("words", found, Element::U32, PITCH);
            Ok(())
        });
    }
}

/// The steps that execute one command of `entry`, which binds `held` itself.
fn executed(b: &mut Bench<'_>, entry: &str, held: Handle) -> Result<Vec<ComputeStep>, Abort> {
    let [across, down, _] = GRID;
    let command = EncodedCommand::Compute(vec![
        ComputeCommandStep::Pipeline(b.kernel_for_commands(FIXTURE, entry)?),
        ComputeCommandStep::KernelBuffer {
            buffer: held,
            offset: 0,
            index: 0,
        },
        ComputeCommandStep::DispatchThreadgroups {
            groups: [across / 8, down / 8, 1],
            threads: [8, 8, 1],
        },
    ]);
    let descriptor = IcbDescriptor {
        command_types: IndirectCommandType::CONCURRENT_DISPATCH,
        max_kernel_buffer_bind_count: 1,
        ..IcbDescriptor::new()
    };
    Ok(vec![
        ComputeStep::UseResources {
            usage: USAGE_READ,
            resources: vec![PassResource::Buffer(held)],
        },
        ComputeStep::ExecuteCommands {
            commands: b.commands(&descriptor, &[command])?,
            first: 0,
            count: 1,
        },
    ])
}
