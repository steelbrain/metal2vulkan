//! `textures-written-by-handle-in-commands`: what a kernel an indirect command buffer's command
//! dispatches stores into a texture it reaches through an argument buffer: one of each format of
//! `storage-alias-writes`, and the second level of one.
//!
//! A row executes two commands. In `both-dispatch` each writes a texture of its own; in
//! `beside-an-empty-one` the second holds nothing, as a program leaves a command it did not encode,
//! and Metal runs nothing for it. The runtime records an execution of such a range later than one
//! whose every command dispatches, so the two rows ask the same question of its two paths: the
//! channel order, the field a channel lands in, the X field and the level written, whatever else the
//! range holds.
//!
//! The formats' kernel is the owned fixture's `hsw_held`, one thread a texel, which writes buffer 0's
//! `float4` at its texel of the texture that buffer 2 names. The values are `storage-alias-writes`'
//! first row, each a code's own, so no device rounds one. The level's is `hl_halved`, whose thread
//! writes the sum of the four texels above its own.
//!
//! One pass a row and no sampling, and no loop but the four reads of `hl_halved`: nothing here can
//! fault a GPU.

use super::storage_alias_writes::{texels, FORMATS, WIDTH};
use crate::case::{Abort, ArgumentSlot, Handle};
use crate::compute_pass::{ComputeStep, PassResource, USAGE_READ, USAGE_WRITE};
use crate::indirect_commands::{ComputeCommandStep, EncodedCommand, IcbDescriptor};
use crate::render::ReadAt;
use crate::scene::{Bench, Scene};
use crate::texture::{TextureRequest, Upload};
use crate::transcript::Element;
use metal2vulkan::metal::{IndirectCommandType, PixelFormat, TextureUsage};

/// The case's name.
pub const NAME: &str = "textures-written-by-handle-in-commands";

/// The rows' two executions, by how many of the two commands dispatch.
const EXECUTIONS: [(&str, usize); 2] = [("both-dispatch", 2), ("beside-an-empty-one", 1)];

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        // Row: Indirect command buffers (compute), from Apple3
        // Row: Argument buffers tier 2, from Apple6
        Scene::new(NAME, rows),
    ]
}

fn rows(b: &mut Bench<'_>) {
    for (row, dispatching) in EXECUTIONS {
        for (format, bytes) in FORMATS {
            b.row(&format!("{}/{row}", format.name()), |b| {
                first_level(b, (format, bytes), dispatching)
            });
        }
        b.row(&format!("second-level/{row}"), |b| {
            second_level(b, dispatching)
        });
    }
}

/// A texture for each command, of `format`, a texel of which takes `bytes`.
fn first_level(
    b: &mut Bench<'_>,
    (format, bytes): (PixelFormat, u32),
    dispatching: usize,
) -> Result<(), Abort> {
    let mut values: Vec<f32> = texels(format).into_iter().flatten().collect();
    values.truncate(4 * WIDTH as usize);
    let values = b.floats(&values)?;
    let width = b.words(&[WIDTH])?;
    let request = TextureRequest::read_2d(format.as_raw(), WIDTH, 1)
        .used(TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE);
    let textures = [b.texture(&request)?, b.texture(&request)?];
    let writes = Writes {
        kernel: b.kernel_for_commands("hsw_storage_writes", "hsw_held")?,
        buffers: [
            vec![
                values,
                width,
                b.arguments(&[ArgumentSlot::Texture(textures[0])])?,
            ],
            vec![
                values,
                width,
                b.arguments(&[ArgumentSlot::Texture(textures[1])])?,
            ],
        ],
        textures,
        threads: [16, 1, 1],
        groups: [WIDTH / 16, 1, 1],
    };
    writes.executed(b, dispatching)?;
    for (name, texture) in writes.written(dispatching) {
        b.shows_host_texels(name, texture, [WIDTH, 1], Element::U8, bytes)?;
    }
    Ok(())
}

/// A texture for each command of two levels, whose second its kernel makes of the first.
fn second_level(b: &mut Bench<'_>, dispatching: usize) -> Result<(), Abort> {
    const SIDE: u32 = 8;
    let format = PixelFormat::R32Uint;
    let bytes: Vec<u8> = (0..SIDE * SIDE)
        .flat_map(|i| (i * i + 3).to_le_bytes())
        .collect();
    let uploads = [0, 1].map(|level: u32| {
        let side = SIDE >> level;
        Upload {
            level,
            slice: 0,
            origin: [0; 3],
            size: [side, side, 1],
            bytes: &bytes[..(4 * side * side) as usize],
            row_pitch: 4 * side,
            rows: side,
            image_pitch: 0,
        }
    });
    let request = TextureRequest::read_2d(format.as_raw(), SIDE, SIDE)
        .levels(2)
        .used(TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE)
        .loaded(&uploads);
    let textures = [b.texture(&request)?, b.texture(&request)?];
    let level = b.words(&[1])?;
    let writes = Writes {
        kernel: b.kernel_for_commands("shader_programs/handle_levels", "hl_halved")?,
        buffers: [
            vec![
                b.arguments(&[ArgumentSlot::Texture(textures[0]); 2])?,
                level,
            ],
            vec![
                b.arguments(&[ArgumentSlot::Texture(textures[1]); 2])?,
                level,
            ],
        ],
        textures,
        threads: [SIDE / 2, SIDE / 2, 1],
        groups: [1; 3],
    };
    writes.executed(b, dispatching)?;
    for (name, texture) in writes.written(dispatching) {
        for (level, name) in [name.to_owned(), format!("{name}/made")].iter().enumerate() {
            let at = ReadAt {
                level: level as u32,
                ..ReadAt::BASE
            };
            let side = SIDE >> level;
            b.shows_host_slice(name, (texture, at), [side, side], Element::U32, 1)?;
        }
    }
    Ok(())
}

/// What two commands run: a kernel, the buffers each binds from index 0, the last or the first of
/// which names the texture it writes.
struct Writes {
    kernel: Handle,
    buffers: [Vec<Handle>; 2],
    textures: [Handle; 2],
    groups: [u32; 3],
    threads: [u32; 3],
}

impl Writes {
    /// Both commands executed, of which the first `dispatching` dispatch.
    fn executed(&self, b: &mut Bench<'_>, dispatching: usize) -> Result<(), Abort> {
        let command = |buffers: &Vec<Handle>| {
            let mut steps = vec![ComputeCommandStep::Pipeline(self.kernel)];
            for (index, &buffer) in (0..).zip(buffers) {
                steps.push(ComputeCommandStep::KernelBuffer {
                    buffer,
                    offset: 0,
                    index,
                });
            }
            steps.push(ComputeCommandStep::DispatchThreadgroups {
                groups: self.groups,
                threads: self.threads,
            });
            steps
        };
        let mut commands: Vec<EncodedCommand> = (self.buffers.iter().take(dispatching))
            .map(|buffers| EncodedCommand::Compute(command(buffers)))
            .collect();
        commands.resize(2, EncodedCommand::Compute(Vec::new()));
        let descriptor = IcbDescriptor {
            command_types: IndirectCommandType::CONCURRENT_DISPATCH,
            max_kernel_buffer_bind_count: self.buffers[0].len() as u32,
            ..IcbDescriptor::new()
        };
        let commands = b.commands(&descriptor, &commands)?;
        let read = self.buffers.iter().flatten();
        b.compute(&[
            ComputeStep::UseResources {
                usage: USAGE_READ,
                resources: read.map(|&buffer| PassResource::Buffer(buffer)).collect(),
            },
            ComputeStep::UseResources {
                usage: USAGE_READ | USAGE_WRITE,
                resources: self.textures.map(PassResource::Texture).to_vec(),
            },
            ComputeStep::ExecuteCommands {
                commands,
                first: 0,
                count: 2,
            },
        ])
    }

    /// The textures the first `dispatching` commands write.
    fn written(&self, dispatching: usize) -> impl Iterator<Item = (&'static str, Handle)> {
        (["first", "second"].into_iter().zip(self.textures)).take(dispatching)
    }
}
