//! The commands of an indirect command buffer read back: what the CPU, a function or a blit left in
//! them, once the GPU is done with them.
//!
//! [`BlitCommandEncoder::copy_indirect_commands_to_buffer`](crate::BlitCommandEncoder::copy_indirect_commands_to_buffer)
//! copies the records of a range of commands into a buffer of the program's, and answers a
//! [`CommandRecords`], which reads those bytes once the command buffer completed. The records hold a
//! command's draws, their primitive type and the addresses and strides of its buffers; what they do
//! not hold, its pipeline state and its barrier, are the CPU's (`crate::command_states`), and the
//! [`CommandRecords`] keeps them as they were when the copy was encoded.

use metal2vulkan::metal::{IndexType, PrimitiveType};
use metal2vulkan::pipeline::IndirectDrawLayout;

use crate::command_states::{Run, Runs};
use crate::error::{Error, Refusal};
use crate::indirect::{CommandDraw, CommandDraws};
use crate::pipeline::address_word;
use crate::render::RenderPipelineState;

/// No Metal counterpart: the copy of a range of an indirect command buffer's commands that
/// [`BlitCommandEncoder::copy_indirect_commands_to_buffer`](crate::BlitCommandEncoder::copy_indirect_commands_to_buffer)
/// recorded, whose bytes it reads ([`commands`](Self::commands)).
pub struct CommandRecords {
    layout: IndirectDrawLayout,
    draws: CommandDraws,
    /// The address a nil buffer's is written as.
    nil: u64,
    /// The commands copied.
    range: std::ops::Range<u32>,
    /// What the CPU set of them that their records do not hold, in runs.
    runs: Runs,
}

/// One command of an indirect command buffer, as [`CommandRecords::commands`] reads it: what its
/// encoding's calls on `MTLIndirectRenderCommand` stated.
#[non_exhaustive]
#[derive(Clone)]
pub struct CommandRecord {
    /// Its draw; `None` for a command reset, never encoded, or of no vertices, indices or patches,
    /// which draws nothing.
    pub draw: Option<RecordedDraw>,
    /// `setVertexBuffer:offset:atIndex:` by index, as many as the buffer's
    /// `maxVertexBufferBindCount`: the device address bound, the offset added; `None` where nothing
    /// is.
    pub vertex_buffers: Vec<Option<u64>>,
    /// The strides those buffers were bound with, by index, their low 32 bits, 0 where a bind
    /// stated none.
    pub vertex_strides: Vec<u32>,
    /// `setFragmentBuffer:offset:atIndex:`, as `vertex_buffers`.
    pub fragment_buffers: Vec<Option<u64>>,
    /// `setRenderPipelineState:`; `None` where no call set one, and for a command that inherits the
    /// encoder's.
    pub render_pipeline_state: Option<RenderPipelineState>,
    /// `setBarrier`.
    pub barrier: bool,
}

/// The draw of a [`CommandRecord`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordedDraw {
    /// `drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:`.
    Primitives {
        /// `primitiveType`.
        primitive_type: PrimitiveType,
        /// `vertexStart`.
        vertex_start: u32,
        /// `vertexCount`.
        vertex_count: u32,
        /// `instanceCount`.
        instance_count: u32,
        /// `baseInstance`.
        base_instance: u32,
    },
    /// `drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:baseVertex:baseInstance:`.
    IndexedPrimitives {
        /// `primitiveType`.
        primitive_type: PrimitiveType,
        /// `indexCount`.
        index_count: u32,
        /// `indexType`.
        index_type: IndexType,
        /// The device address of the first index: `indexBuffer`'s, `indexBufferOffset` added.
        /// `None` for a nil buffer.
        indices: Option<u64>,
        /// `instanceCount`.
        instance_count: u32,
        /// `baseVertex`.
        base_vertex: i32,
        /// `baseInstance`.
        base_instance: u32,
    },
    /// `drawPatches:...` or `drawIndexedPatches:...`. A record holds neither the control points per
    /// patch nor the factors' instance stride. The factor scale a function encoded is not reported;
    /// a draw whose scale draws no patch holds no instances. Of a buffer that holds both kinds of
    /// patch draw it does not hold which this is either: `control_point_indices` is then what an
    /// indexed patch draw last wrote there.
    Patches {
        /// `patchStart`.
        patch_start: u32,
        /// `patchCount`.
        patch_count: u32,
        /// `instanceCount`.
        instance_count: u32,
        /// `baseInstance`.
        base_instance: u32,
        /// The device address of `tessellationFactorBuffer`, its offset added. `None` for a nil
        /// buffer.
        factors: Option<u64>,
        /// The device address of `patchIndexBuffer`, its offset added, where the draw had one.
        patch_indices: Option<u64>,
        /// The device address of `controlPointIndexBuffer`, its offset added; `None` for a nil
        /// buffer, and of an indirect command buffer that holds no indexed patch draws.
        control_point_indices: Option<u64>,
    },
}

/// The 32-bit word at `at` of `record`.
fn word(record: &[u8], at: u32) -> u32 {
    let at = at as usize;
    u32::from_le_bytes(std::array::from_fn(|i| record[at + i]))
}

/// The 64-bit word at `at` of `record`.
fn long(record: &[u8], at: u32) -> u64 {
    u64::from(word(record, at)) | u64::from(word(record, at + 4)) << 32
}

impl CommandRecords {
    /// Those of commands `range`, whose records have `layout` and hold `draws`, nil buffers at
    /// `nil`, and `runs` of what the records do not hold.
    pub(crate) fn new(
        (layout, draws, nil): (IndirectDrawLayout, CommandDraws, u64),
        range: std::ops::Range<u32>,
        runs: Runs,
    ) -> CommandRecords {
        CommandRecords {
            layout,
            draws,
            nil,
            range,
            runs,
        }
    }

    /// The bytes the copy wrote, from the offset it was given: a command's records, one after
    /// another, then the words of each one's strips.
    pub fn length(&self) -> u64 {
        self.layout.bytes(self.count()) - self.layout.command(0)
    }

    /// The commands copied.
    fn count(&self) -> u32 {
        self.range.end - self.range.start
    }

    /// The commands copied, in order, read from `bytes`, the [`length`](Self::length) bytes the
    /// copy wrote, which the program reads of its buffer once the command buffer completed.
    ///
    /// Err: [`Refusal::CommandRange`] for another number of bytes.
    pub fn commands(&self, bytes: &[u8]) -> Result<Vec<CommandRecord>, Error> {
        if bytes.len() as u64 != self.length() {
            return Err(Error::Refused(Refusal::CommandRange));
        }
        let mut runs = self.runs.iter().peekable();
        Ok((self.range.clone().enumerate())
            .map(|(n, command)| {
                while runs.next_if(|run| run.commands.end <= command).is_some() {}
                self.command(bytes, (n as u32, command), runs.peek().copied())
            })
            .collect())
    }

    /// Command `command`, the `n`th of those copied to `bytes`, `run` the first of the runs that
    /// does not end before it.
    fn command(&self, bytes: &[u8], (n, command): (u32, u32), run: Option<&Run>) -> CommandRecord {
        // A command of no state of its own lies in no run, or inside one of the others'.
        let run = run.filter(|run| run.commands.contains(&command));
        let layout = self.layout;
        // The copy holds what a buffer of as many commands does past its header.
        let place = |at: u64| (at - layout.command(0)) as usize;
        let record = &bytes[place(layout.command(n))..place(layout.command(n + 1))];
        let nil = address_word(self.nil);
        let buffers = |slots: u32, at: fn(IndirectDrawLayout, u32) -> u32| {
            (0..slots)
                .map(|slot| long(record, at(layout, slot)))
                .map(|bound| (bound != nil).then(|| bound.wrapping_sub(address_word(0))))
                .collect()
        };
        let strides = layout.holds_strides();
        let vertex_strides = (0..layout.vertex_slots())
            .map(|slot| match strides {
                true => word(record, layout.vertex_stride(slot)),
                false => 0,
            })
            .collect();
        // A record that draws names one: triangles are those of a patch draw's, which names none.
        let primitive_type = (PrimitiveType::ALL.iter().copied())
            .find(|&of| word(&bytes[place(layout.draws(self.count(), n, of))..], 0) != 0)
            .unwrap_or(PrimitiveType::Triangle);
        CommandRecord {
            draw: self.draw(record, primitive_type),
            vertex_buffers: buffers(layout.vertex_slots(), IndirectDrawLayout::vertex_slot),
            vertex_strides,
            fragment_buffers: buffers(layout.fragment_slots(), IndirectDrawLayout::fragment_slot),
            render_pipeline_state: run.and_then(|run| run.state.clone()),
            barrier: run.is_some_and(|run| run.barrier && run.commands.start == command),
        }
    }

    /// The draw of `record`, of `primitive_type` where it is no patch draw.
    fn draw(&self, record: &[u8], primitive_type: PrimitiveType) -> Option<RecordedDraw> {
        let layout = self.layout;
        let plain = layout.plain_draw();
        let vertex_count = word(record, plain);
        if vertex_count != 0 {
            return Some(RecordedDraw::Primitives {
                primitive_type,
                vertex_start: word(record, plain + 8),
                vertex_count,
                instance_count: word(record, plain + 4),
                base_instance: word(record, plain + 12),
            });
        }
        let draw = layout.draw();
        let count = word(record, draw);
        if count == 0 {
            return None;
        }
        let address = |at| Some(long(record, at)).filter(|&address| address != self.nil);
        // The index token of an indexed draw states its indices' bytes and type, where a patch draw
        // holds its patch indices' address: 0, or one no draw of so few patches has.
        let token = layout.index();
        let (bytes, ty) = (word(record, token + 8), word(record, token + 12));
        let index = match ty {
            IndirectDrawLayout::INDEX_UINT16 => Some((IndexType::UInt16, 2)),
            IndirectDrawLayout::INDEX_UINT32 => Some((IndexType::UInt32, 4)),
            _ => None,
        };
        let index = index.filter(|&(_, size)| {
            self.draws.holds(CommandDraw::Indexed) && bytes == count.wrapping_mul(size)
        });
        if let Some((index_type, _)) = index {
            return Some(RecordedDraw::IndexedPrimitives {
                primitive_type,
                index_count: count,
                index_type,
                indices: address(token),
                instance_count: word(record, draw + 4),
                base_vertex: word(record, draw + 12) as i32,
                base_instance: word(record, draw + 16),
            });
        }
        let indexed = self.draws.holds(CommandDraw::IndexedPatches);
        Some(RecordedDraw::Patches {
            patch_start: word(record, draw + 8),
            patch_count: count,
            instance_count: word(record, draw + 4),
            base_instance: word(record, draw + 12),
            factors: address(layout.factors()),
            patch_indices: Some(long(record, layout.patch_indices())).filter(|&at| at != 0),
            control_point_indices: (indexed.then(|| address(layout.control_point_indices())))
                .flatten(),
        })
    }
}
