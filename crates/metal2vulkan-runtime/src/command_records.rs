//! The commands of an indirect command buffer read back: what the CPU, a function or a blit left in
//! them, once the GPU is done with them.
//!
//! [`BlitCommandEncoder::copy_indirect_commands_to_buffer`](crate::BlitCommandEncoder::copy_indirect_commands_to_buffer)
//! copies the records of a range of commands into a buffer of the program's, and answers a
//! [`CommandRecords`], which reads those bytes once the command buffer completed. The records hold a
//! command's draws, their primitive type and the addresses and strides of its buffers, or its
//! dispatch, the addresses of its buffers and its stage-in region, and the word of its pipeline
//! state. What they do not hold is the CPU's (`crate::command_states`): a command's barrier, and of
//! a dispatch its strides, its threadgroup memory lengths and its imageblock's size; and what
//! functions encode of a dispatch that no record holds is known of the buffer's commands together
//! (`crate::command_functions`). The [`CommandRecords`] keeps all of it as it was when the copy was
//! encoded.

use std::collections::HashMap;

use metal2vulkan::metal::{IndexType, PrimitiveType};
use metal2vulkan::pipeline::{IndirectDispatchLayout, IndirectDrawLayout, NONUNIFORM};

use crate::command_functions::Encoded;
use crate::command_states::{Run, Runs};
use crate::encoder::BUFFER_SLOTS;
use crate::error::{Error, Refusal};
use crate::indirect::{CommandDraw, CommandDraws, Records};
use crate::pipeline::{address_word, ComputePipelineState};
use crate::render::RenderPipelineState;
use crate::texture::Region;

/// No Metal counterpart: the copy of a range of an indirect command buffer's commands that
/// [`BlitCommandEncoder::copy_indirect_commands_to_buffer`](crate::BlitCommandEncoder::copy_indirect_commands_to_buffer)
/// recorded, whose bytes it reads: [`commands`](Self::commands) those of draws,
/// [`dispatches`](Self::dispatches) those of dispatches.
pub struct CommandRecords {
    layout: Records,
    draws: CommandDraws,
    /// The threadgroup memory indices of a dispatch.
    threadgroup_slots: u32,
    /// The address a nil buffer's is written as.
    nil: u64,
    /// The commands copied.
    range: std::ops::Range<u32>,
    /// What the CPU set of them that their records do not hold, in runs.
    runs: Runs,
    /// The states a kernel may have given them, where one may have.
    named: Vec<ComputePipelineState>,
    /// The states the draws may have, by the word each one's record names it by, where which it has
    /// the record alone says.
    drawn: Option<HashMap<u32, RenderPipelineState>>,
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
    /// `setRenderPipelineState:`, the state object the call was given, the CPU's or a function's;
    /// `None` where no call set one, for a command that inherits the encoder's, and for one whose
    /// [`render_pipeline_state_id`](Self::render_pipeline_state_id) no state had that lived when
    /// the copy was encoded and whose ID the program had asked for.
    pub render_pipeline_state: Option<RenderPipelineState>,
    /// The `gpuResourceID` of that state, by which the command's record names it where a function
    /// or a copy may have written the record, whoever set it; 0 where no call set one, and for a
    /// command that inherits the encoder's. Another number beside no
    /// [`render_pipeline_state`](Self::render_pipeline_state) is that of a state that is gone: a
    /// function gave the command an ID the program kept past its state, or one of an earlier
    /// process. The record keeps such a number until the command is given another state or reset.
    pub render_pipeline_state_id: u64,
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

/// One command of an indirect command buffer of dispatches, as [`CommandRecords::dispatches`] reads
/// it. No Metal counterpart: Metal's program cannot read a command. Each field is what the calls on
/// `MTLIndirectComputeCommand` that encoded the command stated, in the form the calls of
/// [`IndirectComputeCommand`](crate::IndirectComputeCommand) take, so a command encoded from it
/// alone runs as this one does. Every field but the dispatch is answered whether or not the command
/// has one.
///
/// What an execution takes of a command from outside its record's bytes is here: its state,
/// strides, lengths, imageblock size and barrier, and of its dispatch the threadgroup's size,
/// whether the grid ends in a partial threadgroup ([`RecordedDispatch`]'s kind), and whether it has
/// more threadgroups than the device dispatches. So a program that puts a record's bytes back
/// itself still encodes the dispatch with its own grid.
///
/// Of a command a function encoded (`compute_command`), over one the CPU had encoded too, its
/// dispatch, its buffers, its stage-in region and the state it was last given are the command's
/// own, and its strides and imageblock size, which no function sets, the CPU's. Its threadgroup memory lengths and its barrier no record holds:
/// which command a function gave one only the GPU knew, so every command of a buffer a function
/// wrote has the largest length a function or the CPU gave the index, and a barrier where a
/// function that wrote the buffer sets one, as an execution runs them.
#[non_exhaustive]
#[derive(Clone)]
pub struct DispatchRecord {
    /// Its dispatch; `None` where no call encoded one since the command was made or reset.
    pub dispatch: Option<RecordedDispatch>,
    /// `setKernelBuffer:offset:atIndex:` by index, as many as the buffer's
    /// `maxKernelBufferBindCount`: the device address bound, the offset added; `None` where nothing
    /// is.
    pub kernel_buffers: Vec<Option<u64>>,
    /// The strides those buffers were bound with, by index, their low 32 bits, 0 where a bind
    /// stated none: a nil buffer's too.
    pub kernel_strides: Vec<u32>,
    /// `setComputePipelineState:`, the state object the call was given, the CPU's or a kernel's;
    /// `None` where no call set one, for a command that inherits the encoder's, and for one whose
    /// [`compute_pipeline_state_id`](Self::compute_pipeline_state_id) no state had that lived when
    /// the copy was encoded and whose ID the program had asked for.
    pub compute_pipeline_state: Option<ComputePipelineState>,
    /// The `gpuResourceID` the command's record names its state by; 0 where no call set one. Another
    /// number beside no [`compute_pipeline_state`](Self::compute_pipeline_state) is that of a state
    /// that is gone: a kernel gave the command an ID the program kept past its state, or one of an
    /// earlier process.
    pub compute_pipeline_state_id: u64,
    /// `setThreadgroupMemoryLength:atIndex:` by index, as many as the buffer's
    /// `maxKernelThreadgroupMemoryBindCount`, 31 at most; 0 where no call set one.
    pub threadgroup_memory_lengths: Vec<u32>,
    /// `setImageblockWidth:height:`: 1 by 1 where no call set one.
    pub imageblock_size: [u32; 2],
    /// `setStageInRegion:`: a region of zeros where no call set one.
    pub stage_in_region: Region,
    /// `setBarrier`.
    pub barrier: bool,
}

/// The dispatch of a [`DispatchRecord`].
///
/// A `concurrentDispatchThreads` whose threads are whole threadgroups reads as the
/// `concurrentDispatchThreadgroups` of them: a record holds the same for both, and a kernel sees
/// the same threads. One the CPU encoded that launches nothing, of a count of 0 or of a threadgroup
/// with a side of 0 or of more than 1,024 threads, reads as threadgroups of its size, 0 along each
/// axis. One of nothing that a function encoded reads as none.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordedDispatch {
    /// `concurrentDispatchThreadgroups:threadsPerThreadgroup:`.
    Threadgroups {
        /// `threadgroupsPerGrid`.
        threadgroups_per_grid: [u32; 3],
        /// `threadsPerThreadgroup`.
        threads_per_threadgroup: [u32; 3],
    },
    /// `concurrentDispatchThreads:threadsPerThreadgroup:` of a grid whose last threadgroup along
    /// some axis is partial.
    Threads {
        /// `threadsPerGrid`.
        threads_per_grid: [u32; 3],
        /// `threadsPerThreadgroup`.
        threads_per_threadgroup: [u32; 3],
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

/// The three words from `at` of `record`.
fn axes(record: &[u8], at: u32) -> [u32; 3] {
    std::array::from_fn(|axis| word(record, at + 4 * axis as u32))
}

impl CommandRecords {
    /// Those of commands `range` of a buffer of `layout` and `draws`, whose nil slot is `nil`, with
    /// `threadgroup_slots` threadgroup memory slots, and `runs` of what the records do not hold, to
    /// which a kernel may have given one of the states `named`, or, where which state a draw has
    /// its record alone names, a function one of `drawn`, by its word.
    pub(crate) fn new(
        (layout, draws, nil): (Records, CommandDraws, u64),
        threadgroup_slots: u32,
        (range, runs): (std::ops::Range<u32>, Runs),
        (named, drawn): (
            Vec<ComputePipelineState>,
            Option<HashMap<u32, RenderPipelineState>>,
        ),
    ) -> CommandRecords {
        CommandRecords {
            layout,
            draws,
            threadgroup_slots,
            nil,
            range,
            runs,
            named,
            drawn,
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

    /// The draws copied, in order, read from `bytes`, the [`length`](Self::length) bytes the
    /// copy wrote, which the program reads of its buffer once the command buffer completed.
    ///
    /// Err: [`Refusal::CommandKind`] for commands that dispatch or draw meshes; [`Refusal::CommandRange`] for
    /// another number of bytes.
    pub fn commands(&self, bytes: &[u8]) -> Result<Vec<CommandRecord>, Error> {
        match self.layout {
            Records::Draws(layout) => self.each(bytes, |n, record, run| {
                self.command(layout, (bytes, n, record), run)
            }),
            Records::Dispatches(_) | Records::Meshes(_) => {
                Err(Error::Refused(Refusal::CommandKind))
            }
        }
    }

    /// No Metal counterpart: the dispatches copied, in order, read from `bytes` as
    /// [`commands`](Self::commands) reads draws. A buffer whose every command is given what its
    /// [`DispatchRecord`] holds runs alike, and has the same records where the CPU encoded these: a
    /// function may cover a grid by other tiles.
    ///
    /// Err: [`Refusal::CommandKind`] for commands that draw; [`Refusal::CommandRange`] for another
    /// number of bytes.
    pub fn dispatches(&self, bytes: &[u8]) -> Result<Vec<DispatchRecord>, Error> {
        match self.layout {
            Records::Dispatches(layout) => {
                self.each(bytes, |_, record, run| self.dispatch(layout, record, run))
            }
            Records::Draws(_) | Records::Meshes(_) => Err(Error::Refused(Refusal::CommandKind)),
        }
    }

    /// What `read` answers of each command copied to `bytes`, in order: it is given the command's
    /// place among them, its record and its run, with whether it is the run's first; no run for one
    /// that lies in none.
    ///
    /// Err: [`Refusal::CommandRange`] for another number of bytes than the copy wrote.
    fn each<T>(
        &self,
        bytes: &[u8],
        read: impl Fn(u32, &[u8], Option<(&Run, bool)>) -> T,
    ) -> Result<Vec<T>, Error> {
        if bytes.len() as u64 != self.length() {
            return Err(Error::Refused(Refusal::CommandRange));
        }
        let stride = self.layout.stride() as usize;
        let mut runs = self.runs.iter().peekable();
        Ok((self.range.clone().zip(0u32..))
            .map(|(command, n)| {
                while runs.next_if(|run| run.commands.end <= command).is_some() {}
                // A command of no state of its own lies in no run, or inside one of the others'.
                let run = (runs.peek().copied()).filter(|run| run.commands.contains(&command));
                let run = run.map(|run| (run, run.commands.start == command));
                read(n, &bytes[n as usize * stride..][..stride], run)
            })
            .collect())
    }

    /// The address the slot word at `at` of `record` binds; none for a nil buffer's.
    fn bound(&self, record: &[u8], at: u32) -> Option<u64> {
        let bound = long(record, at);
        (bound != address_word(self.nil)).then(|| bound.wrapping_sub(address_word(0)))
    }

    /// The dispatch whose record, of `layout`, is `record`, of `run` and whether it is its first.
    fn dispatch(
        &self,
        layout: IndirectDispatchLayout,
        record: &[u8],
        run: Option<(&Run, bool)>,
    ) -> DispatchRecord {
        let slots = 0..layout.slots();
        let dispatches = run.and_then(|(run, _)| run.dispatches());
        let own = dispatches.map(|dispatches| &dispatches.dispatched);
        let encoded = dispatches.and_then(|dispatches| dispatches.encoded.as_deref());
        let mut lengths = vec![0; self.threadgroup_slots.min(BUFFER_SLOTS) as usize];
        let given = own.map(|own| match encoded {
            Some(encoded) => encoded.lengths(&own.lengths),
            None => own.lengths.clone(),
        });
        for (index, length) in given.into_iter().flatten() {
            if let Some(held) = lengths.get_mut(index as usize) {
                *held = length;
            }
        }
        let region = layout.stage_in_region();
        DispatchRecord {
            dispatch: recorded(layout, record).or_else(|| {
                Some(RecordedDispatch::Threadgroups {
                    threadgroups_per_grid: [0; 3],
                    threads_per_threadgroup: own.and_then(|own| own.size)?,
                })
            }),
            kernel_buffers: (slots.clone())
                .map(|slot| self.bound(record, layout.slot(slot)))
                .collect(),
            kernel_strides: slots
                .map(|slot| dispatches.and_then(|own| own.strides.get(slot as usize).copied()))
                .map(Option::unwrap_or_default)
                .collect(),
            compute_pipeline_state: dispatches.and_then(|dispatches| match encoded {
                Some(encoded) => {
                    let of = (&dispatches.dispatched, &dispatches.strides[..]);
                    encoded.state_at(word(record, layout.state(false)), of, &self.named)
                }
                None => dispatches.dispatched.state.clone(),
            }),
            compute_pipeline_state_id: word(record, layout.state(false)).into(),
            threadgroup_memory_lengths: lengths,
            imageblock_size: own.map_or([1, 1], |own| own.imageblock),
            stage_in_region: Region {
                origin: axes(record, region),
                size: axes(record, region + 12),
            },
            barrier: run.is_some_and(|(run, first)| run.barrier && first)
                || encoded.is_some_and(Encoded::barrier),
        }
    }

    /// The draw `record`, of `layout`, the `n`th of those copied to `bytes`, of `run` and whether
    /// it is its first.
    fn command(
        &self,
        layout: IndirectDrawLayout,
        (bytes, n, record): (&[u8], u32, &[u8]),
        run: Option<(&Run, bool)>,
    ) -> CommandRecord {
        // The copy holds what a buffer of as many commands does past its header.
        let place = |at: u64| (at - layout.command(0)) as usize;
        let buffers = |slots: u32, at: fn(IndirectDrawLayout, u32) -> u32| {
            (0..slots)
                .map(|slot| self.bound(record, at(layout, slot)))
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
        let (state, id) = match &self.drawn {
            Some(drawn) => {
                let at = place(layout.state(self.count(), n));
                let id = word(&bytes[at..], 0);
                (drawn.get(&id).cloned(), id.into())
            }
            None => {
                let state = run.and_then(|(run, _)| run.state.clone());
                let id = state.as_ref().map(RenderPipelineState::gpu_resource_id);
                (state, id.unwrap_or_default())
            }
        };
        CommandRecord {
            draw: self.draw(layout, record, primitive_type),
            vertex_buffers: buffers(layout.vertex_slots(), IndirectDrawLayout::vertex_slot),
            vertex_strides,
            fragment_buffers: buffers(layout.fragment_slots(), IndirectDrawLayout::fragment_slot),
            render_pipeline_state: state,
            render_pipeline_state_id: id,
            barrier: run.is_some_and(|(run, first)| run.barrier && first),
        }
    }

    /// The draw of `record`, of `layout`, of `primitive_type` where it is no patch draw.
    fn draw(
        &self,
        layout: IndirectDrawLayout,
        record: &[u8],
        primitive_type: PrimitiveType,
    ) -> Option<RecordedDraw> {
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

/// The dispatch `record`, of `layout`, holds: in its threadgroups' form, which every dispatch has
/// beside its tiles'.
fn recorded(layout: IndirectDispatchLayout, record: &[u8]) -> Option<RecordedDispatch> {
    let threadgroups_per_grid = axes(record, layout.counts(false));
    if threadgroups_per_grid.contains(&0) {
        return None;
    }
    let region = layout.region(false);
    let nominal = word(record, region + 12);
    let threads_per_threadgroup = [0, 10, 20].map(|shift| (nominal >> shift & 0x3ff) + 1);
    Some(match word(record, region + 28) & NONUNIFORM {
        0 => RecordedDispatch::Threadgroups {
            threadgroups_per_grid,
            threads_per_threadgroup,
        },
        _ => RecordedDispatch::Threads {
            threads_per_grid: axes(record, region + 16),
            threads_per_threadgroup,
        },
    })
}
