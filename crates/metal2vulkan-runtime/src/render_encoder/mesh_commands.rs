//! Executions of an indirect command buffer of mesh draws
//! ([`RenderCommandEncoder::execute_commands_in_buffer`]): each command a draw of its own, one
//! `vkCmdDrawMeshTasksIndirectEXT` of the counts its record holds, in the commands' order.
//!
//! The functions of a mesh state made for indirect command buffers read their command's buffers and
//! threadgroup sizes in its record (`metal2vulkan`'s `IndirectMeshLayout`), whose address each draw
//! pushes, whoever encoded it: nothing but the range below is written for an execution. What one
//! draw of the encoder's leaves to the next, a command leaves to the one after it, of its run
//! (`crate::command_states`), whose state and object threadgroup memory they share.
//!
//! What functions encoded of the commands (`crate::command_functions`) an execution asks of its
//! state too: that the device runs each threadgroup size they name, and their object threadgroup
//! memory, the longest of each index.
//!
//! Over a range the GPU reads, the range kernel (`OwnKernel::RangeDispatches`) writes each
//! command's counts ahead of the draws, none for one outside it, and the draws take those.

use super::{DrawPlace, RenderCommandEncoder, TABLES, UNCHECKED_BOUNDS};
use crate::buffer::{Buffer, BufferObject};
use crate::command_dispatch::HeldCounts;
use crate::command_functions::Encoded;
use crate::command_states::{Meshed, Run};
use crate::error::{Error, Gap, IndirectCommandsKind, Limit, Refusal};
use crate::hazard::Access;
use crate::indirect::IndirectCommandBuffer;
use crate::mesh_draw::checked;
use crate::pipeline::FieldValue;
use crate::render::{Draws, MeshThreads, FRAGMENT, MESH, OBJECT};
use crate::ring::Placed;
use ash::vk;
use metal2vulkan::pipeline::{total_count, IndirectMeshLayout, OwnKernel, Stage};
use std::ops::Range;

/// What the CPU encoded of a run's commands, and what functions may have.
type Meshes<'a> = (&'a Meshed, Option<&'a Encoded>);

/// One command of an execution, which a draw draws.
pub(super) struct MeshCommand<'a> {
    pub(super) buffer: &'a IndirectCommandBuffer,
    layout: IndirectMeshLayout,
    command: u32,
    /// Whether the state it draws with has an object function.
    object: bool,
    /// Where the range kernel wrote its counts; none where the CPU gave the range.
    held: Option<Placed>,
}

impl MeshCommand<'_> {
    /// Its record's offset among the buffer's.
    fn at(&self) -> u64 {
        self.layout.command(self.command)
    }

    /// The `VkBuffer` its draw's counts lie in, and where there.
    pub(super) fn counts(&self) -> (vk::Buffer, u64) {
        match self.held {
            Some(placed) => (placed.buffer, placed.offset),
            None => {
                let (records, base) = self.buffer.records();
                let counts = u64::from(self.layout.draw(self.object));
                (records, base + self.at() + counts)
            }
        }
    }

    /// The buffer slots it binds itself of the function of `table`, from slot 0 up.
    fn own_slots(&self, table: usize) -> u32 {
        let [object, mesh, fragment] = self.layout.slots();
        match table {
            _ if self.buffer.inherits_buffers() => 0,
            OBJECT => object,
            MESH => mesh,
            FRAGMENT => fragment,
            _ => 0,
        }
    }

    /// Patches `push` and `blocks`, filled for `draws` from what the encoder binds, for the
    /// command: its functions find its record, its grid's counts among it, and the bounds of each
    /// slot it binds itself are unchecked, as its address is the command's own.
    // Apart: the other draws that patch their push bytes pay nothing for it.
    #[inline(never)]
    pub(super) fn push(
        &self,
        (push, blocks): (&mut Vec<u8>, &mut [Vec<u8>; TABLES]),
        draws: &Draws,
    ) {
        let record = self.buffer.gpu_resource_id() + self.at();
        let grid = record + u64::from(self.layout.grid(self.object));
        let slots = self.layout.push_word(self.buffer.inherits_buffers());
        for &(place, table, value) in &draws.fields {
            let (bytes, at) = match place {
                DrawPlace::Push(offset) => (&mut *push, offset as usize),
                DrawPlace::Block(of, offset) => (&mut blocks[of], offset as usize),
            };
            match value {
                FieldValue::BufferBounds(slot) if slot < self.own_slots(table) => {
                    bytes[at..at + 8].copy_from_slice(&UNCHECKED_BOUNDS);
                }
                FieldValue::IndirectRecords => {
                    bytes[at..at + 8].copy_from_slice(&record.to_le_bytes());
                }
                FieldValue::GroupCounts => {
                    bytes[at..at + 8].copy_from_slice(&grid.to_le_bytes());
                }
                FieldValue::IndirectLayout => {
                    bytes[at..at + 4].copy_from_slice(&slots.to_le_bytes());
                }
                _ => {}
            }
        }
    }
}

impl RenderCommandEncoder {
    /// Draws commands `range` of `buffer`, of mesh draws whose records lie as `layout` says, or,
    /// where a buffer holds the range (`held`, its offset beside it), those of `range` in it.
    ///
    /// Err: as [`execute_commands_in_buffer_with_range`](Self::execute_commands_in_buffer_with_range).
    pub(super) fn execute_meshes(
        &mut self,
        (buffer, layout): (&IndirectCommandBuffer, IndirectMeshLayout),
        range: Range<u32>,
        held: Option<(&Buffer, u64)>,
    ) -> Result<(), Error> {
        let sequences = range.end - range.start;
        let runs = (buffer.states()).runs(self.building().uncommitted(), range);
        // The counts of every run first, so that the rendering ends once for all of them.
        let mut counts = Vec::new();
        if let Some((range_buffer, offset)) = held {
            let range = BufferObject::gpu_address(range_buffer).wrapping_add(offset);
            let mut dispatches = Vec::new();
            self.each_run(&runs, |encoder, _, run| {
                let (threads, _) = encoder.mesh_run(run)?;
                let at = u64::from(layout.draw(threads.object.is_some()));
                let from = |command| buffer.gpu_resource_id() + layout.command(command) + at;
                counts.push(HeldCounts::new(
                    encoder.building(),
                    (&run.commands, (None, None)),
                    (layout.stride(), from),
                    range,
                    &mut dispatches,
                )?);
                Ok(())
            })?;
            if !dispatches.is_empty() {
                // The kernel reads the range ahead of every draw.
                self.building().keep(range_buffer);
                self.building().keep_commands(buffer);
                self.buffer_owed(range_buffer, Access::Read)?;
                let pipeline = (self.core.own).pipeline(&self.core, OwnKernel::RangeDispatches)?;
                self.counts_ahead(pipeline, &dispatches)?;
            }
        }
        if !runs.is_empty() {
            self.building().keep_commands(buffer);
        }
        self.each_run(&runs, |encoder, at, run| {
            encoder.draw_mesh_run((buffer, layout), run, counts.get(at))
        })?;
        self.count_runs(buffer, &runs);
        self.count_execution(sequences);
        Ok(())
    }

    /// What the commands of `run` ask of the encoder's pipeline state, checked as a direct mesh
    /// draw's: its threadgroups, and what the CPU encoded of them.
    ///
    /// Err: [`Refusal::NoPipeline`]; [`Refusal::MeshDraw`] for a state of a vertex function;
    /// [`IndirectCommandsKind::UnflaggedState`] for one made without
    /// `supportIndirectCommandBuffers`, or of a function the consumer compiled, which reads no
    /// record; [`Refusal::ThreadgroupSize`], [`Limit::MeshThreadgroupThreads`] and
    /// [`Limit::MeshOutputLayers`] as [`draw_mesh_threadgroups`](Self::draw_mesh_threadgroups);
    /// [`Limit::ObjectThreadgroups`] for an object grid one draw of the device does not launch;
    /// [`IndirectCommandsKind::EncodedSizes`] for a threadgroup size a function found as it ran,
    /// where the device runs fewer threads than Metal, and for a length of the state's object
    /// threadgroup memory that one did.
    fn mesh_run<'r>(&self, run: &'r Run) -> Result<(MeshThreads, Meshes<'r>), Error> {
        let Some(state) = &self.base else {
            return Err(Error::Refused(Refusal::NoPipeline));
        };
        let compiled = &state.inner.compiled;
        let Some(threads) = compiled.mesh else {
            return Err(Error::Refused(Refusal::MeshDraw));
        };
        if !compiled.reads_mesh_records() {
            return Err(Error::Unsupported(Gap::IndirectCommandBuffers {
                kind: IndirectCommandsKind::UnflaggedState,
            }));
        }
        let (meshed, encoded) = (run.meshed()).ok_or(Error::Refused(Refusal::CommandKind))?;
        if let Some([object, mesh]) = meshed.sizes {
            if threads.object.is_some() {
                checked(&threads, Stage::Object, object)?;
                if let Some(groups) = meshed.beyond {
                    let (count, total) = threads.task_grid;
                    let max = total_count(count).min(u64::from(total));
                    return Err(Error::Limit(Limit::ObjectThreadgroups { groups, max }));
                }
            }
            checked(&threads, Stage::Mesh, mesh)?;
        }
        if let Some(encoded) = encoded {
            let [object, mesh] = threads.metal;
            let any = threads.object.is_none_or(|own| own >= object) && threads.mesh >= mesh;
            let (objects, meshes) = encoded.mesh_sizes(any)?;
            for &size in objects.iter().filter(|_| threads.object.is_some()) {
                checked(&threads, Stage::Object, size)?;
            }
            for size in meshes {
                checked(&threads, Stage::Mesh, size)?;
            }
            if compiled.object_memory.is_some() {
                encoded.known_lengths()?;
            }
        }
        let layers = self.pass.layers;
        if let Some(max) = threads.layers.filter(|&max| layers > max) {
            return Err(Error::Limit(Limit::MeshOutputLayers { layers, max }));
        }
        Ok((threads, (meshed, encoded)))
    }

    /// Draws the commands of `run`, of `buffer`, whose records lie as `layout` says, with the
    /// object threadgroup memory they set: as many threadgroups as their records hold, or as the
    /// range kernel wrote (`counts`).
    ///
    /// Err: as [`mesh_run`](Self::mesh_run); as [`draw`](Self::draw).
    fn draw_mesh_run(
        &mut self,
        (buffer, layout): (&IndirectCommandBuffer, IndirectMeshLayout),
        run: &Run,
        counts: Option<&HeldCounts>,
    ) -> Result<(), Error> {
        if run.barrier {
            self.memory_barrier()?;
        }
        let (threads, (meshed, encoded)) = self.mesh_run(run)?;
        let object = threads.object.is_some();
        // The commands' own lengths for them, and the encoder's again after them.
        let own = match encoded {
            Some(encoded) => encoded.lengths(&meshed.lengths),
            None => meshed.lengths.clone(),
        };
        let lengths = std::mem::replace(&mut self.object_lengths, own);
        self.memory_unsized();
        let drew = run.commands.clone().try_for_each(|command| {
            let of = MeshCommand {
                buffer,
                layout,
                command,
                object,
                held: counts.map(|counts| counts.of(command - run.commands.start)),
            };
            let triangles = (vk::PrimitiveTopology::TRIANGLE_LIST, false);
            self.draw::<false>(triangles, super::Call::MeshCommand(&of), Some([1, 0]))
        });
        self.object_lengths = lengths;
        self.memory_unsized();
        drew
    }

    /// The object threadgroup memory lengths or the buffers a draw reads are others: the next draw
    /// finds its content and its facts again.
    fn memory_unsized(&mut self) {
        let state = self.base.as_ref();
        self.unsized_memory |=
            state.is_some_and(|state| state.inner.compiled.object_memory.is_some());
        self.changed();
    }
}
