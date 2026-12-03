//! Mesh commands share the pass's ordinary resource and hazard bookkeeping.
use super::*;

fn grid_fits(groups: [u32; 3], max: [u32; 3], total: u32) -> bool {
    groups.iter().zip(max).all(|(&n, max)| n <= max)
        && groups
            .iter()
            .try_fold(1u64, |n, &axis| n.checked_mul(u64::from(axis)))
            .is_some_and(|n| n <= u64::from(total))
}

impl Tables {
    pub(super) fn lazy() -> Self {
        Self {
            buffers: Vec::new(),
            textures: Vec::new(),
            samplers: Vec::new(),
            copied: 0,
        }
    }
}

impl RenderCommandEncoder {
    pub(super) fn ensure_table(&mut self, table: usize) {
        if self.tables[table].buffers.is_empty() {
            self.tables[table] = Tables::new();
        }
    }

    /// `setObjectBuffer:offset:atIndex:`. Object-stage bindings are independent of mesh bindings.
    pub fn set_object_buffer(
        &mut self,
        buffer: Option<&Buffer>,
        offset: u64,
        index: u32,
    ) -> Result<(), Error> {
        self.set_buffer(OBJECT, buffer, offset, index)
    }
    /// `setMeshBuffer:offset:atIndex:`.
    pub fn set_mesh_buffer(
        &mut self,
        buffer: Option<&Buffer>,
        offset: u64,
        index: u32,
    ) -> Result<(), Error> {
        self.set_buffer(MESH, buffer, offset, index)
    }
    /// `setObjectBytes:length:atIndex:`.
    pub fn set_object_bytes(&mut self, bytes: &[u8], index: u32) -> Result<(), Error> {
        self.set_bytes(OBJECT, bytes, index)
    }
    /// `setMeshBytes:length:atIndex:`.
    pub fn set_mesh_bytes(&mut self, bytes: &[u8], index: u32) -> Result<(), Error> {
        self.set_bytes(MESH, bytes, index)
    }
    /// `setObjectTexture:atIndex:`.
    pub fn set_object_texture(
        &mut self,
        texture: Option<&Texture>,
        index: u32,
    ) -> Result<(), Error> {
        self.set_texture(OBJECT, texture, index)
    }
    /// `setMeshTexture:atIndex:`.
    pub fn set_mesh_texture(&mut self, texture: Option<&Texture>, index: u32) -> Result<(), Error> {
        self.set_texture(MESH, texture, index)
    }
    /// `setObjectSamplerState:atIndex:`.
    pub fn set_object_sampler_state(
        &mut self,
        sampler: Option<&SamplerState>,
        index: u32,
    ) -> Result<(), Error> {
        self.set_sampler_state(OBJECT, sampler, None, index)
    }
    /// `setMeshSamplerState:atIndex:`.
    pub fn set_mesh_sampler_state(
        &mut self,
        sampler: Option<&SamplerState>,
        index: u32,
    ) -> Result<(), Error> {
        self.set_sampler_state(MESH, sampler, None, index)
    }

    /// `setObjectBufferOffset:atIndex:`; the slot must already hold a buffer.
    pub fn set_object_buffer_offset(&mut self, offset: u64, index: u32) -> Result<(), Error> {
        self.ensure_table(OBJECT);
        self.set_buffer_offset(OBJECT, offset, index)
    }
    /// `setObjectSamplerState:lodMinClamp:lodMaxClamp:atIndex:`.
    pub fn set_object_sampler_state_with_lod_clamps(
        &mut self,
        sampler: Option<&SamplerState>,
        min: f32,
        max: f32,
        index: u32,
    ) -> Result<(), Error> {
        self.set_sampler_state(OBJECT, sampler, Some((min, max)), index)
    }

    /// `setMeshBufferOffset:atIndex:`; the slot must already hold a buffer.
    pub fn set_mesh_buffer_offset(&mut self, offset: u64, index: u32) -> Result<(), Error> {
        self.ensure_table(MESH);
        self.set_buffer_offset(MESH, offset, index)
    }
    /// `setMeshSamplerState:lodMinClamp:lodMaxClamp:atIndex:`.
    pub fn set_mesh_sampler_state_with_lod_clamps(
        &mut self,
        sampler: Option<&SamplerState>,
        min: f32,
        max: f32,
        index: u32,
    ) -> Result<(), Error> {
        self.set_sampler_state(MESH, sampler, Some((min, max)), index)
    }

    /// `setObjectThreadgroupMemoryLength:atIndex:`. Lengths round up to 16 bytes
    /// and specialize only the object's arena, independently of mesh buffers.
    /// Returns [`Refusal::BufferIndex`] for an index past Metal's argument slots.
    pub fn set_object_threadgroup_memory_length(
        &mut self,
        length: u32,
        index: u32,
    ) -> Result<(), Error> {
        if index >= BUFFER_SLOTS {
            return Err(Error::Refused(Refusal::BufferIndex { index }));
        }
        let length = length.checked_next_multiple_of(16).unwrap_or(u32::MAX);
        if let Some((_, n)) = self.object_lengths.iter_mut().find(|(at, _)| *at == index) {
            *n = length;
        } else {
            self.object_lengths.push((index, length));
        }
        Ok(())
    }

    fn mesh_shape(&mut self, object: [u32; 3], mesh: [u32; 3]) -> Result<(), Error> {
        let current = (**self
            .pipeline
            .as_ref()
            .ok_or(Error::Refused(Refusal::NoPipeline))?)
        .clone();
        let info = current
            .mesh_pipeline_info()
            .ok_or(Error::Refused(Refusal::MeshDraw))?;
        let with_object = current.inner.mesh.as_ref().unwrap().0.object.is_some();
        for (size, max, required) in [
            (
                mesh,
                info.max_total_threads_per_mesh_threadgroup,
                info.required_threads_per_mesh_threadgroup,
            ),
            (
                object,
                info.max_total_threads_per_object_threadgroup,
                info.required_threads_per_object_threadgroup,
            ),
        ]
        .into_iter()
        .take(if with_object { 2 } else { 1 })
        {
            if required != [0; 3] && size != required {
                return Err(Error::Refused(Refusal::ThreadgroupSize { size, max }));
            }
            if size
                .iter()
                .try_fold(1u32, |n, &axis| n.checked_mul(axis))
                .is_none_or(|n| n > max)
            {
                return Err(Error::Limit(Limit::ThreadgroupThreads { size, max }));
            }
        }
        let state = current.for_mesh_threads(
            &self.building.as_ref().unwrap().device,
            [object, mesh],
            &self.object_lengths,
        )?;
        self.set_render_pipeline_state(&state)
    }

    /// `drawMeshThreadgroups:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:`.
    /// Native task/mesh dispatch; all resources remain held by this command buffer.
    pub fn draw_mesh_threadgroups(
        &mut self,
        groups: [u32; 3],
        object: [u32; 3],
        mesh: [u32; 3],
    ) -> Result<(), Error> {
        self.mesh_shape(object, mesh)?;
        let limits = &self.core.translator.profile().limits().mesh;
        let with_object = self
            .pipeline
            .as_ref()
            .unwrap()
            .inner
            .mesh
            .as_ref()
            .unwrap()
            .0
            .object
            .is_some();
        let (groups, threads) = if with_object {
            let (runs, reported) = metal2vulkan::bind::metal_object_grid(groups, object, true)
                .ok_or(Error::Refused(Refusal::ThreadgroupSize {
                    size: object,
                    max: 1024,
                }))?;
            (runs, Some(reported))
        } else {
            if metal2vulkan::bind::mesh_grid_draws_nothing(groups) {
                return Ok(());
            }
            (groups, None)
        };
        if groups.contains(&0) {
            return Ok(());
        }
        if with_object
            && self
                .pipeline
                .as_ref()
                .unwrap()
                .inner
                .compiled
                .draws
                .folded_object
        {
            return self.mesh_folded(groups, threads.unwrap(), object, false);
        }
        let (max, total) = if with_object {
            (
                limits.max_task_work_group_count,
                limits.max_task_work_group_total_count,
            )
        } else {
            (
                limits.max_mesh_work_group_count,
                limits.max_mesh_work_group_total_count,
            )
        };
        if !grid_fits(groups, max, total) {
            return Err(Error::Limit(crate::Limit::MeshGrid { groups, max, total }));
        }
        self.draw(
            (vk::PrimitiveTopology::TRIANGLE_LIST, false),
            Call::Mesh {
                groups,
                threads,
                nonuniform: false,
            },
            Some([1, 0]),
        )
    }

    /// `drawMeshThreads:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:`.
    /// Whole mesh threadgroups without an object function follow Metal's floor division.
    pub fn draw_mesh_threads(
        &mut self,
        threads: [u32; 3],
        object: [u32; 3],
        mesh: [u32; 3],
    ) -> Result<(), Error> {
        self.mesh_shape(object, mesh)?;
        let with_object = self
            .pipeline
            .as_ref()
            .unwrap()
            .inner
            .mesh
            .as_ref()
            .unwrap()
            .0
            .object
            .is_some();
        let size = if with_object { object } else { mesh };
        if !with_object {
            return self.draw_mesh_threadgroups(
                std::array::from_fn(|axis| threads[axis] / size[axis]),
                object,
                mesh,
            );
        }
        let partial = (0..3).any(|axis| !threads[axis].is_multiple_of(size[axis]));
        if partial
            && !self
                .pipeline
                .as_ref()
                .unwrap()
                .inner
                .compiled
                .draws
                .partial_object
        {
            return Err(Error::Unsupported(Gap::RenderPipeline {
                kind: crate::RenderPipelineKind::DrawInput {
                    cause: crate::DrawInputCause::RuntimeFact {
                        fact: metal2vulkan::pipeline::RuntimeFact::PartialObjectThreadgroups.name(),
                    },
                },
            }));
        }
        let groups = std::array::from_fn(|axis| threads[axis].div_ceil(size[axis]));
        if groups.contains(&0) {
            return Ok(());
        }
        if self
            .pipeline
            .as_ref()
            .unwrap()
            .inner
            .compiled
            .draws
            .folded_object
        {
            return self.mesh_folded(groups, threads, object, true);
        }
        let limits = &self.core.translator.profile().limits().mesh;
        let (max, total) = (
            limits.max_task_work_group_count,
            limits.max_task_work_group_total_count,
        );
        if !grid_fits(groups, max, total) {
            return Err(Error::Limit(Limit::MeshGrid { groups, max, total }));
        }
        self.draw(
            (vk::PrimitiveTopology::TRIANGLE_LIST, false),
            Call::Mesh {
                groups,
                threads: Some(threads),
                nonuniform: true,
            },
            Some([1, 0]),
        )
    }

    /// `drawMeshThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerObjectThreadgroup:threadsPerMeshThreadgroup:`.
    /// A GPU preparation contains the counts before the native indirect draw.
    /// The CPU never reads an indirect buffer's counts. A grid exceeding a
    /// queried native limit records no mesh work and fails at completion with
    /// [`crate::CommandBufferError::MeshGridPastLimits`], without losing the device.
    /// A live visibility query returns [`DrawKind::VisibilityResultInterrupt`].
    pub fn draw_mesh_threadgroups_indirect(
        &mut self,
        arguments: &Buffer,
        offset: u64,
        object: [u32; 3],
        mesh: [u32; 3],
    ) -> Result<(), Error> {
        self.mesh_shape(object, mesh)?;
        if !arguments.is_of(&self.core) {
            return Err(Error::Refused(Refusal::OtherDevice));
        }
        if offset % 4 != 0 {
            return Err(Error::Refused(Refusal::IndirectOffset {
                offset,
                length: arguments.length(),
            }));
        }
        if offset
            .checked_add(12)
            .is_none_or(|end| end > arguments.length())
        {
            return Err(Error::Refused(Refusal::IndirectArgumentsPastEnd {
                offset,
                length: arguments.length(),
                needed: 12,
            }));
        }
        // `device_range` is a VkBuffer plus a byte offset, not a device address.
        // The preparation dereferences the actual GPU address of these arguments.
        let place = BufferObject::gpu_address(arguments).wrapping_add(offset);
        if !place.is_multiple_of(4) {
            return Err(Error::Refused(Refusal::ArgumentPlace {
                place,
                alignment: 4,
            }));
        }
        if self.results.counting() {
            return Err(self.interrupt_refused());
        }
        let with_object = self
            .pipeline
            .as_ref()
            .unwrap()
            .inner
            .mesh
            .as_ref()
            .unwrap()
            .0
            .object
            .is_some();
        let folded = self
            .pipeline
            .as_ref()
            .unwrap()
            .inner
            .compiled
            .draws
            .folded_object;
        let native = self.mesh_arguments(arguments, place, with_object, object)?;
        let call = if folded {
            Call::MeshFolded {
                arguments: Some(arguments),
                native,
                max_draws: metal2vulkan::pipeline::MeshArguments::MAX_DRAWS,
            }
        } else {
            Call::MeshIndirect { arguments, native }
        };
        self.draw(
            (vk::PrimitiveTopology::TRIANGLE_LIST, false),
            call,
            Some([1, 0]),
        )
    }

    fn mesh_folded(
        &mut self,
        groups: [u32; 3],
        reported: [u32; 3],
        local: [u32; 3],
        nonuniform: bool,
    ) -> Result<(), Error> {
        use metal2vulkan::pipeline::MeshArguments;
        let fold = metal2vulkan::bind::fold_object_grid(
            groups,
            reported,
            local,
            nonuniform,
            &self.core.translator.profile().limits().mesh,
        )
        .ok_or(Error::Refused(Refusal::ThreadgroupSize {
            size: local,
            max: 1024,
        }))?;
        if fold.past {
            return Err(Error::Limit(Limit::MeshDrawCount {
                groups,
                max: MeshArguments::MAX_DRAWS,
            }));
        }
        if fold.draws == 0 {
            return Ok(());
        }
        let mut block = vec![0u8; (MeshArguments::COMMANDS_AT + fold.draws * 12) as usize];
        block[MeshArguments::RECORD_AT as usize..][..32].copy_from_slice(&fold.record);
        block[MeshArguments::DRAW_COUNT_AT as usize..][..4]
            .copy_from_slice(&fold.draws.to_le_bytes());
        for i in 0..fold.draws {
            let at = (MeshArguments::COMMANDS_AT + i * 12) as usize;
            for (axis, n) in fold.dispatch.into_iter().enumerate() {
                block[at + axis * 4..][..4].copy_from_slice(&n.to_le_bytes());
            }
        }
        let native = self.building().write_ring_placed(&block)?;
        self.draw(
            (vk::PrimitiveTopology::TRIANGLE_LIST, false),
            Call::MeshFolded {
                arguments: None,
                native,
                max_draws: fold.draws,
            },
            Some([1, 0]),
        )
    }

    /// Keep arguments and settle their aliases/copies before the preparation;
    /// both global barriers are outside rendering. Only its private status word
    /// is host-readable, after completion; the program's counts stay on the GPU.
    fn mesh_arguments(
        &mut self,
        arguments: &Buffer,
        source: u64,
        object: bool,
        local: [u32; 3],
    ) -> Result<Placed, Error> {
        use metal2vulkan::pipeline::{MeshArguments, OwnKernel};
        let pipeline = self
            .core
            .own
            .pipeline(&self.core, OwnKernel::MeshArguments { object })?;
        let mut native = None;
        self.interrupt(|building, core| {
            building.keep(arguments);
            building.places(
                [(BufferObject::object(arguments).placement(), Access::Read)].into_iter(),
            )?;
            building.overs_before([(Reached::Buffer(arguments.span()), Access::Read)], false)?;
            let mut backs = Vec::new();
            building.managed_reach(arguments, &mut backs);
            building.managed_backs(backs)?;
            let status = building.mesh_status()?;
            let mut block =
                vec![0u8; MeshArguments::bytes(core.translator.profile(), object) as usize];
            block[MeshArguments::SOURCE_AT as usize..][..8].copy_from_slice(&source.to_le_bytes());
            block[MeshArguments::STATUS_AT as usize..][..8].copy_from_slice(&status.to_le_bytes());
            if block.len() > MeshArguments::BYTES as usize {
                let region = metal2vulkan::pipeline::region_bytes([0; 3], [0; 3], local).ok_or(
                    Error::Refused(Refusal::ThreadgroupSize {
                        size: local,
                        max: 1024,
                    }),
                )?;
                block[MeshArguments::PACKED_AT as usize..][..4].copy_from_slice(&region[12..16]);
            }
            let placed = building.write_ring_placed(&block)?;
            let command = building.ordered_command()?;
            building.barrier(command, Reach::Commands, Metric::OtherBarriers);
            let push = placed.address.to_le_bytes();
            // SAFETY: outside rendering, all buffers are retained and aligned;
            // the device's own pipeline reads its block from its one push field.
            unsafe {
                building.bind_compute(core, command, pipeline);
                if building.push_needed(&push) {
                    core.device
                        .cmd_push_constants(command, core.layout, PUSH_STAGES, 0, &push);
                }
                core.device.cmd_dispatch(command, 1, 1, 1);
            }
            building.barrier(command, Reach::Commands, Metric::OtherBarriers);
            native = Some(placed);
            Ok(())
        })?;
        self.owed = false;
        Ok(native.expect("successful preparation writes its output location"))
    }
}

#[cfg(test)]
mod tests {
    use super::grid_fits;

    #[test]
    fn mesh_grids_respect_each_native_axis_and_total_without_overflow() {
        assert!(grid_fits([8, 4, 2], [8, 8, 8], 64));
        assert!(!grid_fits([9, 1, 1], [8, 8, 8], 64));
        assert!(!grid_fits([8, 4, 3], [8, 8, 8], 64));
        assert!(!grid_fits([u32::MAX; 3], [u32::MAX; 3], u32::MAX));
    }
}
