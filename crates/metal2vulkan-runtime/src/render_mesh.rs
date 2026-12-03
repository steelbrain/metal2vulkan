//! Native mesh states reuse render attachments, resource ownership and pipeline lifetime.
use super::*;

/// The object and mesh local sizes and the object's dynamic arena specialization.
#[derive(Clone, PartialEq, Eq)]
pub(crate) struct MeshShape {
    pub(crate) groups: [[u32; 3]; 2],
    pub(crate) object_lengths: Vec<(u32, u32)>,
}

impl MeshShape {
    pub(crate) fn length(&self, index: u32) -> u32 {
        self.object_lengths
            .iter()
            .find(|&&(at, _)| at == index)
            .map_or(0, |&(_, n)| n)
    }
}

/// Common fixed-function fields, keyed by the existing render descriptor key.
fn common(d: &MeshPipelineDescriptor) -> RenderPipelineDescriptor {
    let mut r = RenderPipelineDescriptor::new(d.mesh.clone());
    r.fragment = d.fragment.clone();
    r.color_attachments = d.color_attachments;
    r.depth_format = d.depth_format;
    r.stencil_format = d.stencil_format;
    r.raster_sample_count = d.raster_sample_count;
    r.rasterization_enabled = d.rasterization_enabled;
    r.alpha_to_coverage = d.alpha_to_coverage;
    r.alpha_to_one = d.alpha_to_one;
    r.support_indirect_command_buffers = d.support_indirect_command_buffers;
    r.texture_write_rounding_mode = d.texture_write_rounding_mode;
    r.max_vertex_amplification_count = d.max_vertex_amplification_count;
    r
}

/// Fields beyond the common render descriptor, in a fixed order with optional tags.
fn key(core: &Core, d: &MeshPipelineDescriptor, shape: &MeshShape) -> Hash256 {
    let mut h = Sha256::new();
    h.update(b"native-mesh-v1");
    match &d.object {
        None => h.update([0]),
        Some(StageSource::Function(f)) => {
            h.update([1]);
            h.update(
                core.translator
                    .function_compile_key(f, &Default::default())
                    .digest(),
            );
        }
        Some(StageSource::Compiled(f)) => {
            h.update([2]);
            h.update(f.key().digest());
        }
    }
    for value in [
        d.max_total_threads_per_object_threadgroup,
        d.max_total_threads_per_mesh_threadgroup,
        d.max_total_threadgroups_per_mesh_grid,
        d.payload_memory_length,
    ] {
        h.update([u8::from(value.is_some())]);
        h.update(value.unwrap_or(0).to_le_bytes());
    }
    for value in [
        d.required_threads_per_object_threadgroup,
        d.required_threads_per_mesh_threadgroup,
    ] {
        h.update([u8::from(value.is_some())]);
        for axis in value.unwrap_or([0; 3]) {
            h.update(axis.to_le_bytes());
        }
    }
    h.update([
        u8::from(d.object_threadgroup_size_is_multiple_of_thread_execution_width),
        u8::from(d.mesh_threadgroup_size_is_multiple_of_thread_execution_width),
    ]);
    for size in shape.groups {
        for axis in size {
            h.update(axis.to_le_bytes());
        }
    }
    for &(index, length) in &shape.object_lengths {
        h.update(index.to_le_bytes());
        h.update(length.to_le_bytes());
    }
    h.finalize().into()
}

fn local(core: &Core, size: [u32; 3], object: bool) -> Result<(), Error> {
    let total = size.iter().try_fold(1u32, |p, &n| p.checked_mul(n));
    if size.contains(&0) || total.is_none_or(|n| n > 1024) {
        return Err(Error::Refused(crate::Refusal::ThreadgroupSize {
            size,
            max: 1024,
        }));
    }
    let limits = &core.translator.profile().limits().mesh;
    let (axes, max) = if object {
        (
            limits.max_task_work_group_size,
            limits.max_task_work_group_invocations,
        )
    } else {
        (
            limits.max_mesh_work_group_size,
            limits.max_mesh_work_group_invocations,
        )
    };
    // The compiler flattens Metal's workgroup to X, preserving its 3-D indices
    // through specialization constants. Check the actual Vulkan width.
    let max = max.min(axes[0]);
    if total.unwrap() > max {
        return Err(Error::Limit(crate::Limit::ThreadgroupThreads { size, max }));
    }
    Ok(())
}

impl crate::Device {
    /// `newRenderPipelineStateWithMeshDescriptor:options:reflection:error:`.
    /// Uses native task/mesh stages where `VK_EXT_mesh_shader` is enabled.
    /// A device without the feature receives a typed unsupported result.
    pub fn new_mesh_render_pipeline_state(
        &self,
        descriptor: &MeshPipelineDescriptor,
        sampler_ids: impl FnOnce(&[NumberedSampler]) -> Result<Vec<u32>, Error>,
    ) -> Result<RenderPipelineState, Error> {
        self.mesh_render_pipeline_state(
            descriptor,
            MeshShape {
                groups: [[1; 3]; 2],
                object_lengths: Vec::new(),
            },
            (0, 0, [0; RENDER_STAGES]),
            sampler_ids,
        )
    }

    pub(super) fn mesh_render_pipeline_state(
        &self,
        descriptor: &MeshPipelineDescriptor,
        shape: MeshShape,
        (arrays, words, srgb): (u8, u128, [u128; RENDER_STAGES]),
        sampler_ids: impl FnOnce(&[NumberedSampler]) -> Result<Vec<u32>, Error>,
    ) -> Result<RenderPipelineState, Error> {
        let core = self.core();
        if core.mesh.is_none() {
            return Err(Error::Unsupported(Gap::RenderPipeline {
                kind: RenderPipelineKind::DeviceFeature,
            }));
        }
        local(core, shape.groups[1], false)?;
        if descriptor.object.is_some() {
            local(core, shape.groups[0], true)?;
        }
        let render = common(descriptor);
        refuse(&render)?;
        let cache_key = KernelKey {
            pipeline: core.translator.queried_render_descriptor_key(&render),
            mesh: Some(key(core, descriptor, &shape)),
            required: None,
            srgb,
            arrays,
            words,
        };
        let compiled = match core.kernels.find_render(&cache_key) {
            Some(compiled) => compiled,
            None => {
                let mut variant = VariantKey::new();
                for (table, stage) in [Stage::Vertex, Stage::Fragment, Stage::Object, Stage::Mesh]
                    .into_iter()
                    .enumerate()
                {
                    variant.word_bound_buffers.extend(
                        (0..BUFFER_SLOTS)
                            .filter(|&index| words >> (32 * table + index as usize) & 1 == 1)
                            .map(|index| SlotRef {
                                stage,
                                class: SlotClass::Buffer,
                                index,
                            }),
                    );
                    variant.srgb_storage.extend(
                        (0..TEXTURE_SLOTS)
                            .filter(|&index| srgb[table] >> index & 1 == 1)
                            .map(|index| SlotRef {
                                stage,
                                class: SlotClass::Texture,
                                index,
                            }),
                    );
                }
                variant.arrayed_fetches =
                    (0..8).filter(|&color| arrays >> color & 1 == 1).collect();
                let pipeline = translating(core, || {
                    core.translator.compile_mesh_pipeline_variant(
                        descriptor,
                        &variant,
                        &Budget::standard(),
                    )
                })
                .map_err(Error::translation)?;
                let compiled =
                    RenderCompiled::from_pipeline(core, &render, pipeline, arrays, Some(&shape))?;
                core.kernels
                    .keep_render(cache_key, Arc::new(compiled), &core.counters)
            }
        };
        let numbered = number_samplers(
            core,
            compiled.numbered.clone(),
            &compiled.constexprs,
            sampler_ids,
            || draw_input(DrawInputCause::ConstexprSampler),
        )?;
        Ok(RenderPipelineState {
            inner: Arc::new(RenderInner {
                compiled,
                numbered,
                descriptor: render,
                mesh: Some((descriptor.clone(), shape)),
            }),
        })
    }
}

impl RenderPipelineState {
    /// `MTLRenderPipelineState`'s mesh-stage thread limits and execution widths.
    /// Returns `None` for a vertex pipeline. Native stage limits cap the thread
    /// counts; the translator derives the function and descriptor limits.
    pub fn mesh_pipeline_info(&self) -> Option<metal2vulkan::pipeline::MeshPipelineMetalInfo> {
        self.inner.compiled.mesh_info
    }

    /// A shape variant shares the device's bounded content cache. Sampler IDs
    /// remain those granted to the original state.
    pub(crate) fn for_mesh_threads(
        &self,
        device: &crate::Device,
        groups: [[u32; 3]; 2],
        lengths: &[(u32, u32)],
    ) -> Result<Self, Error> {
        let Some((descriptor, current)) = &self.inner.mesh else {
            return Err(Error::Refused(crate::Refusal::MeshDraw));
        };
        for (at, (&size, &multiple)) in groups
            .iter()
            .zip(&self.inner.compiled.draws.mesh_multiples)
            .enumerate()
        {
            if (at == 1 || descriptor.object.is_some())
                && multiple > 1
                && !size
                    .iter()
                    .map(|&n| u64::from(n))
                    .product::<u64>()
                    .is_multiple_of(u64::from(multiple))
            {
                return Err(Error::Limit(crate::Limit::MeshSimdGroup {
                    object: at == 0,
                    size,
                    multiple,
                }));
            }
        }
        let mut object_lengths: Vec<_> = lengths.iter().copied().filter(|&(_, n)| n != 0).collect();
        object_lengths.sort_unstable_by_key(|&(index, _)| index);
        let shape = MeshShape {
            groups,
            object_lengths,
        };
        if current == &shape {
            return Ok(self.clone());
        }
        device.mesh_render_pipeline_state(
            descriptor,
            shape,
            (self.inner.compiled.draws.arrays, 0, [0; RENDER_STAGES]),
            |samplers| {
                if samplers == self.inner.compiled.numbered.as_slice() {
                    Ok(self.inner.numbered.ids.clone())
                } else {
                    Err(draw_input(DrawInputCause::ConstexprSampler))
                }
            },
        )
    }
}
