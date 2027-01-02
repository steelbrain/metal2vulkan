//! A translated pipeline: its stages, its layout and what the program binds.

use std::ffi::{c_char, c_void};

use translator::cache::PipelineArtifact;
use translator::pipeline::{
    nonuniform_region_bytes, region_bytes, specialize, threadgroup_constants, AccessSet, Axis,
    BindingSource, ComputePipeline, PipelineInterface, PipelineLayout, PlacedField, PushField,
    PushLoc, PushPlacement, RenderPipeline, RuntimeDependency, RuntimeFact, SamplerRef,
    SlotInterface, SlotRef, SpecKey, StageModule, Window,
};

use crate::artifact::M2VBlob;
use crate::border::{
    answer, changed, create, destroy, fill, item, read, seen, slice, M2VString, Sized32,
};
use crate::error::{Fault, M2VError, M2V_NONE};
use crate::numbers::*;

/// A translated pipeline: what a program makes its Vulkan pipeline of, and what it binds for each
/// dispatch or draw. It keeps nothing of what it was made of. Immutable: any thread may use it.
///
/// What a function writes of it, words and text among it, lasts as long as the pipeline.
///
/// Rust: `pipeline::ComputePipeline.layout`, `pipeline::ComputePipeline.interface`,
/// `pipeline::RenderPipeline.layout`, `pipeline::RenderPipeline.interface`,
/// `pipeline::RenderPipeline.key`
pub struct M2VPipeline {
    pub(crate) made: Made,
    /// The interface's slots, in order.
    slots: Vec<(SlotRef, SlotInterface)>,
}

/// The pipeline of the translator.
pub(crate) enum Made {
    Compute(Box<ComputePipeline>),
    Render(Box<RenderPipeline>),
}

impl M2VPipeline {
    pub(crate) fn compute(made: ComputePipeline) -> M2VPipeline {
        M2VPipeline {
            slots: slots(&made.interface),
            made: Made::Compute(Box::new(made)),
        }
    }

    pub(crate) fn render(made: RenderPipeline) -> M2VPipeline {
        M2VPipeline {
            slots: slots(&made.interface),
            made: Made::Render(Box::new(made)),
        }
    }

    fn stages(&self) -> &[StageModule] {
        match &self.made {
            Made::Compute(made) => std::slice::from_ref(&made.stage),
            Made::Render(made) => &made.stages,
        }
    }

    fn layout(&self) -> &PipelineLayout {
        match &self.made {
            Made::Compute(made) => &made.layout,
            Made::Render(made) => &made.layout,
        }
    }

    fn interface(&self) -> &PipelineInterface {
        match &self.made {
            Made::Compute(made) => &made.interface,
            Made::Render(made) => &made.interface,
        }
    }

    fn dependencies(&self) -> &[RuntimeDependency] {
        match &self.made {
            Made::Compute(made) => &made.dependencies,
            Made::Render(made) => &made.dependencies,
        }
    }

    /// The pipeline's key, its artifact's name.
    pub(crate) fn key(&self) -> &[u8; 32] {
        match &self.made {
            Made::Compute(made) => PipelineArtifact::key(&**made),
            Made::Render(made) => PipelineArtifact::key(&**made),
        }
        .digest()
    }
}

/// The slots of `interface`, which the accessors answer by their place.
fn slots(interface: &PipelineInterface) -> Vec<(SlotRef, SlotInterface)> {
    (interface.slots.iter())
        .map(|(slot, holds)| (*slot, *holds))
        .collect()
}

/// One of Metal's argument slots: `[[buffer(index)]]` of a stage, say. All zeros where none is meant.
///
/// Rust: `pipeline::SlotRef`
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct M2VSlotRef {
    pub stage: M2VStage,
    /// Rust: `pipeline::SlotRef.class`
    pub slot_class: M2VSlotClass,
    /// Metal's index.
    pub index: u32,
}

impl M2VSlotRef {
    fn of(slot: SlotRef) -> M2VSlotRef {
        M2VSlotRef {
            stage: stage(&slot.stage),
            slot_class: slot_class(&slot.class),
            index: slot.index,
        }
    }
}

/// One stage's shader module.
///
/// Rust: `pipeline::StageModule`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VStageModule {
    pub struct_size: u32,
    /// A `VkShaderStageFlagBits`.
    pub stage: u32,
    /// The SPIR-V, whose specialization constants hold placeholders: make the shader module of what
    /// [`m2v_specialize`] gives.
    /// Rust: `pipeline::StageModule.spirv`
    pub words: *const u32,
    pub word_count: usize,
    /// The entry point, NUL-terminated (`pName`).
    pub entry_point: *const c_char,
    /// The stage's `VkPipelineShaderStageCreateFlags`.
    /// Rust: `pipeline::StageModule.stage_flags`
    pub flags: u32,
    /// The subgroup size the stage is created with
    /// (`VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`), 0 for none.
    pub required_subgroup_size: u32,
    /// The private memory a thread of the stage keeps, in bytes.
    pub private_bytes: u64,
    /// The bytes of its constant data (`m2v_pipeline_copy_constant_data`), 0 for none.
    /// Rust: `pipeline::StageModule.constant_data`, `pipeline::ConstantData::len`
    pub constant_data_size: usize,
    /// Rust: `pipeline::StageModule.specialization`
    pub constant_count: usize,
    pub note_count: usize,
}

// SAFETY: `repr(C)`, the size first; zeros are numbers and null pointers.
unsafe impl Sized32 for M2VStageModule {}

/// A specialization constant of a stage.
///
/// Rust: `pipeline::SpecConstant`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VSpecConstant {
    pub struct_size: u32,
    /// Its `SpecId`.
    pub id: u32,
    /// What it is given.
    pub key: M2VSpecKey,
    /// 0 to 2, x to z, of a key with an axis; else `M2V_NONE`.
    pub axis: u32,
    /// The threadgroup memory argument of `TgLength`; else `M2V_NONE`.
    pub index: u32,
    /// The stage of a key with one; else `M2VStageOther`.
    pub stage: M2VStage,
    /// Of `TexelBufferWords`: the stage reaches a texture buffer through an argument buffer.
    pub handles: bool,
    /// Its bytes.
    pub size: u32,
    /// Rust: `pipeline::SpecConstant.default`
    pub default_value: u64,
}

// SAFETY: `repr(C)`, the size first; zeros are numbers and false.
unsafe impl Sized32 for M2VSpecConstant {}

/// The value of a specialization constant.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VSpecValue {
    /// The constant's `SpecId`, or where a function says so its key.
    pub id: u32,
    /// The value's bits.
    pub value: u64,
}

/// A descriptor set of the pipeline layout.
///
/// Rust: `pipeline::DescriptorSetLayout`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VDescriptorSetLayout {
    pub struct_size: u32,
    /// The set's number.
    pub set: u32,
    /// Its `VkDescriptorSetLayoutCreateFlags`.
    pub flags: u32,
    /// Rust: `pipeline::DescriptorSetLayout.bindings`
    pub binding_count: usize,
}

// SAFETY: `repr(C)`, the size first; zeros are numbers.
unsafe impl Sized32 for M2VDescriptorSetLayout {}

/// A binding of a descriptor set.
///
/// Rust: `pipeline::DescriptorBinding`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VDescriptorBinding {
    pub struct_size: u32,
    pub binding: u32,
    /// A `VkDescriptorType`.
    /// Rust: `pipeline::DescriptorBinding.ty`
    pub descriptor_type: u32,
    pub count: u32,
    /// The stages that use it, a `VkShaderStageFlags`.
    pub stages: u32,
    /// Its `VkDescriptorBindingFlags`.
    pub flags: u32,
    /// What feeds it.
    pub source: M2VBindingSource,
    /// The slot of `Buffer` and of `AccelerationStructure`.
    pub slot: M2VSlotRef,
    /// The level of `AccelerationStructure`.
    pub level: M2VAccelerationStructureLevel,
    /// The colour of `InputAttachment`; else `M2V_NONE`.
    pub index: u32,
}

// SAFETY: `repr(C)`, the size first; zeros are numbers.
unsafe impl Sized32 for M2VDescriptorBinding {}

/// A push constant range of the pipeline layout (`VkPushConstantRange`).
///
/// Rust: `pipeline::PushConstantRange`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VPushConstantRange {
    pub struct_size: u32,
    /// A `VkShaderStageFlags`.
    pub stages: u32,
    pub offset: u32,
    pub size: u32,
}

// SAFETY: `repr(C)`, the size first; zeros are numbers.
unsafe impl Sized32 for M2VPushConstantRange {}

/// What the program pushes for one stage.
///
/// Rust: `pipeline::PushPlacement`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VPushStage {
    pub struct_size: u32,
    pub stage: M2VStage,
    /// The stage's range of the push constants; `size` 0 where it pushes nothing.
    /// Rust: `pipeline::PushPlacement.push_range`
    pub offset: u32,
    pub size: u32,
    /// The size of the stage's parameter block, which the program writes in memory whose address the
    /// field `ArgumentTableAddress` holds, at a multiple of 16; 0 where it has none.
    /// Rust: `pipeline::PushPlacement.argument_table_size`
    pub block_size: u32,
    /// The offset of 4 bytes the program pushes as zero; `M2V_NONE` where there is none.
    pub tail_word: u32,
    pub field_count: usize,
}

// SAFETY: `repr(C)`, the size first; zeros are numbers.
unsafe impl Sized32 for M2VPushStage {}

/// A value the program pushes, or writes into a stage's parameter block.
///
/// Rust: `pipeline::PlacedField`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VPushField {
    pub struct_size: u32,
    /// What the value is.
    /// Rust: `pipeline::PlacedField.field`
    pub kind: M2VPushFieldKind,
    /// Its place: in the parameter block, or else in the push constants.
    pub in_block: bool,
    /// Its first byte there; in the push constants, from their start.
    /// Rust: `pipeline::PlacedField.loc`
    pub offset: u32,
    pub size: u32,
    /// The slot of a kind that has one.
    pub slot: M2VSlotRef,
    /// The buffer's index or the colour of a kind that has one; else `M2V_NONE`.
    pub index: u32,
    /// The type `FetchedColor` is read as.
    pub sampled_type: M2VSampledType,
    /// Of `ConstexprSampler`: the two words of the sampler the function states.
    /// Rust: `pipeline::CombinedSampler.sampler`, `pipeline::SamplerRef`
    pub sampler_words: [u64; 2],
    /// Of `ConstexprSampler`: it compares.
    /// Rust: `pipeline::CombinedSampler.compare`
    pub sampler_compares: bool,
    /// Of `ConstexprSampler`: it samples a texture of integers.
    /// Rust: `pipeline::CombinedSampler.integer`
    pub sampler_integers: bool,
}

// SAFETY: `repr(C)`, the size first; zeros are numbers and false.
unsafe impl Sized32 for M2VPushField {}

/// One of Metal's argument slots the pipeline uses, and how. The members after `slot` hold for the
/// slot's class.
///
/// Rust: `pipeline::SlotInterface`, `pipeline::BufferSlot`, `pipeline::TextureSlot`,
/// `pipeline::SamplerSlot`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VSlot {
    pub struct_size: u32,
    pub slot: M2VSlotRef,
    /// A buffer or a texture is read, or a texture sampled or gathered.
    /// Rust: `pipeline::BufferSlot.access`, `pipeline::AccessSet`, `pipeline::TextureSlot.access`,
    /// `pipeline::TextureAccess`
    pub reads: bool,
    /// A buffer or a texture is written.
    pub writes: bool,
    /// A buffer's form.
    /// Rust: `pipeline::BufferSlot.form`
    pub buffer_form: M2VBufferForm,
    /// What a buffer slot holds.
    /// Rust: `pipeline::BufferSlot.kind`
    pub buffer_kind: M2VBufferKind,
    /// A buffer slot is read for vertex or stage-in attributes alone.
    pub attributes_alone: bool,
    /// The bytes a buffer is reached at are known: `window_size` from `window_start`, counted from the
    /// bind offset.
    pub window_bounded: bool,
    /// Rust: `pipeline::BufferSlot.window`, `pipeline::Window`
    pub window_start: i64,
    pub window_size: u64,
    /// The type a texture slot declares.
    pub texture_type: M2VTextureType,
    /// The type its texels are read or written as.
    pub sampled_type: M2VSampledType,
    /// A texture is sampled.
    pub samples: bool,
    /// A texture or a sampler compares depths.
    /// Rust: `pipeline::TextureSlot.depth_compare`, `pipeline::SamplerSlot.compare`
    pub compares: bool,
    /// A texture is reached through a storage image.
    pub storage: bool,
    /// That image is declared with a format.
    pub declared_format: bool,
    /// The texture may be reached as rows of its buffer.
    pub rows: bool,
}

// SAFETY: `repr(C)`, the size first; zeros are numbers and false.
unsafe impl Sized32 for M2VSlot {}

/// A fact the pipeline takes of the dispatch or draw that runs it.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VDependency {
    pub struct_size: u32,
    pub kind: M2VRuntimeFactKind,
    /// The slot of a kind that has one.
    pub slot: M2VSlotRef,
    /// The stage of a kind that has one.
    pub stage: M2VStage,
    /// Its numbers, as its kind says; `M2V_NONE` where one is not stated.
    pub values: [u32; 4],
}

// SAFETY: `repr(C)`, the size first; zeros are numbers.
unsafe impl Sized32 for M2VDependency {}

/// What the pipeline reaches beside its slots, each `false` proven.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VPipelineReach {
    pub struct_size: u32,
    /// It writes memory another thread or a later command can read.
    pub writes_memory: bool,
    /// It may reach a resource through an argument buffer or an address.
    pub reaches_unbound: bool,
    /// It may read one so.
    pub reads_unbound: bool,
    /// It may write one so.
    pub writes_unbound: bool,
    /// It may write a texture so.
    pub writes_unbound_textures: bool,
    /// It may reach a texture through its storage image so.
    pub unbound_storage_textures: bool,
    /// It may reach an indirect command buffer.
    pub reaches_command_buffers: bool,
    /// It may read a colour image as `float` through an argument buffer.
    pub handle_float_images: bool,
    /// It may write a texture as `float` or `half` through one.
    pub handle_float_writes: bool,
    /// It may read a texture buffer through one, without its swizzle.
    pub handle_texel_reads: bool,
    /// It may sample through a sampler it takes of one.
    pub handle_samplers: bool,
}

// SAFETY: `repr(C)`, the size first; zeros are false.
unsafe impl Sized32 for M2VPipelineReach {}

/// What only a compute pipeline answers.
///
/// Rust: `pipeline::ComputePipelineMetalInfo`, `pipeline::KernelBuffers`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VComputePipelineInfo {
    pub struct_size: u32,
    /// The most threads a threadgroup of it has on this device.
    pub max_total_threads_per_threadgroup: u32,
    /// The same on Apple's GPUs, before this device's limits.
    pub metal_max_total_threads_per_threadgroup: u32,
    /// `threadExecutionWidth`.
    pub thread_execution_width: u32,
    /// `staticThreadgroupMemoryLength`.
    pub static_threadgroup_memory_length: u32,
    /// `supportIndirectCommandBuffers`.
    pub support_indirect_command_buffers: bool,
    /// How many buffers it reads and never writes.
    /// Rust: `pipeline::KernelBuffers.read_only`
    pub buffers_read_only: u32,
    /// How many it writes.
    /// Rust: `pipeline::KernelBuffers.written`
    pub buffers_written: u32,
    /// How many of those it reads again after a write.
    /// Rust: `pipeline::KernelBuffers.reloaded`
    pub buffers_reloaded: u32,
    /// It uses memory through an address it loads or computes.
    /// Rust: `pipeline::KernelBuffers.loaded_pointers`
    pub loads_pointers: bool,
}

// SAFETY: `repr(C)`, the size first; zeros are numbers and false.
unsafe impl Sized32 for M2VComputePipelineInfo {}

/// Writes what `of` makes of the pipeline at `out`.
///
/// # Safety
///
/// `pipeline` is null or a live pipeline, and `out` null or the caller's structure.
pub(crate) unsafe fn give<T: Sized32>(
    pipeline: *const M2VPipeline,
    out: *mut T,
    of: impl FnOnce(&M2VPipeline) -> Result<T, Fault>,
) -> M2VStatus {
    let run = || {
        // SAFETY: by the caller.
        let value = of(unsafe { seen(pipeline, "pipeline") }?)?;
        // SAFETY: by the caller.
        unsafe { fill(out, value, "out") }
    };
    // SAFETY: no error object is asked for.
    unsafe { answer(std::ptr::null_mut(), run) }
}

/// The pipeline's kind; 0 of `NULL`.
#[no_mangle]
pub unsafe extern "C" fn m2v_pipeline_kind(pipeline: *const M2VPipeline) -> M2VPipelineKind {
    let of = |pipeline: &M2VPipeline| match pipeline.made {
        Made::Compute(_) => M2V_PIPELINE_KIND_COMPUTE,
        Made::Render(_) => M2V_PIPELINE_KIND_RENDER,
    };
    // SAFETY: a pipeline, by the header.
    unsafe { read(pipeline, 0, of) }
}

/// How many stages it has: one of a compute pipeline.
///
/// Rust: `pipeline::RenderPipeline.stages`
#[no_mangle]
pub unsafe extern "C" fn m2v_pipeline_stage_count(pipeline: *const M2VPipeline) -> usize {
    // SAFETY: a pipeline, by the header.
    unsafe { read(pipeline, 0, |pipeline| pipeline.stages().len()) }
}

/// Writes stage `index` at `out`.
///
/// Rust: `pipeline::ComputePipeline.stage`, `pipeline::StageModule`
#[no_mangle]
pub unsafe extern "C" fn m2v_pipeline_get_stage(
    pipeline: *const M2VPipeline,
    index: usize,
    out: *mut M2VStageModule,
) -> M2VStatus {
    let of = |pipeline: &M2VPipeline| {
        let stage = item(pipeline.stages(), index, "stage")?;
        Ok(M2VStageModule {
            struct_size: 0,
            stage: stage.stage.as_raw(),
            words: stage.spirv.as_ptr(),
            word_count: stage.spirv.len(),
            entry_point: stage.entry_point.as_ptr(),
            flags: stage.stage_flags.as_raw(),
            required_subgroup_size: stage.required_subgroup_size.unwrap_or(0),
            private_bytes: stage.private_bytes,
            constant_data_size: stage.constant_data.as_ref().map_or(0, |data| data.len()),
            constant_count: stage.specialization.constants.len(),
            note_count: stage.precision_notes.len(),
        })
    };
    // SAFETY: a pipeline and the caller's structure, by the header.
    unsafe { give(pipeline, out, of) }
}

/// Writes specialization constant `index` of stage `stage_index` at `out`.
///
/// Rust: `pipeline::SpecializationLayout.constants`, `pipeline::SpecConstant`
#[no_mangle]
pub unsafe extern "C" fn m2v_pipeline_get_stage_constant(
    pipeline: *const M2VPipeline,
    stage_index: usize,
    index: usize,
    out: *mut M2VSpecConstant,
) -> M2VStatus {
    let of = |pipeline: &M2VPipeline| {
        let module = item(pipeline.stages(), stage_index, "stage")?;
        let constant = item(&module.specialization.constants, index, "constant")?;
        let mut given = M2VSpecConstant {
            struct_size: 0,
            id: constant.id,
            key: spec_key(&constant.key),
            axis: M2V_NONE,
            index: M2V_NONE,
            stage: 0,
            handles: false,
            size: constant.size,
            default_value: constant.default,
        };
        match constant.key {
            SpecKey::LocalSize(axis)
            | SpecKey::ObjectLocalSize(axis)
            | SpecKey::WorkgroupSize(axis) => given.axis = axis_number(axis),
            SpecKey::TgLength(argument) => given.index = argument,
            SpecKey::TexelBufferWords { stage: of, handles } => {
                (given.stage, given.handles) = (stage(&of), handles);
            }
            SpecKey::TextureRows { stage: of } => given.stage = stage(&of),
            _ => {}
        }
        Ok(given)
    };
    // SAFETY: a pipeline and the caller's structure, by the header.
    unsafe { give(pipeline, out, of) }
}

/// The place of `axis`, x first.
fn axis_number(axis: Axis) -> u32 {
    match axis {
        Axis::X => 0,
        Axis::Y => 1,
        Axis::Z => 2,
        _ => M2V_NONE,
    }
}

/// The code of precision note `index` of stage `stage_index`: a documented difference from Metal's
/// bits the stage has, as `docs/PRECISION-NOTES.md` lists them. Empty where there is none.
///
/// Rust: `pipeline::StageModule.precision_notes`, `pipeline::PrecisionNote::code`
#[no_mangle]
pub unsafe extern "C" fn m2v_pipeline_stage_note(
    pipeline: *const M2VPipeline,
    stage_index: usize,
    index: usize,
) -> M2VString {
    let of = |pipeline: &M2VPipeline| {
        let module = pipeline.stages().get(stage_index);
        let note = module.and_then(|module| module.precision_notes.get(index));
        note.map_or(M2VString::NONE, |note| M2VString::of(note.code()))
    };
    // SAFETY: a pipeline, by the header.
    unsafe { read(pipeline, M2VString::NONE, of) }
}

/// Copies the constant data of stage `stage_index` to the `size` bytes at `out`, as it stands at the
/// device address `address`: constants may hold one another's addresses. The program keeps it there,
/// at a multiple of 16 and unwritten, while the pipeline runs, and pushes the address
/// (`ConstantDataAddress`). `size` is the stage's `constant_data_size`.
///
/// Rust: `pipeline::ConstantData::at`
#[no_mangle]
pub unsafe extern "C" fn m2v_pipeline_copy_constant_data(
    pipeline: *const M2VPipeline,
    stage_index: usize,
    address: u64,
    out: *mut c_void,
    size: usize,
) -> M2VStatus {
    let run = || {
        // SAFETY: a pipeline, by the header.
        let pipeline = unsafe { seen(pipeline, "pipeline") }?;
        let module = item(pipeline.stages(), stage_index, "stage")?;
        let data = (module.constant_data.as_ref()).map(|data| data.at(address));
        let data = data.as_deref().unwrap_or(&[]);
        if data.len() != size {
            return Err(Fault::argument(format!(
                "size is {size}, the data {}",
                data.len()
            )));
        }
        if size != 0 {
            // SAFETY: null or the caller's bytes, by the header.
            let out = unsafe { changed(out.cast::<u8>(), "out") }?;
            // SAFETY: `size` bytes, by the header, which are none of the pipeline's.
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), out, size) };
        }
        Ok(())
    };
    // SAFETY: no error object is asked for.
    unsafe { answer(std::ptr::null_mut(), run) }
}

/// How many descriptor sets the pipeline layout has, an empty one among them where a later has a
/// binding.
///
/// Rust: `pipeline::PipelineLayout.sets`
#[no_mangle]
pub unsafe extern "C" fn m2v_pipeline_set_count(pipeline: *const M2VPipeline) -> usize {
    // SAFETY: a pipeline, by the header.
    unsafe { read(pipeline, 0, |pipeline| pipeline.layout().sets.len()) }
}

/// Writes descriptor set `index` of the layout at `out`.
///
/// Rust: `pipeline::DescriptorSetLayout`
#[no_mangle]
pub unsafe extern "C" fn m2v_pipeline_get_set(
    pipeline: *const M2VPipeline,
    index: usize,
    out: *mut M2VDescriptorSetLayout,
) -> M2VStatus {
    let of = |pipeline: &M2VPipeline| {
        let set = item(&pipeline.layout().sets, index, "set")?;
        Ok(M2VDescriptorSetLayout {
            struct_size: 0,
            set: set.set,
            flags: set.flags.as_raw(),
            binding_count: set.bindings.len(),
        })
    };
    // SAFETY: a pipeline and the caller's structure, by the header.
    unsafe { give(pipeline, out, of) }
}

/// Writes binding `index` of descriptor set `set_index` at `out`.
///
/// Rust: `pipeline::DescriptorBinding`
#[no_mangle]
pub unsafe extern "C" fn m2v_pipeline_get_binding(
    pipeline: *const M2VPipeline,
    set_index: usize,
    index: usize,
    out: *mut M2VDescriptorBinding,
) -> M2VStatus {
    let of = |pipeline: &M2VPipeline| {
        let set = item(&pipeline.layout().sets, set_index, "set")?;
        let binding = item(&set.bindings, index, "binding")?;
        let mut given = M2VDescriptorBinding {
            struct_size: 0,
            binding: binding.binding,
            descriptor_type: binding.ty.as_raw() as u32,
            count: binding.count,
            stages: binding.stages.as_raw(),
            flags: binding.flags.as_raw(),
            source: binding_source(&binding.source),
            slot: M2VSlotRef::default(),
            level: 0,
            index: M2V_NONE,
        };
        match binding.source {
            BindingSource::Buffer(slot) => given.slot = M2VSlotRef::of(slot),
            BindingSource::AccelerationStructure { slot, level } => {
                given.slot = M2VSlotRef::of(slot);
                given.level = acceleration_structure_level(&level);
            }
            BindingSource::InputAttachment(color) => given.index = color,
            _ => {}
        }
        Ok(given)
    };
    // SAFETY: a pipeline and the caller's structure, by the header.
    unsafe { give(pipeline, out, of) }
}

/// How many push constant ranges the pipeline layout has.
///
/// Rust: `pipeline::PipelineLayout.push_constants`
#[no_mangle]
pub unsafe extern "C" fn m2v_pipeline_push_range_count(pipeline: *const M2VPipeline) -> usize {
    // SAFETY: a pipeline, by the header.
    unsafe {
        read(pipeline, 0, |pipeline| {
            pipeline.layout().push_constants.len()
        })
    }
}

/// Writes push constant range `index` of the layout at `out`.
///
/// Rust: `pipeline::PushConstantRange`
#[no_mangle]
pub unsafe extern "C" fn m2v_pipeline_get_push_range(
    pipeline: *const M2VPipeline,
    index: usize,
    out: *mut M2VPushConstantRange,
) -> M2VStatus {
    let of = |pipeline: &M2VPipeline| {
        let range = item(&pipeline.layout().push_constants, index, "range")?;
        Ok(M2VPushConstantRange {
            struct_size: 0,
            stages: range.stages.as_raw(),
            offset: range.offset,
            size: range.size,
        })
    };
    // SAFETY: a pipeline and the caller's structure, by the header.
    unsafe { give(pipeline, out, of) }
}

/// How many stages the program pushes values for.
///
/// Rust: `pipeline::PipelineInterface.push`
#[no_mangle]
pub unsafe extern "C" fn m2v_pipeline_push_stage_count(pipeline: *const M2VPipeline) -> usize {
    // SAFETY: a pipeline, by the header.
    unsafe { read(pipeline, 0, |pipeline| pipeline.interface().push.len()) }
}

/// Writes what the program pushes for the stage at `index` of those at `out`.
///
/// Rust: `pipeline::PushPlacement`
#[no_mangle]
pub unsafe extern "C" fn m2v_pipeline_get_push_stage(
    pipeline: *const M2VPipeline,
    index: usize,
    out: *mut M2VPushStage,
) -> M2VStatus {
    let of = |pipeline: &M2VPipeline| {
        let push = item(&pipeline.interface().push, index, "push stage")?;
        let (offset, size) = push.push_range.unwrap_or((0, 0));
        Ok(M2VPushStage {
            struct_size: 0,
            stage: stage(&push.stage),
            offset,
            size,
            block_size: push.argument_table_size,
            tail_word: push.tail_word.unwrap_or(M2V_NONE),
            field_count: push.fields.len(),
        })
    };
    // SAFETY: a pipeline and the caller's structure, by the header.
    unsafe { give(pipeline, out, of) }
}

/// Writes value `index` of push stage `push_index` at `out`.
///
/// Rust: `pipeline::PushPlacement.fields`, `pipeline::PlacedField`, `pipeline::PushLoc`
#[no_mangle]
pub unsafe extern "C" fn m2v_pipeline_get_push_field(
    pipeline: *const M2VPipeline,
    push_index: usize,
    index: usize,
    out: *mut M2VPushField,
) -> M2VStatus {
    let of = |pipeline: &M2VPipeline| {
        let push: &PushPlacement = item(&pipeline.interface().push, push_index, "push stage")?;
        push_field(item(&push.fields, index, "field")?)
    };
    // SAFETY: a pipeline and the caller's structure, by the header.
    unsafe { give(pipeline, out, of) }
}

/// The C form of `placed`.
fn push_field(placed: &PlacedField) -> Result<M2VPushField, Fault> {
    let (in_block, offset) = match placed.loc {
        PushLoc::Push { offset } => (false, offset),
        PushLoc::ArgumentTable { offset } => (true, offset),
        _ => return Err(Fault::Panic("a push field of an unknown place".to_owned())),
    };
    let mut given = M2VPushField {
        struct_size: 0,
        kind: push_field_kind(&placed.field),
        in_block,
        offset,
        size: placed.size,
        slot: M2VSlotRef::default(),
        index: M2V_NONE,
        sampled_type: 0,
        sampler_words: [0; 2],
        sampler_compares: false,
        sampler_integers: false,
    };
    match placed.field {
        PushField::SlotBindOffset(slot)
        | PushField::SlotGuestBase(slot)
        | PushField::SlotBounds(slot)
        | PushField::TextureLevels(slot)
        | PushField::TextureLevelBase(slot)
        | PushField::TextureWordBase(slot)
        | PushField::InstanceCount(slot)
        | PushField::TextureIntegerChannels(slot)
        | PushField::BicubicTexels(slot)
        | PushField::TextureRows(slot)
        | PushField::TexelBufferMemory(slot)
        | PushField::TextureSize(slot) => given.slot = M2VSlotRef::of(slot),
        PushField::VertexBufferStride(index) | PushField::StageInStride(index) => {
            given.index = index;
        }
        PushField::FetchedColor { color, texels } => {
            (given.index, given.sampled_type) = (color, sampled_type(&texels));
        }
        PushField::FetchedPlane { color } => given.index = color,
        PushField::ConstexprSampler(sampler) => {
            match sampler.sampler {
                SamplerRef::Constexpr(words) => given.sampler_words = words,
                SamplerRef::Slot(index) => given.index = index,
                _ => {}
            }
            (given.sampler_compares, given.sampler_integers) = (sampler.compare, sampler.integer);
        }
        _ => {}
    }
    Ok(given)
}

/// How many of Metal's argument slots the pipeline uses.
///
/// Rust: `pipeline::PipelineInterface.slots`
#[no_mangle]
pub unsafe extern "C" fn m2v_pipeline_slot_count(pipeline: *const M2VPipeline) -> usize {
    // SAFETY: a pipeline, by the header.
    unsafe { read(pipeline, 0, |pipeline| pipeline.slots.len()) }
}

/// Writes slot `index` at `out`, in the order of stage, class and Metal's index.
///
/// Rust: `pipeline::SlotInterface`, `pipeline::BufferSlot`, `pipeline::TextureSlot`,
/// `pipeline::SamplerSlot`
#[no_mangle]
pub unsafe extern "C" fn m2v_pipeline_get_slot(
    pipeline: *const M2VPipeline,
    index: usize,
    out: *mut M2VSlot,
) -> M2VStatus {
    let of = |pipeline: &M2VPipeline| {
        let (slot, holds) = item(&pipeline.slots, index, "slot")?;
        let mut given = M2VSlot {
            struct_size: 0,
            slot: M2VSlotRef::of(*slot),
            reads: false,
            writes: false,
            buffer_form: 0,
            buffer_kind: 0,
            attributes_alone: false,
            window_bounded: false,
            window_start: 0,
            window_size: 0,
            texture_type: 0,
            sampled_type: 0,
            samples: false,
            compares: false,
            storage: false,
            declared_format: false,
            rows: false,
        };
        match holds {
            SlotInterface::Buffer(buffer) => {
                let AccessSet { read, write, .. } = buffer.access;
                (given.reads, given.writes) = (read, write);
                given.buffer_form = buffer_form(&buffer.form);
                given.buffer_kind = buffer_kind(&buffer.kind);
                given.attributes_alone = buffer.attributes_alone;
                if let Window::Bounded { start, len } = buffer.window {
                    given.window_bounded = true;
                    (given.window_start, given.window_size) = (start, len);
                }
            }
            SlotInterface::Texture(texture) => {
                given.reads = texture.access.read || texture.access.sample;
                given.writes = texture.access.write;
                given.samples = texture.access.sample;
                given.texture_type = texture.texture_type.as_raw();
                given.sampled_type = sampled_type(&texture.sampled_type);
                given.compares = texture.depth_compare;
                given.storage = texture.storage;
                given.declared_format = texture.declared_format;
                given.rows = texture.rows;
            }
            SlotInterface::Sampler(sampler) => given.compares = sampler.compare,
            _ => {}
        }
        Ok(given)
    };
    // SAFETY: a pipeline and the caller's structure, by the header.
    unsafe { give(pipeline, out, of) }
}

/// How many facts the pipeline takes of the dispatch or draw that runs it.
///
/// Rust: `pipeline::ComputePipeline.dependencies`, `pipeline::RenderPipeline.dependencies`
#[no_mangle]
pub unsafe extern "C" fn m2v_pipeline_dependency_count(pipeline: *const M2VPipeline) -> usize {
    // SAFETY: a pipeline, by the header.
    unsafe { read(pipeline, 0, |pipeline| pipeline.dependencies().len()) }
}

/// Writes fact `index` at `out`.
///
/// Rust: `pipeline::RuntimeDependency.fact`, `pipeline::RuntimeFact`
#[no_mangle]
pub unsafe extern "C" fn m2v_pipeline_get_dependency(
    pipeline: *const M2VPipeline,
    index: usize,
    out: *mut M2VDependency,
) -> M2VStatus {
    let of = |pipeline: &M2VPipeline| {
        let dependency = item(pipeline.dependencies(), index, "dependency")?;
        Ok(dependency_of(&dependency.fact))
    };
    // SAFETY: a pipeline and the caller's structure, by the header.
    unsafe { give(pipeline, out, of) }
}

/// The C form of `fact`.
fn dependency_of(fact: &RuntimeFact) -> M2VDependency {
    const N: u32 = M2V_NONE;
    let (mut slot, mut of) = (M2VSlotRef::default(), 0);
    let size = |size: Option<[u32; 3]>, last| {
        let [x, y, z] = size.unwrap_or([N; 3]);
        [x, y, z, last]
    };
    let values = match *fact {
        RuntimeFact::ImageViewShape { slot: at }
        | RuntimeFact::StorageTextureNumericType { slot: at }
        | RuntimeFact::AccelerationStructureInstanceCount { slot: at } => {
            slot = M2VSlotRef::of(at);
            [N; 4]
        }
        RuntimeFact::AddressAlignment { slot: at, align } => {
            slot = M2VSlotRef::of(at);
            [align, N, N, N]
        }
        RuntimeFact::LocalSizeConstraint { multiple } => [multiple, N, N, N],
        RuntimeFact::SimdgroupEmulation {
            bytes_per_simdgroup,
            arena,
        } => [bytes_per_simdgroup, arena.unwrap_or(N), N, N],
        RuntimeFact::ImageblockSize { cell_bytes } => [cell_bytes, N, N, N],
        RuntimeFact::CallStackDepth { depth } => [depth, N, N, N],
        RuntimeFact::TileThreadgroup { tile_sized } => [u32::from(tile_sized), N, N, N],
        RuntimeFact::ObjectThreadgroupArena {
            static_bytes,
            payload,
        } => [static_bytes, payload.unwrap_or(N), N, N],
        RuntimeFact::PrivateArena { slot_bytes } => [slot_bytes, N, N, N],
        RuntimeFact::StencilValues { color } => [color, N, N, N],
        RuntimeFact::EncodedDispatch { size: of, threads } => size(of, u32::from(threads)),
        RuntimeFact::EncodedThreadgroupMemory { index, length }
        | RuntimeFact::EncodedObjectMemory { index, length } => {
            [index.unwrap_or(N), length.unwrap_or(N), N, N]
        }
        RuntimeFact::EncodedDraw {
            primitive_type,
            indexed,
        } => [
            primitive_type.map_or(N, u32::from),
            u32::from(indexed),
            N,
            N,
        ],
        RuntimeFact::EncodedMeshThreadgroup {
            stage: at,
            size: of_size,
        } => {
            of = stage(&at);
            size(of_size, N)
        }
        _ => [N; 4],
    };
    M2VDependency {
        struct_size: 0,
        kind: runtime_fact_kind(fact),
        slot,
        stage: of,
        values,
    }
}

/// Writes what the pipeline reaches beside its slots at `out`.
///
/// Rust: `pipeline::PipelineInterface.writes_memory`,
/// `pipeline::PipelineInterface.reaches_unbound_handles`,
/// `pipeline::PipelineInterface.reads_unbound_resources`,
/// `pipeline::PipelineInterface.writes_unbound_resources`,
/// `pipeline::PipelineInterface.writes_unbound_textures`,
/// `pipeline::PipelineInterface.unbound_storage_textures`,
/// `pipeline::PipelineInterface.reaches_command_buffers`,
/// `pipeline::PipelineInterface.handle_float_images`,
/// `pipeline::PipelineInterface.handle_float_writes`,
/// `pipeline::PipelineInterface.handle_texel_reads`,
/// `pipeline::PipelineInterface.handle_samplers`
#[no_mangle]
pub unsafe extern "C" fn m2v_pipeline_get_reach(
    pipeline: *const M2VPipeline,
    out: *mut M2VPipelineReach,
) -> M2VStatus {
    let of = |pipeline: &M2VPipeline| {
        let of = pipeline.interface();
        Ok(M2VPipelineReach {
            struct_size: 0,
            writes_memory: of.writes_memory,
            reaches_unbound: of.reaches_unbound_handles,
            reads_unbound: of.reads_unbound_resources,
            writes_unbound: of.writes_unbound_resources,
            writes_unbound_textures: of.writes_unbound_textures,
            unbound_storage_textures: of.unbound_storage_textures,
            reaches_command_buffers: of.reaches_command_buffers,
            handle_float_images: of.handle_float_images,
            handle_float_writes: of.handle_float_writes,
            handle_texel_reads: of.handle_texel_reads,
            handle_samplers: of.handle_samplers,
        })
    };
    // SAFETY: a pipeline and the caller's structure, by the header.
    unsafe { give(pipeline, out, of) }
}

/// Writes what only a compute pipeline answers at `out`; `M2VStatusInvalidArgument` of another kind.
///
/// Rust: `pipeline::ComputePipeline.metal_info`, `pipeline::ComputePipelineMetalInfo`,
/// `pipeline::ComputePipeline.buffers`, `pipeline::KernelBuffers`
#[no_mangle]
pub unsafe extern "C" fn m2v_pipeline_get_compute_info(
    pipeline: *const M2VPipeline,
    out: *mut M2VComputePipelineInfo,
) -> M2VStatus {
    let of = |pipeline: &M2VPipeline| {
        let Made::Compute(made) = &pipeline.made else {
            return Err(Fault::argument("the pipeline is no compute pipeline"));
        };
        let (info, buffers) = (&made.metal_info, &made.buffers);
        Ok(M2VComputePipelineInfo {
            struct_size: 0,
            max_total_threads_per_threadgroup: info.max_total_threads_per_threadgroup,
            metal_max_total_threads_per_threadgroup: info.metal_max_total_threads_per_threadgroup,
            thread_execution_width: info.thread_execution_width,
            static_threadgroup_memory_length: info.static_threadgroup_memory_length,
            support_indirect_command_buffers: info.support_indirect_command_buffers,
            buffers_read_only: buffers.read_only,
            buffers_written: buffers.written,
            buffers_reloaded: buffers.reloaded,
            loads_pointers: buffers.loaded_pointers,
        })
    };
    // SAFETY: a pipeline and the caller's structure, by the header.
    unsafe { give(pipeline, out, of) }
}

/// Destroys the pipeline. `NULL` is nothing.
#[no_mangle]
pub unsafe extern "C" fn m2v_pipeline_destroy(pipeline: *mut M2VPipeline) {
    // SAFETY: a pipeline not destroyed yet, by the header.
    unsafe { destroy(pipeline) }
}

/// Writes the value of every specialization constant a threadgroup of `width` by `height` by `depth`
/// threads decides to the `capacity` elements at `out`, and how many there are at `count`: for a
/// stage's constants of those keys, and of those alone. Each element's `id` is its constant's `id` in
/// stage `stage_index`; a key the stage does not declare is left out.
///
/// Rust: `pipeline::threadgroup_constants`
#[no_mangle]
pub unsafe extern "C" fn m2v_pipeline_get_threadgroup_constants(
    pipeline: *const M2VPipeline,
    stage_index: usize,
    width: u32,
    height: u32,
    depth: u32,
    out: *mut M2VSpecValue,
    capacity: usize,
    count: *mut usize,
) -> M2VStatus {
    let run = || {
        // SAFETY: a pipeline and the caller's number, by the header.
        let (pipeline, count) = unsafe { (seen(pipeline, "pipeline")?, changed(count, "count")?) };
        let module = item(pipeline.stages(), stage_index, "stage")?;
        let decided = threadgroup_constants([width, height, depth]);
        let mut values = Vec::with_capacity(decided.len());
        for constant in &module.specialization.constants {
            if let Some((_, value)) = decided.iter().find(|(key, _)| *key == constant.key) {
                values.push(M2VSpecValue {
                    id: constant.id,
                    value: *value,
                });
            }
        }
        *count = values.len();
        if capacity < values.len() {
            let words = format!("capacity is {capacity} of {} constants", values.len());
            return Err(Fault::argument(words));
        }
        if !values.is_empty() {
            // SAFETY: null or the caller's elements, by the header.
            let out = unsafe { changed(out, "out") }?;
            // SAFETY: `capacity` elements, by the header, at least as many.
            unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), out, values.len()) };
        }
        Ok(())
    };
    // SAFETY: no error object is asked for.
    unsafe { answer(std::ptr::null_mut(), run) }
}

/// Creates the words of a shader module whose specialization constants are the plain constants of
/// `values`, each of its default where `values` names it not: what the program makes its
/// `VkShaderModule` of, with no `VkSpecializationInfo`. The blob's bytes are 32-bit words, aligned.
///
/// Rust: `pipeline::specialize`
#[no_mangle]
pub unsafe extern "C" fn m2v_specialize(
    words: *const u32,
    word_count: usize,
    values: *const M2VSpecValue,
    value_count: usize,
    out: *mut *mut M2VBlob,
    error: *mut *mut M2VError,
) -> M2VStatus {
    let make = || {
        // SAFETY: both arrays, by the header.
        let (words, values) = unsafe {
            (
                slice(words, word_count, "words")?,
                slice(values, value_count, "values")?,
            )
        };
        let values: Vec<_> = values.iter().map(|value| (value.id, value.value)).collect();
        Ok(M2VBlob::of_words(specialize(words, &values)?))
    };
    // SAFETY: the caller's pointers, by the header.
    unsafe { create(out, error, make) }
}

/// Writes the 32 bytes of the push field `DispatchRegion` at `out`, for a dispatch whose first
/// threadgroup is `base`, of a grid of `threads` threads in threadgroups of `threads_per_threadgroup`:
/// each names three numbers, x to z. `nonuniform` is set where the threadgroups do not divide the
/// grid.
///
/// Rust: `pipeline::region_bytes`, `pipeline::nonuniform_region_bytes`
#[no_mangle]
pub unsafe extern "C" fn m2v_get_dispatch_region(
    base: *const u32,
    threads: *const u32,
    threads_per_threadgroup: *const u32,
    nonuniform: bool,
    out: *mut u8,
) -> M2VStatus {
    let run = || {
        // SAFETY: three numbers each, and 32 bytes, by the header.
        let (base, threads, size, out) = unsafe {
            (
                *seen(base.cast::<[u32; 3]>(), "base")?,
                *seen(threads.cast::<[u32; 3]>(), "threads")?,
                *seen(
                    threads_per_threadgroup.cast::<[u32; 3]>(),
                    "threads_per_threadgroup",
                )?,
                changed(out.cast::<[u8; 32]>(), "out")?,
            )
        };
        let bytes = match nonuniform {
            true => nonuniform_region_bytes(base, threads, size),
            false => region_bytes(base, threads, size),
        };
        *out = bytes.ok_or_else(|| {
            Fault::argument(format!(
                "a threadgroup of {size:?} threads has an axis out of 1 to 1024"
            ))
        })?;
        Ok(())
    };
    // SAFETY: no error object is asked for.
    unsafe { answer(std::ptr::null_mut(), run) }
}
