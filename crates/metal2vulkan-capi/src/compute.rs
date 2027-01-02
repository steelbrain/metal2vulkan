//! The descriptors of a function and of a compute pipeline.

use translator::library::FunctionConstantValues;
use translator::metal::{AttributeFormat, IndexType, Mutability, StepFunction};
use translator::pipeline::{
    ComputePipelineDescriptor, FunctionDescriptor, LinkedFunction, StageInputAttributeDescriptor,
    StageInputDescriptor, StageInputLayoutDescriptor, StageSource,
};

use crate::border::{answer, changed, create, seen, slice, take, M2VString, Sized32};
use crate::budget::{budget_of, M2VBudget};
use crate::device::M2VDevice;
use crate::error::{Fault, M2VError, M2V_NONE};
use crate::library::{M2VFunction, M2VFunctionConstantValues};
use crate::numbers::{
    M2VAttributeFormat, M2VIndexType, M2VLinkedList, M2VMutability, M2VStatus, M2VStepFunction,
    M2V_LINKED_LIST_BINARY_FUNCTIONS, M2V_LINKED_LIST_FUNCTIONS, M2V_LINKED_LIST_GROUP,
    M2V_LINKED_LIST_PRIVATE_FUNCTIONS,
};
use crate::pipeline::M2VPipeline;

/// A function linked to a pipeline's stage (`MTLLinkedFunctions`), for a function table or a call.
/// Zeros but `function` are one of `functions` without constant values.
///
/// Rust: `pipeline::LinkedFunction`, `pipeline::LinkedFunctions.functions`,
/// `pipeline::LinkedFunctions.binary_functions`, `pipeline::LinkedFunctions.private_functions`,
/// `pipeline::LinkedList`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VLinkedFunction {
    pub list: M2VLinkedList,
    /// The group's name, of `M2VLinkedListGroup`.
    /// Rust: `pipeline::LinkedFunctions.groups`
    pub group: M2VString,
    pub function: *const M2VFunction,
    /// The values it is specialized with, or `NULL`.
    pub constants: *const M2VFunctionConstantValues,
    /// `MTLFunctionDescriptor.specializedName`, empty for none.
    pub specialized_name: M2VString,
    /// It was made with `MTLFunctionOptionCompileToBinary`.
    pub precompiled: bool,
}

/// A function and the constant values it is specialized with (`MTLFunctionDescriptor`).
///
/// Rust: `pipeline::FunctionDescriptor`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VFunctionDescriptor {
    pub struct_size: u32,
    pub function: *const M2VFunction,
    /// The values, as `newFunctionWithName:constantValues:error:` takes them, or `NULL`, as
    /// `newFunctionWithName:` has none.
    pub constants: *const M2VFunctionConstantValues,
    /// The functions of the pipeline descriptor's `linkedFunctions` for this stage, each of its list
    /// in order.
    /// Rust: `pipeline::FunctionDescriptor.linked`
    pub linked_functions: *const M2VLinkedFunction,
    pub linked_function_count: usize,
}

// SAFETY: `repr(C)`, the size first; zeros are null pointers.
unsafe impl Sized32 for M2VFunctionDescriptor {}

/// How the program promises to use the buffer at an index (`MTLPipelineBufferDescriptor`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VBufferMutability {
    pub index: u32,
    pub mutability: M2VMutability,
}

/// How a kernel fetches the `[[stage_in]]` attribute of an index (`MTLAttributeDescriptor`).
///
/// Rust: `pipeline::StageInputAttributeDescriptor`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VStageInputAttribute {
    /// `[[attribute(index)]]`.
    pub index: u32,
    pub format: M2VAttributeFormat,
    pub offset: u32,
    pub buffer_index: u32,
}

/// How a kernel steps through the buffer of an index (`MTLBufferLayoutDescriptor`).
///
/// Rust: `pipeline::StageInputLayoutDescriptor`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VStageInputLayout {
    /// The buffer's index.
    pub index: u32,
    /// Bytes from one element to the next; `M2V_NONE` for `MTLBufferLayoutStrideDynamic`.
    pub stride: u32,
    pub step_function: M2VStepFunction,
    pub step_rate: u32,
}

/// A compute pipeline (`MTLComputePipelineDescriptor`). All zeros but `struct_size` and `kernel` are
/// Metal's defaults. A call reads it and what it points to, and keeps nothing of them.
///
/// Rust: `pipeline::ComputePipelineDescriptor`
#[repr(C)]
#[derive(Clone, Copy)]
pub struct M2VComputePipelineDescriptor {
    pub struct_size: u32,
    /// `maxTotalThreadsPerThreadgroup`, 0 for the device's.
    pub max_total_threads_per_threadgroup: u32,
    /// `computeFunction`.
    pub kernel: *const M2VFunctionDescriptor,
    /// `requiredThreadsPerThreadgroup`, all 0 for none.
    pub required_threads_per_threadgroup: [u32; 3],
    /// `maxCallStackDepth`, 0 for Metal's default, 1.
    pub max_call_stack_depth: u32,
    /// `threadGroupSizeIsMultipleOfThreadExecutionWidth`.
    pub threadgroup_size_is_multiple_of_execution_width: bool,
    /// `supportIndirectCommandBuffers`.
    pub support_indirect_command_buffers: bool,
    /// `supportAddingBinaryFunctions`.
    pub support_adding_binary_functions: bool,
    /// `needsCustomBorderColorSamplers`, which Metal does not document: it changes nothing a kernel
    /// does.
    pub needs_custom_border_color_samplers: bool,
    /// The kernel is one of Apple's OpenCL compiler's.
    /// Rust: `pipeline::ComputePipelineDescriptor.open_cl_mode_enabled`
    pub open_cl_mode: bool,
    /// `buffers`: those of another mutability than the default.
    pub buffers: *const M2VBufferMutability,
    pub buffer_count: usize,
    /// `stageInputDescriptor`'s attributes; with no attribute and no layout there is none.
    /// Rust: `pipeline::ComputePipelineDescriptor.stage_input`,
    /// `pipeline::StageInputDescriptor.attributes`
    pub stage_input_attributes: *const M2VStageInputAttribute,
    pub stage_input_attribute_count: usize,
    /// Rust: `pipeline::StageInputDescriptor.layouts`
    pub stage_input_layouts: *const M2VStageInputLayout,
    pub stage_input_layout_count: usize,
    /// `stageInputDescriptor.indexType`.
    /// Rust: `pipeline::StageInputDescriptor.index_type`
    pub stage_input_index_type: M2VIndexType,
    /// `stageInputDescriptor.indexBufferIndex`.
    /// Rust: `pipeline::StageInputDescriptor.index_buffer_index`
    pub stage_input_index_buffer_index: u32,
}

// SAFETY: `repr(C)`, the size first; zeros are numbers, false and null pointers.
unsafe impl Sized32 for M2VComputePipelineDescriptor {}

/// Translates a compute pipeline. Any number of threads may translate with one device at once.
///
/// Metal: `newComputePipelineStateWithDescriptor:options:reflection:error:`
/// Rust: `device::Device::compile_compute_pipeline`
#[no_mangle]
pub unsafe extern "C" fn m2v_device_create_compute_pipeline(
    device: *const M2VDevice,
    descriptor: *const M2VComputePipelineDescriptor,
    budget: *const M2VBudget,
    out: *mut *mut M2VPipeline,
    error: *mut *mut M2VError,
) -> M2VStatus {
    let make = || {
        // SAFETY: the caller's objects and structures, by the header.
        let (budget, device, descriptor) = unsafe {
            (
                budget_of(budget)?,
                seen(device, "device")?,
                descriptor_of(descriptor)?,
            )
        };
        let made = device
            .device
            .compile_compute_pipeline(&descriptor, &budget)?;
        Ok(M2VPipeline::compute(made))
    };
    // SAFETY: the caller's pointers, by the header.
    unsafe { create(out, error, make) }
}

/// Writes the 32 bytes of the key the pipeline of `descriptor` has at `key`, translating nothing: the
/// name to store its artifact under, and to look for it by.
///
/// Rust: `device::Device::compute_pipeline_key`
#[no_mangle]
pub unsafe extern "C" fn m2v_device_get_compute_pipeline_key(
    device: *const M2VDevice,
    descriptor: *const M2VComputePipelineDescriptor,
    key: *mut u8,
    error: *mut *mut M2VError,
) -> M2VStatus {
    let run = || {
        // SAFETY: the caller's objects and structures, and 32 bytes, by the header.
        let (device, descriptor, key) = unsafe {
            (
                seen(device, "device")?,
                descriptor_of(descriptor)?,
                changed(key.cast::<[u8; 32]>(), "key")?,
            )
        };
        *key = *device.device.compute_pipeline_key(&descriptor).digest();
        Ok(())
    };
    // SAFETY: the caller's pointer, by the header.
    unsafe { answer(error, run) }
}

/// The Rust form of the function descriptor at `descriptor`.
///
/// # Safety
///
/// `descriptor` is null or a caller's structure, its objects null or alive.
pub(crate) unsafe fn function_of(
    descriptor: *const M2VFunctionDescriptor,
    what: &str,
) -> Result<FunctionDescriptor, Fault> {
    // SAFETY: by the caller.
    let descriptor = unsafe { take(descriptor, what) }?;
    // SAFETY: by the caller.
    let function = unsafe { seen(descriptor.function, &format!("{what}'s function")) }?;
    let mut of = FunctionDescriptor::new(function.function.clone());
    // SAFETY: by the caller.
    if let Some(constants) = unsafe { descriptor.constants.as_ref() } {
        of.constants = FunctionConstantValues::clone(&constants.values);
        of.specialized = true;
    }
    // SAFETY: by the caller, its array.
    let linked = unsafe {
        slice(
            descriptor.linked_functions,
            descriptor.linked_function_count,
            "linked_functions",
        )
    }?;
    for given in linked {
        // SAFETY: by the caller.
        let function = unsafe { seen(given.function, "a linked function") }?;
        let mut to = LinkedFunction::new(function.function.clone());
        // SAFETY: by the caller.
        if let Some(constants) = unsafe { given.constants.as_ref() } {
            to.constants = FunctionConstantValues::clone(&constants.values);
            to.specialized = true;
        }
        // SAFETY: by the caller, text both.
        let (name, group) = unsafe {
            (
                given.specialized_name.read("specialized_name")?,
                given.group.read("group")?,
            )
        };
        to.specialized_name = (!name.is_empty()).then(|| name.to_owned());
        to.precompiled = given.precompiled;
        let lists = &mut of.linked;
        match given.list {
            M2V_LINKED_LIST_FUNCTIONS => &mut lists.functions,
            M2V_LINKED_LIST_BINARY_FUNCTIONS => &mut lists.binary_functions,
            M2V_LINKED_LIST_PRIVATE_FUNCTIONS => &mut lists.private_functions,
            M2V_LINKED_LIST_GROUP => lists.groups.entry(group.to_owned()).or_default(),
            list => {
                return Err(Fault::argument(format!(
                    "no list of linked functions is {list}"
                )))
            }
        }
        .push(to);
    }
    Ok(of)
}

/// The Rust form of the descriptor at `descriptor`.
///
/// # Safety
///
/// `descriptor` is null or a caller's structure, what it points to null or alive.
unsafe fn descriptor_of(
    descriptor: *const M2VComputePipelineDescriptor,
) -> Result<ComputePipelineDescriptor, Fault> {
    // SAFETY: by the caller.
    let given = unsafe { take(descriptor, "descriptor") }?;
    // SAFETY: by the caller.
    let kernel = unsafe { function_of(given.kernel, "kernel") }?;
    let mut of = ComputePipelineDescriptor::new(StageSource::Function(kernel));
    let most = given.max_total_threads_per_threadgroup;
    of.max_total_threads_per_threadgroup = (most != 0).then_some(most);
    let required = given.required_threads_per_threadgroup;
    of.required_threads_per_threadgroup = (required != [0; 3]).then_some(required);
    if given.max_call_stack_depth != 0 {
        of.max_call_stack_depth = given.max_call_stack_depth;
    }
    of.threadgroup_size_is_multiple_of_execution_width =
        given.threadgroup_size_is_multiple_of_execution_width;
    of.support_indirect_command_buffers = given.support_indirect_command_buffers;
    of.support_adding_binary_functions = given.support_adding_binary_functions;
    of.needs_custom_border_color_samplers = given.needs_custom_border_color_samplers;
    of.open_cl_mode_enabled = given.open_cl_mode;
    // SAFETY: by the caller, its arrays.
    let (buffers, attributes, layouts) = unsafe {
        (
            slice(given.buffers, given.buffer_count, "buffers")?,
            slice(
                given.stage_input_attributes,
                given.stage_input_attribute_count,
                "stage_input_attributes",
            )?,
            slice(
                given.stage_input_layouts,
                given.stage_input_layout_count,
                "stage_input_layouts",
            )?,
        )
    };
    for buffer in buffers {
        let mutability = Mutability::try_from(buffer.mutability)?;
        of.buffers.insert(buffer.index, mutability);
    }
    if !(attributes.is_empty() && layouts.is_empty()) {
        let mut stage_input = StageInputDescriptor::new();
        stage_input.index_type = IndexType::try_from(given.stage_input_index_type)?;
        stage_input.index_buffer_index = given.stage_input_index_buffer_index;
        for attribute in attributes {
            let format = AttributeFormat::try_from(attribute.format)?;
            let fetch = StageInputAttributeDescriptor::new(
                format,
                attribute.offset,
                attribute.buffer_index,
            );
            stage_input.attributes.insert(attribute.index, fetch);
        }
        for layout in layouts {
            let stride = (layout.stride != M2V_NONE).then_some(layout.stride);
            let mut steps = StageInputLayoutDescriptor::new(stride);
            steps.step_function = StepFunction::try_from(layout.step_function)?;
            steps.step_rate = layout.step_rate;
            stage_input.layouts.insert(layout.index, steps);
        }
        of.stage_input = Some(stage_input);
    }
    Ok(of)
}
