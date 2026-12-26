//! Metal's side of the calls of [`crate::consumers_calls`] on the values a program fills and on the
//! names it gives: descriptors set by whole objects and reset, what each type of a reflection says
//! it is, and the labels of a fence and a depth-stencil state.

use super::consumers_calls::{made, some};
use super::MetalSide;
use crate::api_probes::Facts;
use crate::case::Answer;
use crate::consumers_calls::{KINDS, TELLS_ITS_CONSTANT, WORDS};
use crate::transcript::Value;
use objc2::msg_send;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLAttributeDescriptor, MTLAttributeDescriptorArray, MTLAttributeFormat, MTLBinding,
    MTLBufferBinding, MTLBufferLayoutDescriptor, MTLBufferLayoutDescriptorArray,
    MTLComputePipelineDescriptor, MTLDataType, MTLDepthStencilDescriptor, MTLDepthStencilState,
    MTLDevice, MTLFence, MTLFunctionConstantValues, MTLIndexType, MTLLibrary, MTLMutability,
    MTLPipelineBufferDescriptor, MTLPipelineOption, MTLStageInputOutputDescriptor, MTLStepFunction,
    MTLStructType, MTLType,
};
use std::ptr::NonNull;

/// The slot each array is set at, one its descriptor names nowhere else.
const SLOT: usize = 3;

/// `values` with the constant 0 set to `word`.
fn set(values: &MTLFunctionConstantValues, word: u32) {
    // SAFETY: the word outlives the call, and is of the type the call states.
    unsafe {
        values.setConstantValue_type_atIndex(NonNull::from(&word).cast(), MTLDataType::UInt, 0);
    }
}

/// What `attributes` answers of [`SLOT`].
fn attribute(facts: Facts, name: &str, attributes: &MTLAttributeDescriptorArray) -> Facts {
    // SAFETY: the slot is below the 31 the array has.
    let slot = unsafe { attributes.objectAtIndexedSubscript(SLOT) };
    facts
        .count(format!("{name}/format"), slot.format().0 as u64)
        .count(format!("{name}/offset"), slot.offset() as u64)
        .count(format!("{name}/buffer"), slot.bufferIndex() as u64)
}

/// What `layouts` answers of [`SLOT`].
fn layout(facts: Facts, name: &str, layouts: &MTLBufferLayoutDescriptorArray) -> Facts {
    // SAFETY: the slot is below the 31 the array has.
    let slot = unsafe { layouts.objectAtIndexedSubscript(SLOT) };
    facts
        .count(format!("{name}/stride"), slot.stride() as u64)
        .count(format!("{name}/step"), slot.stepFunction().0 as u64)
        .count(format!("{name}/rate"), slot.stepRate() as u64)
}

impl MetalSide {
    /// [`crate::consumers_calls::ConsumersCall::DescriptorObjects`].
    pub(super) fn descriptor_objects(&self) -> Answer<Facts> {
        let facts = self.constants_reset(Facts::new())?;
        let descriptor = MTLStageInputOutputDescriptor::stageInputOutputDescriptor();
        let (attributes, layouts) = (descriptor.attributes(), descriptor.layouts());
        let told = |facts, name: &str| {
            let facts = attribute(facts, &format!("stage-in/{name}/attribute"), &attributes);
            layout(facts, &format!("stage-in/{name}/layout"), &layouts)
                .count(
                    format!("stage-in/{name}/index-type"),
                    descriptor.indexType().0 as u64,
                )
                .count(
                    format!("stage-in/{name}/index-buffer"),
                    descriptor.indexBufferIndex() as u64,
                )
        };
        let mut facts = told(facts, "as-made");

        let held = MTLAttributeDescriptor::new();
        held.setFormat(MTLAttributeFormat::Float3);
        held.setOffset(4);
        let step = MTLBufferLayoutDescriptor::new();
        step.setStride(24);
        step.setStepFunction(MTLStepFunction::ThreadPositionInGridY);
        step.setStepRate(5);
        descriptor.setIndexType(MTLIndexType::UInt32);
        // SAFETY: every index is below the 31 each array has.
        unsafe {
            held.setBufferIndex(7);
            descriptor.setIndexBufferIndex(9);
            attributes.setObject_atIndexedSubscript(Some(&held), SLOT);
            layouts.setObject_atIndexedSubscript(Some(&step), SLOT);
        }
        facts = told(facts, "set");
        // The object the program keeps, changed behind the call.
        held.setOffset(12);
        step.setStride(48);
        facts = told(facts, "object-changed");
        // SAFETY: as above.
        unsafe {
            attributes.setObject_atIndexedSubscript(None, SLOT);
            layouts.setObject_atIndexedSubscript(None, SLOT);
        }
        facts = told(facts, "nil");
        // SAFETY: as above.
        unsafe {
            attributes.setObject_atIndexedSubscript(Some(&held), SLOT);
            layouts.setObject_atIndexedSubscript(Some(&step), SLOT);
        }
        descriptor.reset();
        facts = told(facts, "reset");

        let buffers = MTLComputePipelineDescriptor::new().buffers();
        // SAFETY: the slot is below the 31 the array has.
        let mutability = || {
            unsafe { buffers.objectAtIndexedSubscript(SLOT) }
                .mutability()
                .0 as u64
        };
        let held = MTLPipelineBufferDescriptor::new();
        held.setMutability(MTLMutability::Immutable);
        facts = facts.count("buffers/as-made", mutability());
        // SAFETY: as above.
        unsafe { buffers.setObject_atIndexedSubscript(Some(&held), SLOT) };
        facts = facts.count("buffers/set", mutability());
        held.setMutability(MTLMutability::Mutable);
        facts = facts.count("buffers/object-changed", mutability());
        // SAFETY: as above.
        unsafe { buffers.setObject_atIndexedSubscript(None, SLOT) };
        facts = facts.count("buffers/nil", mutability());
        self.kinds(facts)
    }

    /// What a kernel tells of a constant whose values were set, reset and set again.
    fn constants_reset(&self, mut facts: Facts) -> Answer<Facts> {
        let library = made(self.compiled(TELLS_ITS_CONSTANT), "NewLibrary")?;
        let values = MTLFunctionConstantValues::new();
        for name in ["set", "reset", "set-again"] {
            match name {
                "set" => set(&values, 5),
                "reset" => values.reset(),
                _ => set(&values, 9),
            }
            let function = made(
                library.newFunctionWithName_constantValues_error(
                    &NSString::from_str("cc_tells"),
                    &values,
                ),
                "NewFunction",
            )?;
            let descriptor = MTLComputePipelineDescriptor::new();
            descriptor.setComputeFunction(Some(&function));
            let (status, words) = self.written_with(&descriptor, WORDS as u32)?;
            facts = facts
                .value(format!("constants/{name}/status"), status.value())
                .bytes(format!("constants/{name}/words"), words);
        }
        Ok(facts)
    }

    /// What each type of a kernel's argument says it is, from the struct down.
    fn kinds(&self, facts: Facts) -> Answer<Facts> {
        let library = made(self.compiled(KINDS), "NewLibrary")?;
        let kernel = some(
            library.newFunctionWithName(&NSString::from_str("cc_kinds")),
            "NewFunction",
        )?;
        let mut reflection = None;
        // SAFETY: the function is of this device's library, and `reflection` is this call's own
        // out-parameter.
        let state = unsafe {
            (self.device).newComputePipelineStateWithFunction_options_reflection_error(
                &kernel,
                MTLPipelineOption::BindingInfo | MTLPipelineOption::BufferTypeInfo,
                Some(&mut reflection),
            )
        };
        made(state, "NewComputePipelineState")?;
        let bindings = some(reflection, "Reflection")?.bindings();
        let held = some(
            (0..bindings.count())
                .map(|at| bindings.objectAtIndex(at))
                .find(|binding| binding.name().to_string() == "held"),
            "bindings",
        )?;
        // SAFETY: `held` is a buffer of the kernel, whose binding is an `MTLBufferBinding`.
        let held: Retained<ProtocolObject<dyn MTLBufferBinding>> =
            unsafe { Retained::cast_unchecked(held) };
        let whole = some(held.bufferStructType(), "bufferStructType")?;
        Ok(members(facts, "types/held", &whole))
    }

    /// [`crate::consumers_calls::ConsumersCall::ObjectNames`].
    pub(super) fn object_names(&self) -> Answer<Facts> {
        let text = |label: Option<Retained<NSString>>| match label {
            Some(label) => Value::Lines(vec![label.to_string()]),
            None => Value::Absent,
        };
        let device = self.device.registryID();
        let fence = some(self.device.newFence(), "NewFence")?;
        let mut facts = Facts::new()
            .truth("fence/of-the-device", fence.device().registryID() == device)
            .value("fence/label-as-made", text(fence.label()));
        fence.setLabel(Some(&NSString::from_str("a fence")));
        facts = facts.value("fence/label-set", text(fence.label()));
        fence.setLabel(None);
        facts = facts.value("fence/label-nil", text(fence.label()));
        for name in ["", "a state"] {
            let descriptor = MTLDepthStencilDescriptor::new();
            let at = match name {
                "" => "depth-state/unnamed",
                _ => {
                    descriptor.setLabel(Some(&NSString::from_str(name)));
                    "depth-state/named"
                }
            };
            let state = some(
                self.device.newDepthStencilStateWithDescriptor(&descriptor),
                "NewDepthStencilState",
            )?;
            facts = facts
                .truth(
                    format!("{at}/of-the-device"),
                    state.device().registryID() == device,
                )
                .value(format!("{at}/label"), text(state.label()));
        }
        // SAFETY: every device answers its feature queries, each of no argument and a BOOL.
        let positions: bool =
            unsafe { msg_send![&*self.device, areProgrammableSamplePositionsSupported] };
        Ok(facts.truth("device/programmable-sample-positions", positions))
    }
}

/// `of`'s own data type at `name`, and its members' under it.
pub(super) fn members(facts: Facts, name: &str, of: &MTLStructType) -> Facts {
    let mut facts = kind(facts, name, of);
    let members = of.members();
    for at in 0..members.count() {
        let member = members.objectAtIndex(at);
        let name = format!("{name}/{}", member.name());
        if let Some(of) = member.structType() {
            facts = self::members(facts, &name, &of);
        }
        if let Some(of) = member.arrayType() {
            facts = kind(facts, &name, &of);
            if let Some(element) = of.elementStructType() {
                facts = self::members(facts, &format!("{name}/element"), &element);
            }
        }
        if let Some(of) = member.pointerType() {
            facts = kind(facts, &name, &of);
        }
        if let Some(of) = member.textureReferenceType() {
            facts = kind(facts, &name, &of);
        }
    }
    facts
}

/// The data type `of` answers, asked of it as the `MTLType` it is.
fn kind(facts: Facts, name: &str, of: &MTLType) -> Facts {
    facts.count(name.to_owned(), of.dataType().0 as u64)
}
