//! `PipelineLayout`: the complete, dense, collision-free layout of a pipeline.
//!
//! Link assigns binding numbers; the layout lists exactly the statically used descriptors of every
//! stage, so no hole sits under a used binding and no Metal argument table collides with another.
//! Set 0 holds every per-slot and synthetic binding; set 1 exists only for the handle heap.

use crate::pipeline::sym::{AccelerationStructureLevel, SlotRef, Stage, SyntheticBinding};
use crate::vk;

/// A pipeline layout as plain data.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PipelineLayout {
    /// Set 0 (always) and set 1 (only for the handle heap), in set order.
    pub sets: Vec<DescriptorSetLayout>,
    /// One range per stage that has push fields, over the bytes its fields take.
    pub push_constants: Vec<PushConstantRange>,
}

/// One descriptor set of a [`PipelineLayout`].
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DescriptorSetLayout {
    pub set: u32,
    /// Dense bindings `0..n`, in binding order.
    pub bindings: Vec<DescriptorBinding>,
    /// `UPDATE_AFTER_BIND_POOL` for the heap set; empty for set 0.
    pub flags: vk::DescriptorSetLayoutCreateFlags,
}

/// One binding of a [`DescriptorSetLayout`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DescriptorBinding {
    pub binding: u32,
    pub ty: vk::DescriptorType,
    /// Array size; for a heap array, the profile's update-after-bind maximum.
    pub count: u32,
    /// Exactly the stages that statically use the binding.
    pub stages: vk::ShaderStageFlags,
    /// What feeds the binding.
    pub source: BindingSource,
    /// Binding flags (`PARTIALLY_BOUND`, `UPDATE_AFTER_BIND`, `VARIABLE_DESCRIPTOR_COUNT`).
    pub flags: vk::DescriptorBindingFlags,
    /// The most variables one stage's entry point uses at the binding (those its `OpEntryPoint`
    /// lists): a function that reaches a buffer through several types uses a variable of each
    /// type at the buffer's binding (each `Aliased` where it is writable). 0 where only a stage
    /// the pipeline adds at its creation uses it (a tessellation pipeline's control stage), whose
    /// module the layout does not see, or no stage uses it. A
    /// translator from SPIR-V to another language may handle a binding of several variables
    /// apart: MoltenVK 1.4.1's SPIRV-Cross writes Metal that does not compile for a dynamic buffer
    /// binding of more than one.
    #[cfg_attr(feature = "serde", serde(default))]
    pub variables: u32,
}

/// What feeds a [`DescriptorBinding`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BindingSource {
    /// A Metal `[[buffer(n)]]` slot.
    Buffer(SlotRef),
    /// A binding the translator adds for one stage (argument table, root or handle table,
    /// constant blob).
    Synthetic {
        stage: Stage,
        binding: SyntheticBinding,
    },
    /// An array of the identity domains' set 1: binding 0 the sampled images, binding 1 the
    /// storage images, element `i` the texture whose resource ID holds index `i`
    /// (`docs/RESOURCE-ID.md`). The consumer writes an element as it makes a texture, for every
    /// pipeline at once.
    IdentityArray,
    /// The acceleration structure bound at a Metal `[[buffer(n)]]` slot, bound as a top-level
    /// structure: a primitive-level one through a one-instance top-level structure with the
    /// identity transform, mask `0xFF`, and instance index and user id 0.
    AccelerationStructure {
        slot: SlotRef,
        level: AccelerationStructureLevel,
    },
    /// A tile function's color attachment of this color index, bound as a storage image.
    TileAttachment(u32),
    /// The input attachment of this colour index: the render pass object's input attachment `c`,
    /// colour attachment `c` of the pass, through the view the pass renders
    /// (`VariantKey::input_attachments`).
    InputAttachment(u32),
}

/// One push-constant range of a [`PipelineLayout`]: a stage's fixed window (vertex `[0, 64)`,
/// fragment `[64, 128)`, compute `[0, 128)`), trimmed to the fields the stage uses.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PushConstantRange {
    pub stages: vk::ShaderStageFlags,
    pub offset: u32,
    pub size: u32,
}
