//! Pipeline states made of another by adding binary functions
//! (`newComputePipelineStateWithAdditionalBinaryFunctions:error:`,
//! `newRenderPipelineStateWithAdditionalBinaryFunctions:error:`).
//!
//! The runtime keeps the descriptor a state was made of. A state with functions added is the one
//! that descriptor makes with them behind its stage's `binary_functions`: compiled whole, its
//! tables' calls a switch over the old functions and the added ones. A stage's function handles are
//! numbered in the order of its lists, so a function the first state links has one handle word in
//! both.

use metal2vulkan::pipeline::{LinkedFunction, NumberedSampler, StageSource};

use crate::error::{AddedFunctionsCause, Error, Refusal};
use crate::pipeline::{compute_pipeline_state, ComputePipelineState};
use crate::render::{render_state_of, RenderPipelineState};

/// `MTLRenderPipelineFunctionsDescriptor`: the binary functions
/// [`RenderPipelineState::new_render_pipeline_state_with_additional_binary_functions`] adds to each
/// stage.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RenderPipelineFunctionsDescriptor {
    /// `vertexAdditionalBinaryFunctions`.
    pub vertex_additional_binary_functions: Vec<LinkedFunction>,
    /// `fragmentAdditionalBinaryFunctions`.
    pub fragment_additional_binary_functions: Vec<LinkedFunction>,
    /// `tileAdditionalBinaryFunctions`: added to nothing, as no state of the runtime has a tile
    /// function, and Metal makes a drawing state's addition to its tile stage alike.
    pub tile_additional_binary_functions: Vec<LinkedFunction>,
}

impl RenderPipelineFunctionsDescriptor {
    /// A descriptor that adds nothing.
    pub fn new() -> RenderPipelineFunctionsDescriptor {
        RenderPipelineFunctionsDescriptor::default()
    }
}

fn refused(cause: AddedFunctionsCause) -> Error {
    Error::Refused(Refusal::AddedFunctions { cause })
}

/// Adds `functions` to `stage`'s `binary_functions`.
///
/// Err: [`Refusal::AddedFunctions`].
fn add(stage: &mut StageSource, functions: &[LinkedFunction]) -> Result<(), Error> {
    if functions.is_empty() {
        return Ok(());
    }
    let StageSource::Function(stage) = stage else {
        return Err(refused(AddedFunctionsCause::CompiledStage));
    };
    if let Some(index) = functions.iter().position(|function| !function.precompiled) {
        return Err(refused(AddedFunctionsCause::NotPrecompiled { index }));
    }
    (stage.linked.binary_functions).extend(functions.iter().cloned());
    Ok(())
}

impl ComputePipelineState {
    /// `newComputePipelineStateWithAdditionalBinaryFunctions:error:`: a state of this one's
    /// descriptor whose kernel links `functions` in `binary_functions` too, behind the ones it
    /// links. This state stays as it is.
    ///
    /// The new state answers a handle for each function added
    /// ([`function_handle`](Self::function_handle)), and the handles this state answers for the
    /// others: one added that the kernel links already keeps its handle. Each function is one made
    /// compiled to a binary (`LinkedFunction::precompiled`), as Metal requires. Adding none makes a
    /// state alike. Metal's API validation asks for `supportAddingBinaryFunctions` in the
    /// descriptor, and plain Metal adds the functions without it, as this does.
    ///
    /// Metal links the binaries to the state it compiled. This compiles the kernel again with every
    /// function, in the time
    /// [`new_compute_pipeline_state`](crate::Device::new_compute_pipeline_state) takes, whose
    /// `sampler_ids` it takes for the samplers the new state numbers.
    ///
    /// Err: [`Refusal::AddedFunctions`] for a function that is not compiled to a binary and for a
    /// kernel the consumer compiled; as
    /// [`new_compute_pipeline_state`](crate::Device::new_compute_pipeline_state).
    pub fn new_compute_pipeline_state_with_additional_binary_functions(
        &self,
        functions: &[LinkedFunction],
        sampler_ids: impl FnOnce(&[NumberedSampler]) -> Result<Vec<u32>, Error>,
    ) -> Result<ComputePipelineState, Error> {
        let Some(descriptor) = self.inner.descriptor() else {
            return Err(refused(AddedFunctionsCause::CompiledStage));
        };
        let mut descriptor = descriptor.clone();
        descriptor.support_indirect_command_buffers = self.support_indirect_command_buffers();
        add(&mut descriptor.kernel, functions)?;
        compute_pipeline_state(self.inner.maker(), &descriptor, sampler_ids)
    }
}

impl RenderPipelineState {
    /// `newRenderPipelineStateWithAdditionalBinaryFunctions:error:`: a state of this one's
    /// descriptor whose vertex and fragment functions link the functions `added` names for each in
    /// `binary_functions` too, as
    /// [`ComputePipelineState::new_compute_pipeline_state_with_additional_binary_functions`] adds
    /// a kernel's. Functions named for a stage the state has no function of are added to nothing,
    /// whether they are compiled to a binary or not, and have no handle, as in Metal.
    ///
    /// Err: [`Refusal::AddedFunctions`] for a function that is not compiled to a binary, a stage
    /// the consumer compiled and a mesh state; as
    /// [`new_render_pipeline_state`](crate::Device::new_render_pipeline_state).
    pub fn new_render_pipeline_state_with_additional_binary_functions(
        &self,
        added: &RenderPipelineFunctionsDescriptor,
        sampler_ids: impl FnOnce(&[NumberedSampler]) -> Result<Vec<u32>, Error>,
    ) -> Result<RenderPipelineState, Error> {
        let Some(descriptor) = self.inner.descriptor() else {
            return Err(refused(AddedFunctionsCause::MeshState));
        };
        let mut descriptor = descriptor.clone();
        add(
            &mut descriptor.vertex,
            &added.vertex_additional_binary_functions,
        )?;
        if let Some(fragment) = &mut descriptor.fragment {
            add(fragment, &added.fragment_additional_binary_functions)?;
        }
        render_state_of(self.inner.maker(), &descriptor, sampler_ids)
    }
}
