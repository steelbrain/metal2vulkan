//! Metal's side of the probes of [`crate::program_probes`] over descriptors made in more than one
//! step and over a heap's bytes under resources of several kinds.

use super::api_probes::{run, words_dispatch, words_of, Buffer, CommandBuffer, Compute};
use super::resource_probes::{bind_texels, of_the_heap, word_texture};
use super::{command_buffer_of, compute_encoder, new_queue, size, MetalSide};
use crate::api_probes::{ramp, Facts};
use crate::case::{Answer, Failure, Handle};
use crate::program_probes::{
    aliased, staged_words, AFTER_RESET, BEFORE_RESET, EACH, LAYERS, ROUNDS, ROUND_WORDS, ROW_BYTES,
    STAGED, STAGED_ADDED, WORDS,
};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLAttributeDescriptor, MTLAttributeFormat, MTLBarrierScope, MTLBuffer,
    MTLBufferLayoutDescriptor, MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder,
    MTLComputePipelineDescriptor, MTLComputePipelineState, MTLDataType, MTLDevice,
    MTLFunctionConstantValues, MTLHazardTrackingMode, MTLHeap, MTLLibrary, MTLLoadAction,
    MTLMutability, MTLPipelineBufferDescriptor, MTLPipelineOption, MTLPixelFormat,
    MTLPrimitiveType, MTLRenderCommandEncoder, MTLRenderPassDescriptor,
    MTLRenderPipelineDescriptor, MTLRenderStages, MTLStageInputOutputDescriptor, MTLStepFunction,
    MTLStoreAction, MTLTexture, MTLTextureDescriptor, MTLTextureType, MTLTextureUsage,
};
use std::ptr::NonNull;

type Texture = Retained<ProtocolObject<dyn MTLTexture>>;

/// `words` as the bytes `setBytes:` copies.
fn bytes_of(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// `word` set as the constant at `index`.
fn constant(values: &MTLFunctionConstantValues, word: &u32, index: usize) {
    // SAFETY: the call copies the four bytes of a `uint`.
    unsafe {
        values.setConstantValue_type_atIndex(NonNull::from(word).cast(), MTLDataType::UInt, index);
    }
}

/// The stage inputs of the probe: attributes and layouts first set in place, all of them reset, and
/// then given whole, a descriptor an index.
fn stage_inputs() -> Retained<MTLStageInputOutputDescriptor> {
    let descriptor = MTLStageInputOutputDescriptor::stageInputOutputDescriptor();
    let (attributes, layouts) = (descriptor.attributes(), descriptor.layouts());
    // SAFETY: every index is inside the descriptor's arrays, and every buffer index is one the
    // probe binds.
    unsafe {
        let first = attributes.objectAtIndexedSubscript(0);
        first.setFormat(MTLAttributeFormat::Float3);
        first.setOffset(32);
        first.setBufferIndex(5);
        let last = attributes.objectAtIndexedSubscript(4);
        last.setFormat(MTLAttributeFormat::Float4);
        last.setBufferIndex(6);
        layouts.objectAtIndexedSubscript(5).setStride(64);
    }
    descriptor.reset();
    let (attributes, layouts) = (descriptor.attributes(), descriptor.layouts());
    for (index, format, offset, buffer) in [
        (0, MTLAttributeFormat::UInt2, 4, 1),
        (1, MTLAttributeFormat::UInt, 0, 2),
    ] {
        let attribute = MTLAttributeDescriptor::new();
        attribute.setFormat(format);
        attribute.setOffset(offset);
        // SAFETY: as above.
        unsafe {
            attribute.setBufferIndex(buffer);
            attributes.setObject_atIndexedSubscript(Some(&attribute), index);
        }
    }
    for (buffer, stride) in [(1, 16), (2, 4)] {
        let layout = MTLBufferLayoutDescriptor::new();
        layout.setStride(stride);
        layout.setStepFunction(MTLStepFunction::ThreadPositionInGridX);
        // SAFETY: as above.
        unsafe { layouts.setObject_atIndexedSubscript(Some(&layout), buffer) };
    }
    descriptor
}

impl MetalSide {
    /// The state `descriptor` describes.
    fn state_described(&self, descriptor: &MTLComputePipelineDescriptor) -> Answer<Compute> {
        (self.device)
            .newComputePipelineStateWithDescriptor_options_reflection_error(
                descriptor,
                MTLPipelineOption::None,
                None,
            )
            .map_err(|error| Failure::named("NewComputePipelineState", error.to_string()))
    }

    /// [`ProgramProbe::ResetDescriptors`](crate::program_probes::ProgramProbe::ResetDescriptors).
    pub(super) fn reset_descriptors(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let values = MTLFunctionConstantValues::new();
        for (index, word) in BEFORE_RESET.iter().enumerate() {
            constant(&values, word, index);
        }
        values.reset();
        constant(&values, &AFTER_RESET, 1);
        let function = (self.held_library(library)?)
            .newFunctionWithName_constantValues_error(&NSString::from_str("apf_constants"), &values)
            .map_err(|error| Failure::named("NewFunction", error.to_string()))?;
        let constants = (self.device)
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|error| Failure::named("NewComputePipelineState", error.to_string()))?;
        let descriptor = MTLComputePipelineDescriptor::new();
        descriptor.setComputeFunction(Some(&*self.function_of(library, "apf_staged")?));
        descriptor.setStageInputDescriptor(Some(&stage_inputs()));
        let immutable = MTLPipelineBufferDescriptor::new();
        immutable.setMutability(MTLMutability::Immutable);
        // SAFETY: slot 3 is inside the fixed-size array every descriptor holds.
        unsafe {
            (descriptor.buffers()).setObject_atIndexedSubscript(Some(&immutable), 3);
        }
        let staged = self.state_described(&descriptor)?;
        let [pairs, ones] = staged_words();
        let (pairs, ones) = (
            self.shared_words(&pairs, pairs.len())?,
            self.shared_words(&ones, ones.len())?,
        );
        let added = self.shared_words(&[STAGED_ADDED], 1)?;
        let out = self.shared_words(&[], 2 + STAGED as usize)?;
        let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
        let encoder = compute_encoder(&command_buffer)?;
        encoder.setComputePipelineState(&constants);
        // SAFETY: the kernel writes a word a thread.
        unsafe { encoder.setBuffer_offset_atIndex(Some(&out), 0, 0) };
        encoder.dispatchThreads_threadsPerThreadgroup(size([2, 1, 1]), size([2, 1, 1]));
        encoder.setComputePipelineState(&staged);
        for (slot, buffer, offset) in [(0, &out, 8), (1, &pairs, 0), (2, &ones, 0), (3, &added, 0)]
        {
            // SAFETY: the kernel writes a word a thread behind the first two, and each stage-input
            // buffer holds a thread's words at its stride.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), offset, slot) };
        }
        let threads = size([STAGED, 1, 1]);
        encoder.dispatchThreads_threadsPerThreadgroup(threads, threads);
        encoder.endEncoding();
        let status = run(&command_buffer);
        let words = words_of(&out, 2 + STAGED as usize);
        Ok(Facts::new()
            .value("status", status.value())
            .words("constants", &words[..2])
            .words("staged", &words[2..]))
    }

    /// [`ProgramProbe::DispatchedDirectly`](crate::program_probes::ProgramProbe::DispatchedDirectly).
    pub(super) fn dispatched_directly(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let descriptor = MTLComputePipelineDescriptor::new();
        descriptor.setComputeFunction(Some(&*self.function_of(library, "apf_words")?));
        descriptor.setSupportIndirectCommandBuffers(true);
        let state = self.state_described(&descriptor)?;
        let given = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let out = self.shared_words(&[], WORDS)?;
        let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
        let encoder = compute_encoder(&command_buffer)?;
        encoder.setComputePipelineState(&state);
        words_dispatch(&encoder, (&out, 0), (&given, 0), EACH[0], WORDS);
        encoder.endEncoding();
        Ok(Facts::new()
            .truth("made-for-commands", state.supportIndirectCommandBuffers())
            .value("status", run(&command_buffer).value())
            .words("words", &words_of(&out, WORDS)))
    }

    /// [`ProgramProbe::AliasedKinds`](crate::program_probes::ProgramProbe::AliasedKinds).
    pub(super) fn aliased_kinds(&self, library: Handle) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let fill_layers = self.state_named(library, "apf_fill_layers")?;
        let layers = self.state_named(library, "apf_layers")?;
        let texels = self.state_named(library, "apf_texels")?;
        let words = self.state_named(library, "apf_words")?;
        let descriptor = MTLRenderPipelineDescriptor::new();
        descriptor.setVertexFunction(Some(&*self.function_of(library, "apf_cover")?));
        descriptor.setFragmentFunction(Some(&*self.function_of(library, "apf_shade")?));
        // SAFETY: attachment 0 is inside the fixed-size array every descriptor holds.
        let colour = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
        colour.setPixelFormat(MTLPixelFormat::R32Uint);
        let shade = (self.device)
            .newRenderPipelineStateWithDescriptor_error(&descriptor)
            .map_err(|error| Failure::named("NewRenderPipelineState", error.to_string()))?;
        // The three resources, each from byte 0 of the heap.
        let untracked = || -> Retained<MTLTextureDescriptor> {
            let descriptor = word_texture();
            descriptor.setHazardTrackingMode(MTLHazardTrackingMode::Untracked);
            descriptor
        };
        let of_the_array: Retained<MTLTextureDescriptor> = untracked();
        of_the_array.setTextureType(MTLTextureType::Type2DArray);
        // SAFETY: a layer count Metal takes.
        unsafe { of_the_array.setArrayLength(LAYERS as usize) };
        let of_the_target: Retained<MTLTextureDescriptor> = untracked();
        of_the_target.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        let buffer_words = ROW_BYTES / 4 * 8;
        let bytes = 4 * buffer_words;
        let sized = |descriptor: &MTLTextureDescriptor| {
            (self
                .device
                .heapTextureSizeAndAlignWithDescriptor(descriptor))
            .size
        };
        let of_the_buffer =
            (self.device).heapBufferSizeAndAlignWithLength_options(bytes, of_the_heap());
        let size_of_all = (sized(&of_the_array))
            .max(sized(&of_the_target))
            .max(of_the_buffer.size);
        let heap = self.placement_heap(size_of_all as u64, MTLHazardTrackingMode::Untracked)?;
        let nil = || Failure::named("PlacedResource", "returned nil");
        // SAFETY: byte 0 of a heap as large as the largest of the three.
        let (array, target, buffer): (Texture, Texture, Buffer) = unsafe {
            (
                heap.newTextureWithDescriptor_offset(&of_the_array, 0)
                    .ok_or_else(nil)?,
                heap.newTextureWithDescriptor_offset(&of_the_target, 0)
                    .ok_or_else(nil)?,
                heap.newBufferWithLength_options_offset(bytes, of_the_heap(), 0)
                    .ok_or_else(nil)?,
            )
        };
        let over: Texture =
            (buffer.newTextureWithDescriptor_offset_bytesPerRow(&untracked(), 0, ROW_BYTES))
                .ok_or_else(|| Failure::named("NewTextureOverBuffer", "returned nil"))?;
        let given = self.shared_words(&ramp(1, buffer_words), buffer_words)?;
        let out = self.shared_words(&[], ROUNDS * ROUND_WORDS)?;
        let fence =
            (self.device.newFence()).ok_or_else(|| Failure::named("NewFence", "returned nil"))?;
        let command_buffer: CommandBuffer = command_buffer_of(&queue)?;
        let grid = size([8, 8, LAYERS]);
        let scope = MTLBarrierScope::Buffers | MTLBarrierScope::Textures;
        for round in 0..ROUNDS {
            let k = |kind: usize| bytes_of(&aliased(3 * round + kind));
            let at = 4 * round * ROUND_WORDS;
            // The array, written and read.
            let encoder = compute_encoder(&command_buffer)?;
            if round > 0 {
                encoder.waitForFence(&fence);
            }
            encoder.setComputePipelineState(&fill_layers);
            let pair = k(0);
            // SAFETY: the kernels write and read the array's texels and `out` holds a word for
            // each from `at`; the bytes are copied.
            unsafe {
                encoder.setTexture_atIndex(Some(&array), 0);
                encoder.setBytes_length_atIndex(NonNull::from(&pair[..]).cast(), pair.len(), 0);
            }
            encoder.dispatchThreads_threadsPerThreadgroup(grid, grid);
            encoder.memoryBarrierWithScope(scope);
            encoder.setComputePipelineState(&layers);
            // SAFETY: as above.
            unsafe { encoder.setBuffer_offset_atIndex(Some(&out), at, 0) };
            encoder.dispatchThreads_threadsPerThreadgroup(grid, grid);
            encoder.updateFence(&fence);
            encoder.endEncoding();
            // The target, drawn whole.
            let pass = MTLRenderPassDescriptor::renderPassDescriptor();
            // SAFETY: attachment 0 is inside the fixed-size array every descriptor holds.
            let colour = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
            colour.setTexture(Some(&target));
            colour.setLoadAction(MTLLoadAction::DontCare);
            colour.setStoreAction(MTLStoreAction::Store);
            let encoder: Retained<ProtocolObject<dyn MTLRenderCommandEncoder>> = command_buffer
                .renderCommandEncoderWithDescriptor(&pass)
                .ok_or_else(|| Failure::named("RenderCommandEncoder", "returned nil"))?;
            encoder.waitForFence_beforeStages(&fence, MTLRenderStages::Vertex);
            encoder.setRenderPipelineState(&shade);
            let pair = k(1);
            // SAFETY: the bytes are copied, and the triangle reads no buffer.
            unsafe {
                encoder.setFragmentBytes_length_atIndex(
                    NonNull::from(&pair[..]).cast(),
                    pair.len(),
                    0,
                );
                encoder.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
            }
            encoder.updateFence_afterStages(&fence, MTLRenderStages::Fragment);
            encoder.endEncoding();
            // The target read, then the buffer written and read through its texture.
            let encoder = compute_encoder(&command_buffer)?;
            encoder.waitForFence(&fence);
            encoder.setComputePipelineState(&texels);
            let at = at + 4 * LAYERS as usize * WORDS;
            bind_texels(&encoder, &target, &out, at);
            encoder.updateFence(&fence);
            encoder.endEncoding();
            let encoder = compute_encoder(&command_buffer)?;
            encoder.waitForFence(&fence);
            encoder.setComputePipelineState(&words);
            let pair = aliased(3 * round + 2);
            words_dispatch(&encoder, (&buffer, 0), (&given, 0), pair, buffer_words);
            encoder.memoryBarrierWithScope(scope);
            encoder.setComputePipelineState(&texels);
            bind_texels(&encoder, &over, &out, at + 4 * WORDS);
            encoder.updateFence(&fence);
            encoder.endEncoding();
        }
        Ok(Facts::new()
            .value("status", run(&command_buffer).value())
            .words("words", &words_of(&out, ROUNDS * ROUND_WORDS)))
    }
}
