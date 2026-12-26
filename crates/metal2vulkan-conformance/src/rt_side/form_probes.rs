//! The rt side of the probes of [`crate::program_probes`] over descriptors made in more than one
//! step and over a heap's bytes under resources of several kinds.

use super::api_probes::{compute, run, words_dispatch, words_of};
use super::events::of_rt;
use super::resource_probes::{bind_texels, word_texture};
use super::work::heap_of;
use super::RtSide;
use crate::api_probes::{ramp, Facts};
use crate::case::{Answer, Handle};
use crate::function_facts::{constant_values, ConstantAt, ConstantValue};
use crate::program_probes::{
    aliased, staged_words, AFTER_RESET, EACH, LAYERS, ROUNDS, ROUND_WORDS, ROW_BYTES, STAGED,
    STAGED_ADDED, WORDS,
};
use crate::texture_query::Storage;
use metal2vulkan::metal::{AttributeFormat, DataType, Mutability, StepFunction};
use metal2vulkan::pipeline::{
    StageInputAttributeDescriptor, StageInputDescriptor, StageInputLayoutDescriptor,
};
use metal2vulkan_runtime as rt;

/// `words` as the bytes `setBytes:` copies.
fn bytes_of(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

impl RtSide<'_> {
    /// [`ProgramProbe::ResetDescriptors`](crate::program_probes::ProgramProbe::ResetDescriptors).
    /// The runtime's descriptors are values, which have no `reset`: each is made as it stands
    /// behind the last call of Metal's.
    pub(super) fn reset_descriptors(&self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let mut constants = self.kernel(library, "apf_constants")?;
        if let rt::StageSource::Function(function) = &mut constants {
            function.constants = constant_values(&[ConstantValue {
                at: ConstantAt::Index(1),
                data_type: DataType::UInt,
                bytes: AFTER_RESET.to_le_bytes().to_vec(),
            }]);
            function.specialized = true;
        }
        let constants = self.state_of(constants)?;
        let mut stage_input = StageInputDescriptor::new();
        for (index, format, offset, buffer) in [
            (0, AttributeFormat::UInt2, 4, 1),
            (1, AttributeFormat::UInt, 0, 2),
        ] {
            let attribute = StageInputAttributeDescriptor::new(format, offset, buffer);
            stage_input.attributes.insert(index, attribute);
        }
        for (buffer, stride) in [(1, 16), (2, 4)] {
            let mut layout = StageInputLayoutDescriptor::new(Some(stride));
            layout.step_function = StepFunction::ThreadPositionInGridX;
            stage_input.layouts.insert(buffer, layout);
        }
        let mut descriptor =
            rt::ComputePipelineDescriptor::new(self.kernel(library, "apf_staged")?);
        descriptor.stage_input = Some(stage_input);
        descriptor.buffers.insert(3, Mutability::Immutable);
        let on = self.on;
        let staged = (on.device)
            .new_compute_pipeline_state(&descriptor, |samplers| Ok(on.sampler_ids(samplers)))
            .map_err(|error| on.failure(&error))?;
        let [pairs, ones] = staged_words();
        let (pairs, ones) = (
            self.shared_words(&pairs, pairs.len())?,
            self.shared_words(&ones, ones.len())?,
        );
        let added = self.shared_words(&[STAGED_ADDED], 1)?;
        let out = self.shared_words(&[], 2 + STAGED as usize)?;
        let command_buffer = queue.command_buffer().map_err(of_rt)?;
        let mut encoder = compute(&command_buffer, rt::DispatchType::Serial, &constants)?;
        encoder.set_buffer(Some(&out), 0, 0).map_err(of_rt)?;
        (encoder.dispatch_threads([2, 1, 1], [2, 1, 1])).map_err(of_rt)?;
        encoder.set_compute_pipeline_state(&staged).map_err(of_rt)?;
        for (slot, buffer, offset) in [(0, &out, 8), (1, &pairs, 0), (2, &ones, 0), (3, &added, 0)]
        {
            (encoder.set_buffer(Some(buffer), offset, slot)).map_err(of_rt)?;
        }
        (encoder.dispatch_threads([STAGED, 1, 1], [STAGED, 1, 1])).map_err(of_rt)?;
        encoder.end_encoding();
        let status = run(&command_buffer)?;
        let words = words_of(&out, 2 + STAGED as usize)?;
        Ok(Facts::new()
            .value("status", status.value())
            .words("constants", &words[..2])
            .words("staged", &words[2..]))
    }

    /// [`ProgramProbe::DispatchedDirectly`](crate::program_probes::ProgramProbe::DispatchedDirectly).
    pub(super) fn dispatched_directly(&self, library: Handle) -> Answer<Facts> {
        let queue = self.own_queue()?;
        let mut descriptor = rt::ComputePipelineDescriptor::new(self.kernel(library, "apf_words")?);
        descriptor.support_indirect_command_buffers = true;
        let on = self.on;
        let state = (on.device)
            .new_compute_pipeline_state(&descriptor, |samplers| Ok(on.sampler_ids(samplers)))
            .map_err(|error| on.failure(&error))?;
        let given = self.shared_words(&ramp(1, WORDS), WORDS)?;
        let out = self.shared_words(&[], WORDS)?;
        let command_buffer = queue.command_buffer().map_err(of_rt)?;
        let mut encoder = compute(&command_buffer, rt::DispatchType::Serial, &state)?;
        words_dispatch(&mut encoder, (&out, 0), (&given, 0), EACH[0], WORDS)?;
        encoder.end_encoding();
        Ok(Facts::new()
            .truth(
                "made-for-commands",
                state.support_indirect_command_buffers(),
            )
            .value("status", run(&command_buffer)?.value())
            .words("words", &words_of(&out, WORDS)?))
    }

    /// [`ProgramProbe::AliasedKinds`](crate::program_probes::ProgramProbe::AliasedKinds).
    pub(super) fn aliased_kinds(&self, library: Handle) -> Answer<Facts> {
        let (on, device) = (self.on, &self.on.device);
        let queue = self.own_queue()?;
        let fill_layers = self.state_named(library, "apf_fill_layers")?;
        let layers = self.state_named(library, "apf_layers")?;
        let texels = self.state_named(library, "apf_texels")?;
        let words = self.state_named(library, "apf_words")?;
        let mut descriptor = rt::RenderPipelineDescriptor::new(self.kernel(library, "apf_cover")?);
        descriptor.fragment = Some(self.kernel(library, "apf_shade")?);
        descriptor.color_attachments[0] =
            Some(rt::ColorAttachmentDescriptor::new(rt::PixelFormat::R32Uint));
        let shade = device
            .new_render_pipeline_state(&descriptor, |samplers| Ok(on.sampler_ids(samplers)))
            .map_err(|error| on.failure(&error))?;
        // The three resources, each from byte 0 of the heap.
        let mut of_the_array = word_texture();
        of_the_array.texture_type = rt::TextureType::Type2DArray;
        of_the_array.array_length = LAYERS;
        let mut of_the_target = word_texture();
        of_the_target.usage = rt::TextureUsage::RENDER_TARGET | rt::TextureUsage::SHADER_READ;
        let buffer_words = ROW_BYTES / 4 * 8;
        let bytes = 4 * buffer_words as u64;
        let sized = |descriptor: &rt::TextureDescriptor| {
            (device.heap_texture_size_and_align(descriptor)).map_err(of_rt)
        };
        let size = (sized(&of_the_array)?.size)
            .max(sized(&of_the_target)?.size)
            .max(device.heap_buffer_size_and_align(bytes, 0).size);
        let (_heap, range) = heap_of(on, size, Storage::Private)?;
        let texture = |descriptor: &rt::TextureDescriptor| {
            let index = on.next_index(rt::IndexClass::Texture);
            (device.new_heap_texture(descriptor, Some(index), range, 0)).map_err(of_rt)
        };
        let array = texture(&of_the_array)?;
        let target = texture(&of_the_target)?;
        let buffer = device.new_heap_buffer(range, 0, bytes).map_err(of_rt)?;
        let index = on.next_index(rt::IndexClass::Texture);
        let over = (buffer.new_texture(&word_texture(), Some(index), 0, ROW_BYTES as u64))
            .map_err(of_rt)?;
        let given = self.shared_words(&ramp(1, buffer_words), buffer_words)?;
        let out = self.shared_words(&[], ROUNDS * ROUND_WORDS)?;
        let fence = device.new_fence();
        let mut command_buffer = queue.command_buffer().map_err(of_rt)?;
        let grid = [8, 8, LAYERS];
        for round in 0..ROUNDS {
            let k = |kind: usize| aliased(3 * round + kind);
            let at = 4 * round * ROUND_WORDS;
            // The array, written and read.
            let mut encoder = compute(&command_buffer, rt::DispatchType::Serial, &fill_layers)?;
            if round > 0 {
                encoder.wait_for_fence(&fence).map_err(of_rt)?;
            }
            encoder.set_texture(Some(&array), 0).map_err(of_rt)?;
            encoder.set_bytes(&bytes_of(&k(0)), 0).map_err(of_rt)?;
            encoder.dispatch_threads(grid, grid).map_err(of_rt)?;
            encoder.memory_barrier();
            encoder.set_compute_pipeline_state(&layers).map_err(of_rt)?;
            encoder
                .set_buffer(Some(&out), at as u64, 0)
                .map_err(of_rt)?;
            encoder.dispatch_threads(grid, grid).map_err(of_rt)?;
            encoder.update_fence(&fence).map_err(of_rt)?;
            encoder.end_encoding();
            // The target, drawn whole.
            let mut pass = rt::RenderPassDescriptor::default();
            pass.color_attachments[0].texture = Some(target.clone());
            pass.color_attachments[0].load_action = rt::LoadAction::DontCare;
            pass.color_attachments[0].store_action = rt::StoreAction::Store;
            let mut encoder = (command_buffer.render_command_encoder(&pass)).map_err(of_rt)?;
            encoder.wait_for_fence(&fence).map_err(of_rt)?;
            encoder.set_render_pipeline_state(&shade).map_err(of_rt)?;
            (encoder.set_fragment_bytes(&bytes_of(&k(1)), 0)).map_err(of_rt)?;
            self.ahead_of_a_draw(&queue, &mut command_buffer, &mut encoder)?;
            (encoder.draw_primitives(rt::PrimitiveType::Triangle, 0, 3, 1, 0)).map_err(of_rt)?;
            encoder.update_fence(&fence).map_err(of_rt)?;
            encoder.end_encoding();
            // The target read, then the buffer written and read through its texture.
            let mut encoder = compute(&command_buffer, rt::DispatchType::Serial, &texels)?;
            encoder.wait_for_fence(&fence).map_err(of_rt)?;
            let at = at + 4 * LAYERS as usize * WORDS;
            bind_texels(&mut encoder, &target, &out, at)?;
            encoder.update_fence(&fence).map_err(of_rt)?;
            encoder.end_encoding();
            let mut encoder = compute(&command_buffer, rt::DispatchType::Serial, &words)?;
            encoder.wait_for_fence(&fence).map_err(of_rt)?;
            words_dispatch(&mut encoder, (&buffer, 0), (&given, 0), k(2), buffer_words)?;
            encoder.memory_barrier();
            encoder.set_compute_pipeline_state(&texels).map_err(of_rt)?;
            bind_texels(&mut encoder, &over, &out, at + 4 * WORDS)?;
            encoder.update_fence(&fence).map_err(of_rt)?;
            encoder.end_encoding();
        }
        Ok(Facts::new()
            .value("status", run(&command_buffer)?.value())
            .words("words", &words_of(&out, ROUNDS * ROUND_WORDS)?))
    }
}
