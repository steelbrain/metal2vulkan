//! The rt side's argument encoder, as a consumer of the runtime makes one: the layout is the
//! translator's (`Function::argument_buffer_layout`, `ArgumentBufferLayout::from_descriptors`), and
//! each argument's word is the runtime's own answer (`Buffer::gpu_address`, `gpu_resource_id` of
//! the rest), written where the layout puts it.

use super::{keep, work, RtSide};
use crate::argument_encoders::{ArgumentDescriptorSpec, ArgumentWrite, EncoderFacts};
use crate::case::{Answer, Failure, Handle};
use metal2vulkan::bind::{ArgumentBufferLayout, ArgumentDescriptor, ArgumentType};
use metal2vulkan::Budget;
use std::sync::Arc;

/// One encoder: its layout, and the buffer its arguments go into with their first byte there.
pub(super) struct ArgumentEncoder {
    layout: Arc<ArgumentBufferLayout>,
    target: Option<(Handle, u64)>,
}

impl ArgumentEncoder {
    fn of(layout: Arc<ArgumentBufferLayout>) -> Self {
        Self {
            layout,
            target: None,
        }
    }
}

/// Where `layout` puts the argument at `index`, from the arguments' first byte, and its type: in the
/// last member whose indices hold it, inside a struct's element as that element's layout says.
fn place(layout: &ArgumentBufferLayout, index: u32) -> Option<(u64, &ArgumentType)> {
    layout.members.iter().rev().find_map(|member| {
        let past = index.checked_sub(member.id)?;
        let (element, inside) = match member.ids_per_element {
            0 | 1 => (past, 0),
            ids => (past / ids, past % ids),
        };
        if element >= member.count {
            return None;
        }
        let at = member.offset + u64::from(element) * member.stride;
        match (&member.ty, &member.layout) {
            (ArgumentType::Struct, Some(of)) => {
                place(of, inside).map(|(within, ty)| (at + within, ty))
            }
            (ty, _) => Some((at, ty)),
        }
    })
}

fn no_argument(index: u32) -> Failure {
    Failure::named("NoSuchArgument", format!("argument {index} of the layout"))
}

impl RtSide<'_> {
    fn held_encoder(&self, encoder: Handle) -> Answer<&ArgumentEncoder> {
        (self.argument_encoders.get(encoder.0 as usize)).ok_or_else(|| {
            Failure::named("NoSuchHandle", format!("argument encoder {}", encoder.0))
        })
    }

    /// The layout of the argument buffer the library's `entry` takes at `buffer_index`.
    pub(super) fn argument_layout(
        &self,
        library: Handle,
        entry: &str,
        buffer_index: u32,
    ) -> Answer<ArgumentBufferLayout> {
        let function = (self.held_library(library)?.function(entry))
            .map_err(|error| self.on.translation_failure(&error))?;
        (function.argument_buffer_layout(buffer_index, &Default::default(), &Budget::standard()))
            .map_err(|error| Failure::named("ArgumentLayout", format!("{error:?}")))
    }

    /// [`crate::case::Side::argument_encoder`].
    pub(super) fn encoder_of_a_function(
        &mut self,
        library: Handle,
        entry: &str,
        buffer_index: u32,
    ) -> Answer<Handle> {
        let layout = self.argument_layout(library, entry, buffer_index)?;
        let encoder = ArgumentEncoder::of(Arc::new(layout));
        Ok(keep(&mut self.argument_encoders, encoder))
    }

    /// [`crate::case::Side::argument_encoder_with_arguments`].
    pub(super) fn encoder_of_descriptors(
        &mut self,
        arguments: &[ArgumentDescriptorSpec],
    ) -> Answer<Handle> {
        let descriptors: Vec<ArgumentDescriptor> = (arguments.iter())
            .map(|spec| {
                let mut descriptor = ArgumentDescriptor::new(spec.data_type, spec.index);
                descriptor.array_length = spec.array_length;
                descriptor.access = spec.access;
                descriptor.texture_type = spec.texture_type;
                descriptor.constant_block_alignment = spec.constant_block_alignment;
                descriptor
            })
            .collect();
        let layout = ArgumentBufferLayout::from_descriptors(&descriptors)
            .map_err(|error| Failure::named("ArgumentLayout", format!("{error:?}")))?;
        let encoder = ArgumentEncoder::of(Arc::new(layout));
        Ok(keep(&mut self.argument_encoders, encoder))
    }

    /// [`crate::case::Side::argument_encoder_facts`]. The label and the device are the consumer's
    /// own: a layout keeps neither.
    pub(super) fn encoder_facts(&self, encoder: Handle) -> Answer<EncoderFacts> {
        let layout = &self.held_encoder(encoder)?.layout;
        Ok(EncoderFacts {
            encoded_length: layout.encoded_length,
            alignment: layout.alignment,
            label: Err(Failure::unavailable("label")),
            device_is_the_cases: Err(Failure::unavailable("device")),
        })
    }

    /// [`crate::case::Side::set_argument_buffer`].
    pub(super) fn aim_encoder(
        &mut self,
        encoder: Handle,
        buffer: Handle,
        offset: u64,
        element: Option<u64>,
    ) -> Answer<()> {
        self.held(buffer)?;
        let length = self.held_encoder(encoder)?.layout.encoded_length;
        let at = offset + element.unwrap_or(0) * length;
        self.argument_encoders[encoder.0 as usize].target = Some((buffer, at));
        self.residency.aims(encoder, buffer);
        Ok(())
    }

    /// [`crate::case::Side::nested_argument_encoder`]: the layout of the argument buffer a buffer
    /// argument points to, none where it points to none.
    pub(super) fn nested_encoder(&mut self, encoder: Handle, index: u32) -> Answer<Option<Handle>> {
        let nested = (self.held_encoder(encoder)?.layout.members.iter())
            .filter(|member| member.ty == ArgumentType::Buffer)
            .find(|member| (member.id..member.id + member.count).contains(&index))
            .and_then(|member| member.layout.clone());
        Ok(nested.map(|layout| keep(&mut self.argument_encoders, ArgumentEncoder::of(layout))))
    }

    /// [`crate::case::Side::constant_data_offset`].
    pub(super) fn constant_offset(&self, encoder: Handle, index: u32) -> Answer<u64> {
        match place(&self.held_encoder(encoder)?.layout, index) {
            Some((at, ArgumentType::Constant)) => Ok(at),
            _ => Err(no_argument(index)),
        }
    }

    /// [`crate::case::Side::encode_argument`]. Metal's nil is a word of 0.
    pub(super) fn encode_write(&mut self, encoder: Handle, write: &ArgumentWrite) -> Answer<()> {
        let texture = |handle: &Handle| Ok(self.held_texture(*handle)?.gpu_resource_id().to_bits());
        let sampler = |handle: &Handle| Ok(self.held_sampler(*handle)?.gpu_resource_id().to_bits());
        let commands = |handle: &Handle| Ok(self.held_commands(*handle)?.gpu_resource_id());
        let state = |_: &Handle| {
            Err(Failure::unavailable(
                "MTLComputePipelineState.gpuResourceID",
            ))
        };
        let drawing =
            |_: &Handle| Err(Failure::unavailable("MTLRenderPipelineState.gpuResourceID"));
        let table = |_: &Handle| Err(Failure::unavailable("visible_function_table_handle"));
        type Word<'a> = &'a dyn Fn(&Handle) -> Answer<u64>;
        let one = |handle: &Option<Handle>, word: Word<'_>| handle.as_ref().map_or(Ok(0), word);
        let all = |handles: &[Option<Handle>], word: Word<'_>| {
            (handles.iter().map(|handle| one(handle, word))).collect::<Answer<Vec<u64>>>()
        };
        let address = |(buffer, offset): &(Option<Handle>, u64)| {
            buffer.map_or(
                Ok(0),
                |buffer| Ok(self.held(buffer)?.gpu_address() + offset),
            )
        };
        let (first, words) = match write {
            ArgumentWrite::Texture { texture: of, index } => (*index, vec![one(of, &texture)?]),
            ArgumentWrite::Textures { textures, first } => (*first, all(textures, &texture)?),
            ArgumentWrite::Sampler { sampler: of, index } => (*index, vec![one(of, &sampler)?]),
            ArgumentWrite::Samplers { samplers, first } => (*first, all(samplers, &sampler)?),
            ArgumentWrite::Buffer {
                buffer,
                offset,
                index,
            } => (*index, vec![address(&(*buffer, *offset))?]),
            ArgumentWrite::Buffers { buffers, first } => {
                (*first, buffers.iter().map(address).collect::<Answer<_>>()?)
            }
            ArgumentWrite::ComputePipelineState { state: of, index } => {
                (*index, vec![one(of, &state)?])
            }
            ArgumentWrite::ComputePipelineStates { states, first } => {
                (*first, all(states, &state)?)
            }
            ArgumentWrite::RenderPipelineState { state: of, index } => {
                (*index, vec![one(of, &drawing)?])
            }
            ArgumentWrite::RenderPipelineStates { states, first } => {
                (*first, all(states, &drawing)?)
            }
            ArgumentWrite::IndirectCommandBuffer {
                commands: of,
                index,
            } => (*index, vec![one(of, &commands)?]),
            ArgumentWrite::IndirectCommandBuffers {
                commands: of,
                first,
            } => (*first, all(of, &commands)?),
            ArgumentWrite::VisibleFunctionTable { table: of, index } => {
                (*index, vec![one(of, &table)?])
            }
            ArgumentWrite::VisibleFunctionTables { tables, first } => {
                (*first, all(tables, &table)?)
            }
            ArgumentWrite::Constant { index, bytes } => {
                let at = self.constant_offset(encoder, *index)?;
                return self.write_argument(encoder, at, bytes);
            }
        };
        for (index, word) in (first..).zip(words) {
            let (at, _) = place(&self.held_encoder(encoder)?.layout, index)
                .ok_or_else(|| no_argument(index))?;
            self.write_argument(encoder, at, &word.to_le_bytes())?;
        }
        self.residency.encodes(encoder, write);
        let Some((buffer, _)) = self.held_encoder(encoder)?.target else {
            return Ok(());
        };
        // A dispatch or a draw that binds the buffer makes resident what its arguments name.
        self.argument_residents.push((buffer, write.textures()));
        let named: &[Option<Handle>] = match write {
            ArgumentWrite::IndirectCommandBuffer { commands, .. } => std::slice::from_ref(commands),
            ArgumentWrite::IndirectCommandBuffers { commands, .. } => commands,
            _ => &[],
        };
        (self.argument_commands).extend(named.iter().flatten().map(|commands| (buffer, *commands)));
        Ok(())
    }

    /// `bytes` at `at` of the arguments of `encoder`, in the buffer it writes.
    fn write_argument(&self, encoder: Handle, at: u64, bytes: &[u8]) -> Answer<()> {
        let (buffer, first) = (self.held_encoder(encoder)?.target)
            .ok_or_else(|| Failure::named("NoArgumentBuffer", "the encoder writes none"))?;
        work::write_at(self.held(buffer)?, first + at, bytes)
    }
}
