//! The runtime's side of [`crate::managed_naming`]: the sequence through the runtime's
//! Metal-shaped API, its Managed buffer in the form the device's memory-type query picks
//! (`Device::has_unified_memory`).

use super::work::{read_buffer, write};
use super::{waited_for, RtSide, WAIT};
use crate::case::{Answer, Failure};
use crate::managed_naming::{Content, Libraries, Way, LENGTH, TARGET_SIDE};
use metal2vulkan::metal::PixelFormat;
use metal2vulkan_runtime as rt;

/// What a device that keeps one copy of a Managed buffer lacks for [`Way::Address`].
const TWO_COPIES: &str =
    "a device copy of each Managed buffer (Device::has_unified_memory false): \
                          with one copy a reader through the address reads the buffer's own bytes";

/// What a device that keeps two copies of a Managed buffer lacks for [`Way::AddressOneCopy`].
const ONE_COPY: &str = "one copy of each Managed buffer (Device::has_unified_memory true): with \
                        two a reader through the address reads what the device's copy last took";

impl RtSide<'_> {
    /// [`crate::case::Side::managed_naming`] on the runtime.
    pub(super) fn managed_naming_run(&mut self, way: Way, libraries: Libraries) -> Answer<Vec<u8>> {
        let on = self.on;
        let device = &on.device;
        let of_rt = |error: rt::Error| on.failure(&error);
        let two = !device.has_unified_memory();
        let lacks = match (way, two) {
            (Way::Address, false) => Some(TWO_COPIES),
            (Way::AddressOneCopy, true) => Some(ONE_COPY),
            _ => None,
        };
        if let Some(lacks) = lacks {
            let mut failure = Failure::named("CopiesOfAManagedBuffer", lacks);
            failure.lacks = Some(lacks.to_owned());
            return Err(failure);
        }
        let length = LENGTH as u64;
        let shared = |length: u64| -> Answer<(rt::Buffer, rt::Block)> {
            let block = (device.take_block(rt::MemoryClass::Shared, length)).map_err(of_rt)?;
            let buffer = (device.new_buffer(block.id, 0, length, Some(0))).map_err(of_rt)?;
            Ok((buffer, block))
        };
        let bytes = (device.take_block(rt::MemoryClass::Shared, length)).map_err(of_rt)?;
        let copy = match two {
            true => Some((device.take_block(rt::MemoryClass::Private, length)).map_err(of_rt)?),
            false => None,
        };
        let at = |block: &rt::Block| (block.id, 0);
        let managed = (device.new_managed_buffer(at(&bytes), copy.as_ref().map(at), length, 0))
            .map_err(of_rt)?;
        let (scratch, scratch_block) = shared(length)?;
        let (out, out_block) = shared(length)?;
        let queue = (device.new_command_queue(4)).map_err(of_rt)?;
        let run = |command_buffer: &rt::CommandBuffer| -> Answer<()> {
            command_buffer.commit().map_err(of_rt)?;
            match waited_for(command_buffer, WAIT) {
                Some(_) => match command_buffer.error() {
                    None => Ok(()),
                    Some(error) => Err(Failure::named("CommandBufferError", format!("{error:?}"))),
                },
                None => Err(Failure::named(
                    "NeverCompleted",
                    "a command buffer of the sequence",
                )),
            }
        };
        let blit = |source: &rt::Buffer, destination: &rt::Buffer| -> Answer<()> {
            let command_buffer = queue.command_buffer().map_err(of_rt)?;
            let mut blit = command_buffer.blit_command_encoder().map_err(of_rt)?;
            (blit.copy_from_buffer_to_buffer(source, 0, destination, 0, length)).map_err(of_rt)?;
            blit.end_encoding();
            run(&command_buffer)
        };

        // 1. Synced: written, named, and taken by a blit that copies the buffer.
        write(&managed, &Content::Synced.bytes())?;
        (managed.did_modify_range(0, length)).map_err(of_rt)?;
        blit(&managed, &scratch)?;
        // 2. Named: written and named; a commit whose one blit fills another buffer.
        write(&managed, &Content::Named.bytes())?;
        (managed.did_modify_range(0, length)).map_err(of_rt)?;
        let elsewhere = queue.command_buffer().map_err(of_rt)?;
        let mut fill = elsewhere.blit_command_encoder().map_err(of_rt)?;
        (fill.fill_buffer(&scratch, 0..length, 0)).map_err(of_rt)?;
        fill.end_encoding();
        run(&elsewhere)?;
        // 3. The reader encoded, Later written with no second name, its commit.
        let mut reader = queue.command_buffer().map_err(of_rt)?;
        // The reader's own buffers' blocks, given back once it completed.
        let mut blocks = vec![bytes, scratch_block, out_block];
        blocks.extend(copy);
        let held = match way {
            Way::ComputeSlot => {
                self.slot_reader(&reader, libraries, &managed, &out)?;
                None
            }
            Way::Declared | Way::Address | Way::AddressOneCopy => {
                let (address, block) =
                    self.address_reader(&reader, way, libraries, &managed, &out)?;
                blocks.push(block);
                Some(address)
            }
            Way::VertexSlot => {
                let (positions, block) =
                    self.vertex_reader((&queue, &mut reader), libraries, &managed, &out)?;
                blocks.push(block);
                Some(positions)
            }
            Way::BlitSource => {
                let mut blit = reader.blit_command_encoder().map_err(of_rt)?;
                (blit.copy_from_buffer_to_buffer(&managed, 0, &out, 0, length)).map_err(of_rt)?;
                blit.end_encoding();
                None
            }
        };
        write(&managed, &Content::Later.bytes())?;
        self.pieces_go()?;
        run(&reader)?;
        let read = match way {
            Way::VertexSlot => (TARGET_SIDE * TARGET_SIDE * 4) as usize,
            _ => LENGTH,
        };
        let read = read_buffer(&out, 0, read)?;
        drop((held, reader, elsewhere, queue, managed, scratch, out));
        for block in blocks {
            device.release_block(block).map_err(of_rt)?;
        }
        Ok(read)
    }

    /// [`crate::case::Side::managed_first_bytes`] on the runtime: the Managed buffer is made with
    /// all of its bytes the host's, as `newBufferWithLength:options:` leaves them the program's to
    /// write.
    pub(super) fn managed_first_bytes_run(&mut self, bytes: &[u8]) -> Answer<Vec<u8>> {
        let on = self.on;
        let device = &on.device;
        let of_rt = |error: rt::Error| on.failure(&error);
        let length = bytes.len() as u64;
        let contents = (device.take_block(rt::MemoryClass::Shared, length)).map_err(of_rt)?;
        let host = (device.new_buffer(contents.id, 0, length, None)).map_err(of_rt)?;
        write(&host, &vec![0; bytes.len()])?;
        let copy = match device.has_unified_memory() {
            true => None,
            false => Some((device.take_block(rt::MemoryClass::Private, length)).map_err(of_rt)?),
        };
        let at = |block: &rt::Block| (block.id, 0);
        let managed = (device)
            .new_managed_buffer(at(&contents), copy.as_ref().map(at), length, length)
            .map_err(of_rt)?;
        let out_block = (device.take_block(rt::MemoryClass::Shared, length)).map_err(of_rt)?;
        let out = (device.new_buffer(out_block.id, 0, length, Some(0))).map_err(of_rt)?;
        let queue = (device.new_command_queue(2)).map_err(of_rt)?;
        let run = |command_buffer: &rt::CommandBuffer| -> Answer<()> {
            command_buffer.commit().map_err(of_rt)?;
            match waited_for(command_buffer, WAIT) {
                Some(_) => match command_buffer.error() {
                    None => Ok(()),
                    Some(error) => Err(Failure::named("CommandBufferError", format!("{error:?}"))),
                },
                None => Err(Failure::named("NeverCompleted", "a command buffer")),
            }
        };
        let other = queue.command_buffer().map_err(of_rt)?;
        let mut blit = other.blit_command_encoder().map_err(of_rt)?;
        (blit.fill_buffer(&out, 0..length, 0x5a)).map_err(of_rt)?;
        blit.end_encoding();
        run(&other)?;
        write(&managed, bytes)?;
        let reader = queue.command_buffer().map_err(of_rt)?;
        let mut blit = reader.blit_command_encoder().map_err(of_rt)?;
        (blit.copy_from_buffer_to_buffer(&managed, 0, &out, 0, length)).map_err(of_rt)?;
        blit.end_encoding();
        run(&reader)?;
        let read = read_buffer(&out, 0, bytes.len())?;
        drop((reader, other, queue, managed, host, out));
        for block in [Some(contents), Some(out_block), copy]
            .into_iter()
            .flatten()
        {
            device.release_block(block).map_err(of_rt)?;
        }
        Ok(read)
    }

    /// `scale_and_offset` over `managed` at slot 0 into `out` at slot 1, scale 1, one thread an
    /// element's word.
    fn slot_reader(
        &mut self,
        reader: &rt::CommandBuffer,
        libraries: Libraries,
        managed: &rt::Buffer,
        out: &rt::Buffer,
    ) -> Answer<()> {
        let on = self.on;
        let of_rt = |error: rt::Error| on.failure(&error);
        let state = self.compute_state(libraries.examples, "scale_and_offset")?;
        let mut encoder =
            (reader.compute_command_encoder(rt::DispatchType::Serial)).map_err(of_rt)?;
        encoder.set_compute_pipeline_state(&state).map_err(of_rt)?;
        encoder.set_buffer(Some(managed), 0, 0).map_err(of_rt)?;
        encoder.set_buffer(Some(out), 0, 1).map_err(of_rt)?;
        (encoder.set_bytes(&1.0f32.to_le_bytes(), 2)).map_err(of_rt)?;
        let words = (LENGTH / 4) as u32;
        (encoder.dispatch_threads([words, 1, 1], [words, 1, 1])).map_err(of_rt)?;
        encoder.end_encoding();
        Ok(())
    }

    /// `ab_address` reading `managed` through its address, which a Shared buffer at slot 0 holds,
    /// into `out` at slot 1; `managed` declared by `use_resource` where `way` is
    /// [`Way::Declared`]. Answers the buffer that holds the address, which the reader needs until
    /// it completes.
    fn address_reader(
        &mut self,
        reader: &rt::CommandBuffer,
        way: Way,
        libraries: Libraries,
        managed: &rt::Buffer,
        out: &rt::Buffer,
    ) -> Answer<(rt::Buffer, rt::Block)> {
        let on = self.on;
        let of_rt = |error: rt::Error| on.failure(&error);
        let state = self.compute_state(libraries.pointers, "ab_address")?;
        let block = (on.device.take_block(rt::MemoryClass::Shared, 8)).map_err(of_rt)?;
        let address = (on.device.new_buffer(block.id, 0, 8, Some(0))).map_err(of_rt)?;
        write(&address, &managed.gpu_address().to_le_bytes())?;
        let mut encoder =
            (reader.compute_command_encoder(rt::DispatchType::Serial)).map_err(of_rt)?;
        encoder.set_compute_pipeline_state(&state).map_err(of_rt)?;
        encoder.set_buffer(Some(&address), 0, 0).map_err(of_rt)?;
        encoder.set_buffer(Some(out), 0, 1).map_err(of_rt)?;
        if way == Way::Declared {
            let read = rt::ResourceUsage::READ;
            (encoder.use_resource(rt::Resource::Buffer(managed), read)).map_err(of_rt)?;
        }
        let words = (LENGTH / 4) as u32;
        (encoder.dispatch_threads([words, 1, 1], [words, 1, 1])).map_err(of_rt)?;
        encoder.end_encoding();
        Ok((address, block))
    }

    /// `colored_vertex` and `colored_fragment` drawing one triangle over the whole target, its
    /// colours `managed` at vertex slot 1, then a blit of the target's texels into `out`. Answers
    /// the positions' buffer and the target, which the reader needs until it completes.
    fn vertex_reader(
        &mut self,
        (queue, reader): (&rt::CommandQueue, &mut rt::CommandBuffer),
        libraries: Libraries,
        managed: &rt::Buffer,
        out: &rt::Buffer,
    ) -> Answer<(rt::Buffer, rt::Block)> {
        let on = self.on;
        let of_rt = |error: rt::Error| on.failure(&error);
        let mut d =
            rt::RenderPipelineDescriptor::new(self.kernel(libraries.examples, "colored_vertex")?);
        d.fragment = Some(self.kernel(libraries.examples, "colored_fragment")?);
        d.color_attachments[0] = Some(rt::ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        let state = (on.device)
            .new_render_pipeline_state(&d, |samplers| Ok(on.sampler_ids(samplers)))
            .map_err(of_rt)?;
        let mut t = rt::TextureDescriptor::new(
            rt::TextureType::Type2D,
            PixelFormat::RGBA8Unorm,
            TARGET_SIDE,
            TARGET_SIDE,
        );
        t.usage = rt::TextureUsage::RENDER_TARGET;
        let index = on.texture_index(PixelFormat::RGBA8Unorm, t.usage);
        let target = (on.device.new_texture(&t, index)).map_err(of_rt)?;
        let corners: [f32; 6] = [-1.0, -1.0, 3.0, -1.0, -1.0, 3.0];
        let block = (on.device.take_block(rt::MemoryClass::Shared, 24)).map_err(of_rt)?;
        let positions = (on.device.new_buffer(block.id, 0, 24, Some(0))).map_err(of_rt)?;
        let corners: Vec<u8> = corners.iter().flat_map(|c| c.to_le_bytes()).collect();
        write(&positions, &corners)?;
        let mut pass = rt::RenderPassDescriptor::default();
        let color = &mut pass.color_attachments[0];
        color.texture = Some(target.clone());
        color.load_action = rt::LoadAction::Clear;
        let mut encoder = (reader.render_command_encoder(&pass)).map_err(of_rt)?;
        self.encoder_notes.extend(pass.precision_notes());
        encoder.set_render_pipeline_state(&state).map_err(of_rt)?;
        (encoder.set_vertex_buffer(Some(&positions), 0, 0)).map_err(of_rt)?;
        (encoder.set_vertex_buffer(Some(managed), 0, 1)).map_err(of_rt)?;
        // The program writes the buffer behind it.
        self.pieces_wait(true);
        self.ahead_of_a_draw(queue, reader, &mut encoder)?;
        (encoder.draw_primitives(rt::PrimitiveType::Triangle, 0, 3, 1, 0)).map_err(of_rt)?;
        encoder.end_encoding();
        let mut blit = reader.blit_command_encoder().map_err(of_rt)?;
        let layout = rt::BufferLayout {
            offset: 0,
            bytes_per_row: u64::from(TARGET_SIDE) * 4,
            bytes_per_image: 0,
        };
        let size = [TARGET_SIDE, TARGET_SIDE, 1];
        let place = rt::TexturePlace::default();
        (blit.copy_from_texture_to_buffer(&target, place, size, out, layout)).map_err(of_rt)?;
        blit.end_encoding();
        Ok((positions, block))
    }

    /// The compute pipeline state of `entry` of library `library`.
    fn compute_state(
        &mut self,
        library: crate::case::Handle,
        entry: &str,
    ) -> Answer<rt::ComputePipelineState> {
        let descriptor = rt::ComputePipelineDescriptor::new(self.kernel(library, entry)?);
        let on = self.on;
        (on.device)
            .new_compute_pipeline_state(&descriptor, |samplers| Ok(on.sampler_ids(samplers)))
            .map_err(|error| on.failure(&error))
    }
}
