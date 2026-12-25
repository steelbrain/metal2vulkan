//! The rt side of [`crate::case::Side::surface_turns`] ([`crate::surface_turns`]).
//!
//! The runtime has no IOSurface: its consumer holds a surface as a Shared buffer, whose bytes the
//! CPU reaches once the command buffers that write them completed, and each texture over the
//! surface as a texture over the buffer.

use super::api_probes::{compute, words_of, write_bytes};
use super::events::{of_rt, read, settled};
use super::RtSide;
use crate::api_probes::Facts;
use crate::case::{Answer, Failure, Handle};
use crate::event_orders::{Status, COMPLETED, COMPLETION};
use crate::surface_turns::{
    run, Rect, Turning, Turns, BYTES, QUEUES, ROW, SIDE, SURFACES, TEXTURES,
};
use metal2vulkan_runtime as rt;
use std::collections::BTreeMap;

/// The words a kernel's read of a whole texture gives.
const WORDS: usize = (SIDE * SIDE) as usize;

/// What a program runs on.
struct Rt<'a> {
    side: &'a RtSide<'a>,
    queues: Vec<rt::CommandQueue>,
    surfaces: Vec<rt::Buffer>,
    textures: [Option<rt::Texture>; TEXTURES],
    drawing: rt::RenderPipelineState,
    texels: rt::ComputePipelineState,
    committed: Vec<rt::CommandBuffer>,
    results: BTreeMap<usize, rt::Buffer>,
}

impl Rt<'_> {
    fn texture(&self, through: usize) -> Answer<&rt::Texture> {
        (self.textures[through].as_ref())
            .ok_or_else(|| Failure::named("NoSuchTexture", through.to_string()))
    }

    fn commit(&mut self, command_buffer: rt::CommandBuffer) -> Answer<()> {
        command_buffer.commit().map_err(of_rt)?;
        self.committed.push(command_buffer);
        Ok(())
    }
}

impl Turning for Rt<'_> {
    fn make(&mut self, through: usize, surface: usize) -> Answer<()> {
        let format = rt::PixelFormat::RGBA8Unorm;
        let mut descriptor =
            rt::TextureDescriptor::new(rt::TextureType::Type2D, format, SIDE, SIDE);
        descriptor.usage = rt::TextureUsage::SHADER_READ | rt::TextureUsage::RENDER_TARGET;
        descriptor.storage_mode = rt::StorageMode::Shared;
        let index = Some(self.side.on.next_index(rt::IndexClass::Texture));
        let texture = self.surfaces[surface].new_texture(&descriptor, index, 0, ROW as u64);
        self.textures[through] = Some(texture.map_err(of_rt)?);
        Ok(())
    }

    fn release(&mut self, through: usize) {
        self.textures[through] = None;
    }

    fn settle(&mut self) -> Answer<()> {
        for command_buffer in self.committed.drain(..) {
            let status = settled(&command_buffer, COMPLETION);
            if status != Status::read(COMPLETED) {
                return Err(Failure::named("CommandBuffer", format!("{status:?}")));
            }
        }
        Ok(())
    }

    fn cpu_writes(&mut self, surface: usize, of: Rect, bytes: &[u8]) -> Answer<()> {
        let [x, y] = of.at.map(|at| at as usize);
        for (row, bytes) in bytes.chunks(of.size[0] as usize * 4).enumerate() {
            write_bytes(&self.surfaces[surface], (y + row) * ROW + x * 4, bytes)?;
        }
        Ok(())
    }

    fn cpu_reads(&mut self, surface: usize, _read_only: bool) -> Answer<Vec<u8>> {
        read(&self.surfaces[surface], BYTES as u64)
    }

    fn draw(&mut self, through: usize, words: [u32; 8], queue: usize) -> Answer<()> {
        let from = self.side.shared_words(&words, words.len())?;
        let command_buffer = self.queues[queue].command_buffer().map_err(of_rt)?;
        let mut pass = rt::RenderPassDescriptor::default();
        pass.color_attachments[0].texture = Some(self.texture(through)?.clone());
        pass.color_attachments[0].load_action = rt::LoadAction::Load;
        pass.color_attachments[0].store_action = rt::StoreAction::Store;
        let mut encoder = (command_buffer.render_command_encoder(&pass)).map_err(of_rt)?;
        (encoder.set_render_pipeline_state(&self.drawing)).map_err(of_rt)?;
        (encoder.set_vertex_buffer(Some(&from), 0, 0)).map_err(of_rt)?;
        (encoder.set_fragment_buffer(Some(&from), 16, 0)).map_err(of_rt)?;
        (encoder.draw_primitives(rt::PrimitiveType::Triangle, 0, 6, 1, 0)).map_err(of_rt)?;
        encoder.end_encoding();
        self.commit(command_buffer)
    }

    fn copy(&mut self, through: usize, of: Rect, bytes: &[u8], queue: usize) -> Answer<()> {
        let from = (self.side).scratch(rt::MemoryClass::Shared, bytes.len() as u64)?;
        write_bytes(&from, 0, bytes)?;
        let command_buffer = self.queues[queue].command_buffer().map_err(of_rt)?;
        let mut blit = command_buffer.blit_command_encoder().map_err(of_rt)?;
        let [width, height] = of.size;
        let layout = rt::BufferLayout {
            offset: 0,
            bytes_per_row: u64::from(width) * 4,
            bytes_per_image: bytes.len() as u64,
        };
        let place = rt::TexturePlace {
            slice: 0,
            level: 0,
            origin: [of.at[0], of.at[1], 0],
        };
        let size = [width, height, 1];
        (blit.copy_from_buffer_to_texture(&from, layout, size, self.texture(through)?, place))
            .map_err(of_rt)?;
        blit.end_encoding();
        self.commit(command_buffer)
    }

    fn kernel_reads(&mut self, through: usize, at: usize, queue: usize) -> Answer<()> {
        let out = self.side.shared_words(&[], WORDS)?;
        let command_buffer = self.queues[queue].command_buffer().map_err(of_rt)?;
        let mut encoder = compute(&command_buffer, rt::DispatchType::Serial, &self.texels)?;
        (encoder.set_texture(Some(self.texture(through)?), 0)).map_err(of_rt)?;
        encoder.set_buffer(Some(&out), 0, 0).map_err(of_rt)?;
        let side = [SIDE, SIDE, 1];
        encoder.dispatch_threads(side, side).map_err(of_rt)?;
        encoder.end_encoding();
        self.results.insert(at, out);
        self.commit(command_buffer)
    }

    fn result(&mut self, at: usize) -> Answer<Vec<u32>> {
        words_of(&self.results[&at], WORDS)
    }
}

impl RtSide<'_> {
    /// [`crate::case::Side::surface_turns`].
    pub(super) fn answer_surface_turns(&mut self, turns: Turns, library: Handle) -> Answer<Facts> {
        let side: &RtSide<'_> = self;
        let surfaces = (0..SURFACES).map(|_| side.scratch(rt::MemoryClass::Shared, BYTES as u64));
        let mut on = Rt {
            side,
            queues: (0..QUEUES)
                .map(|_| side.own_queue())
                .collect::<Answer<_>>()?,
            surfaces: surfaces.collect::<Answer<_>>()?,
            textures: [const { None }; TEXTURES],
            drawing: side.rectangle(library)?,
            texels: side.state_named(library, "apr_texels")?,
            committed: Vec::new(),
            results: BTreeMap::new(),
        };
        run(turns, &mut on)
    }
}
