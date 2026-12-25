//! Metal's side of [`crate::case::Side::surface_turns`] ([`crate::surface_turns`]).

use super::api_probes::{words_of, write_bytes, Buffer, CommandBuffer, Compute};
use super::{
    blit_encoder, command_buffer_of, completion_channel, compute_encoder, new_queue, settled, size,
    Completion, MetalSide,
};
use crate::api_probes::Facts;
use crate::case::{Answer, Failure, Handle};
use crate::event_orders::{Status, COMPLETED};
use crate::metal_surface::Surface;
use crate::surface_turns::{
    run, Rect, Turning, Turns, BYTES, QUEUES, ROW, SIDE, SURFACES, TEXTURES,
};
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLDevice, MTLLoadAction, MTLOrigin, MTLPixelFormat,
    MTLPrimitiveType, MTLRenderCommandEncoder, MTLRenderPassDescriptor, MTLRenderPipelineState,
    MTLSize, MTLStorageMode, MTLStoreAction, MTLTexture, MTLTextureDescriptor, MTLTextureUsage,
};
use std::collections::BTreeMap;

/// The words a kernel's read of a whole texture gives.
const WORDS: usize = (SIDE * SIDE) as usize;

/// What a program runs on.
struct Metal<'a> {
    side: &'a MetalSide,
    queues: Vec<Retained<ProtocolObject<dyn MTLCommandQueue>>>,
    surfaces: Vec<Surface>,
    textures: [Option<Retained<ProtocolObject<dyn MTLTexture>>>; TEXTURES],
    drawing: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    texels: Compute,
    committed: Vec<(CommandBuffer, Completion)>,
    results: BTreeMap<usize, Buffer>,
}

/// IOSurface's own refusal.
fn refused(error: String) -> Failure {
    Failure::named("IOSurface", error)
}

impl Metal<'_> {
    fn texture(&self, through: usize) -> Answer<&ProtocolObject<dyn MTLTexture>> {
        (self.textures[through].as_deref())
            .ok_or_else(|| Failure::named("NoSuchTexture", through.to_string()))
    }

    fn commit(&mut self, command_buffer: CommandBuffer) {
        let done = completion_channel(&command_buffer);
        command_buffer.commit();
        self.committed.push((command_buffer, done));
    }
}

impl Turning for Metal<'_> {
    fn make(&mut self, through: usize, surface: usize) -> Answer<()> {
        // SAFETY: a width and a height Metal takes.
        let descriptor = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::RGBA8Unorm,
                SIDE as usize,
                SIDE as usize,
                false,
            )
        };
        descriptor.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::RenderTarget);
        descriptor.setStorageMode(MTLStorageMode::Shared);
        let texture = (self.side).texture_of_surface(&descriptor, &self.surfaces[surface])?;
        self.textures[through] = Some(texture);
        Ok(())
    }

    fn release(&mut self, through: usize) {
        self.textures[through] = None;
    }

    fn settle(&mut self) -> Answer<()> {
        for (command_buffer, done) in self.committed.drain(..) {
            let status = settled(&done, &command_buffer);
            if status != Status::read(COMPLETED) {
                return Err(Failure::named("CommandBuffer", format!("{status:?}")));
            }
        }
        Ok(())
    }

    fn cpu_writes(&mut self, surface: usize, of: Rect, bytes: &[u8]) -> Answer<()> {
        let [x, y] = of.at.map(|at| at as usize);
        let row = of.size[0] as usize * 4;
        (self.surfaces[surface].write_rows(y * ROW + x * 4, ROW, row, bytes)).map_err(refused)
    }

    fn cpu_reads(&mut self, surface: usize, read_only: bool) -> Answer<Vec<u8>> {
        let surface = &self.surfaces[surface];
        match read_only {
            true => surface.read(BYTES),
            false => surface.read_under_a_lock_for_writing(BYTES),
        }
        .map_err(refused)
    }

    fn draw(&mut self, through: usize, words: [u32; 8], queue: usize) -> Answer<()> {
        let from = self.side.shared_words(&words, words.len())?;
        let command_buffer = command_buffer_of(&self.queues[queue])?;
        let pass = MTLRenderPassDescriptor::renderPassDescriptor();
        // SAFETY: attachment 0 is inside the fixed-size array every descriptor holds.
        let colour = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        colour.setTexture(Some(self.texture(through)?));
        colour.setLoadAction(MTLLoadAction::Load);
        colour.setStoreAction(MTLStoreAction::Store);
        let encoder = (command_buffer.renderCommandEncoderWithDescriptor(&pass))
            .ok_or_else(|| Failure::named("RenderCommandEncoder", "returned nil"))?;
        encoder.setRenderPipelineState(&self.drawing);
        // SAFETY: the vertex function reads the buffer's first 16 bytes, the fragment function the
        // 16 after them; the rectangle is six vertices.
        unsafe {
            encoder.setVertexBuffer_offset_atIndex(Some(&from), 0, 0);
            encoder.setFragmentBuffer_offset_atIndex(Some(&from), 16, 0);
            encoder.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 6);
        }
        encoder.endEncoding();
        self.commit(command_buffer);
        Ok(())
    }

    fn copy(&mut self, through: usize, of: Rect, bytes: &[u8], queue: usize) -> Answer<()> {
        let from = self.side.shared_words(&[], bytes.len() / 4)?;
        write_bytes(&from, 0, bytes);
        let command_buffer = command_buffer_of(&self.queues[queue])?;
        let blit = blit_encoder(&command_buffer)?;
        let [width, height] = of.size.map(|size| size as usize);
        // SAFETY: the buffer holds the rectangle's rows, and the rectangle lies in the texture.
        unsafe {
            blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                &from,
                0,
                width * 4,
                bytes.len(),
                MTLSize {
                    width,
                    height,
                    depth: 1,
                },
                self.texture(through)?,
                0,
                0,
                MTLOrigin {
                    x: of.at[0] as usize,
                    y: of.at[1] as usize,
                    z: 0,
                },
            );
        }
        blit.endEncoding();
        self.commit(command_buffer);
        Ok(())
    }

    fn kernel_reads(&mut self, through: usize, at: usize, queue: usize) -> Answer<()> {
        let out = self.side.shared_words(&[], WORDS)?;
        let command_buffer = command_buffer_of(&self.queues[queue])?;
        let encoder = compute_encoder(&command_buffer)?;
        encoder.setComputePipelineState(&self.texels);
        // SAFETY: the kernel reads the texture's texels and writes a word for each into the buffer.
        unsafe {
            encoder.setTexture_atIndex(Some(self.texture(through)?), 0);
            encoder.setBuffer_offset_atIndex(Some(&out), 0, 0);
        }
        let side = size([SIDE, SIDE, 1]);
        encoder.dispatchThreads_threadsPerThreadgroup(side, side);
        encoder.endEncoding();
        self.results.insert(at, out);
        self.commit(command_buffer);
        Ok(())
    }

    fn result(&mut self, at: usize) -> Answer<Vec<u32>> {
        Ok(words_of(&self.results[&at], WORDS))
    }
}

impl MetalSide {
    /// [`crate::case::Side::surface_turns`].
    pub(super) fn answer_surface_turns(&mut self, turns: Turns, library: Handle) -> Answer<Facts> {
        let side: &MetalSide = self;
        let surface = || -> Answer<Surface> {
            let (extent, row) = ([SIDE, SIDE], ROW as u32);
            let surface =
                Surface::single_plane(Some(*b"RGBA"), extent, 4, row, 0).map_err(refused)?;
            surface.is_as_asked(extent, row).map_err(refused)?;
            Ok(surface)
        };
        autoreleasepool(|_| {
            let mut on = Metal {
                side,
                queues: (0..QUEUES)
                    .map(|_| new_queue(&side.device))
                    .collect::<Answer<_>>()?,
                surfaces: (0..SURFACES).map(|_| surface()).collect::<Answer<_>>()?,
                textures: [const { None }; TEXTURES],
                drawing: side.rectangle(library)?,
                texels: side.state_named(library, "apr_texels")?,
                committed: Vec::new(),
                results: BTreeMap::new(),
            };
            run(turns, &mut on)
        })
    }
}
