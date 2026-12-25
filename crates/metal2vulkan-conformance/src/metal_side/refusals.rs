//! Metal's side of [`crate::case::Side::refusal_probe`] ([`crate::refusals`]).

use super::api_probes::{write_bytes, Buffer};
use super::{command_buffer_of, completion_channel, new_queue, settled, MetalSide};
use crate::api_probes::Facts;
use crate::case::{Answer, Failure};
use crate::queue_orders::BOUND;
use crate::refusals::{
    last_place, pattern, unsignalled_waits, RefusalProbe, Shape, Waited, HEAP_BYTES, HEAP_TEXELS,
    PLACES, READ_BACK, READ_BYTES, ROW, TEXELS,
};
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLDevice, MTLHeap, MTLHeapDescriptor,
    MTLHeapType, MTLOrigin, MTLPixelFormat, MTLRegion, MTLResourceOptions, MTLSharedEvent, MTLSize,
    MTLStorageMode, MTLTexture, MTLTextureDescriptor, MTLTextureUsage,
};
use std::ptr::NonNull;
use std::time::Duration;

/// The descriptor of a texture of `shape`, read by shaders.
fn described(shape: Shape, storage: MTLStorageMode) -> Retained<MTLTextureDescriptor> {
    let format = MTLPixelFormat::RGBA8Unorm;
    // SAFETY: extents Metal takes.
    let descriptor = unsafe {
        match shape {
            Shape::Texels(texels) => {
                MTLTextureDescriptor::textureBufferDescriptorWithPixelFormat_width_resourceOptions_usage(
                    format,
                    texels as usize,
                    MTLResourceOptions::empty(),
                    MTLTextureUsage::ShaderRead,
                )
            }
            Shape::Rows(rows) => {
                MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                    format,
                    TEXELS as usize,
                    rows as usize,
                    false,
                )
            }
        }
    };
    descriptor.setUsage(MTLTextureUsage::ShaderRead);
    descriptor.setStorageMode(storage);
    descriptor
}

/// An event and the queue whose command buffers signal it.
struct Signalled {
    event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
}

impl Waited for Signalled {
    fn set(&self, value: u64) {
        self.event.setSignaledValue(value);
    }

    fn signalled_by_the_gpu(&self, value: u64) -> Answer<()> {
        let command_buffer = command_buffer_of(&self.queue)?;
        command_buffer.encodeSignalEvent_value(ProtocolObject::from_ref(&*self.event), value);
        let done = completion_channel(&command_buffer);
        command_buffer.commit();
        settled(&done, &command_buffer);
        Ok(())
    }

    fn value(&self) -> u64 {
        self.event.signaledValue()
    }

    fn wait(&self, value: u64, timeout: Duration) -> bool {
        (self.event).waitUntilSignaledValue_timeoutMS(value, timeout.as_millis() as u64)
    }
}

impl MetalSide {
    /// [`crate::case::Side::refusal_probe`].
    pub(super) fn answer_refusal(&mut self, probe: RefusalProbe) -> Answer<Facts> {
        autoreleasepool(|_| match probe {
            RefusalProbe::PastTheirMemory => self.past_their_memory(),
            RefusalProbe::UnsignalledWaits => {
                let event = (self.device.newSharedEvent())
                    .ok_or_else(|| Failure::named("NewSharedEvent", "returned nil"))?;
                let queue = new_queue(&self.device)?;
                unsignalled_waits(&Signalled { event, queue }, BOUND)
            }
        })
    }

    fn past_their_memory(&self) -> Answer<Facts> {
        let mut facts = Facts::new();
        let mut held = None;
        for place in PLACES {
            let buffer: Buffer =
                self.probe_buffer(place.length, MTLResourceOptions::StorageModeShared)?;
            write_bytes(&buffer, 0, &pattern(place.length));
            let descriptor = described(place.shape, MTLStorageMode::Shared);
            let (offset, pitch) = (place.offset as usize, place.pitch() as usize);
            let texture =
                buffer.newTextureWithDescriptor_offset_bytesPerRow(&descriptor, offset, pitch);
            facts = facts.truth(format!("{}/made", place.name), texture.is_some());
            if place == READ_BACK {
                held = texture;
            }
        }
        let of_heap = MTLHeapDescriptor::new();
        of_heap.setType(MTLHeapType::Placement);
        of_heap.setStorageMode(MTLStorageMode::Private);
        of_heap.setSize(HEAP_BYTES as usize);
        let heap = (self.device.newHeapWithDescriptor(&of_heap))
            .ok_or_else(|| Failure::named("NewHeapWithDescriptor", "returned nil"))?;
        let descriptor = described(Shape::Texels(HEAP_TEXELS), MTLStorageMode::Private);
        let fits = (self.device).heapTextureSizeAndAlignWithDescriptor(&descriptor);
        let align = fits.align as u64;
        let last = last_place(fits.size as u64, align);
        for (name, at) in [("last-place", last), ("past-its-end", last + align)] {
            // SAFETY: an aligned offset; a texture past the heap's end is what is asked about.
            let texture = unsafe { heap.newTextureWithDescriptor_offset(&descriptor, at as usize) };
            facts = facts.truth(format!("heap/texels/{name}/made"), texture.is_some());
        }
        let texture = held.ok_or_else(|| Failure::named("NewTexture", READ_BACK.name))?;
        let region = MTLRegion {
            origin: MTLOrigin { x: 0, y: 0, z: 0 },
            size: MTLSize {
                width: TEXELS as usize,
                height: (READ_BYTES / ROW) as usize,
                depth: 1,
            },
        };
        let mut bytes = vec![0; READ_BYTES as usize];
        // SAFETY: the bytes hold the region's rows.
        unsafe {
            texture.getBytes_bytesPerRow_fromRegion_mipmapLevel(
                NonNull::from(&mut bytes[..]).cast(),
                ROW as usize,
                region,
                0,
            );
        }
        Ok(facts.bytes("rows/to-the-last-byte/read-back", bytes))
    }
}
