//! The rt side of [`crate::case::Side::refusal_probe`] ([`crate::refusals`]).

use super::api_probes::write_bytes;
use super::events::{of_rt, settled};
use super::states::refuses_as_metal;
use super::work::heap_of;
use super::RtSide;
use crate::api_probes::Facts;
use crate::case::{Answer, Failure};
use crate::event_orders::COMPLETION;
use crate::queue_orders::BOUND;
use crate::refusals::{
    last_place, pattern, unsignalled_waits, RefusalProbe, Shape, Waited, HEAP_BYTES, HEAP_TEXELS,
    PLACES, READ_BACK, READ_BYTES, ROW, TEXELS,
};
use crate::work::Storage;
use metal2vulkan_runtime as rt;
use std::time::Duration;

/// The texture made, or `None` where the runtime refuses it as Metal answers nil.
fn made(texture: Result<rt::Texture, rt::Error>) -> Answer<Option<rt::Texture>> {
    match texture {
        Ok(texture) => Ok(Some(texture)),
        Err(error) if refuses_as_metal(&error) => Ok(None),
        Err(error) => Err(of_rt(error)),
    }
}

/// The descriptor of a texture of `shape`, read by shaders.
fn described(shape: Shape, storage: rt::StorageMode) -> rt::TextureDescriptor {
    let (texture_type, width, height) = match shape {
        Shape::Texels(texels) => (rt::TextureType::TextureBuffer, texels, 1),
        Shape::Rows(rows) => (rt::TextureType::Type2D, TEXELS, rows),
    };
    let format = rt::PixelFormat::RGBA8Unorm;
    let mut descriptor = rt::TextureDescriptor::new(texture_type, format, width, height);
    descriptor.usage = rt::TextureUsage::SHADER_READ;
    descriptor.storage_mode = storage;
    descriptor
}

/// An event and the queue whose command buffers signal it.
struct Signalled {
    event: rt::SharedEvent,
    queue: rt::CommandQueue,
}

impl Waited for Signalled {
    fn set(&self, value: u64) {
        self.event.set_signaled_value(value);
    }

    fn signalled_by_the_gpu(&self, value: u64) -> Answer<()> {
        let command_buffer = self.queue.command_buffer().map_err(of_rt)?;
        (command_buffer.encode_signal_event(self.event.as_event(), value)).map_err(of_rt)?;
        command_buffer.commit().map_err(of_rt)?;
        settled(&command_buffer, COMPLETION);
        Ok(())
    }

    fn value(&self) -> u64 {
        self.event.signaled_value()
    }

    fn wait(&self, value: u64, timeout: Duration) -> bool {
        (self.event.wait_until_signaled_value(value, timeout)).unwrap_or(false)
    }
}

impl RtSide<'_> {
    /// [`crate::case::Side::refusal_probe`].
    pub(super) fn answer_refusal(&mut self, probe: RefusalProbe) -> Answer<Facts> {
        match probe {
            RefusalProbe::PastTheirMemory => self.past_their_memory(),
            RefusalProbe::UnsignalledWaits => {
                let event = self.on.device.new_shared_event().map_err(of_rt)?;
                let queue = self.own_queue()?;
                unsignalled_waits(&Signalled { event, queue }, BOUND)
            }
        }
    }

    fn past_their_memory(&self) -> Answer<Facts> {
        let device = &self.on.device;
        let index = || Some(self.on.next_index(rt::IndexClass::Texture));
        let mut facts = Facts::new();
        let mut held = None;
        for place in PLACES {
            let buffer = self.scratch(rt::MemoryClass::Shared, place.length)?;
            write_bytes(&buffer, 0, &pattern(place.length))?;
            let descriptor = described(place.shape, rt::StorageMode::Shared);
            let texture = buffer.new_texture(&descriptor, index(), place.offset, place.pitch());
            let texture = made(texture)?;
            facts = facts.truth(format!("{}/made", place.name), texture.is_some());
            if place == READ_BACK {
                held = texture;
            }
        }
        let (_block, heap) = heap_of(self.on, HEAP_BYTES, Storage::Private)?;
        let descriptor = described(Shape::Texels(HEAP_TEXELS), rt::StorageMode::Private);
        let fits = (device.heap_texture_size_and_align(&descriptor)).map_err(of_rt)?;
        let last = last_place(fits.size, fits.align);
        for (name, at) in [("last-place", last), ("past-its-end", last + fits.align)] {
            let texture = made(device.new_heap_texture(&descriptor, index(), heap, at))?;
            facts = facts.truth(format!("heap/texels/{name}/made"), texture.is_some());
        }
        let texture = held.ok_or_else(|| Failure::named("NewTexture", READ_BACK.name))?;
        let rows = (READ_BYTES / ROW) as u32;
        let region = rt::Region {
            origin: [0; 3],
            size: [TEXELS, rows, 1],
        };
        let mut bytes = vec![0; READ_BYTES as usize];
        (texture.get_bytes(&mut bytes, ROW, 0, region, 0, 0)).map_err(of_rt)?;
        Ok(facts.bytes("rows/to-the-last-byte/read-back", bytes))
    }
}
