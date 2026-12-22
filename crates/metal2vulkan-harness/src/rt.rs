//! The runtime (`metal2vulkan-runtime`) behind the harness's traits.
//!
//! The runtime places a buffer where its consumer says, in a block the consumer took
//! (`Device::take_block`, `Device::new_buffer`); the harness is that consumer here. It places each
//! buffer at the lowest free range of a block of its storage mode that holds it, at a multiple of
//! 256 bytes, taking a block of `MemoryClass::block_len` (16 MiB) when none does, as a guest's
//! allocator takes chunks of that length, and a block of its own for a buffer longer than that. A dropped buffer frees its range at once, or releases its dedicated block: the
//! harness drops a buffer only once the work that used it has completed, as Metal frees a
//! buffer's memory only then. So a buffer made after one of the same length was dropped takes
//! the same range, which the runtime zeroes as `newBufferWithLength:options:` does, as it zeroes a
//! buffer in a block of its own.
//!
//! A `Managed` buffer is the runtime's (`Device::new_managed_buffer`) over a range of a Shared
//! block: its `contents` are the CPU's bytes, which the harness writes and names with
//! `did_modify_range`. Where the device is neither integrated nor a CPU the runtime keeps a device
//! copy, which the next commit brings up to date, at a range of a Private block the harness places
//! as it places a Private buffer of the same length, and frees with the buffer.
//!
//! Its known gaps and the device's limits (`Error::Unsupported`, `Error::Limit`) are typed
//! refusals ([`Refused`]); its other errors are failures.
//!
//! The runtime places a texture or a sampler state at the index its consumer gives, from the
//! consumer's grants, and asks it for the index of each sampler a pipeline state numbers. The
//! harness grants itself every texture index and every sampler index once the device is made
//! (`Indices`): each texture a shader reaches takes the next texture index and each sampler state
//! the next sampler index, round each class's range, and a constexpr sampler the index the first
//! state that numbered its state words took, as Metal gives an equal one the same ID; a sampler
//! state passes over a constexpr sampler's index. A texture read's or write's numbered sampler takes nothing at its index: 0.
//!
//! The harness makes no heap and no texture over a buffer on the runtime: a plan with such a
//! texture is refused ([`Refused`]).

mod churn;
mod own;

#[cfg(test)]
pub(crate) use own::{
    a_gaps, holds_unit_ahead, idle_counts, quiet_frees_ended, two_queues_report, Gaps, Part,
};

use crate::authored::OwnRow;
use crate::plan::{self, Constant, TextureSource};
use crate::run::OwnReport;
use crate::{Code, Refused, Result, Size, Storage, Waits};
use ash::vk;
use metal2vulkan_runtime as rt;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;
use std::ptr::NonNull;
use std::rc::Rc;

/// The alignment of each buffer's offset in its block: the largest
/// `minStorageBufferOffsetAlignment` Vulkan allows.
const ALIGN: u64 = 256;

/// The command buffers a queue holds at once: `newCommandQueue`'s.
const QUEUE_COMMAND_BUFFERS: u32 = 64;

/// The runtime's `error` as the harness's: a known gap or a device limit is a typed refusal.
pub(crate) fn error(error: rt::Error) -> crate::Error {
    match error {
        rt::Error::Unsupported(_) | rt::Error::Limit(_) => Box::new(Refused(error.to_string())),
        error => Box::new(error),
    }
}

/// A size as the runtime takes it; past 32 bits on an axis, a typed refusal.
pub(crate) fn size(size: Size) -> Result<[u32; 3]> {
    let [x, y, z] = size.map(u32::try_from);
    match (x, y, z) {
        (Ok(x), Ok(y), Ok(z)) => Ok([x, y, z]),
        _ => Err(Box::new(Refused(format!(
            "{size:?} is past the 32-bit sizes the runtime takes"
        )))),
    }
}

/// The runtime's `MTLCreateSystemDefaultDevice`: the first physical device of the most
/// preferred type (discrete, integrated, virtual, CPU, other) that opens, in the loader's order
/// within a type, with its cache directory `store` where one is given
/// (else none).
pub fn system_default(store: Option<&Path>) -> Result<Device> {
    let instance = rt::Instance::new(&[])?;
    let (_, vk_instance) = instance.raw();
    let mut candidates: Vec<(u8, String, rt::PhysicalDevice)> = (instance.physical_devices()?)
        .into_iter()
        .map(|physical| {
            // SAFETY: `physical` is one of the instance's physical devices, and the instance is
            // live.
            let properties = unsafe { vk_instance.get_physical_device_properties(physical.raw()) };
            let rank = match properties.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 0,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
                vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
                vk::PhysicalDeviceType::CPU => 3,
                _ => 4,
            };
            let name = (properties.device_name_as_c_str()).map_or_else(
                |_| "?".to_owned(),
                |name| name.to_string_lossy().into_owned(),
            );
            (rank, name, physical)
        })
        .collect();
    candidates.sort_by_key(|(rank, ..)| *rank);
    let mut refused = Vec::new();
    for (_, name, physical) in candidates {
        let mut options = rt::DeviceOptions::default();
        options.pipeline_cache_dir = store.map(Path::to_path_buf);
        match rt::Device::new(&physical, options) {
            Ok(device) => {
                for class in [rt::IndexClass::Texture, rt::IndexClass::Sampler] {
                    let range = class.range();
                    device.grant_indices(class, range.start, range.end - range.start)?;
                }
                return Ok(Device {
                    physical,
                    indices: RefCell::new(Indices::default()),
                    heap: Rc::new(RefCell::new(Heap {
                        device: device.clone(),
                        blocks: Vec::new(),
                    })),
                    device,
                    name,
                });
            }
            Err(why) => refused.push(format!("{name}: {why}")),
        }
    }
    Err(format!("no physical device opens: {}", refused.join("; ")).into())
}

/// The runtime's device, with the harness's placements in its blocks.
pub struct Device {
    device: rt::Device,
    /// Its physical device, which each row of the runtime's own opens a device of its own on.
    physical: rt::PhysicalDevice,
    name: String,
    heap: Rc<RefCell<Heap>>,
    indices: RefCell<Indices>,
}

/// The texture and sampler indices the harness hands out (the module's docs): the last index of
/// each class taken, and each constexpr sampler's index by its state words.
#[derive(Default)]
struct Indices {
    texture: u32,
    sampler: u32,
    constexprs: HashMap<[u64; 2], u32>,
}

impl Indices {
    /// The last index of `class` taken.
    fn last(&mut self, class: rt::IndexClass) -> &mut u32 {
        match class {
            rt::IndexClass::Sampler => &mut self.sampler,
            _ => &mut self.texture,
        }
    }

    /// The next index of `class` after `last`, past the end back to its first; a sampler index a
    /// constexpr sampler took is passed over.
    fn next(&self, class: rt::IndexClass, last: u32) -> u32 {
        let range = class.range();
        let mut index = last;
        loop {
            index = match index + 1 {
                next if range.contains(&next) => next,
                _ => range.start,
            };
            if class != rt::IndexClass::Sampler || !self.constexprs.values().any(|&i| i == index) {
                return index;
            }
        }
    }
}

impl Device {
    /// A `Managed` buffer over `length` bytes at `bytes` of a Shared block, its device copy at
    /// `copy` of a Private block where the device keeps one: its bytes zeroed as a zeroed Shared
    /// buffer over them zeroes them, and its device copy zeroed with nothing copied.
    fn new_managed_buffer(
        &self,
        bytes: (rt::BlockId, u64),
        copy: Option<(rt::BlockId, u64)>,
        length: u64,
    ) -> std::result::Result<rt::Buffer, rt::Error> {
        drop(self.device.new_buffer(bytes.0, bytes.1, length, Some(0))?);
        self.device.new_managed_buffer(bytes, copy, length, 0)
    }

    /// `make` at the next index of `class`, round the class's range: an object made there takes
    /// the index from an earlier one, which the harness's workloads, each making far fewer objects
    /// than the range holds, do not keep that long.
    fn place<T>(
        &self,
        class: rt::IndexClass,
        make: impl Fn(u32) -> std::result::Result<T, rt::Error>,
    ) -> Result<T> {
        let index = {
            let mut indices = self.indices.borrow_mut();
            let last = *indices.last(class);
            let index = indices.next(class, last);
            *indices.last(class) = index;
            index
        };
        make(index).map_err(error)
    }

    /// The indices of a pipeline state's numbered samplers: a constexpr sampler takes the index
    /// its state words took first; a read's or a write's sampler takes nothing at its index.
    fn sampler_ids(
        &self,
        samplers: &[rt::NumberedSampler],
    ) -> std::result::Result<Vec<u32>, rt::Error> {
        let mut indices = self.indices.borrow_mut();
        let ids = samplers.iter().map(|sampler| match sampler {
            rt::NumberedSampler::Constexpr(words) => match indices.constexprs.get(words) {
                Some(&index) => index,
                None => {
                    let index = indices.next(rt::IndexClass::Sampler, indices.sampler);
                    indices.sampler = index;
                    indices.constexprs.insert(*words, index);
                    index
                }
            },
            _ => 0,
        });
        Ok(ids.collect())
    }
}

/// `MTLBuffer`: the runtime's buffer, and its place and a `Managed` buffer's device copy's, freed
/// when it is dropped.
pub struct Buffer {
    buffer: rt::Buffer,
    placed: Placed,
    copy: Option<Placed>,
    heap: Rc<RefCell<Heap>>,
}

/// The blocks the harness took, each with its free ranges.
struct Heap {
    device: rt::Device,
    blocks: Vec<Block>,
}

/// A pooled block the harness took.
struct Block {
    block: rt::Block,
    class: rt::MemoryClass,
    free: Ranges,
}

/// Where a buffer lies.
enum Placed {
    /// A range of a pooled block.
    Pooled {
        block: rt::BlockId,
        range: Range<u64>,
    },
    /// A dedicated block of its own, whose handle the buffer holds: the runtime frees it once the
    /// handle, the buffer and the work that used it are gone.
    Dedicated(rt::Block),
}

impl Placed {
    /// The block's number and the buffer's offset in it.
    fn at(&self) -> (rt::BlockId, u64) {
        match self {
            Placed::Pooled { block, range } => (*block, range.start),
            Placed::Dedicated(block) => (block.id, 0),
        }
    }
}

impl Heap {
    /// A place for a buffer of `length` bytes in `class` memory.
    fn place(&mut self, class: rt::MemoryClass, length: u64) -> Result<Placed> {
        if length > class.block_len() {
            let block = self.device.take_block(class, length).map_err(error)?;
            return Ok(Placed::Dedicated(block));
        }
        let span = length.next_multiple_of(ALIGN);
        let found = (self.blocks.iter_mut())
            .filter(|block| block.class == class)
            .find_map(|block| Some((block.block.id, block.free.take(span)?)));
        let (block, start) = match found {
            Some(found) => found,
            None => {
                let block = (self.device.take_block(class, class.block_len())).map_err(error)?;
                let mut free = Ranges::new(block.len);
                let start =
                    (free.take(span)).ok_or("a new pooled block is shorter than a buffer")?;
                let id = block.id;
                self.blocks.push(Block { block, class, free });
                (id, start)
            }
        };
        Ok(Placed::Pooled {
            block,
            range: start..start + span,
        })
    }

    /// Frees `placed`'s range of a pooled block; a dedicated block goes with its handle, which
    /// `placed` holds.
    fn free(&mut self, placed: &Placed) {
        if let Placed::Pooled { block, range } = placed {
            let pooled = (self.blocks.iter_mut())
                .find(|kept| kept.block.id == *block)
                .expect("the harness keeps every pooled block it placed a buffer in");
            pooled.free.give(range.clone());
        }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        let mut heap = self.heap.borrow_mut();
        heap.free(&self.placed);
        if let Some(copy) = &self.copy {
            heap.free(copy);
        }
    }
}

/// A block's free ranges, in order, none touching another.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Ranges(pub(crate) Vec<Range<u64>>);

impl Ranges {
    /// A block of `len` bytes, all free.
    pub(crate) fn new(len: u64) -> Ranges {
        Ranges(std::iter::once(0..len).collect())
    }

    /// The start of the lowest free range at least `len` bytes long, its first `len` bytes taken;
    /// `None` where no free range is that long.
    pub(crate) fn take(&mut self, len: u64) -> Option<u64> {
        let at = self
            .0
            .iter()
            .position(|free| free.end - free.start >= len)?;
        let start = self.0[at].start;
        if self.0[at].end - start == len {
            self.0.remove(at);
        } else {
            self.0[at].start += len;
        }
        Some(start)
    }

    /// Gives `range`, a taken one, back, merged with the free ranges it touches.
    pub(crate) fn give(&mut self, range: Range<u64>) {
        let at = self.0.partition_point(|free| free.start < range.start);
        let mut range = range;
        if self.0.get(at).is_some_and(|next| next.start == range.end) {
            range.end = self.0.remove(at).end;
        }
        match at.checked_sub(1).map(|before| &mut self.0[before]) {
            Some(before) if before.end == range.start => before.end = range.end,
            _ => self.0.insert(at, range),
        }
    }
}

impl crate::Device for Device {
    type Buffer = Buffer;

    fn name(&self) -> String {
        self.name.clone()
    }

    /// Placed as the module's docs say, and zeroed by the runtime; a `Managed` buffer's bytes
    /// zeroed by the harness, and its device copy, where it has one, by the runtime.
    fn new_buffer(&self, length: u64, storage: Storage) -> Result<Buffer> {
        let class = match storage {
            Storage::Shared | Storage::Managed => rt::MemoryClass::Shared,
            Storage::Private => rt::MemoryClass::Private,
        };
        let placed = self.heap.borrow_mut().place(class, length)?;
        let copy = match storage {
            Storage::Managed if !self.device.has_unified_memory() => {
                match self
                    .heap
                    .borrow_mut()
                    .place(rt::MemoryClass::Private, length)
                {
                    Ok(copy) => Some(copy),
                    Err(why) => {
                        self.heap.borrow_mut().free(&placed);
                        return Err(why);
                    }
                }
            }
            _ => None,
        };
        let (block, start) = placed.at();
        let made = match storage {
            Storage::Managed => {
                self.new_managed_buffer((block, start), copy.as_ref().map(Placed::at), length)
            }
            Storage::Shared | Storage::Private => {
                self.device.new_buffer(block, start, length, Some(0))
            }
        };
        match made {
            Ok(buffer) => Ok(Buffer {
                buffer,
                placed,
                copy,
                heap: Rc::clone(&self.heap),
            }),
            Err(why) => {
                let mut heap = self.heap.borrow_mut();
                heap.free(&placed);
                if let Some(copy) = &copy {
                    heap.free(copy);
                }
                Err(error(why))
            }
        }
    }

    /// Its live buffers, and its live `VkDeviceMemory` blocks: those the harness holds, those
    /// its pool keeps ready or idle, and its own.
    fn gauges(&self) -> Vec<(&'static str, u64)> {
        named(self.device.counters().gauges())
    }

    /// `Gauges::threads`: its reaper, block-maker, submit and completion threads, and its cache
    /// directory's removal thread while one runs.
    fn threads(&self) -> Vec<u64> {
        let threads = self.device.counters().gauges().threads;
        threads.into_iter().filter(|&id| id != 0).collect()
    }

    /// The same gauges through the device's counters, which stay readable once it is torn down.
    fn gauges_after_drop(&self) -> Option<crate::GaugeReader> {
        let counters = self.device.counters();
        Some(Box::new(move || named(counters.gauges())))
    }

    /// `Metrics::stamps_not_available`: command buffers whose GPU times read none though their
    /// submission signalled; `Metrics::waits_behind_counter`: rounds in which the completion
    /// thread's host wait had not yet seen the value its counter read.
    fn totals(&self) -> Vec<(&'static str, u64)> {
        let metrics = self.device.counters().metrics();
        vec![
            ("stamps_not_available", metrics.stamps_not_available),
            ("waits_behind_counter", metrics.waits_behind_counter),
        ]
    }

    /// `Metrics::pipelines_created`.
    fn pipelines_created(&self) -> u64 {
        self.device.counters().metrics().pipelines_created
    }

    /// `Metrics`' passes (encoders), barriers, bytes copied and resolves, and its dispatches by
    /// the form their kernel reaches its buffers in: through set 0's storage buffers
    /// (`Metrics::bound_dispatches`) or at their device addresses
    /// (`Metrics::address_dispatches`).
    fn counts(&self) -> Vec<(&'static str, u64)> {
        let metrics = self.device.counters().metrics();
        vec![
            ("passes", metrics.passes),
            ("barriers", metrics.barriers),
            ("bytes_copied", metrics.bytes_copied),
            ("resolves", metrics.resolves),
            ("bound_dispatches", metrics.bound_dispatches),
            ("address_dispatches", metrics.address_dispatches),
        ]
    }

    /// `Metrics::submissions` (`vkQueueSubmit2` calls).
    fn submissions(&self) -> u64 {
        self.device.counters().metrics().submissions
    }

    /// `Metrics::submit_infos`.
    fn submit_infos(&self) -> Option<u64> {
        Some(self.device.counters().metrics().submit_infos)
    }

    /// `Metrics::consumer_allocations`, with their time and the longest.
    fn allocations(&self) -> Option<Waits> {
        let metrics = self.device.counters().metrics();
        Some(Waits {
            count: metrics.consumer_allocations,
            nanos: metrics.consumer_allocation_nanos,
            longest_nanos: metrics.consumer_allocation_max_nanos,
        })
    }

    /// `Metrics::first_use_waits`, with their time and the longest.
    fn first_use_waits(&self) -> Option<Waits> {
        let metrics = self.device.counters().metrics();
        Some(Waits {
            count: metrics.first_use_waits,
            nanos: metrics.first_use_wait_nanos,
            longest_nanos: metrics.first_use_wait_max_nanos,
        })
    }

    /// Each row of the runtime's own, on a device of its own (this module's `own`).
    fn own_row(&self, row: OwnRow) -> Option<Result<OwnReport>> {
        Some(own::run(&self.physical, row))
    }
}

/// A library is the translator's, as the runtime takes it; a function is its descriptor, with
/// its constant values.
impl crate::ComputeDevice for Device {
    type Library = rt::Library;
    type Function = rt::FunctionDescriptor;
    type ComputePipelineState = rt::ComputePipelineState;
    type CommandQueue = rt::CommandQueue;
    type CommandBuffer = rt::CommandBuffer;
    type ComputeCommandEncoder = rt::ComputeCommandEncoder;
    type BlitCommandEncoder = rt::BlitCommandEncoder;
    type Texture = rt::Texture;
    type SamplerState = rt::SamplerState;
    type RenderPipelineState = rt::RenderPipelineState;
    type RenderCommandEncoder = rt::RenderCommandEncoder;

    fn new_library(&self, code: Code<'_>) -> Result<rt::Library> {
        Ok(match code {
            Code::Metallib(bytes) => rt::Library::from_metallib(bytes)?,
            Code::Air(bytes) => rt::Library::from_air(bytes)?,
        })
    }

    fn new_compute_pipeline_state(
        &self,
        function: &rt::FunctionDescriptor,
        private: &[rt::FunctionDescriptor],
    ) -> Result<rt::ComputePipelineState> {
        let function = plan::with_private(function.clone(), private);
        let descriptor = rt::ComputePipelineDescriptor::new(rt::StageSource::Function(function));
        let state = (self.device)
            .new_compute_pipeline_state(&descriptor, |samplers| self.sampler_ids(samplers))
            .map_err(error)?;
        // The whole make, as a consumer makes a state: the creation, then its main pipeline.
        state.finish_pipeline().map_err(error)?;
        Ok(state)
    }

    fn new_render_pipeline_state(
        &self,
        vertex: &rt::FunctionDescriptor,
        fragment: &rt::FunctionDescriptor,
        color: rt::PixelFormat,
        samples: u32,
    ) -> Result<rt::RenderPipelineState> {
        let mut descriptor =
            rt::RenderPipelineDescriptor::new(rt::StageSource::Function(vertex.clone()));
        descriptor.fragment = Some(rt::StageSource::Function(fragment.clone()));
        descriptor.color_attachments[0] = Some(rt::ColorAttachmentDescriptor::new(color));
        descriptor.raster_sample_count = samples;
        let state = (self.device)
            .new_render_pipeline_state(&descriptor, |samplers| self.sampler_ids(samplers))
            .map_err(error)?;
        // The whole make, as a consumer makes a state: the creation, then its main pipelines.
        state.finish_pipeline().map_err(error)?;
        Ok(state)
    }

    fn new_command_queue(&self) -> Result<rt::CommandQueue> {
        (self.device)
            .new_command_queue(QUEUE_COMMAND_BUFFERS)
            .map_err(error)
    }

    fn new_texture(&self, texture: &plan::TexturePlan) -> Result<rt::Texture> {
        let refused = match texture.source {
            TextureSource::Plain => None,
            TextureSource::Heap => Some(
                "newTextureWithDescriptor: of a heap: the harness makes no heap on the runtime",
            ),
            TextureSource::OverBuffer => Some(
                "newTextureWithDescriptor:offset:bytesPerRow: of a buffer: the harness makes no \
                 texture over a buffer on the runtime",
            ),
            TextureSource::View { .. } => return Err("a view is made from its parent".into()),
            TextureSource::Buffer { .. } => {
                return Err("a texture buffer is made from its buffer".into());
            }
        };
        if let Some(refused) = refused {
            return Err(Box::new(Refused(refused.to_owned())));
        }
        let mut descriptor = rt::TextureDescriptor::new(
            texture.texture_type,
            texture.pixel_format,
            texture.width,
            texture.height,
        );
        descriptor.array_length = texture.array_length;
        descriptor.sample_count = texture.sample_count;
        descriptor.usage = texture.usage;
        descriptor.storage_mode = match texture.storage {
            Storage::Shared => rt::StorageMode::Shared,
            Storage::Managed => rt::StorageMode::Managed,
            Storage::Private => rt::StorageMode::Private,
        };
        match class(texture.pixel_format, texture.usage) {
            Some(class) => self.place(class, |index| {
                self.device.new_texture(&descriptor, Some(index))
            }),
            None => self.device.new_texture(&descriptor, None).map_err(error),
        }
    }

    /// At an index as [`new_texture`](crate::ComputeDevice::new_texture) places a texture.
    fn new_texture_buffer(
        &self,
        buffer: &Buffer,
        texture: &plan::TexturePlan,
    ) -> Result<rt::Texture> {
        let mut descriptor = rt::TextureDescriptor::new(
            rt::TextureType::TextureBuffer,
            texture.pixel_format,
            texture.width,
            1,
        );
        descriptor.usage = texture.usage;
        descriptor.storage_mode = match texture.storage {
            Storage::Shared => rt::StorageMode::Shared,
            Storage::Managed => rt::StorageMode::Managed,
            Storage::Private => rt::StorageMode::Private,
        };
        let row = texture
            .row_bytes()
            .ok_or("a texture buffer of an unknown format")?;
        let made = |index| buffer.buffer.new_texture(&descriptor, index, 0, row);
        match class(texture.pixel_format, texture.usage) {
            Some(class) => self.place(class, |index| made(Some(index))),
            None => made(None).map_err(error),
        }
    }

    /// At an index as [`new_texture`](crate::ComputeDevice::new_texture) places a texture.
    fn new_texture_view(
        &self,
        parent: &rt::Texture,
        texture: &plan::TexturePlan,
        slices: Range<u32>,
    ) -> Result<rt::Texture> {
        let (pixel_format, texture_type) = (texture.pixel_format, texture.texture_type);
        let view = |index| {
            parent.new_texture_view(pixel_format, texture_type, 0..1, slices.clone(), index)
        };
        match class(pixel_format, texture.usage) {
            Some(class) => self.place(class, |index| view(Some(index))),
            None => view(None).map_err(error),
        }
    }

    fn new_sampler_state(&self, sampler: plan::SamplerPlan) -> Result<rt::SamplerState> {
        let descriptor = sampler.descriptor();
        self.place(rt::IndexClass::Sampler, |index| {
            self.device.new_sampler_state(&descriptor, index)
        })
    }

    /// The runtime's host clock (`host_time`), on which it places its GPU timestamps through its
    /// calibration of the GPU's clock against it.
    fn host_time(&self) -> f64 {
        rt::host_time() as f64 / 1e9
    }
}

/// The index class of a texture of `pf` and `usage`, where shaders reach it, as the runtime takes
/// it: unknown usage is every usage; shader-read or shader-write usage, or a colour render target,
/// which a fragment function reads through its attachment; a depth or stencil target shaders
/// neither read nor write takes no index.
fn class(pf: rt::PixelFormat, usage: rt::TextureUsage) -> Option<rt::IndexClass> {
    let reached = rt::TextureUsage::SHADER_READ | rt::TextureUsage::SHADER_WRITE;
    let color_target = usage.contains(rt::TextureUsage::RENDER_TARGET)
        && !metal2vulkan::metal::format::is_depth_stencil(pf);
    (usage.is_empty() || usage.intersects(reached) || color_target)
        .then_some(rt::IndexClass::Texture)
}

impl crate::Texture for rt::Texture {
    fn replace_region(
        &self,
        slice: u32,
        [width, height]: [u32; 2],
        bytes: &[u8],
        bytes_per_row: u64,
    ) -> Result<()> {
        let region = rt::Region {
            origin: [0, 0, 0],
            size: [width, height, 1],
        };
        rt::Texture::replace_region(self, region, 0, slice, bytes.into(), bytes_per_row, 0)
            .map_err(error)
    }
}

impl crate::Library<Device> for rt::Library {
    fn new_function(&self, name: &str, constants: &[Constant]) -> Result<rt::FunctionDescriptor> {
        let mut descriptor = rt::FunctionDescriptor::new(self.function(name)?);
        if !constants.is_empty() {
            descriptor.constants = plan::values(constants)?;
            descriptor.specialized = true;
        }
        Ok(descriptor)
    }
}

impl crate::CommandQueue<Device> for rt::CommandQueue {
    fn command_buffer(&self) -> Result<rt::CommandBuffer> {
        rt::CommandQueue::command_buffer(self).map_err(error)
    }
}

/// The runtime gives times in nanoseconds of its host clock; the harness takes seconds.
impl crate::CommandBuffer<Device> for rt::CommandBuffer {
    fn compute_command_encoder(&self) -> Result<rt::ComputeCommandEncoder> {
        rt::CommandBuffer::compute_command_encoder(self, rt::DispatchType::Serial).map_err(error)
    }

    fn blit_command_encoder(&self) -> Result<rt::BlitCommandEncoder> {
        rt::CommandBuffer::blit_command_encoder(self).map_err(error)
    }

    fn render_command_encoder(
        &self,
        target: &rt::Texture,
        resolve: Option<&rt::Texture>,
    ) -> Result<rt::RenderCommandEncoder> {
        let mut d = rt::RenderPassDescriptor::default();
        let color = &mut d.color_attachments[0];
        color.texture = Some(target.clone());
        color.load_action = rt::LoadAction::Clear;
        color.store_action = match resolve {
            Some(_) => rt::StoreAction::MultisampleResolve,
            None => rt::StoreAction::Store,
        };
        color.resolve_texture = resolve.cloned();
        color.clear_color = rt::ClearColor::new(0.0, 0.0, 0.0, 0.0);
        rt::CommandBuffer::render_command_encoder(self, &d).map_err(error)
    }

    fn commit(&self) -> Result<()> {
        rt::CommandBuffer::commit(self).map_err(error)
    }

    fn wait_until_completed(&self) -> Result<()> {
        rt::CommandBuffer::wait_until_completed(self).map_err(error)?;
        match self.status() {
            rt::CommandBufferStatus::Completed => Ok(()),
            status => {
                Err(format!("the command buffer ended {status:?}: {:?}", self.error()).into())
            }
        }
    }

    fn gpu_start_time(&self) -> Result<f64> {
        Ok(rt::CommandBuffer::gpu_start_time(self) as f64 / 1e9)
    }

    fn gpu_end_time(&self) -> Result<f64> {
        Ok(rt::CommandBuffer::gpu_end_time(self) as f64 / 1e9)
    }

    fn add_completed_handler(&self, handler: Box<dyn FnOnce(f64) + Send>) -> Result<()> {
        rt::CommandBuffer::add_completed_handler(self, move |done| {
            let late = rt::host_time().saturating_sub(done.gpu_end_time());
            handler(late as f64 / 1e3)
        })
        .map_err(error)
    }

    fn add_scheduled_handler(&self, handler: Box<dyn FnOnce() + Send>) -> Result<()> {
        rt::CommandBuffer::add_scheduled_handler(self, move |_| handler()).map_err(error)
    }
}

/// A copy between a buffer and a texture as the runtime takes it: the buffer's layout, the
/// size and the texture's place.
fn buffer_copy(copy: &plan::BufferCopy) -> (rt::BufferLayout, [u32; 3], rt::TexturePlace) {
    let [width, height] = copy.size;
    let [x, y] = copy.origin;
    (
        rt::BufferLayout {
            offset: copy.offset,
            bytes_per_row: copy.bytes_per_row,
            bytes_per_image: copy.bytes_per_image,
        },
        [width, height, 1],
        rt::TexturePlace {
            slice: copy.slice,
            level: 0,
            origin: [x, y, 0],
        },
    )
}

impl crate::BlitCommandEncoder<Device> for rt::BlitCommandEncoder {
    fn copy_from_texture(
        &mut self,
        copy: &plan::TextureCopy,
        source: &rt::Texture,
        destination: &rt::Texture,
    ) -> Result<()> {
        let place = |slice, [x, y]: [u32; 2]| rt::TexturePlace {
            slice,
            level: 0,
            origin: [x, y, 0],
        };
        let [width, height] = copy.size;
        rt::BlitCommandEncoder::copy_from_texture(
            self,
            source,
            place(copy.source_slice, copy.source_origin),
            [width, height, 1],
            destination,
            place(copy.destination_slice, copy.destination_origin),
        )
        .map_err(error)
    }

    fn copy_from_buffer(
        &mut self,
        copy: &plan::BufferCopy,
        buffer: &Buffer,
        texture: &rt::Texture,
    ) -> Result<()> {
        let (layout, size, place) = buffer_copy(copy);
        rt::BlitCommandEncoder::copy_from_buffer(self, &buffer.buffer, layout, size, texture, place)
            .map_err(error)
    }

    fn copy_from_texture_to_buffer(
        &mut self,
        copy: &plan::BufferCopy,
        texture: &rt::Texture,
        buffer: &Buffer,
    ) -> Result<()> {
        let (layout, size, place) = buffer_copy(copy);
        rt::BlitCommandEncoder::copy_from_texture_to_buffer(
            self,
            texture,
            place,
            size,
            &buffer.buffer,
            layout,
        )
        .map_err(error)
    }

    fn fill_buffer(&mut self, buffer: &Buffer, range: Range<u64>, value: u8) -> Result<()> {
        rt::BlitCommandEncoder::fill_buffer(self, &buffer.buffer, range, value).map_err(error)
    }

    /// `synchronize_resource`: of a `Managed` buffer with a device copy, the copy into its CPU
    /// bytes; of any other buffer, nothing.
    fn synchronize_resource(&mut self, buffer: &Buffer) -> Result<()> {
        let resource = rt::Resource::Buffer(&buffer.buffer);
        rt::BlitCommandEncoder::synchronize_resource(self, resource).map_err(error)
    }

    fn end_encoding(self) -> Result<()> {
        rt::BlitCommandEncoder::end_encoding(self);
        Ok(())
    }
}

impl crate::RenderCommandEncoder<Device> for rt::RenderCommandEncoder {
    fn set_render_pipeline_state(&mut self, state: &rt::RenderPipelineState) -> Result<()> {
        rt::RenderCommandEncoder::set_render_pipeline_state(self, state).map_err(error)
    }

    fn set_vertex_buffer(&mut self, buffer: &Buffer, offset: u64, index: u32) -> Result<()> {
        rt::RenderCommandEncoder::set_vertex_buffer(self, Some(&buffer.buffer), offset, index)
            .map_err(error)
    }

    fn set_fragment_texture(&mut self, texture: &rt::Texture, index: u32) -> Result<()> {
        rt::RenderCommandEncoder::set_fragment_texture(self, Some(texture), index).map_err(error)
    }

    fn draw_triangles(&mut self, vertex_start: u32, vertex_count: u32) -> Result<()> {
        let triangle = rt::PrimitiveType::Triangle;
        rt::RenderCommandEncoder::draw_primitives(self, triangle, vertex_start, vertex_count, 1, 0)
            .map_err(error)
    }

    fn end_encoding(self) -> Result<()> {
        rt::RenderCommandEncoder::end_encoding(self);
        Ok(())
    }
}

impl crate::ComputeCommandEncoder<Device> for rt::ComputeCommandEncoder {
    fn set_compute_pipeline_state(&mut self, state: &rt::ComputePipelineState) -> Result<()> {
        rt::ComputeCommandEncoder::set_compute_pipeline_state(self, state).map_err(error)
    }

    fn set_buffer(&mut self, buffer: &Buffer, offset: u64, index: u32) -> Result<()> {
        rt::ComputeCommandEncoder::set_buffer(self, Some(&buffer.buffer), offset, index)
            .map_err(error)
    }

    fn set_bytes(&mut self, bytes: &[u8], index: u32) -> Result<()> {
        rt::ComputeCommandEncoder::set_bytes(self, bytes, index).map_err(error)
    }

    fn set_texture(&mut self, texture: &rt::Texture, index: u32) -> Result<()> {
        rt::ComputeCommandEncoder::set_texture(self, Some(texture), index).map_err(error)
    }

    /// The heap is the buffer's block, which the runtime takes for a heap.
    fn set_texture_handle(
        &mut self,
        texture: &rt::Texture,
        heap: Option<&Buffer>,
        index: u32,
    ) -> Result<()> {
        let id = texture.gpu_resource_id().to_bits().to_le_bytes();
        rt::ComputeCommandEncoder::set_bytes(self, &id, index).map_err(error)?;
        match heap {
            Some(buffer) => self.use_heap(buffer.buffer.block()),
            None => self.use_resource(rt::Resource::Texture(texture), rt::ResourceUsage::READ),
        }
        .map_err(error)
    }

    fn set_sampler_state(&mut self, sampler: &rt::SamplerState, index: u32) -> Result<()> {
        rt::ComputeCommandEncoder::set_sampler_state(self, Some(sampler), index).map_err(error)
    }

    fn set_threadgroup_memory_length(&mut self, length: u32, index: u32) -> Result<()> {
        rt::ComputeCommandEncoder::set_threadgroup_memory_length(self, length, index).map_err(error)
    }

    fn dispatch_threadgroups(&mut self, groups: Size, threads: Size) -> Result<()> {
        rt::ComputeCommandEncoder::dispatch_threadgroups(self, size(groups)?, size(threads)?)
            .map_err(error)
    }

    fn dispatch_threads(&mut self, threads: Size, per_group: Size) -> Result<()> {
        rt::ComputeCommandEncoder::dispatch_threads(self, size(threads)?, size(per_group)?)
            .map_err(error)
    }

    fn end_encoding(self) -> Result<()> {
        rt::ComputeCommandEncoder::end_encoding(self);
        Ok(())
    }
}

/// The gauges the harness reports, by name, which the matrix's `@drop` check and its reading
/// between the 100th and 200th runs cover: the counts of the object kinds a compute workload
/// makes or reaches (buffers, textures and their levels' elements, samplers, pipeline states and
/// their compiled contents and variants, command buffers, their timestamp query pools and bound
/// buffers' descriptor set pools, set 1's slots, memory blocks and events), and the render
/// contents, their pipeline libraries and attachment views, which none of its workloads makes. The kinds only draws,
/// passes, surfaces, imports, exports and indirect command buffers make are the churn rows'
/// besides these (`churn::recorded`). The byte and age gauges, which move with load, and the
/// thread ids are left out.
fn named(gauges: rt::Gauges) -> Vec<(&'static str, u64)> {
    vec![
        ("buffers", gauges.buffers),
        ("textures", gauges.textures),
        ("level_elements", gauges.level_elements),
        ("samplers", gauges.samplers),
        ("lod_clamp_variants", gauges.lod_clamp_variants),
        ("pipelines", gauges.pipelines),
        ("kernels", gauges.kernels),
        ("kernel_entries", gauges.kernel_entries),
        ("kernel_variants", gauges.kernel_variants),
        ("render_contents", gauges.render_contents),
        ("libraries", gauges.libraries),
        ("attachment_views", gauges.attachment_views),
        ("command_buffers", gauges.command_buffers),
        ("timestamp_pools", gauges.timestamp_pools),
        ("buffer_set_pools", gauges.buffer_set_pools),
        ("second_plane_sets", gauges.second_plane_sets),
        ("descriptor_slots", gauges.descriptor_slots),
        ("blocks", gauges.blocks),
        ("events", gauges.events),
        ("device_samplers", gauges.device_samplers),
    ]
}

impl crate::Buffer for Buffer {
    fn contents(&self) -> Option<NonNull<u8>> {
        self.buffer.contents()
    }

    /// `Buffer::did_modify_range`: the next commit takes the range's bytes into the device copy,
    /// where the buffer has one.
    fn did_modify_range(&self, offset: u64, length: u64) -> Result<()> {
        self.buffer.did_modify_range(offset, length).map_err(error)
    }
}
