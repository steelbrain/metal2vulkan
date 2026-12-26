//! The Vulkan commands a device test's thread records, each with what it names, in order: what a test
//! compares where two ways of encoding the same calls must record the same. A build under
//! `--cfg m2v_draws_checked` has it too, outside tests (`crate::render_encoder::checked`).
//!
//! A handle or an address that may differ between two recordings of the same calls is shown as what
//! it stands for: a handle by its place in the order the recording first named it, an address of the
//! parameter ring by the bytes there.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_void, CStr};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};

use ash::vk::{self, Handle};

use crate::Device;

/// Whether a device made from now has its commands recorded.
static RECORDING: AtomicBool = AtomicBool::new(cfg!(m2v_draws_checked));
/// The driver's commands of the device made last.
static DRIVER: Mutex<Option<Driver>> = Mutex::new(None);

thread_local! {
    /// What the thread records, while it does.
    static LOG: RefCell<Option<Log>> = const { RefCell::new(None) };
}

struct Log {
    device: Device,
    lines: Vec<String>,
    /// The place of each handle the recording named, by its type and value.
    named: HashMap<(vk::ObjectType, u64), usize>,
    queries: Vec<(vk::QueryPool, u32)>,
    /// Whether the driver records none of them.
    unrecorded: bool,
    /// The push constants' bytes as the pushes left them.
    pushed: [u8; 256],
}

impl Log {
    /// The place of `handle` in the order the recording first named each of its type.
    fn name<H: Handle>(&mut self, handle: H) -> String {
        let next = self.named.keys().filter(|(ty, _)| *ty == H::TYPE).count();
        let place = *(self.named)
            .entry((H::TYPE, handle.as_raw()))
            .or_insert(next);
        format!("{:?} {place}", H::TYPE)
    }

    /// The query `query` of `pool`, by its place in the order the recording first named each: the
    /// two recordings take theirs from other pages.
    fn query(&mut self, pool: vk::QueryPool, query: u32) -> String {
        let next = (self.queries.iter()).position(|held| *held == (pool, query));
        let place = next.unwrap_or_else(|| {
            self.queries.push((pool, query));
            self.queries.len() - 1
        });
        format!("query {place}")
    }

    /// Where `buffer` holds `offset`: the bytes there, for a buffer of the parameter ring.
    fn place(&mut self, buffer: vk::Buffer, offset: u64) -> String {
        let ring = &self.device.core().ring;
        match ring.bytes_at(|own| (own.buffer == buffer).then_some(offset)) {
            Some(bytes) => format!("the ring's {bytes:x?}"),
            None => format!("{} + {offset}", self.name(buffer)),
        }
    }

    /// The bytes pushed so far, which a draw or a dispatch reads: each address of the parameter ring,
    /// or word a buffer's field holds for one, as the bytes there. Shown at the command that reads
    /// them, as a push of the words that changed alone may split an address.
    fn pushed(&self) -> String {
        let ring = &self.device.core().ring;
        let mut shown = String::from("pushed");
        for word in self.pushed.as_chunks::<8>().0 {
            let word = u64::from_le_bytes(*word);
            // A buffer's field holds its address as `address_word` puts it.
            let held = (word != 0).then(|| {
                [word, word.wrapping_add(1 << 31)]
                    .iter()
                    .find_map(|address| {
                        ring.bytes_at(|own| {
                            (address.checked_sub(own.address)).filter(|offset| *offset < own.len)
                        })
                    })
            });
            shown += &match held.flatten() {
                Some(bytes) => format!(" the ring's {bytes:x?}"),
                None => format!(" {word:x}"),
            };
        }
        shown
    }
}

/// Devices made while `body` runs have their commands recorded ([`during`]).
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) fn of_devices_made_in(body: impl FnOnce()) {
    RECORDING.store(true, Ordering::Relaxed);
    body();
    RECORDING.store(cfg!(m2v_draws_checked), Ordering::Relaxed);
}

/// The commands this thread records on `device` while `body` runs, and the lines
/// [`note`] adds between them.
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) fn during(device: &Device, body: impl FnOnce()) -> Vec<String> {
    of_thread(device, false, body)
}

/// [`during`], the driver recording none of the commands: `body` records commands that Vulkan may
/// not take, into command buffers that are never committed.
pub(crate) fn during_unrecorded(device: &Device, body: impl FnOnce()) -> Vec<String> {
    of_thread(device, true, body)
}

fn of_thread(device: &Device, unrecorded: bool, body: impl FnOnce()) -> Vec<String> {
    assert!(
        RECORDING.load(Ordering::Relaxed),
        "a device whose commands are recorded"
    );
    let log = Log {
        device: device.clone(),
        lines: Vec::new(),
        named: HashMap::new(),
        queries: Vec::new(),
        unrecorded,
        pushed: [0; 256],
    };
    // One recording may lie in another, whose lines it is no part of.
    let outer = LOG.with(|held| held.replace(Some(log)));
    body();
    let log = LOG.with(|held| held.replace(outer));
    log.expect("the recording").lines
}

/// Whether the thread records its commands.
#[cfg(m2v_draws_checked)]
pub(crate) fn records() -> bool {
    LOG.with(|held| held.borrow().is_some())
}

/// Adds the line `line` says to what the thread records, where it records.
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) fn note(line: impl FnOnce() -> String) {
    noted(|_| line());
}

fn noted(line: impl FnOnce(&mut Log) -> String) {
    LOG.with(|held| {
        if let Some(log) = held.borrow_mut().as_mut() {
            let line = line(log);
            log.lines.push(line);
        }
    });
}

/// Notes a command, `name` and what `line` shows of it. Whether the driver records it.
///
/// # Safety
///
/// `line` reads what the command's caller passed it alone, alive through the call.
unsafe fn noted_command(name: &CStr, line: impl FnOnce(&mut Log) -> String) -> bool {
    noted(|log| format!("{name:?} {}", line(log)));
    LOG.with(|held| !held.borrow().as_ref().is_some_and(|log| log.unrecorded))
}

/// A slice of `count` elements at `pointer`, empty where it is null.
///
/// # Safety
///
/// A non-null `pointer` points to `count` elements, alive through the returned borrow.
unsafe fn slice<'a, T>(pointer: *const T, count: u32) -> &'a [T] {
    match pointer.is_null() {
        true => &[],
        // SAFETY: the caller's contract.
        false => unsafe { std::slice::from_raw_parts(pointer, count as usize) },
    }
}

/// `values`, structures of Vulkan's of four-byte fields alone, as those fields.
fn words<T: Copy>(values: &[T]) -> &[u32] {
    assert!(align_of::<T>() >= 4 && size_of::<T>() % 4 == 0);
    let count = size_of_val(values) / 4;
    // SAFETY: the values are of whole four-byte fields, each read as its bits.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), count) }
}

/// What `info`'s barriers order and move.
fn barriers(log: &mut Log, info: &vk::DependencyInfo<'_>) -> String {
    // SAFETY: the caller's command takes the arrays, alive through it.
    let (memory, buffers, images) = unsafe {
        (
            slice(info.p_memory_barriers, info.memory_barrier_count),
            slice(
                info.p_buffer_memory_barriers,
                info.buffer_memory_barrier_count,
            ),
            slice(
                info.p_image_memory_barriers,
                info.image_memory_barrier_count,
            ),
        )
    };
    let mut shown = format!("{}", info.dependency_flags.as_raw());
    for b in memory {
        let from = (b.src_stage_mask.as_raw(), b.src_access_mask.as_raw());
        let to = (b.dst_stage_mask.as_raw(), b.dst_access_mask.as_raw());
        shown += &format!(", {from:?} to {to:?}");
    }
    for b in buffers {
        let from = (b.src_stage_mask.as_raw(), b.src_access_mask.as_raw());
        let to = (b.dst_stage_mask.as_raw(), b.dst_access_mask.as_raw());
        let place = log.place(b.buffer, b.offset);
        shown += &format!(", {place} + {} {from:?} to {to:?}", b.size);
    }
    for b in images {
        let from = (
            b.src_stage_mask.as_raw(),
            b.src_access_mask.as_raw(),
            b.old_layout.as_raw(),
        );
        let to = (
            b.dst_stage_mask.as_raw(),
            b.dst_access_mask.as_raw(),
            b.new_layout.as_raw(),
        );
        let image = log.name(b.image);
        shown += &format!(
            ", {image} {:?} {from:?} to {to:?}",
            words(&[b.subresource_range])
        );
    }
    shown
}

/// The attachments of the rendering `info` begins.
fn rendering(log: &mut Log, info: &vk::RenderingInfo<'_>) -> String {
    // SAFETY: the caller's command takes the attachments, alive through it.
    let attachments = unsafe {
        (slice(info.p_color_attachments, info.color_attachment_count).iter())
            .chain(info.p_depth_attachment.as_ref())
            .chain(info.p_stencil_attachment.as_ref())
    };
    let mut shown = format!(
        "{:?} {:?} {}",
        info.flags.as_raw(),
        words(&[info.render_area]),
        info.layer_count
    );
    for a in attachments {
        let view = log.name(a.image_view);
        shown += &format!(
            ", {view} {:?} {:?} {:?}",
            a.image_layout.as_raw(),
            a.load_op.as_raw(),
            a.store_op.as_raw()
        );
    }
    shown
}

/// The vertex buffers `buffers` at bindings from `first`, each with its offset, size and stride where
/// `bounds` has them.
fn vertex(log: &mut Log, first: u32, bounds: [&[u64]; 3], buffers: &[vk::Buffer]) -> String {
    let [offsets, sizes, strides] = bounds;
    let mut shown = format!("{first} {sizes:?} {strides:?}");
    for (buffer, offset) in buffers.iter().zip(offsets) {
        shown += &format!(", {}", log.place(*buffer, *offset));
    }
    shown
}

/// Each command's name, type, arguments and line: the driver's commands, a function of the same type
/// for each, which adds the line and calls the driver's, and the one of a name.
macro_rules! commands {
    ($($name:literal $function:ident: $pfn:ident($($argument:ident: $ty:ty),*) |$log:pat_param| $line:expr;)*) => {
        #[derive(Clone, Copy)]
        struct Driver {
            $($function: vk::$pfn,)*
        }

        impl Driver {
            /// # Safety
            ///
            /// `load` answers a device's command of each name.
            unsafe fn new(load: impl Fn(&CStr) -> *const c_void) -> Driver {
                Driver {
                    // SAFETY: the command's name and type are the Vulkan specification's.
                    $($function: unsafe {
                        std::mem::transmute::<*const c_void, vk::$pfn>(load($name))
                    },)*
                }
            }
        }

        $(unsafe extern "system" fn $function(command: vk::CommandBuffer, $($argument: $ty),*) {
            // SAFETY: the caller passes what the command takes, its arrays alive through the call.
            if !unsafe { noted_command($name, |$log| $line) } {
                return;
            }
            let driver = *DRIVER.lock().unwrap_or_else(PoisonError::into_inner);
            let driver = driver.expect("a device whose commands are recorded");
            // SAFETY: the caller's.
            unsafe { (driver.$function)(command, $($argument),*) }
        })*

        fn ours(name: &CStr) -> Option<*const c_void> {
            $(if name == $name {
                return Some($function as *const c_void);
            })*
            None
        }
    };
}
commands! {
    c"vkCmdPipelineBarrier2" pipeline_barrier2: PFN_vkCmdPipelineBarrier2(info: *const vk::DependencyInfo<'_>) |log|
        barriers(log, &*info);
    c"vkCmdBeginRendering" begin_rendering: PFN_vkCmdBeginRendering(info: *const vk::RenderingInfo<'_>) |log|
        rendering(log, &*info);
    c"vkCmdEndRendering" end_rendering: PFN_vkCmdEndRendering() |_|
        String::new();
    c"vkCmdBeginRenderPass2" begin_render_pass2: PFN_vkCmdBeginRenderPass2(begin: *const vk::RenderPassBeginInfo<'_>, subpass: *const vk::SubpassBeginInfo<'_>) |log|
        log.name((*begin).render_pass);
    c"vkCmdNextSubpass2" next_subpass2: PFN_vkCmdNextSubpass2(begin: *const vk::SubpassBeginInfo<'_>, end: *const vk::SubpassEndInfo<'_>) |_|
        String::new();
    c"vkCmdEndRenderPass2" end_render_pass2: PFN_vkCmdEndRenderPass2(end: *const vk::SubpassEndInfo<'_>) |_|
        String::new();
    c"vkCmdExecuteCommands" execute_commands: PFN_vkCmdExecuteCommands(count: u32, commands: *const vk::CommandBuffer) |_|
        format!("{count}");
    c"vkCmdBindPipeline" bind_pipeline: PFN_vkCmdBindPipeline(point: vk::PipelineBindPoint, pipeline: vk::Pipeline) |log|
        format!("{point} {}", log.name(pipeline), point = point.as_raw());
    c"vkCmdBindDescriptorSets" bind_descriptor_sets: PFN_vkCmdBindDescriptorSets(point: vk::PipelineBindPoint, layout: vk::PipelineLayout, first: u32, count: u32, sets: *const vk::DescriptorSet, offset_count: u32, offsets: *const u32) |log|
        { let sets: Vec<String> = slice(sets, count).iter().map(|set| log.name(*set)).collect(); format!("{point} {} {first} {sets:?} {:?}", log.name(layout), slice(offsets, offset_count), point = point.as_raw()) };
    c"vkCmdPushConstants" push_constants: PFN_vkCmdPushConstants(layout: vk::PipelineLayout, stages: vk::ShaderStageFlags, offset: u32, size: u32, values: *const c_void) |log| {
            let at = offset as usize;
            let bytes = slice(values.cast::<u8>(), size);
            log.pushed[at..at + bytes.len()].copy_from_slice(bytes);
            format!("{} {}", log.name(layout), stages.as_raw())
        };
    c"vkCmdBindIndexBuffer" bind_index_buffer: PFN_vkCmdBindIndexBuffer(buffer: vk::Buffer, offset: u64, ty: vk::IndexType) |log|
        format!("{} {ty}", log.place(buffer, offset), ty = ty.as_raw());
    c"vkCmdBindVertexBuffers" bind_vertex_buffers: PFN_vkCmdBindVertexBuffers(first: u32, count: u32, buffers: *const vk::Buffer, offsets: *const u64) |log|
        vertex(log, first, [slice(offsets, count), &[], &[]], slice(buffers, count));
    c"vkCmdBindVertexBuffers2" bind_vertex_buffers2: PFN_vkCmdBindVertexBuffers2(first: u32, count: u32, buffers: *const vk::Buffer, offsets: *const u64, sizes: *const u64, strides: *const u64) |log|
        vertex(log, first, [slice(offsets, count), slice(sizes, count), slice(strides, count)], slice(buffers, count));
    c"vkCmdDraw" draw: PFN_vkCmdDraw(vertices: u32, instances: u32, first: u32, base: u32) |log|
        [format!("{vertices} {instances} {first} {base}"), log.pushed()].join(" ");
    c"vkCmdDrawIndexed" draw_indexed: PFN_vkCmdDrawIndexed(indices: u32, instances: u32, first: u32, vertex: i32, base: u32) |log|
        [format!("{indices} {instances} {first} {vertex} {base}"), log.pushed()].join(" ");
    c"vkCmdDrawIndirect" draw_indirect: PFN_vkCmdDrawIndirect(buffer: vk::Buffer, offset: u64, count: u32, stride: u32) |log|
        [format!("{} {count} {stride}", log.place(buffer, offset)), log.pushed()].join(" ");
    c"vkCmdDrawIndexedIndirect" draw_indexed_indirect: PFN_vkCmdDrawIndexedIndirect(buffer: vk::Buffer, offset: u64, count: u32, stride: u32) |log|
        [format!("{} {count} {stride}", log.place(buffer, offset)), log.pushed()].join(" ");
    c"vkCmdDrawIndirectCount" draw_indirect_count: PFN_vkCmdDrawIndirectCount(buffer: vk::Buffer, offset: u64, count: vk::Buffer, at: u64, most: u32, stride: u32) |log|
        [format!("{} {} {most} {stride}", log.place(buffer, offset), log.place(count, at)), log.pushed()].join(" ");
    c"vkCmdDrawIndexedIndirectCount" draw_indexed_indirect_count: PFN_vkCmdDrawIndexedIndirectCount(buffer: vk::Buffer, offset: u64, count: vk::Buffer, at: u64, most: u32, stride: u32) |log|
        [format!("{} {} {most} {stride}", log.place(buffer, offset), log.place(count, at)), log.pushed()].join(" ");
    c"vkCmdSetViewportWithCount" set_viewport_with_count: PFN_vkCmdSetViewportWithCount(count: u32, viewports: *const vk::Viewport) |_|
        format!("{:?}", words(slice(viewports, count)));
    c"vkCmdSetScissorWithCount" set_scissor_with_count: PFN_vkCmdSetScissorWithCount(count: u32, scissors: *const vk::Rect2D) |_|
        format!("{:?}", words(slice(scissors, count)));
    c"vkCmdSetViewport" set_viewport: PFN_vkCmdSetViewport(first: u32, count: u32, viewports: *const vk::Viewport) |_|
        format!("{first} {:?}", words(slice(viewports, count)));
    c"vkCmdSetScissor" set_scissor: PFN_vkCmdSetScissor(first: u32, count: u32, scissors: *const vk::Rect2D) |_|
        format!("{first} {:?}", words(slice(scissors, count)));
    c"vkCmdSetCullMode" set_cull_mode: PFN_vkCmdSetCullMode(mode: vk::CullModeFlags) |_|
        format!("{mode}", mode = mode.as_raw());
    c"vkCmdSetFrontFace" set_front_face: PFN_vkCmdSetFrontFace(face: vk::FrontFace) |_|
        format!("{face}", face = face.as_raw());
    c"vkCmdSetPrimitiveTopology" set_primitive_topology: PFN_vkCmdSetPrimitiveTopology(topology: vk::PrimitiveTopology) |_|
        format!("{topology}", topology = topology.as_raw());
    c"vkCmdSetPrimitiveRestartEnable" set_primitive_restart_enable: PFN_vkCmdSetPrimitiveRestartEnable(enable: vk::Bool32) |_|
        format!("{enable}");
    c"vkCmdSetRasterizerDiscardEnable" set_rasterizer_discard_enable: PFN_vkCmdSetRasterizerDiscardEnable(enable: vk::Bool32) |_|
        format!("{enable}");
    c"vkCmdSetDepthTestEnable" set_depth_test_enable: PFN_vkCmdSetDepthTestEnable(enable: vk::Bool32) |_|
        format!("{enable}");
    c"vkCmdSetDepthWriteEnable" set_depth_write_enable: PFN_vkCmdSetDepthWriteEnable(enable: vk::Bool32) |_|
        format!("{enable}");
    c"vkCmdSetDepthCompareOp" set_depth_compare_op: PFN_vkCmdSetDepthCompareOp(compare: vk::CompareOp) |_|
        format!("{compare}", compare = compare.as_raw());
    c"vkCmdSetDepthBiasEnable" set_depth_bias_enable: PFN_vkCmdSetDepthBiasEnable(enable: vk::Bool32) |_|
        format!("{enable}");
    c"vkCmdSetDepthBias" set_depth_bias: PFN_vkCmdSetDepthBias(constant: f32, clamp: f32, slope: f32) |_|
        format!("{constant} {clamp} {slope}");
    c"vkCmdSetStencilTestEnable" set_stencil_test_enable: PFN_vkCmdSetStencilTestEnable(enable: vk::Bool32) |_|
        format!("{enable}");
    c"vkCmdSetStencilOp" set_stencil_op: PFN_vkCmdSetStencilOp(faces: vk::StencilFaceFlags, fail: vk::StencilOp, pass: vk::StencilOp, depth_fail: vk::StencilOp, compare: vk::CompareOp) |_|
        format!("{faces} {fail} {pass} {depth_fail} {compare}", compare = compare.as_raw(), faces = faces.as_raw(), fail = fail.as_raw(), pass = pass.as_raw(), depth_fail = depth_fail.as_raw());
    c"vkCmdSetStencilCompareMask" set_stencil_compare_mask: PFN_vkCmdSetStencilCompareMask(faces: vk::StencilFaceFlags, mask: u32) |_|
        format!("{faces} {mask:x}", faces = faces.as_raw());
    c"vkCmdSetStencilWriteMask" set_stencil_write_mask: PFN_vkCmdSetStencilWriteMask(faces: vk::StencilFaceFlags, mask: u32) |_|
        format!("{faces} {mask:x}", faces = faces.as_raw());
    c"vkCmdSetStencilReference" set_stencil_reference: PFN_vkCmdSetStencilReference(faces: vk::StencilFaceFlags, reference: u32) |_|
        format!("{faces} {reference}", faces = faces.as_raw());
    c"vkCmdSetBlendConstants" set_blend_constants: PFN_vkCmdSetBlendConstants(constants: *const [f32; 4]) |_|
        format!("{:?}", *constants);
    c"vkCmdSetLineWidth" set_line_width: PFN_vkCmdSetLineWidth(width: f32) |_|
        format!("{width}");
    c"vkCmdBeginQuery" begin_query: PFN_vkCmdBeginQuery(pool: vk::QueryPool, query: u32, flags: vk::QueryControlFlags) |log|
        format!("{} {flags}", log.query(pool, query), flags = flags.as_raw());
    c"vkCmdEndQuery" end_query: PFN_vkCmdEndQuery(pool: vk::QueryPool, query: u32) |log|
        log.query(pool, query);
    c"vkCmdCopyQueryPoolResults" copy_query_pool_results: PFN_vkCmdCopyQueryPoolResults(pool: vk::QueryPool, first: u32, count: u32, buffer: vk::Buffer, offset: u64, stride: u64, flags: vk::QueryResultFlags) |log|
        format!("{} {count} {} {stride} {flags}", log.query(pool, first), log.place(buffer, offset), flags = flags.as_raw());
    c"vkCmdWriteTimestamp2" write_timestamp2: PFN_vkCmdWriteTimestamp2(stage: vk::PipelineStageFlags2, pool: vk::QueryPool, query: u32) |_|
        format!("{stage}", stage = stage.as_raw());
    c"vkCmdDispatch" dispatch: PFN_vkCmdDispatch(x: u32, y: u32, z: u32) |log|
        [format!("{x} {y} {z}"), log.pushed()].join(" ");
    c"vkCmdDispatchIndirect" dispatch_indirect: PFN_vkCmdDispatchIndirect(buffer: vk::Buffer, offset: u64) |log|
        [log.place(buffer, offset), log.pushed()].join(" ");
    c"vkCmdCopyBuffer" copy_buffer: PFN_vkCmdCopyBuffer(from: vk::Buffer, to: vk::Buffer, count: u32, regions: *const vk::BufferCopy) |log|
        format!("{} to {} {:?}", log.name(from), log.name(to), words(slice(regions, count)));
    c"vkCmdCopyImage" copy_image: PFN_vkCmdCopyImage(from: vk::Image, from_layout: vk::ImageLayout, to: vk::Image, to_layout: vk::ImageLayout, count: u32, regions: *const vk::ImageCopy) |log|
        format!("{} {from_layout} to {} {to_layout} {:?}", log.name(from), log.name(to), words(slice(regions, count)), from_layout = from_layout.as_raw(), to_layout = to_layout.as_raw());
    c"vkCmdCopyBufferToImage" copy_buffer_to_image: PFN_vkCmdCopyBufferToImage(from: vk::Buffer, to: vk::Image, layout: vk::ImageLayout, count: u32, regions: *const vk::BufferImageCopy) |log|
        format!("{} to {} {layout} {:?}", log.name(from), log.name(to), words(slice(regions, count)), layout = layout.as_raw());
    c"vkCmdCopyImageToBuffer" copy_image_to_buffer: PFN_vkCmdCopyImageToBuffer(from: vk::Image, layout: vk::ImageLayout, to: vk::Buffer, count: u32, regions: *const vk::BufferImageCopy) |log|
        format!("{} {layout} to {} {:?}", log.name(from), log.name(to), words(slice(regions, count)), layout = layout.as_raw());
    c"vkCmdBlitImage" blit_image: PFN_vkCmdBlitImage(from: vk::Image, from_layout: vk::ImageLayout, to: vk::Image, to_layout: vk::ImageLayout, count: u32, regions: *const vk::ImageBlit, filter: vk::Filter) |log|
        format!("{} to {} {filter} {:?}", log.name(from), log.name(to), words(slice(regions, count)), filter = filter.as_raw());
    c"vkCmdResolveImage" resolve_image: PFN_vkCmdResolveImage(from: vk::Image, from_layout: vk::ImageLayout, to: vk::Image, to_layout: vk::ImageLayout, count: u32, regions: *const vk::ImageResolve) |log|
        format!("{} to {} {:?}", log.name(from), log.name(to), words(slice(regions, count)));
    c"vkCmdClearColorImage" clear_color_image: PFN_vkCmdClearColorImage(image: vk::Image, layout: vk::ImageLayout, color: *const vk::ClearColorValue, count: u32, ranges: *const vk::ImageSubresourceRange) |log|
        format!("{} {layout} {:?}", log.name(image), words(slice(ranges, count)), layout = layout.as_raw());
    c"vkCmdClearDepthStencilImage" clear_depth_stencil_image: PFN_vkCmdClearDepthStencilImage(image: vk::Image, layout: vk::ImageLayout, value: *const vk::ClearDepthStencilValue, count: u32, ranges: *const vk::ImageSubresourceRange) |log|
        format!("{} {layout} {:?} {:?}", log.name(image), words(&[*value]), words(slice(ranges, count)), layout = layout.as_raw());
    c"vkCmdFillBuffer" fill_buffer: PFN_vkCmdFillBuffer(buffer: vk::Buffer, offset: u64, size: u64, word: u32) |log|
        format!("{} {size} {word:x}", log.place(buffer, offset));
    c"vkCmdUpdateBuffer" update_buffer: PFN_vkCmdUpdateBuffer(buffer: vk::Buffer, offset: u64, size: u64, data: *const c_void) |log|
        format!("{} {:x?}", log.place(buffer, offset), slice(data.cast::<u8>(), size as u32));
}

/// `device`, made from `instance` just now, with the commands its threads record noted while they
/// [record](during), where [`of_devices_made_in`] makes it; else `device` itself. A command the
/// runtime names in none of [`commands`]'s rows panics as it is recorded, so none goes unseen.
///
/// # Safety
///
/// `device` was made from `instance`, and nothing has used it yet.
pub(crate) unsafe fn recorded(instance: &ash::Instance, device: ash::Device) -> ash::Device {
    if !RECORDING.load(Ordering::Relaxed) {
        return device;
    }
    let handle = device.handle();
    // The tests' record of layouts and orders sees what this one passes on.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    let below = crate::tests::layouts::ours;
    #[cfg(not(all(test, any(m2v_gpu, m2v_cpu_icd))))]
    let below = |_: &CStr| None;
    // SAFETY: the caller's contract: `handle` is a device of `instance`.
    let driver_fn = |name: &CStr| unsafe {
        below(name).unwrap_or_else(|| {
            (instance.get_device_proc_addr(handle, name.as_ptr()))
                .map_or(std::ptr::null(), |function| function as *const c_void)
        })
    };
    let load = |name: &CStr| {
        let function = driver_fn(name);
        assert!(!function.is_null(), "the driver's {name:?}");
        function
    };
    // SAFETY: `load` answers the device's command of each name.
    let driver = unsafe { Driver::new(load) };
    *DRIVER.lock().unwrap_or_else(PoisonError::into_inner) = Some(driver);
    // SAFETY: each entry is the driver's command of its name, or this module's of the same type,
    // which calls the driver's; one noted nowhere is null, which ash loads as a stub that panics.
    unsafe {
        ash::Device::load_with(
            |name| match (ours(name), name.to_bytes().starts_with(b"vkCmd")) {
                (Some(function), _) => function,
                (None, true) => std::ptr::null(),
                (None, false) => driver_fn(name),
            },
            handle,
        )
    }
}
