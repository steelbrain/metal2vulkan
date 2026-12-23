//! The deferred begin of a transient resolve, on every device of the cfg's kind opened without the
//! attachment feedback loop and with a `Memoryless` texture's image transient
//! (`crate::render_pass::transient_resolve`): the encoder's draws record into a secondary command
//! buffer, whose primary begins the render pass once its store operations are known. Each test
//! reads the begins (`crate::render_pass::log_begins`: their contents, loads and stores) and the
//! resolved texels.
//!
//! - Two interruptions: the first rendering is the secondary's, the two after it record inline,
//!   and every one stores its samples. State set once before the first draw holds in all three,
//!   and what no draw covers reads the clear.
//! - Two colours at indices 0 and 2: each one's samples are discarded, both resolves stored. A
//!   store action set late on one, or a store left `Unknown` on one, keeps both.
//! - One colour resolved over a buffer: only the single-sample image is needed after the last
//!   resolve, even where the pass ends with a copy into the rows.
//! - A secondary whose begin fails out of memory leaves the pass inline with the stores it named.
//!   One whose end fails, at the encoder's end or at an interruption, fails the commit, and a
//!   second one, as `vkEndCommandBuffer`; later work of the queue draws.
//! - Five such passes in one command buffer take five secondaries, and an idle recorder keeps at
//!   most one for each of its primaries, which the next command buffers record into again. What
//!   64 of them took of the driver goes back once the device is quiet; a command buffer of five
//!   passes makes none anew, in use or after a quiet second.
//! - Depth and stencil across two draws. The second draw sees the first one's writes even
//!   after an interruption. A late store of either aspect keeps all the samples.
//! - A fragment function that reads its own colour in place reads the samples of the draw before
//!   it, in the secondary and in the rendering resumed after it.

use crate::memory::QUIET_NANOS;
use crate::render_pass::log_begins;
use crate::tests::command::on_device::{each_device_with, stocked, within};
use crate::tests::draw::on_device::{
    descriptor, examples, floats, library, pass, read, run, state, target, texels, vertices,
    Buffers, BLACK, BLUE, GREEN, SIDE,
};
use crate::tests::labels::Label;
use crate::tests::recorders::on_device::mappings;
use crate::tests::resolve::on_device::transient_options;
use crate::texture::TextureObject;
use crate::{
    ClearColor, ColorAttachmentDescriptor, CullMode, Device, Error, FunctionDescriptor, LoadAction,
    PixelFormat, PrimitiveType, RenderCommandEncoder, RenderPassDescriptor,
    RenderPipelineDescriptor, ScissorRect, StageSource, StorageMode, StoreAction, Texture,
    TextureDescriptor, TextureType, TextureUsage, Viewport, Winding,
};
use ash::vk;
use metal2vulkan::metal::{BlendFactor, ColorWriteMask};
use std::sync::atomic::Ordering;

/// One colour, resolved: its begin where the samples are kept, and where they are discarded.
const KEPT: &str = "secondary clear/store any/store";
const DISCARDED: &str = "secondary clear/discard any/store";
/// The same pass begun inline, and resumed after an interruption.
const INLINE: &str = "inline clear/store any/store";
const RESUMED: &str = "inline load/store any/store";

/// `body` on each device, which takes the deferred begin whatever its memory types.
pub(super) fn each(label: Label, mut body: impl FnMut(&str, Device)) {
    each_device_with(label, transient_options, |name, _, device| {
        let simulated = &device.core().stands.simulate_lazily_allocated;
        simulated.store(true, Ordering::Relaxed);
        body(name, device);
    });
}

/// A 4-sample render target of `format` and `storage_mode`, transient where `Memoryless`.
pub(super) fn samples(device: &Device, format: PixelFormat, storage_mode: StorageMode) -> Texture {
    let mut d = TextureDescriptor::new(TextureType::Type2DMultisample, format, SIDE, SIDE);
    d.sample_count = 4;
    d.usage = TextureUsage::RENDER_TARGET;
    d.storage_mode = storage_mode;
    let texture = device.new_texture_for_views(&d).expect("four samples");
    let usage = texture.object().image_usage();
    assert_eq!(
        usage.contains(vk::ImageUsageFlags::TRANSIENT_ATTACHMENT),
        storage_mode == StorageMode::Memoryless
    );
    texture
}

/// A Shared render target of `format`, a resolve's.
fn output(device: &Device, format: PixelFormat) -> Texture {
    target(device, format, TextureUsage::RENDER_TARGET)
}

/// Makes `d`'s colour at `index` clear `source` to `clear` and resolve it into `into`.
pub(super) fn resolving(
    d: &mut RenderPassDescriptor,
    index: usize,
    (source, into): (&Texture, &Texture),
    clear: ClearColor,
) {
    let color = &mut d.color_attachments[index];
    color.texture = Some(source.clone());
    color.load_action = LoadAction::Clear;
    color.clear_color = clear;
    color.store_action = StoreAction::MultisampleResolve;
    color.resolve_texture = Some(into.clone());
}

pub(super) fn black() -> ClearColor {
    ClearColor::new(0.0, 0.0, 0.0, 1.0)
}

/// `colored_vertex` and `colored_fragment` into four samples of `RGBA8Unorm`.
fn colored(examples: &crate::Library) -> RenderPipelineDescriptor {
    let mut d = descriptor(examples, "colored_fragment", PixelFormat::RGBA8Unorm);
    d.raster_sample_count = 4;
    d
}

/// A state of `color` at four samples whose vertex function writes buffer 0 and which draws
/// nothing: the draw before a memory barrier that ends the rendering. `None` without `llvm-as`.
pub(super) fn storing(color: PixelFormat) -> Option<RenderPipelineDescriptor> {
    let engine = library(&metal2vulkan_devtools::engine_dir().join("rvc_draw_bases.ll"))?;
    let function = (engine.function("draw_bases_in_a_vertex_function")).expect("the function");
    let vertex = StageSource::Function(FunctionDescriptor::new(function));
    let mut d = RenderPipelineDescriptor::new(vertex);
    d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(color));
    d.raster_sample_count = 4;
    d.rasterization_enabled = false;
    Some(d)
}

/// The bytes [`storing`]'s draw writes at most.
pub(super) const STORED: [u8; 32 * 16] = [0; 32 * 16];

fn triangles(encoder: &mut RenderCommandEncoder, first: u32, count: u32) {
    (encoder.draw_primitives(PrimitiveType::Triangle, first, count, 1, 0)).expect("a draw");
}

/// The columns each draw of the two-interruption test covers.
const BANDS: [[u32; 2]; 4] = [[0, 2], [2, 4], [4, 6], [6, 7]];

/// The positions of [`BANDS`]' draws, 12 vertices each: two counterclockwise triangles over the
/// band's columns, then two clockwise ones over the last column, which the cull mode drops.
fn band_positions() -> Vec<f32> {
    let at = |column: u32| column as f32 * 2.0 / SIDE as f32 - 1.0;
    let quad = |[left, right]: [u32; 2], back: bool| {
        let [l, r] = [at(left), at(right)];
        let [a, b, c, d] = [[l, -1.0], [r, -1.0], [r, 1.0], [l, 1.0]];
        match back {
            false => [a, b, c, a, c, d].concat(),
            true => [a, c, b, a, d, c].concat(),
        }
    };
    (BANDS.iter())
        .flat_map(|&band| [quad(band, false), quad([SIDE - 1, SIDE], true)].concat())
        .collect()
}

/// After a pass of the same command buffer that binds the same pipeline in the primary, which the
/// secondary does not inherit, and as its first pass, where only the secondary bound it before the
/// first interruption. Behind that other pass the first time, the vertex function that writes has
/// the rendering end once more: the pass began with only its fragments waiting for the pass before
/// it (`crate::unordered`). The state it began with remembers that, so the second time it does not.
#[test]
fn a_transient_resolve_keeps_its_samples_and_state_across_two_interruptions() {
    let Some(examples) = examples() else { return };
    let format = PixelFormat::RGBA8Unorm;
    let Some(storing) = storing(format) else {
        return;
    };
    let mut plain = colored(&examples);
    // White vertices drawn in the encoder's blend colour.
    let blend = plain.color_attachments[0].as_mut().expect("a colour");
    blend.blending_enabled = true;
    blend.source_rgb_blend_factor = BlendFactor::BlendColor;
    blend.destination_rgb_blend_factor = BlendFactor::Zero;
    blend.source_alpha_blend_factor = BlendFactor::BlendAlpha;
    blend.destination_alpha_blend_factor = BlendFactor::Zero;
    each(Label::TransientResolveInterrupts, |name, device| {
        let [plain, storing] = [&plain, &storing].map(|d| state(name, &device, d));
        let source = samples(&device, format, StorageMode::Memoryless);
        let before = samples(&device, format, StorageMode::Private);
        let mut buffers = Buffers::new(&device);
        let positions = buffers.of(&device, &floats(&band_positions()));
        let colors = buffers.of(&device, &floats(&[1.0; 48 * 4]));
        let out = buffers.of(&device, &STORED);
        let set = |encoder: &mut RenderCommandEncoder| {
            encoder.set_cull_mode(CullMode::Back);
            encoder.set_front_facing_winding(Winding::CounterClockwise);
            let [r, g, b, a] = GREEN;
            encoder.set_blend_color(r, g, b, a);
            // The viewport is rows 0 to 5, of which the scissor cuts row 0.
            let viewport = Viewport {
                origin_x: 0.0,
                origin_y: 0.0,
                width: f64::from(SIDE),
                height: 6.0,
                znear: 0.0,
                zfar: 1.0,
            };
            encoder.set_viewport(viewport).expect("a viewport");
            encoder.set_scissor_rect(ScissorRect {
                x: 0,
                y: 1,
                width: u64::from(SIDE),
                height: u64::from(SIDE - 1),
            });
        };
        let bind = |encoder: &mut RenderCommandEncoder| {
            encoder.set_render_pipeline_state(&plain).unwrap();
            encoder.set_vertex_buffer(Some(&positions), 0, 0).unwrap();
            encoder.set_vertex_buffer(Some(&colors), 0, 1).unwrap();
        };
        let store = |encoder: &mut RenderCommandEncoder| {
            encoder.set_render_pipeline_state(&storing).unwrap();
            encoder.set_vertex_buffer(Some(&out), 0, 0).unwrap();
            triangles(encoder, 0, 3);
        };
        let queue = device.new_command_queue(4).unwrap();
        let interrupts = || device.counters().metrics().rendering_interrupts;
        for (after_another, more) in [(true, 1), (true, 0), (false, 0)] {
            let interrupted = interrupts();
            let cmd = queue.command_buffer().unwrap();
            let into = output(&device, format);
            log_begins();
            let mut want = vec![KEPT, RESUMED, RESUMED];
            want.resize(3 + more, RESUMED);
            if after_another {
                let mut encoder = cmd.render_command_encoder(&pass(&before, None)).unwrap();
                set(&mut encoder);
                bind(&mut encoder);
                triangles(&mut encoder, 0, 12);
                encoder.end_encoding();
                want.insert(0, "inline clear/store");
            }
            let mut d = RenderPassDescriptor::default();
            let blue = ClearColor::new(0.0, 0.0, 1.0, 1.0);
            resolving(&mut d, 0, (&source, &into), blue);
            let mut encoder = cmd.render_command_encoder(&d).unwrap();
            set(&mut encoder);
            bind(&mut encoder);
            triangles(&mut encoder, 0, 12);
            store(&mut encoder);
            bind(&mut encoder);
            triangles(&mut encoder, 12, 12);
            encoder.memory_barrier().unwrap();
            // Nothing is set between the interruption that executes the secondary and this draw.
            triangles(&mut encoder, 24, 12);
            store(&mut encoder);
            encoder.memory_barrier().unwrap();
            bind(&mut encoder);
            triangles(&mut encoder, 36, 12);
            encoder.end_encoding();
            let begins = device.core().render_passes.begins();
            run(name, &cmd);
            let what = format!("{name}: after another pass: {after_another}, {more} more");
            assert_eq!(begins, want, "{what}");
            let interrupted = interrupts() - interrupted;
            assert_eq!(interrupted, 2 + more as u64, "{what}: interruptions");
            let covered = |x, y| x < SIDE - 1 && (1..6).contains(&y);
            let want = texels(|x, y| if covered(x, y) { GREEN } else { BLUE });
            assert_eq!(read(&into, 4), want, "{name}: the resolve");
        }
    });
}

/// A shader-read texture over a Private buffer that ends at the last texel. Where the linear
/// tiling has no colour attachments, the pass copies its resolve image out to the buffer at
/// the end. Only that image is read, even after a rendering that had to keep its samples.
#[test]
fn a_transient_resolve_over_a_buffer_stores_the_resolve_and_keeps_the_row_padding() {
    use crate::{IndexClass, MemoryClass};

    let Some(lib) = examples() else { return };
    let format = PixelFormat::RGBA8Unorm;
    let Some(store) = storing(format) else { return };
    each(Label::TransientResolveOver, |name, device| {
        let source = samples(&device, format, StorageMode::Memoryless);
        let row = u64::from(SIDE) * 4;
        let align = device.minimum_linear_texture_alignment(format).unwrap();
        let pitch = row.next_multiple_of(align);
        let len = (u64::from(SIDE) - 1) * pitch + row;
        let size = (len + 256).max(65536);
        let private = device.take_block(MemoryClass::Private, size).unwrap();
        let buffer = device.new_buffer(private.id, 0, len, None).unwrap();
        let tail = device.new_buffer(private.id, len, 256, None).unwrap();
        let mut rows = Buffers::sized(&device, size);
        let readback = rows.of(&device, &vec![0; len as usize + 256]);
        let index = IndexClass::Texture.range().start;
        device.grant_indices(IndexClass::Texture, index, 1).unwrap();
        let mut td = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
        td.usage = TextureUsage::SHADER_READ;
        // Exercise the copy even where the linear image could have been a colour attachment.
        let dropped = &device.core().stands.linear_attachments_dropped;
        dropped.store(true, Ordering::Relaxed);
        let into = buffer.new_texture(&td, Some(index), 0, pitch).unwrap();
        dropped.store(false, Ordering::Relaxed);
        let through = into.copied_over().is_none();
        let renders = into
            .object()
            .image_usage()
            .contains(vk::ImageUsageFlags::COLOR_ATTACHMENT);
        assert_eq!(
            renders, !through,
            "{name}: only a copied texture renders directly"
        );
        let mut d = RenderPassDescriptor::default();
        resolving(&mut d, 0, (&source, &into), black());
        let [plain, writing] = [&colored(&lib), &store].map(|p| state(name, &device, p));
        let mut buffers = Buffers::new(&device);
        let (positions, colors) = vertices(&device, &mut buffers);
        let out = buffers.of(&device, &STORED);
        let queue = device.new_command_queue(4).unwrap();
        for interrupted in [false, true] {
            let before = device.counters().metrics();
            let cmd = queue.command_buffer().unwrap();
            let mut blit = cmd.blit_command_encoder().unwrap();
            blit.fill_buffer(&buffer, 0..len, 0xee).unwrap();
            blit.fill_buffer(&tail, 0..256, 0xa5).unwrap();
            blit.end_encoding();
            log_begins();
            let mut encoder = cmd.render_command_encoder(&d).unwrap();
            let draw = |encoder: &mut RenderCommandEncoder, first| {
                encoder.set_render_pipeline_state(&plain).unwrap();
                encoder.set_vertex_buffer(Some(&positions), 0, 0).unwrap();
                encoder.set_vertex_buffer(Some(&colors), 0, 1).unwrap();
                triangles(encoder, first, 3);
            };
            draw(&mut encoder, 0);
            if interrupted {
                encoder.set_render_pipeline_state(&writing).unwrap();
                encoder.set_vertex_buffer(Some(&out), 0, 0).unwrap();
                triangles(&mut encoder, 0, 3);
                encoder.memory_barrier().unwrap();
                encoder.set_scissor_rect(ScissorRect {
                    x: 0,
                    y: 0,
                    width: u64::from(SIDE / 2),
                    height: u64::from(SIDE),
                });
                draw(&mut encoder, 3);
            }
            encoder.end_encoding();
            let begins = device.core().render_passes.begins();
            let mut blit = cmd.blit_command_encoder().unwrap();
            blit.copy_from_buffer_to_buffer(&buffer, 0, &readback, 0, len)
                .unwrap();
            blit.copy_from_buffer_to_buffer(&tail, 0, &readback, len, 256)
                .unwrap();
            blit.end_encoding();
            run(name, &cmd);
            let after = device.counters().metrics();
            let copies = after.resolve_copies - before.resolve_copies;
            let bytes = after.resolve_copy_bytes - before.resolve_copy_bytes;
            assert_eq!(
                copies,
                u64::from(through),
                "{name}: through the resolve image"
            );
            assert_eq!(
                bytes,
                copies * row * u64::from(SIDE),
                "{name}: the copy's bytes"
            );
            println!(
                "transient resolve: {name}, pitch {pitch}, interrupted {interrupted}, \
                 resolve copies {copies}, bytes {bytes}, begins {begins:?}"
            );
            let want = texels(|x, y| {
                if interrupted && x < SIDE / 2 {
                    BLUE
                } else if y < SIDE / 2 {
                    GREEN
                } else {
                    BLACK
                }
            });
            let contents = readback.contents().expect("Shared");
            // SAFETY: the Shared buffer holds len + 256 bytes and its copy has completed.
            let bytes =
                unsafe { std::slice::from_raw_parts(contents.as_ptr(), len as usize + 256) };
            let (got, guard) = bytes.split_at(len as usize);
            assert!(
                guard.iter().all(|&b| b == 0xa5),
                "{name}: past the last row"
            );
            for (line, expected) in got.chunks(pitch as usize).zip(want.chunks(row as usize)) {
                let (texels, padding) = line.split_at(row as usize);
                assert_eq!(texels, expected, "{name}: interrupted {interrupted}");
                assert!(padding.iter().all(|&b| b == 0xee), "{name}: row padding");
            }
            let want: &[_] = if interrupted {
                &[KEPT, RESUMED]
            } else {
                &[DISCARDED]
            };
            assert_eq!(
                begins, want,
                "{name}: pitch {pitch}, resolve copies {copies}"
            );
        }
        device.release_block(private).unwrap();
    });
}

/// The fragment function writes the colour at index 0; the one at index 2, whose writes the state
/// masks, resolves its clear.
#[test]
fn a_transient_resolve_of_two_colours_with_a_gap_discards_both_or_neither() {
    let Some(examples) = examples() else { return };
    let format = PixelFormat::RGBA8Unorm;
    let mut two = colored(&examples);
    let mut masked = ColorAttachmentDescriptor::new(format);
    masked.write_mask = ColorWriteMask::empty();
    two.color_attachments[2] = Some(masked);
    each(Label::TransientResolveColors, |name, device| {
        let two = state(name, &device, &two);
        let sources = [(); 2].map(|()| samples(&device, format, StorageMode::Memoryless));
        let mut buffers = Buffers::new(&device);
        let (positions, colors) = vertices(&device, &mut buffers);
        let queue = device.new_command_queue(4).unwrap();
        let discarded = "secondary clear/discard clear/discard any/store any/store";
        let kept = "secondary clear/store clear/store any/store any/store";
        let inline = "inline clear/store clear/store any/store any/store";
        #[derive(Clone, Copy, Debug, PartialEq)]
        enum Late {
            Never,
            BeforeTheDraw,
            AfterTheDraw,
        }
        let resolve = StoreAction::MultisampleResolve;
        for (second, late, want) in [
            (resolve, Late::Never, discarded),
            (resolve, Late::BeforeTheDraw, inline),
            (resolve, Late::AfterTheDraw, kept),
            (StoreAction::Unknown, Late::Never, inline),
            (resolve, Late::Never, discarded),
        ] {
            let outputs = [(); 2].map(|()| output(&device, format));
            let mut d = RenderPassDescriptor::default();
            resolving(&mut d, 0, (&sources[0], &outputs[0]), black());
            let blue = ClearColor::new(0.0, 0.0, 1.0, 1.0);
            resolving(&mut d, 2, (&sources[1], &outputs[1]), blue);
            d.color_attachments[2].store_action = second;
            let cmd = queue.command_buffer().unwrap();
            log_begins();
            let mut encoder = cmd.render_command_encoder(&d).unwrap();
            let action = |encoder: &mut RenderCommandEncoder| {
                (encoder.set_color_store_action(StoreAction::StoreAndMultisampleResolve, 2))
                    .expect("a late store action");
            };
            encoder.set_render_pipeline_state(&two).unwrap();
            encoder.set_vertex_buffer(Some(&positions), 0, 0).unwrap();
            encoder.set_vertex_buffer(Some(&colors), 0, 1).unwrap();
            if late == Late::BeforeTheDraw {
                action(&mut encoder);
            }
            triangles(&mut encoder, 0, 3);
            if late == Late::AfterTheDraw {
                action(&mut encoder);
            }
            encoder.end_encoding();
            let begins = device.core().render_passes.begins();
            run(name, &cmd);
            assert_eq!(
                begins,
                [want],
                "{name}: {second:?} at 2, a late action: {late:?}"
            );
            let half = texels(|_, y| if y < SIDE / 2 { GREEN } else { BLACK });
            let [first, second] = outputs.map(|output| read(&output, 4));
            assert_eq!(first, half, "{name}: the resolve at 0");
            assert_eq!(second, texels(|_, _| BLUE), "{name}: the resolve at 2");
        }
    });
}

#[test]
fn a_transient_resolve_survives_a_secondary_that_fails() {
    let Some(examples) = examples() else { return };
    let format = PixelFormat::RGBA8Unorm;
    let Some(storing) = storing(format) else {
        return;
    };
    let plain = colored(&examples);
    each(Label::TransientResolveFailures, |name, device| {
        let core = device.core();
        let [plain, storing] = [&plain, &storing].map(|d| state(name, &device, d));
        let source = samples(&device, format, StorageMode::Memoryless);
        let mut buffers = Buffers::new(&device);
        let (positions, colors) = vertices(&device, &mut buffers);
        let out = buffers.of(&device, &STORED);
        let queue = device.new_command_queue(4).unwrap();
        // The top half green over black, then, where `interrupted`, the whole blue in a rendering
        // of its own: the command buffer, its begins and its resolve texture.
        let encoded = |interrupted: bool| {
            let into = output(&device, format);
            let mut d = RenderPassDescriptor::default();
            resolving(&mut d, 0, (&source, &into), black());
            let cmd = queue.command_buffer().unwrap();
            log_begins();
            let mut encoder = cmd.render_command_encoder(&d).unwrap();
            let plain = |encoder: &mut RenderCommandEncoder, first| {
                encoder.set_render_pipeline_state(&plain).unwrap();
                encoder.set_vertex_buffer(Some(&positions), 0, 0).unwrap();
                encoder.set_vertex_buffer(Some(&colors), 0, 1).unwrap();
                triangles(encoder, first, 3);
            };
            plain(&mut encoder, 0);
            if interrupted {
                encoder.set_render_pipeline_state(&storing).unwrap();
                encoder.set_vertex_buffer(Some(&out), 0, 0).unwrap();
                triangles(&mut encoder, 0, 3);
                encoder.memory_barrier().unwrap();
                plain(&mut encoder, 3);
            }
            encoder.end_encoding();
            (cmd, core.render_passes.begins(), into)
        };
        let drawn = |what: &str, want: &str| {
            let (cmd, begins, into) = encoded(false);
            run(name, &cmd);
            assert_eq!(begins, [want], "{name}: {what}");
            let half = texels(|_, y| if y < SIDE / 2 { GREEN } else { BLACK });
            assert_eq!(read(&into, 4), half, "{name}: {what}");
        };
        core.stands
            .fail_secondary_begins
            .store(1, Ordering::Relaxed);
        drawn("a failed begin", INLINE);
        assert_eq!(core.stands.fail_secondary_begins.load(Ordering::Relaxed), 0);
        drawn("the pass after a failed begin", DISCARDED);
        for (interrupted, want) in [(false, vec![INLINE]), (true, vec![INLINE, RESUMED])] {
            core.stands.fail_secondary_ends.store(1, Ordering::Relaxed);
            let (cmd, begins, _) = encoded(interrupted);
            assert_eq!(core.stands.fail_secondary_ends.load(Ordering::Relaxed), 0);
            assert_eq!(
                begins, want,
                "{name}: a failed end, interrupted {interrupted}"
            );
            for commit in 1..=2 {
                let committed = cmd.commit();
                assert!(
                    matches!(
                        committed,
                        Err(Error::Vulkan {
                            call: "vkEndCommandBuffer",
                            result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
                        })
                    ),
                    "{name}: interrupted {interrupted}, commit {commit}: {committed:?}"
                );
            }
            drop(cmd);
            drawn("the pass after a failed end", DISCARDED);
        }
    });
}

#[test]
fn an_idle_recorder_keeps_at_most_a_secondary_for_each_primary() {
    let Some(examples) = examples() else { return };
    let format = PixelFormat::RGBA8Unorm;
    let plain = colored(&examples);
    each(Label::TransientResolveRecorders, |name, device| {
        let core = device.core();
        let plain = state(name, &device, &plain);
        let source = samples(&device, format, StorageMode::Memoryless);
        let into = output(&device, format);
        let mut buffers = Buffers::new(&device);
        let (positions, colors) = vertices(&device, &mut buffers);
        let queue = device.new_command_queue(4).unwrap();
        let mut d = RenderPassDescriptor::default();
        resolving(&mut d, 0, (&source, &into), black());
        for round in 0..4 {
            let cmd = queue.command_buffer().unwrap();
            log_begins();
            for _ in 0..5 {
                let mut encoder = cmd.render_command_encoder(&d).unwrap();
                encoder.set_render_pipeline_state(&plain).unwrap();
                encoder.set_vertex_buffer(Some(&positions), 0, 0).unwrap();
                encoder.set_vertex_buffer(Some(&colors), 0, 1).unwrap();
                triangles(&mut encoder, 0, 3);
                encoder.end_encoding();
            }
            assert_eq!(core.render_passes.begins(), [DISCARDED; 5], "{name}");
            run(name, &cmd);
            drop(cmd);
            let mut idle = Vec::new();
            within("the recorder given back", || {
                idle = core.recorders.idle_buffers();
                idle.iter().any(|&[_, secondaries]| secondaries > 0)
            });
            assert!(
                idle.iter()
                    .all(|[primaries, secondaries]| secondaries <= primaries),
                "{name}: round {round}: the idle recorders' primaries and secondaries: {idle:?}"
            );
            let half = texels(|_, y| if y < SIDE / 2 { GREEN } else { BLACK });
            assert_eq!(read(&into, 4), half, "{name}: round {round}");
        }
    });
}

/// The secondaries a command buffer of 64 transient resolves recorded, past the one its recorder
/// keeps, leave nothing with the driver once the device is quiet: the process's mappings of the
/// render node, two or more for each on RADV, are within a few of their number before it. Five
/// resolves a command buffer make none anew after the first such one, behind one another or after
/// a quiet second, though the recorder keeps one of their secondaries.
#[test]
fn a_burst_s_secondaries_give_the_driver_s_memory_back() {
    let Some(examples) = examples() else { return };
    let format = PixelFormat::RGBA8Unorm;
    let plain = colored(&examples);
    each(Label::TransientResolveSecondariesFreed, |name, device| {
        let core = device.core();
        let held = stocked(core);
        let plain = state(name, &device, &plain);
        let source = samples(&device, format, StorageMode::Memoryless);
        let into = output(&device, format);
        let mut buffers = Buffers::new(&device);
        let (positions, colors) = vertices(&device, &mut buffers);
        let queue = device.new_command_queue(4).unwrap();
        let mut d = RenderPassDescriptor::default();
        resolving(&mut d, 0, (&source, &into), black());
        let resolve = |passes: usize| {
            let cmd = queue.command_buffer().unwrap();
            log_begins();
            for _ in 0..passes {
                let mut encoder = cmd.render_command_encoder(&d).unwrap();
                encoder.set_render_pipeline_state(&plain).unwrap();
                encoder.set_vertex_buffer(Some(&positions), 0, 0).unwrap();
                encoder.set_vertex_buffer(Some(&colors), 0, 1).unwrap();
                triangles(&mut encoder, 0, 3);
                encoder.end_encoding();
            }
            assert_eq!(
                core.render_passes.begins(),
                vec![DISCARDED; passes],
                "{name}"
            );
            run(name, &cmd);
            drop(cmd);
            within("every recorder idle", || {
                core.recorders.idle_buffers().len() as u64 == core.recorders.made()
            });
        };
        let quiet = || held.clock.advance(QUIET_NANOS);
        resolve(1);
        quiet();
        let one = mappings();
        resolve(64);
        quiet();
        let burst = mappings();
        println!("secondaries freed: {name}: render node mappings {one:?}, then {burst:?}");
        if let (Some(one), Some(burst)) = (one, burst) {
            assert!(
                burst <= one + 8,
                "{name}: render node mappings {one} after one resolve, {burst} after 64, once \
                 quiet"
            );
        }
        resolve(5);
        let anew = core.recorders.anew();
        for round in 0..3 {
            resolve(5);
            quiet();
            assert_eq!(
                core.recorders.anew(),
                anew,
                "{name}: round {round}: secondaries made anew"
            );
        }
        drop(held);
    });
}

/// The secondaries of a recorder lie in a command pool of their own, reset only after a recording
/// used one: each recorder a transient resolve left idle, taken for work of primaries alone (an
/// upload's), resets its primaries' pool and not the secondaries', and keeps its secondary.
#[test]
fn a_recorder_resets_its_secondaries_only_after_it_recorded_one() {
    let Some(examples) = examples() else { return };
    let format = PixelFormat::RGBA8Unorm;
    let plain = colored(&examples);
    each(Label::TransientResolveSecondaryPool, |name, device| {
        let core = device.core();
        let plain = state(name, &device, &plain);
        let source = samples(&device, format, StorageMode::Memoryless);
        let into = output(&device, format);
        let mut buffers = Buffers::new(&device);
        let (positions, colors) = vertices(&device, &mut buffers);
        let queue = device.new_command_queue(4).unwrap();
        let mut d = RenderPassDescriptor::default();
        resolving(&mut d, 0, (&source, &into), black());
        let resolve = || {
            let cmd = queue.command_buffer().unwrap();
            log_begins();
            let mut encoder = cmd.render_command_encoder(&d).unwrap();
            encoder.set_render_pipeline_state(&plain).unwrap();
            encoder.set_vertex_buffer(Some(&positions), 0, 0).unwrap();
            encoder.set_vertex_buffer(Some(&colors), 0, 1).unwrap();
            triangles(&mut encoder, 0, 3);
            encoder.end_encoding();
            assert_eq!(core.render_passes.begins(), [DISCARDED], "{name}");
            run(name, &cmd);
        };
        let secondaries = || -> usize {
            (core.recorders.idle_buffers().iter())
                .map(|&[_, secondaries]| secondaries)
                .sum()
        };
        let mut resolved = 0;
        for round in 0..3 {
            resolve();
            resolved += 1;
            core.pool.await_internals();
            within("every recorder idle", || {
                core.recorders.idle_buffers().len() as u64 == core.recorders.made()
            });
            // One, or more where an earlier resolve's recorder was not the last given back.
            let kept = secondaries();
            assert!(kept > 0, "{name}: round {round}: no secondary kept");
            assert_eq!(
                core.recorders.secondary_resets(),
                resolved,
                "{name}: round {round}: resets of the secondaries"
            );
            // Every idle recorder, the resolve's among them, records a primary alone.
            let idle = core.recorders.idle_buffers().len();
            let mut taken: Vec<_> = (0..idle)
                .map(|_| core.recorders.take(core).unwrap())
                .collect();
            for recorder in &mut taken {
                let command = recorder.next(core).unwrap();
                crate::record::end_own(core, command).unwrap();
            }
            for recorder in taken {
                core.recorders.give_back(core, recorder);
            }
            assert_eq!(
                (core.recorders.secondary_resets(), secondaries()),
                (resolved, kept),
                "{name}: round {round}: after {idle} recorders of primaries alone"
            );
        }
        let half = texels(|_, y| if y < SIDE / 2 { GREEN } else { BLACK });
        assert_eq!(read(&into, 4), half, "{name}: the last resolve");
        println!(
            "{name}: {} pool resets, {resolved} of secondaries, for {resolved} resolves",
            core.recorders.resets()
        );
    });
}

/// `msf_fetch_ms.ll`'s `msf_fetch_discard` adds 1 to the red it reads and keeps the rest. A plain
/// draw of blue comes before the first read: RADV of Mesa 26.3.2, its feedback loop switched off,
/// gives a pass's first draw that reads in place its target from before the load cleared it
/// (`bgr10_xr_srgb_blends_over_its_pass_s_clear_without_the_feedback_loop`).
#[test]
fn a_transient_resolve_reads_its_colour_in_place_in_the_secondary_and_after_it() {
    let Some(examples) = examples() else { return };
    let Some(engine) = library(&metal2vulkan_devtools::engine_dir().join("msf_fetch_ms.ll")) else {
        return;
    };
    let format = PixelFormat::RGBA16Float;
    let Some(storing) = storing(format) else {
        return;
    };
    let mut plain = descriptor(&examples, "colored_fragment", format);
    plain.raster_sample_count = 4;
    let mut fetching = plain.clone();
    let function = engine.function("msf_fetch_discard").expect("the function");
    fetching.fragment = Some(StageSource::Function(FunctionDescriptor::new(function)));
    each(Label::TransientResolveInPlace, |name, device| {
        let [plain, fetching, storing] =
            [&plain, &fetching, &storing].map(|d| state(name, &device, d));
        let source = samples(&device, format, StorageMode::Memoryless);
        let into = output(&device, format);
        let mut buffers = Buffers::new(&device);
        let (positions, colors) = vertices(&device, &mut buffers);
        let out = buffers.of(&device, &STORED);
        let queue = device.new_command_queue(4).unwrap();
        let reads = || device.counters().metrics().attachment_in_place_reads;
        for (interrupted, begun, red) in [
            // 2.0 and 3.0 as half floats.
            (false, vec![DISCARDED], 0x4000u16),
            (true, vec![KEPT, RESUMED], 0x4200),
        ] {
            let mut d = RenderPassDescriptor::default();
            resolving(&mut d, 0, (&source, &into), black());
            let read_before = reads();
            let cmd = queue.command_buffer().unwrap();
            log_begins();
            let mut encoder = cmd.render_command_encoder(&d).unwrap();
            encoder.set_vertex_buffer(Some(&colors), 0, 1).unwrap();
            let draw = |encoder: &mut RenderCommandEncoder, state, draws: u32| {
                encoder.set_render_pipeline_state(state).unwrap();
                encoder.set_vertex_buffer(Some(&positions), 0, 0).unwrap();
                for _ in 0..draws {
                    triangles(encoder, 3, 3);
                }
            };
            draw(&mut encoder, &plain, 1);
            draw(&mut encoder, &fetching, 2);
            if interrupted {
                encoder.set_render_pipeline_state(&storing).unwrap();
                encoder.set_vertex_buffer(Some(&out), 0, 0).unwrap();
                triangles(&mut encoder, 0, 3);
                encoder.memory_barrier().unwrap();
                draw(&mut encoder, &fetching, 1);
            }
            encoder.end_encoding();
            let begins = device.core().render_passes.begins();
            run(name, &cmd);
            assert_eq!(begins, begun, "{name}: interrupted {interrupted}");
            let draws = 2 + u64::from(interrupted);
            assert_eq!(
                reads() - read_before,
                draws,
                "{name}: the draws that read in place"
            );
            let want = [red, 0, 0x3c00, 0x3c00].map(u16::to_le_bytes);
            let want = want.as_flattened().repeat((SIDE * SIDE) as usize);
            assert_eq!(read(&into, 8), want, "{name}: interrupted {interrupted}");
        }
    });
}

/// The first draw writes the attached aspects over the top half. The second draw must pass
/// there alone, even after the first rendering ended to record a barrier. An aspect of the
/// combined format that the pass leaves out keeps its NONE store.
#[test]
fn a_transient_resolve_with_scratch_depth_and_stencil_can_discard_only_at_the_end() {
    use crate::{CompareFunction, DepthStencilDescriptor, StencilOperation};

    let Some(lib) = examples() else { return };
    let color = PixelFormat::RGBA8Unorm;
    let Some(store) = storing(color) else { return };
    each(Label::TransientResolveDepth, |name, device| {
        let source = samples(&device, color, StorageMode::Memoryless);
        let into = output(&device, color);
        let queue = device.new_command_queue(4).unwrap();
        let mut buffers = Buffers::new(&device);
        let (positions, colors) = vertices(&device, &mut buffers);
        let out = buffers.of(&device, &STORED);
        let both = PixelFormat::Depth32FloatStencil8;
        let mut mismatches = Vec::new();
        for (format, depth, stencil) in [
            (PixelFormat::Depth32Float, true, false),
            (both, true, false),
            (both, false, true),
            (both, true, true),
        ] {
            let combined = format == both;
            let mut td = TextureDescriptor::new(TextureType::Type2DMultisample, format, SIDE, SIDE);
            td.sample_count = 4;
            td.usage = TextureUsage::RENDER_TARGET;
            td.storage_mode = StorageMode::Memoryless;
            let scratch = match device.new_texture_for_views(&td) {
                Ok(t) => t,
                Err(Error::Unsupported(_)) if combined => {
                    println!("{name}: no 4-sample {format:?}");
                    continue;
                }
                Err(e) => panic!("{name}: {format:?}: {e}"),
            };
            assert!(scratch
                .object()
                .image_usage()
                .contains(vk::ImageUsageFlags::TRANSIENT_ATTACHMENT));
            let [plain, writing] = [colored(&lib), store.clone()].map(|mut p| {
                p.depth_format = depth.then_some(format);
                p.stencil_format = stencil.then_some(format);
                state(name, &device, &p)
            });
            let mut write = DepthStencilDescriptor::default();
            let mut test = DepthStencilDescriptor::default();
            if depth {
                write.depth_write_enabled = true;
                test.depth_compare_function = CompareFunction::Equal;
            }
            if stencil {
                for face in [&mut write.front_face_stencil, &mut write.back_face_stencil] {
                    face.depth_stencil_pass_operation = StencilOperation::Replace;
                }
                for face in [&mut test.front_face_stencil, &mut test.back_face_stencil] {
                    face.stencil_compare_function = CompareFunction::Equal;
                }
            }
            let [write, test] = [&write, &test].map(|d| device.new_depth_stencil_state(d));
            let mut pass = RenderPassDescriptor::default();
            resolving(&mut pass, 0, (&source, &into), black());
            let z = &mut pass.depth_attachment;
            z.load_action = LoadAction::Clear;
            z.clear_depth = 1.0;
            if stencil {
                let s = &mut pass.stencil_attachment;
                s.texture = Some(scratch.clone());
                s.load_action = LoadAction::Clear;
                s.clear_stencil = 0;
            }

            #[derive(Debug, PartialEq)]
            enum Case {
                Final,
                Interrupted,
                LateDepth,
                LateStencil,
                StoreDepth,
                StoreStencil,
                UnknownDepth,
                PrivateDepth,
            }
            use Case::*;
            for case in [
                Final,
                Interrupted,
                LateDepth,
                LateStencil,
                StoreDepth,
                StoreStencil,
                UnknownDepth,
                PrivateDepth,
            ] {
                if (!stencil && matches!(case, LateStencil | StoreStencil))
                    || (!depth && matches!(case, LateDepth | StoreDepth | UnknownDepth))
                    || (combined && case == PrivateDepth)
                {
                    continue;
                }
                let action = |keep| {
                    if keep {
                        StoreAction::Store
                    } else {
                        StoreAction::DontCare
                    }
                };
                pass.depth_attachment.store_action = action(case == StoreDepth);
                pass.stencil_attachment.store_action = action(case == StoreStencil);
                if case == UnknownDepth {
                    pass.depth_attachment.store_action = StoreAction::Unknown;
                }
                pass.depth_attachment.texture = depth.then(|| {
                    if case == PrivateDepth {
                        samples(&device, format, StorageMode::Private)
                    } else {
                        scratch.clone()
                    }
                });
                let cmd = queue.command_buffer().unwrap();
                log_begins();
                let mut enc = cmd.render_command_encoder(&pass).unwrap();
                enc.set_viewport(Viewport {
                    origin_x: 0.0,
                    origin_y: 0.0,
                    width: f64::from(SIDE),
                    height: f64::from(SIDE),
                    znear: 0.25,
                    zfar: 0.25,
                })
                .unwrap();
                let draw =
                    |enc: &mut RenderCommandEncoder, state: &crate::DepthStencilState, first| {
                        enc.set_render_pipeline_state(&plain).unwrap();
                        enc.set_vertex_buffer(Some(&positions), 0, 0).unwrap();
                        enc.set_vertex_buffer(Some(&colors), 0, 1).unwrap();
                        enc.set_depth_stencil_state(Some(state)).unwrap();
                        enc.set_stencil_reference_value(11);
                        triangles(enc, first, 3);
                    };
                draw(&mut enc, &write, 0);
                match case {
                    Interrupted => {
                        enc.set_depth_stencil_state(None).unwrap();
                        enc.set_render_pipeline_state(&writing).unwrap();
                        enc.set_vertex_buffer(Some(&out), 0, 0).unwrap();
                        triangles(&mut enc, 0, 3);
                        enc.memory_barrier().unwrap();
                    }
                    LateDepth => enc.set_depth_store_action(StoreAction::Store).unwrap(),
                    LateStencil => enc.set_stencil_store_action(StoreAction::Store).unwrap(),
                    _ => {}
                }
                draw(&mut enc, &test, 3);
                enc.end_encoding();
                let begins = device.core().render_passes.begins();
                run(name, &cmd);
                let what =
                    format!("{name}: {format:?}, depth {depth}, stencil {stencil}, {case:?}");
                let want = texels(|_, y| if y < SIDE / 2 { BLUE } else { BLACK });
                assert_eq!(read(&into, 4), want, "{what}");
                let begin = |contents: &str, load: &str, store: &str| {
                    let (z_load, z) = if depth {
                        (load, store)
                    } else {
                        ("load", "none")
                    };
                    let s = if stencil {
                        store
                    } else if combined {
                        "none"
                    } else {
                        "discard"
                    };
                    format!("{contents} {load}/{store} {z_load}/{z}/{s} any/store")
                };
                let expected = match case {
                    Final => vec![begin("secondary", "clear", "discard")],
                    Interrupted => vec![
                        begin("secondary", "clear", "store"),
                        begin("inline", "load", "store"),
                    ],
                    LateDepth | LateStencil => vec![begin("secondary", "clear", "store")],
                    StoreDepth | StoreStencil | UnknownDepth | PrivateDepth => {
                        vec![begin("inline", "clear", "store")]
                    }
                };
                println!("{what}: {begins:?}");
                if begins != expected {
                    mismatches.push((what, begins, expected));
                }
            }
        }
        assert!(mismatches.is_empty(), "{mismatches:#?}");
    });
}
