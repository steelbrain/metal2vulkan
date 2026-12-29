//! A depth texture cleared to 1 after a clear to 0 (`TextureInner::clears_depth_apart`), on every
//! device of the cfg's kind, `Depth32Float` and `Depth16Unorm`: one pass clears it to 1 and draws a
//! near triangle, and a later one, in the same command buffer or the next, loads it and draws two
//! more behind and beside the first. The colour is what one pass of the three draws leaves, byte
//! for byte, where the clear to 0 before it is the runtime's own zeroing of a new texture and where
//! it is a pass of the program's.
//!
//! RADV (Mesa 26.3.2) on a Radeon RX 550 lost the later pass's draws in the tiles the first
//! triangle partly covers.
//!
//! The clear takes a rendering of its own, one barrier more, where a clear to 0 may come before it
//! alone: at a new texture's first command buffer to run that clears it to 1, not at the next, not
//! where that command buffer never commits, and from a pass of the program's that clears it to 0
//! on, on a device with the attachment feedback loop.

use crate::tests::command::on_device::{each_device, ran};
use crate::tests::draw::on_device::{descriptor, examples, floats, pass, state, Buffers, SIDE};
use crate::{
    Buffer, CommandBuffer, CommandQueue, CompareFunction, CullMode, DepthStencilDescriptor,
    DepthStencilState, Device, LoadAction, PixelFormat, PrimitiveType, Region, RenderPipelineState,
    StorageMode, StoreAction, Texture, TextureDescriptor, TextureType, TextureUsage, Viewport,
};

/// What each pass of the test draws with.
struct Scene {
    state: RenderPipelineState,
    test: DepthStencilState,
    corners: Buffer,
    colors: Buffer,
}

impl Scene {
    /// Records a pass over `color` and `depth`, which clears both, the depth to `clear`, or loads
    /// both, and draws each of `draws`, a triangle and its depth.
    #[track_caller]
    fn pass(
        &self,
        command_buffer: &CommandBuffer,
        [color, depth]: [&Texture; 2],
        clear: Option<f64>,
        draws: &[(u32, f64)],
    ) {
        let load = match clear {
            Some(_) => LoadAction::Clear,
            None => LoadAction::Load,
        };
        let mut p = pass(color, None);
        p.color_attachments[0].load_action = load;
        p.color_attachments[0].store_action = StoreAction::Store;
        let z = &mut p.depth_attachment;
        z.texture = Some(depth.clone());
        z.load_action = load;
        z.clear_depth = clear.unwrap_or(1.0);
        z.store_action = StoreAction::Store;
        let mut e = (command_buffer.render_command_encoder(&p)).expect("a render encoder");
        e.set_cull_mode(CullMode::None);
        (e.set_depth_stencil_state(Some(&self.test))).expect("the depth test");
        (e.set_render_pipeline_state(&self.state)).expect("the state");
        (e.set_vertex_buffer(Some(&self.corners), 0, 0)).expect("the corners");
        (e.set_vertex_buffer(Some(&self.colors), 0, 1)).expect("the colours");
        for &(triangle, z) in draws {
            let side = f64::from(SIDE);
            e.set_viewport(Viewport {
                origin_x: 0.0,
                origin_y: 0.0,
                width: side,
                height: side,
                znear: z,
                zfar: z,
            })
            .expect("the viewport");
            (e.draw_primitives(PrimitiveType::Triangle, 3 * triangle, 3, 1, 0)).expect("a draw");
        }
        e.end_encoding();
    }
}

/// The near triangle, then the two the later pass draws.
const DRAWS: [(u32, f64); 3] = [(0, 0.25), (1, 0.75), (2, 0.5)];

/// A 2D texture of `format`, `SIDE` a side, for rendering alone.
fn texture(device: &Device, format: PixelFormat, storage: StorageMode) -> Texture {
    let mut d = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
    d.usage = TextureUsage::RENDER_TARGET;
    d.storage_mode = storage;
    device.new_texture_for_views(&d).expect("a texture")
}

fn color(device: &Device) -> Texture {
    texture(device, PixelFormat::RGBA8Unorm, StorageMode::Shared)
}

fn texels(texture: &Texture) -> Vec<u8> {
    let row = SIDE as usize * 4;
    let mut bytes = vec![0xee; row * SIDE as usize];
    let len = bytes.len() as u64;
    let region = Region {
        origin: [0; 3],
        size: [SIDE, SIDE, 1],
    };
    (texture.get_bytes(&mut bytes, row as u64, len, region, 0, 0)).expect("get_bytes");
    bytes
}

/// `body` with each device, a queue of it, the scene of `format` and `format`.
fn each_scene(mut body: impl FnMut(&str, &Device, &CommandQueue, &Scene, PixelFormat)) {
    let library = examples();
    each_device(|name, _, device| {
        let mut buffers = Buffers::new(&device);
        // Three triangles that overlap, no edge of them along a row or a column.
        let corners = buffers.of(
            &device,
            &floats(&[
                -1.0, -0.9, 0.55, -0.8, -0.7, 0.95, -0.3, -0.95, 0.97, 0.1, -0.6, 0.9, 0.9, 0.93,
                -0.93, 0.2, 0.3, -0.97,
            ]),
        );
        let primaries = [
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 1.0],
        ];
        let colors = buffers.of(
            &device,
            &floats(&primaries.map(|c| [c; 3].concat()).concat()),
        );
        let queue = device.new_command_queue(4).expect("a queue");
        for format in [PixelFormat::Depth32Float, PixelFormat::Depth16Unorm] {
            let what = format!("{name}: {format:?}");
            let mut d = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
            d.depth_format = Some(format);
            let mut test = DepthStencilDescriptor::default();
            test.depth_compare_function = CompareFunction::Less;
            test.depth_write_enabled = true;
            let scene = Scene {
                state: state(&what, &device, &d),
                test: device.new_depth_stencil_state(&test),
                corners: corners.clone(),
                colors: colors.clone(),
            };
            body(&what, &device, &queue, &scene, format);
        }
    });
}

#[test]
fn every_device_tests_a_later_pass_against_a_depth_cleared_past_zero() {
    each_scene(|what, device, queue, scene, format| {
        let depth = || texture(device, format, StorageMode::Private);
        let render = |depth: &Texture, zeroed: bool, cut: bool, apart: bool| {
            let color = color(device);
            let to = [&color, depth];
            if zeroed {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                scene.pass(&command_buffer, to, Some(0.0), &[]);
                ran(what, &command_buffer);
            }
            let mut command_buffer = queue.command_buffer().expect("a command buffer");
            match cut {
                false => scene.pass(&command_buffer, to, Some(1.0), &DRAWS),
                true => {
                    scene.pass(&command_buffer, to, Some(1.0), &DRAWS[..1]);
                    if apart {
                        ran(what, &command_buffer);
                        command_buffer = queue.command_buffer().expect("a command buffer");
                    }
                    scene.pass(&command_buffer, to, None, &DRAWS[1..]);
                }
            }
            ran(what, &command_buffer);
            texels(&color)
        };
        let whole = render(&depth(), false, false, false);
        for primary in 0..3 {
            let covered = whole
                .chunks(4)
                .filter(|texel| texel[primary] == 255)
                .count();
            assert!(covered > 0, "{what}: triangle {primary} is seen");
        }
        for apart in [false, true] {
            let kept = depth();
            for (zeroed, how) in [
                (false, "a new texture"),
                (false, "the texture again"),
                (true, "a pass's clear to 0 before"),
                (true, "a pass's clear to 0 before, again"),
            ] {
                let cut = render(&kept, zeroed, true, apart);
                let lost = (cut.chunks(4).zip(whole.chunks(4)))
                    .filter(|(cut, whole)| cut != whole)
                    .count();
                assert_eq!(
                    lost, 0,
                    "{what}: {how}, command buffers apart {apart}: the texels unlike one pass's"
                );
            }
        }
    });
}

#[test]
fn a_depth_clear_takes_a_rendering_of_its_own_only_past_a_clear_to_zero() {
    each_scene(|what, device, queue, scene, format| {
        let color = color(device);
        // The barriers inside encoders of a command buffer whose one pass clears `depth`.
        let barriers = |depth: &Texture, clear: f64, commits: bool| {
            let before = device.counters().metrics().other_barriers;
            let command_buffer = queue.command_buffer().expect("a command buffer");
            scene.pass(&command_buffer, [&color, depth], Some(clear), &DRAWS);
            if commits {
                ran(what, &command_buffer);
            }
            drop(command_buffer);
            device.counters().metrics().other_barriers - before
        };
        let apart = u64::from(device.core().capabilities.feedback_loop);
        let depth = texture(device, format, StorageMode::Private);
        let counts = [
            (1.0, false),
            (1.0, true),
            (1.0, true),
            (0.5, true),
            (0.0, true),
            (1.0, true),
            (1.0, true),
        ]
        .map(|(clear, commits)| barriers(&depth, clear, commits));
        // The one that never commits counts only where its encoder's end added what it counted.
        assert!(
            counts[0] <= apart,
            "{what}: a command buffer never committed"
        );
        assert_eq!(
            counts[1..],
            [apart, 0, 0, 0, apart, apart],
            "{what}: the clears in renderings of their own"
        );
        let reversed = texture(device, format, StorageMode::Private);
        assert_eq!(
            barriers(&reversed, 0.0, true),
            0,
            "{what}: a new texture cleared to 0"
        );
    });
}

/// A command buffer committed first whose clear to 1 waits for an event runs behind one committed
/// after it that signals the event, whose clear to 1 is then the first past the new texture's
/// zeroing: that one takes a rendering of its own too, and its next pass loses no draw. A clear to
/// 1 encoded once both are submitted takes none.
#[test]
fn a_depth_clear_held_at_an_event_leaves_the_one_that_runs_first_a_rendering_of_its_own() {
    each_scene(|what, device, queue, scene, format| {
        let count = || device.counters().metrics().other_barriers;
        let whole = {
            let [color, depth] = [color(device), texture(device, format, StorageMode::Private)];
            let command_buffer = queue.command_buffer().expect("a command buffer");
            scene.pass(&command_buffer, [&color, &depth], Some(1.0), &DRAWS);
            ran(what, &command_buffer);
            texels(&color)
        };
        let [color, aside] = [color(device), color(device)];
        let depth = texture(device, format, StorageMode::Private);
        let other = device.new_command_queue(4).expect("a queue");
        let event = device.new_event().expect("an event");
        let held = queue.command_buffer().expect("a command buffer");
        held.encode_wait_for_event(&event, 1).expect("a wait");
        scene.pass(&held, [&aside, &depth], Some(1.0), &DRAWS);
        held.commit().expect("a commit");
        let first = other.command_buffer().expect("a command buffer");
        let before = count();
        scene.pass(&first, [&color, &depth], Some(1.0), &DRAWS[..1]);
        first.commit().expect("a commit");
        let next = other.command_buffer().expect("a command buffer");
        scene.pass(&next, [&color, &depth], None, &DRAWS[1..]);
        (next.encode_signal_event(&event, 1)).expect("a signal");
        next.commit().expect("a commit");
        let apart = count() - before;
        held.wait_until_completed().expect("a wait");
        for command_buffer in [&held, &first, &next] {
            assert_eq!(command_buffer.error(), None, "{what}");
        }
        let before = count();
        let last = queue.command_buffer().expect("a command buffer");
        scene.pass(&last, [&aside, &depth], Some(1.0), &DRAWS);
        ran(what, &last);
        let cut = texels(&color);
        let lost = (cut.chunks(4).zip(whole.chunks(4)))
            .filter(|(cut, whole)| cut != whole)
            .count();
        let taken = u64::from(device.core().capabilities.feedback_loop);
        assert_eq!(
            ([apart, count() - before], lost),
            ([taken, 0], 0),
            "{what}: the renderings apart, and the texels unlike one pass's"
        );
    });
}
