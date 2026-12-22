//! The dynamic state a command buffer holds between its render encoders (`crate::dynamic`): each
//! encoder draws with its own states, or Metal's defaults, whatever the encoder before it and what
//! comes between leave, on every device.
//!
//! - Between two encoders nothing, or a blit of the driver's own copy: the command buffer holds
//!   every state still.
//! - A copy into a depth texture's samples, which the runtime draws through a pipeline of its own;
//!   a pass into two planes, which it loads and stores through its own; and a transient resolve,
//!   whose encoder records into a secondary command buffer: each leaves none held, and the next
//!   encoder's draw records all of them again.
//!
//! `llvm-as` assembles the fixture; without it the tests skip visibly.

use crate::tests::command::on_device::each_device;
use crate::tests::draw::on_device::{
    descriptor, examples, floats, pass, read, run, state, target, texels, Buffers, BLACK, GREEN,
    SIDE,
};
use crate::tests::labels::Label;
use crate::tests::{transient_resolve, ycbcr_render};
use crate::{
    BlitOption, Buffer, BufferLayout, CommandBuffer, CompareFunction, CullMode,
    DepthStencilDescriptor, DepthStencilState, Device, IndexClass, PixelFormat, PrimitiveType,
    RenderPassDescriptor, RenderPipelineDescriptor, RenderPipelineState, ScissorRect, StorageMode,
    Texture, TextureDescriptor, TexturePlace, TextureType, TextureUsage, Viewport, Winding,
};
use metal2vulkan::metal::BlendFactor;

/// The states a command buffer holds once an encoder drew.
const EVERY: usize = 10;

/// The state every encoder draws through: white vertices in the encoder's blend colour, over a
/// depth and a stencil.
fn blended() -> Option<RenderPipelineDescriptor> {
    let mut d = descriptor(&examples()?, "colored_fragment", PixelFormat::RGBA8Unorm);
    let blend = d.color_attachments[0].as_mut().expect("a colour");
    blend.blending_enabled = true;
    blend.source_rgb_blend_factor = BlendFactor::BlendColor;
    blend.destination_rgb_blend_factor = BlendFactor::Zero;
    blend.source_alpha_blend_factor = BlendFactor::BlendAlpha;
    blend.destination_alpha_blend_factor = BlendFactor::Zero;
    d.depth_format = Some(PixelFormat::Depth32FloatStencil8);
    d.stencil_format = Some(PixelFormat::Depth32FloatStencil8);
    Some(d)
}

/// Two counterclockwise triangles over every column but the last, then two clockwise ones over
/// it.
fn positions() -> Vec<f32> {
    let edge = 1.0 - 2.0 / SIDE as f32;
    let [a, b, c, d] = [[-1.0, -1.0], [edge, -1.0], [edge, 1.0], [-1.0, 1.0]];
    let [e, f, g, h] = [[edge, -1.0], [1.0, -1.0], [1.0, 1.0], [edge, 1.0]];
    [a, b, c, a, c, d, e, g, f, e, h, g].concat()
}

struct Rig {
    state: RenderPipelineState,
    tests: DepthStencilState,
    both: Texture,
    positions: Buffer,
    colors: Buffer,
}

impl Rig {
    fn new(
        name: &str,
        device: &Device,
        d: &RenderPipelineDescriptor,
        buffers: &mut Buffers,
    ) -> Rig {
        let mut tests = DepthStencilDescriptor::default();
        tests.depth_compare_function = CompareFunction::Less;
        tests.depth_write_enabled = true;
        for face in [&mut tests.front_face_stencil, &mut tests.back_face_stencil] {
            face.stencil_compare_function = CompareFunction::Equal;
        }
        let mut both = TextureDescriptor::new(
            TextureType::Type2D,
            PixelFormat::Depth32FloatStencil8,
            SIDE,
            SIDE,
        );
        both.usage = TextureUsage::RENDER_TARGET;
        both.storage_mode = StorageMode::Private;
        Rig {
            state: state(name, device, d),
            tests: device.new_depth_stencil_state(&tests),
            both: (device.new_texture_for_views(&both)).expect("a depth and stencil"),
            positions: buffers.of(device, &floats(&positions())),
            colors: buffers.of(device, &floats(&[1.0; 12 * 4])),
        }
    }

    /// An encoder of `command_buffer` into a new target: with every state set (`set`), each of
    /// which the texels show, or with none.
    fn encode(&self, device: &Device, command_buffer: &CommandBuffer, set: bool) -> Texture {
        let color = target(device, PixelFormat::RGBA8Unorm, TextureUsage::RENDER_TARGET);
        let mut d: RenderPassDescriptor = pass(&color, Some(&self.both));
        d.stencil_attachment.clear_stencil = 1;
        d.depth_attachment.texture = Some(self.both.clone());
        let mut e = (command_buffer.render_command_encoder(&d)).expect("an encoder");
        e.set_render_pipeline_state(&self.state).expect("the state");
        (e.set_vertex_buffer(Some(&self.positions), 0, 0)).expect("the positions");
        (e.set_vertex_buffer(Some(&self.colors), 0, 1)).expect("the colours");
        if set {
            (e.set_depth_stencil_state(Some(&self.tests))).expect("the tests");
            e.set_stencil_reference_value(1);
            e.set_cull_mode(CullMode::Back);
            e.set_front_facing_winding(Winding::CounterClockwise);
            e.set_depth_bias(-1.0, 0.0, 0.0);
            let [r, g, b, a] = GREEN;
            e.set_blend_color(r, g, b, a);
            // Rows 0 to 5, of which the scissor cuts row 0.
            e.set_viewport(Viewport {
                origin_x: 0.0,
                origin_y: 0.0,
                width: f64::from(SIDE),
                height: 6.0,
                znear: 0.0,
                zfar: 1.0,
            })
            .expect("a viewport");
            e.set_scissor_rect(ScissorRect {
                x: 0,
                y: 1,
                width: u64::from(SIDE),
                height: u64::from(SIDE - 1),
            });
        }
        (e.draw_primitives(PrimitiveType::Triangle, 0, 12, 1, 0)).expect("a draw");
        e.end_encoding();
        color
    }

    /// Four encoders in one command buffer, the states set in the first, second and fourth, the
    /// third drawing with Metal's defaults, and `between` after each of the first three, which
    /// leaves `held` states held.
    fn draws(
        &self,
        name: &str,
        device: &Device,
        what: &str,
        held: usize,
        between: &mut dyn FnMut(&CommandBuffer),
    ) {
        let queue = device.new_command_queue(4).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut targets = Vec::new();
        for (at, set) in [true, true, false, true].into_iter().enumerate() {
            targets.push((set, self.encode(device, &command_buffer, set)));
            assert_eq!(
                command_buffer.dynamic_held_for_test(),
                EVERY,
                "{name}: {what}"
            );
            if at < 3 {
                between(&command_buffer);
                let left = command_buffer.dynamic_held_for_test();
                assert_eq!(left, held, "{name}: held after {what}");
            }
        }
        run(name, &command_buffer);
        // The states' draw covers rows 1 to 5 of every column but the last, whose triangles the
        // cull mode drops; the defaults' covers every pixel with a blend colour of zeros.
        let drawn = |x, y| x < SIDE - 1 && (1..6).contains(&y);
        let states = texels(|x, y| if drawn(x, y) { GREEN } else { BLACK });
        for (at, (set, color)) in targets.iter().enumerate() {
            let want = if *set {
                states.clone()
            } else {
                texels(|_, _| [0.0; 4])
            };
            assert_eq!(read(color, 4), want, "{name}: {what}: encoder {at}");
        }
        println!("{name}: four encoders drew their own states, {what} between them");
    }
}

#[test]
fn every_device_draws_each_encoder_s_own_states_after_another_encoder_s() {
    let Some(d) = blended() else { return };
    each_device(Label::DynamicStates, |name, _, device| {
        let mut buffers = Buffers::sized(&device, 1 << 20);
        let rig = Rig::new(name, &device, &d, &mut buffers);
        rig.draws(name, &device, "nothing", EVERY, &mut |_| {});
        let [from, to] = [(); 2].map(|()| buffers.of(&device, &[7; 256]));
        rig.draws(name, &device, "a buffer's copy", EVERY, &mut |cb| {
            let mut blit = cb.blit_command_encoder().expect("an encoder");
            (blit.copy_from_buffer_to_buffer(&from, 0, &to, 0, 256)).expect("a copy");
            blit.end_encoding();
        });
        let first = IndexClass::Texture.range().start;
        let _textures = (device.grant_indices(IndexClass::Texture, first, 2))
            .unwrap_or_else(|error| panic!("{name}: a grant: {error}"));
        if device.supports_texture_sample_count(4) {
            let format = PixelFormat::Depth16Unorm;
            let mut td = TextureDescriptor::new(TextureType::Type2DMultisample, format, SIDE, SIDE);
            td.sample_count = 4;
            td.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
            td.storage_mode = StorageMode::Private;
            let depth = (device.new_texture(&td, Some(first)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let row = u64::from(SIDE) * 4 * 2;
            let source = buffers.of(&device, &vec![0x55; (row * u64::from(SIDE)) as usize]);
            let layout = BufferLayout {
                offset: 0,
                bytes_per_row: row,
                bytes_per_image: row * u64::from(SIDE),
            };
            let at = TexturePlace {
                slice: 0,
                level: 0,
                origin: [0; 3],
            };
            rig.draws(name, &device, "a copy into samples", 0, &mut |cb| {
                let mut blit = cb.blit_command_encoder().expect("an encoder");
                let size = [SIDE, SIDE, 1];
                (blit.copy_from_buffer_with_options(
                    &source,
                    layout,
                    size,
                    &depth,
                    at,
                    BlitOption::None,
                ))
                .unwrap_or_else(|error| panic!("{name}: the copy in: {error}"));
                blit.end_encoding();
            });
        } else {
            println!("{name}: not run: no texture of 4 samples to copy into");
        }
        if device.core().translator.profile().second_planes() {
            let surface = ycbcr_render::on_device::surface(name, &device);
            let usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            let format = PixelFormat::RGB84442P;
            let planes = ycbcr_render::on_device::planes(&surface, format, usage, first + 1)
                .unwrap_or_else(|error| panic!("{name}: the planes: {error}"));
            let pass = ycbcr_render::on_device::cleared(&planes);
            rig.draws(name, &device, "a pass into two planes", 0, &mut |cb| {
                (cb.render_command_encoder(&pass))
                    .unwrap_or_else(|error| panic!("{name}: the pass: {error}"))
                    .end_encoding();
            });
        } else {
            println!("{name}: not run: no texture held as two planes");
        }
    });
}

#[test]
fn a_transient_resolve_leaves_the_next_encoder_its_own_states() {
    let (Some(d), Some(library)) = (blended(), examples()) else {
        return;
    };
    let mut plain = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
    plain.raster_sample_count = 4;
    transient_resolve::each(Label::DynamicStatesSecondary, |name, device| {
        let mut buffers = Buffers::new(&device);
        let rig = Rig::new(name, &device, &d, &mut buffers);
        let plain = state(name, &device, &plain);
        let format = PixelFormat::RGBA8Unorm;
        let samples = transient_resolve::samples(&device, format, StorageMode::Memoryless);
        let into = target(&device, format, TextureUsage::RENDER_TARGET);
        let mut pass = RenderPassDescriptor::default();
        let black = transient_resolve::black();
        transient_resolve::resolving(&mut pass, 0, (&samples, &into), black);
        rig.draws(name, &device, "a transient resolve", 0, &mut |cb| {
            crate::render_pass::log_begins();
            let mut e = (cb.render_command_encoder(&pass))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            e.set_render_pipeline_state(&plain).expect("the state");
            (e.set_vertex_buffer(Some(&rig.positions), 0, 0)).expect("the positions");
            (e.set_vertex_buffer(Some(&rig.colors), 0, 1)).expect("the colours");
            e.set_cull_mode(CullMode::Front);
            (e.draw_primitives(PrimitiveType::Triangle, 0, 12, 1, 0)).expect("a draw");
            e.end_encoding();
            let begins = device.core().render_passes.begins();
            assert!(
                begins.iter().any(|begin| begin.starts_with("secondary")),
                "{name}: the pass records into a secondary: {begins:?}"
            );
        });
    });
}
