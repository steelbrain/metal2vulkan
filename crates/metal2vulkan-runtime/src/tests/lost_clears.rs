//! A blended draw lies over the clear its pass began with, not over what the target held before the
//! pass, where a blended draw of the pass before it still runs: the driver-bug row
//! `DriverBug::UnblendedBetweenBlends`, by which a pass that clears a colour of one sample begins
//! behind a barrier in place of none (`crate::render_encoder`).
//!
//! Under a device cfg, on every device of the cfg's kind, as it is and with the row applied to it:
//! two small targets of one sample, made once, and in each step one command buffer of two passes,
//! one into each, every pass a clear and a rectangle blended over it, its colour sampled; then a
//! kernel reads both. Each step's colour is not the last step's, so a texel blended over what the
//! step before left is told from one blended over the clear. Each target's texels are the blend
//! over the clear. Without the row a Radeon 780M loses the second pass's clear in every step.
//!
//! And what waits: the row's barrier stands before a pass that clears behind one that blends, and
//! nowhere else. A pass that clears behind one that blends nothing, one that loads, and one behind
//! a barrier since the blend begin with none.

use crate::floor::DriverBug;
use crate::tests::command::on_device::{dispatched_on, each_device_with, ran};
use crate::tests::draw::on_device::{
    bytes_of, floats, kernel_state, library, put, stage, state, Buffers,
};
use crate::{
    Buffer, ClearColor, ColorAttachmentDescriptor, CommandBuffer, CommandQueue,
    ComputePipelineState, Device, DeviceOptions, Error, IndexClass, LoadAction, PixelFormat,
    PrimitiveType, RenderCommandEncoder, RenderPassDescriptor, RenderPipelineDescriptor,
    RenderPipelineState, StorageMode, StoreAction, Texture, TextureDescriptor, TextureType,
    TextureUsage,
};
use metal2vulkan::metal::BlendFactor as F;
use metal2vulkan_devtools::{engine_dir, fixtures_dir};

const SIDE: u32 = 8;
const FIRST: u32 = 4096;
const STEPS: usize = 40;
const CLEAR: [f32; 4] = [0.0, 0.125, 0.25, 1.0];
/// The rectangle's colours, a step each in turn, its alpha one half, and what they make over the
/// clear.
const COLORS: [[f32; 4]; 2] = [[0.5, 0.0, 0.0, 0.5], [0.0, 0.5, 0.25, 0.5]];
const FORMATS: [PixelFormat; 2] = [PixelFormat::BGRA8Unorm, PixelFormat::RGB10A2Unorm];

fn with_the_row() -> DeviceOptions {
    DeviceOptions {
        driver_bugs: &[DriverBug::UnblendedBetweenBlends],
        // The row once, on a driver that has it too.
        lifted_bugs: &[DriverBug::UnblendedBetweenBlends],
        ..DeviceOptions::default()
    }
}

/// What one device draws with into targets of one format.
struct Kit<'a> {
    name: &'a str,
    format: PixelFormat,
    device: &'a Device,
    queue: CommandQueue,
    /// The rectangle, its colour sampled: blended, and stored as it is.
    blended: RenderPipelineState,
    stored: RenderPipelineState,
    targets: [Texture; 2],
    /// Of each colour, what the rectangle samples it from.
    sources: [[Texture; 2]; 2],
    texels: ComputePipelineState,
    out: Buffer,
    _buffers: Buffers,
}

fn begun(target: &Texture, load: LoadAction) -> RenderPassDescriptor {
    let mut d = RenderPassDescriptor::default();
    let c = &mut d.color_attachments[0];
    c.texture = Some(target.clone());
    c.load_action = load;
    c.store_action = StoreAction::Store;
    let [red, green, blue, alpha] = CLEAR.map(f64::from);
    c.clear_color = ClearColor {
        red,
        green,
        blue,
        alpha,
    };
    d
}

impl<'a> Kit<'a> {
    fn new(name: &'a str, device: &'a Device, format: PixelFormat) -> Kit<'a> {
        let fixture = library(&engine_dir().join("psb_reads.ll"));
        let kernels = library(&fixtures_dir().join("forms/failed_stencil_tests.ll"));
        let of = |library, [vertex, fragment]: [&str; 2], blended: bool| {
            let mut d = RenderPipelineDescriptor::new(stage(library, vertex));
            d.fragment = Some(stage(library, fragment));
            let mut c = ColorAttachmentDescriptor::new(format);
            c.blending_enabled = blended;
            if blended {
                c.source_rgb_blend_factor = F::One;
                c.source_alpha_blend_factor = F::One;
                c.destination_rgb_blend_factor = F::OneMinusSourceAlpha;
                c.destination_alpha_blend_factor = F::OneMinusSourceAlpha;
            }
            d.color_attachments[0] = Some(c);
            state(name, device, &d)
        };
        let texture = |at: u32, format, usage, mode| {
            let mut d = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
            d.usage = usage;
            d.storage_mode = mode;
            (device.new_texture(&d, Some(FIRST + at))).unwrap_or_else(|e| panic!("{name}: {e}"))
        };
        let mut buffers = Buffers::new(device);
        Kit {
            name,
            format,
            device,
            queue: device.new_command_queue(4).expect("a queue"),
            blended: of(&fixture, ["psb_rect", "psb_masked"], true),
            stored: of(&fixture, ["psb_rect", "psb_masked"], false),
            targets: std::array::from_fn(|at| {
                let usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
                texture(at as u32, format, usage, StorageMode::Private)
            }),
            sources: std::array::from_fn(|k| {
                let [r, g, b, a] = COLORS[k];
                // `psb_masked` answers (b, r, g) of the first, and the second's alpha.
                [[g, b, r, 1.0], [0.0, 0.0, 0.0, a]].map(|texel| {
                    let at = 2 + 2 * k as u32 + u32::from(texel[3] != 1.0);
                    let usage = TextureUsage::SHADER_READ;
                    let made = texture(at, PixelFormat::RGBA32Float, usage, StorageMode::Shared);
                    put(&made, 0, 0, &floats(&texel).repeat((SIDE * SIDE) as usize));
                    made
                })
            }),
            texels: kernel_state(device, &kernels, "fst_texels"),
            out: buffers.of(device, &[0; 64 * 16]),
            _buffers: buffers,
        }
    }

    fn done(&self, result: Result<(), Error>) {
        result.unwrap_or_else(|error| panic!("{}: {error}", self.name));
    }

    /// The rectangle within the outermost texels, of colour `color`.
    fn rectangle(
        &self,
        encoder: &mut RenderCommandEncoder,
        state: &RenderPipelineState,
        color: usize,
    ) {
        self.done(encoder.set_render_pipeline_state(state));
        self.done(encoder.set_vertex_bytes(&floats(&[-0.75, -0.75, 0.75, 0.75]), 0));
        let [first, second] = &self.sources[color];
        self.done(encoder.set_fragment_texture(Some(first), 0));
        self.done(encoder.set_fragment_texture(Some(second), 3));
        self.done(encoder.draw_primitives(PrimitiveType::Triangle, 0, 6, 1, 0));
    }

    /// A pass into target `at` that draws the rectangle through `state`.
    fn pass(&self, command_buffer: &CommandBuffer, at: usize, load: LoadAction, color: usize) {
        self.pass_of(command_buffer, at, load, (&self.blended, color));
    }

    fn pass_of(
        &self,
        command_buffer: &CommandBuffer,
        at: usize,
        load: LoadAction,
        (state, color): (&RenderPipelineState, usize),
    ) {
        let pass = begun(&self.targets[at], load);
        let mut encoder = (command_buffer.render_command_encoder(&pass)).expect("a pass");
        self.rectangle(&mut encoder, state, color);
        encoder.end_encoding();
    }

    /// The wrong texels of target `at`, whose rectangle is colour `color` over the clear.
    fn wrong(&self, at: usize, color: usize) -> Vec<String> {
        dispatched_on(self.name, &self.queue, &self.texels, |encoder| {
            encoder.set_texture(Some(&self.targets[at]), 0)?;
            encoder.set_buffer(Some(&self.out), 0, 1)?;
            encoder.dispatch_threads([SIDE, SIDE, 1], [SIDE, SIDE, 1])
        });
        let got: Vec<f32> = (bytes_of(&self.out).as_chunks::<4>().0.iter())
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect();
        let source = COLORS[color];
        let over: [f32; 4] = std::array::from_fn(|k| source[k] + CLEAR[k] * (1.0 - source[3]));
        (got.chunks(4).enumerate())
            .filter_map(|(at, texel)| {
                let (x, y) = (at as u32 % SIDE, at as u32 / SIDE);
                let within = (1..SIDE - 1).contains(&x) && (1..SIDE - 1).contains(&y);
                let want = if within { over } else { CLEAR };
                let off = (texel.iter().zip(want)).any(|(g, w)| (g - w).abs() > 0.02);
                off.then(|| format!("({x}, {y}) {texel:.3?}, not {want:.3?}"))
            })
            .collect()
    }

    /// Every step of `encode`, of its colour, and the wrong texels of both targets.
    fn steps(&self, what: &str, encode: impl Fn(&CommandBuffer, usize)) -> Vec<String> {
        let mut wrong = Vec::new();
        for step in 0..STEPS {
            let command_buffer = self.queue.command_buffer().expect("a command buffer");
            encode(&command_buffer, step % 2);
            ran(self.name, &command_buffer);
            for at in 0..2 {
                let texels = self.wrong(at, step % 2);
                if !texels.is_empty() {
                    wrong.push(format!("step {step}, target {at}: {}", texels.join("; ")));
                }
            }
        }
        println!(
            "lost clears: {}: {what}: {} of {} wrong",
            self.name,
            wrong.len(),
            2 * STEPS
        );
        wrong
    }
}

fn each(options: fn() -> DeviceOptions, run: impl Fn(&Kit)) {
    each_device_with(options, |name, _, device| {
        (device.grant_indices(IndexClass::Texture, FIRST, 8)).expect("a grant");
        for format in FORMATS {
            run(&Kit::new(name, &device, format));
        }
    });
}

fn over_the_clear(kit: &Kit) {
    let what = format!("{:?}", kit.format);
    let wrong = kit.steps(&what, |command_buffer, color| {
        kit.pass(command_buffer, 0, LoadAction::Clear, color);
        kit.pass(command_buffer, 1, LoadAction::Clear, color);
    });
    assert!(
        wrong.is_empty(),
        "{}: {what}: {}",
        kit.name,
        wrong.join("\n")
    );
}

#[test]
fn a_blended_draw_lies_over_the_clear_of_its_pass() {
    each(DeviceOptions::default, over_the_clear);
}

#[test]
fn with_the_row_a_blended_draw_lies_over_the_clear_of_its_pass() {
    each(with_the_row, over_the_clear);
}

/// The same two passes, each in a command buffer of its own, the two committed together: the
/// barrier that ends the first has the second's clear wait, so its pass begins with none.
#[test]
fn a_blended_draw_lies_over_the_clear_of_its_pass_in_the_next_command_buffer() {
    each(with_the_row, |kit| {
        let what = format!("{:?}, two command buffers", kit.format);
        let wrong = kit.steps(&what, |command_buffer, color| {
            let first = kit.queue.command_buffer().expect("a command buffer");
            kit.pass(&first, 0, LoadAction::Clear, color);
            kit.pass(command_buffer, 1, LoadAction::Clear, color);
            kit.done(first.commit());
        });
        assert!(
            wrong.is_empty(),
            "{}: {what}: {}",
            kit.name,
            wrong.join("\n")
        );
    });
}

/// The row's barrier, counted in `Metrics::pass_start_barriers` of a command buffer's second pass,
/// where `Metrics::passes_apart` counts a pass that began with none: on a device that has the row
/// before a clear behind a blend alone, on every other before none.
fn waits(kit: &Kit) {
    let core = kit.device.core();
    // Without unified image layouts each pass moves its target, by a barrier of its own.
    if !core.capabilities.unified_layouts {
        return;
    }
    let row = core.has_bug(DriverBug::UnblendedBetweenBlends);
    let counted = |what: &str, waits: bool, encode: &dyn Fn(&CommandBuffer)| {
        let counts = || {
            let metrics = kit.device.counters().metrics();
            [metrics.pass_start_barriers, metrics.passes_apart]
        };
        let before = counts();
        let command_buffer = kit.queue.command_buffer().expect("a command buffer");
        encode(&command_buffer);
        ran(kit.name, &command_buffer);
        let after = counts();
        let got = [after[0] - before[0], after[1] - before[1]];
        let want = [u64::from(waits), u64::from(!waits)];
        assert_eq!(got, want, "{}: {what}: barriers, passes apart", kit.name);
    };
    let (clear, load) = (LoadAction::Clear, LoadAction::Load);
    counted("a clear behind a blend", row, &|cb| {
        kit.pass(cb, 0, clear, 0);
        kit.pass(cb, 1, clear, 0);
    });
    counted("a load behind a blend", false, &|cb| {
        kit.pass(cb, 0, clear, 0);
        kit.pass(cb, 1, load, 0);
    });
    counted("a clear behind no blend", false, &|cb| {
        kit.pass_of(cb, 0, clear, (&kit.stored, 0));
        kit.pass(cb, 1, clear, 0);
    });
}

#[test]
fn a_pass_that_clears_behind_a_blend_waits_on_a_driver_of_the_row_alone() {
    each(DeviceOptions::default, waits);
}

#[test]
fn with_the_row_a_pass_that_clears_behind_a_blend_waits_and_no_other() {
    each(with_the_row, waits);
}
