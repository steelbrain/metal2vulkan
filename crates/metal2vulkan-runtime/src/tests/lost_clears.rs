//! A blended draw lies over the clear its pass began with, and over what an unblended draw of its
//! pass stored, not over what the target held before, where a blended draw ahead of that clear or
//! that draw still runs: the driver-bug row `DriverBug::UnblendedBetweenBlends`, by which a pass
//! that clears a colour of one sample begins behind a barrier in place of none
//! (`crate::render_encoder`), and every fragment module declares the coverage mask
//! (`crate::each_pixel`).
//!
//! Under a device cfg, on every device of the cfg's kind, as it is and with the row applied to it:
//! two small targets of one sample, made once, and in each step one command buffer of two passes,
//! one into each, every pass a clear and a rectangle blended over it, its colour sampled; then a
//! kernel reads both. Each step's colour is not the last step's, so a texel blended over what the
//! step before left is told from one blended over the clear. Each target's texels are the blend
//! over the clear. Without the row a Radeon 780M loses the second pass's clear in every step.
//!
//! And inside one pass: the rectangle, a draw of the whole target that stores the clear's colour,
//! and the rectangle again ([`Form`]). The middle draw is one triangle that covers the target, or
//! two that share the other diagonal than the rectangle's two do, its colour from a buffer, a
//! function's that has a texture, four ways, or interpolated. Without the declaration the 780M
//! loses the middle draw at the diagonal where its function takes nothing that varies between
//! fragments: in all but the last. So a driver of the row that takes no notice of the declaration
//! any more fails here, on a card with the fault.
//!
//! And what waits: a pass that clears behind one that blends draws a small target's clear itself
//! (`crate::drawn_clears`) and begins with no barrier; one that clears a larger target, or renders
//! through render pass objects, begins behind the row's barrier. A pass that clears behind one that
//! blends nothing, one that loads, and one behind a barrier since the blend begin with none.

use crate::floor::DriverBug;
use crate::tests::command::on_device::{dispatched_on, each_device_with, ran};
use crate::tests::draw::on_device::{
    bytes_of, floats, kernel_state, library, put, stage, state, Buffers,
};
use crate::tests::storage_element::on_device::place_id;
use crate::{
    Buffer, ClearColor, ColorAttachmentDescriptor, CommandBuffer, CommandQueue,
    ComputePipelineState, Device, DeviceOptions, Error, IndexClass, Library, LoadAction,
    PixelFormat, PrimitiveType, RenderCommandEncoder, RenderPassDescriptor,
    RenderPipelineDescriptor, RenderPipelineState, Resource, ResourceUsage, StorageMode,
    StoreAction, Texture, TextureDescriptor, TextureType, TextureUsage,
};
use metal2vulkan::metal::BlendFactor as F;
use metal2vulkan_devtools::{engine_dir, fixtures_dir, llvm_assemble_text};

const SIDE: u32 = 8;
const FIRST: u32 = 4096;
const STEPS: usize = 40;
const CLEAR: [f32; 4] = [0.0, 0.125, 0.25, 1.0];
/// The rectangle's colours, a step each in turn, its alpha one half, and what they make over the
/// clear.
const COLORS: [[f32; 4]; 2] = [[0.5, 0.0, 0.0, 0.5], [0.0, 0.5, 0.25, 0.5]];
const FORMATS: [PixelFormat; 2] = [PixelFormat::BGRA8Unorm, PixelFormat::RGB10A2Unorm];
/// The fragment functions of the draws of a whole target: one of the fixture's, whose colour is a
/// buffer's, and those of [`TEXTURED`].
const WHOLE: [&str; 6] = [
    "psb_solid",
    "ls_unread",
    "ls_not_taken",
    "ls_one_texel",
    "ls_held",
    "ls_shaded",
];
/// How much more blue `ls_shaded` is at the target's right edge than at its left.
const RISE: f32 = 0.25;
/// The corners of such a draw, for the rectangle's vertex function, and its vertices: one triangle
/// that covers the target, and two whose shared edge is the other diagonal than the rectangle's.
const SHAPES: [(&str, [f32; 4], u32); 2] = [
    ("a covering triangle", [-1.0, -1.0, 3.0, 3.0], 3),
    ("the other diagonal", [-1.0, 1.0, 1.0, -1.0], 6),
];

/// Fragment functions that return a colour: the one at buffer 0, past a texture they have a slot
/// for and do not read (`ls_unread`) or read behind a branch no colour of this test takes
/// (`ls_not_taken`); texel (0, 0) of a texture (`ls_one_texel`), or of one through an argument
/// buffer of its resource ID at buffer 0 (`ls_held`); or the vertices', interpolated (`ls_shaded`).
/// Those are of `ls_shaded_vertex`, the rectangle's vertex function with a colour beside: the
/// clear's, its blue the more the farther right, by `RISE` over the target.
const TEXTURED: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%struct.T = type { ptr addrspace(1) }
%struct.R = type { %struct.T }

define <{ <4 x float>, <4 x float> }> @ls_shaded_vertex(i32 %id, ptr addrspace(2) %r) {
  %low = and i32 %id, -3
  %odd = icmp eq i32 %low, 1
  %fourth = icmp eq i32 %id, 4
  %right = or i1 %fourth, %odd
  %second = icmp eq i32 %id, 2
  %high = and i32 %id, -2
  %last = icmp eq i32 %high, 4
  %up = or i1 %second, %last
  %rect = load <4 x float>, ptr addrspace(2) %r, align 16
  %x0 = extractelement <4 x float> %rect, i64 0
  %y0 = extractelement <4 x float> %rect, i64 1
  %x1 = extractelement <4 x float> %rect, i64 2
  %y1 = extractelement <4 x float> %rect, i64 3
  %x = select i1 %right, float %x1, float %x0
  %y = select i1 %up, float %y1, float %y0
  %p0 = insertelement <4 x float> <float poison, float poison, float 0.000000e+00, float 1.000000e+00>, float %x, i64 0
  %p1 = insertelement <4 x float> %p0, float %y, i64 1
  %part = fmul float %x, 1.250000e-01
  %blue = fadd float %part, 3.750000e-01
  %c = insertelement <4 x float> <float 0.000000e+00, float 1.250000e-01, float poison, float 1.000000e+00>, float %blue, i64 2
  %o0 = insertvalue <{ <4 x float>, <4 x float> }> undef, <4 x float> %p1, 0
  %o1 = insertvalue <{ <4 x float>, <4 x float> }> %o0, <4 x float> %c, 1
  ret <{ <4 x float>, <4 x float> }> %o1
}

define <4 x float> @ls_shaded(<4 x float> %position, <4 x float> %color) {
  ret <4 x float> %color
}

define <4 x float> @ls_unread(ptr addrspace(2) %c, ptr addrspace(1) %t) {
  %color = load <4 x float>, ptr addrspace(2) %c, align 16
  ret <4 x float> %color
}

define <4 x float> @ls_not_taken(ptr addrspace(2) %c, ptr addrspace(1) %t) {
entry:
  %color = load <4 x float>, ptr addrspace(2) %c, align 16
  %alpha = extractelement <4 x float> %color, i64 3
  %reads = fcmp ogt float %alpha, 1.5
  br i1 %reads, label %read, label %done
read:
  %s = tail call ptr addrspace(2) @air.get_read_sampler()
  %r = tail call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) %s, <2 x i32> zeroinitializer, <2 x i32> zeroinitializer, i32 0, i32 1)
  %texel = extractvalue { <4 x float>, i8 } %r, 0
  br label %done
done:
  %value = phi <4 x float> [ %color, %entry ], [ %texel, %read ]
  ret <4 x float> %value
}

define <4 x float> @ls_one_texel(ptr addrspace(1) %t) {
  %s = tail call ptr addrspace(2) @air.get_read_sampler()
  %r = tail call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) %s, <2 x i32> zeroinitializer, <2 x i32> zeroinitializer, i32 0, i32 1)
  %texel = extractvalue { <4 x float>, i8 } %r, 0
  ret <4 x float> %texel
}

define <4 x float> @ls_held(ptr addrspace(2) %held) {
  %at = getelementptr inbounds %struct.R, ptr addrspace(2) %held, i64 0, i32 0, i32 0
  %t = load ptr addrspace(1), ptr addrspace(2) %at, align 8
  %s = tail call ptr addrspace(2) @air.get_read_sampler()
  %r = tail call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) %s, <2 x i32> zeroinitializer, <2 x i32> zeroinitializer, i32 0, i32 1)
  %texel = extractvalue { <4 x float>, i8 } %r, 0
  ret <4 x float> %texel
}

declare ptr addrspace(2) @air.get_read_sampler()
declare { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)

!air.vertex = !{!19}
!air.fragment = !{!0, !1, !2, !3, !26}
!air.version = !{!4}
!air.language_version = !{!5}
!0 = !{ptr @ls_unread, !6, !8}
!1 = !{ptr @ls_not_taken, !6, !9}
!2 = !{ptr @ls_one_texel, !6, !10}
!3 = !{ptr @ls_held, !6, !11}
!4 = !{i32 2, i32 8, i32 0}
!5 = !{!"Metal", i32 4, i32 0, i32 0}
!6 = !{!7}
!7 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!8 = !{!12, !13}
!9 = !{!12, !14}
!10 = !{!15}
!11 = !{!16}
!12 = !{i32 0, !"air.buffer", !"air.buffer_size", i32 16, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"c"}
!13 = !{i32 1, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"texture2d<float, read>", !"air.arg_name", !"t", !"air.arg_unused"}
!14 = !{i32 1, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"texture2d<float, read>", !"air.arg_name", !"t"}
!15 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"texture2d<float, read>", !"air.arg_name", !"t"}
!16 = !{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !17, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"R", !"air.arg_name", !"held"}
!17 = !{i32 0, i32 8, i32 0, !"texture2d<float, read>", !"t", !"air.indirect_argument", !18}
!18 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"texture2d<float, read>", !"air.arg_name", !"t"}
!19 = !{ptr @ls_shaded_vertex, !20, !23}
!20 = !{!21, !22}
!21 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!22 = !{!"air.vertex_output", !"generated(5colorDv4_f)", !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!23 = !{!24, !25}
!24 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"id"}
!25 = !{i32 1, !"air.buffer", !"air.buffer_size", i32 16, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"r"}
!26 = !{ptr @ls_shaded, !6, !27}
!27 = !{!28, !29}
!28 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"position", !"air.arg_unused"}
!29 = !{i32 1, !"air.fragment_input", !"generated(5colorDv4_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
"#;

pub(super) fn with_the_row() -> DeviceOptions {
    DeviceOptions {
        driver_bugs: &[DriverBug::UnblendedBetweenBlends],
        // The row once, on a driver that has it too.
        lifted_bugs: &[DriverBug::UnblendedBetweenBlends],
        ..DeviceOptions::default()
    }
}

/// What one device draws with into targets of one format.
pub(super) struct Kit<'a> {
    pub(super) name: &'a str,
    pub(super) format: PixelFormat,
    pub(super) device: &'a Device,
    pub(super) queue: CommandQueue,
    /// The rectangle, its colour sampled: blended, and stored as it is.
    blended: RenderPipelineState,
    pub(super) stored: RenderPipelineState,
    /// A draw of the whole target that stores the clear's colour, by each function of [`WHOLE`].
    whole: [RenderPipelineState; WHOLE.len()],
    /// A texture of one texel of the clear's colour, and an argument buffer that holds it.
    texel: Texture,
    held: Buffer,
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
        let textured = llvm_assemble_text(TEXTURED);
        let textured = Library::from_air(&textured).expect("the library");
        let kernels = library(&fixtures_dir().join("forms/failed_stencil_tests.ll"));
        let of = |library, fragment: &str, blended: bool| {
            let vertex = match fragment {
                "ls_shaded" => stage(&textured, "ls_shaded_vertex"),
                _ => stage(&fixture, "psb_rect"),
            };
            let mut d = RenderPipelineDescriptor::new(vertex);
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
        let texture = |at: u32, format, side, usage, mode| {
            let mut d = TextureDescriptor::new(TextureType::Type2D, format, side, side);
            d.usage = usage;
            d.storage_mode = mode;
            (device.new_texture(&d, Some(FIRST + at))).unwrap_or_else(|e| panic!("{name}: {e}"))
        };
        let sampled = |at, side, color: [f32; 4]| {
            let (format, usage) = (PixelFormat::RGBA32Float, TextureUsage::SHADER_READ);
            let made = texture(at, format, side, usage, StorageMode::Shared);
            put(&made, 0, 0, &floats(&color).repeat((side * side) as usize));
            made
        };
        let mut buffers = Buffers::new(device);
        let texel = sampled(6, 1, CLEAR);
        let held = buffers.of(device, &[0; 8]);
        place_id(&held, &texel);
        Kit {
            name,
            format,
            device,
            queue: device.new_command_queue(4).expect("a queue"),
            blended: of(&fixture, "psb_masked", true),
            stored: of(&fixture, "psb_masked", false),
            whole: WHOLE.map(|name| {
                let from = if name == WHOLE[0] {
                    &fixture
                } else {
                    &textured
                };
                of(from, name, false)
            }),
            texel,
            held,
            targets: std::array::from_fn(|at| {
                let usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
                texture(at as u32, format, SIDE, usage, StorageMode::Private)
            }),
            sources: std::array::from_fn(|k| {
                let [r, g, b, a] = COLORS[k];
                // `psb_masked` answers (b, r, g) of the first, and the second's alpha.
                [[g, b, r, 1.0], [0.0, 0.0, 0.0, a]].map(|texel| {
                    let at = 2 + 2 * k as u32 + u32::from(texel[3] != 1.0);
                    sampled(at, SIDE, texel)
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
    pub(super) fn rectangle(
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

    /// The whole target of the clear's colour, by function `by` of [`WHOLE`], unblended.
    fn covers(
        &self,
        encoder: &mut RenderCommandEncoder,
        by: usize,
        (_, corners, vertices): (&str, [f32; 4], u32),
    ) {
        self.done(encoder.set_render_pipeline_state(&self.whole[by]));
        self.done(encoder.set_vertex_bytes(&floats(&corners), 0));
        self.done(match WHOLE[by] {
            "ls_held" => (encoder)
                .use_resource(Resource::Texture(&self.texel), ResourceUsage::READ)
                .and_then(|()| encoder.set_fragment_buffer(Some(&self.held), 0, 0)),
            _ => encoder.set_fragment_bytes(&floats(&CLEAR), 0),
        });
        self.done(encoder.set_fragment_texture(Some(&self.texel), 0));
        self.done(encoder.draw_primitives(PrimitiveType::Triangle, 0, vertices, 1, 0));
    }

    /// A pass into target `at` that draws the rectangle through `state`.
    pub(super) fn pass(
        &self,
        command_buffer: &CommandBuffer,
        at: usize,
        load: LoadAction,
        color: usize,
    ) {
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

    /// The wrong texels of target `at`, whose rectangle is colour `color` over the clear, or over a
    /// draw whose blue rises by `rise` from edge to edge; of that alone, with no colour.
    fn wrong(&self, at: usize, color: Option<usize>, rise: f32) -> Vec<String> {
        dispatched_on(self.name, &self.queue, &self.texels, |encoder| {
            encoder.set_texture(Some(&self.targets[at]), 0)?;
            encoder.set_buffer(Some(&self.out), 0, 1)?;
            encoder.dispatch_threads([SIDE, SIDE, 1], [SIDE, SIDE, 1])
        });
        let got: Vec<f32> = (bytes_of(&self.out).as_chunks::<4>().0.iter())
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect();
        (got.chunks(4).enumerate())
            .filter_map(|(at, texel)| {
                let (x, y) = (at as u32 % SIDE, at as u32 / SIDE);
                let within = (1..SIDE - 1).contains(&x) && (1..SIDE - 1).contains(&y);
                let mut under = CLEAR;
                under[2] += rise * (x as f32 + 0.5) / SIDE as f32;
                let want = match color.filter(|_| within).map(|color| COLORS[color]) {
                    Some(source) => {
                        std::array::from_fn(|k| source[k] + under[k] * (1.0 - source[3]))
                    }
                    None => under,
                };
                let off = (texel.iter().zip(want)).any(|(g, w)| (g - w).abs() > 0.02);
                off.then(|| format!("({x}, {y}) {texel:.3?}, not {want:.3?}"))
            })
            .collect()
    }

    /// Every step of `encode`, of its colour, and the wrong texels of both targets
    /// ([`wrong`](Self::wrong)).
    fn steps(&self, what: &str, encode: impl Fn(&CommandBuffer, usize)) -> Vec<String> {
        self.steps_over(what, true, [0.0; 2], encode)
    }

    /// `drawn`: a rectangle lies over the draw of the whole target; `rises`: what the blue of that
    /// draw rises by in each target.
    fn steps_over(
        &self,
        what: &str,
        drawn: bool,
        rises: [f32; 2],
        encode: impl Fn(&CommandBuffer, usize),
    ) -> Vec<String> {
        let mut wrong = Vec::new();
        for step in 0..STEPS {
            let command_buffer = self.queue.command_buffer().expect("a command buffer");
            encode(&command_buffer, step % 2);
            ran(self.name, &command_buffer);
            for (at, rise) in rises.into_iter().enumerate() {
                let texels = self.wrong(at, drawn.then_some(step % 2), rise);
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

pub(super) fn each(options: fn() -> DeviceOptions, run: impl Fn(&Kit)) {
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
/// before a clear behind a blend alone, on every other before none. Where passes are dynamic
/// renderings a small target's clear is the pass's first draw in place of it, counted in
/// `Metrics::clears_drawn`, and a larger one's waits.
fn waits(kit: &Kit) {
    let core = kit.device.core();
    // Without unified image layouts each pass moves its target, by a barrier of its own.
    if !core.capabilities.unified_layouts {
        return;
    }
    let row = core.has_bug(DriverBug::UnblendedBetweenBlends);
    let drawn = row && core.capabilities.feedback_loop;
    let counted = |what: &str, (waits, draws): (bool, bool), encode: &dyn Fn(&CommandBuffer)| {
        let counts = || {
            let m = kit.device.counters().metrics();
            [m.pass_start_barriers, m.passes_apart, m.clears_drawn]
        };
        let before = counts();
        let command_buffer = kit.queue.command_buffer().expect("a command buffer");
        encode(&command_buffer);
        ran(kit.name, &command_buffer);
        let after = counts();
        let got: [u64; 3] = std::array::from_fn(|at| after[at] - before[at]);
        let want = [waits, !waits, draws].map(u64::from);
        let what = format!("{}: {what}", kit.name);
        assert_eq!(got, want, "{what}: barriers, passes apart, clears drawn");
    };
    let (clear, load) = (LoadAction::Clear, LoadAction::Load);
    counted("a clear behind a blend", (row && !drawn, drawn), &|cb| {
        kit.pass(cb, 0, clear, 0);
        kit.pass(cb, 1, clear, 0);
    });
    let mut d = TextureDescriptor::new(TextureType::Type2D, kit.format, 520, 520);
    d.usage = TextureUsage::RENDER_TARGET;
    d.storage_mode = StorageMode::Private;
    let large = (kit.device.new_texture(&d, Some(FIRST + 7))).expect("a large target");
    // Out of its undefined layout first.
    let first = kit.queue.command_buffer().expect("a command buffer");
    let pass = begun(&large, clear);
    (first.render_command_encoder(&pass).expect("a pass")).end_encoding();
    ran(kit.name, &first);
    counted("a large clear behind a blend", (row, false), &|cb| {
        kit.pass(cb, 0, clear, 0);
        (cb.render_command_encoder(&pass).expect("a pass")).end_encoding();
    });
    counted("a load behind a blend", (false, false), &|cb| {
        kit.pass(cb, 0, clear, 0);
        kit.pass(cb, 1, load, 0);
    });
    counted("a clear behind no blend", (false, false), &|cb| {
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
    each(without_the_loop, waits);
}

/// The draws of a pass of [`over_a_draw`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Form {
    /// The rectangle of the other colour, the whole target again, and the rectangle.
    Three,
    /// The same, each pass the first of a command buffer of its own.
    ThreeFirst,
    /// The first two alone.
    Pair,
    /// The three in the third pass of a command buffer, into the target of its first; the first and
    /// the second are each a clear and a rectangle.
    ThreeThird,
}

/// In one pass into each target, the draws of each form.
fn over_a_draw(kit: &Kit) {
    let mut lost = Vec::new();
    let forms = [Form::Three, Form::ThreeFirst, Form::Pair, Form::ThreeThird];
    let each = (forms.iter()).flat_map(|form| (0..WHOLE.len()).map(move |by| (*form, by)));
    for (form, by) in each {
        let name = WHOLE[by];
        for shape in SHAPES {
            let what = format!("{:?}, {form:?}, {name}, {} between", kit.format, shape.0);
            let rise = if name == "ls_shaded" { RISE } else { 0.0 };
            let beside = if form == Form::ThreeThird { 0.0 } else { rise };
            let rises = [rise, beside];
            let drawn = form != Form::Pair;
            let wrong = kit.steps_over(&what, drawn, rises, |command_buffer, color| {
                let draws = |command_buffer: &CommandBuffer, target| {
                    let pass = begun(target, LoadAction::Clear);
                    let encoder = command_buffer.render_command_encoder(&pass);
                    let mut encoder = encoder.expect("a pass");
                    kit.rectangle(&mut encoder, &kit.blended, 1 - color);
                    kit.covers(&mut encoder, by, shape);
                    if drawn {
                        kit.rectangle(&mut encoder, &kit.blended, color);
                    }
                    encoder.end_encoding();
                };
                let [first, second] = &kit.targets;
                match form {
                    Form::ThreeFirst => {
                        let alone = kit.queue.command_buffer().expect("a command buffer");
                        draws(&alone, first);
                        kit.done(alone.commit());
                        draws(command_buffer, second);
                    }
                    Form::ThreeThird => {
                        kit.pass(command_buffer, 0, LoadAction::Clear, 1 - color);
                        kit.pass(command_buffer, 1, LoadAction::Clear, color);
                        draws(command_buffer, first);
                    }
                    Form::Three | Form::Pair => {
                        draws(command_buffer, first);
                        draws(command_buffer, second);
                    }
                }
            });
            if let Some(first) = wrong.first() {
                lost.push(format!("{what}: {} of {}, {first}", wrong.len(), 2 * STEPS));
            }
        }
    }
    assert!(lost.is_empty(), "{}: {}", kit.name, lost.join("\n"));
}

#[test]
fn a_blended_draw_lies_over_an_unblended_draw_of_its_pass() {
    each(DeviceOptions::default, over_a_draw);
}

#[test]
fn with_the_row_a_blended_draw_lies_over_an_unblended_draw_of_its_pass() {
    each(with_the_row, over_a_draw);
    each(without_the_loop, over_a_draw);
}

/// The row on a device without the attachment feedback loop, whose passes are render pass objects.
pub(super) fn without_the_loop() -> DeviceOptions {
    DeviceOptions {
        without: &[ash::ext::attachment_feedback_loop_layout::NAME],
        ..with_the_row()
    }
}
