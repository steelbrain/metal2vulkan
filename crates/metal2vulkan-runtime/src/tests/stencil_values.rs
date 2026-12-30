//! The `[[stencil]]` output of a fragment function that writes a colour or memory too, on a device
//! without `VK_EXT_shader_stencil_export` (`crate::stencil_values`): it writes its output to a
//! colour of the runtime's, whose values the runtime's own draws store behind it, counted in
//! `Metrics::stencil_bit_draws`. `tests::stencil_export` holds the functions that write the stencil
//! or the depth alone.
//!
//! Without a device: what the one run of a draw keeps under a depth-stencil state, or that it
//! cannot (`Once`).
//!
//! Under a device cfg, on every device of the cfg's kind, where it lists the extension once more
//! through the view without it, and once through the view without the attachment feedback loop
//! either, whose passes begin with render pass objects (`crate::render_pass`), so lavapipe takes
//! every form (`each_form`):
//!
//! - two triangles of one draw over one half of an 8 x 8 target, beside a colour that blends and a
//!   word each fragment adds one to (`overlap_beside`): the stencil the last fragment's, the colour
//!   the sum of its fragments', the word their count, in two draws that share a store, and a third
//!   under a write mask of its own;
//! - three triangles of one draw or of three over each other, front-facing, back-facing and
//!   front-facing, under states whose faces do other things (`FACED`): the stencil, and the samples
//!   a visibility result counts, those of a model that takes the fragments in the draw's order;
//!   the states that leave a sample more than one value are refused without the extension
//!   (`DrawKind::StencilOutput`);
//! - a pass over both slices of an array, of one sample and of four, each sample's output its own
//!   beside a word it counts itself in (`placed_stencil`): each slice's samples store theirs, which
//!   visibility results of draws under `Equal` count behind it in the pass, by 18 draws of stores.
//!
//! `colored_vertex` (the runtime's examples) draws the geometry; the fragment functions are owned
//! AIR text ([`BESIDE`]).

use crate::depth_stencil::Tests;
use crate::stencil_values::Once;
use crate::tests::stencil_export::replacing;
use ash::vk;
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{CompareFunction, StencilOperation};

/// A face that writes the bits it replaces, one that writes 0 there, and one that writes nothing,
/// in the front's half of `PushField::StencilFaces`.
const REPLACES: u32 = 0x1ff;
const ZEROES: u32 = 0x100;
const NOTHING: u32 = 0;

/// Of a draw under `d`, the bits its store replaces and each face's half word; `None` where one
/// value a sample does not give Metal's stencil.
fn kept(d: &DepthStencilDescriptor) -> Option<(u8, [u32; 2])> {
    let tests = Tests::of(d);
    let once = Once::of(&tests)?;
    let ops = (once.tests.faces.iter()).flat_map(|f| [f.fail, f.pass, f.depth_fail]);
    assert!(ops.into_iter().all(|op| op != vk::StencilOp::REPLACE));
    assert!(once.tests.depth() == tests.depth());
    Some((once.bits, [once.faces & 0xffff, once.faces >> 16]))
}

/// One value a sample says what a draw's fragments leave where both faces replace the same bits as
/// a fragment passes, or one does, and the other zeroes them or keeps them all.
#[test]
fn a_draw_that_leaves_one_value_a_sample_runs_once() {
    let once = |bits, front, back| Some((bits, [front, back]));
    let default = DepthStencilDescriptor::default();
    assert_eq!(kept(&default), once(0, NOTHING, NOTHING));
    let mut d = replacing(default);
    assert_eq!(kept(&d), once(0xff, REPLACES, REPLACES));
    // The low 8 bits of a write mask are the stencil's.
    d.front_face_stencil.write_mask = 0x1a5;
    d.back_face_stencil.write_mask = 0xa5;
    assert_eq!(kept(&d), once(0xa5, REPLACES, REPLACES));
    d.back_face_stencil.write_mask = 0x100;
    assert_eq!(kept(&d), once(0xa5, REPLACES, NOTHING));
    d.front_face_stencil.write_mask = 0;
    assert_eq!(kept(&d), once(0, NOTHING, NOTHING));

    // One face replaces, the other is Metal's default, or zeroes.
    let mut d = default;
    d.back_face_stencil.depth_stencil_pass_operation = StencilOperation::Replace;
    assert_eq!(kept(&d), once(0xff, NOTHING, REPLACES));
    d.front_face_stencil.depth_stencil_pass_operation = StencilOperation::Zero;
    assert_eq!(kept(&d), once(0xff, ZEROES, REPLACES));
    d.back_face_stencil.write_mask = 0x0f;
    assert_eq!(kept(&d), once(0x0f, ZEROES, REPLACES));
    d.back_face_stencil.depth_stencil_pass_operation = StencilOperation::Zero;
    assert_eq!(kept(&d), once(0, NOTHING, NOTHING));

    // Operations no fragment reaches.
    let mut every = replacing(default);
    every.depth_write_enabled = true;
    for face in [&mut every.front_face_stencil, &mut every.back_face_stencil] {
        face.stencil_failure_operation = StencilOperation::Replace;
        face.depth_failure_operation = StencilOperation::Replace;
    }
    assert_eq!(kept(&every), once(0xff, REPLACES, REPLACES));
    let mut never = replacing(default);
    for face in [&mut never.front_face_stencil, &mut never.back_face_stencil] {
        face.stencil_compare_function = CompareFunction::Never;
    }
    assert_eq!(kept(&never), once(0, NOTHING, NOTHING));
    // Changes of the stencil by a draw that replaces nothing are the draw's own.
    let mut d = default;
    d.depth_compare_function = CompareFunction::Less;
    d.front_face_stencil.depth_stencil_pass_operation = StencilOperation::Invert;
    d.back_face_stencil.depth_failure_operation = StencilOperation::IncrementWrap;
    assert_eq!(kept(&d), once(0, NOTHING, NOTHING));
}

/// Any other state has no one value a sample, and neither has a compare the output decides.
#[test]
fn a_draw_that_leaves_several_values_a_sample_is_refused() {
    type Change = fn(&mut DepthStencilDescriptor);
    let changes: [(&str, Change); 7] = [
        ("the faces replace other bits", |d| {
            d.front_face_stencil.write_mask = 0x0f;
        }),
        ("a face zeroes some of the bits the other replaces", |d| {
            d.front_face_stencil.depth_stencil_pass_operation = StencilOperation::Zero;
            d.front_face_stencil.write_mask = 0x0f;
        }),
        ("a face inverts", |d| {
            d.front_face_stencil.depth_stencil_pass_operation = StencilOperation::Invert;
        }),
        ("a fragment behind the depth increments", |d| {
            d.depth_compare_function = CompareFunction::Less;
            d.front_face_stencil.depth_failure_operation = StencilOperation::IncrementClamp;
        }),
        ("a fragment behind the depth replaces", |d| {
            d.depth_compare_function = CompareFunction::Less;
            d.back_face_stencil.depth_failure_operation = StencilOperation::Replace;
        }),
        ("a fragment the stencil test fails replaces", |d| {
            d.front_face_stencil.stencil_compare_function = CompareFunction::Never;
            d.front_face_stencil.stencil_failure_operation = StencilOperation::Replace;
        }),
        ("the output decides the test", |d| {
            d.back_face_stencil.stencil_compare_function = CompareFunction::Equal;
        }),
    ];
    for (what, change) in changes {
        let mut d = replacing(DepthStencilDescriptor::default());
        change(&mut d);
        assert_eq!(kept(&d), None, "{what}");
    }
}

/// Two fragment functions of our own that add one to the word of buffer 0: `placed_stencil` returns
/// as its `[[stencil]]` four times its `[[render_target_array_index]]` and its `[[sample_id]]`,
/// times 16, and 9; `overlap_beside` its flat colour input's red channel, converted to `uint`, and
/// the input as its `[[color(0)]]`.
#[cfg(any(m2v_gpu, m2v_cpu_icd))]
const BESIDE: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define <{ i32 }> @placed_stencil(<4 x float> %position, i32 %layer, i32 %sample, ptr addrspace(1) %count) {
  %before = tail call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %count, i32 1, i32 0, i32 2, i1 true)
  %four = shl i32 %layer, 2
  %place = add i32 %four, %sample
  %high = shl i32 %place, 4
  %stencil = add i32 %high, 9
  %out = insertvalue <{ i32 }> undef, i32 %stencil, 0
  ret <{ i32 }> %out
}

define <{ <4 x float>, i32 }> @overlap_beside(<4 x float> %position, <4 x float> %color, ptr addrspace(1) %count) {
  %red = extractelement <4 x float> %color, i64 0
  %stencil = tail call i32 @air.convert.u.i32.f.f32(float %red)
  %before = tail call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %count, i32 1, i32 0, i32 2, i1 true)
  %o0 = insertvalue <{ <4 x float>, i32 }> undef, <4 x float> %color, 0
  %out = insertvalue <{ <4 x float>, i32 }> %o0, i32 %stencil, 1
  ret <{ <4 x float>, i32 }> %out
}

declare i32 @air.convert.u.i32.f.f32(float)
declare i32 @air.atomic.global.add.u.i32(ptr addrspace(1), i32, i32, i32, i1)

!air.fragment = !{!13, !22}
!air.version = !{!20}
!air.language_version = !{!21}

!1 = !{!2}
!2 = !{!"air.stencil", !"air.arg_type_name", !"uint", !"air.arg_name", !"stencil"}
!3 = !{!4, !5}
!4 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"position", !"air.arg_unused"}
!5 = !{i32 1, !"air.fragment_input", !"generated(5colorDv4_f)", !"air.flat", !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!13 = !{ptr @overlap_beside, !14, !16}
!14 = !{!15, !2}
!15 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!16 = !{!4, !5, !17}
!17 = !{i32 2, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"atomic_uint", !"air.arg_name", !"count"}
!20 = !{i32 2, i32 8, i32 0}
!21 = !{!"Metal", i32 4, i32 0, i32 0}
!22 = !{ptr @placed_stencil, !1, !23}
!23 = !{!4, !24, !25, !26}
!26 = !{i32 3, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"atomic_uint", !"air.arg_name", !"count"}
!24 = !{i32 1, !"air.render_target_array_index", !"air.arg_type_name", !"uint", !"air.arg_name", !"layer"}
!25 = !{i32 2, !"air.sample_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"sample"}
"#;

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use super::{replacing, BESIDE};
    use crate::tests::command::on_device::{
        each_device_and_without, each_device_with, ran, Without,
    };
    use crate::tests::draw::on_device::{bytes_of, examples, library, stage, Buffers, SIDE};
    use crate::tests::stencil_export::on_device::{
        attachment, bit_draws, descriptor, exact, exports, floats_of, pass, read_back, vertices,
        BlitPlanes, CLEARED, CLEARED_DEPTH, FIRST, REFERENCE, SECOND, TEXELS,
    };
    use crate::{
        BufferLayout, ColorAttachmentDescriptor, CompareFunction, DepthStencilDescriptor, Device,
        DeviceOptions, DrawKind, Error, Gap, Library, LoadAction, PixelFormat, PrimitiveType,
        RenderPipelineDescriptor, StencilOperation, StorageMode, StoreAction, TextureDescriptor,
        TexturePlace, TextureType, TextureUsage, VisibilityResultMode, Winding,
    };
    use ash::vk;
    use metal2vulkan::metal::{BlendFactor, PrimitiveTopologyClass};
    use metal2vulkan_devtools::{engine_dir, llvm_assemble_text};

    /// The library of [`BESIDE`].
    fn ours() -> Library {
        Library::from_air(&llvm_assemble_text(BESIDE)).expect("the library")
    }

    /// [`each_device_and_without`] the extension, then each device through the view without it and
    /// without the attachment feedback loop.
    fn each_form(mut body: impl FnMut(&str, &crate::Instance, Device)) {
        each_device_and_without(Without::StencilExport, &mut body);
        let neither = || DeviceOptions {
            without: &[
                ash::ext::shader_stencil_export::NAME,
                ash::ext::attachment_feedback_loop_layout::NAME,
            ],
            ..DeviceOptions::default()
        };
        each_device_with(neither, |name, instance, device| {
            assert!(!device.core().capabilities.feedback_loop, "{name}");
            body(
                &format!("{name}, without stencil export and the feedback loop"),
                instance,
                device,
            );
        });
    }

    /// `overlap_beside` over the whole target and its top half, in one draw of two triangles, then
    /// again in a draw of the same state, which shares the store, and last in one under a write
    /// mask of the low 4 bits, which has its own, behind the pass's rendering: the stencil of each
    /// pixel its last fragment's output, under the last draw's mask, the colour every fragment's
    /// added, and the word how many fragments ran.
    #[test]
    fn every_device_draws_once_a_function_that_writes_its_stencil_beside_a_colour() {
        let (examples, ours) = (examples(), ours());
        let mut d = descriptor(&examples, (&ours, "overlap_beside"), PixelFormat::Stencil8);
        let mut color = ColorAttachmentDescriptor::new(PixelFormat::RGBA32Float);
        color.blending_enabled = true;
        color.destination_rgb_blend_factor = BlendFactor::One;
        color.destination_alpha_blend_factor = BlendFactor::One;
        d.color_attachments[0] = Some(color);
        each_form(|name, _, device| {
            let export = exports(name, &device);
            let state = (device.new_render_pipeline_state(&d, crate::tests::no_constexpr_samplers))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let whole = replacing(DepthStencilDescriptor::default());
            let mut low = whole;
            low.front_face_stencil.write_mask = 0xf;
            low.back_face_stencil.write_mask = 0xf;
            let [whole, low] = [whole, low].map(|d| device.new_depth_stencil_state(&d));
            let mut buffers = Buffers::new(&device);
            let positions = [
                -1.0, -1.0, 3.0, -1.0, -1.0, 3.0, -1.0, 0.0, 3.0, 0.0, -1.0, 4.0,
            ];
            let reds = [FIRST, FIRST, FIRST, SECOND, SECOND, SECOND].map(|s| s as f32);
            let [positions, colors] = vertices(&device, &mut buffers, &positions, &reds);
            let ran_count = buffers.of(&device, &[0; 4]);
            let stencil = attachment(&device, PixelFormat::Stencil8, 1, None);
            let target = crate::tests::draw::on_device::target(
                &device,
                PixelFormat::RGBA32Float,
                TextureUsage::RENDER_TARGET,
            );
            let mut d = pass(&stencil);
            let c = &mut d.color_attachments[0];
            c.texture = Some(target.clone());
            c.load_action = LoadAction::Clear;
            c.store_action = StoreAction::Store;
            let metrics = || device.counters().metrics();
            let before = metrics();
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut encoder = (command_buffer.render_command_encoder(&d))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            ok(encoder.set_render_pipeline_state(&state));
            ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
            ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
            ok(encoder.set_fragment_buffer(Some(&ran_count), 0, 0));
            encoder.set_stencil_reference_value(REFERENCE);
            ok(encoder.set_depth_stencil_state(Some(&whole)));
            for vertices in [6, 6] {
                ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, vertices, 1, 0));
            }
            ok(encoder.set_depth_stencil_state(Some(&low)));
            ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            let [stencil_out, depth_out] =
                [1, 4].map(|n| buffers.of(&device, &vec![0xee; n * TEXELS]));
            let color_out = buffers.of(&device, &[0xee; 16 * TEXELS]);
            let mut blit = command_buffer
                .blit_command_encoder()
                .expect("a blit encoder");
            let place = TexturePlace {
                slice: 0,
                level: 0,
                origin: [0; 3],
            };
            let layout = BufferLayout {
                offset: 0,
                bytes_per_row: 16 * u64::from(SIDE),
                bytes_per_image: 16 * u64::from(SIDE * SIDE),
            };
            let whole = [SIDE, SIDE, 1];
            ok(blit.copy_from_texture_to_buffer(&target, place, whole, &color_out, layout));
            blit.end_encoding();
            let planes = BlitPlanes::Stencil;
            read_back(
                name,
                &command_buffer,
                &stencil,
                planes,
                [&depth_out, &stencil_out],
            );
            let after = metrics();
            let top = |i: u32| i / SIDE < SIDE / 2;
            // The third draw's low bits over the pair's.
            let want: Vec<u8> = (0..SIDE * SIDE)
                .map(|i| match top(i) {
                    true => (SECOND & 0xf0 | FIRST & 0xf) as u8,
                    false => FIRST as u8,
                })
                .collect();
            exact(name, "the stencil", &bytes_of(&stencil_out), &want);
            let sums: Vec<f32> = (0..SIDE * SIDE)
                .flat_map(|i| {
                    let sum = 3 * FIRST + if top(i) { 2 * SECOND } else { 0 };
                    // The clear's alpha is 1, and the function adds none.
                    [sum as f32, 0.0, 0.0, 1.0]
                })
                .collect();
            exact(name, "the colour", &floats_of(&bytes_of(&color_out)), &sums);
            let count = u32::from_le_bytes(bytes_of(&ran_count).try_into().expect("a word"));
            // Three draws over the whole target, two of them over its top half once more. The
            // triangles meet no edge inside the target, so no helper runs, and one adds nothing.
            assert_eq!(count, 4 * SIDE * SIDE, "{name}: the fragments run");
            let stores = after.stencil_bit_draws - before.stencil_bit_draws;
            assert_eq!(stores, if export { 0 } else { 9 + 5 }, "{name}: bit draws");
            // Between the pair and the third draw alone: the last store goes behind the pass's end.
            let ended = after.rendering_interrupts - before.rendering_interrupts;
            assert_eq!(ended, u64::from(!export), "{name}: renderings ended early");
            println!(
                "{name}: the stencil, the colour and the count exact; {stores} draws of stores, \
                 {ended} renderings ended early"
            );
        });
    }

    /// A state of the test below: its name, what it changes of Metal's default one, whether its
    /// triangles are a draw each, and the draws of stores without the extension.
    type Faced = (&'static str, fn(&mut DepthStencilDescriptor), bool, u64);

    /// States whose faces do other things to the stencil: first those that leave one value a sample
    /// ([`ONE_VALUE`] of them), then those a device without the extension refuses.
    const FACED: [Faced; 9] = {
        use StencilOperation::{Invert, Keep, Replace, Zero};
        fn passes(d: &mut DepthStencilDescriptor, ops: [StencilOperation; 2], masks: [u32; 2]) {
            d.front_face_stencil.depth_stencil_pass_operation = ops[0];
            d.back_face_stencil.depth_stencil_pass_operation = ops[1];
            d.front_face_stencil.write_mask = masks[0];
            d.back_face_stencil.write_mask = masks[1];
        }
        [
            (
                "the front alone",
                |d| passes(d, [Replace, Keep], [0xff; 2]),
                false,
                9,
            ),
            (
                "the back alone, in a draw a triangle",
                |d| passes(d, [Keep, Replace], [0xff, 0x35]),
                true,
                5,
            ),
            (
                "the front, and the back zeroes",
                |d| passes(d, [Replace, Zero], [0xff; 2]),
                false,
                9,
            ),
            (
                "the front's low bits, and the back zeroes all",
                |d| passes(d, [Replace, Zero], [0x0f, 0xff]),
                false,
                5,
            ),
            (
                "each face other bits",
                |d| passes(d, [Replace; 2], [0x0f, 0xf0]),
                false,
                0,
            ),
            (
                "the front, and the back zeroes some of its bits",
                |d| passes(d, [Replace, Zero], [0xff, 0x0f]),
                false,
                0,
            ),
            (
                "the back, and the front inverts",
                |d| passes(d, [Invert, Replace], [0xff, 0x55]),
                true,
                0,
            ),
            (
                "as one passes the depth test and as one fails it",
                |d| {
                    passes(d, [Replace; 2], [0xff; 2]);
                    d.depth_compare_function = CompareFunction::Less;
                    d.depth_write_enabled = true;
                    d.front_face_stencil.depth_failure_operation = Replace;
                    d.back_face_stencil.depth_failure_operation = Invert;
                },
                true,
                0,
            ),
            (
                "the front as the stencil test fails",
                |d| {
                    passes(d, [Invert, Replace], [0xff, 0xf0]);
                    d.front_face_stencil.stencil_compare_function = CompareFunction::Never;
                    d.front_face_stencil.stencil_failure_operation = Replace;
                },
                true,
                0,
            ),
        ]
    };

    /// How many of [`FACED`] leave one value a sample.
    const ONE_VALUE: usize = 4;

    /// The triangles of [`FACED`]'s draws, with the output of each: over the whole target, its top
    /// half and its left half, every edge between pixels, the second turned the other way. In clip
    /// space, y up, the first and the last go round counterclockwise.
    const TURNED: [([f32; 6], u32, bool); 3] = [
        ([-1.0, -1.0, 3.0, -1.0, -1.0, 3.0], FIRST, true),
        ([-1.0, 0.0, -1.0, 4.0, 3.0, 0.0], SECOND, false),
        ([0.0, -5.0, 0.0, 5.0, -9.0, 0.0], 0x193, true),
    ];

    /// What Metal's stencil test leaves at pixel `i` of the fragments of [`TURNED`] at depth 0, in
    /// their order, under `d`, and how many of them pass.
    fn modelled(d: &DepthStencilDescriptor, i: u32) -> (u8, u64) {
        let (x, y) = (i % SIDE, i / SIDE);
        let covers = [true, y < SIDE / 2, x < SIDE / 2];
        let (mut stencil, mut depth, mut passed) = (CLEARED, CLEARED_DEPTH, 0);
        for ((_, output, front), _) in (TURNED.iter().zip(covers)).filter(|&(_, covers)| covers) {
            let face = match front {
                true => &d.front_face_stencil,
                false => &d.back_face_stencil,
            };
            let near = d.depth_compare_function == CompareFunction::Always || 0.0 < depth;
            let op = match (face.stencil_compare_function, near) {
                (CompareFunction::Never, _) => face.stencil_failure_operation,
                (_, false) => face.depth_failure_operation,
                (_, true) => {
                    passed += 1;
                    if d.depth_write_enabled {
                        depth = 0.0;
                    }
                    face.depth_stencil_pass_operation
                }
            };
            let changed = match op {
                StencilOperation::Replace => *output,
                StencilOperation::Zero => 0,
                StencilOperation::Invert => !stencil,
                _ => stencil,
            };
            stencil = stencil & !face.write_mask | changed & face.write_mask;
        }
        (stencil as u8, passed)
    }

    /// The states of [`FACED`] over [`TURNED`] through `overlap_beside`: the stencil of each pixel
    /// and the count of the samples that pass are the model's. Without the extension the draws of
    /// those past the first [`ONE_VALUE`] are refused.
    #[test]
    fn every_device_stores_what_each_face_replaces() {
        let (examples, ours) = (examples(), ours());
        let format = PixelFormat::Depth32FloatStencil8;
        let mut beside = descriptor(&examples, (&ours, "overlap_beside"), format);
        beside.color_attachments[0] =
            Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Float));
        each_form(|name, _, device| {
            let export = exports(name, &device);
            // ANV counts a sample that passes once for each colour the fragment function writes
            // (`PrecisionNote::DeviceOcclusionCount`), and the function writes two where its stencil
            // goes to one: twice Metal's count, on a device whose exporter only this test leaves out.
            let times = match crate::tests::budget::driver(&device) {
                vk::DriverId::INTEL_OPEN_SOURCE_MESA if !export => 2,
                _ => 1,
            };
            let beside = device
                .new_render_pipeline_state(&beside, crate::tests::no_constexpr_samplers)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(&device);
            let positions: Vec<f32> = TURNED.iter().flat_map(|(at, ..)| *at).collect();
            let reds: Vec<f32> = (TURNED.iter())
                .flat_map(|&(_, output, _)| [output as f32; 3])
                .collect();
            let [positions, colors] = vertices(&device, &mut buffers, &positions, &reds);
            let words = buffers.of(&device, &[0; 4]);
            let queue = device.new_command_queue(4).expect("a queue");
            for (at, (state, change, apart, stores)) in FACED.into_iter().enumerate() {
                let mut d = DepthStencilDescriptor::default();
                change(&mut d);
                let tests = device.new_depth_stencil_state(&d);
                let what = format!("{name}: {state}");
                let ok = |r: Result<(), Error>| r.unwrap_or_else(|e| panic!("{what}: {e}"));
                let stencil = attachment(&device, format, 1, None);
                let visibility = buffers.of(&device, &[0xaa; 8]);
                let mut into = pass(&stencil);
                into.visibility_result_buffer = Some(visibility.clone());
                let c = &mut into.color_attachments[0];
                c.texture = Some(crate::tests::draw::on_device::target(
                    &device,
                    PixelFormat::RGBA32Float,
                    TextureUsage::RENDER_TARGET,
                ));
                c.load_action = LoadAction::Clear;
                c.store_action = StoreAction::Store;
                let before = bit_draws(&device);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&into))
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                ok(encoder.set_render_pipeline_state(&beside));
                ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                ok(encoder.set_fragment_buffer(Some(&words), 0, 0));
                encoder.set_stencil_reference_value(REFERENCE);
                encoder.set_front_facing_winding(Winding::CounterClockwise);
                ok(encoder.set_depth_stencil_state(Some(&tests)));
                ok(encoder.set_visibility_result_mode(VisibilityResultMode::Counting, 0));
                let draws: &[(u32, u32)] = match apart {
                    true => &[(0, 3), (3, 3), (6, 3)],
                    false => &[(0, 9)],
                };
                let refuses = !export && at >= ONE_VALUE;
                for &(first, count) in draws {
                    let drawn =
                        encoder.draw_primitives(PrimitiveType::Triangle, first, count, 1, 0);
                    match (refuses, drawn) {
                        (false, drawn) => ok(drawn),
                        (
                            true,
                            Err(Error::Unsupported(Gap::Draw {
                                kind: DrawKind::StencilOutput,
                            })),
                        ) => {}
                        (true, drawn) => panic!("{what}: not refused: {drawn:?}"),
                    }
                }
                encoder.end_encoding();
                let depth_out = buffers.of(&device, &[0xee; 4 * TEXELS]);
                let stencil_out = buffers.of(&device, &[0xee; TEXELS]);
                read_back(
                    &what,
                    &command_buffer,
                    &stencil,
                    BlitPlanes::Both,
                    [&depth_out, &stencil_out],
                );
                if refuses {
                    continue;
                }
                let model: Vec<_> = (0..SIDE * SIDE).map(|i| modelled(&d, i)).collect();
                let want: Vec<u8> = model.iter().map(|&(stencil, _)| stencil).collect();
                exact(&what, "the stencil", &bytes_of(&stencil_out), &want);
                let passed: u64 = model.iter().map(|&(_, passed)| passed).sum();
                let word: [u8; 8] = bytes_of(&visibility).try_into().expect("8 bytes");
                assert_eq!(
                    u64::from_le_bytes(word),
                    times * passed,
                    "{what}: the samples counted"
                );
                let drawn = bit_draws(&device) - before;
                assert_eq!(drawn, if export { 0 } else { stores }, "{what}: bit draws");
            }
            println!("{name}: {} states a face its own, exact", FACED.len());
        });
    }

    /// `placed_stencil` in a pass over both slices of an array, an instance a slice: each sample of
    /// each slice stores its own output, and the function, which writes no colour, counts its runs in
    /// a buffer: one a sample. Behind that draw, in the same pass, a draw a slice and
    /// output, under `Equal` at the output, counts the samples of the slice that hold it: one a
    /// pixel of the output's own slice.
    #[test]
    fn every_device_stores_each_slices_samples_own_outputs() {
        const SLICES: u32 = 2;
        let (layered, ours) = (library(&engine_dir().join("rt6_layered.ll")), ours());
        let mut equal = DepthStencilDescriptor::default();
        for face in [&mut equal.front_face_stencil, &mut equal.back_face_stencil] {
            face.stencil_compare_function = CompareFunction::Equal;
        }
        each_form(|name, _, device| {
            let export = exports(name, &device);
            let replace =
                device.new_depth_stencil_state(&replacing(DepthStencilDescriptor::default()));
            let equal = device.new_depth_stencil_state(&equal);
            for samples in [1, 4] {
                let what = format!("{name}: {samples} samples");
                let state = |fragment| {
                    let mut d =
                        RenderPipelineDescriptor::new(stage(&layered, "rt6_layered_vertex"));
                    d.fragment = fragment;
                    d.stencil_format = Some(PixelFormat::Stencil8);
                    d.raster_sample_count = samples;
                    d.input_primitive_topology = PrimitiveTopologyClass::Triangle;
                    (device.new_render_pipeline_state(&d, crate::tests::no_constexpr_samplers))
                        .unwrap_or_else(|error| panic!("{what}: {error}"))
                };
                let (writes, counts) = (state(Some(stage(&ours, "placed_stencil"))), state(None));
                let kind = match samples {
                    1 => TextureType::Type2DArray,
                    _ => TextureType::Type2DMultisampleArray,
                };
                let mut d = TextureDescriptor::new(kind, PixelFormat::Stencil8, SIDE, SIDE);
                d.array_length = SLICES;
                d.sample_count = samples;
                d.usage = TextureUsage::RENDER_TARGET;
                d.storage_mode = StorageMode::Private;
                let target = (device.new_texture_for_views(&d))
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                // Each slice's outputs, then the clear's stencil, which no sample keeps.
                let mut held: Vec<(u32, u32, u64)> = Vec::new();
                for slice in 0..SLICES {
                    let own = (0..SLICES).flat_map(|of| (0..samples).map(move |s| (of, s)));
                    held.extend(own.map(|(of, sample)| {
                        let texels = u64::from(of == slice) * TEXELS as u64;
                        (slice, (of * 4 + sample) * 16 + 9, texels)
                    }));
                    held.push((slice, CLEARED, 0));
                }
                let mut buffers = Buffers::new(&device);
                let runs = buffers.of(&device, &[0; 4]);
                let visibility = buffers.of(&device, &vec![0xaa; 8 * held.len()]);
                let mut d = pass(&target);
                d.render_target_array_length = SLICES;
                d.visibility_result_buffer = Some(visibility.clone());
                let before = bit_draws(&device);
                let queue = device.new_command_queue(4).expect("a queue");
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let ok = |result: Result<(), Error>| {
                    result.unwrap_or_else(|error| panic!("{what}: {error}"));
                };
                let mut encoder = (command_buffer.render_command_encoder(&d))
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                let slices: Vec<u8> = (0..SLICES).flat_map(u32::to_le_bytes).collect();
                ok(encoder.set_vertex_bytes(&slices, 0));
                ok(encoder.set_fragment_buffer(Some(&runs), 0, 0));
                ok(encoder.set_render_pipeline_state(&writes));
                ok(encoder.set_depth_stencil_state(Some(&replace)));
                ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, SLICES, 0));
                ok(encoder.set_render_pipeline_state(&counts));
                ok(encoder.set_depth_stencil_state(Some(&equal)));
                for (at, &(slice, reference, _)) in held.iter().enumerate() {
                    let mode = VisibilityResultMode::Counting;
                    ok(encoder.set_visibility_result_mode(mode, 8 * at as u64));
                    encoder.set_stencil_reference_value(reference);
                    ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, slice));
                }
                encoder.end_encoding();
                ran(&what, &command_buffer);
                let count = u32::from_le_bytes(bytes_of(&runs).try_into().expect("a word"));
                assert_eq!(count, SLICES * samples * SIDE * SIDE, "{what}: the runs");
                let bytes = bytes_of(&visibility);
                let words = bytes.as_chunks::<8>().0.iter().copied();
                let got: Vec<u64> = words.map(u64::from_le_bytes).collect();
                let want: Vec<u64> = held.iter().map(|&(.., texels)| texels).collect();
                assert_eq!(got, want, "{what}: the samples that hold each of {held:x?}");
                let stores = bit_draws(&device) - before;
                let expected = if export { 0 } else { 9 * u64::from(SLICES) };
                assert_eq!(stores, expected, "{what}: bit draws");
                println!(
                    "{what}: each of {SLICES} slices' samples its own output; {stores} bit draws"
                );
            }
        });
    }
}
