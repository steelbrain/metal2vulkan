//! A pass's clear made by its own first draw (`crate::drawn_clears`), under a device cfg, on every
//! device of the cfg's kind with the row `DriverBug::UnblendedBetweenBlends` applied to it, whose
//! pass begins behind a blended draw no barrier has ordered; counted in `Metrics::clears_drawn`.
//!
//! The draw's pipeline is made with the `VkPipeline` of a render pipeline state that blends into
//! that colour ([`blends_into`]).
//!
//! - It stores what the load's clear stores, to the byte, into each colour format a state blends
//!   into: codes halfway between two, values past a format's range, NaN, a `float` no `half` holds.
//! - It leaves every other attachment as it was: colours that load, one its load clears, the depth
//!   and the stencil.
//! - The pass's own draws find their viewport and scissor, set before the clear is recorded, and
//!   the clear counts in no visibility result.
//! - A draw reads the cleared colour through `[[color(0)]]`.
//! - It covers the area the load's clear covers, of a pass smaller than the target too.
//! - A target larger than the driver's bound, one of several samples and one of two layers keep the
//!   load's clear.
//! - No encoder makes a pipeline for it: a pass whose colour no state blends into keeps the load's
//!   clear, behind the row's barrier, and draws its own once such a state is made.
//! - A device makes 64 pipelines for it and no more; a pass past them keeps the load's clear.

use super::lost_clears::{each, with_the_row, without_the_loop, Kit};
use crate::drawn_clears;
use crate::floor::DriverBug;
use crate::own::{ClearKey, CLEAR_DRAWS};
use crate::tests::command::on_device::{each_device_with, ran, within};
use crate::tests::draw::on_device::{
    bytes_of, first_words, fixture, floats, put, stage, state, texels_of, Buffers,
};
use crate::tests::skips::{other_form, skipped};
use crate::times::host_time;
use crate::{
    ClearColor, ColorAttachmentDescriptor, CommandBuffer, DeviceOptions, Error, Gauges, IndexClass,
    Library, LoadAction, PixelFormat, PrimitiveType, RenderPassDescriptor,
    RenderPipelineDescriptor, ScissorRect, StorageMode, StoreAction, Texture, TextureDescriptor,
    TextureType, TextureUsage, Viewport, VisibilityResultMode,
};
use ash::vk;
use metal2vulkan::metal::BlendFactor;
use metal2vulkan_devtools::llvm_assemble_text;

/// The indices of the textures a test makes beside the kit's.
const OWN: u32 = 8192;
const SIDE: u32 = 8;
const AREA: usize = (SIDE * SIDE) as usize;

/// The colour formats Metal blends into, each with a texel's bytes.
const BLENDED: [(PixelFormat, usize); 36] = {
    use PixelFormat as F;
    [
        (F::A8Unorm, 1),
        (F::R8Unorm, 1),
        (F::R8UnormSRGB, 1),
        (F::R8Snorm, 1),
        (F::R16Unorm, 2),
        (F::R16Snorm, 2),
        (F::R16Float, 2),
        (F::RG8Unorm, 2),
        (F::RG8UnormSRGB, 2),
        (F::RG8Snorm, 2),
        (F::B5G6R5Unorm, 2),
        (F::A1BGR5Unorm, 2),
        (F::ABGR4Unorm, 2),
        (F::BGR5A1Unorm, 2),
        (F::R32Float, 4),
        (F::RG16Unorm, 4),
        (F::RG16Snorm, 4),
        (F::RG16Float, 4),
        (F::RGBA8Unorm, 4),
        (F::RGBA8UnormSRGB, 4),
        (F::RGBA8Snorm, 4),
        (F::BGRA8Unorm, 4),
        (F::BGRA8UnormSRGB, 4),
        (F::RGB10A2Unorm, 4),
        (F::RG11B10Float, 4),
        (F::RGB9E5Float, 4),
        (F::BGR10A2Unorm, 4),
        (F::BGR10XR, 4),
        (F::BGR10XRSRGB, 4),
        (F::RG32Float, 8),
        (F::RGBA16Unorm, 8),
        (F::RGBA16Snorm, 8),
        (F::RGBA16Float, 8),
        (F::BGRA10XR, 8),
        (F::BGRA10XRSRGB, 8),
        (F::RGBA32Float, 16),
    ]
};

/// A vertex function of one point, and a fragment function of each of three colours that writes it.
const WRITES: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define <4 x float> @dc_vertex() {
  ret <4 x float> <float 0.000000e+00, float 0.000000e+00, float 0.000000e+00, float 1.000000e+00>
}
define <4 x float> @dc_first() {
  ret <4 x float> <float 1.000000e+00, float 1.000000e+00, float 1.000000e+00, float 5.000000e-01>
}
define <4 x float> @dc_second() {
  ret <4 x float> <float 1.000000e+00, float 1.000000e+00, float 1.000000e+00, float 5.000000e-01>
}
define <4 x float> @dc_third() {
  ret <4 x float> <float 1.000000e+00, float 1.000000e+00, float 1.000000e+00, float 5.000000e-01>
}

!air.vertex = !{!0}
!air.fragment = !{!4, !5, !6}
!air.version = !{!13}
!air.language_version = !{!14}
!0 = !{ptr @dc_vertex, !1, !3}
!1 = !{!2}
!2 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!3 = !{}
!4 = !{ptr @dc_first, !7, !3}
!5 = !{ptr @dc_second, !8, !3}
!6 = !{ptr @dc_third, !9, !3}
!7 = !{!10}
!8 = !{!11}
!9 = !{!12}
!10 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!11 = !{!"air.render_target", i32 1, i32 0, !"air.arg_type_name", !"float4"}
!12 = !{!"air.render_target", i32 2, i32 0, !"air.arg_type_name", !"float4"}
!13 = !{i32 2, i32 8, i32 0}
!14 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

fn writes() -> Library {
    let air = llvm_assemble_text(WRITES);
    Library::from_air(&air).expect("the library")
}

/// Makes a state of the colours `formats` and of a depth and a stencil of `others`, which blends
/// into colour `color` alone, and with it that colour's draw.
fn blends_into(
    kit: &Kit,
    library: &Library,
    color: usize,
    (formats, [depth, stencil]): (&[PixelFormat], [Option<PixelFormat>; 2]),
) -> Result<(), Error> {
    let mut d = RenderPipelineDescriptor::new(stage(library, "dc_vertex"));
    d.fragment = Some(stage(library, ["dc_first", "dc_second", "dc_third"][color]));
    for (at, format) in formats.iter().enumerate() {
        let mut c = ColorAttachmentDescriptor::new(*format);
        c.blending_enabled = at == color;
        c.destination_rgb_blend_factor = BlendFactor::OneMinusSourceAlpha;
        c.destination_alpha_blend_factor = BlendFactor::OneMinusSourceAlpha;
        d.color_attachments[at] = Some(c);
    }
    (d.depth_format, d.stencil_format) = (depth, stencil);
    (kit.device)
        .new_render_pipeline_state(&d, crate::tests::no_constexpr_samplers)?
        .finish_pipeline()
}

const NAN: f64 = f64::NAN;
const CLEARS: [[f64; 4]; 7] = [
    [0.3, 0.6, 0.9, 0.1],
    [0.5 / 255.0, 1.5 / 255.0, 127.5 / 255.0, 254.5 / 255.0],
    [0.5 / 1023.0, 512.5 / 1023.0, 0.5 / 65535.0, 0.5 / 31.0],
    [-1.0, 2.0, NAN, f64::INFINITY],
    [1e-40, 5e-8, 65_519.0, -0.0],
    [200.7, -3.0, 70_000.0, 5e9],
    [-0.4 / 127.0, -126.5 / 127.0, 0.0031308, 1.0],
];

fn clear_color([red, green, blue, alpha]: [f64; 4]) -> ClearColor {
    ClearColor {
        red,
        green,
        blue,
        alpha,
    }
}

/// Whether the runtime draws a small target's clear on the kit's device: its passes are dynamic
/// renderings, and no barrier stands between two of them. Without unified image layouts each pass
/// moves its target home by one, which orders a blended draw before it.
fn draws(kit: &Kit) -> bool {
    let has = &kit.device.core().capabilities;
    has.feedback_loop && has.unified_layouts
}

fn granted(kit: &Kit, count: u32) {
    (kit.device.grant_indices(IndexClass::Texture, OWN, count)).expect("a grant");
}

fn texture(
    kit: &Kit,
    at: u32,
    (format, side): (PixelFormat, u32),
    change: impl FnOnce(&mut TextureDescriptor),
) -> Result<Texture, Error> {
    let mut d = TextureDescriptor::new(TextureType::Type2D, format, side, side);
    d.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
    d.storage_mode = StorageMode::Shared;
    change(&mut d);
    kit.device.new_texture(&d, Some(OWN + at))
}

/// `encode` behind a blended draw into the kit's first target, or in a command buffer of its own;
/// how many clears were drawn.
fn done(kit: &Kit, behind: bool, encode: impl FnOnce(&CommandBuffer)) -> u64 {
    let counted = || kit.device.counters().metrics().clears_drawn;
    let command_buffer = kit.queue.command_buffer().expect("a command buffer");
    if behind {
        kit.pass(&command_buffer, 0, LoadAction::Clear, 0);
    }
    let before = counted();
    encode(&command_buffer);
    ran(kit.name, &command_buffer);
    counted() - before
}

/// A pass that clears `target` and draws nothing.
fn cleared(target: &Texture, color: [f64; 4]) -> RenderPassDescriptor {
    let mut d = RenderPassDescriptor::default();
    let c = &mut d.color_attachments[0];
    c.texture = Some(target.clone());
    c.load_action = LoadAction::Clear;
    c.store_action = StoreAction::Store;
    c.clear_color = clear_color(color);
    d
}

fn encoded(command_buffer: &CommandBuffer, d: &RenderPassDescriptor) {
    (command_buffer.render_command_encoder(d).expect("a pass")).end_encoding();
}

/// On a driver of the row itself, whose own clear of so small a target is a draw too; any other may
/// round a channel its own way.
#[test]
fn a_drawn_clear_stores_what_the_loads_clear_stores_in_every_format() {
    each_once(DeviceOptions::default, |kit| {
        match (kit.device.core()).has_bug(DriverBug::UnblendedBetweenBlends) {
            true if draws(kit) => stores_the_same(kit),
            true => other_form(kit.name, "its passes move their targets, by barriers"),
            false => other_form(kit.name, "its driver has no such row"),
        }
    });
}

fn stores_the_same(kit: &Kit) {
    granted(kit, 2);
    let library = writes();
    let (mut wrong, mut compared) = (Vec::new(), Vec::new());
    for (format, bytes) in BLENDED {
        if let Err(error) = blends_into(kit, &library, 0, (&[format], [None; 2])) {
            skipped(kit.name, format!("{format:?}: {error}"));
            continue;
        }
        let [own, loaded] = [0, 1].map(|at| {
            texture(kit, at, (format, SIDE), |_| ()).unwrap_or_else(|e| panic!("{format:?}: {e}"))
        });
        let mut drawn = 0;
        for color in CLEARS {
            let texels = [(&own, true), (&loaded, false)].map(|(target, behind)| {
                put(target, 0, 0, &vec![0x5a; AREA * bytes]);
                let d = cleared(target, color);
                let clears = done(kit, behind, |cb| encoded(cb, &d));
                assert!(
                    behind || clears == 0,
                    "{}: {format:?}: drawn behind no blend",
                    kit.name
                );
                drawn += clears;
                texels_of(target, 0, 0, AREA * bytes)
            });
            if texels[0] != texels[1] {
                let [own, loaded] = texels.map(|t| t[..bytes].to_vec());
                wrong.push(format!(
                    "{format:?}, {color:?}: {own:02x?}, the load's {loaded:02x?}"
                ));
            }
        }
        match drawn {
            0 => skipped(
                kit.name,
                format!("{format:?}: its state blends in the shader"),
            ),
            _ => compared.push(format),
        }
        let all = CLEARS.len() as u64;
        assert!(
            drawn == 0 || drawn == all,
            "{}: {format:?}: {drawn} drawn",
            kit.name
        );
    }
    println!(
        "{}: {} formats compared: {compared:?}",
        kit.name,
        compared.len()
    );
    assert!(wrong.is_empty(), "{}:\n{}", kit.name, wrong.join("\n"));
    assert!(compared.len() > 20, "{}: {compared:?}", kit.name);
}

/// [`each`]'s kit of its first format alone.
fn each_once(options: fn() -> DeviceOptions, run: impl Fn(&Kit)) {
    each(options, |kit| {
        if kit.format == PixelFormat::BGRA8Unorm {
            run(kit);
        }
    });
}

#[test]
fn a_drawn_clear_leaves_the_passs_other_attachments_as_they_were() {
    each_once(with_the_row, |kit| {
        granted(kit, 6);
        let library = writes();
        let color = |at, format| texture(kit, at, (format, SIDE), |_| ()).expect("a target");
        let targets = [
            (color(0, PixelFormat::RGBA8Unorm), 4),
            (color(1, PixelFormat::R16Uint), 2),
            (color(2, PixelFormat::RGBA16Float), 8),
            (color(3, PixelFormat::BGRA8Unorm), 4),
        ];
        let depth = color(4, PixelFormat::Depth32Float);
        let stencil = color(5, PixelFormat::Stencil8);
        // The first and the last load; the two between are cleared, each to its own: the integers
        // by the load, as no state blends into them.
        let clears = [
            None,
            Some([7.0, 0.0, 0.0, 0.0]),
            Some([0.25, -4.0, 1024.0, 0.5]),
            None,
        ];
        let formats = targets.each_ref().map(|(t, _)| t.descriptor().pixel_format);
        for deep in [true, false] {
            let others = [
                deep.then_some(PixelFormat::Depth32Float),
                (!deep).then_some(PixelFormat::Stencil8),
            ];
            (blends_into(kit, &library, 2, (&formats, others))).expect("a state");
            let bytes: Vec<Vec<u8>> = (targets.iter().zip(1u8..))
                .map(|((target, bytes), seed)| {
                    let kept: Vec<u8> = (0..AREA * bytes).map(|at| at as u8 ^ seed).collect();
                    put(target, 0, 0, &kept);
                    kept
                })
                .collect();
            put(&depth, 0, 0, &floats(&[0.375; AREA]));
            put(&stencil, 0, 0, &[0x35; AREA]);
            let mut d = RenderPassDescriptor::default();
            for ((c, (target, _)), clear) in
                (d.color_attachments.iter_mut().zip(&targets)).zip(clears)
            {
                c.texture = Some(target.clone());
                c.load_action = clear.map_or(LoadAction::Load, |_| LoadAction::Clear);
                c.store_action = StoreAction::Store;
                c.clear_color = clear_color(clear.unwrap_or_default());
            }
            if deep {
                d.depth_attachment.texture = Some(depth.clone());
                d.depth_attachment.load_action = LoadAction::Load;
                d.depth_attachment.store_action = StoreAction::Store;
            } else {
                d.stencil_attachment.texture = Some(stencil.clone());
                d.stencil_attachment.load_action = LoadAction::Load;
                d.stencil_attachment.store_action = StoreAction::Store;
            }
            let drawn = done(kit, true, |cb| encoded(cb, &d));
            assert_eq!(drawn, u64::from(draws(kit)), "{}: clears", kit.name);
            let held = targets
                .each_ref()
                .map(|(t, bytes)| texels_of(t, 0, 0, AREA * bytes));
            let what = |at: usize| format!("{}: color {at}, a depth: {deep}", kit.name);
            assert_eq!(held[0], bytes[0], "{}", what(0));
            assert_eq!(held[1], 7u16.to_le_bytes().repeat(AREA), "{}", what(1));
            let third = [0x3400u16, 0xc400, 0x6400, 0x3800].map(u16::to_le_bytes);
            let third = third.concat().repeat(AREA);
            assert_eq!(held[2], third, "{}", what(2));
            assert_eq!(held[3], bytes[3], "{}", what(3));
            let deeps = texels_of(&depth, 0, 0, 4 * AREA);
            assert_eq!(deeps, floats(&[0.375; AREA]), "{}: depth", kit.name);
            let stencils = texels_of(&stencil, 0, 0, AREA);
            assert_eq!(stencils, [0x35; AREA], "{}: stencil", kit.name);
        }
    });
}

#[test]
fn a_drawn_clear_changes_no_state_and_no_visibility_result() {
    each_once(with_the_row, |kit| {
        granted(kit, 1);
        let target = texture(kit, 0, (kit.format, SIDE), |_| ()).expect("a target");
        let mut buffers = Buffers::new(kit.device);
        let [behind, alone] = [true, false].map(|behind| {
            let results = buffers.of(kit.device, &[0xaa; 24]);
            let mut d = cleared(&target, [0.0, 0.125, 0.25, 1.0]);
            d.visibility_result_buffer = Some(results.clone());
            let drawn = done(kit, behind, |cb| {
                let mut encoder = cb.render_command_encoder(&d).expect("a pass");
                let set = |result: Result<(), Error>| {
                    result.unwrap_or_else(|error| panic!("{}: {error}", kit.name));
                };
                // A mode with no draw, ahead of the first draw and its state.
                set(encoder.set_visibility_result_mode(VisibilityResultMode::Counting, 0));
                set(encoder.set_viewport(Viewport {
                    origin_x: 1.0,
                    origin_y: 2.0,
                    width: 6.0,
                    height: 4.0,
                    znear: 0.0,
                    zfar: 1.0,
                }));
                encoder.set_scissor_rect(ScissorRect {
                    x: 2,
                    y: 1,
                    width: 5,
                    height: 4,
                });
                set(encoder.set_visibility_result_mode(VisibilityResultMode::Counting, 8));
                kit.rectangle(&mut encoder, &kit.stored, 1);
                set(encoder.set_visibility_result_mode(VisibilityResultMode::Counting, 16));
                encoder.end_encoding();
            });
            let want = u64::from(behind && draws(kit));
            assert_eq!(drawn, want, "{}: clears drawn", kit.name);
            (first_words(&results, 6), texels_of(&target, 0, 0, 4 * AREA))
        });
        assert_eq!(behind.0, alone.0, "{}: visibility results", kit.name);
        assert_eq!([behind.0[0], behind.0[4]], [0, 0], "{}: no draw", kit.name);
        assert!(behind.0[2] > 0, "{}: the rectangle's samples", kit.name);
        assert_eq!(behind.1, alone.1, "{}: texels", kit.name);
    });
}

#[test]
fn a_draw_reads_the_drawn_clear_of_its_own_attachment() {
    let library = fixture("a8r_targets");
    for options in [with_the_row, without_the_loop] {
        each_once(options, |kit| {
            granted(kit, 1);
            let a8 = [PixelFormat::A8Unorm];
            (blends_into(kit, &writes(), 0, (&a8, [None; 2]))).expect("a state");
            let mut d = RenderPipelineDescriptor::new(stage(&library, "a8r_vertex"));
            d.fragment = Some(stage(&library, "a8r_fetch"));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::A8Unorm));
            let fetch = state(kit.name, kit.device, &d);
            let target = texture(kit, 0, (PixelFormat::A8Unorm, SIDE), |_| ()).expect("a target");
            put(&target, 0, 0, &[0xee; AREA]);
            let mut buffers = Buffers::new(kit.device);
            let color = buffers.of(kit.device, &floats(&[0.0, 0.0, 0.0, 1.0]));
            let out = buffers.of(kit.device, &[0xab; 16 * AREA]);
            let pass = cleared(&target, [0.0, 0.0, 0.0, 0.2]);
            let drawn = done(kit, true, |cb| {
                let mut encoder = cb.render_command_encoder(&pass).expect("a pass");
                let set = |result: Result<(), Error>| {
                    result.unwrap_or_else(|error| panic!("{}: {error}", kit.name));
                };
                set(encoder.set_render_pipeline_state(&fetch));
                set(encoder.set_fragment_buffer(Some(&color), 0, 0));
                set(encoder.set_fragment_buffer(Some(&out), 0, 1));
                set(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                encoder.end_encoding();
            });
            assert_eq!(drawn, u64::from(draws(kit)), "{}: clears drawn", kit.name);
            let read: Vec<f32> = (bytes_of(&out).as_chunks::<4>().0.iter())
                .map(|bytes| f32::from_le_bytes(*bytes))
                .collect();
            for (at, texel) in read.chunks(4).enumerate() {
                assert!(
                    (texel[3] - 0.2).abs() < 0.01,
                    "{}: {at}: {texel:?}",
                    kit.name
                );
            }
            assert_eq!(texels_of(&target, 0, 0, AREA), [255; AREA], "{}", kit.name);
        });
    }
}

#[test]
fn a_large_a_layered_and_a_multisample_target_keep_the_loads_clear() {
    each_once(with_the_row, |kit| {
        granted(kit, 4);
        // The kit has a state that blends into it.
        let format = kit.format;
        let largest = texture(kit, 0, (format, 512), |_| ()).expect("a target");
        let larger = texture(kit, 1, (format, 513), |_| ()).expect("a target");
        let layered = texture(kit, 2, (format, SIDE), |d| {
            d.texture_type = TextureType::Type2DArray;
            d.array_length = 2;
        });
        let samples = texture(kit, 3, (format, SIDE), |d| {
            d.texture_type = TextureType::Type2DMultisample;
            d.sample_count = 4;
            d.storage_mode = StorageMode::Private;
        });
        let (layered, samples) = (layered.expect("two layers"), samples.expect("four samples"));
        let drawn = u64::from(draws(kit));
        for (what, target, layers, want) in [
            ("512x512", &largest, 0, drawn),
            ("513x513", &larger, 0, 0),
            ("two layers", &layered, 2, 0),
            ("four samples", &samples, 0, 0),
        ] {
            let mut d = cleared(target, [1.0, 0.0, 1.0, 1.0]);
            d.render_target_array_length = layers;
            let got = done(kit, true, |cb| encoded(cb, &d));
            assert_eq!(got, want, "{}: {what}: clears drawn", kit.name);
            if target.descriptor().sample_count == 1 {
                let side = target.descriptor().width as usize;
                for slice in 0..layers.max(1) {
                    let texels = texels_of(target, 0, slice, 4 * side * side);
                    let whole = (texels.chunks(4)).all(|texel| texel == [255, 0, 255, 255]);
                    assert!(whole, "{}: {what}, slice {slice}", kit.name);
                }
            }
        }
    });
}

/// The drawn clear reaches the texels the load's clear reaches and no other: of a pass whose render
/// target size is smaller than its attachment, and of one whose other attachment is smaller.
#[test]
fn a_drawn_clear_covers_the_area_of_its_pass_alone() {
    each_once(with_the_row, |kit| {
        granted(kit, 2);
        let (wide, narrow) = (64, 40);
        let formats = [PixelFormat::BGRA8Unorm, PixelFormat::RG8Unorm];
        let target = texture(kit, 0, (formats[0], wide), |_| ()).expect("a target");
        let other = texture(kit, 1, (formats[1], narrow), |_| ()).expect("the other target");
        (blends_into(kit, &writes(), 0, (&formats, [None; 2]))).expect("a state");
        (blends_into(kit, &writes(), 0, (&formats[..1], [None; 2]))).expect("a state");
        // The render target size rounds up to 32 texels a side.
        for (what, beside, size, reach) in [
            ("a render target size of 20x10", false, [20, 10], 32),
            ("an attachment of 40x40 beside", true, [0; 2], narrow),
        ] {
            let [behind, alone] = [true, false].map(|behind| {
                let side = wide as usize;
                put(&target, 0, 0, &vec![0x5a; 4 * side * side]);
                let mut d = cleared(&target, [1.0, 0.0, 1.0, 1.0]);
                [d.render_target_width, d.render_target_height] = size;
                if beside {
                    d.color_attachments[1].texture = Some(other.clone());
                    d.color_attachments[1].load_action = LoadAction::Load;
                    d.color_attachments[1].store_action = StoreAction::Store;
                }
                let drawn = done(kit, behind, |cb| encoded(cb, &d));
                let want = u64::from(behind && draws(kit));
                assert_eq!(drawn, want, "{}: {what}: clears drawn", kit.name);
                texels_of(&target, 0, 0, 4 * side * side)
            });
            assert!(behind == alone, "{}: {what}: the load's area", kit.name);
            for (at, texel) in (0..).zip(behind.chunks(4)) {
                let inside = at % wide < reach && at / wide < reach;
                let want = [[0x5a; 4], [255, 0, 255, 255]][usize::from(inside)];
                assert_eq!(texel, want, "{}: {what}: texel {at}", kit.name);
            }
        }
    });
}

#[test]
fn a_pass_no_state_blends_into_waits_and_no_encoder_makes_its_draw() {
    each_once(with_the_row, |kit| {
        granted(kit, 1);
        let formats = [PixelFormat::RG8Unorm];
        let target = texture(kit, 0, (formats[0], SIDE), |_| ()).expect("a target");
        let d = cleared(&target, [1.0; 4]);
        // Out of its undefined layout first.
        done(kit, false, |cb| encoded(cb, &d));
        let counted = || {
            let m = kit.device.counters().metrics();
            [m.pass_start_barriers, m.pipelines_created]
        };
        let encodes = |drawn: bool| {
            let mut before = [0; 2];
            let clears = done(kit, true, |cb| {
                before = counted();
                encoded(cb, &d);
            });
            let after = counted();
            assert_eq!(
                clears,
                u64::from(drawn && draws(kit)),
                "{}: drawn",
                kit.name
            );
            assert_eq!(
                after[1], before[1],
                "{}: pipelines an encoder made",
                kit.name
            );
            if draws(kit) {
                assert_eq!(
                    after[0] - before[0],
                    u64::from(!drawn),
                    "{}: waits",
                    kit.name
                );
            }
        };
        encodes(false);
        (blends_into(kit, &writes(), 0, (&formats, [None; 2]))).expect("a state");
        encodes(true);
        assert_eq!(
            texels_of(&target, 0, 0, 2 * AREA),
            [255; 2 * AREA],
            "{}",
            kit.name
        );
    });
}

/// How long a make of the draw's pipeline takes the thread that makes a state's, with an empty
/// cache directory and with the one a device before it left.
#[test]
fn the_draws_of_clears_are_made_ahead_and_found() {
    let dir = std::env::temp_dir().join(format!("m2v-rt-clears-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let options = || DeviceOptions {
        pipeline_cache_dir: Some(dir.clone()),
        ..with_the_row()
    };
    for round in ["an empty cache", "the cache of one before"] {
        each_device_with(options, |name, _, device| {
            let counters = device.counters();
            let core = device.core();
            type F = vk::Format;
            let formats = [
                F::B8G8R8A8_UNORM,
                F::R8G8B8A8_UNORM,
                F::R16G16B16A16_SFLOAT,
                F::R8_UNORM,
                F::B8G8R8A8_SRGB,
                F::A2B10G10R10_UNORM_PACK32,
            ];
            let nanos = formats.map(|format| {
                let began = host_time();
                drawn_clears::make(core, &[format], [F::UNDEFINED; 2], 0);
                let took = host_time() - began;
                let key = ClearKey::new(&[format], [F::UNDEFINED; 2], 0);
                let made = core.own.clear_draw(&key) != vk::Pipeline::null();
                let what = format.as_raw();
                assert_eq!(made, core.capabilities.feedback_loop, "{name}: {what}");
                took
            });
            println!("{name}: clears' draws made with {round}: {nanos:?} ns");
            drop(device);
            within("the teardown", || counters.gauges() == Gauges::default());
        });
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_device_makes_so_many_drawn_clears_and_no_more() {
    // Formats every Vulkan device blends ("Required Format Support"); no `Snorm` one is among them.
    let formats = [
        PixelFormat::R8Unorm,
        PixelFormat::R16Float,
        PixelFormat::RG8Unorm,
        PixelFormat::RG16Float,
        PixelFormat::RGB10A2Unorm,
        PixelFormat::RGBA8Unorm,
        PixelFormat::RGBA8UnormSRGB,
        PixelFormat::BGRA8Unorm,
        PixelFormat::RGBA16Float,
    ];
    each_once(with_the_row, |kit| {
        granted(kit, 2 * formats.len() as u32);
        let of = |from: u32| -> Vec<Texture> {
            (formats.iter().zip(from..))
                .map(|(format, at)| texture(kit, at, (*format, SIDE), |_| ()).expect("a target"))
                .collect()
        };
        let (firsts, seconds) = (of(0), of(formats.len() as u32));
        // 81 pairs of formats, the second's colour cleared and blended into: the device's
        // pipelines, the kit's own among them, then none.
        let library = writes();
        let pairs =
            || (firsts.iter()).flat_map(|first| seconds.iter().map(move |second| [first, second]));
        for pair in pairs() {
            let formats = pair.map(|target| target.descriptor().pixel_format);
            (blends_into(kit, &library, 1, (&formats, [None; 2]))).expect("a state");
        }
        for _ in 0..2 {
            let drawn: Vec<u64> = pairs()
                .map(|[first, second]| {
                    let mut d = cleared(second, [1.0; 4]);
                    d.color_attachments.swap(0, 1);
                    let c = &mut d.color_attachments[0];
                    c.texture = Some(first.clone());
                    c.load_action = LoadAction::Load;
                    c.store_action = StoreAction::Store;
                    done(kit, true, |cb| encoded(cb, &d))
                })
                .collect();
            let made = drawn.iter().take_while(|&&clears| clears == 1).count();
            let want = if draws(kit) { CLEAR_DRAWS - 1 } else { 0 };
            assert_eq!(made, want, "{}: {drawn:?}", kit.name);
            assert!(
                drawn[made..].iter().all(|&clears| clears == 0),
                "{}: {drawn:?}",
                kit.name
            );
        }
        for (second, format) in seconds.iter().zip(formats) {
            if format == PixelFormat::RGBA8Unorm {
                assert_eq!(
                    texels_of(second, 0, 0, 4 * AREA),
                    [255; 4 * AREA],
                    "{}",
                    kit.name
                );
            }
        }
    });
}
