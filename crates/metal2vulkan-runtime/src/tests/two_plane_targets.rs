//! `RGB10A8_2P_XR10` render targets, under a device cfg on every device of the cfg's kind: two 8 by
//! 8 targets of the format at colour attachments 0 and 2 of one pass, beside an `RGBA32Float`
//! attachment 1, drawn by `color_groups`' `cg_five` (colours 0 to 4 from the interpolated varying
//! `tint`; colours 3 and 4 stored nowhere, where the targets' alpha planes render), both under
//! premultiplied source-over or multiply (destination colour and zero, added):
//!
//! - a pass that clears them stores Metal's clear: each colour word the clear's codes through
//!   `half`, its two top bits zeros, and each alpha plane the alpha's byte;
//! - a pass that loads them and draws stores in each colour word, within one code of each channel,
//!   Metal's blend of the clamped output over the clear (`PrecisionNote::ExtendedRangeBlend`), its
//!   two top bits zeros, and in each alpha plane, within one step, Metal's blend of the alpha byte,
//!   the source read from attachment 1, which holds the varying as the function wrote it;
//! - a pass that clears a target at colour attachment 6, whose alpha plane is its eighth
//!   attachment, clears both planes with no draw; one that clears a target at attachment 7 is
//!   refused as its encoder is made, the alpha plane being the ninth;
//! - a view of a target in its own format, through no swizzle, at an index of its own, reads the
//!   target's alpha plane (its bytes through a kernel's read are the target's) and renders it: the
//!   draw below renders colour 0 through the view, and the target holds the blend; a view through
//!   a swizzle other than each channel from itself is `Gap::TwoPlaneUse` of `TwoPlaneGap::Swizzle`,
//!   as a texture of the format through one is;
//! - in a heap of a Private block, a target placed at the range's start and an `RGBA8Unorm` texture
//!   placed at the target's size and alignment answer
//!   ([`Device::heap_texture_size_and_align`](crate::Device::heap_texture_size_and_align)) are
//!   cleared in one pass, and each keeps its own clear: the answer holds the target's alpha plane;
//! - a target placed in a heap over another texture's bytes moves its image and its alpha plane
//!   from undefined at its first use, each to its own home layout (`crate::alias`), and the plane
//!   then holds the pass's clear;
//! - a pass that reads a target's colour alone through the attachment feedback loop moves its
//!   alpha plane home again where the plane is at home in the layout shaders read it in;
//! - a copy between a buffer and a texture of the format at a layout of Metal's 2-byte texels that
//!   its colour words do not fill is `Gap::TwoPlaneUse` of `TwoPlaneGap::TexelPitch`;
//! - a surface's texture of the format over a Shared buffer (`Buffer::new_ycbcr_texture`), its
//!   colour words and its alpha bytes each in a plane of the buffer, reads its alpha from the
//!   second plane and renders both planes in the buffer's bytes: in place where the device answers
//!   each plane so, with nothing copied, and elsewhere with its copies counted;
//! - such a texture of render-target usage alone reads both planes as one made with shader-read
//!   usage does, where both are at home in a layout an element names. A fragment
//!   function reads the alpha of its own attachment through the attachment feedback loop, both
//!   planes moved to the feedback layout for the draw, and on a device without the loop through an
//!   input attachment where the pass takes both planes as inputs. Otherwise the draw is refused
//!   (`Gap::Draw` of `FetchedAttachment`).
//! - no texture or view of the `_sRGB` twins inside the translator's extended-range format range,
//!   `RGB10A8_2P_XR10_sRGB` and `BGRA10_XR_sRGB`, is made, so no word names either.
//!
//! The targets are made with shader-read usage too, and their alpha planes are read as Metal reads
//! them, by a kernel's read of each texel (`fpv_swizzled_reads`' `fpv_swz_read`), whose alpha is
//! the plane's byte over 255: `getBytes` and a blit of the format move its colour words alone.
//! `llvm-as` assembles the fixtures; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{library, read, run, state, Buffers, SIDE};
    use crate::tests::extended_range::on_device::Readers;
    use crate::tests::labels::Label;
    use crate::texture::TextureObject;
    use crate::{
        BufferLayout, ClearColor, ColorAttachmentDescriptor, ComputePipelineDescriptor, Device,
        DispatchType, DrawKind, Error, FunctionDescriptor, Gap, HeapRange, IndexClass, Library,
        LoadAction, MemoryClass, PixelFormat, PrimitiveType, Refusal, RenderPassDescriptor,
        RenderPassKind, RenderPipelineDescriptor, StageSource, StorageMode, Texture,
        TextureDescriptor, TexturePlace, TextureSwizzle, TextureSwizzleChannels, TextureType,
        TextureUsage,
    };
    use ash::vk::Handle;
    use metal2vulkan::metal::format::ExtendedRange;
    use metal2vulkan::metal::BlendFactor;
    use metal2vulkan_devtools::engine_dir;

    const TWO: PixelFormat = PixelFormat::RGB10A82PXR10;

    /// The clear of the two targets: color values across the codes' range, one past 1.
    const CLEAR: [f64; 4] = [0.25, -0.25, 1.175_490_196_078_431_4, 0.75];

    /// `v`, a finite value of `half`'s range, rounded to `half`, nearest even, as a `float`.
    fn through_half(v: f32) -> f32 {
        if v == 0.0 {
            return v;
        }
        // The step of `half`'s binade of `v`, subnormals' below 2^-14.
        let step = 2f32.powf(v.abs().log2().floor().max(-14.0) - 10.0);
        (v / step).round_ties_even() * step
    }

    /// The codes of Metal's color word and alpha byte for the value `v` (red first).
    fn codes(v: [f32; 4]) -> ([u32; 3], u32) {
        let x = ExtendedRange::Planes { srgb: false };
        let code = |c: usize| x.write_code(v[c], c == 3).expect("a code");
        ([code(0), code(1), code(2)], code(3))
    }

    /// The color word's three codes, red first, and its two top bits, of the little-endian word at
    /// texel `at` of `bytes`.
    fn word(bytes: &[u8], at: usize) -> ([u32; 3], u32) {
        let w = u32::from_le_bytes(bytes[4 * at..4 * at + 4].try_into().expect("a word"));
        ([(w >> 20) & 1023, (w >> 10) & 1023, w & 1023], w >> 30)
    }

    /// Metal's blend under premultiplied source-over of the output `s` (red first) over the
    /// destination codes `d` and alpha byte `da`: the output clamped as its blend clamps it, each
    /// color channel to the values of codes 0 and 1022, alpha to `[0, 1]`, then
    /// `s + (1 - a) · d` of each channel's value, as codes.
    fn over(s: [f32; 4], (d, da): ([u32; 3], u32)) -> ([u32; 3], u32) {
        let low = (-384.0f64 / 510.0) as f32;
        let high = (638.0f64 / 510.0) as f32;
        let a = through_half(s[3]).clamp(0.0, 1.0);
        let value = |c: usize| {
            let v = through_half(s[c]).clamp(low, high);
            let dv = (d[c] as f32 - 384.0) / 510.0;
            v + (1.0 - a) * dv
        };
        let alpha = a + (1.0 - a) * (da as f32 / 255.0);
        codes([value(0), value(1), value(2), alpha])
    }

    /// Whether `got` is within one code of `want` in each channel.
    fn near((got, ga): ([u32; 3], u32), (want, wa): ([u32; 3], u32)) -> bool {
        (got.iter().zip(want)).all(|(&g, w)| g.abs_diff(w) <= 1) && ga.abs_diff(wa) <= 1
    }

    /// The usage of the targets: rendered, and read by the kernel that reads their alpha planes.
    const TARGET: TextureUsage = TextureUsage::RENDER_TARGET.union(TextureUsage::SHADER_READ);

    /// The bytes of `texture`'s alpha plane, one a texel, as a kernel reads them: `reads`'
    /// `fpv_swz_read` at each texel, a function the runtime lowers for the texture, whose alpha is
    /// the plane's byte over 255 (each alpha read is asserted to be one).
    fn plane_bytes(name: &str, device: &Device, reads: &Library, texture: &Texture) -> Vec<u8> {
        let function = reads.function("fpv_swz_read").expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        let kernel = (device
            .new_compute_pipeline_state(&descriptor, |samplers| Ok(vec![0; samplers.len()])))
        .unwrap_or_else(|e| panic!("{name}: {e}"));
        let texels = (SIDE * SIDE) as usize;
        let at: Vec<u8> = (0..SIDE)
            .flat_map(|y| (0..SIDE).flat_map(move |x| [x, y]))
            .flat_map(u32::to_le_bytes)
            .collect();
        let mut buffers = Buffers::new(device);
        let at = buffers.of(device, &at);
        let out = buffers.of(device, &vec![0; 16 * texels]);
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        let step = |r: Result<(), crate::Error>| r.unwrap_or_else(|e| panic!("{name}: {e}"));
        step(encoder.set_compute_pipeline_state(&kernel));
        step(encoder.set_texture(Some(texture), 0));
        step(encoder.set_buffer(Some(&out), 0, 0));
        step(encoder.set_buffer(Some(&at), 0, 1));
        step(encoder.dispatch_threads([texels as u32, 1, 1], [SIDE, 1, 1]));
        encoder.end_encoding();
        run(name, &command_buffer);
        let contents = out.contents().expect("a Shared buffer");
        // SAFETY: the buffer holds a `float4` for each texel, which the completed dispatch wrote.
        let floats =
            unsafe { std::slice::from_raw_parts(contents.as_ptr().cast::<f32>(), 4 * texels) };
        (0..texels)
            .map(|i| {
                // A device converts an 8-bit UNORM texel within Vulkan's float precision of the
                // byte over 255, far within half of one byte's step.
                let a = floats[4 * i + 3];
                let byte = (a * 255.0).round();
                assert!(
                    (0.0..=255.0).contains(&byte) && (byte / 255.0 - a).abs() <= 1e-6,
                    "{name}: texel {i}'s alpha {a} is no byte's"
                );
                byte as u8
            })
            .collect()
    }

    /// A 2D target of `RGB10A8_2P_XR10`, `SIDE` a side, at texture index `index`.
    fn target(device: &Device, index: u32) -> Texture {
        let mut d = TextureDescriptor::new(TextureType::Type2D, TWO, SIDE, SIDE);
        d.usage = TARGET;
        d.storage_mode = StorageMode::Shared;
        (device.new_texture(&d, Some(index))).unwrap_or_else(|e| panic!("{TWO:?}: {e}"))
    }

    /// A pass of `colors` by index, each cleared to `clear` where given, else loaded.
    fn pass(colors: &[Option<&Texture>], clear: Option<[f64; 4]>) -> RenderPassDescriptor {
        let mut d = RenderPassDescriptor::default();
        for (at, texture) in colors.iter().enumerate() {
            let c = &mut d.color_attachments[at];
            c.texture = texture.cloned();
            match clear {
                Some([r, g, b, a]) => {
                    c.load_action = LoadAction::Clear;
                    c.clear_color = ClearColor::new(r, g, b, a);
                }
                None => c.load_action = LoadAction::Load,
            }
        }
        d
    }

    /// A 2D texture of `format`, `SIDE` a side, of `usage` and `storage`.
    fn texture(device: &Device, format: PixelFormat, usage: TextureUsage) -> Texture {
        let mut d = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
        d.usage = usage;
        d.storage_mode = StorageMode::Shared;
        (device.new_texture_for_views(&d)).unwrap_or_else(|e| panic!("{format:?}: {e}"))
    }

    #[test]
    fn every_device_renders_two_plane_targets_at_colours_0_and_2_under_source_over() {
        render_targets(
            Label::TwoPlaneTargets,
            BlendFactor::One,
            BlendFactor::OneMinusSourceAlpha,
            over,
        );
    }

    /// A pass renders the alpha plane of each two-plane target as a colour attachment of its own
    /// after its colours, up to the last one set. Eight are all a rendering takes on a device
    /// whose `maxColorAttachments` is 8 (VUID-VkRenderingInfo-colorAttachmentCount-06106), and no
    /// draw's state is there to refuse the ninth where the pass only clears.
    #[test]
    fn every_device_refuses_a_clear_of_a_two_plane_target_past_its_colour_attachments() {
        let Some(reads) = library(&engine_dir().join("fpv_swizzled_reads.ll")) else {
            return;
        };
        each_device(Label::TwoPlaneCount, |name, _, device| {
            (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let target = target(&device, 1);
            let queue = device.new_command_queue(1).expect("a queue");
            let clears = |at: usize| {
                let mut colors = vec![None; at];
                colors.push(Some(&target));
                pass(&colors, Some([0.0, 0.0, 0.0, 1.0]))
            };
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let encoder = command_buffer.render_command_encoder(&clears(6));
            (encoder.unwrap_or_else(|e| panic!("{name}: eight attachments: {e}"))).end_encoding();
            run(name, &command_buffer);
            let alpha = plane_bytes(name, &device, &reads, &target);
            assert_eq!(
                alpha,
                vec![255; alpha.len()],
                "{name}: the eighth attachment"
            );
            let command_buffer = queue.command_buffer().expect("a command buffer");
            match command_buffer.render_command_encoder(&clears(7)) {
                Err(Error::Unsupported(Gap::RenderPass {
                    kind: RenderPassKind::ColorAttachments { count: 9 },
                })) => {}
                Err(error) => panic!("{name}: nine attachments: {error}"),
                Ok(encoder) => {
                    encoder.end_encoding();
                    panic!("{name}: a pass of nine colour attachments began");
                }
            }
            println!("{name}: a pass of eight colour attachments clears, one of nine is refused");
        });
    }

    #[test]
    fn every_device_multiplies_two_plane_targets() {
        render_targets(
            Label::TwoPlaneMultiply,
            BlendFactor::DestinationColor,
            BlendFactor::Zero,
            |s, (d, da)| {
                let rgb = d.map(|v| (v as f32 - 384.0) / 510.0);
                let [r, g, b, a] = s.map(through_half);
                codes([r * rgb[0], g * rgb[1], b * rgb[2], a * da as f32 / 255.0])
            },
        );
    }

    fn render_targets(
        label: Label,
        src: BlendFactor,
        dst: BlendFactor,
        blend: impl Fn([f32; 4], ([u32; 3], u32)) -> ([u32; 3], u32),
    ) {
        let Some(groups) = library(&engine_dir().join("color_groups.ll")) else {
            return;
        };
        let Some(reads) = library(&engine_dir().join("fpv_swizzled_reads.ll")) else {
            return;
        };
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                groups.function(name).expect("the function"),
            ))
        };
        let attachment = || {
            let mut a = ColorAttachmentDescriptor::new(TWO);
            a.blending_enabled = true;
            a.source_rgb_blend_factor = src;
            a.source_alpha_blend_factor = src;
            a.destination_rgb_blend_factor = dst;
            a.destination_alpha_blend_factor = dst;
            a
        };
        let mut d = RenderPipelineDescriptor::new(function("cg_cover"));
        d.fragment = Some(function("cg_five"));
        d.color_attachments[0] = Some(attachment());
        d.color_attachments[1] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Float));
        d.color_attachments[2] = Some(attachment());
        // The clear's codes: each value through `half`.
        let cleared = codes(CLEAR.map(|v| through_half(v as f32)));
        each_device(label, |name, _, device| {
            let state = state(name, &device, &d);
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 4))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let targets = [target(&device, 1), target(&device, 2)];
            let usage = TextureUsage::RENDER_TARGET;
            let source = texture(&device, PixelFormat::RGBA32Float, usage);
            let colors = [Some(&targets[0]), Some(&source), Some(&targets[1])];
            let queue = device.new_command_queue(4).expect("a queue");
            let texels = (SIDE * SIDE) as usize;
            // The clear alone.
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let encoder = (command_buffer.render_command_encoder(&pass(&colors, Some(CLEAR))))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            encoder.end_encoding();
            run(name, &command_buffer);
            for (at, target) in targets.iter().enumerate() {
                let words = read(target, 4);
                let plane = plane_bytes(name, &device, &reads, target);
                assert_eq!(
                    plane.len(),
                    texels,
                    "{name}: target {at}: the plane's bytes"
                );
                for (i, &byte) in plane.iter().enumerate() {
                    let (color, top) = word(&words, i);
                    assert_eq!(
                        top, 0,
                        "{name}: target {at} texel {i}: the clear's top bits"
                    );
                    assert_eq!(
                        (color, u32::from(byte)),
                        cleared,
                        "{name}: target {at} texel {i}: the clear"
                    );
                }
            }
            // A view of target 0 in its format reads the target's alpha plane.
            let view = (targets[0].new_texture_view(TWO, TextureType::Type2D, 0..1, 0..1, Some(3)))
                .unwrap_or_else(|e| panic!("{name}: a view of a two-plane target: {e}"));
            let through = plane_bytes(name, &device, &reads, &view);
            let (_, alpha) = cleared;
            assert!(
                through.iter().all(|&byte| u32::from(byte) == alpha),
                "{name}: the view's alpha plane: {through:?}, the clear's {alpha}"
            );
            // Through a swizzle other than each channel from itself, it is the format's gap.
            let mut swizzle = TextureSwizzleChannels::DEFAULT;
            swizzle.alpha = TextureSwizzle::Red;
            let swizzled = (targets[0]).new_texture_view_with_swizzle(
                TWO,
                TextureType::Type2D,
                0..1,
                0..1,
                swizzle,
                Some(4),
            );
            assert!(
                matches!(
                    swizzled,
                    Err(crate::Error::Unsupported(crate::Gap::TwoPlaneUse {
                        cause: crate::TwoPlaneGap::Swizzle
                    }))
                ),
                "{name}: a swizzled view of a two-plane target: {:?}",
                swizzled.map(|_| ())
            );
            // A draw over the clear, colour 0 rendered through the view.
            let through_view = [Some(&view), Some(&source), Some(&targets[1])];
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&through_view, None)))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let draw = |r: Result<(), crate::Error>| r.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            // Colour 1 is `tint.yzwx`, as the function wrote it.
            let tints: Vec<[f32; 4]> = (read(&source, 16).as_chunks::<16>().0.iter())
                .map(|t| {
                    let f = |c: usize| f32::from_le_bytes(t[4 * c..4 * c + 4].try_into().unwrap());
                    [f(3), f(0), f(1), f(2)]
                })
                .collect();
            for (at, target) in targets.iter().enumerate() {
                let words = read(target, 4);
                let plane = plane_bytes(name, &device, &reads, target);
                for (i, t) in tints.iter().enumerate() {
                    // Colour 0 is `tint`, colour 2 `tint.zwxy`.
                    let s = match at {
                        0 => *t,
                        _ => [t[2], t[3], t[0], t[1]],
                    };
                    let (color, top) = word(&words, i);
                    assert_eq!(top, 0, "{name}: target {at} texel {i}: the draw's top bits");
                    let got = (color, u32::from(plane[i]));
                    let want = blend(s, cleared);
                    assert!(
                        near(got, want),
                        "{name}: target {at} texel {i}: {got:?}, Metal's {want:?}, of {s:?}"
                    );
                }
            }
            drop((state, command_buffer, queue));
            println!("{name}: two-plane targets at colours 0 and 2 blended with {src:?}, {dst:?}");
        });
    }

    /// A texture of the format is 2D, and one that shaders read is unswizzled, at its make and in
    /// the heap's answer: a function's read takes its alpha from the plane at a 2D image's sites
    /// into the alpha lane. A 2D array is the format's gap; a swizzled one that shaders read is
    /// `TwoPlaneGap::Swizzle` (with render-target usage too); shader-write with swizzle is Metal's refusal.
    #[test]
    fn every_device_refuses_a_read_two_plane_texture_of_another_type_or_swizzle() {
        use crate::{Gap, Refusal, TwoPlaneGap};
        each_device(Label::TwoPlaneRefusals, |name, _, device| {
            let refused = |d: &TextureDescriptor, want: Gap| {
                let gap = |r: &Result<(), crate::Error>| matches!(r, Err(crate::Error::Unsupported(g)) if *g == want);
                let made = device.new_texture_for_views(d).map(|_| ());
                let fit = device.heap_texture_size_and_align(d).map(|_| ());
                assert!(gap(&made), "{name}: {want:?}: made {made:?}");
                assert!(gap(&fit), "{name}: {want:?}: the heap's answer {fit:?}");
            };
            let mut d = TextureDescriptor::new(TextureType::Type2DArray, TWO, SIDE, SIDE);
            d.array_length = 2;
            d.usage = TextureUsage::SHADER_READ;
            refused(
                &d,
                Gap::TextureFormat {
                    pixel_format: TWO,
                    cause: crate::TextureFormatCause::SecondPlane,
                },
            );
            let mut d = TextureDescriptor::new(TextureType::Type2D, TWO, SIDE, SIDE);
            d.usage = TextureUsage::SHADER_READ;
            d.swizzle = TextureSwizzleChannels {
                alpha: TextureSwizzle::Red,
                ..TextureSwizzleChannels::DEFAULT
            };
            let cause = TwoPlaneGap::Swizzle;
            refused(&d, Gap::TwoPlaneUse { cause });
            d.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            refused(&d, Gap::TwoPlaneUse { cause });
            d.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
            let made = device.new_texture_for_views(&d).map(|_| ());
            let metal = Refusal::TextureSwizzleWithWrites;
            let ours = matches!(&made, Err(crate::Error::Refused(r)) if *r == metal);
            assert!(ours, "{name}: swizzled shader-write: {made:?}");
            println!("{name}: a read two-plane texture of another type or swizzle is refused");
        });
    }

    /// No texture or view of `RGB10A8_2P_XR10_sRGB` (551) or `BGRA10_XR_sRGB` (553) is made, so
    /// no texture's word names either: each is held raw, which the runtime makes no texture of,
    /// and the translator's extended-range test reads the formats from 550 to 555 as one range
    /// (`lower::texture::extended_unorm`), which those two lie inside. Nor is a view of either
    /// made of the format it is the `_sRGB` twin of.
    #[test]
    fn every_device_makes_no_texture_or_view_of_the_extended_range_srgb_formats_inside_the_range() {
        use crate::Gap;
        let twins = [
            (TWO, PixelFormat::RGB10A82PXR10SRGB),
            (PixelFormat::BGRA10XR, PixelFormat::BGRA10XRSRGB),
        ];
        each_device(Label::ExtendedRangeSrgbTwins, |name, _, device| {
            for (own, srgb) in twins {
                let mut d = TextureDescriptor::new(TextureType::Type2D, srgb, SIDE, SIDE);
                d.usage = TextureUsage::SHADER_READ;
                let made = device.new_texture_for_views(&d).map(|_| ());
                let gap = matches!(
                    &made,
                    Err(crate::Error::Unsupported(Gap::TextureFormat { pixel_format, .. }))
                        if *pixel_format == srgb
                );
                assert!(gap, "{name}: {srgb:?}: made {made:?}");
                d.pixel_format = own;
                let texture = (device.new_texture_for_views(&d))
                    .unwrap_or_else(|e| panic!("{name}: {own:?}: {e}"));
                let view = (texture.new_texture_view(srgb, TextureType::Type2D, 0..1, 0..1, None))
                    .map(|_| ());
                assert!(
                    view.is_err(),
                    "{name}: a {srgb:?} view of {own:?}: made {view:?}"
                );
            }
            println!("{name}: no texture or view of RGB10A8_2P_XR10_sRGB or BGRA10_XR_sRGB");
        });
    }

    /// A copy between a buffer and a texture of the format at a layout of Metal's 2-byte texels
    /// that its 4-byte colour words do not fill is `TwoPlaneGap::TexelPitch`: rows 2 bytes a texel
    /// apart (Metal's level layout) and a row stride of no whole word; a stride of no whole 2-byte
    /// texel is Metal's own refusal, and the words' rows copy.
    #[test]
    fn every_device_answers_a_two_plane_copy_at_metal_s_texel_pitch_with_its_gap() {
        use crate::{Error, Gap, Refusal, TwoPlaneGap};
        each_device(Label::TwoPlaneTexelPitch, |name, _, device| {
            let (w, h) = (7u32, 3u32);
            let mut d = TextureDescriptor::new(TextureType::Type2D, TWO, w, h);
            d.usage = TextureUsage::SHADER_READ;
            let texture =
                (device.new_texture_for_views(&d)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut buffers = Buffers::new(&device);
            let source = buffers.of(&device, &vec![0x5a; (4 * w * h) as usize]);
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
            // A copy of a region `width` texels wide, its rows `bytes_per_row` apart.
            let mut copy = |width: u32, bytes_per_row: u32| {
                let layout = BufferLayout {
                    offset: 0,
                    bytes_per_row: u64::from(bytes_per_row),
                    bytes_per_image: 0,
                };
                let place = TexturePlace::default();
                blit.copy_from_buffer(&source, layout, [width, h, 1], &texture, place)
            };
            let gap = Gap::TwoPlaneUse {
                cause: TwoPlaneGap::TexelPitch,
            };
            // Metal's level layout of the texture (2 bytes a texel, no whole word), a stride of
            // no whole word, and rows of whole words closer than a region 4 texels wide.
            for (width, bytes_per_row) in [(w, 2 * w), (w, 4 * w + 2), (4, 8)] {
                let copied = copy(width, bytes_per_row);
                let held = matches!(&copied, Err(Error::Unsupported(g)) if *g == gap);
                assert!(
                    held,
                    "{name}: {width} texels, rows {bytes_per_row} apart: {copied:?}"
                );
            }
            let copied = copy(w, 4 * w + 1);
            let metal = matches!(
                &copied,
                Err(Error::Refused(Refusal::BufferCopyLayout { .. }))
            );
            assert!(metal, "{name}: rows {} bytes apart: {copied:?}", 4 * w + 1);
            copy(w, 4 * w).unwrap_or_else(|e| panic!("{name}: the words' rows: {e}"));
            blit.end_encoding();
            run(name, &command_buffer);
            println!("{name}: a two-plane copy at Metal's 2-byte texel pitch is its gap");
        });
    }

    /// A Private target of the format at an extent off every block, 71 by 110, of one level and
    /// one sample, that shaders read: the heap answers its size and alignment, a Private heap
    /// places it at that answer, the device makes it alone, and render pipeline states with it at
    /// colour attachment 0 alone are made, without blending and under premultiplied source-over.
    #[test]
    fn every_device_makes_a_private_two_plane_target_of_an_odd_extent_and_its_states() {
        let Some(groups) = library(&engine_dir().join("color_groups.ll")) else {
            return;
        };
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                groups.function(name).expect("the function"),
            ))
        };
        each_device(Label::TwoPlaneOddTarget, |name, _, device| {
            let mut d = TextureDescriptor::new(TextureType::Type2D, TWO, 71, 110);
            d.usage = TARGET;
            d.storage_mode = StorageMode::Private;
            let fit =
                (device.heap_texture_size_and_align(&d)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let block = (device.take_block(MemoryClass::Private, MemoryClass::Private.block_len()))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(
                fit.size <= MemoryClass::Private.block_len(),
                "{name}: {fit:?}"
            );
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 2))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let heap = HeapRange {
                block: block.id,
                offset: 0,
                len: fit.size,
            };
            let placed = (device.new_heap_texture(&d, Some(1), heap, 0))
                .unwrap_or_else(|e| panic!("{name}: the heap's texture: {e}"));
            let alone =
                (device.new_texture(&d, Some(2))).unwrap_or_else(|e| panic!("{name}: alone: {e}"));
            for blending in [false, true] {
                let mut a = ColorAttachmentDescriptor::new(TWO);
                a.blending_enabled = blending;
                a.source_rgb_blend_factor = BlendFactor::One;
                a.source_alpha_blend_factor = BlendFactor::One;
                a.destination_rgb_blend_factor = BlendFactor::OneMinusSourceAlpha;
                a.destination_alpha_blend_factor = BlendFactor::OneMinusSourceAlpha;
                let mut p = RenderPipelineDescriptor::new(function("cg_cover"));
                p.fragment = Some(function("cg_five"));
                p.color_attachments[0] = Some(a);
                drop(state(&format!("{name}: blending {blending}"), &device, &p));
            }
            drop((placed, alone));
            println!("{name}: a Private 71 by 110 two-plane target and its states are made");
        });
    }

    #[test]
    fn every_device_places_a_two_plane_target_s_alpha_plane_in_its_heap_answer() {
        let Some(reads) = library(&engine_dir().join("fpv_swizzled_reads.ll")) else {
            return;
        };
        each_device(Label::TwoPlaneHeapTarget, |name, _, device| {
            let block = (device.take_block(MemoryClass::Private, MemoryClass::Private.block_len()))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut d = TextureDescriptor::new(TextureType::Type2D, TWO, SIDE, SIDE);
            d.usage = TARGET;
            d.storage_mode = StorageMode::Private;
            let fit =
                (device.heap_texture_size_and_align(&d)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut n = d;
            n.pixel_format = PixelFormat::RGBA8Unorm;
            n.usage = TextureUsage::RENDER_TARGET;
            let next =
                (device.heap_texture_size_and_align(&n)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let at = fit.size.next_multiple_of(next.align);
            let heap = HeapRange {
                block: block.id,
                offset: 0,
                len: at + next.size,
            };
            let target = (device.new_heap_texture(&d, Some(1), heap, 0))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let neighbour = (device.new_heap_texture_for_views(&n, heap, at))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let clear = [0.5, 0.25, 0.75, 0.25];
            let mut p = pass(&[Some(&target)], Some(clear));
            p.color_attachments[1].texture = Some(neighbour.clone());
            p.color_attachments[1].load_action = LoadAction::Clear;
            p.color_attachments[1].clear_color = ClearColor::new(1.0, 0.0, 1.0, 1.0);
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let encoder = (command_buffer.render_command_encoder(&p))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            encoder.end_encoding();
            run(name, &command_buffer);
            let byte = codes(clear.map(|v| through_half(v as f32))).1;
            let plane = plane_bytes(name, &device, &reads, &target);
            assert!(
                plane.iter().all(|&b| u32::from(b) == byte),
                "{name}: the alpha plane's clear, {byte}: {plane:?}"
            );
            // The neighbour's texels, by a blit into a Shared buffer.
            let mut buffers = Buffers::new(&device);
            let row = 4 * SIDE as usize;
            let out = buffers.of(&device, &vec![0; row * SIDE as usize]);
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = command_buffer.blit_command_encoder().expect("an encoder");
            let layout = BufferLayout {
                offset: 0,
                bytes_per_row: row as u64,
                bytes_per_image: 0,
            };
            (blit.copy_from_texture_to_buffer(
                &neighbour,
                TexturePlace::default(),
                [SIDE, SIDE, 1],
                &out,
                layout,
            ))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
            blit.end_encoding();
            run(name, &command_buffer);
            let contents = out.contents().expect("a Shared buffer");
            // SAFETY: the buffer holds the bytes, and its command buffer completed.
            let bytes =
                unsafe { std::slice::from_raw_parts(contents.as_ptr(), row * SIDE as usize) };
            assert!(
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|t| *t == [255, 0, 255, 255]),
                "{name}: the neighbour's clear"
            );
            drop((target, neighbour, command_buffer, queue));
            println!("{name}: a two-plane target's alpha plane lies in its heap answer");
        });
    }

    /// A target placed in a heap over the bytes of an `RGBA8Unorm` render target a pass cleared
    /// (`crate::alias`), of render-target usage alone and with shader-read usage too: unmoved
    /// from its making, its first use, a pass that clears it, moves its own image and its alpha
    /// plane from undefined, each to its own home layout and aspects, which the move names (the
    /// plane's is the attachment feedback layout on a device whose query makes it so,
    /// `Plan::plane_loop`, while the image's is another), and counts both moves; the target
    /// that shaders read then holds the clear's alpha byte in its plane, as a kernel reads it.
    /// Under the validation layer, a plane moved to another home than its own raises a message
    /// where the pass renders it in its own.
    #[test]
    fn every_device_moves_a_two_plane_heap_target_s_planes_each_to_its_own_home() {
        let Some(reads) = library(&engine_dir().join("fpv_swizzled_reads.ll")) else {
            return;
        };
        each_device(Label::TwoPlaneHeapAlias, |name, _, device| {
            let block = (device.take_block(MemoryClass::Private, MemoryClass::Private.block_len()))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 2))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let moves = || device.counters().metrics().heap_moves;
            let clear = [0.5, 0.25, 0.75, 0.25];
            // Each usage's images as its move names them, beside their own homes.
            let mut named = Vec::new();
            for (index, usage) in [(1, TextureUsage::RENDER_TARGET), (2, TARGET)] {
                let what = format!("{name}: {usage:?}");
                let mut d = TextureDescriptor::new(TextureType::Type2D, TWO, SIDE, SIDE);
                d.usage = usage;
                d.storage_mode = StorageMode::Private;
                let fit = (device.heap_texture_size_and_align(&d))
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                let heap = HeapRange {
                    block: block.id,
                    offset: 0,
                    len: fit.size,
                };
                let mut n = d;
                n.pixel_format = PixelFormat::RGBA8Unorm;
                n.usage = TextureUsage::RENDER_TARGET;
                let under = (device.new_heap_texture_for_views(&n, heap, 0))
                    .unwrap_or_else(|e| panic!("{what}: the texture under it: {e}"));
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let encoder = (command_buffer
                    .render_command_encoder(&pass(&[Some(&under)], Some([1.0, 0.0, 1.0, 1.0]))))
                .unwrap_or_else(|e| panic!("{what}: {e}"));
                encoder.end_encoding();
                run(&what, &command_buffer);
                let target = (device.new_heap_texture(&d, Some(index), heap, 0))
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                let place = (target.object().placement()).expect("a heap texture's placement");
                assert!(
                    place.unmoved(),
                    "{what}: placed over another's bytes, unmoved"
                );
                // Each image's own home and aspects: its attachment's, as a pass renders it.
                let own =
                    (target.attachment(0, 0, None, 1)).unwrap_or_else(|e| panic!("{what}: {e}"));
                let plane = (target.plane_attachment(&own))
                    .unwrap_or_else(|e| panic!("{what}: {e}"))
                    .expect("the alpha plane's attachment");
                // Raw (`VkImage`, `VkImageLayout`, `VkImageAspectFlags`): ash's types implement
                // no `Debug` without its `debug` feature.
                let homes =
                    [&own, &plane].map(|a| (a.image.as_raw(), a.home.as_raw(), a.aspects.as_raw()));
                // The form: the loop, under which a plane may be at home in the feedback layout
                // (`Plan::plane_loop`), or, without it, the image's input attachment usage, under
                // which a target's image not read is at home in the general layout.
                println!(
                    "two_plane_heap_alias: {what}: the attachment feedback loop {}, the image's \
                     input attachment usage {}: the image at home in layout {}, its alpha plane \
                     in layout {}",
                    device.core().capabilities.feedback_loop,
                    target.takes_input(),
                    homes[0].1,
                    homes[1].1
                );
                let before = moves();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let encoder = (command_buffer
                    .render_command_encoder(&pass(&[Some(&target)], Some(clear))))
                .unwrap_or_else(|e| panic!("{what}: {e}"));
                encoder.end_encoding();
                run(&what, &command_buffer);
                assert_eq!(moves() - before, 2, "{what}: the moves of its two images");
                assert!(!place.unmoved(), "{what}: moved at its first use");
                if usage.contains(TextureUsage::SHADER_READ) {
                    let byte = codes(clear.map(|v| through_half(v as f32))).1;
                    let bytes = plane_bytes(&what, &device, &reads, &target);
                    assert!(
                        bytes.iter().all(|&b| u32::from(b) == byte),
                        "{what}: the alpha plane's clear, {byte}: {bytes:?}"
                    );
                }
                let moved: Vec<_> = (place.moves().into_iter())
                    .map(|(image, home, aspects)| (image.as_raw(), home.as_raw(), aspects.as_raw()))
                    .collect();
                named.push((what, moved, homes));
                drop((own, plane, target, under, command_buffer));
            }
            // Each usage's run first, so a run under the validation layer shows its messages for
            // both.
            for (what, got, homes) in named {
                assert_eq!(got, homes, "{what}: the move's images, homes and aspects");
            }
            drop(queue);
            (device.release_block(block)).unwrap_or_else(|e| panic!("{name}: {e}"));
            println!("{name}: a two-plane heap target's images each move to their own home");
        });
    }

    /// A pass whose fragment function reads a two-plane target's red, green and blue
    /// (`xrf_fetch_read_rgb`, which writes them into colour 1 with alpha 0.25) through the
    /// attachment feedback loop, on a device whose image format query refuses its alpha plane the
    /// loop's usage (the device tests' stand-in, `Stands::plane_loop_refused`): the plane is at
    /// home where shaders read it, and the pass moves it out and back
    /// ([`Metrics::home_moves`](crate::Metrics::home_moves) 2, and 0 under unified image layouts),
    /// though the colour plane, of the same texture, moved to the feedback layout. A kernel then
    /// reads the target's alpha, each texel the clear's byte.
    #[test]
    fn every_device_moves_a_two_plane_targets_alpha_home_after_a_read_of_its_colour() {
        let Some(groups) = library(&engine_dir().join("color_groups.ll")) else {
            return;
        };
        let Some(fetch) = library(&engine_dir().join("xrf_fetch.ll")) else {
            return;
        };
        let Some(reads) = library(&engine_dir().join("fpv_swizzled_reads.ll")) else {
            return;
        };
        let function = |library: &Library, name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function(&groups, "cg_cover"));
        d.fragment = Some(function(&fetch, "xrf_fetch_read_rgb"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(TWO));
        d.color_attachments[1] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Float));
        let (color, alpha) = codes(CLEAR.map(|v| through_half(v as f32)));
        each_device(Label::TwoPlaneReadHome, |name, _, device| {
            if !device.core().capabilities.feedback_loop {
                println!("two_plane_read_home: {name}: no attachment feedback loop, nothing run");
                return;
            }
            (device.core().stands.plane_loop_refused)
                .store(true, std::sync::atomic::Ordering::Relaxed);
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let state = state(name, &device, &d);
            let two = target(&device, 1);
            assert!(two.looped(), "{name}: a read of its colour takes the loop");
            let out = texture(
                &device,
                PixelFormat::RGBA32Float,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(2).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let encoder = (command_buffer
                .render_command_encoder(&pass(&[Some(&two)], Some(CLEAR))))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
            encoder.end_encoding();
            run(name, &command_buffer);
            let moves = || device.counters().metrics().home_moves;
            let before = moves();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer
                .render_command_encoder(&pass(&[Some(&two), Some(&out)], None)))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
            let draw = |r: Result<(), Error>| r.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            let moved = moves() - before;
            println!("two_plane_read_home: {name}: {moved} moves out of home and back");
            let want = match device.core().capabilities.unified_layouts {
                true => 0,
                false => 2,
            };
            assert_eq!(moved, want, "{name}: the alpha plane's moves out and home");
            for (i, texel) in read(&out, 16).as_chunks::<16>().0.iter().enumerate() {
                let lane =
                    |c: usize| f32::from_le_bytes(texel[4 * c..4 * c + 4].try_into().unwrap());
                for (c, &code) in color.iter().enumerate() {
                    let want = (code as f32 - 384.0) / 510.0;
                    let got = lane(c);
                    assert!(
                        (got - want).abs() <= 1.0 / 510.0,
                        "{name}: texel {i} channel {c}: {got} for {want}"
                    );
                }
                assert_eq!(lane(3), 0.25, "{name}: texel {i}: the function's alpha");
            }
            let bytes = plane_bytes(name, &device, &reads, &two);
            assert!(
                bytes.iter().all(|&byte| u32::from(byte) == alpha),
                "{name}: the alpha plane's bytes, {alpha} each: {bytes:?}"
            );
        });
    }

    /// A Shared buffer of `len` bytes at the start of a block of its own, whose first byte is a
    /// multiple of every linear image's memory alignment.
    fn surface(name: &str, device: &Device, len: u64) -> crate::Buffer {
        let block =
            (device.take_block(MemoryClass::Shared, len)).unwrap_or_else(|e| panic!("{name}: {e}"));
        (device.new_buffer(block.id, 0, len, None)).unwrap_or_else(|e| panic!("{name}: {e}"))
    }

    /// The colour word and alpha byte the surface holds at texel `(x, y)` before any pass: three
    /// codes across the 10-bit range, its top two bits zero, and a byte.
    fn surface_texel(x: u32, y: u32) -> (u32, u8) {
        let code = |a: u32, b: u32, c: u32| (a * x + b * y + c) % 1024;
        let word = (code(97, 31, 5) << 20) | (code(13, 101, 500) << 10) | code(7, 57, 250);
        (word, ((29 * x + 71 * y + 3) % 256) as u8)
    }

    /// The colour words and alpha bytes of the surface `buffer`, its planes at `at` with rows
    /// `rows` apart, texel by texel, row by row.
    fn surface_planes(buffer: &crate::Buffer, at: [u64; 2], rows: [u64; 2]) -> (Vec<u8>, Vec<u8>) {
        let base = buffer.contents().expect("a Shared buffer").as_ptr();
        let row = |plane: usize, y: u32, bytes: usize| {
            let start = (at[plane] + u64::from(y) * rows[plane]) as usize;
            // SAFETY: the buffer is Shared and mapped and holds both planes, and the command
            // buffers that reach it completed.
            unsafe { std::slice::from_raw_parts(base.add(start), bytes) }.to_vec()
        };
        let side = SIDE as usize;
        (
            (0..SIDE).flat_map(|y| row(0, y, 4 * side)).collect(),
            (0..SIDE).flat_map(|y| row(1, y, side)).collect(),
        )
    }

    /// A surface's texture of the format over its buffer (`Buffer::new_ycbcr_texture`), as a
    /// consumer makes one over a `b3a8` surface: its colour words in the first plane and its alpha
    /// bytes in the second, each plane's rows at the device's linear row rounding for its format
    /// (`Device::minimum_linear_texture_alignment`), the second plane at its linear image's memory
    /// alignment, of render-target and shader-read usage. It answers the format; a kernel's read
    /// takes each texel's alpha from the second plane's byte; a pass that clears it, beside an
    /// `RGBA32Float` attachment and a target of the format the device makes, stores Metal's clear
    /// in the buffer's two planes, and a draw over the clear under premultiplied source-over
    /// stores in them Metal's blend, as the render test's targets hold them. Where the device
    /// answers both planes in place (`Buffer::texture_copy_cause` of the format at the first plane
    /// and of `R8Unorm` at the second), nothing is copied; elsewhere the copies are counted
    /// (`Metrics::over_copies`).
    #[test]
    fn every_device_makes_a_surface_s_two_plane_texture_over_its_planes_and_renders_it() {
        use metal2vulkan::metal::format::{YCbCrMatrix, YCbCrRange};
        let Some(groups) = library(&engine_dir().join("color_groups.ll")) else {
            return;
        };
        let Some(reads) = library(&engine_dir().join("fpv_swizzled_reads.ll")) else {
            return;
        };
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                groups.function(name).expect("the function"),
            ))
        };
        let over_attachment = || {
            let mut a = ColorAttachmentDescriptor::new(TWO);
            a.blending_enabled = true;
            a.source_rgb_blend_factor = BlendFactor::One;
            a.source_alpha_blend_factor = BlendFactor::One;
            a.destination_rgb_blend_factor = BlendFactor::OneMinusSourceAlpha;
            a.destination_alpha_blend_factor = BlendFactor::OneMinusSourceAlpha;
            a
        };
        let mut d = RenderPipelineDescriptor::new(function("cg_cover"));
        d.fragment = Some(function("cg_five"));
        d.color_attachments[0] = Some(over_attachment());
        d.color_attachments[1] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Float));
        d.color_attachments[2] = Some(over_attachment());
        let cleared = codes(CLEAR.map(|v| through_half(v as f32)));
        each_device(Label::TwoPlaneSurface, |name, _, device| {
            let state = state(name, &device, &d);
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 2))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let align = |format| {
                (device.minimum_linear_texture_alignment(format))
                    .unwrap_or_else(|e| panic!("{name}: {format:?}: {e}"))
            };
            let rows = [
                u64::from(4 * SIDE).next_multiple_of(align(TWO)),
                u64::from(SIDE).next_multiple_of(align(PixelFormat::R8Unorm)),
            ];
            let mut alpha =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::R8Unorm, SIDE, SIDE);
            alpha.usage = TARGET;
            let memory = device.linear_memory_alignment(&alpha).unwrap_or(4096);
            let colour_end = rows[0] * u64::from(SIDE - 1) + u64::from(4 * SIDE);
            let at = [0, colour_end.next_multiple_of(memory)];
            let buffer = surface(name, &device, at[1] + rows[1] * u64::from(SIDE));
            let texels: Vec<(u32, u8)> = (0..SIDE)
                .flat_map(|y| (0..SIDE).map(move |x| surface_texel(x, y)))
                .collect();
            let base = buffer.contents().expect("a Shared buffer").as_ptr();
            for (i, &(word, byte)) in texels.iter().enumerate() {
                let (x, y) = (i as u64 % u64::from(SIDE), i as u64 / u64::from(SIDE));
                let colour = (at[0] + y * rows[0] + 4 * x) as usize;
                let alpha_at = (at[1] + y * rows[1] + x) as usize;
                // SAFETY: the buffer is Shared and mapped and holds both planes, and no command
                // reaches it yet.
                unsafe {
                    std::ptr::copy_nonoverlapping(word.to_le_bytes().as_ptr(), base.add(colour), 4);
                    *base.add(alpha_at) = byte;
                }
            }
            let mut two = TextureDescriptor::new(TextureType::Type2D, TWO, SIDE, SIDE);
            two.usage = TARGET;
            let answers = [
                buffer.texture_copy_cause(&two, at[0], rows[0]),
                buffer.texture_copy_cause(&alpha, at[1], rows[1]),
            ]
            .map(|answer| answer.unwrap_or_else(|e| panic!("{name}: the answer: {e}")));
            let copies = || device.counters().metrics().over_copies;
            let before = copies();
            let planes = [(at[0], rows[0]), (at[1], rows[1])];
            let conversion = (YCbCrRange::Full, YCbCrMatrix::Bt601);
            let surfaced = (buffer.new_ycbcr_texture(&two, Some(1), planes, conversion))
                .unwrap_or_else(|e| panic!("{name}: a surface's two-plane texture: {e}"));
            assert_eq!(
                surfaced.descriptor().pixel_format,
                TWO,
                "{name}: its format"
            );
            // A kernel's read takes each texel's alpha from the second plane.
            let through = plane_bytes(name, &device, &reads, &surfaced);
            let filled: Vec<u8> = texels.iter().map(|&(_, byte)| byte).collect();
            assert_eq!(
                through, filled,
                "{name}: the alpha plane's bytes through a read"
            );
            // The clear alone.
            let other = target(&device, 2);
            let source = texture(
                &device,
                PixelFormat::RGBA32Float,
                TextureUsage::RENDER_TARGET,
            );
            let colors = [Some(&surfaced), Some(&source), Some(&other)];
            let queue = device.new_command_queue(4).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let encoder = (command_buffer.render_command_encoder(&pass(&colors, Some(CLEAR))))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            encoder.end_encoding();
            run(name, &command_buffer);
            let (words, bytes) = surface_planes(&buffer, at, rows);
            for (i, &byte) in bytes.iter().enumerate() {
                let (color, top) = word(&words, i);
                assert_eq!(top, 0, "{name}: texel {i}: the clear's top bits");
                assert_eq!(
                    (color, u32::from(byte)),
                    cleared,
                    "{name}: texel {i}: the clear in the surface"
                );
            }
            // A draw over the clear.
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = (command_buffer.render_command_encoder(&pass(&colors, None)))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let draw = |r: Result<(), crate::Error>| r.unwrap_or_else(|e| panic!("{name}: {e}"));
            draw(encoder.set_render_pipeline_state(&state));
            draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            run(name, &command_buffer);
            // Colour 1 is `tint.yzwx`, as the function wrote it, and colour 0 `tint`.
            let tints: Vec<[f32; 4]> = (read(&source, 16).as_chunks::<16>().0.iter())
                .map(|t| {
                    let f = |c: usize| f32::from_le_bytes(t[4 * c..4 * c + 4].try_into().unwrap());
                    [f(3), f(0), f(1), f(2)]
                })
                .collect();
            let (words, bytes) = surface_planes(&buffer, at, rows);
            for (i, t) in tints.iter().enumerate() {
                let (color, top) = word(&words, i);
                assert_eq!(top, 0, "{name}: texel {i}: the draw's top bits");
                let got = (color, u32::from(bytes[i]));
                let want = over(*t, cleared);
                assert!(
                    near(got, want),
                    "{name}: texel {i}: {got:?} in the surface, Metal's {want:?}, of {t:?}"
                );
            }
            let copied = copies() - before;
            match answers {
                [None, None] => assert_eq!(copied, 0, "{name}: both planes in place, copies"),
                _ => assert!(
                    copied > 0,
                    "{name}: a plane copied, {answers:?}, no copy counted"
                ),
            }
            drop((state, command_buffer, queue, surfaced));
            println!(
                "{name}: a surface's two-plane texture over its planes: colour {:?}, alpha {:?}, \
                 {copied} copies counted",
                answers[0], answers[1]
            );
        });
    }

    /// A surface's texture of the format over a Shared buffer of its own
    /// (`Buffer::new_ycbcr_texture`), of `usage`, at texture index `index`: its colour words in
    /// the first plane and its alpha bytes in the second, each texel [`surface_texel`]'s, each
    /// plane's rows at the device's linear row rounding for its format, in place where the
    /// device's linear image lies there, or, where `apart`, one rounding past it, which every
    /// device holds in an image of its own (`OverCause::Pitch`, asserted); the second plane at its
    /// linear image's memory alignment. Returns the buffer, texture, plane offsets and pitches.
    fn surface_texture(
        name: &str,
        device: &Device,
        usage: TextureUsage,
        (index, apart): (u32, bool),
    ) -> (crate::Buffer, Texture, [u64; 2], [u64; 2]) {
        use metal2vulkan::metal::format::{YCbCrMatrix, YCbCrRange};
        let align = |format| {
            (device.minimum_linear_texture_alignment(format))
                .unwrap_or_else(|e| panic!("{name}: {format:?}: {e}"))
        };
        let row = |bytes: u32, format| {
            let rounded = u64::from(bytes).next_multiple_of(align(format));
            rounded + u64::from(apart) * align(format)
        };
        let rows = [row(4 * SIDE, TWO), row(SIDE, PixelFormat::R8Unorm)];
        let mut alpha =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::R8Unorm, SIDE, SIDE);
        alpha.usage = usage;
        let memory = device.linear_memory_alignment(&alpha).unwrap_or(4096);
        let colour_end = rows[0] * u64::from(SIDE - 1) + u64::from(4 * SIDE);
        let at = [0, colour_end.next_multiple_of(memory)];
        let buffer = surface(name, device, at[1] + rows[1] * u64::from(SIDE));
        let base = buffer.contents().expect("a Shared buffer").as_ptr();
        for (x, y) in (0..SIDE).flat_map(|y| (0..SIDE).map(move |x| (x, y))) {
            let (word, byte) = surface_texel(x, y);
            let colour = (at[0] + u64::from(y) * rows[0] + 4 * u64::from(x)) as usize;
            let alpha_at = (at[1] + u64::from(y) * rows[1] + u64::from(x)) as usize;
            // SAFETY: the buffer is Shared and mapped and holds both planes, and no command
            // reaches it yet.
            unsafe {
                std::ptr::copy_nonoverlapping(word.to_le_bytes().as_ptr(), base.add(colour), 4);
                *base.add(alpha_at) = byte;
            }
        }
        let mut two = TextureDescriptor::new(TextureType::Type2D, TWO, SIDE, SIDE);
        two.usage = usage;
        let planes = [(at[0], rows[0]), (at[1], rows[1])];
        let conversion = (YCbCrRange::Full, YCbCrMatrix::Bt601);
        let texture = (buffer.new_ycbcr_texture(&two, Some(index), planes, conversion))
            .unwrap_or_else(|e| panic!("{name}: a surface's two-plane texture: {e}"));
        if apart {
            let alpha = (texture.object().alpha_plane()).expect("its alpha plane");
            assert!(
                texture.copied_over().is_some() && alpha.copied_over().is_some(),
                "{name}: a plane one rounding past its pitch is in place"
            );
        }
        (buffer, texture, at, rows)
    }

    /// Whether a function reads a surface's texture of render-target usage alone, its planes in
    /// images of their own where `apart`: where the images are at home in a layout an element
    /// names. In place they are at home in the general layout. An image of its own is there under
    /// unified image layouts, and on a device without the attachment feedback loop, where a colour
    /// target is an input attachment; else it is at home in the attachment layout.
    fn reads_unasked(device: &Device, apart: bool) -> bool {
        let core = device.core();
        !apart || core.capabilities.unified_layouts || !core.capabilities.feedback_loop
    }

    /// The forms of [`surface_texture`]'s planes, each at a texture index of its own: in place
    /// where the device's linear image lies at its pitch, and in an image of its own.
    const FORMS: [(u32, bool); 2] = [(1, false), (2, true)];

    /// A view of a view of a surface's RGB10A8_2P_XR10 texture keeps both planes after the
    /// texture and first view go. A kernel reads the surface's alpha bytes through it. A clear
    /// through it reaches both planes, including where each needs a copy, and where the view
    /// has render-target usage alone, which a kernel reads all the same where [`reads_unasked`].
    #[test]
    fn every_device_reads_and_renders_both_planes_through_a_surface_s_own_format_view() {
        let Some(reads) = library(&engine_dir().join("fpv_swizzled_reads.ll")) else {
            return;
        };
        let filled: Vec<u8> = (0..SIDE)
            .flat_map(|y| (0..SIDE).map(move |x| surface_texel(x, y).1))
            .collect();
        let cleared = codes(CLEAR.map(|v| through_half(v as f32)));
        each_device(Label::TwoPlaneSurfaceView, |name, _, device| {
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 12))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let queue = device.new_command_queue(1).expect("a queue");
            for (usage, base) in [(TARGET, 0), (TextureUsage::RENDER_TARGET, 6)] {
                for (index, apart) in FORMS {
                    let first = base + index;
                    let (buffer, original, at, rows) =
                        surface_texture(name, &device, usage, (first, apart));
                    let view = |texture: &Texture, index| {
                        (texture.new_texture_view(
                            TWO,
                            TextureType::Type2D,
                            0..1,
                            0..1,
                            Some(index),
                        ))
                        .unwrap_or_else(|e| panic!("{name}: view {index}: {e}"))
                    };
                    let parent = view(&original, first + 2);
                    let child = view(&parent, first + 4);
                    let readable =
                        usage.contains(TextureUsage::SHADER_READ) || reads_unasked(&device, apart);
                    assert_eq!(parent.two_plane(), readable, "{name}: the view's element");
                    assert_eq!(child.two_plane(), readable, "{name}: its view's element");
                    drop((original, parent));
                    if readable {
                        assert_eq!(plane_bytes(name, &device, &reads, &child), filled, "{name}");
                    }
                    let command = queue.command_buffer().expect("a command buffer");
                    let clear = pass(&[Some(&child)], Some(CLEAR));
                    let encoder = (command.render_command_encoder(&clear))
                        .unwrap_or_else(|e| panic!("{name}: {e}"));
                    encoder.end_encoding();
                    run(name, &command);
                    let (words, bytes) = surface_planes(&buffer, at, rows);
                    for (i, &byte) in bytes.iter().enumerate() {
                        let (rgb, top) = word(&words, i);
                        assert_eq!(top, 0, "{name}: texel {i}: the clear's top bits");
                        assert_eq!((rgb, u32::from(byte)), cleared, "{name}: texel {i}");
                    }
                    if readable {
                        assert_eq!(plane_bytes(name, &device, &reads, &child), bytes, "{name}");
                    }
                }
            }
        });
    }

    /// A view in another format (`RGBA8Unorm`) of a surface's RGB10A8_2P_XR10 texture, or of its
    /// view in its own format, that shaders read and a pass renders, in each of [`FORMS`], is
    /// still `Gap::TextureView` of `SecondPlane`: it would read one plane of the two.
    #[test]
    fn every_device_refuses_a_surface_s_two_plane_view_in_another_format() {
        use crate::TextureViewKind;
        each_device(Label::TwoPlaneSurfaceViewFormat, |name, _, device| {
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 6))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            for (index, apart) in FORMS {
                let (_buffer, original, _, _) =
                    surface_texture(name, &device, TARGET, (index, apart));
                let own = (original.new_texture_view(
                    TWO,
                    TextureType::Type2D,
                    0..1,
                    0..1,
                    Some(index + 2),
                ))
                .unwrap_or_else(|e| panic!("{name}: the own-format view: {e}"));
                for (what, texture) in [("the texture", &original), ("its own-format view", &own)] {
                    let view = (texture.new_texture_view(
                        PixelFormat::RGBA8Unorm,
                        TextureType::Type2D,
                        0..1,
                        0..1,
                        Some(index + 4),
                    ))
                    .map(|_| ());
                    let second = matches!(
                        &view,
                        Err(Error::Unsupported(Gap::TextureView {
                            kind: TextureViewKind::SecondPlane
                        }))
                    );
                    assert!(second, "{name}: an RGBA8Unorm view of {what}: {view:?}");
                }
            }
            println!("{name}: an RGBA8Unorm view of a surface's two-plane texture is refused");
        });
    }

    /// A surface's texture of the format of render-target usage alone, in each of [`FORMS`]
    /// ([`surface_texture`]), which functions read all the same, as plain Metal's do. It has its
    /// sampled element of set 1 and, of its alpha plane, its element of set 2 where both planes are
    /// at home in a layout an element names ([`reads_unasked`]). A kernel and a fragment function,
    /// each at a slot and through an argument buffer, then read what they read of one made with `ShaderRead` usage too, bit for bit, and
    /// a kernel reads every byte of the alpha plane. It counts among the textures held in two
    /// planes (`Gauges::two_plane_textures`) from the first read an encoder declares of it. Else a
    /// dispatch whose slot reads it is `Refusal::TextureUsageAtSlot`. Under the validation layer, a
    /// job's synchronization validation among it, nothing raises a message.
    #[test]
    fn every_device_reads_both_planes_of_a_surface_s_target_made_without_shader_reads() {
        let Some(reads) = library(&engine_dir().join("fpv_swizzled_reads.ll")) else {
            return;
        };
        let Some(libraries) = Readers::libraries() else {
            return;
        };
        each_device(Label::TwoPlaneSurfaceUnread, |name, _, device| {
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 2))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let _samplers = (device.grant_indices(IndexClass::Sampler, 1, 2))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let readers = Readers::new(name, &device, &libraries, false);
            let planed = || device.counters().gauges().two_plane_textures;
            for (index, apart) in FORMS {
                let usage = TextureUsage::RENDER_TARGET;
                let (buffer, target, ..) = surface_texture(name, &device, usage, (index, apart));
                assert_eq!(planed(), 0, "{name}: {apart}: no read of it declared");
                let read = target.uses().contains(TextureUsage::SHADER_READ);
                if !reads_unasked(&device, apart) {
                    assert!(!read, "{name}: a copy at home in the attachment layout");
                    let answers = readers.encode(name, &device, &target).answers;
                    for slot in [&answers[0], &answers[2]] {
                        let refused = matches!(
                            slot,
                            Err(Error::Refused(Refusal::TextureUsageAtSlot { index: 0, .. }))
                        );
                        assert!(refused, "{name}: a read at a slot: {slot:?}");
                    }
                    println!("{name}: a surface's copied target is refused at a slot");
                    continue;
                }
                assert!(read, "{name}: {apart}: no function reads it");
                let got = readers.read(name, &device, &target);
                assert_eq!(planed(), 1, "{name}: {apart}: a read of it declared");
                let bytes = plane_bytes(name, &device, &reads, &target);
                let want: Vec<u8> = (0..SIDE)
                    .flat_map(|y| (0..SIDE).map(move |x| surface_texel(x, y).1))
                    .collect();
                assert_eq!(bytes, want, "{name}: {apart}: the alpha plane");
                drop((target, buffer));
                let (_asked, asked, ..) = surface_texture(name, &device, TARGET, (index, apart));
                let want = readers.read(name, &device, &asked);
                let bits = |read: [[f32; 4]; 4]| read.map(|texel| texel.map(f32::to_bits));
                assert_eq!(bits(got), bits(want), "{name}: {got:?} for {want:?}");
                println!(
                    "{name}: a surface's target, planes apart from their pitch {apart}, read as \
                     one of ShaderRead usage: {got:?}"
                );
            }
        });
    }

    /// `exf_fetch_blend` averages the loaded texel with `(position.xy, 1, -0.5)`.
    /// A draw into a surface's texture fetches both planes: through the attachment feedback loop
    /// where the device has it and both planes' images took its usage, else in place where the pass
    /// can use both as input attachments. Check both row pitches, including the surface whose images
    /// require copies.
    #[test]
    fn every_device_fetches_a_surface_s_two_plane_alpha() {
        let Some(groups) = library(&engine_dir().join("color_groups.ll")) else {
            return;
        };
        let Some(blend) = library(&engine_dir().join("exf_fetch_blend.ll")) else {
            return;
        };
        let function = |library: &Library, name| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function(&groups, "cg_cover"));
        d.fragment = Some(function(&blend, "exf_fetch_blend"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(TWO));
        each_device(Label::TwoPlaneSurfaceFetch, |name, _, device| {
            let looped = device.core().capabilities.feedback_loop;
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 2))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let queue = device.new_command_queue(1).expect("a queue");
            for form in FORMS {
                let (buffer, surfaced, at, rows) =
                    surface_texture(name, &device, TextureUsage::RENDER_TARGET, form);
                let alpha = surfaced.object().alpha_plane().expect("its alpha plane");
                // Exercise alpha at both binding 1 and the last input binding, 3.
                let mut descriptor = d.clone();
                let mut extra = Vec::new();
                if form.1 {
                    for pf in [PixelFormat::RGBA16Float, PixelFormat::R32Float] {
                        descriptor.color_attachments[1 + extra.len()] =
                            Some(ColorAttachmentDescriptor::new(pf));
                        extra.push(texture(&device, pf, TextureUsage::RENDER_TARGET));
                    }
                }
                let state = state(name, &device, &descriptor);
                let inputs = !looped
                    && surfaced.takes_input()
                    && alpha.takes_input()
                    && extra.iter().all(|t| t.takes_input());
                let fetches = inputs || (looped && surfaced.looped() && alpha.looped());
                let mut colors = vec![Some(&surfaced)];
                colors.extend(extra.iter().map(Some));
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass(&colors, None)))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                (encoder.set_render_pipeline_state(&state))
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                let drew = encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0);
                if fetches {
                    drew.unwrap_or_else(|e| panic!("{name}: {form:?}: fetch: {e}"));
                } else {
                    assert!(
                        matches!(
                            drew,
                            Err(Error::Unsupported(Gap::Draw {
                                kind: DrawKind::FetchedAttachment
                            }))
                        ),
                        "{name}: {form:?}: a fetch without the loop or two inputs: {drew:?}"
                    );
                }
                encoder.end_encoding();
                run(name, &command_buffer);
                let (words, bytes) = surface_planes(&buffer, at, rows);
                for (i, &byte) in bytes.iter().enumerate() {
                    let (x, y) = (i as u32 % SIDE, i as u32 / SIDE);
                    let (initial, a) = surface_texel(x, y);
                    let (d, _) = word(&initial.to_le_bytes(), 0);
                    let (color, top) = word(&words, i);
                    assert_eq!(top, 0, "{name}: {form:?}: high bits at ({x}, {y})");
                    let got = (color, u32::from(byte));
                    if fetches {
                        let [r, g, b] = d.map(|c| (c as f32 - 384.0) / 510.0);
                        let want = codes([
                            (x as f32 + 0.5 + r) * 0.5,
                            (y as f32 + 0.5 + g) * 0.5,
                            (1.0 + b) * 0.5,
                            (f32::from(a) / 255.0 - 0.5) * 0.5,
                        ]);
                        assert!(
                            near(got, want),
                            "{name}: {form:?}: ({x}, {y}): {got:?} vs {want:?}"
                        );
                    } else {
                        assert_eq!(got, (d, u32::from(a)), "{name}: {form:?}: ({x}, {y})");
                    }
                }
                println!(
                    "two_plane_surface_fetch: {name}: {form:?}: fetched {fetches}, through its own \
                     inputs {inputs}, both planes checked"
                );
                drop((command_buffer, surfaced, buffer));
            }
            drop(queue);
        });
    }

    /// A surface's texture takes one element of set 2 past the textures for its alpha plane's
    /// fetches and keeps it for its life. With every one taken a texture gets none, and its draw is
    /// refused; it gets one once another goes back.
    #[test]
    fn every_device_gives_a_surface_s_alpha_plane_a_fetch_element_while_one_is_free() {
        use crate::floor::PLANE_FETCHES;
        use ash::vk;
        let null = (
            vk::ImageView::null(),
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        each_device(Label::TwoPlaneSurfaceFetchElements, |name, _, device| {
            let (core, all) = (device.core(), PLANE_FETCHES as usize);
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 2))
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let made = |form| surface_texture(name, &device, TextureUsage::RENDER_TARGET, form);
            let (_first_buffer, first, ..) = made(FORMS[1]);
            let alpha = first.object().alpha_plane().expect("its alpha plane");
            if !alpha.looped() {
                assert_eq!(
                    ok(name, first.object().ensure_plane_fetch()),
                    None,
                    "{name}"
                );
                println!("{name}: no feedback usage: no element taken");
                return;
            }
            assert_eq!(core.arrays.free_plane_fetches(), all, "{name}: none taken");
            let element = ok(name, first.object().ensure_plane_fetch()).expect("an element");
            let again = ok(name, first.object().ensure_plane_fetch());
            assert_eq!(again, Some(element), "{name}: kept");
            assert_eq!(first.object().plane_fetch(), element, "{name}");
            let held: Vec<u32> = std::iter::from_fn(|| {
                // SAFETY: a null descriptor, which no work reads.
                let placed =
                    unsafe { (core.arrays).place_plane_fetch(&core.device, &core.counters, null) };
                ok(name, placed)
            })
            .collect();
            assert_eq!(held.len(), all - 1, "{name}: every other element");
            let (_second_buffer, second, ..) = made(FORMS[0]);
            assert_eq!(
                ok(name, second.object().ensure_plane_fetch()),
                None,
                "{name}: all taken"
            );
            assert_eq!(second.object().plane_fetch(), 0, "{name}");
            drop(first);
            let gone = std::time::Instant::now();
            while core.arrays.free_plane_fetches() == 0 {
                assert!(
                    gone.elapsed().as_secs() < 10,
                    "{name}: the element never went back"
                );
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            if second
                .object()
                .alpha_plane()
                .expect("its alpha plane")
                .looped()
            {
                let taken = ok(name, second.object().ensure_plane_fetch());
                assert_eq!(taken, Some(element), "{name}: the element given back");
            }
            drop(second);
            for element in held {
                // SAFETY: the element was placed above and no work reads it.
                unsafe { core.arrays.vacate_plane_fetch(&core.device, element) };
            }
            println!("{name}: {all} elements, each taken once and given back");
        });
    }

    fn ok<T>(name: &str, result: Result<T, Error>) -> T {
        result.unwrap_or_else(|e| panic!("{name}: {e}"))
    }
}
