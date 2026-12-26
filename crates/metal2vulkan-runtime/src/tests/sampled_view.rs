//! Which texture has a sampled view: a `read_write` texture a function loads from an argument
//! buffer answers `get_num_mip_levels` with the level count of the sampled view at its element
//! (the translator's `HeapPlan::levels`), so every texture such a member may hold must have one.
//! Metal's unknown usage is every usage ([`checked`]), and a texture of `ShaderRead` usage asks
//! the format query for the sampled image (`metal::format::texture_usages`): a format the device
//! does not sample is refused at the texture's making ([`form`], which a view of another format
//! takes too), and a texture that is made has its sampled view (`Plan::sampled`). A texture of
//! `ShaderWrite` usage alone is made without one, which is why the translator refuses the level
//! count of a `write` member.
//!
//! The lock: on the `lavapipe` profile, an `R32Uint` texture of `ShaderRead | ShaderWrite` usage,
//! and one of unknown usage, is planned with its sampled view. With `R32_UINT`'s optimal tiling
//! stripped of `VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT`, each is `Gap::TextureFormat` of
//! `TextureFormatCause::FormatQuery`, and one of `ShaderWrite` usage alone is planned without a
//! sampled view.
//!
//! A render target alone over a buffer in place, which a function may read all the same
//! (`crate::away`), has the sampled usage in its linear image where the device's query makes the
//! image with it (`Plan::linear_samples`), and never loses its place to it: an image that would
//! not lie as the buffer's bytes do with it is made without it ([`fit_linear`]); and under a
//! device cfg, on every device of the cfg's kind, for each colour format of several widths and
//! two extents, with the attachment feedback loop and without, the image with the usage has the
//! memory requirements and the layout of the image without it.

use super::listed_tests::profile;
use super::{
    checked, fit_linear, form, own_checks, same_components, sampled_view_usage, texel_shape, Bind,
    Unmade,
};
use crate::counters::OverCause;
use crate::{
    Error, Gap, PixelFormat, Refusal, TextureDescriptor, TextureFormatCause, TextureSwizzle,
    TextureSwizzleChannels, TextureType, TextureUsage,
};
use metal2vulkan::device::{Device, DeviceDescription, DeviceProfile};

/// `description` edited so `R32_UINT`'s optimal tiling lacks
/// `VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT`, which it has (asserted), and the translator's profile
/// of it.
fn unsampled(description: &DeviceDescription) -> DeviceProfile {
    let sampled = metal2vulkan::vk::FormatFeatureFlags2::SAMPLED_IMAGE;
    let mut edited = description.clone();
    let format = metal2vulkan::vk::Format::R32_UINT;
    let properties = (edited.formats.formats.get_mut(&format))
        .unwrap_or_else(|| panic!("{format:?}: no properties"));
    assert!(
        properties.optimal_tiling.contains(sampled),
        "{format:?}: its optimal tiling does not sample"
    );
    properties.optimal_tiling = properties.optimal_tiling.difference(sampled);
    let device = Device::from_queries(edited).unwrap_or_else(|e| panic!("edited: {e}"));
    device.profile().clone()
}

/// An `R32Uint` 2D array texture of 2 slices and 3 levels, made with `usage`.
fn descriptor(usage: TextureUsage) -> TextureDescriptor {
    let mut d = TextureDescriptor::new(TextureType::Type2DArray, PixelFormat::R32Uint, 4, 4);
    d.array_length = 2;
    d.mipmap_level_count = 3;
    d.usage = usage;
    d
}

#[test]
fn a_shader_read_texture_the_device_does_not_sample_is_refused_at_its_making() {
    let (description, sampling) = profile("lavapipe");
    let unsampling = unsampled(&description);
    for (what, usage) in [
        (
            "read and write",
            TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE,
        ),
        ("unknown", TextureUsage::empty()),
    ] {
        let d = descriptor(usage);
        let (_, taken) = checked(&d).expect("a texture");
        assert!(
            taken.contains(TextureUsage::SHADER_READ),
            "{what}: takes {taken:?}"
        );
        let plan = form(&sampling, &d, taken).unwrap_or_else(|e| panic!("{what}: {e}"));
        assert!(
            plan.read && plan.sampled.is_some(),
            "{what}: no sampled view"
        );
        match form(&unsampling, &d, taken) {
            Err(Error::Unsupported(Gap::TextureFormat {
                pixel_format: PixelFormat::R32Uint,
                cause: TextureFormatCause::FormatQuery,
            })) => {}
            Err(other) => panic!("{what}: refused as {other:?}"),
            Ok(_) => panic!("{what}: made where the device does not sample R32_UINT"),
        }
    }
    // A texture of shader writes alone, which a `write` member may hold, is made without one.
    let d = descriptor(TextureUsage::SHADER_WRITE);
    let (_, taken) = checked(&d).expect("a texture");
    let plan = form(&unsampling, &d, taken).unwrap_or_else(|e| panic!("write: {e}"));
    assert!(
        !plan.read && plan.sampled.is_none(),
        "write: a sampled view"
    );
}

/// Metal accepts `RenderTarget` on a block-compressed texture. Neither an explicit bit nor
/// one taken for unknown usage should prevent a device from sampling its blocks.
#[test]
fn a_compressed_texture_with_render_target_usage_keeps_its_sampled_view() {
    use ash::vk::{ImageLayout, ImageUsageFlags as U};
    let (_, sampling) = profile("lavapipe");
    for usage in [
        TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET,
        TextureUsage::empty(),
    ] {
        let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::BC1RGBA, 8, 8);
        d.usage = usage;
        let (_, taken) = checked(&d).expect("a texture");
        let plan = form(&sampling, &d, taken).unwrap_or_else(|e| panic!("{usage:?}: {e}"));
        assert!(plan.read && plan.sampled.is_some());
        assert!(plan.usage == (U::SAMPLED | U::TRANSFER_SRC | U::TRANSFER_DST));
        assert!(plan.home == ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        assert!(plan.attachment_word.is_none());
    }
}

/// A linear image that lies in its buffer only without the sampled usage is made without it, in
/// place, whichever other usages of its own it is asked with; one that lies there with it keeps it.
#[test]
fn a_linear_render_target_stays_in_place_without_the_sampled_usage_where_it_would_not_with_it() {
    use ash::vk::{DeviceMemory, ImageUsageFlags as U};
    let (_, profile) = profile("lavapipe");
    let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::BGRA8Unorm, 8, 8);
    d.usage = TextureUsage::RENDER_TARGET;
    let (_, taken) = checked(&d).expect("a texture");
    let bind = || Bind::InPlace {
        memory: DeviceMemory::null(),
        base: 0,
        memory_types: 1,
        handle: None,
        block_len: 4096,
        at: 0,
        bytes_per_row: 256,
        reach: None,
        dma_buf: None,
    };
    for (looped, inputs) in [(false, false), (true, false), (false, true)] {
        for fits in [true, false] {
            let mut plan = form(&profile, &d, taken).unwrap_or_else(|e| panic!("{e}"));
            assert!(
                !plan.read && plan.sampled.is_some(),
                "a render target alone"
            );
            // As `planned` has it, for the draws that read their own pass's attachment.
            plan.usage |= U::SAMPLED;
            (plan.linear_samples, plan.linear_loop, plan.linear_inputs) = (true, looped, inputs);
            let made = fit_linear(&mut plan, bind(), |plan, _| {
                let usage = plan.linear_usage();
                match usage.contains(U::SAMPLED) && !fits {
                    true => Err(Unmade::Unfit(OverCause::Pitch)),
                    false => Ok(usage),
                }
            });
            let Ok(usage) = made else {
                panic!("looped {looped}, inputs {inputs}: not in place");
            };
            assert!(usage.contains(U::COLOR_ATTACHMENT));
            assert_eq!(
                usage.contains(U::SAMPLED),
                fits,
                "looped {looped}, inputs {inputs}"
            );
            assert_eq!(
                plan.linear_samples, fits,
                "looped {looped}, inputs {inputs}"
            );
        }
    }
}

const fn swz([red, green, blue, alpha]: [TextureSwizzle; 4]) -> TextureSwizzleChannels {
    TextureSwizzleChannels {
        red,
        green,
        blue,
        alpha,
    }
}

#[test]
fn swizzled_render_target_passes_own_checks_while_shader_write_stays_refused() {
    use TextureSwizzle::{One, Red};
    use TextureUsage as U;
    let swizzle = swz([Red, Red, Red, One]);
    let desc = |ty, pf, height, usage| {
        let mut d = TextureDescriptor::new(ty, pf, 64, height);
        d.usage = usage;
        d.swizzle = swizzle;
        d
    };
    let r8 = |usage| own_checks(&desc(TextureType::Type2D, PixelFormat::R8Unorm, 64, usage));
    fn refused<T>(res: Result<T, Error>) -> bool {
        matches!(res, Err(Error::Refused(Refusal::TextureSwizzleWithWrites)))
    }

    assert_eq!(
        r8(U::SHADER_READ | U::RENDER_TARGET).unwrap().1,
        U::SHADER_READ | U::RENDER_TARGET
    );
    assert_eq!(r8(U::RENDER_TARGET).unwrap().1, U::RENDER_TARGET);
    // Metal's unknown usage states no write, and is every usage.
    assert_eq!(
        r8(U::empty()).unwrap().1,
        U::SHADER_READ | U::SHADER_WRITE | U::RENDER_TARGET | U::PIXEL_FORMAT_VIEW
    );
    for denied_usage in [
        U::SHADER_WRITE,
        U::SHADER_READ | U::SHADER_WRITE,
        U::SHADER_READ | U::RENDER_TARGET | U::SHADER_WRITE,
        U::SHADER_READ | U::RENDER_TARGET | U::BLOCK_WRITES_ONLY,
    ] {
        assert!(refused(r8(denied_usage)), "{denied_usage:?}");
    }
    for denied_tb in [U::RENDER_TARGET, U::SHADER_WRITE] {
        let tb = texel_shape(&desc(
            TextureType::TextureBuffer,
            PixelFormat::R32Uint,
            1,
            denied_tb,
        ));
        assert!(refused(tb), "texture buffer {denied_tb:?}");
    }
}

#[test]
fn sampled_view_usage_strips_restricted_bits_and_never_exceeds_made_usage() {
    use ash::vk::{ComponentMapping as M, ComponentSwizzle as C, ImageUsageFlags as U};
    let cm = |[r, g, b, a]: [C; 4]| M { r, g, b, a };
    let (i0, i1) = (M::default(), cm([C::R, C::G, C::B, C::A]));
    let sw = cm([C::R, C::R, C::R, C::ONE]);
    let bad = U::COLOR_ATTACHMENT | U::DEPTH_STENCIL_ATTACHMENT | U::INPUT_ATTACHMENT | U::STORAGE;
    let (ca, s) = (U::COLOR_ATTACHMENT, U::SAMPLED);
    let xf = U::TRANSFER_SRC | U::TRANSFER_DST;
    let (ro, ns, nl, af) = (xf | s, xf | ca, xf | s | ca, xf | s | U::STORAGE);
    let (rt, sc) = (nl | U::INPUT_ATTACHMENT, s | ca);
    let lp = s | U::ATTACHMENT_FEEDBACK_LOOP_EXT;
    let fb = rt | U::ATTACHMENT_FEEDBACK_LOOP_EXT | U::STORAGE;
    let raw = |u: Option<U>| u.map(U::as_raw);
    let chk = |m, o, c, w| assert_eq!(raw(sampled_view_usage(m, o, c)), raw(w));
    let _ = [(rt, i0), (rt, i1), (ro, sw), (af, i0)].map(|(m, c)| chk(m, None, c, None));
    let _ = [(rt, sw), (af, sw)].map(|(m, c)| chk(m, None, c, Some(s)));
    let s1 = [(fb, sc, sw), (nl, lp, sw), (nl, lp | ca, sw), (nl, lp, i0)];
    let _ = s1.map(|(m, o, c)| chk(m, Some(o), c, Some(s)));
    chk(fb, None, sw, Some(lp));
    chk(fb, Some(sc), i0, Some(sc));
    for m in [nl, ns, af, fb] {
        for o in [None, Some(s), Some(lp), Some(lp | sc), Some(ca)] {
            for (is_sw, c) in [(false, i0), (true, sw)] {
                let got = sampled_view_usage(m, o, c);
                assert!(m != ns || got.is_none());
                if let Some(vu) = got {
                    let ok = vu.contains(s) && (vu & !m).is_empty();
                    assert!(ok && (!is_sw || !vu.intersects(bad)));
                }
            }
        }
    }
}

#[test]
fn render_target_only_linear_plan_and_swizzled_natural_components() {
    use ash::vk::{ComponentSwizzle as C, ImageUsageFlags as U};
    use PixelFormat::{A8Unorm as A8, R8Unorm as R8, RGBA8Unorm as RGBA};
    use TextureSwizzle::{Alpha as A, Blue as B, Green as G, One, Red as R, Zero as Z};
    let (_, samp) = profile("lavapipe");
    let mk = |pf, u, sw| {
        let mut d = TextureDescriptor::new(TextureType::Type2D, pf, 8, 8);
        (d.usage, d.swizzle) = (u, sw);
        form(&samp, &d, checked(&d).unwrap().1).unwrap()
    };
    let (rt, def) = (TextureUsage::RENDER_TARGET, TextureSwizzleChannels::DEFAULT);
    let (rw, lin) = (TextureUsage::SHADER_READ | rt, mk(RGBA, rt, def));
    let lm = lin.linear_usage();
    let sh = U::SAMPLED | U::TRANSFER_DST | U::STORAGE;
    assert!(!lin.read && lin.sampled.is_some() && !lin.swizzled_sampled());
    assert!(!lm.contains(U::SAMPLED) && lm.contains(U::COLOR_ATTACHMENT));
    assert!(sampled_view_usage(lm, None, lin.sampled.unwrap().0.into()).is_none());
    assert!(sampled_view_usage(sh, None, lin.natural.into()).is_none());
    for sw in [def, swz([R, G, B, A])] {
        for pf in [RGBA, R8, A8] {
            let p = mk(pf, rw, sw);
            let sampled = p.sampled.unwrap().0.into();
            assert!(!p.swizzled_sampled() && same_components(sampled, p.natural.into()));
        }
    }
    let r8 = mk(R8, rw, swz([R, Z, Z, One]));
    let rs = ash::vk::ComponentMapping::from(r8.sampled.unwrap().0);
    assert!(!r8.swizzled_sampled() && !mk(R8, rw, swz([R, G, B, One])).swizzled_sampled());
    assert!(same_components(r8.natural.into(), Default::default()));
    assert!([rs.r, rs.g, rs.b, rs.a] == [C::IDENTITY, C::ZERO, C::ZERO, C::ONE]);
    assert!(mk(R8, rw, swz([R, R, R, One])).swizzled_sampled());
    assert!(mk(RGBA, rw, swz([R, Z, Z, One])).swizzled_sampled());
    let a8 = mk(A8, rw, swz([A, A, A, One]));
    assert!(a8.swizzled_sampled());
    let sfb = U::SAMPLED | U::ATTACHMENT_FEEDBACK_LOOP_EXT;
    if !same_components(a8.natural.into(), Default::default()) {
        let got = sampled_view_usage(
            sfb | U::COLOR_ATTACHMENT | U::STORAGE,
            None,
            a8.natural.into(),
        );
        assert_eq!(got.map(U::as_raw), Some(sfb.as_raw()));
    }
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use super::swz;
    use crate::floor::{ATTACHMENT_READ_EXTENSIONS, FETCH_ELEMENTS, TILE_IMAGE_EXTENSIONS};
    use crate::tests::command::on_device::{each_device, each_device_with, ran, within};
    use crate::tests::draw::on_device::*;
    use crate::tests::skips::skipped;
    use crate::tests::surface::on_device::linear_answer;
    use crate::texture::TextureObject;
    use crate::OverCause;
    use crate::TextureSwizzle::{Alpha as A, Blue as B, Green as G, One, Red as R, Zero as Z};
    use crate::{
        BlitOption, Buffer, BufferLayout, ClearColor, ColorAttachmentDescriptor, CommandQueue as Q,
        Device, DeviceOptions, DrawKind, Error, FunctionDescriptor, Gap, IndexClass, Library,
        LoadAction, MemoryClass, PixelFormat as Pf, PrimitiveType, Refusal,
        RenderCommandEncoder as Enc, RenderPassDescriptor as Rp, RenderPipelineDescriptor,
        RenderPipelineState as Pipe, ScissorRect, StageSource, StorageMode, Texture,
        TextureBytesCause, TextureDescriptor, TexturePlace, TextureSwizzleChannels as Swz,
        TextureType, TextureUsage as Usg,
    };
    use metal2vulkan_devtools::llvm_assemble_text;
    use std::cell::Cell;
    use Pf::{R8Unorm as R8, RGBA8Unorm as RGBA, RGBA8UnormSRGB as SRGB};

    const DEF: Swz = Swz::DEFAULT;
    type Vb = (Buffer, Buffer);
    struct Env<'a> {
        name: &'a str,
        device: &'a Device,
        queue: Q,
        _buffers: Buffers,
        tri: Vb,
        full: Vb,
        sampled: Pipe,
        next_id: Cell<u32>,
    }

    impl<'a> Env<'a> {
        fn new(name: &'a str, device: &'a Device, lib: &Library) -> Self {
            device.grant_indices(IndexClass::Texture, 4096, 20).unwrap();
            device.grant_indices(IndexClass::Sampler, 1, 4).unwrap();
            let c: fn(&_) -> _ = |_| Ok(vec![CONSTEXPR]);
            let sampled = device
                .new_render_pipeline_state(&descriptor(lib, "sampled_fragment", RGBA), c)
                .expect(name);
            let mut buffers = Buffers::new(device);
            let tri = vertices(device, &mut buffers);
            let f0 = buffers.of(device, &floats(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]));
            let full = (f0, buffers.of(device, &floats(&[0.0; 12])));
            let queue = device.new_command_queue(4).expect(name);
            Env {
                name,
                device,
                queue,
                _buffers: buffers,
                tri,
                full,
                sampled,
                next_id: Cell::new(4096),
            }
        }
        fn ok<T>(&self, r: Result<T, Error>) -> T {
            r.unwrap_or_else(|e| panic!("{}: {e}", self.name))
        }
        fn id(&self) -> Option<u32> {
            Some(self.next_id.replace(self.next_id.get() + 1))
        }
        fn tex(&self, pf: Pf, u: Usg, sw: Swz, over: Option<(&Buffer, u64)>) -> Texture {
            let mut d = TextureDescriptor::new(TextureType::Type2D, pf, SIDE, SIDE);
            (d.usage, d.storage_mode, d.swizzle) = (u, StorageMode::Shared, sw);
            match over {
                Some((b, p)) => self.ok(b.new_texture(&d, self.id(), 0, p)),
                None => self.ok(self.device.new_texture(&d, self.id())),
            }
        }
        fn lin_buf(&self) -> (Buffer, u64) {
            let al = self.device.minimum_linear_texture_alignment(RGBA);
            let al = self.ok(al).max(1);
            let (p, at) = ((u64::from(SIDE) * 4).next_multiple_of(al), 65_536u64);
            let len = u64::from(SIDE) * p + at;
            let blk = self.ok(self.device.take_block(MemoryClass::Shared, at + len));
            (self.ok(self.device.new_buffer(blk.id, at, len, None)), p)
        }
        fn no_input(&self) -> Option<(Buffer, u64, Texture)> {
            let flag = &self.device.core().stands.linear_inputs_refused;
            flag.store(true, std::sync::atomic::Ordering::Relaxed);
            let (buf, p) = self.lin_buf();
            let mut d = TextureDescriptor::new(TextureType::Type2D, RGBA, SIDE, SIDE);
            (d.usage, d.storage_mode) = (Usg::RENDER_TARGET, StorageMode::Shared);
            match buf.new_texture_in_place(&d, self.id(), 0, p) {
                Ok(t) => Some((buf, p, t)),
                Err(Error::Refused(Refusal::TextureNotInPlace { .. })) => None,
                Err(e) => panic!("{}: {e:?}", self.name),
            }
        }
        fn view(&self, t: &Texture, pf: Pf, sw: Swz) -> Texture {
            let ty = TextureType::Type2D;
            self.ok(t.new_texture_view_with_swizzle(pf, ty, 0..1, 0..1, sw, self.id()))
        }
        fn encode(&self, rp: &Rp, pb: Option<(&Pipe, &Vb)>, f: impl FnOnce(&mut Enc)) {
            let cb = self.queue.command_buffer().expect("cb");
            let mut e = self.ok(cb.render_command_encoder(rp));
            if let Some((p, vb)) = pb {
                self.ok(e.set_render_pipeline_state(p));
                self.ok(e.set_vertex_buffer(Some(&vb.0), 0, 0));
                self.ok(e.set_vertex_buffer(Some(&vb.1), 0, 1));
            }
            f(&mut e);
            e.end_encoding();
            ran(self.name, &cb);
        }
        fn sample(&self, src: &Texture) -> Vec<u8> {
            let out = target(self.device, RGBA, Usg::RENDER_TARGET);
            self.encode(&pass(&out, None), Some((&self.sampled, &self.tri)), |e| {
                self.ok(e.set_fragment_texture(Some(src), 0));
                self.ok(e.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0));
            });
            read(&out, 4)
        }
        fn draw(&self, p: &Pipe, slot: usize, target: &Texture, t0: Option<&Texture>, lp: bool) {
            let (b, mut rp) = (self.device.counters().metrics(), Rp::default());
            let n = if t0.is_some() { 1 } else { 2 };
            let mut a = pass(target, None).color_attachments[0].clone();
            a.load_action = [LoadAction::Clear, LoadAction::Load][n & 1];
            a.clear_color = ClearColor::new(0.2353, 0.3922, 0.7059, 0.7843);
            rp.color_attachments[slot] = a;
            self.encode(&rp, Some((p, &self.full)), |e| {
                if let Some(t) = t0 {
                    self.ok(e.set_fragment_texture(Some(t), 0));
                }
                for _ in 0..n {
                    self.ok(e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                }
            });
            let m = self.device.counters().metrics();
            assert_eq!(m.attachment_in_place_reads - b.attachment_in_place_reads, 0);
            let dl = m.attachment_loop_reads - b.attachment_loop_reads;
            let dc = m.attachment_read_copies - b.attachment_read_copies;
            assert_eq!((dl, dc), if lp { (n as u64, 0) } else { (0, 1) });
        }
    }

    fn fetch_libs() -> (Library, Library) {
        let v = examples();
        let air = concat!(
            "target datalayout = \"e-p:64:64-i1:8:8-i8:8-i16:16-i32:32-i64:64-v128:128:128\"\n",
            "target triple = \"air64_v28-apple-macosx26.0.0\"\ndefine <4 x float> @fetch_add(<4 x float> %c) memory(none) {\n",
            "  %o = fadd <4 x float> %c, <float 0.25, float 0.125, float 0.0, float 0.0>\n  ret <4 x float> %o\n}\n",
            "!air.fragment = !{!0}\n!air.version = !{!5}\n!air.language_version = !{!6}\n!air.compile_options = !{!7}\n!0 = !{ptr @fetch_add, !1, !3}\n",
            "!1 = !{!2}\n!2 = !{!\"air.render_target\", i32 4, i32 0, !\"air.arg_type_name\", !\"float4\"}\n!3 = !{!4}\n",
            "!4 = !{i32 0, !\"air.render_target\", i32 4, !\"air.arg_type_name\", !\"float4\", !\"air.arg_name\", !\"c\"}\n",
            "!5 = !{i32 2, i32 8, i32 0}\n!6 = !{!\"Metal\", i32 4, i32 0, i32 0}\n!7 = !{!\"air.compile.framebuffer_fetch_enable\"}",
        );
        (
            v,
            Library::from_air(&llvm_assemble_text(air)).expect("fetch_add"),
        )
    }

    fn fdesc(v: &Library, f: &Library, pf: Pf) -> RenderPipelineDescriptor {
        let mut d = descriptor(v, "colored_fragment", pf);
        d.color_attachments[0] = None;
        d.color_attachments[4] = Some(ColorAttachmentDescriptor::new(pf));
        let fun = FunctionDescriptor::new(f.function("fetch_add").unwrap());
        d.fragment = Some(StageSource::Function(fun));
        d
    }

    fn near(got: &[u8], want: &[u8]) {
        let ok = |(&g, &w)| (i16::from(g) - i16::from(w)).abs() <= 1;
        assert!(got.len() == want.len() && got.iter().zip(want).all(ok));
    }

    #[test]
    fn every_device_renders_into_and_samples_a_swizzled_render_target() {
        let lib = examples();
        let r8_d = descriptor(&lib, "colored_fragment", R8);
        each_device(|name, _, dev| {
            let e = Env::new(name, &dev, &lib);
            let (bc, rw) = (swz([R, R, R, One]), Usg::SHADER_READ | Usg::RENDER_TARGET);
            let srt = e.tex(R8, rw, bc, None);
            let mut rp = pass(&srt, None);
            rp.color_attachments[0].clear_color = ClearColor::new(0.2, 0.6, 0.8, 1.0);
            let (width, height) = (u64::from(SIDE), u64::from(SIDE / 2));
            let sc = ScissorRect {
                x: 0,
                y: 0,
                width,
                height,
            };
            let pipe = state(name, &dev, &r8_d);
            e.encode(&rp, Some((&pipe, &e.tri)), |enc| {
                enc.set_scissor_rect(sc);
                e.ok(enc.draw_primitives(PrimitiveType::Triangle, 6, 3, 1, 0));
            });
            let half = (SIDE * (SIDE / 2)) as usize;
            let r8 = [vec![255u8; half], vec![51u8; half]].concat();
            assert_eq!(read(&srt, 1), r8);
            let exp = |f: fn(u8) -> [u8; 4]| r8.iter().flat_map(|&r| f(r)).collect::<Vec<_>>();
            assert_eq!(e.sample(&srt), exp(|r| [r, r, r, 255]));
            let v = e.view(&srt, R8, swz([Z, R, A, One]));
            assert_eq!(e.sample(&v), exp(|r| [0, r, 255, 255]));

            let (buf, p) = e.lin_buf();
            let rt_only = e.tex(RGBA, Usg::RENDER_TARGET, DEF, Some((&buf, p)));
            let _rv = e.view(&rt_only, RGBA, bc);
            let rw_rt = e.tex(RGBA, rw, DEF, Some((&buf, p)));
            let mut op = pass(&rw_rt, None);
            op.color_attachments[0].clear_color = ClearColor::new(0.4, 0.2, 0.8, 1.0);
            e.encode(&op, None, |_| {});
            let rw_v = e.view(&rw_rt, RGBA, bc);
            let (_sv, _iv) = (e.view(&rw_rt, SRGB, bc), e.view(&rw_rt, SRGB, DEF));
            let want = [102u8, 102, 102, 255].repeat((SIDE * SIDE) as usize);
            assert_eq!(e.sample(&rw_v), want);
        });
    }

    fn check_swizzled_color_fetch(v: &Library, f: &Library, name: &str, dev: &Device, lp: bool) {
        let e = Env::new(name, dev, v);
        let rf = state(name, dev, &fdesc(v, f, RGBA));
        let r8f = state(name, dev, &fdesc(v, f, R8));
        let frag = ["first_texel_fragment", "own_pixel_fragment"][usize::from(lp)];
        let tex_read = state(name, dev, &descriptor(v, frag, RGBA));
        let (px, nf) = (
            (SIDE * SIDE) as usize,
            dev.core().arrays.fetch_elements == 0,
        );
        let (w4, w1) = (&[188u8, 164, 180, 200][..], &[188u8][..]);
        let rw = Usg::SHADER_READ | Usg::RENDER_TARGET;
        let fetches = || dev.core().arrays.free_fetches();
        let initial_free = fetches();
        let mut first_slot = None;
        for (pf, ch, av, eq, raw, spx) in [
            (RGBA, [B, G, R, One], false, false, w4, [180, 164, 188, 255]),
            (RGBA, [G, B, R, One], true, false, w4, [164, 180, 188, 255]),
            (R8, [R, R, R, One], false, false, w1, [188, 188, 188, 255]),
            (R8, [R, Z, Z, One], false, true, w1, [188, 0, 0, 255]),
            (R8, [R, Z, Z, One], true, true, w1, [188, 0, 0, 255]),
        ] {
            let sw = swz(ch);
            let bk = e.tex(pf, rw, if av { DEF } else { sw }, None);
            let tg = if av { e.view(&bk, pf, sw) } else { bk.clone() };
            let pipe = if pf == RGBA { &rf } else { &r8f };
            if nf && !eq {
                let (mut rp, mut r) = (Rp::default(), Ok(()));
                rp.color_attachments[4] = pass(&tg, None).color_attachments[0].clone();
                e.encode(&rp, Some((pipe, &e.full)), |enc| {
                    r = enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0);
                });
                let Err(Error::Unsupported(Gap::Draw { kind })) = r else {
                    panic!("{r:?}")
                };
                assert_eq!(
                    (kind, tg.fetched_element()),
                    (DrawKind::FetchedAttachment, 0)
                );
                continue;
            }
            let f0 = fetches();
            e.draw(pipe, 4, &tg, None, lp);
            assert_eq!(f0 - fetches(), usize::from(!eq));
            assert_eq!(tg.fetched_element() == tg.second_resource_id().index, eq);
            if !eq {
                first_slot.get_or_insert(tg.fetched_element());
            }
            near(&read(&bk, raw.len()), &raw.repeat(px));
            near(&e.sample(&tg), &spx.repeat(px));
            if pf == RGBA {
                e.draw(&tex_read, 0, &tg, Some(&tg), lp);
                near(&read(&bk, 4), &spx.repeat(px));
            }
            drop((tg, bk));
            within("fetch-tail slot reclaimed", || fetches() == initial_free);
        }
        if let Some(reclaimed) = first_slot {
            // Re-allocating after retirement reuses the reclaimed LIFO tail slot.
            let reuse = e.tex(RGBA, rw, swz([B, G, R, One]), None);
            e.draw(&rf, 4, &reuse, None, lp);
            assert_eq!(reuse.fetched_element(), reclaimed);
            drop(reuse);
            within("reused fetch-tail slot reclaimed", || {
                fetches() == initial_free
            });
        }
        if let Some((buf, p, ni)) = (!lp).then(|| e.no_input()).flatten() {
            assert!(ni.copied_over().is_none() && !ni.takes_input() && ni.attachment_reads());
            let iv = e.view(&ni, RGBA, DEF);
            assert!(iv.attachment_reads());
            e.draw(&rf, 4, &iv, None, false);
            let (ptr, w) = (buf.contents().expect("Shared").as_ptr(), SIDE as usize);
            for y in 0..w {
                let row = unsafe { std::slice::from_raw_parts(ptr.add(y * p as usize), w * 4) };
                near(row, &w4.repeat(w));
            }
        }
    }

    fn run_fetch(without: &'static [&'static std::ffi::CStr], lp: bool, cap: Option<u32>) {
        let (v, f) = fetch_libs();
        let opts = || DeviceOptions {
            without,
            fetch_elements_cap: cap,
            in_place_colors_cap: Some(4),
            ..Default::default()
        };
        each_device_with(opts, |n, _, d| {
            assert!(
                !(lp && d.core().capabilities.tile_image_color_read)
                    && (lp || !d.core().capabilities.feedback_loop)
            );
            match cap {
                Some(0) => assert_eq!(d.core().arrays.fetch_elements, 0),
                None if cfg!(m2v_cpu_icd) => {
                    assert_eq!(d.core().arrays.fetch_elements, FETCH_ELEMENTS);
                }
                _ => {}
            }
            check_swizzled_color_fetch(&v, &f, n, &d, lp && d.core().capabilities.feedback_loop);
        });
    }

    #[test]
    fn swizzled_render_target_and_view_fetch_unswizzled_attachment() {
        run_fetch(TILE_IMAGE_EXTENSIONS, true, None);
    }

    #[test]
    fn swizzled_and_linear_render_targets_and_views_fetch_through_shadow() {
        run_fetch(ATTACHMENT_READ_EXTENSIONS, false, None);
    }

    #[test]
    fn swizzled_render_target_without_fetch_slots_preserves_equivalent_fetch() {
        run_fetch(TILE_IMAGE_EXTENSIONS, true, Some(0));
    }

    #[test]
    fn swizzled_render_target_without_fetch_slots_preserves_equivalent_shadow_fetch() {
        run_fetch(ATTACHMENT_READ_EXTENSIONS, false, Some(0));
    }

    #[test]
    fn swizzled_render_target_fetch_exhaustion_while_held_refuses_then_recovers() {
        let (v, f) = fetch_libs();
        let opts = || DeviceOptions {
            without: TILE_IMAGE_EXTENSIONS,
            fetch_elements_cap: Some(1),
            in_place_colors_cap: Some(4),
            ..Default::default()
        };
        each_device_with(opts, |n, _, d| {
            if cfg!(m2v_cpu_icd) {
                assert_eq!(d.core().arrays.fetch_elements, 1);
            }
            if d.core().arrays.fetch_elements == 0 {
                skipped(n, "no unswizzled fetch tail");
                return;
            }
            assert_eq!(d.core().arrays.fetch_elements, 1);
            let e = Env::new(n, &d, &v);
            let rf = state(n, &d, &fdesc(&v, &f, RGBA));
            let rw = Usg::SHADER_READ | Usg::RENDER_TARGET;
            let lp = d.core().capabilities.feedback_loop;
            let fetches = || d.core().arrays.free_fetches();
            let a = e.tex(RGBA, rw, swz([B, G, R, One]), None);
            let b = e.tex(RGBA, rw, swz([G, B, R, One]), None);
            e.draw(&rf, 4, &a, None, lp);
            assert_eq!(fetches(), 0);
            let slot_a = a.fetched_element();
            assert_ne!(slot_a, 0);

            // While `a` retains the sole tail slot, `b`'s fetch refuses cleanly with `FetchedAttachment`.
            let (mut rp, mut res) = (Rp::default(), Ok(()));
            rp.color_attachments[4] = pass(&b, None).color_attachments[0].clone();
            e.encode(&rp, Some((&rf, &e.full)), |enc| {
                res = enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0);
            });
            drop(rp);
            assert!(
                matches!(
                    res,
                    Err(Error::Unsupported(Gap::Draw {
                        kind: DrawKind::FetchedAttachment
                    }))
                ),
                "expected FetchedAttachment, got {res:?}"
            );
            assert_eq!(b.fetched_element(), 0);

            // Dropping `a` retires and frees the slot so `b` can fetch on the reclaimed slot.
            drop(a);
            within("sole fetch-tail slot reclaimed", || fetches() == 1);
            e.draw(&rf, 4, &b, None, lp);
            assert_eq!(b.fetched_element(), slot_a);
            assert_eq!(fetches(), 0);
            drop(b);
            within("reclaimed slot freed after second texture", || {
                fetches() == 1
            });
        });
    }

    /// Each render target alone over a buffer in place, made as the device's query answers and
    /// again as a query that refuses the sampled usage has it made: both lie in place or neither
    /// does, for one cause, and their images' memory requirements and layouts are equal. A device
    /// whose linear tiling renders `R8G8B8A8_UNORM` has one in place, but where the driver asks more
    /// memory for each image than the texture's rows, by its own answer for a linear image that is a
    /// colour attachment and nothing else (`OverCause::RenderReach`).
    fn check_linear_samples(name: &str, device: &Device) {
        use ash::vk;
        use std::sync::atomic::Ordering::Relaxed;
        let core = device.core();
        let block = device.take_block(MemoryClass::Shared, 1 << 20).expect(name);
        let under = device.new_buffer(block.id, 0, 1 << 20, None).expect(name);
        let (mut placed, mut taken, mut past, mut asked) = (0, 0, 0, 0);
        for (format, texel, of) in [
            (R8, 1u32, vk::Format::R8_UNORM),
            (Pf::RG8Unorm, 2, vk::Format::R8G8_UNORM),
            (RGBA, 4, vk::Format::R8G8B8A8_UNORM),
            (SRGB, 4, vk::Format::R8G8B8A8_SRGB),
            (Pf::BGRA8Unorm, 4, vk::Format::B8G8R8A8_UNORM),
            (Pf::RGB10A2Unorm, 4, vk::Format::A2B10G10R10_UNORM_PACK32),
            (Pf::R32Float, 4, vk::Format::R32_SFLOAT),
            (Pf::RGBA16Float, 8, vk::Format::R16G16B16A16_SFLOAT),
            (Pf::RGBA32Float, 16, vk::Format::R32G32B32A32_SFLOAT),
        ] {
            for [width, height] in [[8, 8], [333, 57]] {
                let align = (device.minimum_linear_texture_alignment(format)).expect(name);
                let row = u64::from(width * texel).next_multiple_of(align);
                let mut d = TextureDescriptor::new(TextureType::Type2D, format, width, height);
                (d.usage, d.storage_mode) = (Usg::RENDER_TARGET, StorageMode::Shared);
                let what = format!("{name}: {format:?}, {width} by {height}");
                asked += 1;
                let [with, without] = [false, true].map(|refused| {
                    core.stands.linear_samples_refused.store(refused, Relaxed);
                    let made = under.new_texture_in_place(&d, None, 0, row);
                    core.stands.linear_samples_refused.store(false, Relaxed);
                    made
                });
                let (with, without) = match (with, without) {
                    (Ok(with), Ok(without)) => (with, without),
                    (
                        Err(Error::Refused(Refusal::TextureNotInPlace { cause: with })),
                        Err(Error::Refused(Refusal::TextureNotInPlace { cause: without })),
                    ) => {
                        assert_eq!(with, without, "{what}");
                        println!("linear samples: {what}: not in place: {with:?}");
                        if with == OverCause::RenderReach {
                            let attachment = vk::ImageUsageFlags::COLOR_ATTACHMENT;
                            let (laid, needs) =
                                linear_answer(device, (of, attachment), [width, height], None);
                            let (rows, bytes) = (u64::from(height) * row, needs.size);
                            println!(
                                "linear samples: {what}: its rows are {rows} bytes, the driver lays \
                                 {} and asks {bytes}",
                                laid.size
                            );
                            assert!(
                                laid.size.max(bytes) > rows,
                                "{what}: past its reach, though the driver's image is within its rows"
                            );
                            past += 1;
                        }
                        continue;
                    }
                    (with, without) => panic!(
                        "{what}: with the usage {:?}, without it {:?}",
                        with.err(),
                        without.err()
                    ),
                };
                let lies = |texture: &Texture| {
                    let color = vk::ImageSubresource {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        array_layer: 0,
                    };
                    let image = texture.image();
                    // SAFETY: the texture's image, linear, of one level and layer of a colour
                    // format.
                    let (needs, layout) = unsafe {
                        (
                            core.device.get_image_memory_requirements(image),
                            core.device.get_image_subresource_layout(image, color),
                        )
                    };
                    (
                        [needs.size, needs.alignment, needs.memory_type_bits.into()],
                        [layout.offset, layout.size, layout.row_pitch],
                    )
                };
                let sampled = |texture: &Texture| {
                    let usage = texture.inner.imaged().usage;
                    (
                        usage.contains(vk::ImageUsageFlags::SAMPLED),
                        usage.contains(vk::ImageUsageFlags::ATTACHMENT_FEEDBACK_LOOP_EXT),
                    )
                };
                let (has, had) = (sampled(&with), sampled(&without));
                assert_eq!(
                    had.0, had.1,
                    "{what}: sampled without the usage or the loop's"
                );
                assert_eq!(has.1, had.1, "{what}: the loop's usage");
                assert_eq!(lies(&with), lies(&without), "{what}");
                placed += 1;
                taken += u32::from(has.0 && !has.1);
                println!(
                    "linear samples: {what}: in place, sampled {}, looped {}: {:?}",
                    has.0,
                    has.1,
                    lies(&with)
                );
            }
        }
        println!(
            "linear samples: {name}: {taken} images of {placed} in place sampled without the \
             loop's usage"
        );
        let (linear, _) = core.format_features(vk::Format::R8G8B8A8_UNORM);
        if linear.contains(vk::FormatFeatureFlags2::COLOR_ATTACHMENT) {
            assert!(placed > 0 || past == asked, "{name}: none in place");
            if placed == 0 {
                skipped(
                    name,
                    "a linear image takes more memory than its rows, so none lies in place",
                );
            }
        } else if placed == 0 {
            skipped(name, "renders no linear image, so none lies in place");
        }
        if cfg!(m2v_cpu_icd) && !core.capabilities.feedback_loop {
            assert_eq!(taken, placed, "{name}: every one in place");
        }
    }

    #[test]
    fn a_linear_render_target_lies_the_same_with_the_sampled_usage() {
        each_device(|name, _, device| {
            check_linear_samples(name, &device);
        });
    }

    #[test]
    fn a_linear_render_target_lies_the_same_with_the_sampled_usage_without_the_loop() {
        let without = || DeviceOptions {
            without: ATTACHMENT_READ_EXTENSIONS,
            ..Default::default()
        };
        each_device_with(without, |name, _, device| {
            check_linear_samples(name, &device);
        });
    }

    #[test]
    fn swizzled_multisample_depth_target_copies_unswizzled_samples() {
        let check = |cap: Option<u32>| {
            let opts = || DeviceOptions {
                fetch_elements_cap: cap,
                ..Default::default()
            };
            each_device_with(opts, |name, _, dev| {
                let samples = [4u32, 2]
                    .into_iter()
                    .find(|&s| dev.supports_texture_sample_count(s));
                let Some(samples) = samples else {
                    skipped(name, "makes no multisampled texture");
                    return;
                };
                dev.grant_indices(IndexClass::Texture, 4096, 2).unwrap();
                let side = 4u32;
                let mut td = TextureDescriptor::new(
                    TextureType::Type2DMultisample,
                    Pf::Depth16Unorm,
                    side,
                    side,
                );
                td.sample_count = samples;
                td.usage = Usg::SHADER_READ | Usg::RENDER_TARGET;
                td.storage_mode = StorageMode::Private;
                // Put Zero in red so reading the swizzled view would silently copy all zeroes.
                td.swizzle = swz([Z, R, R, One]);
                let tex = dev.new_texture(&td, Some(4096)).expect("swizzled ms depth");
                let count = (side * side * samples) as usize;
                let input: Vec<u8> = (0..count)
                    .flat_map(|i| (((i * 7919 + 13) & 0xffff) as u16).to_le_bytes())
                    .collect();
                let bytes = (2 * input.len() + 512).next_multiple_of(4096) as u64;
                let mut bufs = Buffers::sized(&dev, bytes);
                let src = bufs.of(&dev, &input);
                let dst = bufs.of(&dev, &vec![0xa5u8; input.len()]);
                let row = u64::from(side * samples) * 2;
                let layout = BufferLayout {
                    offset: 0,
                    bytes_per_row: row,
                    bytes_per_image: row * u64::from(side),
                };
                let at = TexturePlace {
                    slice: 0,
                    level: 0,
                    origin: [0, 0, 0],
                };
                let size = [side, side, 1];
                let q = dev.new_command_queue(4).expect("queue");
                let cb = q.command_buffer().expect("cb");
                let mut blit = cb.blit_command_encoder().expect("blit in");
                blit.copy_from_buffer_with_options(&src, layout, size, &tex, at, BlitOption::None)
                    .expect("copy in");
                if cap.is_none() && cfg!(m2v_cpu_icd) {
                    assert_eq!(dev.core().arrays.fetch_elements, FETCH_ELEMENTS);
                }
                let initial_free = dev.core().arrays.free_fetches();
                // Zero-width or invalid-layout readbacks must not reserve a fetch-tail slot.
                blit.copy_from_texture_to_buffer_with_options(
                    &tex,
                    at,
                    [0, side, 1],
                    &dst,
                    layout,
                    BlitOption::None,
                )
                .expect("zero-width copy out");
                let bad_layout = BufferLayout {
                    bytes_per_row: 1,
                    ..layout
                };
                assert!(blit
                    .copy_from_texture_to_buffer_with_options(
                        &tex,
                        at,
                        size,
                        &dst,
                        bad_layout,
                        BlitOption::None,
                    )
                    .is_err());
                assert_eq!(dev.core().arrays.free_fetches(), initial_free);
                let out_res = blit.copy_from_texture_to_buffer_with_options(
                    &tex,
                    at,
                    size,
                    &dst,
                    layout,
                    BlitOption::None,
                );
                blit.end_encoding();
                if dev.core().arrays.fetch_elements == 0 {
                    assert!(
                        matches!(
                            out_res,
                            Err(Error::Unsupported(Gap::TextureBytes {
                                pixel_format: Pf::Depth16Unorm,
                                cause: TextureBytesCause::MultisampleUnread,
                            }))
                        ),
                        "expected MultisampleUnread, got {out_res:?}"
                    );
                    // A swizzle that keeps red unchanged (`[R, R, R, One]`) uses the original
                    // element and succeeds even with zero fetch-tail slots.
                    td.swizzle = swz([R, R, R, One]);
                    let keep_r = dev.new_texture(&td, Some(4097)).expect("keep-r ms depth");
                    let cb2 = q.command_buffer().expect("cb2");
                    let mut b2 = cb2.blit_command_encoder().expect("blit2");
                    b2.copy_from_buffer_with_options(
                        &src,
                        layout,
                        size,
                        &keep_r,
                        at,
                        BlitOption::None,
                    )
                    .expect("keep-r copy in");
                    b2.copy_from_texture_to_buffer_with_options(
                        &keep_r,
                        at,
                        size,
                        &dst,
                        layout,
                        BlitOption::None,
                    )
                    .expect("keep-r copy out");
                    b2.end_encoding();
                    ran(name, &cb2);
                    let got = unsafe {
                        std::slice::from_raw_parts(
                            dst.contents().expect("Shared").as_ptr(),
                            input.len(),
                        )
                    };
                    assert_eq!(got, input.as_slice());
                    return;
                }
                out_res.expect("copy out");
                assert_eq!(dev.core().arrays.free_fetches(), initial_free - 1);
                ran(name, &cb);
                let got = unsafe {
                    std::slice::from_raw_parts(
                        dst.contents().expect("Shared").as_ptr(),
                        input.len(),
                    )
                };
                assert_eq!(got, input.as_slice());
                drop(tex);
                within("ms depth fetch-tail slot reclaimed", || {
                    dev.core().arrays.free_fetches() == initial_free
                });
            });
        };
        check(None);
        check(Some(0));
    }
}

#[test]
fn photo_planes_keep_their_padded_codes_for_sampling_storage_and_rendering() {
    use super::{listed, AliasForm};
    use ash::vk::{Format, ImageUsageFlags as U};
    use metal2vulkan::metal::format::ExtendedRange;
    let (_, profile) = profile("lavapipe");
    for (pf, raw, codes) in [
        (
            PixelFormat::R10UnormX6,
            Format::R16_UINT,
            ExtendedRange::R10X6,
        ),
        (
            PixelFormat::RG10UnormX12,
            Format::R16G16_UINT,
            ExtendedRange::Rg10X12,
        ),
    ] {
        let mut d = TextureDescriptor::new(TextureType::Type2D, pf, 1170, 1560);
        d.usage = TextureUsage::empty();
        let (_, usage) = checked(&d).expect("the photo descriptor");
        let plan = form(&profile, &d, usage).expect("a padded plane");
        let plan = listed(&profile, &d, usage, plan, true);
        assert!(plan.format == raw);
        assert!(plan.sampled.is_some());
        assert!(plan
            .usage
            .contains(U::SAMPLED | U::STORAGE | U::COLOR_ATTACHMENT));
        assert_eq!(plan.alias.map(|a| a.form), Some(AliasForm::Codes(codes)));
        // An exported surface offers only the unextended image usage.
        assert!(plan.storage);
        let surface = plan.unextended();
        assert!(surface.linear_usage().contains(U::SAMPLED));
        assert!(!surface.linear_usage().contains(U::STORAGE));
        assert!(surface.alias.is_none());
        assert!(!surface.storage);
        d.mipmap_level_count = 2;
        assert!(form(&profile, &d, usage).is_err());
        d.mipmap_level_count = 1;
        for ty in [
            TextureType::Type2DArray,
            TextureType::Type3D,
            TextureType::Type2DMultisample,
        ] {
            d.texture_type = ty;
            assert!(form(&profile, &d, usage).is_err(), "{pf:?} {ty:?}");
        }
        d.texture_type = TextureType::Type2D;
        d.swizzle.red = crate::TextureSwizzle::Alpha;
        assert!(matches!(
            form(&profile, &d, usage),
            Err(Error::Unsupported(Gap::TextureFormat {
                cause: TextureFormatCause::Swizzle,
                ..
            }))
        ));
        d.swizzle = crate::TextureSwizzleChannels::DEFAULT;
        d.pixel_format = match pf {
            PixelFormat::R10UnormX6 => PixelFormat::R10UnormX6SRGB,
            _ => PixelFormat::RG10UnormX12SRGB,
        };
        assert!(form(&profile, &d, usage).is_err());
    }
}
