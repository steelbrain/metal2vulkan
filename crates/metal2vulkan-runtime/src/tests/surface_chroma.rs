//! A shader's reads of an exported 4K 16-bit surface, under a device cfg, on every device of the
//! cfg's kind: for each handle the device exports, the product's row of it (`surface.rs`: a
//! dma-buf at 256-byte pitches and starts, an opaque handle at a pitch multiple of 4 with its
//! chroma plane directly below its luma), one surface of an `R16Unorm` luma plane of 3840 x 2160
//! texels and an `RG16Unorm` chroma plane of 1920 x 1080, made as `surface.rs` makes its 4K 16-bit
//! picture: each plane of `RenderTarget` and `ShaderRead` usage, reached through a view of its own
//! format. The picture's coded rows are its own (2160 is a multiple of 16), so no rows lie below
//! either plane.
//!
//! A `place` line per plane states the surface's form and the plane's start and pitch in the
//! export, and in place where its linear image lies: the offset it is bound at (an opaque handle's
//! planes in its one allocation at their starts; a dma-buf's each on an import of its own at 0,
//! its start in the image's stated layout), the image's subresource layout and memory
//! requirements, and whether its format's features in its tiling (`LINEAR`, or the
//! `DRM_FORMAT_MOD_LINEAR` modifier's for a dma-buf) sample and filter linearly.
//!
//! Three pictures are written into the surface and read:
//!
//! - the other API's: a second device of the same physical device writes it through its import of
//!   the handle and hands it over (`Surface::external_writes_done`), as another API's write is
//!   handed over; luma texel `(x, y)` a hash of `x`, `y` and the picture, chroma texel `(x, y)` the
//!   16-bit codes `(x, y)`, so that every chroma texel differs;
//! - rt's own, blitted into the surface's buffer: the chroma codes `(x + 2048, y + 2048)`, and the
//!   luma another hash, so that no texel matches the picture before;
//!
//! each read in full by a kernel: the luma by `read()`, and the chroma by `read()`, by a nearest
//! sample and by a linear sample at each texel's centre, which on every device is the texel
//! itself; and both planes by a blit into a Shared buffer. The kernels write each lane's value
//! times 65535, plus a half, converted to an integer: the 16-bit code, compared exactly.
//!
//! - a 10-bit picture, the other API's (each code the high 10 bits of its word, luma codes 256 to
//!   767 and chroma codes 448 to 575, so no texel's conversion clamps), read through a
//!   `YCBCR10_420_2P` texture over the surface's buffer at the planes' places, video range and
//!   BT.709 (`Buffer::new_ycbcr_texture`). Its planes are not the surface's images: a texture over
//!   a surface's buffer is the runtime's own image, copied from the buffer
//!   (`OverCause::Surface`), the private image of the same bytes. A `read()` and a nearest sample
//!   at each texel's centre answer Metal's texel (`bind::ycbcr_convert`: the `9 / 3 / 3 / 1`
//!   chroma filter and the conversion in integers, each channel a step of `1 / 2048`), which the
//!   kernels write times 2048 and the test computes; compared exactly. A device whose limits hold
//!   no second-plane array refuses the texture, and the line says so.
//!
//! One line per device, handle, plane, access and writer:
//! `M2V-SURFCHROMA <device> <handle> <plane> <access> writer=<other|rt> form=<in_place|copy:cause>
//! wrong=<n> of <total> first=<x,y got=[..] want=[..]|none>`, each texel's four lanes as codes. The
//! test fails on any wrong texel, after every line is printed. `llvm-as` assembles the kernels;
//! without it the test skips visibly.
//!
//! What it does not cover: every picture's writer is a second Vulkan device importing the
//! surface's handle (`writer=other`) or the runtime's own blit into the surface's buffer
//! (`writer=rt`). No hardware video decoder writes the surface, so a decoder's own writes into
//! the memory are not exercised.
//!
//! Beside it, a probe that prints, per device, the linear layout the runtime's alignment answer
//! (`Device::minimum_linear_texture_alignment`) reads, for `RGBA8Unorm` at widths 2448, 2449, 4096
//! and 8192, `RG16Unorm` at 1920 and `R16Unorm` at 3840, of `ShaderRead` and `ShaderWrite` usage:
//! `M2V-LINEARPITCH <device> <format> width=<w> answer=<n> row=<w * texel> pitch=<row pitch>
//! offset=<offset> size=<size> mem_align=<alignment> in_place_if_rounded=<yes|no>`, the last
//! whether the image's rows lie at the row rounded up to the answer from offset 0. It prints a
//! per-card record and asserts nothing.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, finished};
    use crate::tests::devices_of_the_cfgs_kind;
    use crate::tests::labels::Label;
    use crate::tests::surface::on_device::{bytes_of, fill, import, shared, Other, OPAQUE};
    use crate::texture::TextureObject;
    use crate::{
        BufferLayout, CommandQueue, ComputePipelineDescriptor, ComputePipelineState, Device,
        DispatchType, ExportHandle, FunctionDescriptor, IndexClass, Library, PixelFormat,
        PlaneLayout, PlaneSpec, SamplerDescriptor, SamplerMinMagFilter, SamplerState, StageSource,
        SurfaceForm, SurfaceSpec, Texture, TextureDescriptor, TexturePlace, TextureType,
        TextureUsage,
    };
    use ash::vk;
    use metal2vulkan::metal::format::{YCbCrMatrix, YCbCrRange};
    use metal2vulkan_devtools::{llvm_assemble_text, AssembleError};

    /// A plane of the picture: its name, format, Vulkan format, size and texel bytes.
    struct Plane {
        name: &'static str,
        format: PixelFormat,
        vk: vk::Format,
        width: u32,
        height: u32,
        texel: u64,
    }

    const PLANES: [Plane; 2] = [
        Plane {
            name: "luma",
            format: PixelFormat::R16Unorm,
            vk: vk::Format::R16_UNORM,
            width: 3840,
            height: 2160,
            texel: 2,
        },
        Plane {
            name: "chroma",
            format: PixelFormat::RG16Unorm,
            vk: vk::Format::R16G16_UNORM,
            width: 1920,
            height: 1080,
            texel: 4,
        },
    ];

    /// Each handle's row of the product, as `surface.rs` makes it: its name, the handle, and the
    /// pitch and start multiples.
    const ROWS: [(&str, ExportHandle, u64, u64); 2] = [
        ("VA-API", ExportHandle::DmaBuf, 256, 256),
        ("NVIDIA", OPAQUE, 4, 1),
    ];

    /// A picture written into the surface.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Picture {
        /// The other API's.
        Theirs,
        /// rt's own, through the surface's buffer.
        Ours,
        /// The other API's 10-bit picture.
        TenBit,
    }

    /// A hash of `x`, `y` and `seed`.
    fn hash(x: u32, y: u32, seed: u32) -> u32 {
        let mut h = x.wrapping_mul(0x9e37_79b1)
            ^ y.wrapping_mul(0x85eb_ca77)
            ^ seed.wrapping_mul(0xc2b2_ae3d);
        h ^= h >> 15;
        h = h.wrapping_mul(0x2c1b_3c6d);
        h ^= h >> 12;
        h
    }

    impl Picture {
        /// The 16-bit words of texel `(x, y)` of plane `p`: red and green, green 0 for the luma.
        fn words(self, p: usize, x: u32, y: u32) -> [u16; 2] {
            let h = hash(x, y, 2 * self as u32 + p as u32);
            match (self, p) {
                (Picture::TenBit, 0) => [((256 + (h & 511)) << 6) as u16, 0],
                (Picture::TenBit, _) => [
                    ((448 + (h & 127)) << 6) as u16,
                    ((448 + ((h >> 7) & 127)) << 6) as u16,
                ],
                (_, 0) => [h as u16, 0],
                (Picture::Theirs, _) => [x as u16, y as u16],
                (Picture::Ours, _) => [(x + 2048) as u16, (y + 2048) as u16],
            }
        }

        /// The codes a read of texel `(x, y)` of plane `p` answers: its words, blue 0 and alpha
        /// 65535.
        fn codes(self, p: usize, x: u32, y: u32) -> [u16; 4] {
            let [r, g] = self.words(p, x, y);
            [r, g, 0, u16::MAX]
        }

        /// Writes the picture into `out` at the surface's layout, every other byte 0xee.
        fn lay(self, layout: &[PlaneLayout], out: &mut [u8]) {
            out.fill(0xee);
            for (p, (plane, laid)) in PLANES.iter().zip(layout).enumerate() {
                for y in 0..plane.height {
                    let row = laid.offset + u64::from(y) * laid.row_pitch;
                    for x in 0..plane.width {
                        let at = (row + u64::from(x) * plane.texel) as usize;
                        let [r, g] = self.words(p, x, y);
                        out[at..at + 2].copy_from_slice(&r.to_le_bytes());
                        if plane.texel == 4 {
                            out[at + 2..at + 4].copy_from_slice(&g.to_le_bytes());
                        }
                    }
                }
            }
        }
    }

    /// Video range BT.709's `(kb, kr)` of red, green and blue
    /// (`bind::ycbcr_convert::coefficients(Video, Bt709)`).
    const VIDEO_709: [(i32, i32); 3] = [(-1, 14743), (-1753, -4383), (17373, 1)];

    /// Metal's texel `(x, y)` of a `YCBCR10_420_2P` texture over the 10-bit picture, video range
    /// and BT.709 (`bind::ycbcr_convert`): luma code `Y`; `Cb` and `Cr` the `9 / 3 / 3 / 1`
    /// filter of the four nearest chroma texels, `(S + 8) >> 4`; each channel `v` of
    /// `clamp((L + kb (Cb - 512) + kr (Cr - 512) + 2048) >> 12, 0, 2048) / 2048` with
    /// `L = 9576 (Y - 64)`; alpha 1. Each lane as its step of `1 / 2048`.
    fn ycbcr_texel(x: u32, y: u32) -> [u16; 4] {
        let code =
            |p: usize, x: u32, y: u32, k: usize| u32::from(Picture::TenBit.words(p, x, y)[k] >> 6);
        let axis = |t: u32, n: u32| {
            let c = t / 2;
            let other = match t % 2 {
                1 => (c + 1).min(n - 1),
                _ => c.saturating_sub(1),
            };
            (c, other)
        };
        let ((x0, x1), (y0, y1)) = (axis(x, PLANES[1].width), axis(y, PLANES[1].height));
        let chroma = |k| {
            let s = 9 * code(1, x0, y0, k)
                + 3 * code(1, x1, y0, k)
                + 3 * code(1, x0, y1, k)
                + code(1, x1, y1, k);
            ((s + 8) >> 4) as i32 - 512
        };
        let l = 9576 * (code(0, x, y, 0) as i32 - 64);
        let (cb, cr) = (chroma(0), chroma(1));
        let [r, g, b] =
            VIDEO_709.map(|(kb, kr)| ((l + kb * cb + kr * cr + 2048) >> 12).clamp(0, 2048) as u16);
        [r, g, b, 2048]
    }

    /// The kernel `codes_<access>_<suffix>` (`access` `read` or `sample`) and its metadata, nodes
    /// numbered from `base`: at each thread `gid` of the grid, the texture's texel by `read()`, or
    /// its sample through the sampler at the texel's centre, each lane times `scale` plus a half,
    /// converted to an integer, red and green into one word of `o[gid.y * grid.x + gid.x]`, blue
    /// and alpha into the other, each in its low and high 16 bits.
    fn kernel(access: &str, (suffix, scale): (&str, &str), base: u32) -> (String, String) {
        let name = format!("codes_{access}_{suffix}");
        let [k, args, t, s, o, gid, grid] = std::array::from_fn(|n| base + n as u32);
        let (params, fetch, sampler, first) = match access {
            "read" => (
                "ptr addrspace(1) %t, ptr addrspace(1) %o, <2 x i32> %gid, <2 x i32> %grid",
                "  %s = call ptr addrspace(2) @air.get_read_sampler()\n  \
                 %r = call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) %t, \
                 ptr addrspace(2) %s, <2 x i32> %gid, <2 x i32> zeroinitializer, i32 0, i32 1)\n",
                None,
                1,
            ),
            _ => (
                "ptr addrspace(1) %t, ptr addrspace(2) %s, ptr addrspace(1) %o, <2 x i32> %gid, \
                 <2 x i32> %grid",
                "  %gf = uitofp <2 x i32> %gid to <2 x float>\n  \
                 %wf = uitofp <2 x i32> %grid to <2 x float>\n  \
                 %cf = fadd <2 x float> %gf, <float 0.5, float 0.5>\n  \
                 %uv = fdiv <2 x float> %cf, %wf\n  \
                 %r = call { <4 x float>, i8 } @air.sample_texture_2d.v4f32(ptr addrspace(1) %t, \
                 ptr addrspace(2) %s, <2 x float> %uv, i1 true, <2 x i32> zeroinitializer, \
                 i1 false, float 0.0, float 0.0, i32 0)\n",
                Some(s),
                2,
            ),
        };
        let lanes: String = (0..4)
            .map(|i| {
                format!(
                    "  %h{i} = extractelement <4 x float> %h, i32 {i}\n  \
                     %k{i} = call i32 @air.convert.u.i32.f.f32(float %h{i})\n"
                )
            })
            .collect();
        let define = format!(
            "define void @{name}({params}) {{\n{fetch}  \
             %v = extractvalue {{ <4 x float>, i8 }} %r, 0\n  \
             %m = fmul <4 x float> %v, <float {scale}, float {scale}, float {scale}, float {scale}>\n  \
             %h = fadd <4 x float> %m, <float 0.5, float 0.5, float 0.5, float 0.5>\n{lanes}  \
             %g = shl i32 %k1, 16\n  %lo = or i32 %k0, %g\n  \
             %a = shl i32 %k3, 16\n  %hi = or i32 %k2, %a\n  \
             %p0 = insertelement <2 x i32> undef, i32 %lo, i32 0\n  \
             %p = insertelement <2 x i32> %p0, i32 %hi, i32 1\n  \
             %x = extractelement <2 x i32> %gid, i32 0\n  \
             %y = extractelement <2 x i32> %gid, i32 1\n  \
             %w = extractelement <2 x i32> %grid, i32 0\n  \
             %row = mul i32 %y, %w\n  %i = add i32 %row, %x\n  %j = zext i32 %i to i64\n  \
             %at = getelementptr inbounds <2 x i32>, ptr addrspace(1) %o, i64 %j\n  \
             store <2 x i32> %p, ptr addrspace(1) %at, align 8\n  ret void\n}}\n"
        );
        let [on, gn, wn] = [first, first + 1, first + 2];
        let (listed, node) = match sampler {
            Some(s) => (
                format!("!{s}, "),
                format!(
                    "!{s} = !{{i32 1, !\"air.sampler\", !\"air.location_index\", i32 0, i32 1, \
                     !\"air.arg_type_name\", !\"sampler\", !\"air.arg_name\", !\"s\"}}\n"
                ),
            ),
            None => (String::new(), String::new()),
        };
        let meta = format!(
            "!{k} = !{{ptr @{name}, !1, !{args}}}\n\
             !{args} = !{{!{t}, {listed}!{o}, !{gid}, !{grid}}}\n\
             !{t} = !{{i32 0, !\"air.texture\", !\"air.location_index\", i32 0, i32 1, \
             !\"air.{access}\", !\"air.arg_type_name\", !\"texture2d<float, {access}>\", \
             !\"air.arg_name\", !\"t\"}}\n{node}\
             !{o} = !{{i32 {on}, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, \
             !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 8, \
             !\"air.arg_type_align_size\", i32 8, !\"air.arg_type_name\", !\"uint2\", \
             !\"air.arg_name\", !\"o\"}}\n\
             !{gid} = !{{i32 {gn}, !\"air.thread_position_in_grid\", !\"air.arg_type_name\", \
             !\"uint2\", !\"air.arg_name\", !\"gid\"}}\n\
             !{grid} = !{{i32 {wn}, !\"air.threads_per_grid\", !\"air.arg_type_name\", \
             !\"uint2\", !\"air.arg_name\", !\"grid\"}}\n"
        );
        (define, meta)
    }

    /// The scales of the kernels: a 16-bit unorm code's 65535, and the 2048 of a converted YCbCr
    /// texel's step.
    const SCALES: [(&str, &str); 2] = [("unorm", "65535.0"), ("ycbcr", "2048.0")];

    /// The kernels' library text: `codes_read_*` and `codes_sample_*` of each scale.
    fn module() -> String {
        let mut base = 10;
        let mut kernels = Vec::new();
        for scale in SCALES {
            for access in ["read", "sample"] {
                kernels.push((base, kernel(access, scale, base)));
                base += 10;
            }
        }
        let list: Vec<String> = kernels.iter().map(|(k, _)| format!("!{k}")).collect();
        let (defines, metas): (String, String) = kernels.into_iter().map(|(_, km)| km).unzip();
        format!(
            "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-\
             f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-\
             v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n\
             target triple = \"air64_v28-apple-macosx26.0.0\"\n\n{defines}\
             declare ptr addrspace(2) @air.get_read_sampler()\n\
             declare {{ <4 x float>, i8 }} @air.read_texture_2d.v4f32(ptr addrspace(1), \
             ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)\n\
             declare {{ <4 x float>, i8 }} @air.sample_texture_2d.v4f32(ptr addrspace(1), \
             ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)\n\
             declare i32 @air.convert.u.i32.f.f32(float)\n\
             !air.kernel = !{{{}}}\n!air.version = !{{!2}}\n!air.language_version = !{{!3}}\n\
             !1 = !{{}}\n!2 = !{{i32 2, i32 8, i32 0}}\n!3 = !{{!\"Metal\", i32 4, i32 0, i32 0}}\n\
             {metas}",
            list.join(", ")
        )
    }

    /// The form's name in a line: `in_place`, or `copy:` and its cause.
    fn form_name(form: SurfaceForm) -> String {
        match form {
            SurfaceForm::InPlace => "in_place".to_string(),
            SurfaceForm::Copy(cause) => format!("copy:{cause:?}").replace(' ', ""),
        }
    }

    /// The format features of `format` in the tiling a plane's image in place takes for `handle`:
    /// the `LINEAR` tiling's, or a dma-buf's `DRM_FORMAT_MOD_LINEAR` modifier's (none where the
    /// device enabled no modifiers or lists no such modifier).
    fn tiling_features(
        device: &Device,
        handle: ExportHandle,
        format: vk::Format,
    ) -> vk::FormatFeatureFlags2 {
        let raw = device.raw();
        let query = |properties: &mut vk::FormatProperties2<'_>| {
            // SAFETY: the physical device is the instance's, which is Vulkan 1.3.
            unsafe {
                (raw.instance).get_physical_device_format_properties2(
                    raw.physical_device,
                    format,
                    properties,
                )
            }
        };
        if handle != ExportHandle::DmaBuf {
            let mut three = vk::FormatProperties3::default();
            query(&mut vk::FormatProperties2::default().push_next(&mut three));
            return three.linear_tiling_features;
        }
        if !device.core().exports.modifiers {
            return vk::FormatFeatureFlags2::empty();
        }
        let mut list = vk::DrmFormatModifierPropertiesList2EXT::default();
        query(&mut vk::FormatProperties2::default().push_next(&mut list));
        let count = list.drm_format_modifier_count as usize;
        let mut entries = vec![vk::DrmFormatModifierProperties2EXT::default(); count];
        let mut list = vk::DrmFormatModifierPropertiesList2EXT::default()
            .drm_format_modifier_properties(&mut entries);
        query(&mut vk::FormatProperties2::default().push_next(&mut list));
        let written = list.drm_format_modifier_count as usize;
        (entries.iter().take(written))
            .find(|entry| entry.drm_format_modifier == 0)
            .map_or(vk::FormatFeatureFlags2::empty(), |entry| {
                entry.drm_format_modifier_tiling_features
            })
    }

    /// The `place` line of plane `p` of a surface of `form` through `handle`: whether it lies in
    /// place, its start and pitch, and in place its linear image's binding, layout and memory
    /// requirements; its format's sampling and linear filter in its tiling.
    fn place(
        (name, handle): (&str, ExportHandle),
        (p, texture, laid): (usize, &Texture, PlaneLayout),
        form: SurfaceForm,
        device: &Device,
    ) {
        let plane = &PLANES[p];
        let features = tiling_features(device, handle, plane.vk);
        let sampled = features.contains(vk::FormatFeatureFlags2::SAMPLED_IMAGE);
        let filtered = features.contains(vk::FormatFeatureFlags2::SAMPLED_IMAGE_FILTER_LINEAR);
        let image = match form {
            SurfaceForm::InPlace => {
                let raw = device.raw();
                let image = texture.image();
                let aspect = match handle {
                    ExportHandle::DmaBuf => vk::ImageAspectFlags::MEMORY_PLANE_0_EXT,
                    _ => vk::ImageAspectFlags::COLOR,
                };
                let sub = vk::ImageSubresource {
                    aspect_mask: aspect,
                    mip_level: 0,
                    array_layer: 0,
                };
                // SAFETY: the plane's image in place is live, linear or of the linear modifier
                // with one memory plane.
                let (needs, layout) = unsafe {
                    (
                        raw.device.get_image_memory_requirements(image),
                        raw.device.get_image_subresource_layout(image, sub),
                    )
                };
                // An opaque handle's planes are bound in its one allocation at their starts; a
                // dma-buf's each on its own import at 0, at its start in its stated layout
                // (`Device::new_exported_surface`).
                let bind = match handle {
                    ExportHandle::DmaBuf => 0,
                    _ => laid.offset,
                };
                format!(
                    "bind={bind} image_offset={} image_pitch={} image_size={} req_size={} \
                     req_align={} req_types={:#x}",
                    layout.offset,
                    layout.row_pitch,
                    layout.size,
                    needs.size,
                    needs.alignment,
                    needs.memory_type_bits
                )
            }
            SurfaceForm::Copy(_) => "image=optimal".to_string(),
        };
        println!(
            "M2V-SURFCHROMA {name} {handle:?} {} place form={} in_place={} start={} pitch={} \
             {image} tiling_sampled={sampled} tiling_filtered={filtered}",
            plane.name,
            form_name(form),
            form == SurfaceForm::InPlace,
            laid.offset,
            laid.row_pitch
        );
    }

    /// The texels of a `width` x `height` read whose lanes `got` answers that are not `want`'s:
    /// their count, and the first as `x,y got=[..] want=[..]`.
    fn tally(
        (width, height): (u32, u32),
        got: impl Fn(usize) -> [u16; 4],
        want: impl Fn(u32, u32) -> [u16; 4],
    ) -> (u64, Option<String>) {
        let (mut wrong, mut first) = (0, None);
        for y in 0..height {
            for x in 0..width {
                let (got, want) = (got((y * width + x) as usize), want(x, y));
                if got != want {
                    wrong += 1;
                    first.get_or_insert_with(|| format!("{x},{y} got={got:?} want={want:?}"));
                }
            }
        }
        (wrong, first)
    }

    /// A kernel's lanes of texel `i`: two words, each two codes.
    fn kernel_lanes(bytes: &[u8], i: usize) -> [u16; 4] {
        let at = 8 * i;
        let half = |b: usize| u16::from_le_bytes([bytes[at + b], bytes[at + b + 1]]);
        [half(0), half(2), half(4), half(6)]
    }

    /// What a device's reads take: its name and handle, the queue, the output, the kernels and
    /// the samplers.
    struct Reader<'a> {
        name: &'a str,
        handle: ExportHandle,
        label: String,
        queue: &'a CommandQueue,
        out: &'a crate::Buffer,
        read: [&'a ComputePipelineState; 2],
        sample: [&'a ComputePipelineState; 2],
        nearest: &'a SamplerState,
        linear: &'a SamplerState,
    }

    impl Reader<'_> {
        /// Runs `state` over `texture`, through `sampler` for a sample, at each texel of `size`,
        /// into the output, first filled with 0xff: its bytes.
        fn dispatch(
            &self,
            state: &ComputePipelineState,
            texture: &Texture,
            sampler: Option<&SamplerState>,
            (width, height): (u32, u32),
        ) -> &[u8] {
            let label = &self.label;
            fill(self.out, |bytes| bytes.fill(0xff));
            let command_buffer = self.queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            let done = |result: Result<(), crate::Error>| {
                result.unwrap_or_else(|error| panic!("{label}: {error}"))
            };
            done(encoder.set_compute_pipeline_state(state));
            done(encoder.set_texture(Some(texture), 0));
            if let Some(sampler) = sampler {
                done(encoder.set_sampler_state(Some(sampler), 0));
            }
            done(encoder.set_buffer(Some(self.out), 0, 0));
            done(encoder.dispatch_threads([width, height, 1], [8, 8, 1]));
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(label, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{label}");
            bytes_of(self.out)
        }

        /// Blits `plane`'s texture into the output, packed, first filled with 0xff: its bytes.
        fn blit(&self, texture: &Texture, plane: &Plane) -> &[u8] {
            let label = &self.label;
            fill(self.out, |bytes| bytes.fill(0xff));
            let command_buffer = self.queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
            let layout = BufferLayout {
                offset: 0,
                bytes_per_row: u64::from(plane.width) * plane.texel,
                bytes_per_image: 0,
            };
            (encoder.copy_from_texture_to_buffer(
                texture,
                TexturePlace::default(),
                [plane.width, plane.height, 1],
                self.out,
                layout,
            ))
            .unwrap_or_else(|error| panic!("{label}: the blit: {error}"));
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(label, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{label}");
            bytes_of(self.out)
        }

        /// Prints the line of `plane`'s `access` and records a miss in `misses`.
        fn line(
            &self,
            (plane, access, writer, form): (&str, &str, &str, &str),
            (total, (wrong, first)): (u64, (u64, Option<String>)),
            misses: &mut Vec<String>,
        ) {
            let first = first.unwrap_or_else(|| "none".to_string());
            let line = format!(
                "M2V-SURFCHROMA {} {:?} {plane} {access} writer={writer} form={form} \
                 wrong={wrong} of {total} first={first}",
                self.name, self.handle
            );
            println!("{line}");
            if wrong > 0 {
                misses.push(line);
            }
        }

        /// Reads `picture`, which `writer` wrote, through the planes' `views` and `planes`: the
        /// luma by `read()` and a blit, the chroma by `read()`, a nearest and a linear sample at
        /// each texel's centre, and a blit.
        fn picture(
            &self,
            (picture, writer, form): (Picture, &str, &str),
            (views, planes): (&[Texture], &[Texture]),
            misses: &mut Vec<String>,
        ) {
            for (p, plane) in PLANES.iter().enumerate() {
                let size = (plane.width, plane.height);
                let total = u64::from(plane.width) * u64::from(plane.height);
                let want = |x, y| picture.codes(p, x, y);
                let mut accesses = vec![("read", self.read[0], None)];
                if p == 1 {
                    accesses.push(("sample_nearest", self.sample[0], Some(self.nearest)));
                    accesses.push(("sample_linear", self.sample[0], Some(self.linear)));
                }
                for (access, state, sampler) in accesses {
                    let bytes = self.dispatch(state, &views[p], sampler, size);
                    let tally = tally(size, |i| kernel_lanes(bytes, i), want);
                    self.line((plane.name, access, writer, form), (total, tally), misses);
                }
                let bytes = self.blit(&planes[p], plane);
                let got = |i: usize| {
                    let at = i * plane.texel as usize;
                    let half = |b: usize| u16::from_le_bytes([bytes[at + b], bytes[at + b + 1]]);
                    match plane.texel {
                        2 => [half(0), 0, 0, u16::MAX],
                        _ => [half(0), half(2), 0, u16::MAX],
                    }
                };
                let tally = tally(size, got, want);
                self.line((plane.name, "blit", writer, form), (total, tally), misses);
            }
        }
    }

    /// For each handle the device exports, the 4K 16-bit surface's planes read through a shader,
    /// through blits and through a `YCBCR10_420_2P` texture over its buffer, every texel compared
    /// exactly (the module docs). Its writers are a second Vulkan device importing the surface
    /// (`writer=other`) and the runtime's own blit (`writer=rt`), not a hardware video decoder.
    #[test]
    fn every_device_reads_an_exported_4k_16_bit_surface_s_planes_through_a_shader_exactly() {
        let library = match llvm_assemble_text(&module()) {
            Ok(bitcode) => Library::from_air(&bitcode).expect("the library"),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("the surface chroma kernels: {error:?}\n{}", module()),
        };
        let mut misses = Vec::new();
        each_device(Label::SurfaceChroma, |name, instance, device| {
            let physical = (devices_of_the_cfgs_kind(instance).into_iter())
                .map(|(_, physical)| physical)
                .find(|physical| physical.raw() == device.raw().physical_device)
                .expect("the device's physical device");
            let queue = device.new_command_queue(4).expect("a queue");
            let state = |kernel: &str| {
                let function = library.function(kernel).expect("the kernel");
                let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                    FunctionDescriptor::new(function),
                ));
                (device
                    .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
                .unwrap_or_else(|error| panic!("{name}: {kernel}: {error}"))
            };
            let read = SCALES.map(|(suffix, _)| state(&format!("codes_read_{suffix}")));
            let sample = SCALES.map(|(suffix, _)| state(&format!("codes_sample_{suffix}")));
            let first = IndexClass::Texture.range().start;
            let _textures = (device.grant_indices(IndexClass::Texture, first, 3))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let _samplers = (device.grant_indices(IndexClass::Sampler, 1, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let nearest = (device.new_sampler_state(&SamplerDescriptor::new(), 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut d = SamplerDescriptor::new();
            d.min_filter = SamplerMinMagFilter::Linear;
            d.mag_filter = SamplerMinMagFilter::Linear;
            let linear =
                (device.new_sampler_state(&d, 2)).unwrap_or_else(|error| panic!("{name}: {error}"));
            let luma = &PLANES[0];
            let (_out_block, out) = shared(&device, u64::from(luma.width * luma.height) * 8);
            let foreign = device
                .extensions()
                .iter()
                .any(|n| n.as_c_str() == ash::ext::queue_family_foreign::NAME);
            for (row, handle, pitch_multiple, start_multiple) in ROWS {
                if !device.core().exports.offers(handle) || (handle.foreign() && !foreign) {
                    println!("M2V-SURFCHROMA {name} {handle:?} not exported");
                    continue;
                }
                let label = format!("{name}: {row} {handle:?}");
                let specs = PLANES.each_ref().map(|p| {
                    let mut descriptor =
                        TextureDescriptor::new(TextureType::Type2D, p.format, p.width, p.height);
                    descriptor.usage = TextureUsage::RENDER_TARGET | TextureUsage::SHADER_READ;
                    PlaneSpec {
                        descriptor,
                        index: None,
                        rows_below: 0,
                    }
                });
                let spec = SurfaceSpec {
                    handle,
                    pitch_multiple,
                    start_multiple,
                    planes: &specs,
                    modifiers: &[],
                };
                let (surface, export) = (device.new_exported_surface(&spec))
                    .unwrap_or_else(|error| panic!("{label}: {error}"));
                let (form, layout, total) =
                    (export.form, export.planes.clone(), export.export.size);
                for (p, texture) in surface.planes().iter().enumerate() {
                    place((name, handle), (p, texture, layout[p]), form, &device);
                }
                let views: Vec<Texture> = (surface.planes().iter().zip(&PLANES).zip(first..))
                    .map(|((texture, plane), index)| {
                        (texture.new_texture_view(
                            plane.format,
                            TextureType::Type2D,
                            0..1,
                            0..1,
                            Some(index),
                        ))
                        .unwrap_or_else(|error| panic!("{label}: {}'s view: {error}", plane.name))
                    })
                    .collect();
                (surface.wait_until_ready())
                    .unwrap_or_else(|error| panic!("{label}: the ready wait: {error}"));
                let other = Device::new(&physical, Default::default())
                    .unwrap_or_else(|error| panic!("{label}: the second device: {error}"));
                let other_queue = other.new_command_queue(4).expect("a queue");
                let imported = import(&other, handle, export);
                let other = Other {
                    device: other,
                    queue: other_queue,
                    import: imported,
                    external: handle.family(),
                };
                let (_theirs_block, theirs) = shared(&other.device, total);
                let reader = Reader {
                    name,
                    handle,
                    label: label.clone(),
                    queue: &queue,
                    out: &out,
                    read: [&read[0], &read[1]],
                    sample: [&sample[0], &sample[1]],
                    nearest: &nearest,
                    linear: &linear,
                };
                let form = form_name(form);
                let planes = surface.planes();

                // The other API's picture, handed over.
                fill(&theirs, |bytes| Picture::Theirs.lay(&layout, bytes));
                other.write(&label, &theirs);
                (surface.external_writes_done())
                    .unwrap_or_else(|error| panic!("{label}: the mark: {error}"));
                let read_by = (Picture::Theirs, "other", form.as_str());
                reader.picture(read_by, (&views, planes), &mut misses);

                // rt's picture, blitted into the surface's buffer.
                let buffer = (surface.buffer())
                    .unwrap_or_else(|error| panic!("{label}: the buffer: {error}"));
                let (_mine_block, mine) = shared(&device, buffer.length());
                fill(&mine, |bytes| Picture::Ours.lay(&layout, bytes));
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
                (encoder.copy_from_buffer_to_buffer(&mine, 0, &buffer, 0, buffer.length()))
                    .unwrap_or_else(|error| panic!("{label}: the buffer's write: {error}"));
                encoder.end_encoding();
                command_buffer.commit().expect("a commit");
                finished(&label, &command_buffer);
                assert_eq!(command_buffer.error(), None, "{label}");
                let read_by = (Picture::Ours, "rt", form.as_str());
                reader.picture(read_by, (&views, planes), &mut misses);

                // The other API's 10-bit picture through a `YCBCR10_420_2P` texture over the
                // surface's buffer.
                if !device.core().translator.profile().second_planes() {
                    println!(
                        "M2V-SURFCHROMA {name} {handle:?} ycbcr refused: no second-plane array"
                    );
                } else {
                    fill(&theirs, |bytes| Picture::TenBit.lay(&layout, bytes));
                    other.write(&label, &theirs);
                    (surface.external_writes_done())
                        .unwrap_or_else(|error| panic!("{label}: the mark: {error}"));
                    let mut d = TextureDescriptor::new(
                        TextureType::Type2D,
                        PixelFormat::YCBCR104202P,
                        luma.width,
                        luma.height,
                    );
                    d.usage = TextureUsage::SHADER_READ;
                    let places = [0, 1].map(|p| (layout[p].offset, layout[p].row_pitch));
                    let conversion = (YCbCrRange::Video, YCbCrMatrix::Bt709);
                    let texture =
                        (buffer.new_ycbcr_texture(&d, Some(first + 2), places, conversion))
                            .unwrap_or_else(|error| panic!("{label}: the YCbCr texture: {error}"));
                    let chroma = (texture.object().plane_texture()).expect("its chroma plane");
                    let [luma_form, chroma_form] = [texture.object(), chroma].map(|plane| {
                        match plane.copied_over().map(|(_, copy)| copy.kind.cause) {
                            None => "in_place".to_string(),
                            Some(cause) => format!("copy:{cause:?}"),
                        }
                    });
                    let form = format!("{chroma_form} luma_form={luma_form}");
                    let size = (luma.width, luma.height);
                    let total = u64::from(luma.width) * u64::from(luma.height);
                    for (access, state, sampler) in [
                        ("read", &read[1], None),
                        ("sample_nearest", &sample[1], Some(&nearest)),
                    ] {
                        let bytes = reader.dispatch(state, &texture, sampler, size);
                        let tally = tally(size, |i| kernel_lanes(bytes, i), ycbcr_texel);
                        let what = ("ycbcr", access, "other", form.as_str());
                        reader.line(what, (total, tally), &mut misses);
                    }
                    drop(texture);
                }
                drop((views, buffer, other, surface));
            }
        });
        assert!(misses.is_empty(), "wrong texels: {misses:#?}");
    }

    /// The linear images the probe reads: a format, its texel bytes and a width.
    const PITCHES: [(PixelFormat, u64, u32); 6] = [
        (PixelFormat::RGBA8Unorm, 4, 2448),
        (PixelFormat::RGBA8Unorm, 4, 2449),
        (PixelFormat::RGBA8Unorm, 4, 4096),
        (PixelFormat::RGBA8Unorm, 4, 8192),
        (PixelFormat::RG16Unorm, 4, 1920),
        (PixelFormat::R16Unorm, 2, 3840),
    ];

    /// Prints, per device, the linear layout of each of `PITCHES` that the alignment answer reads
    /// (the module docs): a per-card record. It asserts nothing.
    #[test]
    fn every_device_prints_the_linear_layouts_its_alignment_answer_reads() {
        each_device(Label::LinearPitch, |name, _, device| {
            for (format, texel, width) in PITCHES {
                let answer = (device.minimum_linear_texture_alignment(format))
                    .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"));
                let mut d = TextureDescriptor::new(TextureType::Type2D, format, width, 3);
                d.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
                let row = u64::from(width) * texel;
                let laid = match device.linear_layout_of(&d) {
                    Some((layout, align)) => {
                        let rounded =
                            layout.offset == 0 && layout.row_pitch == row.next_multiple_of(answer);
                        format!(
                            "pitch={} offset={} size={} mem_align={align} \
                             in_place_if_rounded={}",
                            layout.row_pitch,
                            layout.offset,
                            layout.size,
                            if rounded { "yes" } else { "no" }
                        )
                    }
                    None => "pitch=none: no linear image".to_string(),
                };
                println!(
                    "M2V-LINEARPITCH {name} {format:?} width={width} answer={answer} row={row} \
                     {laid}"
                );
            }
        });
    }
}
