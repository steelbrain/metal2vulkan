//! A texture made for shader writes whose own format the device does not store through a storage
//! image written without a format, or that the runtime holds through another format, is written
//! through a view of its format's storage alias (`metal::format::storage_choice`) at a function's
//! slot, which converts there; its image keeps its own format and lists the alias only where it is
//! made for shader writes.
//!
//! Under a device cfg, on every device of the cfg's kind, with the device's own description and
//! with a stand-in that stores none of `B8G8R8A8_UNORM`, `A2R10G10B10_UNORM_PACK32` and
//! `E5B9G9R9_UFLOAT_PACK32` through a storage image and holds no `A8_UNORM` image
//! ([`aliased`]), through the owned fixtures `fpv_srgb_storage` and `fpv_srgb_draw_storage` over a
//! [`WIDTH`] by 1 texture of each format of [`CASES`]:
//!
//! - a kernel's `access::write` slot (`fpv_srgb_write`), a fragment function's
//!   (`fpv_srgb_fragment_write` behind `fpv_srgb_cover`'s triangle) and a kernel's
//!   `access::read_write` slot (`fpv_srgb_update`) each write the texture, and its bytes hold
//!   Metal's ([`stored`]): exactly, but an `RGB9E5Float` texture the device stores itself, whose
//!   conversion is the device's, each channel within one step of its 9-bit mantissa;
//! - a kernel's `access::read_write` slot then reads each texel back (`fpv_srgb_read_write`) as
//!   the format's texel read decodes the bytes ([`read`]), within `2^-20` or one `1/8192` table
//!   step for signed sRGB. Metal defines
//!   `read_write` reads for its read-write tier formats alone, and none of these is one, so the
//!   reference is the format's `access::read`. Where the runtime's own query of the texture at
//!   that slot rules the read out ([`slot_gap`], `TextureObject::storage_gap` as the compute
//!   encoder asks it: a storage element read without a format, of a format whose optimal tiling
//!   lacks `VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT`, as `BGRA8Unorm`'s does on ANV
//!   before Gfx12.5), the dispatch is that `Gap::StorageElement` at slot 0 instead
//!   (`StorageElementCase::ReadWithoutFormat`), the runtime README's known gap of textures; and
//!   only for a texture the device stores in its own format of [`CASES`] whose optimal tiling,
//!   as the device itself answers, lacks the bit: never for one held through another format (its
//!   storage alias, which the dispatch's variant declares the slot as, or the RGBA or red view of
//!   a read-write tier format, whose reads the floor holds, `tests::read_write_tier`);
//! - the texture's image lists its alias for views ([`CASES`]) exactly where the texture is made
//!   for shader writes and the device does not store its own format, and lists nothing more than
//!   a texture of the same format made for shader reads alone does otherwise: a `BGRA8Unorm`
//!   texture of a device that stores `B8G8R8A8_UNORM` keeps its image, and no texture that shaders
//!   do not write is made mutable for an alias, but one held as its word lists the word's format.
//!
//! Where the device's own image format query does not make the image with
//! `VK_IMAGE_CREATE_EXTENDED_USAGE_BIT` and the storage usage for its alias's view ([`extends`]),
//! as Intel's Windows driver for the UHD Graphics 630 does not make `BGR10A2Unorm`'s, the texture
//! has no alias: its image lists none, and each of those writes is `Gap::StorageElement` at the
//! slot (`StorageElementCase::Absent`), its bytes unchanged. Each device runs once more, with the
//! stand-in, as one whose query refuses that image (`Stands::extended_storage_refused`).
//!
//! And through the owned kernel that writes an argument buffer's `texture2d<float, write>`
//! (`tests::storage_element`'s `argument_write`), with the stand-in, for each format of [`CASES`]
//! and `RGBA8Unorm_sRGB`: the kernel's write of a texture no declaration names is dropped, its
//! bytes unchanged and the validation layer silent; after `use_resource` with a write usage the
//! dispatch stores Metal's bytes, or is `Gap::StorageElement` with no slot and
//! `StorageElementCase::Absent` where the texture has no alias; the same texture's write at
//! `fpv_srgb_write`'s slot runs, or is refused where it has none.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::hazard::Access;
    use crate::tests::command::on_device::{each_device, each_device_with, ran};
    use crate::tests::draw::on_device::{fixture, put, stage, texels_of, Buffers};
    use crate::tests::indirect::on_device::commands;
    use crate::tests::srgb_twin::on_device::{
        dispatch, draw, half, render_state, state, unhalf, WIDTH,
    };
    use crate::tests::storage_element::on_device::{place_id, ARGUMENT_KERNELS};
    use crate::tests::texture_buffers::on_device::described;
    use crate::texture::{StorageGap, TextureObject};
    use crate::{
        ComputePipelineDescriptor, ComputePipelineState, Device, DispatchType, Error, Gap,
        IndexClass, IndirectCommandBufferDescriptor, IndirectCommandType, Library, Metrics,
        PixelFormat, Resource, ResourceUsage, StorageElementCase, StorageMode, Texture,
        TextureBacking, TextureDescriptor, TextureType, TextureUsage,
    };
    use metal2vulkan::device::{DeviceDescription, FormatUsage, VkFeature};
    use metal2vulkan::metal::format::ExtendedRange;
    use metal2vulkan::vk;
    use metal2vulkan_devtools::llvm_assemble_text;

    /// Each format written: its texel's bytes, the format its image holds where the device stores
    /// it directly (`None` for a format always held through another), and its storage alias, the
    /// format of the view a slot writes it through where it does not (`None` where that is the
    /// image's own format, which the texture's image is then made of).
    type Case = (PixelFormat, usize, Option<vk::Format>, Option<vk::Format>);
    const CASES: [Case; 10] = [
        (
            PixelFormat::BGRA8Unorm,
            4,
            Some(vk::Format::B8G8R8A8_UNORM),
            Some(vk::Format::R8G8B8A8_UNORM),
        ),
        (PixelFormat::A8Unorm, 1, Some(vk::Format::A8_UNORM), None),
        (
            PixelFormat::BGR10A2Unorm,
            4,
            Some(vk::Format::A2R10G10B10_UNORM_PACK32),
            Some(vk::Format::A2B10G10R10_UNORM_PACK32),
        ),
        (
            PixelFormat::RGB9E5Float,
            4,
            Some(vk::Format::E5B9G9R9_UFLOAT_PACK32),
            Some(vk::Format::R32_UINT),
        ),
        (PixelFormat::RGBX8Unorm, 4, None, None),
        (PixelFormat::RGBX16Float, 8, None, None),
        (PixelFormat::BGR10XR, 4, None, Some(vk::Format::R32_UINT)),
        (
            PixelFormat::BGR10XRSRGB,
            4,
            None,
            Some(vk::Format::R32_UINT),
        ),
        (
            PixelFormat::BGRA10XR,
            8,
            None,
            Some(vk::Format::R16G16B16A16_UINT),
        ),
        (
            PixelFormat::BGRA10XRSRGB,
            8,
            None,
            Some(vk::Format::R16G16B16A16_UINT),
        ),
    ];

    /// The padded 10-bit formats written beside [`CASES`], each held directly in its own format.
    const PADDED: [Case; 2] = [
        (PixelFormat::R10UnormX6, 2, None, None),
        (PixelFormat::RG10UnormX12, 4, None, None),
    ];

    /// As a device that stores none of `B8G8R8A8_UNORM`, `A2R10G10B10_UNORM_PACK32` and
    /// `E5B9G9R9_UFLOAT_PACK32` through a storage image answers (the GTX 1080's driver, for one,
    /// writes `B8G8R8A8_UNORM` without a format nowhere), and one that holds no `A8_UNORM` image.
    fn aliased(mut d: DeviceDescription) -> DeviceDescription {
        use vk::FormatFeatureFlags2 as F;
        let storage =
            F::STORAGE_IMAGE | F::STORAGE_READ_WITHOUT_FORMAT | F::STORAGE_WRITE_WITHOUT_FORMAT;
        for format in [
            vk::Format::B8G8R8A8_UNORM,
            vk::Format::A2R10G10B10_UNORM_PACK32,
            vk::Format::E5B9G9R9_UFLOAT_PACK32,
        ] {
            if let Some(properties) = d.formats.formats.get_mut(&format) {
                properties.optimal_tiling = properties.optimal_tiling.difference(storage);
                properties.linear_tiling = properties.linear_tiling.difference(storage);
            }
        }
        d.formats.formats.remove(&vk::Format::A8_UNORM);
        d
    }

    /// Whether the device, as its translator's description answers, stores `format` through a
    /// storage image written without a format.
    fn stores(device: &Device, format: vk::Format) -> bool {
        let profile = device.translator().profile();
        profile.supports_format(format, FormatUsage::StorageImage)
            && profile.supports_format(format, FormatUsage::StorageImageWriteWithoutFormat)
    }

    /// Whether the device holds a texture of `own` (a case's second field) through its alias.
    fn through_alias(device: &Device, own: Option<vk::Format>) -> bool {
        own.is_none_or(|own| !stores(device, own))
    }

    /// Whether the device's own image format query makes the image of `texture`, made for shader
    /// writes, whose own format the device does not store, for its storage alias's views: `alias`,
    /// beside the image's own format, mutable, with `VK_IMAGE_CREATE_EXTENDED_USAGE_BIT` and the
    /// storage usage beside the copies', the sampled one and, where the format's features hold it,
    /// the colour attachment's, which a pass that resolves into the texture takes. An image of the
    /// alias's own format asks nothing more. Prints a refused query, and the answer without the
    /// attachment usage.
    fn extends(name: &str, device: &Device, texture: &Texture, alias: Option<vk::Format>) -> bool {
        type U = ash::vk::ImageUsageFlags;
        type C = ash::vk::ImageCreateFlags;
        let held = texture.format();
        let Some(alias) = alias.map(ash::vk::Format::from).filter(|&f| f != held) else {
            return true;
        };
        let ask = |usage| {
            let query = crate::facts::ImageQuery {
                format: held,
                ty: ash::vk::ImageType::TYPE_2D,
                tiling: ash::vk::ImageTiling::OPTIMAL,
                usage,
                flags: C::MUTABLE_FORMAT | C::EXTENDED_USAGE,
                view_formats: vec![held, alias],
            };
            device.core().image_format_properties(&query).is_some()
        };
        let plain = U::TRANSFER_SRC | U::TRANSFER_DST | U::SAMPLED | U::STORAGE;
        let (_, optimal) = device.core().format_features(held);
        let attachment = match optimal.contains(ash::vk::FormatFeatureFlags2::COLOR_ATTACHMENT) {
            true => U::COLOR_ATTACHMENT,
            false => U::empty(),
        };
        let taken = ask(plain | attachment);
        if !taken {
            println!(
                "{name}: no {:?} image extended for the storage of its {:?} views; without the \
                 attachment usage: {}",
                vk::Format::from_raw(held.as_raw()),
                vk::Format::from_raw(alias.as_raw()),
                ask(plain)
            );
        }
        taken
    }

    /// Whether `result` is the refusal of a write of a texture of `format` with no storage element
    /// on the device, at slot 0.
    fn absent_at_slot(result: &Result<(), Error>, format: PixelFormat) -> bool {
        matches!(
            result,
            Err(Error::Unsupported(Gap::StorageElement {
                slot: Some(0),
                pixel_format,
                case: StorageElementCase::Absent,
                backing: TextureBacking::Texture,
            })) if *pixel_format == format
        )
    }

    /// [`each_device_with`] the description of a device that stores few formats ([`aliased`]),
    /// whose image format query makes no `BGR10A2Unorm` image for its alias's views.
    fn each_device_unextended(mut body: impl FnMut(&str, &Device)) {
        each_device_with(described(aliased), |name, _, device| {
            (device.core().stands.extended_storage_refused)
                .store(true, std::sync::atomic::Ordering::Relaxed);
            body(name, &device);
        });
    }

    /// What the compute encoder's dispatch of `state` answers for `texture` at texture slot 0,
    /// asked as the encoder asks it of a slot the kernel writes or reads as storage: nothing where
    /// the texture is written through its storage alias, which the state's variant declares the
    /// slot as; else [`TextureObject::storage_gap`] of a write and a read without a format where
    /// the state's interface declares the slot without one.
    fn slot_gap(state: &ComputePipelineState, texture: &Texture) -> Option<StorageGap> {
        let interface = &state.inner.compiled.whole.interface;
        let &(_, access) = interface.textures.iter().find(|&&(slot, _)| slot == 0)?;
        let read = interface.storage_reads.contains(&0);
        let formatless = interface.formatless.contains(&0);
        if (access == Access::Read && !read) || texture.alias().is_some() {
            return None;
        }
        texture.storage_gap(formatless && access.writes(), formatless && read)
    }

    /// The 8-bit code Metal stores for `v`.
    fn unorm(v: f32, max: f64) -> u64 {
        (f64::from(v).clamp(0.0, 1.0) * max).round() as u64
    }

    /// The extended-range code Metal stores for `v`: its exact product with 510 rounded to
    /// nearest even plus 384, clamped to the codes (alpha to `[384, 894]`); a NaN 384.
    fn xr(v: f32, alpha: bool) -> u64 {
        if v.is_nan() {
            return 384;
        }
        let code = (f64::from(v) * 510.0).round_ties_even() + 384.0;
        match alpha {
            true => code.clamp(384.0, 894.0) as u64,
            false => code.clamp(0.0, 1023.0) as u64,
        }
    }

    /// `RGB9E5Float`'s word as Metal stores `v` (`StorageImageClass::SharedExponentBits`): each
    /// channel clamped to `[0, 65408]` (a NaN or a negative value 0), the shared exponent of the
    /// largest, each mantissa the channel times `2^(24 - e)` truncated.
    fn rgb9e5(v: [f32; 4]) -> u32 {
        let clamped = |x: f32| match x.is_nan() || x.is_sign_negative() {
            true => 0.0,
            false => x.min(65408.0),
        };
        let [r, g, b] = [clamped(v[0]), clamped(v[1]), clamped(v[2])];
        let largest = r.max(g).max(b);
        let e = (((largest.to_bits() >> 23) as i32) - 127).max(-16) + 16;
        let scale = 2f32.powi(24 - e);
        let m = |x: f32| (x * scale) as u32;
        m(r) | m(g) << 9 | m(b) << 18 | (e as u32) << 27
    }

    /// `RGB9E5Float`'s word's value: each channel `m · 2^(e - 24)`, alpha 1.
    fn unrgb9e5(word: u32) -> [f32; 4] {
        let scale = 2f32.powi((word >> 27) as i32 - 24);
        let m = |at: u32| ((word >> at) & 0x1ff) as f32 * scale;
        [m(0), m(9), m(18), 1.0]
    }

    /// The values written to a texture of `format`, a texel each: two past either end of a
    /// normalized range, then values whose codes the format holds exactly; of `BGR10_XR_sRGB` the
    /// last texels' colours are [`near_steps`].
    fn values(format: PixelFormat) -> Vec<[f32; 4]> {
        let mut out = vec![[-1.0, 2.0, 1.5, 1.25], [0.0, -0.5, 1.0, -0.25]];
        for i in 2..WIDTH {
            let codes = |max: u32| [0, 1, 2].map(|k| (i * 16 + k * 211 + i * i) % (max + 1));
            let texel = match format {
                PixelFormat::BGR10A2Unorm => {
                    let c = codes(1023).map(|c| c as f32 / 1023.0);
                    [c[0], c[1], c[2], (i % 4) as f32 / 3.0]
                }
                PixelFormat::RGB9E5Float if i == 2 => [70000.0, 1e-9, 3.0, 0.0],
                PixelFormat::RGB9E5Float => {
                    [i as f32 * 0.37, (i * i) as f32 / 64.0, 1.0 / i as f32, 0.5]
                }
                PixelFormat::RGBX16Float => {
                    [i as f32 / 64.0, -(i as f32) / 16.0, i as f32 * 2.0, 0.5]
                }
                PixelFormat::BGR10XRSRGB => {
                    let form = ExtendedRange::Bgr10 { srgb: true };
                    let [r, g, b] =
                        codes(1023).map(|c| form.read_value(c, false).expect("XR code"));
                    [r, g, b, 1.0]
                }
                PixelFormat::BGRA10XRSRGB => {
                    let form = ExtendedRange::Bgra10 { srgb: true };
                    let read = |c, alpha| form.read_value(c, alpha).expect("XR code");
                    let c = codes(1023).map(|c| read(c, false));
                    [c[0], c[1], c[2], read(384 + (i * 8) % 511, true)]
                }
                PixelFormat::BGR10XR | PixelFormat::BGRA10XR => {
                    let value = |c: u32| ((f64::from(c) - 384.0) / 510.0) as f32;
                    let c = codes(1023).map(value);
                    [c[0], c[1], c[2], value(384 + (i * 8) % 511)]
                }
                _ => {
                    let c = codes(255).map(|c| c as f32 / 255.0);
                    [c[0], c[1], c[2], (i * 3) as f32 / 255.0]
                }
            };
            out.push(texel);
        }
        if crate::texture::srgb_codes(format) {
            let steps = near_steps();
            let mut texels = out.iter_mut().rev();
            for lanes in steps.chunks(3) {
                let texel = texels.next().expect("a texel for each three steps");
                texel[..lanes.len()].copy_from_slice(lanes);
            }
        }
        out
    }

    /// Values, whole `1 / 8192`s from 0 to 2, a `BGR10_XR_sRGB` write of which is the likeliest to
    /// store the code beside Metal's: those a transfer by the MSL's `1 / 2.4` misses, and those
    /// whose transfer by the power of Metal's table lies within 1/2000 of a code of a tie, where a
    /// `Pow` a few `f32` steps off stores the neighbour. The shader takes the five nearest from its
    /// own rows, so every device stores Metal's code for each.
    fn near_steps() -> Vec<f32> {
        let form = ExtendedRange::Bgr10 { srgb: true };
        let offset = |v: f64, power: f64| match v <= 0.003_130_8 {
            true => v * 12.92 * 510.0,
            false => (1.055 * v.powf(power) - 0.055) * 510.0,
        };
        let steps: Vec<f32> = (0..=2 * 8192u32)
            .filter(|&step| {
                let v = f64::from(step) / 8192.0;
                let code = offset(v, 1.0 / 2.4).round_ties_even().min(639.0) as u32 + 384;
                let offset = offset(v, 0.41666);
                form.write_code(v as f32, false) != Some(code)
                    || offset < 640.0 && (offset.fract() - 0.5).abs() < 5e-4
            })
            .map(|step| step as f32 / 8192.0)
            .collect();
        for step in [1945, 6659, 6921, 8694, 11716] {
            assert!(steps.contains(&(step as f32 / 8192.0)), "step {step}");
        }
        steps
    }

    /// The bytes Metal stores for `v` written to a texture of `format`.
    fn stored(format: PixelFormat, v: [f32; 4]) -> Vec<u8> {
        let [r, g, b, a] = v;
        let u8s = |codes: [u64; 4]| codes.map(|c| c as u8).to_vec();
        match format {
            PixelFormat::BGRA8Unorm => u8s([b, g, r, a].map(|v| unorm(v, 255.0))),
            PixelFormat::A8Unorm => vec![unorm(a, 255.0) as u8],
            PixelFormat::RGBX8Unorm => u8s([r, g, b, g].map(|v| unorm(v, 255.0))),
            PixelFormat::BGR10A2Unorm => {
                let c = |v| unorm(v, 1023.0) as u32;
                let word = c(b) | c(g) << 10 | c(r) << 20 | (unorm(a, 3.0) as u32) << 30;
                word.to_le_bytes().to_vec()
            }
            PixelFormat::RGB9E5Float => rgb9e5(v).to_le_bytes().to_vec(),
            PixelFormat::RGBX16Float => [r, g, b, g]
                .iter()
                .flat_map(|&v| half(v).to_le_bytes())
                .collect(),
            PixelFormat::R10UnormX6 | PixelFormat::RG10UnormX12 => {
                let lane = |x| ((unorm(x, 1023.0) as u16) << 6).to_le_bytes();
                let mut bytes = lane(r).to_vec();
                if format == PixelFormat::RG10UnormX12 {
                    bytes.extend(lane(g));
                }
                bytes
            }
            PixelFormat::BGR10XR | PixelFormat::BGR10XRSRGB => {
                let form = ExtendedRange::of_codes(format).expect("XR format");
                let c = |v| form.write_code(v, false).expect("XR code");
                (c(b) | c(g) << 10 | c(r) << 20 | 3 << 30)
                    .to_le_bytes()
                    .to_vec()
            }
            PixelFormat::BGRA10XR | PixelFormat::BGRA10XRSRGB => {
                let form = ExtendedRange::Bgra10 { srgb: true };
                let c = |v, alpha| match format == PixelFormat::BGRA10XRSRGB && !alpha {
                    true => u64::from(form.write_code(v, false).expect("XR code")) << 6,
                    false => xr(v, alpha) << 6,
                };
                let word = c(b, false) | c(g, false) << 16 | c(r, false) << 32 | c(a, true) << 48;
                word.to_le_bytes().to_vec()
            }
            other => panic!("no case of {other:?}"),
        }
    }

    /// The value a texel read of `bytes`, a texel of `format`, gives.
    fn read(format: PixelFormat, bytes: &[u8]) -> [f32; 4] {
        let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"));
        let code = |at: usize| f32::from(bytes[at]) / 255.0;
        let xr = |c: u64| ((c as f64 - 384.0) / 510.0) as f32;
        match format {
            PixelFormat::BGRA8Unorm => [code(2), code(1), code(0), code(3)],
            PixelFormat::A8Unorm => [0.0, 0.0, 0.0, code(0)],
            PixelFormat::RGBX8Unorm => [code(0), code(1), code(2), 1.0],
            PixelFormat::BGR10A2Unorm => {
                let w = word(0);
                let c = |at: u32| ((w >> at) & 0x3ff) as f32 / 1023.0;
                [c(20), c(10), c(0), (w >> 30) as f32 / 3.0]
            }
            PixelFormat::RGB9E5Float => unrgb9e5(word(0)),
            PixelFormat::RGBX16Float => {
                let h = |at: usize| unhalf(u16::from_le_bytes([bytes[at], bytes[at + 1]]));
                [h(0), h(2), h(4), 1.0]
            }
            PixelFormat::R10UnormX6 | PixelFormat::RG10UnormX12 => {
                let lane = |at: usize| {
                    f32::from(u16::from_le_bytes([bytes[at], bytes[at + 1]]) >> 6) / 1023.0
                };
                [
                    lane(0),
                    if bytes.len() == 4 { lane(2) } else { 0.0 },
                    0.0,
                    1.0,
                ]
            }
            PixelFormat::BGR10XR | PixelFormat::BGR10XRSRGB => {
                let form = ExtendedRange::of_codes(format).expect("XR format");
                let c = |shift: u32| {
                    form.read_value((word(0) >> shift) & 0x3ff, false)
                        .expect("XR code")
                };
                [c(20), c(10), c(0), 1.0]
            }
            PixelFormat::BGRA10XR | PixelFormat::BGRA10XRSRGB => {
                let form = ExtendedRange::Bgra10 { srgb: true };
                let w = u64::from(word(0)) | u64::from(word(4)) << 32;
                let code = |at: u32| (w >> (at + 6)) & 0x3ff;
                let c = |at| match format {
                    PixelFormat::BGRA10XR => xr(code(at)),
                    _ => form.read_value(code(at) as u32, false).expect("XR code"),
                };
                [c(32), c(16), c(0), xr(code(48)).clamp(0.0, 1.0)]
            }
            other => panic!("no case of {other:?}"),
        }
    }

    /// Whether `got`, a texel of `format`, is Metal's `want`: exactly, or, for an `RGB9E5Float`
    /// texture the device stores itself (`direct`), each channel within one step of its 9-bit
    /// mantissa.
    fn matches(format: PixelFormat, direct: bool, got: &[u8], want: &[u8]) -> bool {
        if !(direct && format == PixelFormat::RGB9E5Float) {
            return got == want;
        }
        let [got, want] = [got, want].map(|b| read(format, b));
        let step = want[..3].iter().fold(0f32, |m, &c| m.max(c)) / 256.0;
        (0..3).all(|c| (got[c] - want[c]).abs() <= step)
    }

    /// The textures' descriptor: [`WIDTH`] by 1, of `format` and `usage`, Shared.
    fn descriptor(format: PixelFormat, usage: TextureUsage) -> TextureDescriptor {
        let mut d = TextureDescriptor::new(TextureType::Type2D, format, WIDTH, 1);
        d.usage = usage;
        d.storage_mode = StorageMode::Shared;
        d
    }

    /// The texture's bytes, `bytes` a texel.
    fn bytes_of(texture: &Texture, bytes: usize) -> Vec<u8> {
        texels_of(texture, 0, 0, WIDTH as usize * bytes)
    }

    /// Each case written at a kernel's write slot, a fragment function's and a kernel's
    /// `read_write` slot, its bytes compared with Metal's, then read back through the
    /// `read_write` slot, or that read refused where [`slot_gap`] rules it out.
    fn writes(
        name: &str,
        device: &Device,
        kernels: &Library,
        draws: &Library,
        cases: impl IntoIterator<Item = Case>,
    ) {
        let _grant = (device.grant_indices(IndexClass::Texture, 1, 3))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let mut buffers = Buffers::new(device);
        let width = buffers.of(device, &WIDTH.to_le_bytes());
        let write = state(device, kernels, "fpv_srgb_write");
        let update = state(device, kernels, "fpv_srgb_update");
        let read_back = state(device, kernels, "fpv_srgb_read_write");
        let fragment = render_state(
            name,
            device,
            draws,
            ("fpv_srgb_cover", Some("fpv_srgb_fragment_write")),
        );
        let (mut through, mut refused, mut absent) = (Vec::new(), Vec::new(), Vec::new());
        for (format, len, own, alias) in cases {
            let direct = !through_alias(device, own);
            let texels = values(format);
            let bytes: Vec<u8> = (texels.iter().flatten())
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let values = buffers.of(device, &bytes);
            let want: Vec<u8> = texels.iter().flat_map(|&v| stored(format, v)).collect();
            let make = |index, usage| {
                (device.new_texture(&descriptor(format, usage), Some(index)))
                    .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"))
            };
            let check = |how: &str, texture: &Texture| {
                let got = bytes_of(texture, len);
                for (i, (got, want)) in got.chunks(len).zip(want.chunks(len)).enumerate() {
                    assert!(
                        matches(format, direct, got, want),
                        "{name}: {format:?} {how}: texel {i}, {:?}: stored {got:?}, Metal's \
                         {want:?}",
                        texels[i]
                    );
                }
            };
            let written = make(1, TextureUsage::SHADER_WRITE);
            if !direct && !extends(name, device, &written, alias) {
                let before = bytes_of(&written, len);
                let usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
                let updated = make(3, usage);
                for (how, result) in [
                    (
                        "a kernel",
                        dispatch(device, &write, &written, &values, &width),
                    ),
                    (
                        "a fragment function",
                        draw(device, (&fragment, true), &written, &values, &width),
                    ),
                    (
                        "a read_write slot",
                        dispatch(device, &update, &updated, &values, &width),
                    ),
                ] {
                    assert!(
                        absent_at_slot(&result, format),
                        "{name}: {format:?} written by {how} with no storage element: {result:?}"
                    );
                }
                assert_eq!(
                    bytes_of(&written, len),
                    before,
                    "{name}: {format:?}: a refused write landed"
                );
                absent.push(format);
                continue;
            }
            if !direct {
                through.push(format);
            }
            (dispatch(device, &write, &written, &values, &width))
                .unwrap_or_else(|error| panic!("{name}: {format:?}: the kernel's write: {error}"));
            check("written by a kernel", &written);
            let drawn = make(2, TextureUsage::SHADER_WRITE);
            (draw(device, (&fragment, true), &drawn, &values, &width)).unwrap_or_else(|error| {
                panic!("{name}: {format:?}: the fragment function's write: {error}")
            });
            check("written by a fragment function", &drawn);
            let updated = make(3, TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE);
            (dispatch(device, &update, &updated, &values, &width)).unwrap_or_else(|error| {
                panic!("{name}: {format:?}: the read_write slot's write: {error}")
            });
            check("written through a read_write slot", &updated);
            let out = buffers.of(device, &vec![0; WIDTH as usize * 16]);
            let gap = slot_gap(&read_back, &updated);
            match (gap, dispatch(device, &read_back, &updated, &out, &width)) {
                (None, Ok(())) => {}
                (
                    Some(gap),
                    Err(Error::Unsupported(Gap::StorageElement {
                        slot: Some(0),
                        pixel_format,
                        case,
                        backing,
                    })),
                ) if (pixel_format, case, backing) == (gap.pixel_format, gap.case, gap.backing) => {
                    // Only a texture held in its own format, never through another, and only
                    // where the device's own answer for that format lacks the read.
                    let held = vk::Format::from_raw(updated.format().as_raw());
                    let (_, optimal) = device.core().format_features(updated.format());
                    let bit = ash::vk::FormatFeatureFlags2::STORAGE_READ_WITHOUT_FORMAT;
                    let reads = optimal.contains(bit);
                    assert!(
                        case == StorageElementCase::ReadWithoutFormat
                            && direct
                            && own == Some(held)
                            && !reads,
                        "{name}: {format:?}: the read_write slot's read refused ({case:?}) for a \
                         texture held in {held:?}, the device storing its own format {direct}, \
                         its optimal tiling reading it without a format {reads}"
                    );
                    refused.push(format);
                    continue;
                }
                (gap, other) => panic!(
                    "{name}: {format:?}: the read_write slot's read, which the runtime's query \
                     refuses as {:?}: {other:?}",
                    gap.map(|gap| gap.case)
                ),
            }
            let contents = out.contents().expect("a Shared buffer");
            let mut reads = vec![0u8; WIDTH as usize * 16];
            // SAFETY: the range lies in the buffer, which is alive, and its dispatch finished.
            unsafe {
                std::ptr::copy_nonoverlapping(contents.as_ptr(), reads.as_mut_ptr(), reads.len())
            };
            let stored = bytes_of(&updated, len);
            // Without `shaderStorageImageReadWithoutFormat` the device answers the read per
            // format, and Intel's Windows driver for the UHD Graphics 630 answers it for
            // `BGRA8Unorm`, whose reads give zero (the runtime README's known gap): no case is of
            // a format in Metal's read-write tiers, so documented Metal defines no value there.
            let enabled = &device.translator().profile().enabled().features;
            let asserted =
                !direct || enabled.contains(&VkFeature::ShaderStorageImageReadWithoutFormat);
            for (i, (texel, bytes)) in reads.chunks(16).zip(stored.chunks(len)).enumerate() {
                let got: Vec<f32> = (texel.chunks(4))
                    .map(|b| f32::from_le_bytes(b.try_into().expect("4 bytes")))
                    .collect();
                let want = read(format, bytes);
                for c in 0..4 {
                    // Metal's signed sRGB decode table rounds to steps of 1/8192.
                    let tolerance = if crate::texture::srgb_codes(format) && c < 3 {
                        1.0 / 8192.0
                    } else {
                        2f32.powi(-20)
                    };
                    if !asserted && (got[c] - want[c]).abs() > tolerance {
                        println!(
                            "{name}: {format:?}: texel {i} channel {c} read back {got:?} without \
                             a format, the format's read {want:?}; Metal defines no value"
                        );
                        continue;
                    }
                    assert!(
                        (got[c] - want[c]).abs() <= tolerance,
                        "{name}: {format:?}: texel {i} channel {c} read back {got:?}, the \
                         format's read {want:?}"
                    );
                }
            }
        }
        println!(
            "{name}: each tested format written at a kernel's, a fragment function's and a read_write \
             slot as Metal stores it and read back but where the read is refused; through its \
             storage alias: {through:?}; read refused (Gap::StorageElement, ReadWithoutFormat): \
             {refused:?}; no storage element, each write refused (Absent): {absent:?}"
        );
    }

    /// The fixtures' libraries.
    fn libraries() -> (Library, Library) {
        (
            fixture("fpv_srgb_storage"),
            fixture("fpv_srgb_draw_storage"),
        )
    }

    #[test]
    fn bgr10_xr_srgb_storage_alias_preserves_packed_channels() {
        let (kernels, draws) = libraries();
        each_device(|name, _, device| {
            // The same R32_UINT alias must keep blue in the low bits in either view.
            let twins = [PixelFormat::BGR10XR, PixelFormat::BGR10XRSRGB]
                .map(|format| (format, 4, None, Some(vk::Format::R32_UINT)));
            writes(name, &device, &kernels, &draws, twins)
        });
    }

    #[test]
    fn every_device_writes_each_format_at_a_slot_as_metal_stores_it() {
        let (kernels, draws) = libraries();
        each_device(|name, _, device| {
            writes(
                name,
                &device,
                &kernels,
                &draws,
                CASES.into_iter().chain(PADDED),
            )
        });
    }

    #[test]
    fn every_device_writes_each_format_through_its_storage_alias() {
        let (kernels, draws) = libraries();
        each_device_with(described(aliased), |name, _, device| {
            writes(
                name,
                &device,
                &kernels,
                &draws,
                CASES.into_iter().chain(PADDED),
            )
        });
    }

    #[test]
    fn every_device_refuses_a_slots_write_where_no_image_takes_the_alias() {
        let (kernels, draws) = libraries();
        each_device_unextended(|name, device| writes(name, device, &kernels, &draws, CASES));
    }

    /// Each case's texture made for shader writes and one made for shader reads alone: the image
    /// of the first lists its alias where the device holds it through its alias and makes the
    /// image for it ([`extends`]), and nothing the
    /// second's does not but that alias.
    fn images(name: &str, device: &Device) {
        let _grant = (device.grant_indices(IndexClass::Texture, 1, 2))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let mut mutable = Vec::new();
        for (format, _, own, alias) in CASES {
            let make = |index, usage| {
                (device.new_texture(&descriptor(format, usage), Some(index)))
                    .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"))
            };
            let written = make(1, TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE);
            let read = make(2, TextureUsage::SHADER_READ);
            let [written_list, read_list] = [&written, &read].map(|t| {
                (t.object().image_view_formats().iter())
                    .map(|f| vk::Format::from_raw(f.as_raw()))
                    .collect::<Vec<_>>()
            });
            let listed = alias
                .filter(|_| through_alias(device, own))
                .filter(|&alias| extends(name, device, &written, Some(alias)));
            if let Some(alias) = listed {
                assert!(
                    written_list.contains(&alias),
                    "{name}: {format:?}: the written texture's image lists {written_list:?}, \
                     not its alias {alias:?}"
                );
                mutable.push(format);
            }
            // A texture a pass renders through its word lists the word's format, which may be the
            // alias's (`RGB9E5Float`'s `R32_UINT`).
            let worded = |alias| {
                (read.attachment(0, 0, None, 1))
                    .is_ok_and(|a| a.word.is_some_and(|word| word.word_format() == alias))
            };
            if let Some(alias) = alias.filter(|&alias| !worded(alias)) {
                assert!(
                    !read_list.contains(&alias),
                    "{name}: {format:?}: a texture shaders only read lists its alias {alias:?}"
                );
            }
            let more: Vec<_> = (written_list.iter())
                .filter(|&&f| !read_list.contains(&f) && Some(f) != listed)
                // A mutable image lists its own format first.
                .filter(|&&f| !(read_list.is_empty() && Some(&f) == written_list.first()))
                .collect();
            assert!(
                more.is_empty(),
                "{name}: {format:?}: the written texture's image lists {more:?} beyond the read \
                 one's {read_list:?} and its alias {listed:?}"
            );
        }
        println!("{name}: images made mutable for their storage alias: {mutable:?}");
    }

    #[test]
    fn every_device_lists_a_storage_alias_only_for_a_texture_shaders_write() {
        each_device(|name, _, device| images(name, &device));
    }

    #[test]
    fn every_device_lists_a_storage_alias_where_it_holds_the_format_through_one() {
        each_device_with(described(aliased), |name, _, device| images(name, &device));
        each_device_unextended(images);
    }

    /// The bytes level `level` of a texture of `format` holds, `len` a texel, where `kernels`'
    /// `argument_write` wrote two texels of it through a handle, declared written: by a dispatch of
    /// the encoder's own, and by an execution of two commands of which the second holds none, so the
    /// commit records it (`crate::deferred`). `None` where the texture is not `made` for the test, or
    /// the device has no indirect command buffers.
    fn written_as_declared(
        (name, device): (&str, &Device),
        kernels: &Library,
        (format, len, level): (PixelFormat, usize, u32),
        made: impl FnOnce(&Texture) -> bool,
    ) -> Option<[Vec<u8>; 2]> {
        let mut d = IndirectCommandBufferDescriptor::new();
        d.command_types = IndirectCommandType::CONCURRENT_DISPATCH;
        d.max_kernel_buffer_bind_count = 1;
        let commands = commands(name, device, &d, 2)?;
        let mut d = ComputePipelineDescriptor::new(stage(kernels, "argument_write"));
        d.support_indirect_command_buffers = true;
        let state = (device.new_compute_pipeline_state(&d, |samplers| Ok(vec![0; samplers.len()])))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let mut d = descriptor(
            format,
            TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE,
        );
        d.mipmap_level_count = 1 + level;
        let texture = (device.new_texture(&d, Some(1)))
            .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"));
        if !made(&texture) {
            return None;
        }
        let argument = Buffers::new(device).of(device, &[0; 8]);
        place_id(&argument, &texture);
        let length = (WIDTH >> level) as usize * len;
        let before: Vec<u8> = (0..length).map(|i| i as u8 ^ 0x5a).collect();
        let written = |executed: bool| {
            put(&texture, level, 0, &before);
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            let answered = (|| {
                encoder.use_resource(Resource::Texture(&texture), ResourceUsage::WRITE)?;
                if executed {
                    let command = commands.indirect_compute_command(0)?;
                    command.set_compute_pipeline_state(&state)?;
                    command.set_kernel_buffer(Some(&argument), 0, 0)?;
                    command.concurrent_dispatch_threadgroups([1; 3], [2, 1, 1])?;
                    return encoder.execute_commands_in_buffer(&commands, 0..2);
                }
                encoder.set_buffer(Some(&argument), 0, 0)?;
                encoder.set_compute_pipeline_state(&state)?;
                encoder.dispatch_threadgroups([1; 3], [2, 1, 1])
            })();
            answered.unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"));
            encoder.end_encoding();
            ran("a write through a handle", &command_buffer);
            assert!(
                command_buffer.take_refused_executions().is_empty(),
                "{name}"
            );
            texels_of(&texture, level, 0, length)
        };
        commands.reset(0..2).expect("a reset");
        let left = |m: Metrics| m.indirect_deferred_executions;
        let counted = left(device.counters().metrics());
        // The execution first: a dispatch may leave the texture what the execution needs.
        let [executed, dispatched] = [true, false].map(written);
        assert_eq!(
            left(device.counters().metrics()) - counted,
            1,
            "{name}: left for the commit"
        );
        assert_ne!(dispatched, before, "{name}: {format:?}: the dispatch wrote");
        Some([executed, dispatched])
    }

    /// An execution the commit records stores a texture held through its storage alias as a dispatch
    /// of the encoder that declared it does.
    #[test]
    fn every_device_stores_through_an_alias_in_an_execution_left_for_the_commit() {
        let library =
            Library::from_air(&llvm_assemble_text(ARGUMENT_KERNELS)).expect("the library");
        let mut run = 0;
        let mut case = |name: &str, device: &Device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            for (format, len, _, alias) in CASES {
                let aliased = |texture: &Texture| {
                    texture.alias().is_some() && extends(name, device, texture, alias)
                };
                let of = (format, len, 0);
                if let Some([got, want]) =
                    written_as_declared((name, device), &library, of, aliased)
                {
                    assert_eq!(got, want, "{name}: {format:?}: the execution");
                    run += 1;
                }
            }
            println!("{name}: {run} textures so far, written by an execution left for the commit");
        };
        each_device(|name, _, device| case(name, &device));
        each_device_with(described(aliased), |name, _, device| case(name, &device));
    }

    /// An execution the commit records writes a level of a texture that is not its first, through a
    /// handle, as a dispatch of the encoder that declared the texture does.
    #[test]
    fn every_device_writes_a_later_level_in_an_execution_left_for_the_commit() {
        let kernels = ARGUMENT_KERNELS.replace("i32 0, i32 2)", "i32 1, i32 2)");
        assert_ne!(kernels, ARGUMENT_KERNELS, "the kernel's level");
        let library = Library::from_air(&llvm_assemble_text(&kernels)).expect("the library");
        each_device(|name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let of = (PixelFormat::RGBA8Unorm, 4, 1);
            if let Some([got, want]) = written_as_declared((name, &device), &library, of, |_| true)
            {
                assert_eq!(got, want, "{name}: the execution");
                println!("{name}: a second level written by an execution left for the commit");
            }
        });
    }

    #[test]
    fn every_device_drops_an_undeclared_write_of_an_aliased_texture_and_converts_a_declared_one() {
        // No format here holds one of these channels halfway between two of its codes, where the
        // code stored would be the device's own choice, as 0.5 in 8 bits is.
        const WRITTEN: [f32; 4] = [1.0, 0.625, 0.3125, 1.0];
        let kernels =
            ARGUMENT_KERNELS.replace("float 0.5, float 0.25,", "float 0.625, float 0.3125,");
        assert_ne!(kernels, ARGUMENT_KERNELS, "the kernel's value");
        let library = Library::from_air(&llvm_assemble_text(&kernels)).expect("the library");
        let kernels = fixture("fpv_srgb_storage");
        let case = |name: &str, device: &Device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let argument_write = state(device, &library, "argument_write");
            let write = state(device, &kernels, "fpv_srgb_write");
            let mut buffers = Buffers::new(device);
            let width = buffers.of(device, &WIDTH.to_le_bytes());
            let argument = buffers.of(device, &[0; 8]);
            // The device described stores no `B8G8R8A8_UNORM`, so both take the one twin.
            let unorm = Some(vk::Format::R8G8B8A8_UNORM);
            let cases = (CASES
                .iter()
                .map(|&(format, len, _, alias)| (format, len, alias)))
            .chain([
                (PixelFormat::RGBA8UnormSRGB, 4, unorm),
                (PixelFormat::BGRA8UnormSRGB, 4, unorm),
            ]);
            let mut absent = Vec::new();
            for (format, len, alias) in cases {
                let usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
                let texture = (device.new_texture(&descriptor(format, usage), Some(1)))
                    .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"));
                let before: Vec<u8> = (0..WIDTH as usize * len).map(|i| i as u8 ^ 0x5a).collect();
                put(&texture, 0, 0, &before);
                place_id(&argument, &texture);
                let extended = extends(name, device, &texture, alias);
                let encoded = |declared: bool| {
                    let queue = device.new_command_queue(1).expect("a queue");
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut encoder = (command_buffer
                        .compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                    let answered = (|| {
                        if declared {
                            encoder
                                .use_resource(Resource::Texture(&texture), ResourceUsage::WRITE)?;
                        }
                        encoder.set_buffer(Some(&argument), 0, 0)?;
                        encoder.set_compute_pipeline_state(&argument_write)?;
                        encoder.dispatch_threadgroups([1, 1, 1], [2, 1, 1])
                    })();
                    encoder.end_encoding();
                    ran("storage aliases", &command_buffer);
                    answered
                };
                (encoded(false)).unwrap_or_else(|error| {
                    panic!("{name}: {format:?}: the undeclared write: {error}")
                });
                assert_eq!(
                    bytes_of(&texture, len),
                    before,
                    "{name}: {format:?}: an undeclared write through the resource ID landed"
                );
                match encoded(true) {
                    // The kernel's two threads write its one texel's value at `(0, 0)` and `(1, 0)`.
                    Ok(()) if extended => {
                        let texel = match format {
                            PixelFormat::RGBA8UnormSRGB => vec![255, 207, 152, 255],
                            PixelFormat::BGRA8UnormSRGB => vec![152, 207, 255, 255],
                            _ => stored(format, WRITTEN),
                        };
                        let mut want = before.clone();
                        want[..2 * len].copy_from_slice(&texel.repeat(2));
                        assert_eq!(
                            bytes_of(&texture, len),
                            want,
                            "{name}: {format:?}: the declared write"
                        );
                    }
                    Err(Error::Unsupported(Gap::StorageElement {
                        slot: None,
                        pixel_format,
                        case: StorageElementCase::Absent,
                        backing: TextureBacking::Texture,
                    })) if pixel_format == format && !extended => {}
                    other => panic!("{name}: {format:?}: the declared write: {other:?}"),
                }
                let values = buffers.of(device, &vec![0; WIDTH as usize * 16]);
                let slot = dispatch(device, &write, &texture, &values, &width);
                match extended {
                    true => slot.unwrap_or_else(|error| {
                        panic!("{name}: {format:?}: the slot's write: {error}")
                    }),
                    false => {
                        assert!(
                            absent_at_slot(&slot, format),
                            "{name}: {format:?}: {slot:?}"
                        );
                        absent.push(format);
                    }
                }
            }
            println!(
                "{name}: an undeclared write through a resource ID dropped and a declared one \
                     stored for every aliased format, and each written at a slot, but where it has \
                     no storage element: {absent:?}"
            );
        };
        each_device_with(described(aliased), |name, _, device| case(name, &device));
        each_device_unextended(case);
    }
}
