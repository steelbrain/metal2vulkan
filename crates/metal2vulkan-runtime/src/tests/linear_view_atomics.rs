//! A texture atomic through an `R32Uint` view of a texture over a buffer, under a device cfg, on
//! every device of the cfg's kind. The texture is `RGBA8Unorm`, 4 by 4, made with `ShaderRead`,
//! `ShaderWrite` and `PixelFormatView` over a Shared buffer at the device's pitch and its linear
//! image's memory alignment; its image lists `R32_UINT` and `R32_SINT` for its views. A view of a
//! linear image has its own format's linear tiling's features (Vulkan's "Image View Format
//! Features"), so the texture lies in place only where the linear tiling of every format it lists
//! keeps the features its optimal tiling has that the usage uses, the image atomic among them; else
//! it is the counted copy (`OverCause::LinearFeatures`).
//!
//! Each case runs two kernels over the view: one bound at texture slot 0, one reaching it through
//! an argument buffer's `texture2d<uint, read_write>` by its resource ID. Each kernel's thread `g`
//! of 64 takes the minimum of texel `g % 16` and `g * 0x9e3779b1` by `atomic_fetch_min_explicit`
//! and stores the texel it held. Four threads meet at each texel: every texel ends at the minimum of
//! its start value and its four values, and every value a thread stored is the texel's start value
//! or another thread's value, never below the texel's end value.
//!
//! - With the device tests' stand-in for a device whose linear tiling of `R32_UINT` and `R32_SINT`
//!   lacks `VK_FORMAT_FEATURE_2_STORAGE_IMAGE_ATOMIC_BIT` (`Stands::linear_atomics_dropped`), the
//!   texture is the counted copy for `LinearFeatures`, which `Buffer::texture_copy_cause` answers
//!   before the make, and the dispatches count their copies under it (`Metrics::over`).
//! - Without it, the texture takes the form the device's own format features give it, which the
//!   test does not judge: in place, or copied. It prints one line,
//!   `M2V-OVER-VIEWS <deviceName> in_place|copy linear_features=<n>`, `n` being
//!   the copies counted under `LinearFeatures` after the two dispatches (each copy is counted
//!   at its use, none at the make), and, where the texture is copied, ` missing=` and each listed
//!   format whose linear tiling lacks a feature, with the features it lacks, then ` cause=` and the
//!   copy's cause. A texture in place has no such format.
//!
//! `llvm-as` assembles the kernels; without it the tests skip visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::counters::OverCause;
    use crate::tests::command::on_device::{each_device, finished, Arena};
    use crate::tests::labels::Label;
    use crate::tests::storage_element::on_device::place_id;
    use crate::tests::texture_buffers::on_device::{library, state};
    use crate::texture::{linear_losses, TextureObject};
    use crate::{
        Buffer, ComputePipelineState, Device, DispatchType, IndexClass, MemoryClass, PixelFormat,
        Resource, ResourceUsage, Texture, TextureDescriptor, TextureType, TextureUsage,
    };
    use ash::vk;
    use metal2vulkan_devtools::llvm_assemble_text;
    use std::sync::atomic::Ordering;

    /// Threads per dispatch.
    const THREADS: u32 = 64;
    /// Texels of the texture: 4 by 4.
    const SIDE: u32 = 4;
    const TEXELS: u32 = SIDE * SIDE;
    /// A row's bytes.
    const ROW: u64 = SIDE as u64 * 4;
    /// The multiplier of a thread's value.
    const GOLDEN: u32 = 0x9e37_79b1;
    /// The buffer's offset in its block: a multiple of every linear image's memory alignment.
    const AT: u64 = 65_536;
    /// The first texture index the tests grant.
    const FIRST: u32 = 4096;

    /// `view_atomic_slot(t, dst, g)` with `t` at texture slot 0 and `dst` at buffer 0, and
    /// `view_atomic_handle(r, dst, g)` with the argument buffer `r` at buffer 0, whose one member
    /// is `t`, and `dst` at buffer 1: thread `g` takes the minimum of texel `g % 16` of `t`, a
    /// `texture2d<uint, read_write>`, and `g * 0x9e3779b1`, storing the texel it held at `dst[g]`.
    const KERNELS: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%struct.T = type { ptr addrspace(1) }

define void @view_atomic_slot(ptr addrspace(1) %t, ptr addrspace(1) noundef "air-buffer-no-alias" %dst, i32 noundef %g) {
entry:
  %i = and i32 %g, 15
  %x = and i32 %i, 3
  %y = lshr i32 %i, 2
  %c0 = insertelement <2 x i32> undef, i32 %x, i64 0
  %c = insertelement <2 x i32> %c0, i32 %y, i64 1
  %w = mul i32 %g, 2654435761
  %v = insertelement <4 x i32> zeroinitializer, i32 %w, i64 0
  %o = call <4 x i32> @air.atomic_fetch_min_explicit_texture_2d.u.v4i32(ptr addrspace(1) %t, <2 x i32> %c, <4 x i32> %v, i32 0, i32 3)
  %old = extractelement <4 x i32> %o, i64 0
  %p = getelementptr inbounds i32, ptr addrspace(1) %dst, i32 %g
  store i32 %old, ptr addrspace(1) %p, align 4
  ret void
}

define void @view_atomic_handle(ptr addrspace(2) %r, ptr addrspace(1) %dst, i32 %g) {
entry:
  %pt = getelementptr inbounds %struct.T, ptr addrspace(2) %r, i64 0, i32 0
  %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8
  %i = and i32 %g, 15
  %x = and i32 %i, 3
  %y = lshr i32 %i, 2
  %c0 = insertelement <2 x i32> undef, i32 %x, i64 0
  %c = insertelement <2 x i32> %c0, i32 %y, i64 1
  %w = mul i32 %g, 2654435761
  %v = insertelement <4 x i32> zeroinitializer, i32 %w, i64 0
  %o = call <4 x i32> @air.atomic_fetch_min_explicit_texture_2d.u.v4i32(ptr addrspace(1) %t, <2 x i32> %c, <4 x i32> %v, i32 0, i32 3)
  %old = extractelement <4 x i32> %o, i64 0
  %p = getelementptr inbounds i32, ptr addrspace(1) %dst, i32 %g
  store i32 %old, ptr addrspace(1) %p, align 4
  ret void
}

declare <4 x i32> @air.atomic_fetch_min_explicit_texture_2d.u.v4i32(ptr addrspace(1), <2 x i32>, <4 x i32>, i32, i32)

!air.kernel = !{!0, !10}
!air.version = !{!5}
!air.language_version = !{!6}
!0 = !{ptr @view_atomic_slot, !1, !2}
!1 = !{}
!2 = !{!3, !4, !7}
!3 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.arg_type_name", !"texture2d<uint, read_write>", !"air.arg_name", !"t"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"dst"}
!7 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"g"}
!10 = !{ptr @view_atomic_handle, !1, !11}
!11 = !{!12, !15, !16}
!12 = !{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !13, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"T", !"air.arg_name", !"r"}
!13 = !{i32 0, i32 8, i32 0, !"texture2d<uint, read_write>", !"t", !"air.indirect_argument", !14}
!14 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.arg_type_name", !"texture2d<uint, read_write>", !"air.arg_name", !"t"}
!15 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"dst"}
!16 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"g"}
!5 = !{i32 2, i32 8, i32 0}
!6 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

    /// `format` as the registry names it.
    fn named(format: vk::Format) -> metal2vulkan::vk::Format {
        format.into()
    }

    /// `losses` as the registry names them: each format, and the features it lacks.
    pub(crate) fn lacks(
        losses: &[(vk::Format, vk::FormatFeatureFlags2)],
    ) -> Vec<(
        metal2vulkan::vk::Format,
        metal2vulkan::vk::FormatFeatureFlags2,
    )> {
        (losses.iter())
            .map(|&(format, lost)| (named(format), lost.into()))
            .collect()
    }

    /// The start value of texel `i`.
    fn start(i: u32) -> u32 {
        0xf000_0000 | (i.wrapping_mul(0x0101_0101) >> 4)
    }

    /// Thread `g`'s value.
    fn value(g: u32) -> u32 {
        g.wrapping_mul(GOLDEN)
    }

    /// The texture's descriptor.
    fn descriptor() -> TextureDescriptor {
        let mut d =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, SIDE, SIDE);
        d.usage = TextureUsage::SHADER_READ
            | TextureUsage::SHADER_WRITE
            | TextureUsage::PIXEL_FORMAT_VIEW;
        d
    }

    /// The texture's words in `buffer` from `offset`, rows `pitch` apart.
    fn texels(buffer: &Buffer, offset: u64, pitch: u64) -> Vec<u32> {
        let contents = buffer.contents().expect("a Shared buffer");
        (0..TEXELS)
            .map(|i| offset + u64::from(i / SIDE) * pitch + u64::from(i % SIDE) * 4)
            .map(|at| {
                let mut word = [0u8; 4];
                // SAFETY: the word lies inside the buffer, which no work in flight reaches.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        contents.as_ptr().add(at as usize),
                        word.as_mut_ptr(),
                        4,
                    )
                };
                u32::from_le_bytes(word)
            })
            .collect()
    }

    /// Writes each texel's start value into `buffer` from `offset`, rows `pitch` apart.
    fn set_starts(buffer: &Buffer, offset: u64, pitch: u64) {
        let contents = buffer.contents().expect("a Shared buffer");
        for i in 0..TEXELS {
            let at = offset + u64::from(i / SIDE) * pitch + u64::from(i % SIDE) * 4;
            let word = start(i).to_le_bytes();
            // SAFETY: the word lies inside the buffer, which no work in flight reaches.
            unsafe {
                std::ptr::copy_nonoverlapping(word.as_ptr(), contents.as_ptr().add(at as usize), 4)
            };
        }
    }

    /// The first `n` words of the Shared buffer `buffer`.
    fn words(buffer: &Buffer, n: usize) -> Vec<u32> {
        let contents = buffer.contents().expect("a Shared buffer").cast::<u32>();
        // SAFETY: the buffer is alive and 256 bytes long, and its work completed.
        unsafe { std::slice::from_raw_parts(contents.as_ptr(), n) }.to_vec()
    }

    /// The wrong texels and the wrong stored values of a kernel that ended with `texels` and
    /// stored `stored`.
    fn wrong(texels: &[u32], stored: &[u32]) -> (u32, u32) {
        let (mut texel, mut olds) = (0, 0);
        for i in 0..TEXELS {
            let values: Vec<u32> = (0..THREADS)
                .filter(|g| g % TEXELS == i)
                .map(value)
                .collect();
            let end = values.iter().fold(start(i), |a, &v| a.min(v));
            if texels[i as usize] != end {
                texel += 1;
            }
            for g in (0..THREADS).filter(|g| g % TEXELS == i) {
                let old = stored[g as usize];
                let possible = old == start(i) || (old != value(g) && values.contains(&old));
                if !possible || old < end {
                    olds += 1;
                }
            }
        }
        (texel, olds)
    }

    /// The buffer the texture lies over, its texels' offset and its pitch: at [`AT`] in a Shared
    /// block of its own, the texels at the linear image's memory alignment, rows at the device's
    /// pitch.
    fn backing(name: &str, device: &Device) -> (Buffer, u64, u64) {
        let d = descriptor();
        let align = (device.minimum_linear_texture_alignment(d.pixel_format))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let pitch = ROW.next_multiple_of(align);
        let offset = (device.linear_memory_alignment(&d)).expect("a linear image");
        let len = offset + u64::from(SIDE - 1) * pitch + ROW;
        let block = (device.take_block(MemoryClass::Shared, AT + len))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let buffer = (device.new_buffer(block.id, AT, len, None))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        (buffer, offset, pitch)
    }

    /// Runs `state` over `view` once, as `slot` says: bound at texture slot 0 with `out` at buffer
    /// 0, or reached through `argument` at buffer 0, which holds its resource ID, with `out` at
    /// buffer 1.
    fn run(
        name: &str,
        device: &Device,
        (state, slot): (&ComputePipelineState, bool),
        view: &Texture,
        (argument, out): (&Buffer, &Buffer),
    ) {
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        encoder
            .set_compute_pipeline_state(state)
            .expect("the state");
        if slot {
            encoder.set_texture(Some(view), 0).expect("a texture");
            encoder.set_buffer(Some(out), 0, 0).expect("a buffer");
        } else {
            place_id(argument, view);
            let usage = ResourceUsage::READ | ResourceUsage::WRITE;
            (encoder.use_resource(Resource::Texture(view), usage)).expect("a use");
            encoder.set_buffer(Some(argument), 0, 0).expect("a buffer");
            encoder.set_buffer(Some(out), 0, 1).expect("a buffer");
        }
        (encoder.dispatch_threadgroups([1, 1, 1], [THREADS, 1, 1]))
            .unwrap_or_else(|error| panic!("{name}: the dispatch: {error}"));
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        finished("linear view atomics", &command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}");
    }

    /// The copies `device` has counted under `LinearFeatures`.
    fn linear_features(device: &Device) -> u64 {
        (device.counters().metrics().over(OverCause::LinearFeatures)).copies
    }

    /// What a case found: the texture's form (its copy's cause, `None` in place), the device's
    /// copies under `LinearFeatures` after its dispatches, and each listed format whose linear
    /// tiling lacks a feature, with what it lacks.
    struct Found {
        cause: Option<OverCause>,
        linear_features: u64,
        losses: Vec<(vk::Format, vk::FormatFeatureFlags2)>,
    }

    /// One case on `device`: the texture over a buffer, its `R32Uint` view, and the two kernels'
    /// updates through it, each checked.
    fn case(
        name: &str,
        device: &Device,
        (slot, handle): (&ComputePipelineState, &ComputePipelineState),
    ) -> Found {
        let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 2))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let mut arena = Arena::new(device);
        let (argument, out) = (arena.buffer(), arena.buffer());
        let (buffer, offset, pitch) = backing(name, device);
        let d = descriptor();
        let cause = (buffer.texture_copy_cause(&d, offset, pitch))
            .unwrap_or_else(|error| panic!("{name}: the cause: {error}"));
        let texture = (buffer.new_texture(&d, Some(FIRST), offset, pitch))
            .unwrap_or_else(|error| panic!("{name}: the texture: {error}"));
        assert_eq!(
            texture.copied_over().is_some(),
            cause.is_some(),
            "{name}: made as answered ({cause:?})"
        );
        let losses: Vec<_> = (linear_losses(&texture).into_iter())
            .filter(|(_, lost)| !lost.is_empty())
            .collect();
        let listed: Vec<vk::Format> = (linear_losses(&texture).into_iter())
            .map(|(format, _)| format)
            .collect();
        assert!(
            listed.contains(&vk::Format::R32_UINT) && listed.contains(&vk::Format::R32_SINT),
            "{name}: the image lists {:?}",
            (listed.iter())
                .map(|&format| named(format))
                .collect::<Vec<_>>()
        );
        assert!(
            cause.is_some() || losses.is_empty(),
            "{name}: in place, its linear tiling lacks {:?}",
            lacks(&losses)
        );
        let view = (texture.new_texture_view(
            PixelFormat::R32Uint,
            TextureType::Type2D,
            0..1,
            0..1,
            Some(FIRST + 1),
        ))
        .unwrap_or_else(|error| panic!("{name}: the R32Uint view: {error}"));
        for (kernel, state, at_slot) in [("slot", slot, true), ("handle", handle, false)] {
            set_starts(&buffer, offset, pitch);
            run(name, device, (state, at_slot), &view, (&argument, &out));
            let (texels, olds) = wrong(
                &texels(&buffer, offset, pitch),
                &words(&out, THREADS as usize),
            );
            assert_eq!(
                (texels, olds),
                (0, 0),
                "{name}: {kernel}: wrong texels and stored values ({cause:?})"
            );
        }
        Found {
            cause,
            linear_features: linear_features(device),
            losses,
        }
    }

    /// The two kernels' states on `device`.
    fn states(
        device: &Device,
        library: &crate::Library,
    ) -> (ComputePipelineState, ComputePipelineState) {
        (
            state(device, library, "view_atomic_slot"),
            state(device, library, "view_atomic_handle"),
        )
    }

    #[test]
    fn every_device_copies_a_texture_whose_listed_format_s_linear_tiling_lacks_the_atomic() {
        let Some(library) = library("linear view atomics", llvm_assemble_text(KERNELS)) else {
            return;
        };
        each_device(Label::LinearViewAtomics, |name, _, device| {
            let (slot, handle) = states(&device, &library);
            (device.core().stands.linear_atomics_dropped).store(true, Ordering::Relaxed);
            let before = linear_features(&device);
            let found = case(name, &device, (&slot, &handle));
            (device.core().stands.linear_atomics_dropped).store(false, Ordering::Relaxed);
            assert_eq!(
                found.cause,
                Some(OverCause::LinearFeatures),
                "{name}: copied for the atomic its listed formats' linear tiling lacks"
            );
            assert!(
                (found.losses.iter()).any(|&(format, lost)| format == vk::Format::R32_UINT
                    && lost.contains(vk::FormatFeatureFlags2::STORAGE_IMAGE_ATOMIC)),
                "{name}: the losses {:?}",
                lacks(&found.losses)
            );
            assert!(
                found.linear_features > before,
                "{name}: the dispatches' copies count for LinearFeatures ({before} before, {} after)",
                found.linear_features
            );
            println!(
                "{name}: copied for LinearFeatures, {} copies counted, the atomics right at a slot \
                 and through a handle",
                found.linear_features - before
            );
        });
    }

    #[test]
    fn every_device_updates_a_texture_over_a_buffer_through_its_r32uint_view_in_its_form() {
        let Some(library) = library("linear view atomics", llvm_assemble_text(KERNELS)) else {
            return;
        };
        each_device(Label::LinearViewAtomicsR32uintView, |name, _, device| {
            let (slot, handle) = states(&device, &library);
            let found = case(name, &device, (&slot, &handle));
            let line = match found.cause {
                None => format!(
                    "M2V-OVER-VIEWS {name} in_place linear_features={}",
                    found.linear_features
                ),
                Some(cause) => {
                    let missing: Vec<String> = (lacks(&found.losses).into_iter())
                        .map(|(format, lost)| {
                            let bits = format!("{lost:?}").replace(" | ", ",");
                            format!("{format:?}:{bits}")
                        })
                        .collect();
                    format!(
                        "M2V-OVER-VIEWS {name} copy linear_features={} missing={} cause={cause:?}",
                        found.linear_features,
                        missing.join(";")
                    )
                }
            };
            println!("{line}");
        });
    }
}
