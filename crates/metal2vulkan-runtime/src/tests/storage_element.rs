//! A texture with no storage element of its own format in kernels, under a device cfg on every
//! device of the cfg's kind, through the owned fixture `rrp_swizzled_storage` over a 2 by 2
//! `RGBA8Unorm_sRGB` texture of shader-read and shader-write usage, written through its
//! `RGBA8Unorm` twin, its storage alias, where the device's image format query makes its image
//! extended for the twin (`tests::srgb_twin`, `tests::storage_alias`):
//!
//! - an `access::write` slot and an `access::read_write` slot bound to it dispatch exactly where
//!   it has its alias, and are `Gap::StorageElement`, found at the dispatch, elsewhere;
//! - an `access::read` slot bound to it dispatches on every device.
//!
//! A two-plane surface declaring reads, writes and rendering also has no storage
//! element. For both the converted and the RGB format the read returns Metal's texel
//! and the write fails with `Gap::StorageElement`.
//!
//! And a texture an argument buffer reaches by its resource ID, through an owned kernel that writes
//! an argument buffer's `texture2d<float, write>` and one that reads an argument buffer's
//! `texture2d<float, read>`: for 2 by 2 `RGBA8Unorm_sRGB`, `BGRA8Unorm_sRGB` and `A8Unorm`
//! textures and an `RGBA8Unorm_sRGB` view of an `RGBA8Unorm` one, each of shader-read and
//! shader-write usage, and on every device:
//!
//! - after `use_resource` with a write usage, the writing kernel's dispatch is
//!   `Gap::StorageElement` with no slot and the texture's format, exactly where the texture has
//!   no storage element at its resource ID's index (`StorageElementCase::SlotAlias` where it is
//!   written through its storage alias, `StorageElementCase::Absent` elsewhere), and dispatches
//!   where it has one; the reading kernel's dispatch in the same encoder runs either way;
//! - the same texture placed in a heap and reached after `use_heap` alone is not refused.
//!
//! And the same textures reached by a draw, through `colored_vertex` and an owned fragment function
//! that writes an argument buffer's `texture2d<float, write>`, on every device: after the render
//! encoder's `use_resource` with a write usage, the encoder's next draw is `Gap::StorageElement`
//! with no slot and the texture's format exactly where the texture has no storage element, though
//! the same draw before the declaration drew; a draw of `colored_fragment`, which reaches no
//! texture beyond its slots, draws after it.
//!
//! And an `RGBA8Unorm` view of the first texture, made plainly and over a Shared buffer, written by
//! the fixture's `access::read_write` kernel on every device: where the device's image format query
//! takes the texture's image with `VK_IMAGE_CREATE_EXTENDED_USAGE_BIT` and the storage usage, the
//! texture's bytes hold the view's unorm codes and its own read decodes them; elsewhere the dispatch
//! is `Gap::StorageElement`, `StorageElementCase::Unextended`. No device stores the texture's own
//! format.
//!
//! And the same texture over a buffer, of `PixelFormatView` usage too and without it, written
//! through its `RGBA8Unorm` view, on every device, over a Shared block, host memory's import and a
//! dma-buf's, with the device's own linear image query and with one that refuses the image
//! extended for its views' storage (a device-test stand-in): where the optimal image takes the
//! storage usage for the view, the write lands in the buffer's bytes, in place or through the
//! counted copy named `OverCause::ViewStorage`; `Buffer::new_texture_in_place` refuses for that
//! cause, making no texture; a texture of `PixelFormatView` usage that no shader writes stays in
//! place.
//!
//! `llvm-as` assembles the functions; without it the tests skip visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::counters::OverCause;
    use crate::tests::command::on_device::{each_device, finished, Arena};
    use crate::tests::draw::on_device::{
        descriptor as render_descriptor, examples, pass, run, state as render_state, target,
        vertices, Buffers,
    };
    use crate::tests::import::on_device::{free, host_memory, releasing, wait_until};
    use crate::tests::labels::Label;
    use crate::texture::{kept_features, TextureObject};
    use crate::{
        Buffer, ColorAttachmentDescriptor, ComputeCommandEncoder, ComputePipelineDescriptor,
        ComputePipelineState, Device, DispatchType, Error, FunctionDescriptor, Gap, HeapRange,
        IndexClass, Library, MemoryClass, Metrics, PixelFormat, PrimitiveType, Refusal, Region,
        RenderCommandEncoder, RenderPipelineDescriptor, Resource, ResourceUsage, RestoreFence,
        StageSource, StorageElementCase, StorageMode, Texture, TextureBacking, TextureDescriptor,
        TextureType, TextureUsage,
    };
    use ash::vk;
    use metal2vulkan_devtools::{engine_dir, llvm_assemble, llvm_assemble_text, AssembleError};
    use std::sync::atomic::Ordering;

    /// The fixture's library, or None where `llvm-as` is missing.
    fn library() -> Option<Library> {
        match llvm_assemble(&engine_dir().join("rrp_swizzled_storage.ll")) {
            Ok(bitcode) => Some(Library::from_air(&bitcode).expect("the library")),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                None
            }
            Err(error) => panic!("rrp_swizzled_storage.ll: {error:?}"),
        }
    }

    /// The kernel `name`'s state.
    fn state(device: &Device, library: &Library, name: &str) -> ComputePipelineState {
        let function = library.function(name).expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        (device.new_compute_pipeline_state(&descriptor, |samplers| Ok(vec![0; samplers.len()])))
            .unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// One dispatch of `state` over a 2 by 2 grid with `texture` at slot 0 and `buffer` at slots 0
    /// and 1, committed and finished: the encoder's answer.
    fn dispatch(
        device: &Device,
        state: &ComputePipelineState,
        texture: &Texture,
        buffer: &crate::Buffer,
    ) -> Result<(), Error> {
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        encoder
            .set_compute_pipeline_state(state)
            .expect("the state");
        encoder.set_texture(Some(texture), 0).expect("a texture");
        for index in [0, 1] {
            encoder
                .set_buffer(Some(buffer), 0, index)
                .expect("a buffer");
        }
        let dispatched = encoder.dispatch_threadgroups([1, 1, 1], [2, 2, 1]);
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        finished("storage elements", &command_buffer);
        assert_eq!(command_buffer.error(), None);
        dispatched
    }

    #[test]
    fn every_device_refuses_a_stored_slot_bound_to_a_texture_with_no_storage_element() {
        let Some(library) = library() else {
            return;
        };
        each_device(Label::StorageElements, |name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8UnormSRGB, 2, 2);
            d.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
            d.storage_mode = StorageMode::Shared;
            let texture =
                (device.new_texture(&d, Some(1))).unwrap_or_else(|error| panic!("{name}: {error}"));
            // Written through its UNORM twin, its storage alias, where the device's image format
            // query makes the image extended for it (`Plan`'s `alias`), the device's own answer:
            // Intel's Windows driver on the UHD 630 makes no such image.
            let stores = texture.alias().is_some();
            let mut arena = Arena::new(&device);
            let out = arena.buffer();
            for (kernel, written) in [("rrp_sw_write_f", stores), ("rrp_sw_rwread_f", stores)] {
                let stored = state(&device, &library, kernel);
                match (written, dispatch(&device, &stored, &texture, &out)) {
                    (true, Ok(())) => {}
                    (
                        false,
                        Err(Error::Unsupported(Gap::StorageElement {
                            slot: Some(0),
                            pixel_format: PixelFormat::RGBA8UnormSRGB,
                            case: StorageElementCase::Absent,
                            backing: TextureBacking::Texture,
                        })),
                    ) => {}
                    (written, other) => {
                        panic!("{name}: {kernel}, written through the twin {written}: {other:?}")
                    }
                }
            }
            let read = state(&device, &library, "rrp_sw_read_f");
            (dispatch(&device, &read, &texture, &out)).unwrap_or_else(|e| panic!("{name}: {e}"));

            if device.core().translator.profile().second_planes() {
                plane_usages(name, &device, &library, &read, &out);
            }
            drop(texture);
            println!("{name}: written through the 8-bit twin {stores}; stored slots answered so");
        });
    }

    /// A texture held as its planes is made of the usage it declares, write included, as Metal
    /// makes `RGB8_420_2P` and `YCBCR8_420_2P` over a `420f` surface for shader read, write and
    /// render target, and for shader write alone (the conformance cases `two-plane-usage-*`, an
    /// Apple M3 Max, macOS 27.0.1). Its reads answer as a read-only texture's: on an M4 Pro the
    /// same codes on a 420f surface give the converted channels in steps of 1/2048 and the RGB
    /// channels in steps of 1/255. A shader write through a slot is refused at its dispatch, as
    /// its planes hold no storage element; Metal's API validation stops that dispatch too.
    fn plane_usages(
        name: &str,
        device: &Device,
        library: &Library,
        read: &ComputePipelineState,
        out: &Buffer,
    ) {
        use crate::tests::chroma_pairs::on_device::buffer_of;
        let _grant = device
            .grant_indices(IndexClass::Texture, 2, 4)
            .expect("four textures");
        let write = state(device, library, "rrp_sw_write_f");
        let mut bytes = [83; 192];
        bytes[128..130].copy_from_slice(&[96, 160]);
        let surface = buffer_of(name, device, MemoryClass::Shared, &bytes);
        let conversion = (crate::YCbCrRange::Full, crate::YCbCrMatrix::Bt601);
        let converted = [1026.0, 572.0, 213.0, 2048.0].map(|x| x / 2048.0);
        let rgb = [160.0, 83.0, 96.0, 255.0].map(|x| x / 255.0);
        let every =
            TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE | TextureUsage::RENDER_TARGET;
        for (index, pf, want, usage) in [
            (2, PixelFormat::YCBCR84202P, Some(converted), every),
            (3, PixelFormat::RGB84202P, Some(rgb), every),
            (
                4,
                PixelFormat::YCBCR84202P,
                None,
                TextureUsage::SHADER_WRITE,
            ),
            (5, PixelFormat::RGB84202P, None, TextureUsage::SHADER_WRITE),
        ] {
            let mut d = TextureDescriptor::new(TextureType::Type2D, pf, 2, 2);
            d.usage = usage;
            let texture = surface
                .new_ycbcr_texture(&d, Some(index), [(0, 64), (128, 64)], conversion)
                .unwrap_or_else(|e| panic!("{name}: {pf:?} of {usage:?}: {e}"));
            assert_eq!(texture.descriptor().usage, d.usage);
            if let Some(want) = want {
                dispatch(device, read, &texture, out).expect("read both planes");
                let got = out.contents().expect("a Shared buffer");
                // SAFETY: the 256-byte Shared buffer is alive and the dispatch finished.
                let got = unsafe { got.cast::<[f32; 4]>().as_ptr().read() };
                assert_eq!(got, want, "{name}: {pf:?} read");
            }
            let answer = dispatch(device, &write, &texture, out);
            assert!(
                matches!(
                    answer,
                    Err(Error::Unsupported(Gap::StorageElement {
                        slot: Some(0),
                        pixel_format,
                        case: StorageElementCase::Absent,
                        ..
                    })) if pixel_format == pf
                ),
                "{name}: {pf:?} of {usage:?}: {answer:?}"
            );
        }
    }

    /// Two kernels over the argument buffer at buffer 0, whose one member is a texture's 8-byte
    /// resource ID: `argument_write` writes `(1, 0.5, 0.25, 1)` to the member's
    /// `texture2d<float, write>` at each thread's position; `argument_read` reads texel `(0, 0)`
    /// of the member's `texture2d<float, read>` and stores its red bits in word 0 of `out`
    /// (buffer 1).
    pub(crate) const ARGUMENT_KERNELS: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%struct.T = type { ptr addrspace(1) }
%struct.R = type { %struct.T }

define void @argument_write(ptr addrspace(2) %r, <2 x i32> %gid) {
entry:
  %pt = getelementptr inbounds %struct.R, ptr addrspace(2) %r, i64 0, i32 0, i32 0
  %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8
  tail call void @air.write_texture_2d.v4f32(ptr addrspace(1) %t, <2 x i32> %gid, <4 x float> <float 1.0, float 0.5, float 0.25, float 1.0>, i32 0, i32 2)
  ret void
}

define void @argument_read(ptr addrspace(2) %r, ptr addrspace(1) noundef "air-buffer-no-alias" %out) {
entry:
  %pt = getelementptr inbounds %struct.R, ptr addrspace(2) %r, i64 0, i32 0, i32 0
  %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8
  %s = tail call ptr addrspace(2) @air.get_read_sampler()
  %r0 = tail call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) %s, <2 x i32> zeroinitializer, <2 x i32> zeroinitializer, i32 0, i32 1)
  %v = extractvalue { <4 x float>, i8 } %r0, 0
  %red = extractelement <4 x float> %v, i64 0
  %rb = bitcast float %red to i32
  store i32 %rb, ptr addrspace(1) %out, align 4
  ret void
}

declare void @air.write_texture_2d.v4f32(ptr addrspace(1), <2 x i32>, <4 x float>, i32, i32)
declare ptr addrspace(2) @air.get_read_sampler()
declare { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)

!air.kernel = !{!0, !9}
!air.version = !{!7}
!air.language_version = !{!8}
!0 = !{ptr @argument_write, !1, !2}
!1 = !{}
!2 = !{!3, !5}
!3 = !{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !4, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"W", !"air.arg_name", !"r"}
!4 = !{i32 0, i32 8, i32 0, !"texture2d<float, write>", !"t", !"air.indirect_argument", !6}
!5 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"gid"}
!6 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.write", !"air.arg_type_name", !"texture2d<float, write>", !"air.arg_name", !"t"}
!7 = !{i32 2, i32 8, i32 0}
!8 = !{!"Metal", i32 4, i32 0, i32 0}
!9 = !{ptr @argument_read, !1, !10}
!10 = !{!11, !14}
!11 = !{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !12, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"R", !"air.arg_name", !"r"}
!12 = !{i32 0, i32 8, i32 0, !"texture2d<float, read>", !"t", !"air.indirect_argument", !13}
!13 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"texture2d<float, read>", !"air.arg_name", !"t"}
!14 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
"#;

    /// One compute encoder `encode` fills, committed and finished: what `encode` answered.
    fn encoded(
        device: &Device,
        encode: impl FnOnce(&mut ComputeCommandEncoder) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        let answered = encode(&mut encoder);
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        finished("storage elements", &command_buffer);
        assert_eq!(command_buffer.error(), None);
        answered
    }

    /// What a declared write of `texture`, which has no storage element at its resource ID's
    /// index, is refused for: the element, where it is written through its storage alias.
    fn lacks(texture: &Texture) -> StorageElementCase {
        match texture.alias() {
            Some(_) => StorageElementCase::SlotAlias,
            None => StorageElementCase::Absent,
        }
    }

    /// Writes `texture`'s resource ID over the start of the Shared buffer `argument`.
    pub(crate) fn place_id(argument: &Buffer, texture: &Texture) {
        let id = texture.gpu_resource_id();
        let bytes = (u64::from(id.index) | u64::from(id.word) << 32).to_le_bytes();
        let contents = argument.contents().expect("a Shared buffer");
        // SAFETY: the 8 bytes lie in the buffer, which is alive, and no GPU work uses it.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), contents.as_ptr(), bytes.len()) };
    }

    /// The two kernels above, or None where llvm-as is missing.
    fn argument_kernels() -> Option<Library> {
        match llvm_assemble_text(ARGUMENT_KERNELS) {
            Ok(bitcode) => Some(Library::from_air(&bitcode).expect("the library")),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                None
            }
            Err(error) => panic!("the argument kernels: {error:?}"),
        }
    }

    /// A read takes only the high ten bits. A write through the same argument ID
    /// clears all six padding bits in each channel, or keeps the storage refusal
    /// where the device has no formatless storage element.
    #[test]
    fn every_device_reads_and_writes_padded_planes_by_resource_id() {
        let Some(library) = argument_kernels() else {
            return;
        };
        each_device(Label::PaddedPhotoStorage, |name, _, device| {
            let _grant = device.grant_indices(IndexClass::Texture, 1, 4).unwrap();
            let read = state(&device, &library, "argument_read");
            let write = state(&device, &library, "argument_write");
            let mut arena = Arena::new(&device);
            let (argument, out) = (arena.buffer(), arena.buffer());
            let region = Region {
                origin: [0; 3],
                size: [2, 2, 1],
            };
            for (i, format) in [PixelFormat::R10UnormX6, PixelFormat::RG10UnormX12]
                .into_iter()
                .enumerate()
            {
                let mut d = TextureDescriptor::new(TextureType::Type2D, format, 2, 2);
                d.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
                d.storage_mode = StorageMode::Shared;
                let parent = device.new_texture(&d, Some(1 + i as u32)).unwrap();
                let texels = |pair: [u16; 2]| -> Vec<u8> {
                    pair[..=i]
                        .repeat(4)
                        .into_iter()
                        .flat_map(u16::to_le_bytes)
                        .collect()
                };
                let words = texels([(393 << 6) | 63, (765 << 6) | 63]);
                let size = words.len() as u64;
                let row = size / 2;
                let view = parent
                    .new_texture_view(format, TextureType::Type2D, 0..1, 0..1, Some(3 + i as u32))
                    .unwrap();
                for plane in [&parent, &view] {
                    parent
                        .replace_region(region, 0, 0, crate::HostBytes::from(&words[..]), row, size)
                        .unwrap();
                    place_id(&argument, plane);
                    let run = |state, usage, grid| {
                        encoded(&device, |encoder| {
                            encoder.set_compute_pipeline_state(state)?;
                            encoder.set_buffer(Some(&argument), 0, 0)?;
                            encoder.set_buffer(Some(&out), 0, 1)?;
                            encoder.use_resource(Resource::Texture(plane), usage)?;
                            encoder.dispatch_threadgroups([1; 3], grid)
                        })
                    };
                    run(&read, ResourceUsage::READ, [1; 3]).unwrap();
                    let contents = out.contents().expect("a Shared buffer");
                    // SAFETY: the output buffer holds a float and its dispatch finished.
                    let red = unsafe { contents.cast::<f32>().as_ptr().read() };
                    assert!(
                        (red - 393.0 / 1023.0).abs() <= f32::EPSILON,
                        "{name}: {format:?}: {red}"
                    );
                    let result = run(&write, ResourceUsage::WRITE, [2, 2, 1]);
                    if let Some(absent) = plane.unstored() {
                        assert!(
                            matches!(result,
                                Err(Error::Unsupported(Gap::StorageElement {
                                    slot: None, pixel_format, case, backing: TextureBacking::Texture,
                                })) if pixel_format == absent && case == lacks(plane)
                            ),
                            "{name}: {format:?}: {result:?}"
                        );
                        continue;
                    }
                    result.unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"));
                    let mut bytes = vec![0; words.len()];
                    parent
                        .get_bytes(&mut bytes, row, size, region, 0, 0)
                        .unwrap();
                    assert_eq!(bytes, texels([1023 << 6, 512 << 6]), "{name}: {format:?}");
                }
            }
        });
    }

    #[test]
    fn every_device_refuses_a_declared_write_of_a_texture_with_no_storage_element() {
        let Some(library) = argument_kernels() else {
            return;
        };
        each_device(Label::DeclaredStorageElements, |name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 16))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let write = state(&device, &library, "argument_write");
            let read = state(&device, &library, "argument_read");
            let descriptor = |pixel_format| {
                let mut d = TextureDescriptor::new(TextureType::Type2D, pixel_format, 2, 2);
                d.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
                d.storage_mode = StorageMode::Private;
                d
            };
            let mut index = 1..17;
            let mut next = || index.next().expect("an index of the grant");
            let mut cases = Vec::new();
            for format in [
                PixelFormat::RGBA8UnormSRGB,
                PixelFormat::BGRA8UnormSRGB,
                PixelFormat::A8Unorm,
            ] {
                let texture = (device.new_texture(&descriptor(format), Some(next())))
                    .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"));
                cases.push((format!("{format:?}"), texture));
            }
            let parent = (device.new_texture(&descriptor(PixelFormat::RGBA8Unorm), Some(next())))
                .unwrap_or_else(|error| panic!("{name}: RGBA8Unorm: {error}"));
            let view = (parent.new_texture_view(
                PixelFormat::RGBA8UnormSRGB,
                TextureType::Type2D,
                0..1,
                0..1,
                Some(next()),
            ))
            .unwrap_or_else(|error| panic!("{name}: the sRGB view: {error}"));
            cases.push((
                "an RGBA8UnormSRGB view of an RGBA8Unorm texture".into(),
                view,
            ));
            let mut arena = Arena::new(&device);
            let (argument, out) = (arena.buffer(), arena.buffer());
            let mut refused = Vec::new();
            for (case, texture) in &cases {
                place_id(&argument, texture);
                let unstored = texture.unstored();
                let answered = encoded(&device, |encoder| {
                    encoder.use_resource(Resource::Texture(texture), ResourceUsage::WRITE)?;
                    encoder.set_buffer(Some(&argument), 0, 0)?;
                    encoder.set_buffer(Some(&out), 0, 1)?;
                    encoder.set_compute_pipeline_state(&read)?;
                    (encoder.dispatch_threadgroups([1, 1, 1], [1, 1, 1])).unwrap_or_else(|error| {
                        panic!("{name}: {case}: the reading kernel: {error}")
                    });
                    encoder.set_compute_pipeline_state(&write)?;
                    encoder.dispatch_threadgroups([1, 1, 1], [2, 2, 1])
                });
                match (unstored, answered) {
                    (None, Ok(())) => {}
                    (
                        Some(format),
                        Err(Error::Unsupported(Gap::StorageElement {
                            slot: None,
                            pixel_format,
                            case: found,
                            backing: TextureBacking::Texture,
                        })),
                    ) if pixel_format == format && found == lacks(texture) => {
                        refused.push(case.clone())
                    }
                    (unstored, other) => {
                        panic!("{name}: {case}, with no storage element {unstored:?}: {other:?}")
                    }
                }
            }

            // A heap's textures, declared by `use_heap` alone.
            let block = (device.take_block(MemoryClass::Private, MemoryClass::Private.block_len()))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let heap = HeapRange {
                block: block.id,
                offset: 0,
                len: MemoryClass::Private.block_len(),
            };
            let mut offset = 0;
            for format in [
                PixelFormat::RGBA8UnormSRGB,
                PixelFormat::BGRA8UnormSRGB,
                PixelFormat::A8Unorm,
            ] {
                let d = descriptor(format);
                let fit = (device.heap_texture_size_and_align(&d))
                    .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"));
                offset = u64::next_multiple_of(offset, fit.align);
                let texture = (device.new_heap_texture(&d, Some(next()), heap, offset))
                    .unwrap_or_else(|error| panic!("{name}: {format:?} in a heap: {error}"));
                offset += fit.size;
                place_id(&argument, &texture);
                (encoded(&device, |encoder| {
                    encoder.use_heap(block.id)?;
                    encoder.set_buffer(Some(&argument), 0, 0)?;
                    encoder.set_compute_pipeline_state(&write)?;
                    encoder.dispatch_threadgroups([1, 1, 1], [2, 2, 1])
                }))
                .unwrap_or_else(|error| panic!("{name}: {format:?} in a used heap: {error}"));
            }
            drop((cases, parent));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            println!(
                "{name}: a declared write refused for {refused:?}; every other case and every \
                 used heap dispatched"
            );
        });
    }

    /// A fragment function over the argument buffer at fragment buffer 0, whose one member is a
    /// texture's 8-byte resource ID: it writes `(1, 0, 1, 1)` to texel `(0, 0)` of the member's
    /// `texture2d<float, write>` and returns opaque green.
    pub(crate) const ARGUMENT_FRAGMENT: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%struct.T = type { ptr addrspace(1) }
%struct.R = type { %struct.T }

define <4 x float> @argument_write_fragment(ptr addrspace(2) %r) {
entry:
  %pt = getelementptr inbounds %struct.R, ptr addrspace(2) %r, i64 0, i32 0, i32 0
  %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8
  tail call void @air.write_texture_2d.v4f32(ptr addrspace(1) %t, <2 x i32> zeroinitializer, <4 x float> <float 1.0, float 0.0, float 1.0, float 1.0>, i32 0, i32 2)
  ret <4 x float> <float 0.0, float 1.0, float 0.0, float 1.0>
}

declare void @air.write_texture_2d.v4f32(ptr addrspace(1), <2 x i32>, <4 x float>, i32, i32)

!air.fragment = !{!0}
!air.version = !{!7}
!air.language_version = !{!8}
!0 = !{ptr @argument_write_fragment, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!3 = !{!4}
!4 = !{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !5, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"W", !"air.arg_name", !"r"}
!5 = !{i32 0, i32 8, i32 0, !"texture2d<float, write>", !"t", !"air.indirect_argument", !6}
!6 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.write", !"air.arg_type_name", !"texture2d<float, write>", !"air.arg_name", !"t"}
!7 = !{i32 2, i32 8, i32 0}
!8 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

    /// One render pass into `color` that `encode` fills, committed and finished: what `encode`
    /// answered.
    fn rendered(
        name: &str,
        device: &Device,
        color: &Texture,
        encode: impl FnOnce(&mut RenderCommandEncoder) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = (command_buffer.render_command_encoder(&pass(color, None)))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let answered = encode(&mut encoder);
        encoder.end_encoding();
        run(name, &command_buffer);
        answered
    }

    #[test]
    fn every_device_refuses_a_draw_after_a_declared_write_of_a_texture_with_no_storage_element() {
        let Some(examples) = examples() else {
            return;
        };
        let library = match llvm_assemble_text(ARGUMENT_FRAGMENT) {
            Ok(bitcode) => Library::from_air(&bitcode).expect("the library"),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("the argument fragment: {error:?}"),
        };
        let mut writing = RenderPipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(examples.function("colored_vertex").expect("the function")),
        ));
        writing.fragment = Some(StageSource::Function(FunctionDescriptor::new(
            (library.function("argument_write_fragment")).expect("the function"),
        )));
        writing.color_attachments[0] =
            Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        let plain = render_descriptor(&examples, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device(Label::DeclaredStorageElementsInDraws, |name, _, device| {
            let writing = render_state(name, &device, &writing);
            let plain = render_state(name, &device, &plain);
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 16))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let descriptor = |pixel_format, storage_mode| {
                let mut d = TextureDescriptor::new(TextureType::Type2D, pixel_format, 2, 2);
                d.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
                d.storage_mode = storage_mode;
                d
            };
            let mut index = 1..17;
            let mut next = || index.next().expect("an index of the grant");
            let mut cases = Vec::new();
            for format in [
                PixelFormat::RGBA8Unorm,
                PixelFormat::RGBA8UnormSRGB,
                PixelFormat::BGRA8UnormSRGB,
                PixelFormat::A8Unorm,
            ] {
                let d = descriptor(format, StorageMode::Private);
                let texture = (device.new_texture(&d, Some(next())))
                    .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"));
                cases.push((format!("{format:?}"), texture));
            }
            let parent = descriptor(PixelFormat::RGBA8Unorm, StorageMode::Private);
            let parent = (device.new_texture(&parent, Some(next())))
                .unwrap_or_else(|error| panic!("{name}: RGBA8Unorm: {error}"));
            let view = (parent.new_texture_view(
                PixelFormat::RGBA8UnormSRGB,
                TextureType::Type2D,
                0..1,
                0..1,
                Some(next()),
            ))
            .unwrap_or_else(|error| panic!("{name}: the sRGB view: {error}"));
            let viewed = "an RGBA8UnormSRGB view of an RGBA8Unorm texture";
            cases.push((viewed.into(), view));
            // The texture every draw's fragment function writes, through the argument buffer.
            let written = descriptor(PixelFormat::RGBA8Unorm, StorageMode::Shared);
            let written = (device.new_texture(&written, Some(next())))
                .unwrap_or_else(|error| panic!("{name}: the written texture: {error}"));
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let argument = buffers.of(&device, &[0; 8]);
            place_id(&argument, &written);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let mut refused = Vec::new();
            for (case, texture) in &cases {
                let unstored = texture.unstored();
                let answered = rendered(name, &device, &color, |encoder| {
                    encoder.use_resource(Resource::Texture(&written), ResourceUsage::WRITE)?;
                    encoder.set_vertex_buffer(Some(&positions), 0, 0)?;
                    encoder.set_vertex_buffer(Some(&colors), 0, 1)?;
                    encoder.set_fragment_buffer(Some(&argument), 0, 0)?;
                    encoder.set_render_pipeline_state(&writing)?;
                    (encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0)).unwrap_or_else(
                        |error| panic!("{name}: {case}: the draw before the declaration: {error}"),
                    );
                    encoder.use_resource(Resource::Texture(texture), ResourceUsage::WRITE)?;
                    encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0)
                });
                match (unstored, answered) {
                    (None, Ok(())) => {}
                    (
                        Some(format),
                        Err(Error::Unsupported(Gap::StorageElement {
                            slot: None,
                            pixel_format,
                            case: found,
                            backing: TextureBacking::Texture,
                        })),
                    ) if pixel_format == format && found == lacks(texture) => {
                        refused.push(case.clone())
                    }
                    (unstored, other) => {
                        panic!("{name}: {case}, with no storage element {unstored:?}: {other:?}")
                    }
                }
                // A view declared written after its parent, which the declarations hold as one
                // resource, with a draw after each and the parent's repeated between.
                if *case == viewed {
                    let answered = rendered(name, &device, &color, |encoder| {
                        encoder.use_resource(Resource::Texture(&written), ResourceUsage::WRITE)?;
                        encoder.set_vertex_buffer(Some(&positions), 0, 0)?;
                        encoder.set_vertex_buffer(Some(&colors), 0, 1)?;
                        encoder.set_fragment_buffer(Some(&argument), 0, 0)?;
                        encoder.set_render_pipeline_state(&writing)?;
                        for _ in 0..2 {
                            encoder
                                .use_resource(Resource::Texture(&parent), ResourceUsage::WRITE)?;
                            encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0)?;
                        }
                        encoder.use_resource(Resource::Texture(texture), ResourceUsage::WRITE)?;
                        let first = encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0);
                        encoder.use_resource(Resource::Texture(&parent), ResourceUsage::WRITE)?;
                        let again = encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0);
                        assert_eq!(
                            first.is_err(),
                            again.is_err(),
                            "{name}: {case}: the parent declared again: {again:?}"
                        );
                        first
                    });
                    assert_eq!(
                        answered.is_err(),
                        texture.unstored().is_some(),
                        "{name}: {case}, declared after its parent: {answered:?}"
                    );
                }
                (rendered(name, &device, &color, |encoder| {
                    encoder.use_resource(Resource::Texture(texture), ResourceUsage::WRITE)?;
                    encoder.set_vertex_buffer(Some(&positions), 0, 0)?;
                    encoder.set_vertex_buffer(Some(&colors), 0, 1)?;
                    encoder.set_render_pipeline_state(&plain)?;
                    encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0)
                }))
                .unwrap_or_else(|error| {
                    panic!("{name}: {case}: a draw of no such access: {error}")
                });
            }
            let mut texel = [0; 4];
            let region = Region {
                origin: [0; 3],
                size: [1, 1, 1],
            };
            (written.get_bytes(&mut texel, 4, 4, region, 0, 0))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(
                texel,
                [255, 0, 255, 255],
                "{name}: the fragment function's write"
            );
            drop((cases, parent, written));
            println!(
                "{name}: a draw after a declared write refused for {refused:?}; every other case \
                 and every draw of no such access drew"
            );
        });
    }

    /// The 8-bit sRGB decode of `code`.
    fn decoded(code: u8) -> f32 {
        let c = f32::from(code) / 255.0;
        match c <= 0.04045 {
            true => c / 12.92,
            false => ((c + 0.055) / 1.055).powf(2.4),
        }
    }

    /// A 2 by 2 `RGBA8Unorm_sRGB` texture of shader-read and shader-write usage, Shared, made
    /// plainly and over a Shared buffer, written through its `RGBA8Unorm` view by
    /// `rrp_sw_rwwrite_f`, on every device. No device stores the texture's own format, so its
    /// image takes the storage usage exactly where the device's image format query takes the
    /// image with `VK_IMAGE_CREATE_EXTENDED_USAGE_BIT`, its usage and the storage usage, in the
    /// image's tiling (and, linear, where the view format's linear tiling holds what storage keeps
    /// of its optimal tiling). With it, the dispatch writes the view's unorm codes, which the
    /// texture's bytes hold and its own read decodes; without it, the dispatch is
    /// `Gap::StorageElement`, `StorageElementCase::Unextended`. The write that ran through the
    /// extended usage, and no other dispatch, adds one to `Metrics::extended_view_dispatches`.
    /// Prints the query's answer for the extended image, optimal and linear, and whether the
    /// device's features store the texture's own format, which the runtime does not use.
    #[test]
    fn every_device_writes_an_srgb_texture_through_its_unorm_view() {
        let Some(library) = library() else {
            return;
        };
        each_device(Label::SrgbUnormViews, |name, _, device| {
            type F = vk::FormatFeatureFlags2;
            let flags = vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
            let formats = [vk::Format::R8G8B8A8_SRGB, vk::Format::R8G8B8A8_UNORM];
            let query = |tiling, usage| {
                let info = crate::facts::ImageQuery {
                    format: formats[0],
                    ty: vk::ImageType::TYPE_2D,
                    tiling,
                    usage: usage | vk::ImageUsageFlags::STORAGE,
                    flags,
                    view_formats: formats.to_vec(),
                };
                device.core().image_format_properties(&info).is_some()
            };
            let sampled = vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST
                | vk::ImageUsageFlags::SAMPLED;
            println!(
                "{name}: an sRGB image, mutable and extended, of a unorm view format, sampled and \
                 stored: optimal {}, linear {}",
                query(vk::ImageTiling::OPTIMAL, sampled),
                query(vk::ImageTiling::LINEAR, sampled)
            );
            let stored = F::STORAGE_IMAGE | F::STORAGE_WRITE_WITHOUT_FORMAT;
            let (_, own) = device.core().format_features(formats[0]);
            let own = own.contains(stored);
            let (linear, optimal) = device.core().format_features(formats[1]);
            let unorm = optimal.contains(stored);
            let kept = optimal & kept_features(formats[1], vk::ImageUsageFlags::STORAGE);
            let linear_kept = linear.contains(kept);
            let write = state(&device, &library, "rrp_sw_rwwrite_f");
            let read = state(&device, &library, "rrp_sw_read_f");
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8UnormSRGB, 2, 2);
            d.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
            d.storage_mode = StorageMode::Shared;
            let align = (device.minimum_linear_texture_alignment(d.pixel_format))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let pitch = 8u64.next_multiple_of(align);
            let block = (device.take_block(MemoryClass::Shared, pitch * 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let under = (device.new_buffer(block.id, 0, pitch * 2, Some(0)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let textures = [
                ("plain", device.new_texture(&d, Some(1))),
                ("over a buffer", under.new_texture(&d, Some(3), 0, pitch)),
            ];
            let mut arena = Arena::new(&device);
            for (at, (kind, texture)) in textures.into_iter().enumerate() {
                let texture = texture.unwrap_or_else(|error| panic!("{name}: {kind}: {error}"));
                let view = texture.new_texture_view(
                    PixelFormat::RGBA8Unorm,
                    TextureType::Type2D,
                    0..1,
                    0..1,
                    Some(2 + 2 * at as u32),
                );
                let view = view.unwrap_or_else(|error| panic!("{name}: {kind}: {error}"));
                let usage = texture.object().image_usage();
                let extended = usage.contains(vk::ImageUsageFlags::STORAGE);
                let (form, tiling) = match (at, texture.copied_over()) {
                    (0, _) => ("optimal", vk::ImageTiling::OPTIMAL),
                    (_, Some(_)) => ("copied", vk::ImageTiling::OPTIMAL),
                    (_, None) => ("in place", vk::ImageTiling::LINEAR),
                };
                let takes = query(tiling, usage)
                    && (tiling == vk::ImageTiling::OPTIMAL || linear_kept)
                    && unorm;
                println!(
                    "{name}: {kind} ({form}): the image's usage {:#x}; the device's features \
                     store the texture's format {own}, its query takes it extended {takes}",
                    usage.as_raw()
                );
                assert_eq!(extended, takes, "{name}: {kind}: the storage usage");
                let values = arena.buffer();
                let contents = values.contents().expect("a Shared buffer");
                // SAFETY: the buffer is alive, Shared and 256 bytes long, and no work uses it.
                unsafe { (contents.cast::<[f32; 4]>().as_ptr()).write([0.6, 0.25, 1.0, 0.75]) };
                let counted = || device.counters().metrics().extended_view_dispatches;
                let before = counted();
                let written = dispatch(&device, &write, &view, &values);
                let added = counted() - before;
                assert_eq!(
                    added,
                    u64::from(written.is_ok()),
                    "{name}: {kind}: the count"
                );
                match (extended, written) {
                    (true, Ok(())) => {}
                    (
                        false,
                        Err(Error::Unsupported(Gap::StorageElement {
                            slot: Some(0),
                            pixel_format: PixelFormat::RGBA8Unorm,
                            case: StorageElementCase::Unextended,
                            ..
                        })),
                    ) => {
                        println!(
                            "{name}: {kind}: not extended, refused; the dispatch added {added} \
                             to extended_view_dispatches"
                        );
                        continue;
                    }
                    (extended, other) => {
                        panic!("{name}: {kind}, extended {extended}: {other:?}")
                    }
                }
                let mut texels = [0; 16];
                let region = Region {
                    origin: [0; 3],
                    size: [2, 2, 1],
                };
                (texture.get_bytes(&mut texels, 8, 16, region, 0, 0))
                    .unwrap_or_else(|error| panic!("{name}: {kind}: {error}"));
                let codes = [153, 64, 255, 191];
                assert_eq!(texels, [codes; 4].concat()[..], "{name}: {kind}: the bytes");
                let out = arena.buffer();
                (dispatch(&device, &read, &texture, &out))
                    .unwrap_or_else(|error| panic!("{name}: {kind}: the read: {error}"));
                assert_eq!(
                    counted(),
                    before + added,
                    "{name}: {kind}: the read's count"
                );
                let got = out.contents().expect("a Shared buffer");
                // SAFETY: the buffer is alive, Shared and 256 bytes long; its work completed.
                let got = unsafe { got.cast::<[f32; 4]>().as_ptr().read() };
                let want = [decoded(153), decoded(64), 1.0, 191.0 / 255.0];
                for (got, want) in got.iter().zip(want) {
                    assert!(
                        (got - want).abs() < 2e-3,
                        "{name}: {kind}: read {got}, {want}"
                    );
                }
                println!(
                    "{name}: {kind}: written through its unorm view, each texel's bytes {codes:?}, \
                     read decoded {got:?}; the write added {added} to extended_view_dispatches"
                );
            }
        });
    }

    /// A 2 by 2 `RGBA8Unorm_sRGB` texture of `usage`, Shared: a format no device stores, which
    /// Metal views as `RGBA8Unorm`, a format every device of the floor stores.
    fn srgb(usage: TextureUsage) -> TextureDescriptor {
        let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8UnormSRGB, 2, 2);
        d.usage = usage;
        d.storage_mode = StorageMode::Shared;
        d
    }

    /// The usage of a texture shaders write through its views of another format: `ShaderRead`,
    /// `ShaderWrite` and `PixelFormatView`.
    const VIEWED: TextureUsage = TextureUsage::SHADER_READ
        .union(TextureUsage::SHADER_WRITE)
        .union(TextureUsage::PIXEL_FORMAT_VIEW);

    /// The unorm codes `rrp_sw_rwwrite_f` writes through an `RGBA8Unorm` view of the values
    /// `(0.6, 0.25, 1, 0.75)`.
    const CODES: [u8; 4] = [153, 64, 255, 191];

    /// Whether the device's optimal image of a texture of `d` takes the storage usage, which a
    /// texture whose own format the device does not store takes for its views alone (`Plan`'s
    /// `extended`).
    fn optimal_stores(name: &str, device: &Device, d: &TextureDescriptor) -> bool {
        let texture =
            (device.new_texture_for_views(d)).unwrap_or_else(|error| panic!("{name}: {error}"));
        let usage = texture.object().image_usage();
        usage.contains(vk::ImageUsageFlags::STORAGE)
    }

    /// The view-storage pair of `m`: its copies and their bytes.
    fn view_storage(m: &Metrics) -> (u64, u64) {
        let over = m.over(OverCause::ViewStorage);
        (over.copies, over.bytes)
    }

    /// What a texture over a buffer took and did: the answer of `texture_copy_cause`, the form
    /// made (equal to it), whether it lies in place over a dma-buf's explicit
    /// `DRM_FORMAT_MOD_LINEAR` image on its own import (`texture::over_imported`), the answer of a
    /// dispatch writing its `RGBA8Unorm` view, and the view-storage pair's move over that
    /// dispatch.
    struct Written {
        answer: Option<OverCause>,
        explicit: bool,
        written: Result<(), Error>,
        moved: (u64, u64),
    }

    /// A texture of `d` over `buffer`, rows `pitch` apart from its start, asked about then made at
    /// `index`, its `RGBA8Unorm` view made at `index + 1` and written by `write` with the values
    /// `(0.6, 0.25, 1, 0.75)` from a buffer of `arena`. Where the write ran, the buffer's bytes,
    /// which `bytes` reads, hold the view's codes in each texel of both rows.
    fn written_through_a_view(
        label: &str,
        device: &Device,
        (write, arena): (&ComputePipelineState, &mut Arena),
        (buffer, pitch, bytes): (&Buffer, u64, &dyn Fn() -> Vec<u8>),
        d: &TextureDescriptor,
        index: u32,
    ) -> Written {
        let answer = (buffer.texture_copy_cause(d, 0, pitch))
            .unwrap_or_else(|error| panic!("{label}: the answer: {error}"));
        let texture = (buffer.new_texture(d, Some(index), 0, pitch))
            .unwrap_or_else(|error| panic!("{label}: the texture: {error}"));
        let explicit = crate::texture::over_imported(&texture);
        let made = texture.copied_over().map(|(_, copy)| copy.kind.cause);
        assert_eq!(made, answer, "{label}: the form made against the answer");
        let view = texture.new_texture_view(
            PixelFormat::RGBA8Unorm,
            TextureType::Type2D,
            0..1,
            0..1,
            Some(index + 1),
        );
        let view = view.unwrap_or_else(|error| panic!("{label}: the view: {error}"));
        let values = arena.buffer();
        let contents = values.contents().expect("a Shared buffer");
        // SAFETY: the buffer is alive, Shared and 256 bytes long, and no work uses it.
        unsafe { (contents.cast::<[f32; 4]>().as_ptr()).write([0.6, 0.25, 1.0, 0.75]) };
        let before = view_storage(&device.counters().metrics());
        let written = dispatch(device, write, &view, &values);
        let after = view_storage(&device.counters().metrics());
        if written.is_ok() {
            let got = bytes();
            for row in 0..2 {
                let at = (row * pitch) as usize;
                assert_eq!(
                    got[at..at + 8],
                    [CODES; 2].concat()[..],
                    "{label}: row {row}'s bytes in the buffer"
                );
            }
        }
        Written {
            answer,
            explicit,
            written,
            moved: (after.0 - before.0, after.1 - before.1),
        }
    }

    /// The two textures over a buffer whose writes through an `RGBA8Unorm` view the image serves
    /// only extended for that view's storage, each with what its usage is called: one of `VIEWED`
    /// usage, and one of `ShaderRead` and `ShaderWrite` usage alone, which Metal views as its unorm
    /// sibling without `PixelFormatView`.
    fn written() -> [(&'static str, TextureDescriptor); 2] {
        let written = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
        [("viewed", srgb(VIEWED)), ("written", srgb(written))]
    }

    /// Host memory's import, where the device imports it, and a buffer over it.
    struct HostImport {
        buffer: Buffer,
        import: crate::Block,
        pointer: std::ptr::NonNull<u8>,
        mapping: (std::ptr::NonNull<u8>, std::alloc::Layout),
        released: std::sync::Arc<std::sync::atomic::AtomicBool>,
    }

    impl HostImport {
        /// An import of `len` bytes rounded up to the device's alignment; `None` where the
        /// device imports no host memory.
        fn new(name: &str, device: &Device, len: u64) -> Option<HostImport> {
            let &(_, alignment) = device.core().imports.host.as_ref()?;
            let len = len.next_multiple_of(alignment);
            let (pointer, mapping) = host_memory(len, alignment);
            let (release, released) = releasing();
            // SAFETY: the memory is the test's, allocated until `end` frees it after the
            // import's release.
            let (import, _) = unsafe { device.import_host_memory(pointer, len, release) }
                .unwrap_or_else(|error| panic!("{name}: an import: {error}"));
            let buffer = (device.new_buffer(import.id, 0, len, None))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            Some(HostImport {
                buffer,
                import,
                pointer,
                mapping,
                released,
            })
        }

        /// Lets the import go, waits for its release, and frees the memory.
        fn end(self, device: &Device) {
            let HostImport {
                buffer,
                import,
                mapping,
                released,
                ..
            } = self;
            drop((buffer, import));
            wait_until(device, "the release", || released.load(Ordering::SeqCst));
            free(mapping);
        }
    }

    /// A memory a texture over a buffer lies in: what it is called, the buffer, and what reads
    /// its bytes.
    type Memory<'a> = (&'a str, &'a Buffer, Box<dyn Fn() -> Vec<u8> + 'a>);

    /// A dma-buf's one import of a memfd, through `/dev/udmabuf`, and a buffer over it.
    #[cfg(target_os = "linux")]
    struct DmaImport {
        buffer: Buffer,
        import: crate::Block,
        file: std::fs::File,
        released: std::sync::Arc<std::sync::atomic::AtomicBool>,
    }

    #[cfg(target_os = "linux")]
    impl DmaImport {
        /// An import of `len` bytes rounded up to a page; `None`, printed, where the host has no
        /// `/dev/udmabuf`, the device imports no dma-buf, or it takes no type for this one.
        fn new(name: &str, device: &Device, len: u64) -> Option<DmaImport> {
            use crate::tests::import::on_device::{memfd, udmabuf};
            let len = len.next_multiple_of(4096);
            let memfd = memfd(len);
            let Some(fd) = udmabuf(&memfd, 0, len) else {
                println!("view storage: {name}: no /dev/udmabuf here; no dma-buf arm");
                return None;
            };
            if device.core().imports.dma_buf.is_none() {
                println!("view storage: {name}: imports no dma-buf; no dma-buf arm");
                return None;
            }
            let (release, released) = releasing();
            let import = match device.import_dma_buf((fd, len), len, release) {
                Ok((import, _)) => import,
                Err(Error::Limit(
                    crate::Limit::ImportType { .. } | crate::Limit::ImportCoherence { .. },
                )) => {
                    println!("view storage: {name}: no type taken for the dma-buf; no dma-buf arm");
                    return None;
                }
                Err(error) => panic!("{name}: the dma-buf's import: {error}"),
            };
            let buffer = (device.new_buffer(import.id, 0, len, None))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            Some(DmaImport {
                buffer,
                import,
                file: std::fs::File::from(memfd),
                released,
            })
        }

        /// The memfd's first `len` bytes.
        fn bytes(&self, len: u64) -> Vec<u8> {
            use std::os::unix::fs::FileExt;
            let mut bytes = vec![0; len as usize];
            (self.file.read_exact_at(&mut bytes, 0)).expect("the memfd's bytes");
            bytes
        }

        /// Lets the import go and waits for its release.
        fn end(self, device: &Device) {
            let DmaImport {
                buffer,
                import,
                released,
                ..
            } = self;
            drop((buffer, import));
            wait_until(device, "the release", || released.load(Ordering::SeqCst));
        }
    }

    /// The two textures of [`written`] over a buffer, each written through its `RGBA8Unorm` view
    /// by `rrp_sw_rwwrite_f`, on every device, over a Shared block of the runtime's and, where the
    /// device imports them, host memory's import and (on Linux, through `/dev/udmabuf`) a
    /// dma-buf's: first as the device's own queries make them, then with the linear image query
    /// refusing the image extended for its views' storage (the device tests' stand-in,
    /// `Stands::extended_linear_refused`, for a device whose linear tiling or external image query does).
    /// Where the device's optimal image of the texture takes the storage usage for that view, the
    /// write lands in the buffer's bytes in both: in place where the linear image takes it too,
    /// else through the counted copy, whose copies count under `OverCause::ViewStorage`
    /// exactly where `Buffer::texture_copy_cause` and the form made name `OverCause::ViewStorage`.
    /// Under the stand-in that is the answer wherever the device's own was in place or
    /// `ViewStorage`, and the device's own answer elsewhere (`OverCause::HostMemory` over host
    /// memory on a discrete device, a dma-buf's on a device without the foreign queue family).
    /// Where the optimal image does not take it, the write is `Gap::StorageElement`,
    /// `StorageElementCase::Unextended`, in both. Prints each answer, the device's own among
    /// them, which says whether its linear query, external for an import, makes the extended
    /// image.
    #[test]
    fn every_device_lands_a_write_through_a_view_of_a_texture_over_a_buffer() {
        let Some(library) = library() else {
            return;
        };
        each_device(Label::ViewStorage, |name, _, device| {
            let write = state(&device, &library, "rrp_sw_rwwrite_f");
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 32))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let align = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8UnormSRGB))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let pitch = 8u64.next_multiple_of(align);
            let len = pitch * 2;
            let block = (device.take_block(MemoryClass::Shared, len))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let shared = (device.new_buffer(block.id, 0, len, None))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let shared_bytes = || {
                let contents = shared.contents().expect("a Shared buffer");
                // SAFETY: the buffer is alive, Shared and `len` bytes long; its work completed.
                unsafe { std::slice::from_raw_parts(contents.as_ptr(), len as usize) }.to_vec()
            };
            let host = HostImport::new(name, &device, len);
            #[cfg(target_os = "linux")]
            let dma = DmaImport::new(name, &device, len);
            let mut memories: Vec<Memory<'_>> =
                vec![("a Shared block", &shared, Box::new(shared_bytes))];
            if let Some(host) = &host {
                let pointer = host.pointer;
                let bytes = move || {
                    // SAFETY: the allocation is alive and `len` bytes long at least; the work
                    // that wrote it completed.
                    unsafe { std::slice::from_raw_parts(pointer.as_ptr(), len as usize) }.to_vec()
                };
                memories.push(("host memory's import", &host.buffer, Box::new(bytes)));
            }
            #[cfg(target_os = "linux")]
            if let Some(dma) = &dma {
                memories.push((
                    "a dma-buf's import",
                    &dma.buffer,
                    Box::new(|| dma.bytes(len)),
                ));
            }
            let mut arena = Arena::new(&device);
            let mut index = 1;
            for (usage, d) in written() {
                let stores = optimal_stores(name, &device, &d);
                // The device's own answer over each memory, which the stand-in's follows.
                let mut own = Vec::new();
                for refused in [false, true] {
                    (device.core().stands.extended_linear_refused)
                        .store(refused, Ordering::Relaxed);
                    let arm = match refused {
                        false => "its own query",
                        true => "a linear query that refuses the extended image",
                    };
                    for (at, (memory, buffer, bytes)) in memories.iter().enumerate() {
                        let label = format!("{name}: {usage}: {arm}: over {memory}");
                        let w = written_through_a_view(
                            &label,
                            &device,
                            (&write, &mut arena),
                            (buffer, pitch, bytes.as_ref()),
                            &d,
                            index,
                        );
                        index += 2;
                        match refused {
                            false => own.push(w.answer),
                            true if stores => {
                                let cause = match own[at] {
                                    None | Some(OverCause::ViewStorage) => OverCause::ViewStorage,
                                    Some(cause) => cause,
                                };
                                assert_eq!(w.answer, Some(cause), "{label}: the cause");
                            }
                            true => assert_eq!(w.answer, own[at], "{label}: as its own"),
                        }
                        let viewed = w.answer == Some(OverCause::ViewStorage);
                        assert_eq!(
                            w.moved.0 > 0,
                            viewed,
                            "{label}: the view-storage copies, {:?}",
                            w.moved
                        );
                        match (stores, &w.written) {
                            (true, Ok(())) => {}
                            (
                                false,
                                Err(Error::Unsupported(Gap::StorageElement {
                                    slot: Some(0),
                                    pixel_format: PixelFormat::RGBA8Unorm,
                                    case: StorageElementCase::Unextended,
                                    ..
                                })),
                            ) => {}
                            (stores, written) => {
                                panic!("{label}: the optimal image stores {stores}: {written:?}")
                            }
                        }
                        println!(
                            "view storage: {label}: answered {:?}, on its own import of a \
                             dma-buf: {}; the write {}; the view-storage pair moved {:?}",
                            w.answer,
                            w.explicit,
                            match w.written {
                                Ok(()) => "landed",
                                Err(_) => "refused, Unextended",
                            },
                            w.moved
                        );
                    }
                }
            }
            (device.core().stands.extended_linear_refused).store(false, Ordering::Relaxed);
            drop(memories);
            drop(shared);
            if let Some(host) = host {
                host.end(&device);
            }
            #[cfg(target_os = "linux")]
            if let Some(dma) = dma {
                dma.end(&device);
            }
        });
    }

    /// With the linear image query refusing the image extended for its views' storage (the
    /// device tests' stand-in), on every device, over a Shared block: a texture of `ShaderRead`
    /// and `PixelFormatView` usage, which no shader writes, is in place as before, its image
    /// never extended.
    #[test]
    fn every_device_keeps_in_place_a_texture_over_a_buffer_that_shaders_do_not_write() {
        each_device(Label::ViewStorageKept, |name, _, device| {
            let read = srgb(TextureUsage::SHADER_READ | TextureUsage::PIXEL_FORMAT_VIEW);
            let align = (device.minimum_linear_texture_alignment(read.pixel_format))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let pitch = 8u64.next_multiple_of(align);
            let len = pitch * 2;
            let block = (device.take_block(MemoryClass::Shared, len))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let shared = (device.new_buffer(block.id, 0, len, None))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            (device.core().stands.extended_linear_refused).store(true, Ordering::Relaxed);
            let answer = shared.texture_copy_cause(&read, 0, pitch);
            (device.core().stands.extended_linear_refused).store(false, Ordering::Relaxed);
            let answer = answer.unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(answer, None, "{name}: read through its views, in place");
            println!("view storage kept: {name}: read through its views, in place");
        });
    }

    /// A fence that counts its calls.
    #[derive(Default)]
    struct Counted {
        calls: u32,
    }

    impl RestoreFence for Counted {
        fn before(&mut self) -> Result<(), &'static str> {
            self.calls += 1;
            Ok(())
        }

        fn after(&mut self) {
            self.calls += 1;
        }
    }

    /// With the linear image query refusing the image extended for its views' storage (the
    /// device tests' stand-in), on every device whose optimal image of a texture of [`written`]
    /// takes the storage usage for its views, over a Shared block and, where the device imports
    /// it, host memory's import: `Buffer::new_texture_in_place` and
    /// `Buffer::new_texture_in_place_fenced`, with an index and without, refuse the texture with
    /// `Refusal::TextureNotInPlace` naming the cause `Buffer::texture_copy_cause` answers
    /// (`OverCause::ViewStorage`, or `OverCause::HostMemory` over host memory on a discrete
    /// device), making no texture, counting no copy and calling no fence.
    #[test]
    fn every_device_refuses_in_place_alone_a_texture_whose_linear_image_stores_no_view() {
        each_device(Label::ViewStorageInPlace, |name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let align = (device.minimum_linear_texture_alignment(PixelFormat::RGBA8UnormSRGB))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let pitch = 8u64.next_multiple_of(align);
            let len = pitch * 2;
            let block = (device.take_block(MemoryClass::Shared, len))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let shared = (device.new_buffer(block.id, 0, len, None))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let host = HostImport::new(name, &device, len);
            let counters = device.counters();
            let still = || (counters.gauges().textures, counters.metrics().over_copies);
            // Each texture asked about stays until every make is refused, so that no texture's
            // release, which the reaper counts when it frees it, moves the gauge while one is.
            let mut kept = Vec::new();
            for (usage, d) in written() {
                let plain = (device.new_texture_for_views(&d))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let stores = (plain.object().image_usage()).contains(vk::ImageUsageFlags::STORAGE);
                kept.push(plain);
                if !stores {
                    println!(
                        "view storage in place: {name}: {usage}: the optimal image stores no \
                         view; not run"
                    );
                    continue;
                }
                (device.core().stands.extended_linear_refused).store(true, Ordering::Relaxed);
                let mut memories = vec![("a Shared block", &shared, OverCause::ViewStorage)];
                if let Some(host) = &host {
                    let cause = match device.has_unified_memory() {
                        true => OverCause::ViewStorage,
                        false => OverCause::HostMemory,
                    };
                    memories.push(("host memory's import", &host.buffer, cause));
                }
                for (memory, buffer, cause) in memories {
                    let label = format!("{name}: {usage}: over {memory}");
                    let answer = (buffer.texture_copy_cause(&d, 0, pitch))
                        .unwrap_or_else(|error| panic!("{label}: {error}"));
                    assert_eq!(answer, Some(cause), "{label}: the answer");
                    let before = still();
                    let mut fence = Counted::default();
                    let made = [
                        (
                            "indexed",
                            buffer.new_texture_in_place(&d, Some(1), 0, pitch),
                        ),
                        ("for views", buffer.new_texture_in_place(&d, None, 0, pitch)),
                        (
                            "fenced",
                            (buffer.new_texture_in_place_fenced(&d, Some(1), 0, pitch, &mut fence)),
                        ),
                    ];
                    for (how, made) in made {
                        match made {
                            Err(Error::Refused(Refusal::TextureNotInPlace { cause: refused })) => {
                                assert_eq!(refused, cause, "{label}: {how}: the cause")
                            }
                            other => panic!("{label}: {how}: {:?}", other.map(|_| "a texture")),
                        }
                    }
                    assert_eq!(fence.calls, 0, "{label}: the fence's calls");
                    assert_eq!(still(), before, "{label}: no texture made, no copy counted");
                    println!("view storage in place: {label}: refused, {cause:?}");
                }
                (device.core().stands.extended_linear_refused).store(false, Ordering::Relaxed);
            }
            drop((kept, shared));
            if let Some(host) = host {
                host.end(&device);
            }
        });
    }
}
