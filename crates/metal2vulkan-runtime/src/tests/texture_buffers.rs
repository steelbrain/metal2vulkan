//! Texture buffers (`MTLTextureTypeTextureBuffer`), under a device cfg on every device of the cfg's
//! kind, each a buffer view of a Shared buffer's bytes ([`crate::Buffer::new_texture`]):
//!
//! - the owned fixture `ob1_texel_buffer` reads four `R32Uint` texels of one texture buffer, at a
//!   nonzero offset in its buffer, through the uniform texel-buffer array, and writes four of
//!   another through the storage array: in bounds it reads the buffer's bytes and writes them,
//!   and past the width it reads zero and writes nothing, as the Metal Shading Language defines
//!   (a read out of bounds returns zero, a write out of bounds is ignored); the bytes around both
//!   keep theirs, and the host reads the written texels through the texture and the buffer alike.
//!   Its write is declared without a format, so where the device's buffer features for
//!   `R32_UINT` lack `VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT` the written texture
//!   buffer has no storage element and the dispatch is `Gap::StorageElement` at its slot, exactly
//!   there (`VUID-vkCmdDispatch-OpTypeImage-07029`);
//! - an owned kernel adds to an `R32Uint` texture buffer's texels through an atomic and loads them
//!   again (`access::read_write`), answering the texels the buffer held and leaving the sums there,
//!   on the device's own answers and as a device that reads and writes no storage texel buffer
//!   without a format answers them: the slot is declared `R32ui`, which takes neither;
//! - the same kernel over a 1D `R32Uint` texture adds 3 to each texel, on the device's own answers
//!   and as a device that reads no `R32_UINT` storage image without a format answers them;
//! - an `RGBA8Unorm` texture buffer over a buffer placed in a Private heap, filled by a blit from a
//!   Shared buffer, reads back the filled texels through a blit out of it, through its buffer's
//!   bytes and through a kernel, and the bytes around them keep theirs;
//! - `R32Uint` texture buffers a Shared and a Private heap make at offsets 0, their alignment and
//!   4096 (`Device::new_heap_texture`), sized as Metal answers and aligned at the larger of its 16
//!   and the device's `nonCoherentAtomSize`, read the bytes a buffer
//!   placed there wrote and leave the sums `tb_atomic` adds in place, linear, in the heap's bytes,
//!   on a device with unified memory and through the two-copy view, which answers none, alike,
//!   and one off that alignment or past the heap's end is `Refusal::HeapTexturePlace`;
//! - blit copies between two texture buffers and between a texture buffer and a 2D texture, both
//!   ways, move the region's texels and no other byte;
//! - what Metal refuses (an offset off the device's alignment, a `bytesPerRow` below the row,
//!   texels past the buffer, a descriptor of more than one row, level, slice or sample, a swizzle
//!   with writes) and what the runtime does not build (a texture buffer made other than over a
//!   buffer, one swizzled so its read changes, a view of one as another texture type, a two-plane
//!   format) are each refused typed. Its views of its own format are `texture_buffer_views`'.
//!
//! The device's gauges read zero once each test's device is gone (`each_device`), every texture
//! buffer's view freed with it. `llvm-as` assembles the functions; without it the tests skip
//! visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::tests::command::on_device::{
        each_device, each_device_in_both_forms, each_device_with, finished,
    };
    use crate::tests::labels::Label;
    use crate::{
        Buffer, BufferLayout, ComputePipelineDescriptor, ComputePipelineState, Device,
        DeviceOptions, DispatchType, Error, FunctionDescriptor, Gap, HeapRange, IndexClass,
        Instance, Library, MemoryClass, PixelFormat, Refusal, Region, SizeAndAlign, StageSource,
        StorageElementCase, StorageMode, Texture, TextureBacking, TextureDescriptor, TexturePlace,
        TextureSwizzle, TextureSwizzleChannels, TextureType, TextureUsage, TextureViewKind,
    };
    use ash::vk;
    use metal2vulkan::device::{DeviceDescription, VkFeature};
    use metal2vulkan_devtools::{engine_dir, llvm_assemble, llvm_assemble_text, AssembleError};

    /// The bytes of the Shared block every buffer of a test lies in.
    const BLOCK: u64 = 16 << 10;
    /// The buffer the texture buffers lie over: its place in the block and its length.
    const DATA: (u64, u64) = (0, 4096);
    /// What the bytes around a texture buffer hold, before and after.
    const SENTINEL: u32 = 0x5a5a_5a5a;

    /// `bitcode`'s library, or None where `llvm-as` is missing.
    pub(crate) fn library(name: &str, bitcode: Result<Vec<u8>, AssembleError>) -> Option<Library> {
        match bitcode {
            Ok(bitcode) => Some(Library::from_air(&bitcode).expect("the library")),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                None
            }
            Err(error) => panic!("{name}: {error:?}"),
        }
    }

    /// The kernel `name`'s state.
    pub(crate) fn state(device: &Device, library: &Library, name: &str) -> ComputePipelineState {
        let function = library.function(name).expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        (device.new_compute_pipeline_state(&descriptor, |samplers| Ok(vec![0; samplers.len()])))
            .unwrap_or_else(|error| panic!("{name}: {error}"))
    }

    /// A texture buffer's descriptor: `width` texels of `pixel_format`, of `usage`.
    fn descriptor(pixel_format: PixelFormat, width: u32, usage: TextureUsage) -> TextureDescriptor {
        let mut d = TextureDescriptor::new(TextureType::TextureBuffer, pixel_format, width, 1);
        d.usage = usage;
        d
    }

    /// The words of a Shared buffer, as the host reads them.
    fn words(buffer: &Buffer) -> Vec<u32> {
        let contents = buffer.contents().expect("a Shared buffer");
        let len = usize::try_from(buffer.length() / 4).expect("a length");
        // SAFETY: the buffer is alive, Shared, of `len` words, and no work in flight writes it.
        unsafe { std::slice::from_raw_parts(contents.cast::<u32>().as_ptr(), len) }.to_vec()
    }

    /// Writes `values` to a Shared buffer's words from word `first`.
    fn set_words(buffer: &Buffer, first: usize, values: &[u32]) {
        let contents = buffer.contents().expect("a Shared buffer");
        let len = usize::try_from(buffer.length() / 4).expect("a length");
        assert!(first + values.len() <= len, "words past the buffer");
        // SAFETY: the buffer is alive, Shared, and holds the words; no work in flight reaches it.
        let words = unsafe { std::slice::from_raw_parts_mut(contents.cast::<u32>().as_ptr(), len) };
        words[first..first + values.len()].copy_from_slice(values);
    }

    /// The device's buffer features for `format` (`VkFormatProperties3::bufferFeatures`).
    fn buffer_features(device: &Device, format: vk::Format) -> vk::FormatFeatureFlags2 {
        let core = device.core();
        let mut three = vk::FormatProperties3::default();
        let mut properties = vk::FormatProperties2::default().push_next(&mut three);
        // SAFETY: the physical device is the instance's, which is Vulkan 1.3.
        unsafe {
            (core.instance.vk()).get_physical_device_format_properties2(
                core.physical,
                format,
                &mut properties,
            )
        };
        three.buffer_features
    }

    /// One dispatch of `state` over `threads` threads in one threadgroup, with `textures` and
    /// `buffers` at their slots, committed and finished: the dispatch's answer.
    fn dispatch(
        device: &Device,
        state: &ComputePipelineState,
        textures: &[&Texture],
        buffers: &[&Buffer],
        threads: u32,
    ) -> Result<(), Error> {
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        encoder
            .set_compute_pipeline_state(state)
            .expect("the state");
        for (slot, texture) in (0..).zip(textures) {
            encoder.set_texture(Some(texture), slot).expect("a texture");
        }
        for (slot, buffer) in (0..).zip(buffers) {
            encoder.set_buffer(Some(buffer), 0, slot).expect("a buffer");
        }
        let dispatched = encoder.dispatch_threadgroups([1, 1, 1], [threads, 1, 1]);
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        finished("texture buffers", &command_buffer);
        assert_eq!(command_buffer.error(), None);
        dispatched
    }

    #[test]
    fn every_device_reads_and_writes_texture_buffers_over_a_buffer_s_bytes() {
        let name = "ob1_texel_buffer.ll";
        let Some(library) = library(name, llvm_assemble(&engine_dir().join(name))) else {
            return;
        };
        each_device(Label::TextureBuffers, |name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let block = (device.take_block(MemoryClass::Shared, BLOCK)).expect("a block");
            let place =
                |(at, len)| (device.new_buffer(block.id, at, len, Some(0))).expect("a buffer");
            let data = place(DATA);
            let idx = place((4096, 64));
            let out = place((8192, 32));
            let alignment = (device.minimum_texture_buffer_alignment(PixelFormat::R32Uint))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert!((1..=256).contains(&alignment), "{name}: {alignment}");
            // The read one at a nonzero multiple of the alignment, the written one at 2048.
            let (src_at, dst_at) = (4 * alignment, 2048);
            let words_of = |at: u64| usize::try_from(at / 4).expect("an offset");
            let (src, dst) = (words_of(src_at), words_of(dst_at));
            set_words(&data, 0, &[SENTINEL; 1024]);
            set_words(&data, src, &[11, 22, 33, 44]);
            set_words(&data, dst, &[0; 4]);
            let threads: Vec<u32> = (0..8).collect();
            set_words(&idx, 0, &threads);
            set_words(&idx, 8, &threads);
            set_words(&out, 0, &[SENTINEL; 8]);
            let read = (data.new_texture(
                &descriptor(PixelFormat::R32Uint, 4, TextureUsage::SHADER_READ),
                Some(1),
                src_at,
                16,
            ))
            .unwrap_or_else(|error| panic!("{name}: the read texture buffer: {error}"));
            let written = (data.new_texture(
                &descriptor(PixelFormat::R32Uint, 4, TextureUsage::SHADER_WRITE),
                Some(2),
                dst_at,
                16,
            ))
            .unwrap_or_else(|error| panic!("{name}: the written texture buffer: {error}"));
            assert_eq!(read.descriptor().storage_mode, StorageMode::Shared);
            assert_eq!(read.gpu_resource_id().index, 1);
            let kernel = state(&device, &library, "ob1_texel_buffer");
            let writes = buffer_features(&device, vk::Format::R32_UINT)
                .contains(vk::FormatFeatureFlags2::STORAGE_WRITE_WITHOUT_FORMAT);
            match (
                writes,
                dispatch(&device, &kernel, &[&read, &written], &[&idx, &out], 8),
            ) {
                (true, Ok(())) => {}
                (
                    false,
                    Err(Error::Unsupported(Gap::StorageElement {
                        slot: Some(1),
                        pixel_format: PixelFormat::R32Uint,
                        case: StorageElementCase::WriteWithoutFormat,
                        backing: TextureBacking::Buffer,
                    })),
                ) => {
                    println!("{name}: a texture buffer written without a format is refused");
                    return;
                }
                (writes, other) => panic!(
                    "{name}: the dispatch, its storage writes without a format {writes}: {other:?}"
                ),
            }
            // In bounds, the buffer's texels; past the width, zero.
            assert_eq!(words(&out)[..8], [11, 22, 33, 44, 0, 0, 0, 0], "{name}");
            let bytes = words(&data);
            let marked: Vec<u32> = (0..4).map(|t| 0xa000_0000 | t).collect();
            assert_eq!(bytes[dst..dst + 4], marked, "{name}");
            // Nothing past either texture buffer's texels was read into them or written.
            assert_eq!(bytes[dst + 4..dst + 8], [SENTINEL; 4], "{name}");
            assert_eq!(bytes[src + 4..src + 8], [SENTINEL; 4], "{name}");
            assert_eq!(bytes[src..src + 4], [11, 22, 33, 44], "{name}");
            // The host reads the written texels through the texture as in the buffer.
            let mut texels = [0u8; 16];
            let region = Region {
                origin: [0; 3],
                size: [4, 1, 1],
            };
            (written.get_bytes(&mut texels, 16, 0, region, 0, 0))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let first = u32::from_ne_bytes(texels[..4].try_into().expect("a word"));
            assert_eq!(first, 0xa000_0000, "{name}");
            println!("{name}: texture buffers read and written at offsets {src_at} and {dst_at}");
        });
    }

    /// `tb_atomic(ab, out, t)`: thread `t` adds 3 to texel `t` of `ab`, a `texture_buffer<uint,
    /// access::read_write>`, writing the texel it held to `out[t]`, then loads the texel to
    /// `out[8 + t]`.
    const ATOMIC_KERNEL: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @tb_atomic(ptr addrspace(1) %ab, ptr addrspace(1) noundef "air-buffer-no-alias" %out, i32 noundef %t) {
entry:
  %old = tail call <4 x i32> @air.atomic_fetch_add_explicit_texture_buffer_1d.u.v4i32(ptr addrspace(1) %ab, i32 %t, <4 x i32> <i32 3, i32 3, i32 3, i32 3>, i32 0, i32 3)
  %o = extractelement <4 x i32> %old, i64 0
  %p = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %t
  store i32 %o, ptr addrspace(1) %p, align 4
  %now = tail call <4 x i32> @air.atomic_load_explicit_texture_buffer_1d.u.v4i32(ptr addrspace(1) %ab, i32 %t, i32 0, i32 3)
  %n = extractelement <4 x i32> %now, i64 0
  %t8 = add i32 %t, 8
  %q = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %t8
  store i32 %n, ptr addrspace(1) %q, align 4
  ret void
}

declare <4 x i32> @air.atomic_fetch_add_explicit_texture_buffer_1d.u.v4i32(ptr addrspace(1), i32, <4 x i32>, i32, i32)
declare <4 x i32> @air.atomic_load_explicit_texture_buffer_1d.u.v4i32(ptr addrspace(1), i32, i32, i32)

!air.kernel = !{!0}
!air.version = !{!5}
!air.language_version = !{!6}
!0 = !{ptr @tb_atomic, !1, !2}
!1 = !{}
!2 = !{!3, !4, !7}
!3 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.arg_type_name", !"texture_buffer<uint, read_write>", !"air.arg_name", !"ab"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!5 = !{i32 2, i32 8, i32 0}
!6 = !{!"Metal", i32 4, i32 0, i32 0}
!7 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"t"}
"#;

    /// Device options whose translator reads the device's description as `edit` leaves it.
    pub(crate) fn described(
        edit: fn(DeviceDescription) -> DeviceDescription,
    ) -> impl Fn() -> DeviceOptions {
        move || DeviceOptions {
            described: Some(edit),
            ..DeviceOptions::default()
        }
    }

    /// As a device that reads and writes no storage texel buffer without a format answers, as the
    /// UHD Graphics 630's Windows driver does: no format's buffer features hold
    /// `STORAGE_READ_WITHOUT_FORMAT` or `STORAGE_WRITE_WITHOUT_FORMAT`.
    pub(crate) fn no_formatless_texel_buffers(mut d: DeviceDescription) -> DeviceDescription {
        use metal2vulkan::vk::FormatFeatureFlags2 as F;
        for properties in d.formats.formats.values_mut() {
            properties.buffer = (properties.buffer)
                .difference(F::STORAGE_READ_WITHOUT_FORMAT | F::STORAGE_WRITE_WITHOUT_FORMAT);
        }
        d
    }

    /// As a device that reads no `R32_UINT` storage image without a format answers: without
    /// `shaderStorageImageReadWithoutFormat`, Vulkan leaves the format's optimal-tiling
    /// `STORAGE_READ_WITHOUT_FORMAT` to the device, and this one lacks it.
    fn no_formatless_r32_image_reads(mut d: DeviceDescription) -> DeviceDescription {
        use metal2vulkan::vk::{Format, FormatFeatureFlags2 as F};
        d.features
            .remove(&VkFeature::ShaderStorageImageReadWithoutFormat);
        if let Some(r32) = d.formats.formats.get_mut(&Format::R32_UINT) {
            r32.optimal_tiling = r32
                .optimal_tiling
                .difference(F::STORAGE_READ_WITHOUT_FORMAT);
        }
        d
    }

    #[test]
    fn every_device_updates_a_texture_buffer_s_texels_by_an_atomic() {
        let name = "tb_atomic";
        let Some(library) = library(name, llvm_assemble_text(ATOMIC_KERNEL)) else {
            return;
        };
        let mut case = |name: &str, _: &Instance, device: Device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let block = (device.take_block(MemoryClass::Shared, BLOCK)).expect("a block");
            let place =
                |(at, len)| (device.new_buffer(block.id, at, len, Some(0))).expect("a buffer");
            let data = place(DATA);
            let out = place((8192, 64));
            set_words(&data, 0, &[10, 20, 30, 40]);
            let usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
            let texels =
                (data.new_texture(&descriptor(PixelFormat::R32Uint, 4, usage), Some(1), 0, 16))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
            let kernel = state(&device, &library, "tb_atomic");
            (dispatch(&device, &kernel, &[&texels], &[&out], 4))
                .unwrap_or_else(|error| panic!("{name}: the dispatch: {error:?}"));
            let answers = words(&out);
            assert_eq!(answers[..4], [10, 20, 30, 40], "{name}: the texels held");
            assert_eq!(
                answers[8..12],
                [13, 23, 33, 43],
                "{name}: the texels loaded"
            );
            assert_eq!(
                words(&data)[..4],
                [13, 23, 33, 43],
                "{name}: the buffer's bytes"
            );
            println!("{name}: a texture buffer's atomics update its buffer's bytes");
        };
        each_device(Label::TextureBufferAtomics, &mut case);
        let edit = described(no_formatless_texel_buffers);
        each_device_with(
            Label::TextureBufferAtomicsWithoutFormatlessTexelBuffers,
            edit,
            case,
        );
    }

    /// Words of a buffer placed in a heap of either class: a Shared one's as the host reads them,
    /// a Private one's through a blit into `staging`, a Shared buffer at least as long.
    fn heap_words(device: &Device, held: &Buffer, staging: &Buffer) -> Vec<u32> {
        if held.contents().is_some() {
            return words(held);
        }
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut blit = (command_buffer.blit_command_encoder()).expect("a blit encoder");
        (blit.copy_from_buffer_to_buffer(held, 0, staging, 0, held.length())).expect("the copy");
        blit.end_encoding();
        command_buffer.commit().expect("a commit");
        finished("heap words", &command_buffer);
        assert_eq!(command_buffer.error(), None);
        words(staging)[..words_in(held)].to_vec()
    }

    /// Writes `values` to a buffer placed in a heap of either class: a Shared one's through the
    /// host, a Private one's through a blit from `staging`.
    fn set_heap_words(device: &Device, held: &Buffer, staging: &Buffer, values: &[u32]) {
        if held.contents().is_some() {
            return set_words(held, 0, values);
        }
        set_words(staging, 0, values);
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut blit = (command_buffer.blit_command_encoder()).expect("a blit encoder");
        (blit.copy_from_buffer_to_buffer(staging, 0, held, 0, held.length())).expect("the copy");
        blit.end_encoding();
        command_buffer.commit().expect("a commit");
        finished("heap words", &command_buffer);
        assert_eq!(command_buffer.error(), None);
    }

    /// A buffer's words.
    fn words_in(buffer: &Buffer) -> usize {
        usize::try_from(buffer.length() / 4).expect("a length")
    }

    /// Texture buffers placed in a heap, as Metal's heap makes them (`newTextureWithDescriptor:`
    /// of a texture buffer's descriptor), in a Shared and a Private heap at offsets 0, 16 and
    /// 4096. The heap answers a 4-texel `R32Uint` texture buffer 16 bytes at an alignment of 16,
    /// as an Apple M3 Max does. A buffer placed at the same offset first writes the texels and
    /// sentinels past them; the texture buffer placed over those bytes reads them, as Metal's
    /// placement keeps a reused region's bytes, and `tb_atomic` adds 3 to each texel. The buffer
    /// then holds the sums at the texture buffer's offset and the sentinels past them: the
    /// texture buffer lies in place, linear, in the heap's bytes, on a device with unified memory
    /// and without it alike: a device that has it runs once more through the two-copy view
    /// (`each_device_in_both_forms`), where a Shared heap's image texture is one of its own.
    #[test]
    fn every_device_makes_texture_buffers_in_place_in_a_heap() {
        let name = "tb_atomic";
        let Some(library) = library(name, llvm_assemble_text(ATOMIC_KERNEL)) else {
            return;
        };
        each_device_in_both_forms(Label::HeapTextureBuffers, |name, _, device| {
            // One index for each placement, as a texture's index is free again only once it is gone.
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 6))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut index = 0;
            let io = (device.take_block(MemoryClass::Shared, BLOCK)).expect("a block");
            let out = (device.new_buffer(io.id, 0, 64, Some(0))).expect("a buffer");
            let staging = (device.new_buffer(io.id, 4096, 64, Some(0))).expect("a buffer");
            let kernel = state(&device, &library, "tb_atomic");
            let usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
            let alignment = (device.minimum_texture_buffer_alignment(PixelFormat::R32Uint))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            for class in [MemoryClass::Shared, MemoryClass::Private] {
                let block = (device.take_block(class, BLOCK)).expect("a block");
                let heap = HeapRange {
                    block: block.id,
                    offset: 0,
                    len: BLOCK,
                };
                let mut d = descriptor(PixelFormat::R32Uint, 4, usage);
                d.storage_mode = match class {
                    MemoryClass::Shared => StorageMode::Shared,
                    MemoryClass::Private => StorageMode::Private,
                };
                let align = device.core().atom.max(16);
                let answer = (device.heap_texture_size_and_align(&d))
                    .unwrap_or_else(|error| panic!("{name}: {class:?}: the size: {error}"));
                assert_eq!(
                    answer,
                    SizeAndAlign { size: 16, align },
                    "{name}: {class:?}: the device's texel-buffer alignment is {alignment}"
                );
                for at in [0, align, 4096] {
                    let held = (device.new_heap_buffer(heap, at, 32))
                        .unwrap_or_else(|error| panic!("{name}: the heap buffer: {error}"));
                    let laid = [10, 20, 30, 40, SENTINEL, SENTINEL, SENTINEL, SENTINEL];
                    set_heap_words(&device, &held, &staging, &laid);
                    index += 1;
                    let texels = (device.new_heap_texture(&d, Some(index), heap, at))
                        .unwrap_or_else(|error| panic!("{name}: {class:?} at {at}: {error}"));
                    assert_eq!(texels.descriptor().storage_mode, d.storage_mode);
                    set_words(&out, 0, &[0; 16]);
                    (dispatch(&device, &kernel, &[&texels], &[&out], 4))
                        .unwrap_or_else(|error| panic!("{name}: the dispatch: {error:?}"));
                    let answers = words(&out);
                    assert_eq!(
                        answers[..4],
                        [10, 20, 30, 40],
                        "{name}: {class:?} at {at}: the texels the heap's bytes held"
                    );
                    assert_eq!(
                        answers[8..12],
                        [13, 23, 33, 43],
                        "{name}: {class:?} at {at}: the texels loaded"
                    );
                    assert_eq!(
                        heap_words(&device, &held, &staging),
                        [13, 23, 33, 43, SENTINEL, SENTINEL, SENTINEL, SENTINEL],
                        "{name}: {class:?} at {at}: the heap's bytes"
                    );
                    drop((texels, held));
                }
                // Off the alignment, and past the heap's end.
                for at in [align / 2, BLOCK - 8] {
                    let placed = device.new_heap_texture_for_views(&d, heap, at).map(|_| ());
                    assert!(
                        matches!(
                            placed,
                            Err(Error::Refused(Refusal::HeapTexturePlace {
                                offset,
                                size: 16,
                                align: asked,
                                heap_len: BLOCK,
                            })) if (offset, asked) == (at, align)
                        ),
                        "{name}: {class:?} at {at}: {placed:?}"
                    );
                }
                println!(
                    "{name}: {class:?} heap texture buffers in place at 0, {align} and 4096 (the device's \
                     texel-buffer alignment {alignment})"
                );
            }
        });
    }

    #[test]
    fn every_device_updates_a_texture_s_texels_by_an_atomic_declared_with_its_format() {
        let kernel = (ATOMIC_KERNEL.replace("texture_buffer_1d", "texture_1d"))
            .replace("texture_buffer<uint", "texture1d<uint");
        let Some(library) = library("t1d_atomic", llvm_assemble_text(&kernel)) else {
            return;
        };
        let mut case = |name: &str, _: &Instance, device: Device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let block = (device.take_block(MemoryClass::Shared, BLOCK)).expect("a block");
            let out = (device.new_buffer(block.id, 0, 64, Some(0))).expect("a buffer");
            let mut d = TextureDescriptor::new(TextureType::Type1D, PixelFormat::R32Uint, 4, 1);
            d.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
            let texels =
                (device.new_texture(&d, Some(1))).unwrap_or_else(|error| panic!("{name}: {error}"));
            let kernel = state(&device, &library, "tb_atomic");
            (dispatch(&device, &kernel, &[&texels], &[&out], 4))
                .unwrap_or_else(|error| panic!("{name}: the dispatch: {error:?}"));
            let answers = words(&out);
            let added: Vec<u32> = answers[..4].iter().map(|held| held + 3).collect();
            assert_eq!(
                answers[8..12],
                added,
                "{name}: each texel 3 past what it held"
            );
        };
        each_device(Label::TextureAtomics, &mut case);
        each_device_with(
            Label::TextureAtomicsWithoutFormatlessReads,
            described(no_formatless_r32_image_reads),
            case,
        );
    }

    /// `tb_blit_read(t, out, i)`: thread `i` reads texel `i` of `t`, a `texture_buffer<float,
    /// access::read>`, into `out[i]`, a `float4`.
    const BLIT_READ_KERNEL: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @tb_blit_read(ptr addrspace(1) %t, ptr addrspace(1) noundef "air-buffer-no-alias" %out, i32 noundef %i) {
entry:
  %s = tail call ptr addrspace(2) @air.get_read_sampler()
  %r = tail call { <4 x float>, i8 } @air.read_texture_buffer_1d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) %s, i32 %i, i32 1)
  %v = extractvalue { <4 x float>, i8 } %r, 0
  %p = getelementptr inbounds <4 x float>, ptr addrspace(1) %out, i32 %i
  store <4 x float> %v, ptr addrspace(1) %p, align 16
  ret void
}

declare ptr addrspace(2) @air.get_read_sampler()
declare { <4 x float>, i8 } @air.read_texture_buffer_1d.v4f32(ptr addrspace(1), ptr addrspace(2), i32, i32)

!air.kernel = !{!0}
!air.version = !{!5}
!air.language_version = !{!6}
!0 = !{ptr @tb_blit_read, !1, !2}
!1 = !{}
!2 = !{!3, !4, !7}
!3 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"texture_buffer<float, read>", !"air.arg_name", !"t"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}
!5 = !{i32 2, i32 8, i32 0}
!6 = !{!"Metal", i32 4, i32 0, i32 0}
!7 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"i"}
"#;

    /// A texture buffer filled by a blit and read back three ways, as a guest fills its model's
    /// texel data: an `RGBA8Unorm` texture buffer of 64 texels at offset 256 in a buffer placed in a
    /// Private heap, whose bytes a blit first fills with 0x5a. A blit copies 32 texels of a Shared
    /// buffer into texels 16 to 47 (`copy_from_buffer`), then texels 8 to 55 out into a Shared
    /// buffer (`copy_from_texture_to_buffer`), and the heap buffer's bytes into another
    /// (`copy_from_buffer_to_buffer`); a kernel then reads every texel through the texture buffer.
    /// Each read holds the source's bytes at texels 16 to 47 and 0x5a around them, the kernel's
    /// each texel's channels as their bytes over 255.
    #[test]
    fn every_device_fills_a_texture_buffer_by_a_blit_and_reads_it_back() {
        let Some(library) = library("tb_blit_read", llvm_assemble_text(BLIT_READ_KERNEL)) else {
            return;
        };
        each_device(Label::TextureBufferBlits, |name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            const LEN: u64 = 4096;
            const AT: u64 = 256;
            let private = (device.take_block(MemoryClass::Private, BLOCK)).expect("a block");
            let heap = HeapRange {
                block: private.id,
                offset: 0,
                len: BLOCK,
            };
            let held = (device.new_heap_buffer(heap, 0, LEN))
                .unwrap_or_else(|error| panic!("{name}: the heap buffer: {error}"));
            let shared = (device.take_block(MemoryClass::Shared, BLOCK)).expect("a block");
            let place =
                |(at, len)| (device.new_buffer(shared.id, at, len, Some(0))).expect("a buffer");
            let source = place((0, 128));
            let out_blit = place((4096, 192));
            let out_bytes = place((8192, LEN));
            let out_kernel = place((12288, 64 * 16));
            let bytes: Vec<u8> = (0..128u32).map(|k| (k * 7 + 3) as u8).collect();
            let source_words: Vec<u32> = (bytes.chunks(4))
                .map(|word| u32::from_ne_bytes(word.try_into().expect("a word")))
                .collect();
            set_words(&source, 0, &source_words);
            let mut d = descriptor(PixelFormat::RGBA8Unorm, 64, TextureUsage::SHADER_READ);
            d.storage_mode = StorageMode::Private;
            let texels = (held.new_texture(&d, Some(1), AT, 256))
                .unwrap_or_else(|error| panic!("{name}: the texture buffer: {error}"));
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = command_buffer
                .blit_command_encoder()
                .expect("a blit encoder");
            let at = |x: u32| TexturePlace {
                slice: 0,
                level: 0,
                origin: [x, 0, 0],
            };
            let rows = |row: u64| BufferLayout {
                offset: 0,
                bytes_per_row: row,
                bytes_per_image: 0,
            };
            (blit.fill_buffer(&held, 0..LEN, 0x5a)).expect("the fill");
            (blit.copy_from_buffer(&source, rows(128), [32, 1, 1], &texels, at(16)))
                .unwrap_or_else(|error| panic!("{name}: the copy in: {error}"));
            (blit.copy_from_texture_to_buffer(&texels, at(8), [48, 1, 1], &out_blit, rows(192)))
                .unwrap_or_else(|error| panic!("{name}: the copy out: {error}"));
            (blit.copy_from_buffer_to_buffer(&held, 0, &out_bytes, 0, LEN))
                .unwrap_or_else(|error| panic!("{name}: the buffer's bytes: {error}"));
            blit.end_encoding();
            let kernel = state(&device, &library, "tb_blit_read");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            (encoder.set_compute_pipeline_state(&kernel)).expect("the state");
            (encoder.set_texture(Some(&texels), 0)).expect("the texture");
            (encoder.set_buffer(Some(&out_kernel), 0, 0)).expect("the buffer");
            (encoder.dispatch_threadgroups([1, 1, 1], [64, 1, 1]))
                .unwrap_or_else(|error| panic!("{name}: the dispatch: {error}"));
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            // The texture buffer's bytes as the fill and the copy in leave them.
            let mut expected = vec![0x5a_u8; LEN as usize];
            let first = (AT + 16 * 4) as usize;
            expected[first..first + 128].copy_from_slice(&bytes);
            let read = |buffer: &Buffer| -> Vec<u8> {
                words(buffer)
                    .iter()
                    .flat_map(|word| word.to_ne_bytes())
                    .collect()
            };
            assert_eq!(read(&out_bytes), expected, "{name}: the buffer's bytes");
            let out = (AT + 8 * 4) as usize;
            assert_eq!(
                read(&out_blit),
                expected[out..out + 192],
                "{name}: texels 8 to 55 copied out"
            );
            let floats: Vec<f32> = words(&out_kernel).into_iter().map(f32::from_bits).collect();
            let kernel_bytes: Vec<u8> = (floats.iter())
                .map(|channel| (channel * 255.0).round() as u8)
                .collect();
            assert_eq!(
                kernel_bytes,
                expected[AT as usize..AT as usize + 256],
                "{name}: the texels a kernel read"
            );
            println!("{name}: a texture buffer filled by a blit and read back three ways");
            drop((command_buffer, queue, texels));
        });
    }

    /// Blit copies between texture buffers and a texture (`copy_from_texture`), which Metal makes:
    /// two `RGBA8Unorm` texture buffers of 64 texels over a Shared buffer, A at offset 0 holding
    /// known bytes and B at offset 1024 holding 0x5a, and a Private 2D texture of 16 x 4. A blit
    /// copies texels 8 to 23 of A into texels 4 to 19 of B, texels 0 to 15 of A into row 2 of the
    /// texture, and that row back into texels 32 to 47 of B. B then holds A's bytes at both places
    /// and 0x5a around them, and A keeps its own.
    #[test]
    fn every_device_copies_between_texture_buffers_and_a_texture_by_a_blit() {
        each_device(Label::TextureBufferCopies, |name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 3))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let block = (device.take_block(MemoryClass::Shared, BLOCK)).expect("a block");
            let data = (device.new_buffer(block.id, DATA.0, DATA.1, Some(0))).expect("a buffer");
            let known: Vec<u8> = (0..256u32).map(|k| (k * 5 + 1) as u8).collect();
            let known_words: Vec<u32> = (known.chunks(4))
                .map(|word| u32::from_ne_bytes(word.try_into().expect("a word")))
                .collect();
            set_words(&data, 0, &known_words);
            set_words(&data, 256, &[0x5a5a_5a5a; 64]);
            let d = descriptor(PixelFormat::RGBA8Unorm, 64, TextureUsage::SHADER_READ);
            let a = (data.new_texture(&d, Some(1), 0, 256))
                .unwrap_or_else(|error| panic!("{name}: texture buffer A: {error}"));
            let b = (data.new_texture(&d, Some(2), 1024, 256))
                .unwrap_or_else(|error| panic!("{name}: texture buffer B: {error}"));
            let mut plain =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 16, 4);
            plain.usage = TextureUsage::SHADER_READ;
            plain.storage_mode = StorageMode::Private;
            let texture = (device.new_texture(&plain, Some(3)))
                .unwrap_or_else(|error| panic!("{name}: the texture: {error}"));
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut blit = command_buffer
                .blit_command_encoder()
                .expect("a blit encoder");
            let at = |x: u32, y: u32| TexturePlace {
                slice: 0,
                level: 0,
                origin: [x, y, 0],
            };
            (blit.copy_from_texture(&a, at(8, 0), [16, 1, 1], &b, at(4, 0)))
                .unwrap_or_else(|error| panic!("{name}: A into B: {error}"));
            (blit.copy_from_texture(&a, at(0, 0), [16, 1, 1], &texture, at(0, 2)))
                .unwrap_or_else(|error| panic!("{name}: A into the texture: {error}"));
            (blit.copy_from_texture(&texture, at(0, 2), [16, 1, 1], &b, at(32, 0)))
                .unwrap_or_else(|error| panic!("{name}: the texture into B: {error}"));
            blit.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            let bytes: Vec<u8> = words(&data)
                .iter()
                .flat_map(|word| word.to_ne_bytes())
                .collect();
            let mut expected = vec![0x5a_u8; 256];
            expected[16..80].copy_from_slice(&known[32..96]);
            expected[128..192].copy_from_slice(&known[..64]);
            assert_eq!(bytes[..256], known[..], "{name}: A keeps its bytes");
            assert_eq!(bytes[1024..1280], expected[..], "{name}: B's bytes");
            println!("{name}: texture buffers copied into each other and through a texture");
            drop((command_buffer, queue, a, b, texture));
        });
    }

    #[test]
    fn every_device_refuses_what_metal_refuses_of_a_texture_buffer_and_what_is_not_built() {
        each_device(Label::TextureBufferRefusals, |name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let block = (device.take_block(MemoryClass::Shared, BLOCK)).expect("a block");
            let data = (device.new_buffer(block.id, DATA.0, DATA.1, Some(0))).expect("a buffer");
            let read = TextureUsage::SHADER_READ;
            let d = descriptor(PixelFormat::R32Uint, 4, read);
            let alignment = (device.minimum_texture_buffer_alignment(PixelFormat::R32Uint))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let refused = |result: Result<Texture, Error>| match result {
                Ok(_) => panic!("{name}: made"),
                Err(error) => error,
            };
            // Made other than over a buffer.
            assert!(matches!(
                refused(device.new_texture(&d, Some(1))),
                Error::Refused(Refusal::TextureBufferNotOverBuffer)
            ));
            // An offset off the alignment, where the device has one above a byte.
            if alignment > 1 {
                assert!(matches!(
                    refused(data.new_texture(&d, Some(1), alignment + 1, 16)),
                    Error::Refused(Refusal::TextureBufferAlignment {
                        pixel_format: PixelFormat::R32Uint,
                        alignment: a,
                        ..
                    }) if a == alignment
                ));
            }
            // A row's bytes below its texels', and texels past the buffer.
            for (width, bytes_per_row) in [(4, 15), (2048, 8192)] {
                let d = descriptor(PixelFormat::R32Uint, width, read);
                assert!(matches!(
                    refused(data.new_texture(&d, Some(1), 0, bytes_per_row)),
                    Error::Refused(Refusal::BufferTextureLayout { .. })
                ));
            }
            // More than one row, level, slice or sample.
            let mut tall = d;
            tall.height = 2;
            assert!(matches!(
                refused(data.new_texture(&tall, Some(1), 0, 16)),
                Error::Refused(Refusal::TextureExtentForType)
            ));
            let mut levels = d;
            levels.mipmap_level_count = 2;
            assert!(matches!(
                refused(data.new_texture(&levels, Some(1), 0, 16)),
                Error::Refused(Refusal::TextureLevelCount { levels: 2, max: 1 })
            ));
            // A swizzle: refused with writes as Metal refuses it, not built with reads where it
            // changes the format's read (red from green, which `R32Uint` reads as 0).
            let mut swizzled = d;
            swizzled.swizzle = TextureSwizzleChannels {
                red: TextureSwizzle::Green,
                ..TextureSwizzleChannels::DEFAULT
            };
            assert!(matches!(
                refused(data.new_texture(&swizzled, Some(1), 0, 16)),
                Error::Unsupported(Gap::TextureBufferSwizzle {
                    pixel_format: PixelFormat::R32Uint,
                    swizzle,
                }) if swizzle == swizzled.swizzle
            ));
            swizzled.usage = TextureUsage::SHADER_WRITE;
            assert!(matches!(
                refused(data.new_texture(&swizzled, Some(1), 0, 16)),
                Error::Refused(Refusal::TextureSwizzleWithWrites)
            ));
            // A format of two planes, which no texel buffer holds.
            assert!(matches!(
                device.minimum_texture_buffer_alignment(PixelFormat::RGB10A82PXR10),
                Err(Error::Unsupported(Gap::TextureFormat {
                    pixel_format: PixelFormat::RGB10A82PXR10,
                    ..
                }))
            ));
            // A view of one as another texture type.
            let texels = (data.new_texture(&d, Some(1), 0, 16))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert!(matches!(
                texels.new_texture_view(
                    PixelFormat::R32Uint,
                    TextureType::Type1D,
                    0..1,
                    0..1,
                    Some(2)
                ),
                Err(Error::Unsupported(Gap::TextureView {
                    kind: TextureViewKind::TextureBuffer
                }))
            ));
            drop(texels);
            println!(
                "{name}: texture buffers refused as Metal refuses them, alignment {alignment}"
            );
        });
    }
}
