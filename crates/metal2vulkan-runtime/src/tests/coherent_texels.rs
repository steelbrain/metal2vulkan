//! A storage image's texels handed between the threads of a threadgroup beside a coherent store,
//! under a device cfg, on every device of the cfg's kind. The kernel reads its texel of a
//! `read_write` `texture2d<uint>`, writes it back plus one, crosses a threadgroup barrier over
//! device and texture memory, reads its neighbour's texel and stores it with
//! `air.store.device_coherent`. The coherent store selects the Vulkan memory model where the device
//! has it, under which the translator gives a storage image's reads and writes `NonPrivateTexel`,
//! so the barrier orders them with the other invocations' as it does under `GLSL450`
//! (`lower::sync::memory_model` in the translator): every thread reads its neighbour's write, never
//! the texel's earlier value. The test prints how many threads read each before it checks them.
//!
//! Between threadgroups, a texture of MSL's `memory_coherence_device`, whose reads and writes are
//! coherent at device scope (`engine/coherent_texture_handoff`'s `coherent_texture_handoff_seen`):
//! threadgroup 0's 64 threads write their texels, fence texture memory at device scope with release
//! order and raise a flag; threadgroup 1's load the flag a bounded number of times, fence with
//! acquire order and read the texel of their index. The test counts the reads that saw all 64 writers' flag and, of those, the ones that read
//! the written texel, and prints both: a read that saw the flag must read the written texel. A
//! device that runs the second threadgroup to the end of its bounded wait before the first shows
//! no flag, and its run checks nothing across threadgroups; the line says so.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, finished};
    use crate::tests::labels::Label;
    use crate::{
        ComputePipelineDescriptor, DispatchType, FunctionDescriptor, HostBytes, IndexClass,
        Library, MemoryClass, PixelFormat, Region, StageSource, StorageMode, TextureDescriptor,
        TextureType, TextureUsage,
    };
    use metal2vulkan_devtools::{llvm_assemble, AssembleError};

    /// The grid, in threadgroups of 8 by 8: a thread's neighbour, `x ^ 1`, is in its threadgroup.
    const WIDTH: u32 = 64;
    const HEIGHT: u32 = 16;

    /// `coherent_texel_handoff(tex, out, gid)`: texel `gid` plus one written back, the threadgroup
    /// barrier (`mem_device | mem_texture`, threadgroup scope), texel `(x ^ 1, y)` read and stored
    /// coherently to `out[y * 64 + x]`.
    const KERNEL: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @coherent_texel_handoff(ptr addrspace(1) %tex, ptr addrspace(1) %out, <2 x i32> %gid) {
entry:
  %s = call ptr addrspace(2) @air.get_read_sampler()
  %r = call { <4 x i32>, i8 } @air.read_texture_2d.u.v4i32(ptr addrspace(1) %tex, ptr addrspace(2) %s, <2 x i32> %gid, <2 x i32> zeroinitializer, i32 0, i32 3)
  %v = extractvalue { <4 x i32>, i8 } %r, 0
  %w = add <4 x i32> %v, <i32 1, i32 1, i32 1, i32 1>
  call void @air.write_texture_2d.u.v4i32(ptr addrspace(1) %tex, <2 x i32> %gid, <4 x i32> %w, i32 0, i32 3)
  call void @air.wg.barrier(i32 5, i32 1)
  %n = xor <2 x i32> %gid, <i32 1, i32 0>
  %r2 = call { <4 x i32>, i8 } @air.read_texture_2d.u.v4i32(ptr addrspace(1) %tex, ptr addrspace(2) %s, <2 x i32> %n, <2 x i32> zeroinitializer, i32 0, i32 3)
  %v2 = extractvalue { <4 x i32>, i8 } %r2, 0
  %e = extractelement <4 x i32> %v2, i32 0
  %x = extractelement <2 x i32> %gid, i32 0
  %y = extractelement <2 x i32> %gid, i32 1
  %row = mul i32 %y, 64
  %i = add i32 %row, %x
  %p = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %i
  call void @air.store.device_coherent.i32.p1i32(i32 %e, ptr addrspace(1) %p)
  ret void
}

declare ptr addrspace(2) @air.get_read_sampler()
declare { <4 x i32>, i8 } @air.read_texture_2d.u.v4i32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)
declare void @air.write_texture_2d.u.v4i32(ptr addrspace(1), <2 x i32>, <4 x i32>, i32, i32)
declare void @air.wg.barrier(i32, i32)
declare void @air.store.device_coherent.i32.p1i32(i32, ptr addrspace(1))

!air.kernel = !{!0}
!air.version = !{!6}
!air.language_version = !{!7}
!0 = !{ptr @coherent_texel_handoff, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5}
!3 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.arg_type_name", !"texture2d<uint, read_write>", !"air.arg_name", !"tex"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!5 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"gid"}
!6 = !{i32 2, i32 8, i32 0}
!7 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

    /// [`KERNEL`]'s library, or None where `llvm-as` is missing.
    fn library() -> Option<Library> {
        let dir = std::env::temp_dir().join(format!("m2v-coherent-texels-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch directory");
        let path = dir.join("coherent_texels.ll");
        std::fs::write(&path, KERNEL).expect("the kernel's text");
        let assembled = llvm_assemble(&path);
        let _ = std::fs::remove_dir_all(&dir);
        match assembled {
            Ok(bitcode) => Some(Library::from_air(&bitcode).expect("the library")),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: coherent texels: {why}");
                None
            }
            Err(error) => panic!("coherent texels: {error:?}"),
        }
    }

    /// Texel `(x, y)`'s value before the kernel.
    fn before(x: u32, y: u32) -> u32 {
        1000 + y * WIDTH + x
    }

    #[test]
    fn each_device_orders_a_storage_images_texels_across_a_barrier_beside_a_coherent_store() {
        let Some(library) = library() else {
            return;
        };
        each_device(Label::CoherentTexels, |name, _, device| {
            let function = library
                .function("coherent_texel_handoff")
                .expect("the function");
            let source = StageSource::Function(FunctionDescriptor::new(function));
            let state = (device.new_compute_pipeline_state(
                &ComputePipelineDescriptor::new(source),
                crate::tests::no_constexpr_samplers,
            ))
            .unwrap_or_else(|error| panic!("{name}: the pipeline: {error}"));
            let first = IndexClass::Texture.range().start;
            (device.grant_indices(IndexClass::Texture, first, 1)).expect("a grant");
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::R32Uint, WIDTH, HEIGHT);
            d.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
            d.storage_mode = StorageMode::Shared;
            let texture = (device.new_texture(&d, Some(first)))
                .unwrap_or_else(|error| panic!("{name}: the texture: {error}"));
            let texels: Vec<u8> = (0..HEIGHT)
                .flat_map(|y| (0..WIDTH).flat_map(move |x| before(x, y).to_ne_bytes()))
                .collect();
            let whole = Region {
                origin: [0; 3],
                size: [WIDTH, HEIGHT, 1],
            };
            let row = u64::from(WIDTH) * 4;
            (texture.replace_region(whole, 0, 0, HostBytes::from(&texels[..]), row, 0))
                .unwrap_or_else(|error| panic!("{name}: the texels: {error}"));
            let len = row * u64::from(HEIGHT);
            let block = (device.take_block(MemoryClass::Shared, len))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let out = (device.new_buffer(block.id, 0, len, Some(0))).expect("a buffer");
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            let done = |result: Result<(), crate::Error>| {
                result.unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            done(encoder.set_compute_pipeline_state(&state));
            done(encoder.set_texture(Some(&texture), 0));
            done(encoder.set_buffer(Some(&out), 0, 0));
            done(encoder.dispatch_threads([WIDTH, HEIGHT, 1], [8, 8, 1]));
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished(name, &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}");
            let contents = out.contents().expect("a Shared buffer");
            // SAFETY: the buffer holds `len` bytes, which no command writes any more.
            let bytes = unsafe { std::slice::from_raw_parts(contents.as_ptr(), len as usize) };
            let read: Vec<u32> = (bytes.as_chunks::<4>().0.iter())
                .map(|w| u32::from_ne_bytes(*w))
                .collect();
            let (mut written, mut earlier, mut other) = (0, 0, Vec::new());
            for y in 0..HEIGHT {
                for x in 0..WIDTH {
                    let got = read[(y * WIDTH + x) as usize];
                    let was = before(x ^ 1, y);
                    if got == was + 1 {
                        written += 1;
                    } else if got == was {
                        earlier += 1;
                    } else {
                        other.push((x, y, got));
                    }
                }
            }
            println!(
                "coherent_texels: {name}: of {} threads, {written} read their neighbour's write, \
                 {earlier} its texel's earlier value, {} another",
                WIDTH * HEIGHT,
                other.len()
            );
            assert_eq!(
                (written, earlier, other.first()),
                (WIDTH * HEIGHT, 0, None),
                "{name}: each thread reads its neighbour's write"
            );
        });
    }

    /// The threads of each of the handoff's two threadgroups.
    const WRITERS: u32 = 64;

    #[test]
    fn each_device_hands_a_device_coherent_texture_between_threadgroups() {
        let path = metal2vulkan_devtools::engine_dir().join("coherent_texture_handoff.ll");
        let library = match llvm_assemble(&path) {
            Ok(bitcode) => Library::from_air(&bitcode).expect("the library"),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: coherent texels: {why}");
                return;
            }
            Err(error) => panic!("{}: {error:?}", path.display()),
        };
        each_device(
            Label::CoherentTexelsBetweenThreadgroups,
            |name, _, device| {
                let function =
                    (library.function("coherent_texture_handoff_seen")).expect("the function");
                let source = StageSource::Function(FunctionDescriptor::new(function));
                let state = (device.new_compute_pipeline_state(
                    &ComputePipelineDescriptor::new(source),
                    crate::tests::no_constexpr_samplers,
                ))
                .unwrap_or_else(|error| panic!("{name}: the pipeline: {error}"));
                let first = IndexClass::Texture.range().start;
                (device.grant_indices(IndexClass::Texture, first, 1)).expect("a grant");
                let mut d =
                    TextureDescriptor::new(TextureType::Type2D, PixelFormat::R32Uint, WRITERS, 1);
                d.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
                d.storage_mode = StorageMode::Shared;
                let texture = (device.new_texture(&d, Some(first)))
                    .unwrap_or_else(|error| panic!("{name}: the texture: {error}"));
                let zeros = vec![0u8; WRITERS as usize * 4];
                let whole = Region {
                    origin: [0; 3],
                    size: [WRITERS, 1, 1],
                };
                let row = u64::from(WRITERS) * 4;
                (texture.replace_region(whole, 0, 0, HostBytes::from(&zeros[..]), row, 0))
                    .unwrap_or_else(|error| panic!("{name}: the texels: {error}"));
                let len = 256 + u64::from(WRITERS) * 8;
                let block = (device.take_block(MemoryClass::Shared, len))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let flag = (device.new_buffer(block.id, 0, 256, Some(0))).expect("a buffer");
                let out = (device.new_buffer(block.id, 256, len - 256, Some(0))).expect("a buffer");
                let queue = device.new_command_queue(1).expect("a queue");
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                let done = |result: Result<(), crate::Error>| {
                    result.unwrap_or_else(|error| panic!("{name}: {error}"))
                };
                done(encoder.set_compute_pipeline_state(&state));
                done(encoder.set_texture(Some(&texture), 0));
                done(encoder.set_buffer(Some(&flag), 0, 0));
                done(encoder.set_buffer(Some(&out), 0, 1));
                done(encoder.dispatch_threadgroups([2, 1, 1], [WRITERS, 1, 1]));
                encoder.end_encoding();
                command_buffer.commit().expect("a commit");
                finished(name, &command_buffer);
                assert_eq!(command_buffer.error(), None, "{name}");
                let contents = out.contents().expect("a Shared buffer");
                // SAFETY: the buffer holds `len - 256` bytes, which no command writes any more.
                let bytes =
                    unsafe { std::slice::from_raw_parts(contents.as_ptr(), (len - 256) as usize) };
                let words: Vec<u32> = (bytes.as_chunks::<4>().0.iter())
                    .map(|w| u32::from_ne_bytes(*w))
                    .collect();
                let (mut saw, mut fresh) = (0, 0);
                for i in 0..WRITERS {
                    let (seen, texel) = (words[2 * i as usize], words[2 * i as usize + 1]);
                    if seen == WRITERS {
                        saw += 1;
                        if texel == 1000 + i {
                            fresh += 1;
                        }
                    }
                }
                let shown = match saw {
                    0 => "; no read saw the flag, so this run checks nothing across threadgroups",
                    _ => "",
                };
                println!(
                "coherent_texels: {name}: handoff: of {WRITERS} reads, {saw} saw every writer's \
                 flag, and of those {fresh} read the written texel{shown}"
            );
                assert_eq!(
                    fresh, saw,
                    "{name}: a read that saw the flag reads the written texel"
                );
            },
        );
    }
}
