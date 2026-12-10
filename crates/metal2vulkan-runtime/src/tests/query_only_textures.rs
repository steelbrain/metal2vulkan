//! An argument buffer's texture that a kernel only queries, under a device cfg on every device of
//! the cfg's kind and under the validation layer: the query reads the texture the resource ID in
//! the argument buffer names, whatever its numeric type. `abq_2d` writes the width of an
//! `R32Uint` 2D texture of 12 × 5 and three levels, and `abq_cube_array` the cube count of an
//! `RGBA8Uint` cube array of two cubes, from each of four threads; the translator declares each
//! member's array `Float`, as nothing but the member's MSL type name types a texture only queried.
//!
//! `llvm-as` assembles the kernels; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, finished};
    use crate::tests::draw::on_device::Buffers;
    use crate::tests::labels::Label;
    use crate::{
        ComputePipelineDescriptor, DispatchType, FunctionDescriptor, IndexClass, Library,
        PixelFormat, Resource, ResourceUsage, StageSource, StorageMode, TextureDescriptor,
        TextureType, TextureUsage,
    };
    use metal2vulkan_devtools::{llvm_assemble_text, AssembleError};

    /// Threads a dispatch, all in one threadgroup.
    const THREADS: u32 = 4;

    /// The first texture index the test takes.
    const FIRST: u32 = 1;

    /// The owned synthetic kernels: each loads its argument buffer's texture and writes one query
    /// of it from every thread.
    const KERNELS: &str = r#"; Owned synthetic kernels.
source_filename = "query_only_textures.metal"

%struct.Q = type { ptr addrspace(1) }
define void @abq_2d(ptr addrspace(2) %q, ptr addrspace(1) %out, i32 %gid) {
  %pt = getelementptr inbounds %struct.Q, ptr addrspace(2) %q, i64 0, i32 0
  %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8
  %w = call i32 @air.get_width_texture_2d(ptr addrspace(1) %t, i32 0)
  %o = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %gid
  store i32 %w, ptr addrspace(1) %o, align 4
  ret void
}
define void @abq_cube_array(ptr addrspace(2) %q, ptr addrspace(1) %out, i32 %gid) {
  %pt = getelementptr inbounds %struct.Q, ptr addrspace(2) %q, i64 0, i32 0
  %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8
  %n = call i32 @air.get_array_size_texture_cube_array(ptr addrspace(1) %t)
  %o = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %gid
  store i32 %n, ptr addrspace(1) %o, align 4
  ret void
}
declare i32 @air.get_width_texture_2d(ptr addrspace(1), i32)
declare i32 @air.get_array_size_texture_cube_array(ptr addrspace(1))
!air.kernel = !{!0, !9}
!air.version = !{!7}
!air.language_version = !{!8}
!0 = !{ptr @abq_2d, !1, !2}
!1 = !{}
!2 = !{!3, !5, !6}
!3 = !{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !4, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Q", !"air.arg_name", !"q"}
!4 = !{i32 0, i32 8, i32 0, !"texture2d<uint, sample>", !"t", !"air.indirect_argument", !12}
!5 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!6 = !{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
!7 = !{i32 2, i32 8, i32 0}
!8 = !{!"Metal", i32 4, i32 0, i32 0}
!9 = !{ptr @abq_cube_array, !1, !10}
!10 = !{!11, !5, !6}
!11 = !{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !13, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Q", !"air.arg_name", !"q"}
!12 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<uint, sample>", !"air.arg_name", !"t"}
!13 = !{i32 0, i32 8, i32 0, !"texturecube_array<uint, sample>", !"t", !"air.indirect_argument", !14}
!14 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texturecube_array<uint, sample>", !"air.arg_name", !"t"}
"#;

    /// Each kernel answers its texture's size through the argument buffer: the 2D texture's width
    /// 12 and the cube array's 2 cubes, from every thread, the word past them kept.
    #[test]
    fn every_device_answers_a_query_only_argument_buffer_texture_of_another_numeric_type() {
        let bitcode = match llvm_assemble_text(KERNELS) {
            Ok(bitcode) => bitcode,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("query_only_textures: {error:?}"),
        };
        let library = Library::from_air(&bitcode).expect("the library");
        let descriptor = |entry: &str| {
            let function = library.function(entry).expect("the kernel");
            ComputePipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(function)))
        };
        let cases = [
            (
                "abq_2d",
                TextureType::Type2D,
                PixelFormat::R32Uint,
                12,
                5,
                3,
                1,
                12u32,
            ),
            (
                "abq_cube_array",
                TextureType::CubeArray,
                PixelFormat::RGBA8Uint,
                4,
                4,
                1,
                2,
                2,
            ),
        ];
        each_device(Label::QueryOnlyTextures, |name, _, device| {
            let _textures = (device.grant_indices(IndexClass::Texture, FIRST, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            for (index, (entry, texture_type, format, w, h, levels, layers, want)) in
                (FIRST..).zip(cases)
            {
                let state = (device.new_compute_pipeline_state(
                    &descriptor(entry),
                    crate::tests::no_constexpr_samplers,
                ))
                .unwrap_or_else(|error| panic!("{name}: {entry}: {error}"));
                let mut d = TextureDescriptor::new(texture_type, format, w, h);
                d.mipmap_level_count = levels;
                d.array_length = layers;
                d.usage = TextureUsage::SHADER_READ;
                d.storage_mode = StorageMode::Private;
                let texture = (device.new_texture(&d, Some(index)))
                    .unwrap_or_else(|error| panic!("{name}: {entry}: {error}"));
                let id = texture.gpu_resource_id().to_bits();
                let args = buffers.of(&device, &id.to_le_bytes());
                let out = buffers.of(&device, &[0xA5; 4 * THREADS as usize + 4]);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                encoder.set_compute_pipeline_state(&state).expect("a state");
                encoder.set_buffer(Some(&args), 0, 0).expect("a buffer");
                encoder.set_buffer(Some(&out), 0, 1).expect("a buffer");
                (encoder.use_resource(Resource::Texture(&texture), ResourceUsage::READ))
                    .expect("the texture");
                (encoder.dispatch_threads([THREADS, 1, 1], [THREADS, 1, 1]))
                    .unwrap_or_else(|error| panic!("{name}: {entry}: {error}"));
                encoder.end_encoding();
                command_buffer.commit().expect("a commit");
                finished(name, &command_buffer);
                assert_eq!(command_buffer.error(), None, "{name}: {entry}");
                let contents = out.contents().expect("a Shared buffer");
                // SAFETY: the dispatch that wrote the buffer completed, and its writes reach the
                // host.
                let got = unsafe {
                    std::slice::from_raw_parts(contents.as_ptr(), 4 * THREADS as usize + 4)
                };
                let mut expect: Vec<u8> = (0..THREADS).flat_map(|_| want.to_le_bytes()).collect();
                expect.extend_from_slice(&[0xA5; 4]);
                assert_eq!(got, &expect[..], "{name}: {entry}");
                drop((texture, command_buffer));
            }
            println!("{name}: two query-only argument buffer textures of an integer type answered");
        });
    }
}
