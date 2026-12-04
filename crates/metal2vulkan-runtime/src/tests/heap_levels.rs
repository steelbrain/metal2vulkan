//! `get_num_mip_levels` of an argument buffer's `texture2d_array<uint, ...>`, under a device cfg
//! on every device of the cfg's kind.
//!
//! A `read_write` member made with `ShaderRead` and `ShaderWrite` usage, 4 by 4 texels over 2
//! slices and 3 levels: its kernel stores the count it answers into 4 words, and on every device
//! each is 3. A `write` member's kernel is refused as `Unsupported` (`Lowering(Texture)`): its
//! texture need not have a sampled view to count. `llvm-as` assembles the kernels; without it the
//! test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, finished, Arena};
    use crate::tests::storage_element::on_device::place_id;
    use crate::{
        ComputePipelineDescriptor, DispatchType, FunctionDescriptor, IndexClass, Library,
        PixelFormat, Resource, ResourceUsage, StageSource, TextureDescriptor, TextureType,
        TextureUsage,
    };
    use metal2vulkan_devtools::{llvm_assemble_text, AssembleError};

    /// Threads per dispatch.
    const THREADS: u32 = 4;
    /// The texture's mip levels.
    const LEVELS: u32 = 3;

    /// The kernel `name` over the `texture2d_array<uint, access>` argument buffer 0 holds (`air`
    /// the access's AIR spelling), with metadata nodes numbered from `base`: it stores the
    /// texture's level count at buffer 1's `gid`. Returns its definition and its metadata.
    fn kernel(name: &str, (access, air): (&str, &str), base: u32) -> (String, String) {
        let [k, args, a, buffer, tex, dst, gid] = std::array::from_fn(|n| base + n as u32);
        let define = format!(
            "define void @{name}(ptr addrspace(2) %r, ptr addrspace(1) %dst, i32 %gid) {{\n\
             \x20 %pt = getelementptr inbounds %struct.T, ptr addrspace(2) %r, i64 0, i32 0\n\
             \x20 %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8\n\
             \x20 %n = call i32 @air.get_num_mip_levels_texture_2d_array(ptr addrspace(1) %t)\n\
             \x20 %p = getelementptr inbounds i32, ptr addrspace(1) %dst, i32 %gid\n\
             \x20 store i32 %n, ptr addrspace(1) %p, align 4\n\
             \x20 ret void\n}}\n"
        );
        let meta = format!(
            "!{k} = !{{ptr @{name}, !1, !{args}}}\n\
             !{args} = !{{!{a}, !{dst}, !{gid}}}\n\
             !{a} = !{{i32 0, !\"air.indirect_buffer\", !\"air.buffer_size\", i32 8, \
             !\"air.location_index\", i32 0, i32 1, !\"air.read\", !\"air.address_space\", i32 2, \
             !\"air.struct_type_info\", !{buffer}, !\"air.arg_type_size\", i32 8, \
             !\"air.arg_type_align_size\", i32 8, !\"air.arg_type_name\", !\"T\", \
             !\"air.arg_name\", !\"r\"}}\n\
             !{buffer} = !{{i32 0, i32 8, i32 0, !\"texture2d_array<uint, {access}>\", !\"t\", \
             !\"air.indirect_argument\", !{tex}}}\n\
             !{tex} = !{{i32 0, !\"air.texture\", !\"air.location_index\", i32 0, i32 1, \
             !\"air.{air}\", !\"air.arg_type_name\", !\"texture2d_array<uint, {access}>\", \
             !\"air.arg_name\", !\"t\"}}\n\
             !{dst} = !{{i32 1, !\"air.buffer\", !\"air.location_index\", i32 1, i32 1, \
             !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, \
             !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", \
             !\"air.arg_name\", !\"dst\"}}\n\
             !{gid} = !{{i32 2, !\"air.thread_position_in_grid\", !\"air.arg_type_name\", \
             !\"uint\", !\"air.arg_name\", !\"gid\"}}\n"
        );
        (define, meta)
    }

    /// The library's text: `levels_rw` over a `read_write` member, `levels_w` over a `write` one.
    fn module() -> String {
        let (rw, rw_meta) = kernel("levels_rw", ("read_write", "read_write"), 10);
        let (w, w_meta) = kernel("levels_w", ("write", "write"), 30);
        format!(
            "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-\
             f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-\
             v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n\
             target triple = \"air64_v28-apple-macosx26.0.0\"\n\n\
             %struct.T = type {{ ptr addrspace(1) }}\n{rw}{w}\
             declare i32 @air.get_num_mip_levels_texture_2d_array(ptr addrspace(1))\n\
             !air.kernel = !{{!10, !30}}\n!air.version = !{{!2}}\n!air.language_version = !{{!3}}\n\
             !1 = !{{}}\n!2 = !{{i32 2, i32 8, i32 0}}\n!3 = !{{!\"Metal\", i32 4, i32 0, i32 0}}\n\
             {rw_meta}{w_meta}"
        )
    }

    /// The first `n` words of the Shared buffer `buffer`.
    fn words(buffer: &crate::Buffer, n: usize) -> Vec<u32> {
        let contents = buffer.contents().expect("a Shared buffer").cast::<u32>();
        // SAFETY: the buffer is alive and 256 bytes long, and its work completed.
        (0..n)
            .map(|index| unsafe { contents.as_ptr().add(index).read_volatile() })
            .collect()
    }

    #[test]
    fn every_device_counts_the_levels_of_a_read_write_heap_texture() {
        let library = match llvm_assemble_text(&module()) {
            Ok(bitcode) => Library::from_air(&bitcode).expect("the library"),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("the heap level kernels: {error:?}"),
        };
        let mut wrong = Vec::new();
        each_device("heap texture levels", |name, _, device| {
            let state = |kernel: &str| {
                let function = library.function(kernel).expect("the kernel");
                let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                    FunctionDescriptor::new(function),
                ));
                device
                    .new_compute_pipeline_state(&descriptor, |samplers| Ok(vec![0; samplers.len()]))
            };
            // A `write` member's texture need not have a sampled view to count: refused.
            match state("levels_w") {
                Err(crate::Error::Translation {
                    error: metal2vulkan::error::Error::Unsupported(_),
                    ..
                }) => println!("{name}: levels_w: refused as unsupported"),
                other => wrong.push(format!("{name}: levels_w: {:?}", other.map(|_| "compiled"))),
            }
            let pipeline =
                state("levels_rw").unwrap_or_else(|error| panic!("{name}: levels_rw: {error}"));
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut descriptor =
                TextureDescriptor::new(TextureType::Type2DArray, PixelFormat::R32Uint, 4, 4);
            descriptor.array_length = 2;
            descriptor.mipmap_level_count = LEVELS;
            descriptor.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
            let texture = (device.new_texture(&descriptor, Some(1)))
                .unwrap_or_else(|error| panic!("{name}: the texture: {error}"));
            let mut arena = Arena::new(&device);
            let (argument, out) = (arena.buffer(), arena.buffer());
            place_id(&argument, &texture);
            let queue = device.new_command_queue(1).expect("a queue");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder =
                (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            let usage = ResourceUsage::READ | ResourceUsage::WRITE;
            (encoder.use_resource(Resource::Texture(&texture), usage)).expect("a use");
            encoder.set_buffer(Some(&argument), 0, 0).expect("a buffer");
            encoder.set_buffer(Some(&out), 0, 1).expect("a buffer");
            (encoder.set_compute_pipeline_state(&pipeline)).expect("the state");
            (encoder.dispatch_threadgroups([1, 1, 1], [THREADS, 1, 1]))
                .unwrap_or_else(|error| panic!("{name}: levels_rw: {error}"));
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            finished("heap texture levels", &command_buffer);
            assert_eq!(command_buffer.error(), None, "{name}: levels_rw");
            let stored = words(&out, THREADS as usize);
            let bad = stored.iter().filter(|&&n| n != LEVELS).count();
            println!("{name}: levels_rw: {bad} wrong counts of {THREADS}, stored {stored:?}");
            if bad > 0 {
                wrong.push(format!("{name}: levels_rw: {stored:?}, want {LEVELS}"));
            }
        });
        assert!(wrong.is_empty(), "wrong: {wrong:#?}");
    }
}
