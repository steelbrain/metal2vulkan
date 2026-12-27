//! `get_num_mip_levels` of an argument buffer's `read_write` or `write` texture, under a device cfg on every
//! device of the cfg's kind, in each shape whose storage group the translator counts: a 2D, a 2D
//! array and a 3D texture.
//!
//! Each texture is `R32Uint`, made with `ShaderRead` and `ShaderWrite` usage, of a level count of
//! its own: the 2D array 4 by 4 texels over 2 slices and 3 levels, the 2D one 8 by 8 texels and 4
//! levels, the 3D one 16 texels on a side and 5 levels. A kernel stores the count it answers into 4
//! words, and on every device each is the texture's count. A view of levels 1 and 2 of the 2D
//! texture answers its own 2 through the 2D kernel: the sampled view at its element is the view's
//! own, over its levels. A `write` member's kernel answers the count of a 2D array made with
//! `ShaderWrite` usage alone, of 3 levels and of 1, that of its view of levels 1 and 2, and 0 of nil.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, ran, Arena};
    use crate::tests::storage_element::on_device::place_id;
    use crate::{
        ComputePipelineDescriptor, ComputePipelineState, Device, DispatchType, FunctionDescriptor,
        IndexClass, Library, PixelFormat, Resource, ResourceUsage, StageSource, Texture,
        TextureDescriptor, TextureType, TextureUsage,
    };
    use metal2vulkan_devtools::llvm_assemble_text;

    /// Threads per dispatch.
    const THREADS: u32 = 4;

    /// A texture shape the kernels take: its MSL type and its AIR suffix.
    struct Shape {
        ty: &'static str,
        air: &'static str,
    }

    const D2_ARRAY: Shape = Shape {
        ty: "texture2d_array",
        air: "texture_2d_array",
    };
    const D2: Shape = Shape {
        ty: "texture2d",
        air: "texture_2d",
    };
    const D3: Shape = Shape {
        ty: "texture3d",
        air: "texture_3d",
    };

    /// The kernel `name` over the `<shape><uint, access>` argument buffer 0 holds (`air` the
    /// access's AIR spelling), with metadata nodes numbered from `base`: it stores the texture's
    /// level count at buffer 1's `gid`. Returns its definition and its metadata.
    fn kernel(
        name: &str,
        shape: &Shape,
        (access, air): (&str, &str),
        base: u32,
    ) -> (String, String) {
        let [k, args, a, buffer, tex, dst, gid] = std::array::from_fn(|n| base + n as u32);
        let (ty, query) = (shape.ty, shape.air);
        let define = format!(
            "define void @{name}(ptr addrspace(2) %r, ptr addrspace(1) %dst, i32 %gid) {{\n\
             \x20 %pt = getelementptr inbounds %struct.T, ptr addrspace(2) %r, i64 0, i32 0\n\
             \x20 %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8\n\
             \x20 %n = call i32 @air.get_num_mip_levels_{query}(ptr addrspace(1) %t)\n\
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
             !{buffer} = !{{i32 0, i32 8, i32 0, !\"{ty}<uint, {access}>\", !\"t\", \
             !\"air.indirect_argument\", !{tex}}}\n\
             !{tex} = !{{i32 0, !\"air.texture\", !\"air.location_index\", i32 0, i32 1, \
             !\"air.{air}\", !\"air.arg_type_name\", !\"{ty}<uint, {access}>\", \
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

    /// The library's text: `levels_rw`, `levels_rw_2d` and `levels_rw_3d` over a `read_write`
    /// member of their shape, `levels_w` over a `write` 2D array one.
    fn module() -> String {
        let rw = ("read_write", "read_write");
        let kernels = [
            kernel("levels_rw", &D2_ARRAY, rw, 10),
            kernel("levels_w", &D2_ARRAY, ("write", "write"), 30),
            kernel("levels_rw_2d", &D2, rw, 50),
            kernel("levels_rw_3d", &D3, rw, 70),
        ];
        let (defines, metas): (String, String) = kernels.into_iter().unzip();
        let declares: String = [D2_ARRAY, D2, D3]
            .iter()
            .map(|s| {
                format!(
                    "declare i32 @air.get_num_mip_levels_{}(ptr addrspace(1))\n",
                    s.air
                )
            })
            .collect();
        format!(
            "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-\
             f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-\
             v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n\
             target triple = \"air64_v28-apple-macosx26.0.0\"\n\n\
             %struct.T = type {{ ptr addrspace(1) }}\n{defines}{declares}\
             !air.kernel = !{{!10, !30, !50, !70}}\n!air.version = !{{!2}}\n\
             !air.language_version = !{{!3}}\n\
             !1 = !{{}}\n!2 = !{{i32 2, i32 8, i32 0}}\n!3 = !{{!\"Metal\", i32 4, i32 0, i32 0}}\n\
             {metas}"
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

    /// An `R32Uint` texture of `texture_type`, `[width, height, depth]`, `slices` and `levels`,
    /// made for `usage` at `index`.
    fn texture(
        device: &Device,
        texture_type: TextureType,
        [width, height, depth]: [u32; 3],
        (slices, levels): (u32, u32),
        (usage, index): (TextureUsage, u32),
    ) -> Result<Texture, crate::Error> {
        let mut d = TextureDescriptor::new(texture_type, PixelFormat::R32Uint, width, height);
        d.depth = depth;
        d.array_length = slices;
        d.mipmap_level_count = levels;
        d.usage = usage;
        device.new_texture(&d, Some(index))
    }

    /// The counts `pipeline` stores, one per thread, for `texture` placed in its argument buffer.
    /// Its bytes are zeros, nil's resource ID, for `None`.
    fn counted(
        device: &Device,
        pipeline: &ComputePipelineState,
        texture: Option<&Texture>,
    ) -> Vec<u32> {
        let mut arena = Arena::new(device);
        let (argument, out) = (arena.buffer(), arena.buffer());
        if let Some(texture) = texture {
            place_id(&argument, texture);
        }
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        let usage = ResourceUsage::READ | ResourceUsage::WRITE;
        if let Some(texture) = texture {
            (encoder.use_resource(Resource::Texture(texture), usage)).expect("a use");
        }
        encoder.set_buffer(Some(&argument), 0, 0).expect("a buffer");
        encoder.set_buffer(Some(&out), 0, 1).expect("a buffer");
        (encoder.set_compute_pipeline_state(pipeline)).expect("the state");
        (encoder.dispatch_threadgroups([1, 1, 1], [THREADS, 1, 1])).expect("the dispatch");
        encoder.end_encoding();
        ran("heap texture levels", &command_buffer);
        words(&out, THREADS as usize)
    }

    #[test]
    fn every_device_counts_the_levels_of_a_written_heap_texture() {
        let library = Library::from_air(&llvm_assemble_text(&module())).expect("the library");
        let mut wrong = Vec::new();
        each_device(|name, _, device| {
            let state = |kernel: &str| {
                let function = library.function(kernel).expect("the kernel");
                let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                    FunctionDescriptor::new(function),
                ));
                device
                    .new_compute_pipeline_state(&descriptor, |samplers| Ok(vec![0; samplers.len()]))
            };
            let pipeline = |kernel: &str| {
                state(kernel).unwrap_or_else(|error| panic!("{name}: {kernel}: {error}"))
            };
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 7))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let made = |what: &str, made: Result<Texture, crate::Error>| {
                made.unwrap_or_else(|error| panic!("{name}: {what}: {error}"))
            };
            let write = TextureUsage::SHADER_WRITE;
            let both = TextureUsage::SHADER_READ | write;
            let array = made(
                "the 2D array",
                texture(
                    &device,
                    TextureType::Type2DArray,
                    [4, 4, 1],
                    (2, 3),
                    (both, 1),
                ),
            );
            let flat = made(
                "the 2D texture",
                texture(&device, TextureType::Type2D, [8, 8, 1], (1, 4), (both, 2)),
            );
            let volume = made(
                "the 3D texture",
                texture(
                    &device,
                    TextureType::Type3D,
                    [16, 16, 16],
                    (1, 5),
                    (both, 3),
                ),
            );
            let view = made(
                "the view of levels 1 and 2",
                flat.new_texture_view(
                    PixelFormat::R32Uint,
                    TextureType::Type2D,
                    1..3,
                    0..1,
                    Some(4),
                ),
            );
            let written = |levels, index| {
                let slices = (2, levels);
                let kind = TextureType::Type2DArray;
                made(
                    "a 2D array made for writes alone",
                    texture(&device, kind, [4, 4, 1], slices, (write, index)),
                )
            };
            let (three, one) = (written(3, 5), written(1, 6));
            let below = made(
                "the view of the written array's levels 1 and 2",
                three.new_texture_view(
                    PixelFormat::R32Uint,
                    TextureType::Type2DArray,
                    1..3,
                    0..2,
                    Some(7),
                ),
            );
            for (what, kernel, texture, want) in [
                ("the 2D array", "levels_rw", Some(&array), 3),
                ("the 2D texture", "levels_rw_2d", Some(&flat), 4),
                ("the 3D texture", "levels_rw_3d", Some(&volume), 5),
                ("the view of levels 1 and 2", "levels_rw_2d", Some(&view), 2),
                (
                    "three levels made for writes alone",
                    "levels_w",
                    Some(&three),
                    3,
                ),
                ("one level made for writes alone", "levels_w", Some(&one), 1),
                ("a view of two of the three", "levels_w", Some(&below), 2),
                ("nil", "levels_w", None, 0),
            ] {
                let stored = counted(&device, &pipeline(kernel), texture);
                let bad = stored.iter().filter(|&&n| n != want).count();
                println!(
                    "{name}: {kernel}: {what}: {bad} wrong counts of {THREADS}, stored {stored:?}"
                );
                if bad > 0 {
                    wrong.push(format!("{name}: {kernel}: {what}: {stored:?}, want {want}"));
                }
            }
        });
        assert!(wrong.is_empty(), "wrong: {wrong:#?}");
    }
}
