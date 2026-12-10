//! 1D images of OpenCL mode (`ComputePipelineDescriptor::open_cl_mode_enabled`), under a device cfg
//! on every device of the cfg's kind and under the validation layer. Apple's OpenCL binds an
//! `image1d_t` as a 2D texture of height 1 and an `image1d_array_t` as a 2D array texture of that
//! height, and a kernel of the mode reads, and writes, each as that texture at row 0, as an M3 Max
//! (macOS 27.0.1) and a Radeon Pro 5300M (macOS 26.7.1) answer: `__entry_ol` over 2D textures of
//! 4 × 1 reads `a` at its thread's `x`, the array `b` at `(x, 1)`, writes their sum to `w` and
//! `b`'s texel to `o[x]`.
//!
//! A 1D or 1D array texture bound at any of its texture slots, which Apple's OpenCL never binds,
//! is `Gap::OpenClLineTexture` at the dispatch: no reading of it is documented Metal, and the
//! Macs answer it differently (the M3 Max reads texel 0 at every coordinate, the 5300M the 1D
//! texture's texels, a UHD Graphics 630 layer 0 of an array).
//!
//! The module is LLVM text written here; `llvm-as` assembles it, and without it the test skips
//! visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, finished};
    use crate::tests::labels::Label;
    use crate::tests::opencl_mode::{
        floats, floats_buffer, kernel_list, library, state, words_buffer,
    };
    use crate::{
        ComputePipelineState, Device, DispatchType, Error, Gap, IndexClass, PixelFormat, Region,
        StorageMode, Texture, TextureDescriptor, TextureType, TextureUsage,
    };

    /// The images' width, and the threads: thread `x` takes texel `x`.
    const W: u32 = 4;

    /// The node of argument `n`, a texture at `index` of the MSL type `ty`, its access `access`
    /// (`sample` or `write`).
    fn image(n: u32, index: u32, access: &str, ty: &str, name: &str) -> String {
        format!(
            "!{{i32 {n}, !\"air.texture\", !\"air.location_index\", i32 {index}, i32 1, !\"air.{access}\", !\"air.arg_type_name\", !\"{ty}\", !\"air.arg_name\", !\"{name}\"}}"
        )
    }

    /// `__kernel void ol(__read_only image1d_t a, __read_only image1d_array_t b, __write_only
    /// image1d_t w, __global float4 *o)`: `write_imagef(w, x, read_imagef(a, x) + read_imagef(b,
    /// (int2)(x, 1)))` and `o[x] = read_imagef(b, (int2)(x, 1))` for `x = get_global_id(0)`, in the
    /// shape the OpenCL compiler writes them.
    fn lines() -> String {
        let body = "define void @__entry_ol(ptr addrspace(1) %0, ptr addrspace(1) %1, ptr addrspace(1) %2, ptr addrspace(1) %3) #0 {\n\
entry:\n\
  tail call fastcc void @ol(ptr addrspace(1) %0, ptr addrspace(1) %1, ptr addrspace(1) %2, ptr addrspace(1) %3)\n\
  ret void\n}\n\
define internal fastcc void @ol(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %w, ptr addrspace(1) %o) #1 {\n\
entry:\n\
  %g = tail call fastcc i64 @_Z13get_global_idj(i32 0)\n\
  %x = trunc i64 %g to i32\n\
  %rs = tail call ptr addrspace(2) @air.get_read_sampler()\n\
  %ra = tail call { <4 x float>, i8 } @air.read_texture_1d.v4f32(ptr addrspace(1) %a, ptr addrspace(2) %rs, i32 %x, i32 0, i32 1)\n\
  %ta = extractvalue { <4 x float>, i8 } %ra, 0\n\
  %rb = tail call { <4 x float>, i8 } @air.read_texture_1d_array.v4f32(ptr addrspace(1) %b, ptr addrspace(2) %rs, i32 %x, i32 1, i32 0, i32 1)\n\
  %tb = extractvalue { <4 x float>, i8 } %rb, 0\n\
  %t = fadd <4 x float> %ta, %tb\n\
  tail call void @air.write_texture_1d.v4f32(ptr addrspace(1) %w, i32 %x, <4 x float> %t, i32 0, i32 2)\n\
  %q = getelementptr inbounds <4 x float>, ptr addrspace(1) %o, i64 %g\n\
  store <4 x float> %tb, ptr addrspace(1) %q, align 16\n\
  ret void\n}\n\
declare ptr addrspace(2) @air.get_read_sampler() #0\n\
declare { <4 x float>, i8 } @air.read_texture_1d.v4f32(ptr addrspace(1), ptr addrspace(2), i32, i32, i32) #0\n\
declare { <4 x float>, i8 } @air.read_texture_1d_array.v4f32(ptr addrspace(1), ptr addrspace(2), i32, i32, i32, i32) #0\n\
declare void @air.write_texture_1d.v4f32(ptr addrspace(1), i32, <4 x float>, i32, i32) #0\n";
        let args = [
            image(0, 0, "sample", "texture1d<unknown, read>", "a"),
            image(1, 1, "sample", "texture1d_array<unknown, read>", "b"),
            image(2, 2, "write", "texture1d<unknown, write>", "w"),
            "!{i32 3, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 16, !\"air.arg_type_align_size\", i32 16, !\"air.arg_type_name\", !\"float4\", !\"air.arg_name\", !\"o\"}".to_owned(),
        ];
        format!("{body}{}", kernel_list("__entry_ol", &args))
    }

    /// Texel `x` of layer `layer` of the images the test fills.
    fn texel(layer: u32, x: u32) -> [f32; 4] {
        [
            100.0 * layer as f32 + x as f32 + 0.5,
            10.0 + x as f32,
            -2.0 * layer as f32,
            1.0,
        ]
    }

    /// A Shared `RGBA32Float` texture of `texture_type`, `W` wide and of height 1, of `layers`
    /// layers, at index `index`, layer `l` filled with [`texel`]`(l, x)` (zero for a written one).
    fn texture(
        name: &str,
        device: &Device,
        (texture_type, layers, write): (TextureType, u32, bool),
        index: u32,
    ) -> Texture {
        let mut d = TextureDescriptor::new(texture_type, PixelFormat::RGBA32Float, W, 1);
        d.array_length = layers;
        d.usage = match write {
            true => TextureUsage::SHADER_WRITE,
            false => TextureUsage::SHADER_READ,
        };
        d.storage_mode = StorageMode::Shared;
        let texture = (device.new_texture(&d, Some(index)))
            .unwrap_or_else(|error| panic!("{name}: {texture_type:?}: {error}"));
        for layer in 0..layers {
            let values: Vec<f32> = match write {
                true => vec![0.0; 4 * W as usize],
                false => (0..W).flat_map(|x| texel(layer, x)).collect(),
            };
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            (texture.replace_region(
                row(),
                0,
                layer,
                crate::HostBytes::from(&bytes[..]),
                u64::from(W * 16),
                u64::from(W * 16),
            ))
            .unwrap_or_else(|error| panic!("{name}: {texture_type:?}: {error}"));
        }
        texture
    }

    /// Row 0 of an image `W` wide.
    fn row() -> Region {
        Region {
            origin: [0; 3],
            size: [W, 1, 1],
        }
    }

    /// `state` dispatched on `device` over `W` threads, its hidden buffers bound as Apple's OpenCL
    /// binds them (the first's bytes at index 0: no offset, one dimension), `textures` at 0, 1 and
    /// 2 and `out` at 3: the dispatch's answer, the command buffer committed and finished without
    /// an error where it is `Ok`.
    fn dispatch(
        name: &str,
        device: &Device,
        state: &ComputePipelineState,
        textures: [&Texture; 3],
        out: &crate::Buffer,
    ) -> Result<(), Error> {
        let first: Vec<u8> = [0u32, 0, 0, 1]
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let hidden = [
            words_buffer(device, &[0; 16]),
            words_buffer(device, &[0; 64]),
        ];
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        encoder
            .set_compute_pipeline_state(state)
            .expect("the state");
        encoder
            .set_bytes(&first, 0)
            .expect("the first hidden buffer");
        for (index, b) in (1u32..).zip(&hidden) {
            (encoder.set_buffer(Some(b), 0, index)).expect("a hidden buffer");
        }
        encoder
            .set_buffer(Some(out), 0, 3)
            .expect("the kernel's buffer");
        for (index, t) in (0u32..).zip(textures) {
            (encoder.set_texture(Some(t), index))
                .unwrap_or_else(|error| panic!("{name}: texture {index}: {error}"));
        }
        let answer = encoder.dispatch_threads([W, 1, 1], [W, 1, 1]);
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        finished(name, &command_buffer);
        assert_eq!(command_buffer.error(), None, "{name}");
        answer
    }

    /// Over 2D textures of height 1 the kernel reads row 0 of each and writes row 0 of `w`; a 1D
    /// texture, or a 1D array, bound at any of its texture slots is `Gap::OpenClLineTexture`
    /// naming that slot, and nothing is written.
    #[test]
    fn every_device_reads_an_opencl_1d_image_as_its_2d_texture() {
        let Some(library) = library(&lines()) else {
            return;
        };
        each_device(Label::OpenclLines, |name, _, device| {
            let _textures = (device.grant_indices(IndexClass::Texture, 1, 6))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let state = state(&device, &library, "__entry_ol");
            let a = texture(name, &device, (TextureType::Type2D, 1, false), 1);
            let b = texture(name, &device, (TextureType::Type2DArray, 2, false), 2);
            let w = texture(name, &device, (TextureType::Type2D, 1, true), 3);
            let out = floats_buffer(&device, &[-7.0; 4 * W as usize]);
            (dispatch(name, &device, &state, [&a, &b, &w], &out))
                .unwrap_or_else(|error| panic!("{name}: the dispatch: {error}"));
            let want: Vec<f32> = (0..W).flat_map(|x| texel(1, x)).collect();
            assert_eq!(floats(&out), want, "{name}: o, b's layer 1");
            let mut bytes = vec![0u8; (W * 16) as usize];
            (w.get_bytes(
                &mut bytes,
                u64::from(W * 16),
                u64::from(W * 16),
                row(),
                0,
                0,
            ))
            .unwrap_or_else(|error| panic!("{name}: w: {error}"));
            let written: Vec<f32> = (bytes.as_chunks::<4>().0.iter())
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            let sums: Vec<f32> = (0..W)
                .flat_map(|x| {
                    let (p, q) = (texel(0, x), texel(1, x));
                    [p[0] + q[0], p[1] + q[1], p[2] + q[2], p[3] + q[3]]
                })
                .collect();
            assert_eq!(written, sums, "{name}: w, a + b");
            // A 1D texture at each slot, the others as before: the dispatch's refusal names it.
            let line = texture(name, &device, (TextureType::Type1D, 1, false), 4);
            let lines = texture(name, &device, (TextureType::Type1DArray, 2, false), 5);
            let line_w = texture(name, &device, (TextureType::Type1D, 1, true), 6);
            let out = floats_buffer(&device, &[-7.0; 4 * W as usize]);
            for (slot, bound) in [
                (0, [&line, &b, &w]),
                (1, [&a, &lines, &w]),
                (2, [&a, &b, &line_w]),
            ] {
                match dispatch(name, &device, &state, bound, &out) {
                    Err(Error::Unsupported(Gap::OpenClLineTexture { slot: s })) if s == slot => {}
                    other => panic!("{name}: a 1D texture at slot {slot}: {other:?}"),
                }
            }
            assert_eq!(
                floats(&out),
                [-7.0; 4 * W as usize],
                "{name}: a refused dispatch writes nothing"
            );
            println!(
                "{name}: OpenCL 1D images read as 2D textures; 1D textures refused at 3 slots"
            );
        });
    }
}
