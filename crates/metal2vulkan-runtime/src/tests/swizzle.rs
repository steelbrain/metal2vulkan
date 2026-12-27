//! A texture view's swizzle in kernels, under a device cfg on every device of the cfg's kind,
//! through the owned fixture `rrp_swizzled_storage` over a 2 by 2 `RGBA8Unorm` texture of
//! shader-read and shader-write usage whose every texel is `(10, 20, 30, 40)` in bytes, and a view
//! of it made with the swizzle blue, green, red, one:
//!
//! - an `access::read` read through the view answers the texel through the swizzle,
//!   `(30, 20, 10, 255)`, as Apple defines the swizzle for reads;
//! - an `access::write` write through the view stores the value unswizzled at each texel;
//! - an `access::read_write` read through the view answers the texel through the swizzle too, in a
//!   content of the kernel lowered for it, and the same kernel over the texture itself reads its
//!   texel, before and after;
//! - a fragment function's `access::read_write` read likewise, in draws of one pass that bind the
//!   texture and the view in turn, or that sample the view first through another state.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{dispatched, each_device, ran, Arena};
    use crate::tests::storage_element::on_device::library;
    use crate::{
        ComputePipelineState, Device, Error, IndexClass, PixelFormat, Region, StorageMode, Texture,
        TextureDescriptor, TextureSwizzle, TextureSwizzleChannels, TextureType, TextureUsage,
    };

    /// The texture's every texel, in bytes.
    const TEXEL: [u8; 4] = [10, 20, 30, 40];

    /// One dispatch of `state` over a 2 by 2 grid with `texture` at slot 0 and `buffer` at slots 0
    /// and 1, committed and finished where the encoder takes it.
    fn dispatch(
        device: &Device,
        state: &ComputePipelineState,
        texture: &Texture,
        buffer: &crate::Buffer,
    ) -> Result<(), Error> {
        let mut answer = Ok(());
        dispatched("swizzled kernels", device, state, |encoder| {
            encoder.set_texture(Some(texture), 0)?;
            for index in [0, 1] {
                encoder.set_buffer(Some(buffer), 0, index)?;
            }
            answer = encoder.dispatch_threadgroups([1, 1, 1], [2, 2, 1]);
            Ok(())
        });
        answer
    }

    /// The first four floats of `buffer`, as bytes (x 255).
    fn texel_of(buffer: &crate::Buffer) -> [u8; 4] {
        let contents = buffer.contents().expect("a Shared buffer");
        // SAFETY: the dispatch that wrote the buffer finished, and its writes reach the host.
        let floats = unsafe { std::slice::from_raw_parts(contents.as_ptr().cast::<f32>(), 4) };
        std::array::from_fn(|c| (floats[c] * 255.0).round() as u8)
    }

    #[test]
    fn every_device_reads_through_a_view_s_swizzle_and_writes_past_it() {
        let library = library();
        each_device(|name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 2, 2);
            d.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
            d.storage_mode = StorageMode::Shared;
            let texture =
                (device.new_texture(&d, Some(1))).unwrap_or_else(|error| panic!("{name}: {error}"));
            let whole = Region {
                origin: [0; 3],
                size: [2, 2, 1],
            };
            let fill = |texture: &Texture| {
                (texture.replace_region(
                    whole,
                    0,
                    0,
                    crate::HostBytes::from(&TEXEL.repeat(4)[..]),
                    8,
                    16,
                ))
                .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            fill(&texture);
            use crate::tests::draw::on_device::kernel_state;
            use TextureSwizzle::{Blue, Green, One, Red};
            let swizzle = TextureSwizzleChannels {
                red: Blue,
                green: Green,
                blue: Red,
                alpha: One,
            };
            let view = (texture.new_texture_view_with_swizzle(
                PixelFormat::RGBA8Unorm,
                TextureType::Type2D,
                0..1,
                0..1,
                swizzle,
                Some(2),
            ))
            .unwrap_or_else(|error| panic!("{name}: the view: {error}"));
            let mut arena = Arena::new(&device);
            let out = arena.buffer();

            let read = kernel_state(&device, &library, "rrp_sw_read_f");
            (dispatch(&device, &read, &view, &out)).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(
                texel_of(&out),
                [30, 20, 10, 255],
                "{name}: a read through the swizzle"
            );

            let read_write = kernel_state(&device, &library, "rrp_sw_rwread_f");
            let swizzled = [30, 20, 10, 255];
            for (bound, reads, what) in [
                (&texture, TEXEL, "the texture"),
                (&view, swizzled, "the view"),
                (&texture, TEXEL, "the texture again"),
                (&view, swizzled, "the view again"),
            ] {
                (dispatch(&device, &read_write, bound, &out))
                    .unwrap_or_else(|e| panic!("{name}: {what}: {e}"));
                assert_eq!(texel_of(&out), reads, "{name}: a read_write read of {what}");
            }

            // The value buffer's first four floats are (0.2, 0.4, 0.6, 0.8).
            let value: Vec<u8> = [0.2f32, 0.4, 0.6, 0.8]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let contents = out.contents().expect("a Shared buffer");
            // SAFETY: the buffer holds 256 bytes, more than the 16 written, and no work is pending.
            unsafe { (value.as_ptr()).copy_to_nonoverlapping(contents.as_ptr(), value.len()) };
            let write = kernel_state(&device, &library, "rrp_sw_write_f");
            (dispatch(&device, &write, &view, &out)).unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut bytes = [0u8; 16];
            (texture.get_bytes(&mut bytes, 8, 16, whole, 0, 0))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(
                bytes.as_slice(),
                [51, 102, 153, 204].repeat(4).as_slice(),
                "{name}: a write through the view stores the value unswizzled"
            );
            drop((view, texture));
            println!("{name}: a swizzled view read through, read_write too, and written past");
        });
    }

    /// A fragment function that returns texel `(0, 0)` of `texture2d<float, access::read_write>`
    /// slot 0.
    const READING: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define <4 x float> @reading(ptr addrspace(1) %t) {
  %s = tail call ptr addrspace(2) @air.get_read_sampler()
  %r = tail call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) %s, <2 x i32> zeroinitializer, <2 x i32> zeroinitializer, i32 0, i32 3)
  %v = extractvalue { <4 x float>, i8 } %r, 0
  ret <4 x float> %v
}

define <4 x float> @fetching(ptr addrspace(1) %t) {
  %s = tail call ptr addrspace(2) @air.get_read_sampler()
  %r = tail call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) %s, <2 x i32> zeroinitializer, <2 x i32> zeroinitializer, i32 0, i32 1)
  %v = extractvalue { <4 x float>, i8 } %r, 0
  ret <4 x float> %v
}

declare ptr addrspace(2) @air.get_read_sampler()
declare { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)

!air.fragment = !{!0, !7}
!air.version = !{!5}
!air.language_version = !{!6}
!0 = !{ptr @reading, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!3 = !{!4}
!4 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.arg_type_name", !"texture2d<float, read_write>", !"air.arg_name", !"t"}
!5 = !{i32 2, i32 8, i32 0}
!6 = !{!"Metal", i32 4, i32 0, i32 0}
!7 = !{ptr @fetching, !1, !8}
!8 = !{!9}
!9 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"texture2d<float, read>", !"air.arg_name", !"t"}
"#;

    /// `reading` reads its texture as `access::read_write` and `fetching` as `access::read`. A
    /// draw of either answers the texel through the swizzle of the view bound, behind a draw with
    /// another texture at the slot, and behind one of the other's state, with nothing bound since;
    /// so of a texture over a buffer in an image of its own.
    #[test]
    fn every_device_reads_through_a_view_s_swizzle_in_a_fragment_function() {
        use crate::tests::copy_over::on_device::copied_at;
        use crate::tests::draw::on_device::{
            examples, pass, put, state, target, texels_of, vertices, Buffers,
        };
        use crate::tests::surface::on_device::fill;
        use crate::{ColorAttachmentDescriptor, FunctionDescriptor, PrimitiveType};
        use crate::{Library, RenderPipelineDescriptor, StageSource};
        let examples = examples();
        let library = metal2vulkan_devtools::llvm_assemble_text(READING);
        let library = Library::from_air(&library).expect("the library");
        let function = |library: &Library, name: &str| {
            StageSource::Function(FunctionDescriptor::new(
                library.function(name).expect("the function"),
            ))
        };
        let format = PixelFormat::RGBA8Unorm;
        let mut d = RenderPipelineDescriptor::new(function(&examples, "colored_vertex"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(format));
        let [reading, fetching] = ["reading", "fetching"].map(|name| {
            let mut d = d.clone();
            d.fragment = Some(function(&library, name));
            d
        });
        each_device(|name, _, device| {
            let [reading, fetching] = [&reading, &fetching].map(|d| state(name, &device, d));
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut t = TextureDescriptor::new(TextureType::Type2D, format, 2, 2);
            t.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
            t.storage_mode = StorageMode::Shared;
            let texture =
                (device.new_texture(&t, Some(1))).unwrap_or_else(|error| panic!("{name}: {error}"));
            put(&texture, 0, 0, &TEXEL.repeat(4));
            use TextureSwizzle::{Blue, Green, One, Red};
            let swizzle = TextureSwizzleChannels {
                red: Blue,
                green: Green,
                blue: Red,
                alpha: One,
            };
            let view = |texture: &Texture, index| {
                let (kind, index) = (TextureType::Type2D, Some(index));
                (texture.new_texture_view_with_swizzle(format, kind, 0..1, 0..1, swizzle, index))
                    .unwrap_or_else(|error| panic!("{name}: the view: {error}"))
            };
            let (_cpu, under, over) = copied_at(name, &device, (t.usage, false), 3);
            fill(&under, |bytes| bytes.as_chunks_mut().0.fill(TEXEL));
            let views = [view(&texture, 2), view(&over, 4)];
            let mut buffers = Buffers::new(&device);
            let (positions, colors) = vertices(&device, &mut buffers);
            let color = target(&device, format, TextureUsage::RENDER_TARGET);
            let queue = device.new_command_queue(1).expect("a queue");
            let swizzled = [30, 20, 10, 255];
            for (texture, view, of) in [
                (&texture, &views[0], ""),
                (&over, &views[1], " of a texture over a buffer"),
            ] {
                let rebound: [(&[(_, _)], _); 9] = [
                    (&[(&reading, texture)], TEXEL),
                    (&[(&reading, view)], swizzled),
                    (&[(&reading, texture), (&reading, view)], swizzled),
                    (&[(&reading, view), (&reading, texture)], TEXEL),
                    (&[(&fetching, view)], swizzled),
                    (&[(&fetching, view), (&reading, view)], swizzled),
                    (
                        &[(&fetching, view), (&fetching, view), (&reading, view)],
                        swizzled,
                    ),
                    (&[(&reading, view), (&fetching, view)], swizzled),
                    (&[(&fetching, texture), (&reading, view)], swizzled),
                ];
                for (bound, reads) in rebound {
                    let what = format!("{name}: {} draws{of}, the last of {reads:?}", bound.len());
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                        .unwrap_or_else(|error| panic!("{what}: {error}"));
                    let mut draws = || -> Result<(), Error> {
                        encoder.set_vertex_buffer(Some(&positions), 0, 0)?;
                        encoder.set_vertex_buffer(Some(&colors), 0, 1)?;
                        for &(state, texture) in bound {
                            encoder.set_render_pipeline_state(state)?;
                            encoder.set_fragment_texture(Some(texture), 0)?;
                            encoder.draw_primitives(PrimitiveType::Triangle, 3, 3, 1, 0)?;
                        }
                        Ok(())
                    };
                    draws().unwrap_or_else(|error| panic!("{what}: {error}"));
                    encoder.end_encoding();
                    ran(name, &command_buffer);
                    let side = color.descriptor().width as usize;
                    let texels = texels_of(&color, 0, 0, 4 * side * side);
                    assert_eq!(texels[..4], reads, "{what}");
                }
            }
        });
    }
}
