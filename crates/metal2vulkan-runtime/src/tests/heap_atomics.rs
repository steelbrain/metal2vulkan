//! Texture atomics on an argument buffer's `texture2d_array`, `texture2d` and `texture_buffer`
//! of `uint` and of `int`, all `read_write`, under a device cfg on every device of the cfg's kind.
//!
//! A texture holds two "layers" of 16 texels, a 4 by 4 grid each: the array's two slices, the
//! upper and lower half of a 4 by 8 plain texture, the two halves of a 32-texel texture buffer.
//! Each kernel's thread `g` of 64 takes the minimum or the maximum of texel `g % 16` of layer 1
//! and the value `g * 0x9e3779b1`, by `atomic_fetch_min_explicit` or
//! `atomic_fetch_max_explicit`, and stores the texel it held. Four threads meet at each texel, and
//! the values cross the sign bit, so an unsigned operation on the `int` texture (or a signed one
//! on the `uint` texture) leaves other texels. On every device and for each kernel:
//!
//! - every texel of layer 1 is the minimum or maximum of its start value and its four values, in
//!   the texture's signedness;
//! - every value a thread stored is the texel's start value or another thread's value, never
//!   beyond the texel's end value;
//! - layer 0 keeps its start values (the `rw` kernels, below, aside).
//!
//! Each `heap_rw_atomic_<op>_<sign><shape>` kernel does the same and also reads and writes the
//! texture: its threads 0 to 15 read texel `g` of layer 0 and write it plus one back, so layer 0
//! ends one above its start values. Its group declares the `R32` class for the atomic and the
//! formatless class for the reads and writes (`lower::texture::slot`), and the test checks the
//! pipeline's module holds both.
//!
//! `heap_mixed`'s group holds two members on two dispatches: its threads read texel `g` of layer
//! 0 and store it, and, where the flag word is set, take the minimum of texel `g` of layer 1 and
//! `g`. On an `RGBA8Uint` texture, with the flag clear, every stored texel is the texture's own and
//! the texture is unchanged; on an `R32Uint` texture, with the flag set, every stored texel is
//! `(start, 0, 0, 1)` and layer 1 holds the minima. The group's reads go through its formatless
//! class, which holds the `RGBA8Uint` member, and its atomic through the `R32ui` class.
//!
//! `heap_reread` works on one texel through both classes: its thread `g` of 32 reads texel `g` of an
//! argument buffer's texture buffer of `uint` or of `int`, adds 1 to it by
//! `atomic_fetch_add_explicit`, fences the texture, reads the texel again and stores both reads.
//! The first is the start value and the second one more: a driver that takes the two classes'
//! arrays for separate memory may hand back the first read for both. `slot_reread` does the same
//! with the texture buffer bound at texture slot 0, whose reads and atomic share the `R32` class.
//!
//! A device that does not offer the `R32` format for atomic use on a texture buffer
//! (`StorageTexelBufferAtomic`) refuses that shape's pipeline, naming the format; the test prints
//! the refusal and runs the other shapes. A device whose format of the texture buffer lacks the
//! storage texel buffer written without a format (`StorageTexelBufferWriteWithoutFormat`, as the
//! UHD Graphics 630's Windows driver answers) refuses the dispatch of a kernel that writes it,
//! `Gap::StorageElement`, its texels unchanged; and one that lacks the read without a format too
//! (`StorageTexelBufferReadWithoutFormat`) and `shaderStorageImageReadWithoutFormat` refuses the
//! pipeline of a kernel that also reads it, naming the format. Each device runs once more as one
//! whose formats all lack both. Any other refusal fails it. The test reports every wrong kernel
//! with its count of wrong texels and wrong stored values before it fails. `llvm-as` assembles the
//! kernels; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, each_device_with, finished, Arena};
    use crate::tests::labels::Label;
    use crate::tests::storage_element::on_device::place_id;
    use crate::tests::texture_buffers::on_device::{described, no_formatless_texel_buffers};
    use crate::{
        Buffer, ComputePipelineDescriptor, ComputePipelineState, Device, DispatchType,
        FunctionDescriptor, Gap, HostBytes, IndexClass, Instance, Library, MemoryClass,
        PixelFormat, Region, Resource, ResourceUsage, StageSource, StorageElementCase, Texture,
        TextureBacking, TextureDescriptor, TextureType, TextureUsage,
    };
    use metal2vulkan::device::FormatUsage;
    use metal2vulkan::error::Feature;
    use metal2vulkan_devtools::{llvm_assemble_text, AssembleError};

    /// Threads per dispatch.
    const THREADS: u32 = 64;
    /// Texels per layer: a 4 by 4 grid.
    const TEXELS: u32 = 16;
    /// The multiplier of a thread's value.
    const GOLDEN: u32 = 0x9e37_79b1;

    /// A shape of texture the kernels update, as `kernels` writes it. The texture holds two
    /// layers of 16 texels: slice 0 and 1 of an array, rows 0 to 3 and 4 to 7 of a 4 by 8 texture,
    /// texels 0 to 15 and 16 to 31 of a texture buffer.
    #[derive(Clone, Copy)]
    struct Shape {
        /// The kernel names' suffix.
        suffix: &'static str,
        /// The Metal type of the member, before `<`.
        metal: &'static str,
        /// The AIR name of the type.
        air_name: &'static str,
        /// The IR that makes the coordinates `%c` (layer 0), `%c1` (layer 1) from `%i`.
        coords: &'static str,
        /// The atomic's arguments after the texture, at layer 1, with `%v`.
        atomic: &'static str,
        /// The read's arguments after the sampler, at layer 0.
        read: &'static str,
        /// The write's arguments after the texture, at layer 0, with `%up`.
        write: &'static str,
        /// The atomic's declared types after the texture.
        types: &'static str,
        /// The texture's type, size and layers in the host's terms.
        texture_type: TextureType,
    }

    const SHAPES: [Shape; 3] = [
        Shape {
            suffix: "",
            metal: "texture2d_array",
            air_name: "texture_2d_array",
            coords: "\x20 %x = and i32 %i, 3\n\
                     \x20 %y = lshr i32 %i, 2\n\
                     \x20 %c0 = insertelement <2 x i32> undef, i32 %x, i64 0\n\
                     \x20 %c = insertelement <2 x i32> %c0, i32 %y, i64 1\n",
            atomic: "<2 x i32> %c, i32 1, <4 x i32> %v, i32 0, i32 3",
            read: "<2 x i32> %c, i32 0, <2 x i32> zeroinitializer, i32 0, i32 3",
            write: "<2 x i32> %c, i32 0, <4 x i32> %up, i32 0, i32 3",
            types: "<2 x i32>, i32, <4 x i32>, i32, i32",
            texture_type: TextureType::Type2DArray,
        },
        Shape {
            suffix: "_d2",
            metal: "texture2d",
            air_name: "texture_2d",
            coords: "\x20 %x = and i32 %i, 3\n\
                     \x20 %y = lshr i32 %i, 2\n\
                     \x20 %y1 = add i32 %y, 4\n\
                     \x20 %c0 = insertelement <2 x i32> undef, i32 %x, i64 0\n\
                     \x20 %c = insertelement <2 x i32> %c0, i32 %y, i64 1\n\
                     \x20 %c10 = insertelement <2 x i32> undef, i32 %x, i64 0\n\
                     \x20 %c1 = insertelement <2 x i32> %c10, i32 %y1, i64 1\n",
            atomic: "<2 x i32> %c1, <4 x i32> %v, i32 0, i32 3",
            read: "<2 x i32> %c, <2 x i32> zeroinitializer, i32 0, i32 3",
            write: "<2 x i32> %c, <4 x i32> %up, i32 0, i32 3",
            types: "<2 x i32>, <4 x i32>, i32, i32",
            texture_type: TextureType::Type2D,
        },
        Shape {
            suffix: "_buf",
            metal: "texture_buffer",
            air_name: "texture_buffer_1d",
            coords: "\x20 %c1 = add i32 %i, 16\n",
            atomic: "i32 %c1, <4 x i32> %v, i32 0, i32 3",
            read: "i32 %i, i32 1",
            write: "i32 %i, <4 x i32> %up, i32 2",
            types: "i32, <4 x i32>, i32, i32",
            texture_type: TextureType::TextureBuffer,
        },
    ];

    /// The kernels `heap_atomic_<op>_<sign><suffix>` (and `heap_rw_atomic_...`) for `sign` `u`
    /// (`uint`) and `s` (`int`), `op` `min` and `max`, over each shape's argument buffer at buffer
    /// 0 whose one member is the texture.
    fn kernels() -> String {
        let mut text = String::from(
            "declare ptr addrspace(2) @air.get_read_sampler()\n\
             declare { <4 x i32>, i8 } @air.read_texture_2d_array.u.v4i32(ptr addrspace(1), \
             ptr addrspace(2), <2 x i32>, i32, <2 x i32>, i32, i32)\n\
             declare { <4 x i32>, i8 } @air.read_texture_2d_array.s.v4i32(ptr addrspace(1), \
             ptr addrspace(2), <2 x i32>, i32, <2 x i32>, i32, i32)\n\
             declare void @air.write_texture_2d_array.u.v4i32(ptr addrspace(1), <2 x i32>, i32, \
             <4 x i32>, i32, i32)\n\
             declare void @air.write_texture_2d_array.s.v4i32(ptr addrspace(1), <2 x i32>, i32, \
             <4 x i32>, i32, i32)\n\
             declare { <4 x i32>, i8 } @air.read_texture_2d.u.v4i32(ptr addrspace(1), \
             ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)\n\
             declare { <4 x i32>, i8 } @air.read_texture_2d.s.v4i32(ptr addrspace(1), \
             ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)\n\
             declare void @air.write_texture_2d.u.v4i32(ptr addrspace(1), <2 x i32>, <4 x i32>, \
             i32, i32)\n\
             declare void @air.write_texture_2d.s.v4i32(ptr addrspace(1), <2 x i32>, <4 x i32>, \
             i32, i32)\n\
             declare { <4 x i32>, i8 } @air.read_texture_buffer_1d.u.v4i32(ptr addrspace(1), \
             ptr addrspace(2), i32, i32)\n\
             declare { <4 x i32>, i8 } @air.read_texture_buffer_1d.s.v4i32(ptr addrspace(1), \
             ptr addrspace(2), i32, i32)\n\
             declare void @air.write_texture_buffer_1d.u.v4i32(ptr addrspace(1), i32, <4 x i32>, \
             i32)\n\
             declare void @air.write_texture_buffer_1d.s.v4i32(ptr addrspace(1), i32, <4 x i32>, \
             i32)\n",
        );
        let header = String::from(
            "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-\
             f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-\
             v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n\
             target triple = \"air64_v28-apple-macosx26.0.0\"\n\n\
             %struct.T = type { ptr addrspace(1) }\n\n",
        );
        text = header + &text;
        let mut meta = String::new();
        let mut kernels = Vec::new();
        let mut next = 10;
        for shape in SHAPES {
            let Shape {
                suffix,
                metal,
                air_name,
                coords,
                atomic,
                read,
                write,
                types,
                ..
            } = shape;
            for (sign, ty) in [('u', "uint"), ('s', "int")] {
                for (op, rw) in [("min", false), ("max", false), ("min", true), ("max", true)] {
                    let name = match rw {
                        false => format!("heap_atomic_{op}_{sign}{suffix}"),
                        true => format!("heap_rw_atomic_{op}_{sign}{suffix}"),
                    };
                    // Threads 0 to 15 add one to their texel of layer 0, by a read and a write.
                    let read_write = match rw {
                        false => String::new(),
                        true => format!(
                            "\x20 %lo = icmp ult i32 %g, 16\n\
                             \x20 br i1 %lo, label %rw, label %done\n\
                             rw:\n\
                             \x20 %smp = call ptr addrspace(2) @air.get_read_sampler()\n\
                             \x20 %rd = call {{ <4 x i32>, i8 }} @air.read_{air_name}.{sign}.v4i32(\
                             ptr addrspace(1) %t, ptr addrspace(2) %smp, {read})\n\
                             \x20 %rv = extractvalue {{ <4 x i32>, i8 }} %rd, 0\n\
                             \x20 %up = add <4 x i32> %rv, <i32 1, i32 1, i32 1, i32 1>\n\
                             \x20 call void @air.write_{air_name}.{sign}.v4i32(\
                             ptr addrspace(1) %t, {write})\n\
                             \x20 br label %done\n\
                             done:\n"
                        ),
                    };
                    let air = format!("air.atomic_fetch_{op}_explicit_{air_name}.{sign}.v4i32");
                    let declare = match rw {
                        false => format!("declare <4 x i32> @{air}(ptr addrspace(1), {types})\n"),
                        true => String::new(),
                    };
                    text += &format!(
                        "define void @{name}(ptr addrspace(2) %r, ptr addrspace(1) %dst, i32 %g) {{\n\
                         \x20 %pt = getelementptr inbounds %struct.T, ptr addrspace(2) %r, i64 0, i32 0\n\
                         \x20 %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8\n\
                         \x20 %i = and i32 %g, 15\n\
                         {coords}\
                         \x20 %w = mul i32 %g, {GOLDEN}\n\
                         \x20 %v = insertelement <4 x i32> zeroinitializer, i32 %w, i64 0\n\
                         \x20 %o = call <4 x i32> @{air}(ptr addrspace(1) %t, {atomic})\n\
                     \x20 %old = extractelement <4 x i32> %o, i64 0\n\
                     \x20 %p = getelementptr inbounds i32, ptr addrspace(1) %dst, i32 %g\n\
                     \x20 store i32 %old, ptr addrspace(1) %p, align 4\n\
                     {read_write}\
                     \x20 ret void\n}}\n\
                     {declare}\n"
                );
                    let [k, a, s, m, e, b, g] = std::array::from_fn(|n| next + n);
                    next += 7;
                    kernels.push(format!("!{k}"));
                    meta += &format!(
                        "!{k} = !{{ptr @{name}, !1, !{a}}}\n\
                     !{a} = !{{!{s}, !{b}, !{g}}}\n\
                     !{s} = !{{i32 0, !\"air.indirect_buffer\", !\"air.buffer_size\", i32 8, \
                     !\"air.location_index\", i32 0, i32 1, !\"air.read\", \
                     !\"air.address_space\", i32 2, !\"air.struct_type_info\", !{m}, \
                     !\"air.arg_type_size\", i32 8, !\"air.arg_type_align_size\", i32 8, \
                     !\"air.arg_type_name\", !\"T\", !\"air.arg_name\", !\"r\"}}\n\
                     !{m} = !{{i32 0, i32 8, i32 0, !\"{metal}<{ty}, read_write>\", \
                     !\"t\", !\"air.indirect_argument\", !{e}}}\n\
                     !{e} = !{{i32 0, !\"air.texture\", !\"air.location_index\", i32 0, i32 1, \
                     !\"air.read_write\", !\"air.arg_type_name\", \
                     !\"{metal}<{ty}, read_write>\", !\"air.arg_name\", !\"t\"}}\n\
                     !{b} = !{{i32 1, !\"air.buffer\", !\"air.location_index\", i32 1, i32 1, \
                     !\"air.read_write\", !\"air.address_space\", i32 1, \
                     !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, \
                     !\"air.arg_type_name\", !\"{ty}\", !\"air.arg_name\", !\"dst\"}}\n\
                     !{g} = !{{i32 2, !\"air.thread_position_in_grid\", \
                     !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"g\"}}\n"
                    );
                }
            }
        }
        text += &format!(
            "!air.kernel = !{{{}}}\n!air.version = !{{!2}}\n!air.language_version = !{{!3}}\n\
             !1 = !{{}}\n!2 = !{{i32 2, i32 8, i32 0}}\n!3 = !{{!\"Metal\", i32 4, i32 0, i32 0}}\n\
             {meta}",
            kernels.join(", ")
        );
        text
    }

    /// `heap_mixed` over the `texture2d_array<uint, read_write>` argument buffer 0 holds, buffer 1
    /// (the stored texels) and buffer 2 (the flag word).
    const MIXED: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%struct.T = type { ptr addrspace(1) }
define void @heap_mixed(ptr addrspace(2) %r, ptr addrspace(1) %dst, ptr addrspace(1) %flag, i32 %g) {
  %pt = getelementptr inbounds %struct.T, ptr addrspace(2) %r, i64 0, i32 0
  %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8
  %x = and i32 %g, 3
  %y = lshr i32 %g, 2
  %c0 = insertelement <2 x i32> undef, i32 %x, i64 0
  %c = insertelement <2 x i32> %c0, i32 %y, i64 1
  %smp = call ptr addrspace(2) @air.get_read_sampler()
  %rd = call { <4 x i32>, i8 } @air.read_texture_2d_array.u.v4i32(ptr addrspace(1) %t, ptr addrspace(2) %smp, <2 x i32> %c, i32 0, <2 x i32> zeroinitializer, i32 0, i32 3)
  %rv = extractvalue { <4 x i32>, i8 } %rd, 0
  %p = getelementptr inbounds <4 x i32>, ptr addrspace(1) %dst, i32 %g
  store <4 x i32> %rv, ptr addrspace(1) %p, align 16
  %f = load i32, ptr addrspace(1) %flag, align 4
  %take = icmp ne i32 %f, 0
  br i1 %take, label %at, label %done
at:
  %v = insertelement <4 x i32> zeroinitializer, i32 %g, i64 0
  %o = call <4 x i32> @air.atomic_fetch_min_explicit_texture_2d_array.u.v4i32(ptr addrspace(1) %t, <2 x i32> %c, i32 1, <4 x i32> %v, i32 0, i32 3)
  br label %done
done:
  ret void
}
declare ptr addrspace(2) @air.get_read_sampler()
declare { <4 x i32>, i8 } @air.read_texture_2d_array.u.v4i32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, i32, <2 x i32>, i32, i32)
declare <4 x i32> @air.atomic_fetch_min_explicit_texture_2d_array.u.v4i32(ptr addrspace(1), <2 x i32>, i32, <4 x i32>, i32, i32)
!air.kernel = !{!20}
!air.version = !{!9}
!air.language_version = !{!10}
!20 = !{ptr @heap_mixed, !1, !2}
!1 = !{}
!2 = !{!3, !7, !6, !8}
!3 = !{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !4, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"T", !"air.arg_name", !"r"}
!4 = !{i32 0, i32 8, i32 0, !"texture2d_array<uint, read_write>", !"t", !"air.indirect_argument", !5}
!5 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.arg_type_name", !"texture2d_array<uint, read_write>", !"air.arg_name", !"t"}
!7 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"uint4", !"air.arg_name", !"dst"}
!6 = !{i32 2, !"air.buffer", !"air.location_index", i32 2, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"flag"}
!8 = !{i32 3, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"g"}
!9 = !{i32 2, i32 8, i32 0}
!10 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

    /// `heap_reread` over the `texture_buffer<uint, read_write>` (`sign` `u`) or
    /// `texture_buffer<int, read_write>` (`s`) argument buffer 0 holds, or `slot_reread` over the one
    /// at texture slot 0 (`slot`), and buffer 1 (the reads).
    fn reread(slot: bool, sign: char) -> String {
        let ty = match sign {
            'u' => "uint",
            _ => "int",
        };
        let (name, param, load) = match slot {
            true => ("slot_reread", "ptr addrspace(1) %t", ""),
            false => (
                "heap_reread",
                "ptr addrspace(2) %r",
                "  %pt = getelementptr inbounds %struct.T, ptr addrspace(2) %r, i64 0, i32 0\n\
                 \x20 %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8\n",
            ),
        };
        let texture = format!(
            "!\"air.texture\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", \
             !\"air.arg_type_name\", !\"texture_buffer<{ty}, read_write>\", !\"air.arg_name\", !\"t\"}}"
        );
        let argument = match slot {
            true => format!("!3 = !{{i32 0, {texture}\n"),
            false => format!(
                "!3 = !{{i32 0, !\"air.indirect_buffer\", !\"air.buffer_size\", i32 8, \
                 !\"air.location_index\", i32 0, i32 1, !\"air.read\", !\"air.address_space\", \
                 i32 2, !\"air.struct_type_info\", !4, !\"air.arg_type_size\", i32 8, \
                 !\"air.arg_type_align_size\", i32 8, !\"air.arg_type_name\", !\"T\", \
                 !\"air.arg_name\", !\"r\"}}\n\
                 !4 = !{{i32 0, i32 8, i32 0, !\"texture_buffer<{ty}, read_write>\", !\"t\", \
                 !\"air.indirect_argument\", !5}}\n\
                 !5 = !{{i32 0, {texture}\n"
            ),
        };
        format!(
            r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%struct.T = type {{ ptr addrspace(1) }}
define void @{name}({param}, ptr addrspace(1) %dst, i32 %g) {{
{load}  %smp = call ptr addrspace(2) @air.get_read_sampler()
  %ra = call {{ <4 x i32>, i8 }} @air.read_texture_buffer_1d.{sign}.v4i32(ptr addrspace(1) %t, ptr addrspace(2) %smp, i32 %g, i32 3)
  %va = extractvalue {{ <4 x i32>, i8 }} %ra, 0
  %o = call <4 x i32> @air.atomic_fetch_add_explicit_texture_buffer_1d.{sign}.v4i32(ptr addrspace(1) %t, i32 %g, <4 x i32> <i32 1, i32 1, i32 1, i32 1>, i32 0, i32 3)
  call void @air.fence_texture_buffer_1d(ptr addrspace(1) %t)
  %rb = call {{ <4 x i32>, i8 }} @air.read_texture_buffer_1d.{sign}.v4i32(ptr addrspace(1) %t, ptr addrspace(2) %smp, i32 %g, i32 3)
  %vb = extractvalue {{ <4 x i32>, i8 }} %rb, 0
  %both = shufflevector <4 x i32> %va, <4 x i32> %vb, <2 x i32> <i32 0, i32 4>
  %p = getelementptr inbounds <2 x i32>, ptr addrspace(1) %dst, i32 %g
  store <2 x i32> %both, ptr addrspace(1) %p, align 8
  ret void
}}
declare ptr addrspace(2) @air.get_read_sampler()
declare {{ <4 x i32>, i8 }} @air.read_texture_buffer_1d.{sign}.v4i32(ptr addrspace(1), ptr addrspace(2), i32, i32)
declare <4 x i32> @air.atomic_fetch_add_explicit_texture_buffer_1d.{sign}.v4i32(ptr addrspace(1), i32, <4 x i32>, i32, i32)
declare void @air.fence_texture_buffer_1d(ptr addrspace(1))
!air.kernel = !{{!20}}
!air.version = !{{!9}}
!air.language_version = !{{!10}}
!20 = !{{ptr @{name}, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !7, !8}}
{argument}!7 = !{{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"{ty}2", !"air.arg_name", !"dst"}}
!8 = !{{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"g"}}
!9 = !{{i32 2, i32 8, i32 0}}
!10 = !{{!"Metal", i32 4, i32 0, i32 0}}
"#
        )
    }

    /// The kernel `name`'s state, or the device's refusal of it.
    fn state(
        device: &Device,
        library: &Library,
        name: &str,
    ) -> Result<ComputePipelineState, crate::Error> {
        let function = library.function(name).expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        device.new_compute_pipeline_state(&descriptor, |samplers| Ok(vec![0; samplers.len()]))
    }

    /// The Vulkan format of `format`, `R32Uint` or `R32Sint`.
    fn held(format: PixelFormat) -> metal2vulkan::vk::Format {
        match format {
            PixelFormat::R32Uint => metal2vulkan::vk::Format::R32_UINT,
            _ => metal2vulkan::vk::Format::R32_SINT,
        }
    }

    /// Whether `error` is the refusal of `feature` that needs `format` for `asked`: the texture
    /// buffer atomic's (`Feature::Format`, `StorageTexelBufferAtomic`), or a storage read without
    /// a format of an argument buffer's texture buffer (`Feature::ArgumentBufferTextures`,
    /// `StorageTexelBufferReadWithoutFormat`).
    fn needs_format(
        error: &crate::Error,
        feature: metal2vulkan::error::Feature,
        (format, asked): (PixelFormat, FormatUsage),
    ) -> bool {
        use metal2vulkan::error::{Capability, Error, Needs};
        let crate::Error::Translation {
            error: Error::Unsupported(u),
            ..
        } = error
        else {
            return false;
        };
        let Needs::AnyOf(ways) = &u.needs else {
            return false;
        };
        u.feature == feature
            && ways.iter().flatten().any(|c| {
                matches!(c, Capability::Format { format: f, usage }
                    if *f == held(format) && *usage == asked)
            })
    }

    /// Whether the device, as its translator's description answers, has `format` for `usage`.
    fn has(device: &Device, format: PixelFormat, usage: FormatUsage) -> bool {
        (device.translator().profile()).supports_format(held(format), usage)
    }

    /// Whether the pipeline's module declares a formatless storage image type (of the `uint` or
    /// `int` class, `OpTypeImage` format `Unknown`) and an `R32ui` / `R32i` one: the heap group's
    /// two classes. A kernel's module is its own, so a silent fall to one class shows here.
    fn image_formats(pipeline: &ComputePipelineState) -> (bool, bool) {
        let words = pipeline
            .module_words()
            .expect("a module at the stage bound");
        let (mut formatless, mut r32) = (false, false);
        let mut at = 5;
        while at < words.len() {
            let n = (words[at] >> 16) as usize;
            assert!(n > 0, "a zero-length instruction");
            // OpTypeImage: result, sampled type, dim, depth, arrayed, ms, sampled, format.
            if words[at] & 0xffff == 25 && words[at + 7] == 2 {
                match words[at + 8] {
                    0 => formatless = true,
                    // R32f is 3, R32i 24, R32ui 33.
                    24 | 33 => r32 = true,
                    _ => {}
                }
            }
            at += n;
        }
        (formatless, r32)
    }

    /// The start value of texel `i` of layer `layer`.
    fn start(layer: u32, i: u32) -> u32 {
        (i + 100 * layer + 7).wrapping_mul(0x85eb_ca6b)
    }

    /// Thread `g`'s value.
    fn value(g: u32) -> u32 {
        g.wrapping_mul(GOLDEN)
    }

    /// `a` before `b` in the kernel's order: `min` for `max == false`, in `signed` or not.
    fn wins(a: u32, b: u32, signed: bool, max: bool) -> bool {
        let less = match signed {
            true => (a as i32) < (b as i32),
            false => a < b,
        };
        less != max && a != b
    }

    /// The first `n` words of the Shared buffer `buffer`.
    fn words(buffer: &Buffer, n: usize) -> Vec<u32> {
        let contents = buffer.contents().expect("a Shared buffer").cast::<u32>();
        // SAFETY: the buffer is alive and 256 bytes long, and its work completed.
        (0..n)
            .map(|index| unsafe { contents.as_ptr().add(index).read_volatile() })
            .collect()
    }

    /// Both layers of `texture` of `shape`, 32 words: layer 0 then layer 1.
    fn layers(name: &str, shape: &Shape, texture: &Texture) -> Vec<u32> {
        let (size, slices) = match shape.texture_type {
            TextureType::Type2DArray => ([4, 4, 1], 2),
            TextureType::Type2D => ([4, 8, 1], 1),
            _ => ([32, 1, 1], 1),
        };
        let region = Region {
            origin: [0; 3],
            size,
        };
        (0..slices)
            .flat_map(|slice| {
                let mut bytes = [0u8; 128];
                let per_row = u64::from(size[0] * 4);
                let length = (per_row * u64::from(size[1])) as usize;
                let per_image = match shape.texture_type {
                    TextureType::TextureBuffer => 0,
                    _ => per_row * u64::from(size[1]),
                };
                (texture.get_bytes(&mut bytes[..length], per_row, per_image, region, 0, slice))
                    .unwrap_or_else(|error| panic!("{name}: slice {slice}: {error}"));
                bytes[..length]
                    .chunks(4)
                    .map(|w| u32::from_le_bytes(w.try_into().expect("a word")))
                    .collect::<Vec<u32>>()
            })
            .collect()
    }

    /// The texture of `shape` and `format`, its two layers holding `start`'s values, at index
    /// `index`; a texture buffer's is over the Shared buffer `backing`.
    fn texture_of(
        (name, kernel): (&str, &str),
        (device, shape, format): (&Device, &Shape, PixelFormat),
        (backing, index): (&Buffer, u32),
    ) -> Texture {
        let usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
        let words: Vec<u32> = (0..2)
            .flat_map(|layer| (0..TEXELS).map(move |i| start(layer, i)))
            .collect();
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let texture = match shape.texture_type {
            TextureType::TextureBuffer => {
                let mut d = TextureDescriptor::new(TextureType::TextureBuffer, format, 32, 1);
                d.usage = usage;
                let made = (backing.new_texture(&d, Some(index), 0, 128))
                    .unwrap_or_else(|error| panic!("{name}: {kernel}: {error}"));
                let contents = backing.contents().expect("a Shared buffer");
                // SAFETY: the buffer is alive, 256 bytes long, and no GPU work uses it yet.
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), contents.as_ptr(), bytes.len())
                };
                return made;
            }
            TextureType::Type2D => {
                let mut d = TextureDescriptor::new(TextureType::Type2D, format, 4, 8);
                d.usage = usage;
                (device.new_texture(&d, Some(index)))
                    .unwrap_or_else(|error| panic!("{name}: {kernel}: {error}"))
            }
            _ => {
                let mut d = TextureDescriptor::new(TextureType::Type2DArray, format, 4, 4);
                d.array_length = 2;
                d.usage = usage;
                (device.new_texture(&d, Some(index)))
                    .unwrap_or_else(|error| panic!("{name}: {kernel}: {error}"))
            }
        };
        let (slices, rows) = match shape.texture_type {
            TextureType::Type2D => (1, 8),
            _ => (2, 4),
        };
        for slice in 0..slices {
            let region = Region {
                origin: [0; 3],
                size: [4, rows, 1],
            };
            let at = (slice * 64) as usize;
            (texture.replace_region(
                region,
                0,
                slice,
                HostBytes::from(&bytes[at..at + 16 * rows as usize]),
                16,
                u64::from(16 * rows),
            ))
            .unwrap_or_else(|error| panic!("{name}: {kernel}: {error}"));
        }
        texture
    }

    #[test]
    fn every_device_takes_a_heap_texture_s_atomic_min_and_max_in_its_signedness() {
        let library = match llvm_assemble_text(&kernels()) {
            Ok(bitcode) => Library::from_air(&bitcode).expect("the library"),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("the heap atomic kernels: {error:?}"),
        };
        let mut wrong = Vec::new();
        let mut case = |name: &str, _: &Instance, device: Device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 24))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut arena = Arena::new(&device);
            let (argument, out) = (arena.buffer(), arena.buffer());
            let block = (device.take_block(MemoryClass::Shared, 24 * 256)).expect("a block");
            let mut place = 0;
            let mut index = 1..25;
            for shape in SHAPES {
                for (sign, format, signed) in [
                    ('u', PixelFormat::R32Uint, false),
                    ('s', PixelFormat::R32Sint, true),
                ] {
                    for (op, max, rw) in [
                        ("min", false, false),
                        ("max", true, false),
                        ("min", false, true),
                        ("max", true, true),
                    ] {
                        let kernel = match rw {
                            false => format!("heap_atomic_{op}_{sign}{}", shape.suffix),
                            true => format!("heap_rw_atomic_{op}_{sign}{}", shape.suffix),
                        };
                        let pipeline = match state(&device, &library, &kernel) {
                            Ok(pipeline) => pipeline,
                            Err(error) => {
                                println!("{name}: {kernel}: refused: {error}");
                                let atomic = FormatUsage::StorageTexelBufferAtomic;
                                let read = FormatUsage::StorageTexelBufferReadWithoutFormat;
                                let allowed = shape.texture_type == TextureType::TextureBuffer
                                    && (needs_format(&error, Feature::Format, (format, atomic))
                                        || rw
                                            && !has(&device, format, read)
                                            && needs_format(
                                                &error,
                                                Feature::ArgumentBufferTextures,
                                                (format, read),
                                            ));
                                if !allowed {
                                    wrong.push(format!("{name}: {kernel}: refused: {error}"));
                                }
                                continue;
                            }
                        };
                        let (formatless, r32) = image_formats(&pipeline);
                        let want = (rw, true);
                        if (formatless, r32) != want {
                            wrong.push(format!(
                                "{name}: {kernel}: formatless/R32 classes {:?}, want {want:?}",
                                (formatless, r32)
                            ));
                        }
                        let backing = (device.new_buffer(block.id, place * 256, 256, Some(0)))
                            .expect("a buffer");
                        place += 1;
                        let texture = texture_of(
                            (name, &kernel),
                            (&device, &shape, format),
                            (&backing, index.next().expect("an index")),
                        );
                        place_id(&argument, &texture);
                        let queue = device.new_command_queue(1).expect("a queue");
                        let command_buffer = queue.command_buffer().expect("a command buffer");
                        let mut encoder = (command_buffer
                            .compute_command_encoder(DispatchType::Serial))
                        .expect("an encoder");
                        let usage = ResourceUsage::READ | ResourceUsage::WRITE;
                        (encoder.use_resource(Resource::Texture(&texture), usage)).expect("a use");
                        encoder.set_buffer(Some(&argument), 0, 0).expect("a buffer");
                        encoder.set_buffer(Some(&out), 0, 1).expect("a buffer");
                        (encoder.set_compute_pipeline_state(&pipeline)).expect("the state");
                        let dispatched = encoder.dispatch_threadgroups([1, 1, 1], [THREADS, 1, 1]);
                        encoder.end_encoding();
                        command_buffer.commit().expect("a commit");
                        finished("heap texture atomics", &command_buffer);
                        assert_eq!(command_buffer.error(), None, "{name}: {kernel}");
                        let both = layers(name, &shape, &texture);
                        let (layer0, layer1) = both.split_at(TEXELS as usize);
                        // A declared write of a texture buffer whose format the device does not
                        // write as a storage texel buffer without a format is refused.
                        let unwritten = shape.texture_type == TextureType::TextureBuffer
                            && !has(
                                &device,
                                format,
                                FormatUsage::StorageTexelBufferWriteWithoutFormat,
                            );
                        match dispatched {
                            Ok(()) => assert!(
                                !(unwritten && rw),
                                "{name}: {kernel}: ran without the format's write bit"
                            ),
                            Err(crate::Error::Unsupported(Gap::StorageElement {
                                slot: None,
                                pixel_format,
                                case: StorageElementCase::WriteWithoutFormat,
                                backing: TextureBacking::Buffer,
                            })) if unwritten && pixel_format == format => {
                                let begun: Vec<u32> = (0..2)
                                    .flat_map(|layer| (0..TEXELS).map(move |i| start(layer, i)))
                                    .collect();
                                assert_eq!(both, begun, "{name}: {kernel}: refused, yet written");
                                println!(
                                    "{name}: {kernel}: refused, StorageElement \
                                     (WriteWithoutFormat)"
                                );
                                continue;
                            }
                            Err(error) => panic!("{name}: {kernel}: {error}"),
                        }
                        let stored = words(&out, THREADS as usize);
                        let mut texels = 0;
                        let mut olds = 0;
                        for i in 0..TEXELS {
                            let values: Vec<u32> = (0..THREADS)
                                .filter(|g| g % TEXELS == i)
                                .map(value)
                                .collect();
                            let first = start(1, i);
                            let end =
                                values
                                    .iter()
                                    .fold(first, |a, &v| match wins(v, a, signed, max) {
                                        true => v,
                                        false => a,
                                    });
                            if layer1[i as usize] != end {
                                texels += 1;
                            }
                            if layer0[i as usize] != start(0, i).wrapping_add(u32::from(rw)) {
                                texels += 1;
                            }
                            for g in (0..THREADS).filter(|g| g % TEXELS == i) {
                                let old = stored[g as usize];
                                let possible =
                                    old == first || (old != value(g) && values.contains(&old));
                                // A value past the texel's end value was never the texel's.
                                if !possible || wins(old, end, signed, max) {
                                    olds += 1;
                                }
                            }
                        }
                        println!(
                            "{name}: {kernel}: {texels} wrong texels, {olds} wrong stored values"
                        );
                        if texels + olds > 0 {
                            wrong.push(format!("{name}: {kernel}: {texels} texels, {olds} stored"));
                        }
                    }
                }
            }
        };
        each_device(Label::HeapTextureAtomics, &mut case);
        each_device_with(
            Label::HeapTextureAtomicsWithoutFormatlessTexelBuffers,
            described(no_formatless_texel_buffers),
            &mut case,
        );
        assert!(wrong.is_empty(), "wrong: {wrong:#?}");
    }

    /// A 4 by 4 `texture2d_array` of two slices and `format`, of 4-byte texels `bytes` (slice 0
    /// then slice 1), at index `index`.
    fn array_texture(device: &Device, format: PixelFormat, bytes: &[u8], index: u32) -> Texture {
        let mut d = TextureDescriptor::new(TextureType::Type2DArray, format, 4, 4);
        d.array_length = 2;
        d.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
        let texture = device.new_texture(&d, Some(index)).expect("a texture");
        let region = Region {
            origin: [0; 3],
            size: [4, 4, 1],
        };
        for slice in 0..2 {
            let at = slice as usize * 64;
            (texture.replace_region(
                region,
                0,
                slice,
                HostBytes::from(&bytes[at..at + 64]),
                16,
                64,
            ))
            .expect("the texels");
        }
        texture
    }

    #[test]
    fn every_device_reads_each_member_of_a_heap_atomic_s_group_in_its_own_format() {
        let library = match llvm_assemble_text(MIXED) {
            Ok(bitcode) => Library::from_air(&bitcode).expect("the library"),
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(error) => panic!("the mixed kernel: {error:?}"),
        };
        // Texel `i` of slice `s` of the `RGBA8Uint` texture.
        let rgba = |s: u32, i: u32| [i, i + 16, i + 32 + 64 * s, 200 - i].map(|b| b as u8);
        let mut wrong = Vec::new();
        each_device(Label::HeapAtomicGroupMembers, |name, _, device| {
            let pipeline = state(&device, &library, "heap_mixed")
                .unwrap_or_else(|error| panic!("{name}: heap_mixed: {error}"));
            // Both classes of the group are in the module: the atomic's R32 one and the formatless
            // one the RGBA8Uint member is read through.
            assert_eq!(image_formats(&pipeline), (true, true), "{name}: heap_mixed");
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut arena = Arena::new(&device);
            for (member, format, flag) in [
                ("RGBA8Uint", PixelFormat::RGBA8Uint, 0u32),
                ("R32Uint", PixelFormat::R32Uint, 1),
            ] {
                let bytes: Vec<u8> = (0..2)
                    .flat_map(|s| (0..TEXELS).map(move |i| (s, i)))
                    .flat_map(|(s, i)| match flag {
                        0 => rgba(s, i),
                        _ => start(s, i).to_le_bytes(),
                    })
                    .collect();
                let texture = array_texture(&device, format, &bytes, 1 + flag);
                let (argument, out, flags) = (arena.buffer(), arena.buffer(), arena.buffer());
                place_id(&argument, &texture);
                let contents = flags.contents().expect("a Shared buffer");
                // SAFETY: the buffer is alive, 256 bytes long, and no GPU work uses it yet.
                unsafe { contents.cast::<u32>().as_ptr().write_volatile(flag) };
                let queue = device.new_command_queue(1).expect("a queue");
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                let usage = ResourceUsage::READ | ResourceUsage::WRITE;
                (encoder.use_resource(Resource::Texture(&texture), usage)).expect("a use");
                encoder.set_buffer(Some(&argument), 0, 0).expect("a buffer");
                encoder.set_buffer(Some(&out), 0, 1).expect("a buffer");
                encoder.set_buffer(Some(&flags), 0, 2).expect("a buffer");
                (encoder.set_compute_pipeline_state(&pipeline)).expect("the state");
                (encoder.dispatch_threadgroups([1, 1, 1], [TEXELS, 1, 1]))
                    .unwrap_or_else(|error| panic!("{name}: {member}: {error}"));
                encoder.end_encoding();
                command_buffer.commit().expect("a commit");
                finished("heap atomic group members", &command_buffer);
                assert_eq!(command_buffer.error(), None, "{name}: {member}");
                let stored = words(&out, 4 * TEXELS as usize);
                let shape = &SHAPES[0];
                let after = layers(name, shape, &texture);
                let mut reads = 0;
                let mut texels = 0;
                for i in 0..TEXELS {
                    let (want, want0, want1) = match flag {
                        0 => {
                            let t = |s| u32::from_le_bytes(rgba(s, i));
                            (rgba(0, i).map(u32::from), t(0), t(1))
                        }
                        _ => ([start(0, i), 0, 0, 1], start(0, i), start(1, i).min(i)),
                    };
                    if stored[4 * i as usize..][..4] != want {
                        reads += 1;
                    }
                    if after[i as usize] != want0 || after[(TEXELS + i) as usize] != want1 {
                        texels += 1;
                    }
                }
                println!("{name}: heap_mixed {member}: {reads} wrong reads, {texels} wrong texels");
                if reads + texels > 0 {
                    wrong.push(format!("{name}: {member}: {reads} reads, {texels} texels"));
                }
            }
        });
        assert!(wrong.is_empty(), "wrong: {wrong:#?}");
    }
    #[test]
    fn every_device_reads_a_heap_texel_again_after_its_atomic() {
        rereads(false, Label::HeapAtomicRereads);
    }

    #[test]
    fn every_device_reads_a_slot_s_texel_again_after_its_atomic() {
        rereads(true, Label::SlotAtomicRereads);
    }

    /// Runs `heap_reread`, or `slot_reread` (`slot`), over a texture buffer of each format on every
    /// device: each thread's two reads and the texels left are those Metal gives.
    fn rereads(slot: bool, label: Label) {
        let kernel = if slot { "slot_reread" } else { "heap_reread" };
        let mut libraries = Vec::new();
        for (sign, format) in [('u', PixelFormat::R32Uint), ('s', PixelFormat::R32Sint)] {
            match llvm_assemble_text(&reread(slot, sign)) {
                Ok(bitcode) => {
                    libraries.push((format, Library::from_air(&bitcode).expect("the library")));
                }
                Err(AssembleError::Missing(why)) => {
                    eprintln!("SKIPPED: {why}");
                    return;
                }
                Err(error) => panic!("{kernel}: {error:?}"),
            }
        }
        let shape = &SHAPES[2];
        let mut wrong = Vec::new();
        each_device(label, |name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, 1, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut arena = Arena::new(&device);
            for (index, (format, library)) in (1..).zip(&libraries) {
                let format = *format;
                let pipeline = match state(&device, library, kernel) {
                    Ok(pipeline) => pipeline,
                    Err(error) => {
                        println!("{name}: {kernel} {format:?}: refused: {error}");
                        let atomic = FormatUsage::StorageTexelBufferAtomic;
                        let read = FormatUsage::StorageTexelBufferReadWithoutFormat;
                        let allowed = needs_format(&error, Feature::Format, (format, atomic))
                            || !slot
                                && needs_format(
                                    &error,
                                    Feature::ArgumentBufferTextures,
                                    (format, read),
                                );
                        assert!(allowed, "{name}: {kernel} {format:?}: refused: {error}");
                        continue;
                    }
                };
                // An argument buffer's reads go through the formatless array, a slot's through the
                // atomic's own.
                assert_eq!(
                    image_formats(&pipeline),
                    (!slot, true),
                    "{name}: {kernel} {format:?}"
                );
                let (argument, out, backing) = (arena.buffer(), arena.buffer(), arena.buffer());
                let texture =
                    texture_of((name, kernel), (&device, shape, format), (&backing, index));
                let queue = device.new_command_queue(1).expect("a queue");
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                if slot {
                    encoder.set_texture(Some(&texture), 0).expect("a texture");
                } else {
                    place_id(&argument, &texture);
                    let usage = ResourceUsage::READ | ResourceUsage::WRITE;
                    (encoder.use_resource(Resource::Texture(&texture), usage)).expect("a use");
                    encoder.set_buffer(Some(&argument), 0, 0).expect("a buffer");
                }
                encoder.set_buffer(Some(&out), 0, 1).expect("a buffer");
                (encoder.set_compute_pipeline_state(&pipeline)).expect("the state");
                (encoder.dispatch_threadgroups([1, 1, 1], [2 * TEXELS, 1, 1]))
                    .unwrap_or_else(|error| panic!("{name}: {kernel} {format:?}: {error}"));
                encoder.end_encoding();
                command_buffer.commit().expect("a commit");
                finished("texel buffer rereads", &command_buffer);
                assert_eq!(command_buffer.error(), None, "{name}: {kernel} {format:?}");
                let begun: Vec<u32> = (0..2)
                    .flat_map(|layer| (0..TEXELS).map(move |i| start(layer, i)))
                    .collect();
                let added: Vec<u32> = begun.iter().map(|w| w.wrapping_add(1)).collect();
                let after = layers(name, shape, &texture);
                assert_eq!(after, added, "{name}: {kernel} {format:?}");
                let stored = words(&out, 4 * TEXELS as usize);
                let count = |lane: usize, want: &[u32]| {
                    (stored.chunks(2).zip(want))
                        .filter(|(read, want)| read[lane] != **want)
                        .count()
                };
                let (first, second) = (count(0, &begun), count(1, &added));
                println!(
                    "{name}: {kernel} {format:?}: {first} wrong first reads, {second} wrong second"
                );
                if first + second > 0 {
                    wrong.push(format!(
                        "{name}: {format:?}: {first} first, {second} second"
                    ));
                }
            }
        });
        assert!(wrong.is_empty(), "{kernel}: wrong: {wrong:#?}");
    }
}
