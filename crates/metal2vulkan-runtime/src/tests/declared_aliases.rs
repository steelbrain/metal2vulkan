//! Two textures over the same bytes of a heap, both declared read and written (`use_resource`) by
//! encoders whose kernels reach one of them through a handle: under a device cfg, on every device
//! of the cfg's kind. A declaration of both says of neither that a kernel wrote it, and moves
//! neither from the undefined layout, which would let the driver drop the texels of the one the
//! program wrote (`crate::alias`).
//!
//! Texture A holds a kernel's texels, written through its handle, or a pass's clear. A second
//! dispatch under the same declarations reads A through its handle, writes a corner of it, or
//! writes no texture; in the same encoder, or in a command buffer of its own. A keeps every other
//! texel and nothing moves.
//!
//! A second test writes the two in turn through their handles, both declared: the one written last
//! holds its texels, whichever it is, though no declaration says which it was. The other's texels
//! are undefined from then on. Vulkan promises none of that: the texture turned to is due a move
//! from the undefined layout, and nothing tells the runtime of the turn, so none is made. The test
//! holds what the devices it runs on do, and that each barrier between two such dispatches names
//! every write of memory, without which a device was seen to lose texels.
//!
//! Another puts blocks the runtime unpacks into an ASTC texture between two such dispatches: the
//! barrier ahead of their copy is the first behind the turn, and names every write of memory.
//!
//! A third counts the moves of commands that name one of the two, a pass's clear and a dispatch that
//! writes it at a slot, beside declarations of both: a named write moves its texture where the
//! other was written by name since, and leaves the other to be moved by its next named write, and
//! no command that names neither moves any. A buffer over the bytes, declared written, counts as
//! another texture does, and a declaration ends with its encoder.
//!
//! A fourth declares B alone, read, behind A's clear: a kernel may read B then and writes nothing, and
//! B, whose bytes A holds, moves out of no layout for it, whether or not it ever left the one it is
//! made in. A keeps its clear.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::coded_blocks::codes;
    use crate::tests::command::on_device::{each_device, private_heap, ran, Arena};
    use crate::tests::draw::on_device::{bytes_of, first_words, kernel_state, pass_of, target};
    use crate::tests::storage_element::on_device::place_id;
    use crate::tests::unpacked_textures::on_device::{self as unpacked, made, At, Kept, Reader};
    use crate::texture::TextureObject;
    use crate::{
        Buffer, BufferLayout, ClearColor, CommandBuffer, CommandQueue, ComputeCommandEncoder,
        ComputePipelineState, Device, DispatchType, Error, HeapRange, IndexClass, Library,
        LoadAction, MemoryClass, PixelFormat, Resource, ResourceUsage, StorageMode, Texture,
        TextureDescriptor, TexturePlace, TextureType, TextureUsage,
    };
    use metal2vulkan_devtools::llvm_assemble_text;

    /// Three kernels of an argument buffer's `texture2d<float, access::read_write>`:
    /// `declared_pattern` writes texel `(x, y)` its red `x % 256`, its green `y % 256`, its blue 64
    /// and its alpha 255, each over 255; `declared_white` writes ones; `declared_red` stores the red
    /// of texel `(0, 0)` in buffer 1. `declared_none` reaches no texture, and stores 1 there;
    /// `declared_slot` writes ones into the texture at slot 0.
    const KERNELS: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

%struct.T = type { ptr addrspace(1) }
%struct.R = type { %struct.T }

define void @declared_pattern(ptr addrspace(2) %r, <2 x i32> %gid) {
entry:
  %pt = getelementptr inbounds %struct.R, ptr addrspace(2) %r, i64 0, i32 0, i32 0
  %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8
  %low = and <2 x i32> %gid, <i32 255, i32 255>
  %f = uitofp <2 x i32> %low to <2 x float>
  %u = fdiv <2 x float> %f, <float 2.550000e+02, float 2.550000e+02>
  %x = extractelement <2 x float> %u, i64 0
  %y = extractelement <2 x float> %u, i64 1
  %c0 = insertelement <4 x float> <float undef, float undef, float 0x3FD0101020000000, float 1.0>, float %x, i64 0
  %c1 = insertelement <4 x float> %c0, float %y, i64 1
  tail call void @air.write_texture_2d.v4f32(ptr addrspace(1) %t, <2 x i32> %gid, <4 x float> %c1, i32 0, i32 3)
  ret void
}

define void @declared_white(ptr addrspace(2) %r, <2 x i32> %gid) {
entry:
  %pt = getelementptr inbounds %struct.R, ptr addrspace(2) %r, i64 0, i32 0, i32 0
  %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8
  tail call void @air.write_texture_2d.v4f32(ptr addrspace(1) %t, <2 x i32> %gid, <4 x float> <float 1.0, float 1.0, float 1.0, float 1.0>, i32 0, i32 3)
  ret void
}

define void @declared_red(ptr addrspace(2) %r, ptr addrspace(1) noundef "air-buffer-no-alias" %out) {
entry:
  %pt = getelementptr inbounds %struct.R, ptr addrspace(2) %r, i64 0, i32 0, i32 0
  %t = load ptr addrspace(1), ptr addrspace(2) %pt, align 8
  %s = tail call ptr addrspace(2) @air.get_read_sampler()
  %r0 = tail call { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) %s, <2 x i32> zeroinitializer, <2 x i32> zeroinitializer, i32 0, i32 3)
  %v = extractvalue { <4 x float>, i8 } %r0, 0
  %red = extractelement <4 x float> %v, i64 0
  %rb = bitcast float %red to i32
  store i32 %rb, ptr addrspace(1) %out, align 4
  ret void
}

define void @declared_slot(ptr addrspace(1) %t, <2 x i32> %gid) {
entry:
  tail call void @air.write_texture_2d.v4f32(ptr addrspace(1) %t, <2 x i32> %gid, <4 x float> <float 1.0, float 1.0, float 1.0, float 1.0>, i32 0, i32 2)
  ret void
}

define void @declared_none(ptr addrspace(1) noundef "air-buffer-no-alias" %out) {
entry:
  store i32 1, ptr addrspace(1) %out, align 4
  ret void
}

declare void @air.write_texture_2d.v4f32(ptr addrspace(1), <2 x i32>, <4 x float>, i32, i32)
declare ptr addrspace(2) @air.get_read_sampler()
declare { <4 x float>, i8 } @air.read_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)

!air.kernel = !{!0, !1, !2, !3, !14}
!air.version = !{!20}
!air.language_version = !{!21}
!0 = !{ptr @declared_pattern, !4, !5}
!1 = !{ptr @declared_white, !4, !5}
!2 = !{ptr @declared_red, !4, !6}
!3 = !{ptr @declared_none, !4, !7}
!4 = !{}
!5 = !{!8, !9}
!6 = !{!8, !10}
!7 = !{!11}
!8 = !{i32 0, !"air.indirect_buffer", !"air.buffer_size", i32 8, !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.struct_type_info", !12, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"R", !"air.arg_name", !"r"}
!9 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"gid"}
!10 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!11 = !{i32 0, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!12 = !{i32 0, i32 8, i32 0, !"texture2d<float, read_write>", !"t", !"air.indirect_argument", !13}
!13 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.arg_type_name", !"texture2d<float, read_write>", !"air.arg_name", !"t"}
!14 = !{ptr @declared_slot, !4, !15}
!15 = !{!16, !9}
!16 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.write", !"air.arg_type_name", !"texture2d<float, write>", !"air.arg_name", !"t"}
!20 = !{i32 2, i32 8, i32 0}
!21 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

    /// The first texture index the test grants.
    const FIRST: u32 = 5200;

    /// The side of the corner `declared_white` writes.
    const CORNER: u32 = 16;

    /// How the writes in turn are encoded.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Form {
        /// By one serial encoder, with nothing behind them.
        Serial,
        /// As `Serial`, the last by an encoder of its own, which declares its texture alone.
        Alone,
        /// As `Serial`, with a corner of the texture written last behind it.
        Corner,
        /// By one concurrent encoder, with a memory barrier between each two.
        Concurrent,
        /// Each by an encoder of its own, with a copy between two other buffers between each two.
        Copy,
        /// As `Copy`, with a pass that clears another texture.
        Pass,
    }

    impl Form {
        const ALL: [Form; 6] = [
            Form::Serial,
            Form::Alone,
            Form::Corner,
            Form::Concurrent,
            Form::Copy,
            Form::Pass,
        ];

        /// The barriers beside the dispatches that declare both, of `turns` writes, but the one that
        /// ends their command buffer: one between two dispatches, a copy's own among them, and one
        /// on each side of a pass. The last of `Alone` names its texture, whose move takes its place.
        fn barriers(self, turns: usize) -> u64 {
            let between = turns as u64 - 1;
            match self {
                Form::Serial | Form::Concurrent | Form::Copy => between,
                Form::Alone => between.saturating_sub(1),
                Form::Corner => between + 1,
                Form::Pass => 2 * between,
            }
        }
    }

    /// How A came to hold its texels.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum First {
        /// The kernel's pattern, through its handle, with both declared.
        Handle,
        /// A pass's clear, which names A alone.
        Clear,
    }

    /// The dispatch behind it, with both declared.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Second {
        Reads,
        WritesACorner,
        NoTexture,
    }

    /// Where B is placed, over A's bytes.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Placed {
        /// Before A's first write, both used since.
        Ahead,
        /// Behind A's last write.
        Behind,
    }

    struct Kernels {
        pattern: ComputePipelineState,
        white: ComputePipelineState,
        red: ComputePipelineState,
        none: ComputePipelineState,
    }

    /// A row's textures and buffers.
    struct Row<'a> {
        name: &'a str,
        kernels: &'a Kernels,
        a: Texture,
        b: Texture,
        /// Each texture's resource ID.
        ids: [Buffer; 2],
        out: Buffer,
    }

    impl Row<'_> {
        fn done(&self, result: Result<(), Error>) {
            result.unwrap_or_else(|error| panic!("{}: {error}", self.name));
        }

        /// A serial encoder of `cb` that declares `textures` read and written.
        fn encoder(&self, cb: &CommandBuffer, textures: &[&Texture]) -> ComputeCommandEncoder {
            self.encoder_of(cb, textures, DispatchType::Serial)
        }

        /// The same, of dispatch type `dispatch_type`.
        fn encoder_of(
            &self,
            cb: &CommandBuffer,
            textures: &[&Texture],
            dispatch_type: DispatchType,
        ) -> ComputeCommandEncoder {
            let mut e = (cb.compute_command_encoder(dispatch_type)).expect("an encoder");
            for texture in textures {
                let usage = ResourceUsage::READ | ResourceUsage::WRITE;
                self.done(e.use_resource(Resource::Texture(texture), usage));
            }
            e
        }

        /// A dispatch of `kernel` over `side` by `side` threads, texture `of` at its handle.
        fn dispatch(
            &self,
            e: &mut ComputeCommandEncoder,
            (kernel, of): (&ComputePipelineState, usize),
            side: u32,
        ) {
            self.done(e.set_compute_pipeline_state(kernel));
            self.done(e.set_buffer(Some(&self.ids[of]), 0, 0));
            self.done(e.set_buffer(Some(&self.out), 0, 1));
            self.done(e.dispatch_threads([side, side, 1], [8, 8, 1]));
        }

        fn second(&self, e: &mut ComputeCommandEncoder, second: Second) {
            match second {
                Second::Reads => self.dispatch(e, (&self.kernels.red, 0), 1),
                Second::WritesACorner => self.dispatch(e, (&self.kernels.white, 0), CORNER),
                Second::NoTexture => self.dispatch(e, (&self.kernels.none, 0), 1),
            }
        }
    }

    /// A texture of `format`, `side` texels a side, at the start of `heap`, at index `index`.
    fn place(
        name: &str,
        device: &Device,
        heap: HeapRange,
        (format, side, usage): (PixelFormat, u32, TextureUsage),
        index: u32,
    ) -> Texture {
        let mut d = TextureDescriptor::new(TextureType::Type2D, format, side, side);
        d.usage = usage;
        d.storage_mode = StorageMode::Private;
        let fit = (device.heap_texture_size_and_align(&d))
            .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"));
        assert!(fit.size <= heap.len, "{name}: {format:?}: {fit:?}");
        (device.new_heap_texture(&d, Some(index), heap, 0))
            .unwrap_or_else(|error| panic!("{name}: {format:?}: {error}"))
    }

    /// Each texel of A, but the corner a second dispatch may write, is what the first wrote, and no
    /// image moves from the undefined layout for the declarations: A's clear moves it, as the other
    /// was written last.
    #[test]
    fn every_device_keeps_a_heap_texture_two_declarations_say_may_be_written() {
        let library = Library::from_air(&llvm_assemble_text(KERNELS)).expect("the library");
        each_device(|name, _, device| {
            let state = |function| kernel_state(&device, &library, function);
            let kernels = Kernels {
                pattern: state("declared_pattern"),
                white: state("declared_white"),
                red: state("declared_red"),
                none: state("declared_none"),
            };
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let shaders = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
            let drawn = shaders | TextureUsage::RENDER_TARGET;
            let seconds = [Second::Reads, Second::WritesACorner, Second::NoTexture];
            let mut wrong = Vec::new();
            for (usage, first) in [
                (shaders, First::Handle),
                (drawn, First::Handle),
                (drawn, First::Clear),
            ] {
                for (side, other) in [
                    (256, PixelFormat::RGBA16Float),
                    (1024, PixelFormat::RGBA8Unorm),
                ] {
                    for (apart, second) in [false, true]
                        .into_iter()
                        .flat_map(|a| seconds.map(|s| (a, s)))
                    {
                        let what = format!(
                            "{first:?}, {usage:?}, {side}, {other:?}, apart {apart}, {second:?}"
                        );
                        let (block, heap) = private_heap(name, &device);
                        let shape = (PixelFormat::RGBA8Unorm, side, usage);
                        let a = place(name, &device, heap, shape, FIRST);
                        let b = place(name, &device, heap, (other, side, usage), FIRST + 1);
                        let mut arena = Arena::new(&device);
                        let ids = [arena.buffer(), arena.buffer()];
                        place_id(&ids[0], &a);
                        place_id(&ids[1], &b);
                        let out = arena.buffer();
                        let row = Row {
                            name,
                            kernels: &kernels,
                            a,
                            b,
                            ids,
                            out,
                        };
                        // B holds texels of its own first, its declaration alone, so that both
                        // images have left the layout they are made in where A's first write is.
                        let cb = queue.command_buffer().expect("a command buffer");
                        for (texture, of) in [(&row.a, 0), (&row.b, 1)] {
                            let mut e = row.encoder(&cb, &[texture]);
                            row.dispatch(&mut e, (&kernels.white, of), side);
                            e.end_encoding();
                        }
                        ran(name, &cb);
                        let both = [&row.a, &row.b];
                        let cb = queue.command_buffer().expect("a command buffer");
                        let mut open = None;
                        if first == First::Clear {
                            let mut pass = pass_of(&row.a, LoadAction::Clear);
                            pass.color_attachments[0].clear_color =
                                ClearColor::new(0.2, 0.4, 0.6, 1.0);
                            (cb.render_command_encoder(&pass).expect("a pass")).end_encoding();
                        } else {
                            let mut e = row.encoder(&cb, &both);
                            row.dispatch(&mut e, (&kernels.pattern, 0), side);
                            open = Some(e);
                        }
                        let moves = device.counters().metrics().heap_moves;
                        let e = open.unwrap_or_else(|| row.encoder(&cb, &both));
                        let behind = match apart {
                            false => {
                                let mut e = e;
                                row.second(&mut e, second);
                                e.end_encoding();
                                ran(name, &cb);
                                None
                            }
                            true => {
                                e.end_encoding();
                                ran(name, &cb);
                                let before = device.counters().metrics().heap_moves;
                                let cb = queue.command_buffer().expect("a command buffer");
                                let mut e = row.encoder(&cb, &both);
                                row.second(&mut e, second);
                                e.end_encoding();
                                ran(name, &cb);
                                Some(device.counters().metrics().heap_moves - before)
                            }
                        };
                        let all = device.counters().metrics().heap_moves - moves;
                        let corner = match second {
                            Second::WritesACorner => CORNER,
                            Second::Reads | Second::NoTexture => 0,
                        };
                        let differ = differing(&row, (&device, &queue), (0, side), (first, corner));
                        let line = format!(
                            "{what}: {all} moves, {behind:?} of them the second dispatch's, {} of {} \
                             texels lost{}",
                            differ.0,
                            side * side,
                            differ.1,
                        );
                        println!("declared aliases: {name}: {line}");
                        // B was written last before, so A's clear moves it.
                        if all != u64::from(first == First::Clear) || differ.0 != 0 {
                            wrong.push(line);
                        }
                        drop((row, arena));
                        (device.release_block(block))
                            .unwrap_or_else(|error| panic!("{name}: {error}"));
                    }
                }
            }
            assert!(wrong.is_empty(), "{name}:\n{}", wrong.join("\n"));
        });
    }

    /// A and B, both declared, each written whole through its handle in turn, in each [`Form`]: the
    /// last holds what it was written. Each barrier beside such a dispatch names every write of
    /// memory: its own, whatever was recorded before it, and the first one after it, whatever asks
    /// for that.
    #[test]
    fn every_device_holds_the_last_written_of_two_heap_textures_declared_together() {
        let library = Library::from_air(&llvm_assemble_text(KERNELS)).expect("the library");
        each_device(|name, _, device| {
            let state = |function| kernel_state(&device, &library, function);
            let kernels = Kernels {
                pattern: state("declared_pattern"),
                white: state("declared_white"),
                red: state("declared_red"),
                none: state("declared_none"),
            };
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let shaders = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
            let other = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let mut wrong = Vec::new();
            for usage in [shaders, shaders | TextureUsage::RENDER_TARGET] {
                for (sides, placed) in [[1024, 512], [512, 1024], [1024, 1024]]
                    .into_iter()
                    .flat_map(|sides| [Placed::Ahead, Placed::Behind].map(|p| (sides, p)))
                {
                    for (turns, form) in [1, 2, 3]
                        .into_iter()
                        .flat_map(|turns| Form::ALL.map(|form| (turns, form)))
                    {
                        let what =
                            format!("{usage:?}, {sides:?}, B {placed:?}, {turns} turns, {form:?}");
                        let (block, heap) = private_heap(name, &device);
                        let shape = |of: usize| (PixelFormat::RGBA8Unorm, sides[of], usage);
                        let a = place(name, &device, heap, shape(0), FIRST);
                        let mut arena = Arena::new(&device);
                        let ids = [arena.buffer(), arena.buffer()];
                        place_id(&ids[0], &a);
                        let out = arena.buffer();
                        let words = [arena.buffer(), arena.buffer()];
                        let second = || place(name, &device, heap, shape(1), FIRST + 1);
                        let ahead = (placed == Placed::Ahead).then(second);
                        let cb = queue.command_buffer().expect("a command buffer");
                        let mut e = (cb.compute_command_encoder(DispatchType::Serial)).expect("E");
                        let usage = ResourceUsage::READ | ResourceUsage::WRITE;
                        for texture in [Some(&a), ahead.as_ref()].into_iter().flatten() {
                            (e.use_resource(Resource::Texture(texture), usage))
                                .unwrap_or_else(|error| panic!("{name}: {error}"));
                        }
                        let row = |b| Row {
                            name,
                            kernels: &kernels,
                            a: a.clone(),
                            b,
                            ids: ids.clone(),
                            out: out.clone(),
                        };
                        row(a.clone()).dispatch(&mut e, (&kernels.white, 0), sides[0]);
                        e.end_encoding();
                        ran(name, &cb);
                        let row = row(ahead.unwrap_or_else(second));
                        place_id(&row.ids[1], &row.b);
                        let cb = queue.command_buffer().expect("a command buffer");
                        let both = [&row.a, &row.b];
                        let last = turns % 2;
                        let dispatch_type = match form {
                            Form::Concurrent => DispatchType::Concurrent,
                            _ => DispatchType::Serial,
                        };
                        let before = device.counters().turns();
                        let mut open: Option<ComputeCommandEncoder> = None;
                        for turn in 1..=turns {
                            let of = turn % 2;
                            if turn == turns && form == Form::Alone {
                                if let Some(e) = open.take() {
                                    e.end_encoding();
                                }
                                let mut e = row.encoder(&cb, &both[of..=of]);
                                row.dispatch(&mut e, (&kernels.pattern, of), sides[of]);
                                e.end_encoding();
                                break;
                            }
                            let mut e = match open.take() {
                                Some(mut e) => {
                                    if form == Form::Concurrent {
                                        e.memory_barrier();
                                    }
                                    e
                                }
                                None => row.encoder_of(&cb, &both, dispatch_type),
                            };
                            row.dispatch(&mut e, (&kernels.pattern, of), sides[of]);
                            match form {
                                Form::Copy | Form::Pass => e.end_encoding(),
                                _ => open = Some(e),
                            }
                            if turn < turns && form == Form::Copy {
                                let mut e = cb.blit_command_encoder().expect("an encoder");
                                let [from, to] = &words;
                                row.done(e.copy_from_buffer_to_buffer(from, 0, to, 0, 256));
                                e.end_encoding();
                            }
                            if turn < turns && form == Form::Pass {
                                let pass = pass_of(&other, LoadAction::Clear);
                                (cb.render_command_encoder(&pass).expect("a pass")).end_encoding();
                            }
                        }
                        let corner = if form == Form::Corner { CORNER } else { 0 };
                        if let Some(mut e) = open.take() {
                            if corner != 0 {
                                row.dispatch(&mut e, (&kernels.white, last), corner);
                            }
                            e.end_encoding();
                        }
                        ran(name, &cb);
                        let widened = device.counters().turns() - before;
                        let want = form.barriers(turns);
                        if widened != want {
                            wrong.push(format!("{what}: {widened} such barriers, not {want}"));
                        }
                        let of = (last, sides[last]);
                        let differ =
                            differing(&row, (&device, &queue), of, (First::Handle, corner));
                        let line = format!(
                            "{what}: {widened} such barriers, {} of {} texels wrong{}",
                            differ.0,
                            sides[last] * sides[last],
                            differ.1
                        );
                        println!("declared aliases: {name}: in turn: {line}");
                        if differ.0 != 0 {
                            wrong.push(line);
                        }
                        drop((row, a, ids, out, words, arena));
                        (device.release_block(block))
                            .unwrap_or_else(|error| panic!("{name}: {error}"));
                    }
                }
            }
            assert!(wrong.is_empty(), "{name}:\n{}", wrong.join("\n"));
        });
    }

    /// The dispatch behind the unpacked copy of the test below, by an encoder that declares both.
    #[derive(Clone, Copy, Debug)]
    enum Behind {
        ReadsA,
        WritesB,
    }

    /// In one command buffer: A written through its handle with B over it declared too, a copy of
    /// blocks out of the heap into an ASTC texture the runtime unpacks (`crate::texture::blocks`),
    /// and a dispatch that reads A, or writes B. The first barrier ahead of the copy names every
    /// write of memory, for A's; the unpack's own three stand behind it, and the last of them has
    /// the dispatch wait, which takes none. A, or B, holds each texel, and the ASTC texture its
    /// blocks'.
    #[test]
    fn every_device_unpacks_blocks_between_two_writes_of_heap_textures_declared_together() {
        const SIDE: u32 = 512;
        const LEN: u64 = 256;
        let library = Library::from_air(&llvm_assemble_text(KERNELS)).expect("the library");
        let reads = unpacked::library();
        each_device(|name, _, device| {
            let state = |function| kernel_state(&device, &library, function);
            let kernels = Kernels {
                pattern: state("declared_pattern"),
                white: state("declared_white"),
                red: state("declared_red"),
                none: state("declared_none"),
            };
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let reader = Reader::new(name, &device, &reads);
            // 4 x 4 blocks of the smallest footprint, which no Vulkan format has: 256 bytes.
            let mut d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::ASTC4x2LDR, 16, 8);
            (d.storage_mode, d.usage) = (StorageMode::Shared, TextureUsage::SHADER_READ);
            let whole = At {
                level: 0,
                slice: 0,
                first: [0, 0],
                count: [4, 4],
            };
            // Blocks of one colour each: void extents, whose colour is the high half.
            let blocks: Vec<u8> = (0..16)
                .flat_map(|n: u64| [0xffff_ffff_ffff_fdfc, 0xffff_4000_8000_0000 | n << 12])
                .flat_map(u64::to_le_bytes)
                .collect();
            let shape = (
                PixelFormat::RGBA8Unorm,
                SIDE,
                TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE,
            );
            for behind in [Behind::ReadsA, Behind::WritesB] {
                let what = format!("{name}: {behind:?}");
                let (block, heap) = private_heap(name, &device);
                let a = place(name, &device, heap, shape, FIRST);
                let b = place(name, &device, heap, shape, FIRST + 1);
                // The heap's last bytes, which neither texture reaches.
                let packed = (device.new_heap_buffer(heap, heap.len - LEN, LEN))
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                let astc = made(&what, &device, &d, FIRST + 2);
                let mut plain = d;
                plain.pixel_format = codes(d.pixel_format);
                let reference = made(&what, &device, &plain, FIRST + 3);
                assert!(astc.in_blocks().is_some(), "{what}: not unpacked");
                let mut kept = Kept::new(&d);
                kept.write(&whole, &blocks);
                let mut arena = Arena::new(&device);
                let ids = [arena.buffer(), arena.buffer()];
                place_id(&ids[0], &a);
                place_id(&ids[1], &b);
                let out = arena.buffer();
                let from = arena.buffer();
                let contents = from.contents().expect("a Shared buffer");
                assert_eq!(blocks.len() as u64, LEN);
                // SAFETY: the buffer is alive and as long as the blocks, and no GPU work uses it.
                unsafe {
                    std::ptr::copy_nonoverlapping(blocks.as_ptr(), contents.as_ptr(), blocks.len());
                }
                let row = Row {
                    name,
                    kernels: &kernels,
                    a,
                    b,
                    ids,
                    out,
                };
                // Both images have left the layout they are made in, and the blocks lie in the heap.
                let cb = queue.command_buffer().expect("a command buffer");
                for (texture, of) in [(&row.a, 0), (&row.b, 1)] {
                    let mut e = row.encoder(&cb, &[texture]);
                    row.dispatch(&mut e, (&kernels.white, of), SIDE);
                    e.end_encoding();
                }
                let mut e = cb.blit_command_encoder().expect("an encoder");
                row.done(e.copy_from_buffer_to_buffer(&from, 0, &packed, 0, LEN));
                row.done(e.fill_buffer(&row.out, 0..4, 0xa5));
                e.end_encoding();
                ran(name, &cb);
                let counted = || {
                    let m = device.counters().metrics();
                    let turns = device.counters().turns();
                    [
                        turns,
                        m.blit_barriers,
                        m.texture_unpacks,
                        m.dispatch_hazard_barriers,
                        m.heap_moves,
                    ]
                };
                let before = counted();
                let cb = queue.command_buffer().expect("a command buffer");
                let both = [&row.a, &row.b];
                let mut e = row.encoder(&cb, &both);
                row.dispatch(&mut e, (&kernels.pattern, 0), SIDE);
                e.end_encoding();
                let mut e = cb.blit_command_encoder().expect("an encoder");
                let layout = BufferLayout {
                    offset: 0,
                    bytes_per_row: 64,
                    bytes_per_image: 0,
                };
                let (size, to) = (kept.region(&whole).size, kept.place(&whole));
                row.done(e.copy_from_buffer(&packed, layout, size, &astc, to));
                e.end_encoding();
                let mut e = row.encoder(&cb, &both);
                let last = match behind {
                    Behind::ReadsA => {
                        row.dispatch(&mut e, (&kernels.red, 0), 1);
                        0
                    }
                    Behind::WritesB => {
                        row.dispatch(&mut e, (&kernels.pattern, 1), SIDE);
                        1
                    }
                };
                e.end_encoding();
                ran(name, &cb);
                let after = counted();
                let counts: [u64; 5] = std::array::from_fn(|n| after[n] - before[n]);
                println!("declared aliases: {what}: {counts:?}");
                assert_eq!(
                    counts,
                    [1, 4, 1, 0, 0],
                    "{what}: barriers of every write, the blit's, unpacks, a dispatch's, moves"
                );
                if let Behind::ReadsA = behind {
                    assert_eq!(
                        first_words(&row.out, 1),
                        [0],
                        "{what}: the red of A's first texel"
                    );
                }
                let texels = differing(&row, (&device, &queue), (last, SIDE), (First::Handle, 0));
                assert_eq!(texels.0, 0, "{what}: texels lost{}", texels.1);
                reader.same(&what, &device, (&astc, &kept), &reference, [0, 0]);
                drop((row, packed, from, arena));
                (device.release_block(block)).unwrap_or_else(|error| panic!("{what}: {error}"));
            }
        });
    }

    /// A command of the third test.
    #[derive(Clone, Copy, Debug)]
    enum Step {
        /// A pass that clears A.
        ClearsA,
        /// A dispatch with both declared, of a kernel that reaches no texture.
        NoTexture,
        /// The same of one that reads A, or B, through its handle.
        ReadsA,
        ReadsB,
        /// The same of one that writes B at a slot.
        WritesB,
        /// `WritesB` with A alone declared.
        WritesBBesideA,
        /// B, or A, written through its handle, alone declared.
        AloneB,
        AloneA,
        /// A written through its handle, declared with a buffer over the bytes.
        WithABuffer,
    }

    /// The steps, each with the moves it makes.
    const STEPS: [(Step, u64); 14] = [
        // B was written last.
        (Step::ClearsA, 1),
        (Step::NoTexture, 0),
        (Step::ReadsB, 0),
        (Step::WritesB, 1),
        (Step::ReadsA, 0),
        (Step::ClearsA, 1),
        (Step::ClearsA, 0),
        (Step::WritesBBesideA, 1),
        (Step::ClearsA, 1),
        // Each alone in its encoder, whatever the encoder before declared.
        (Step::AloneB, 1),
        (Step::AloneA, 1),
        // B written by name, so A is overwritten where a buffer is declared with it.
        (Step::WritesB, 1),
        (Step::WithABuffer, 0),
        (Step::ClearsA, 1),
    ];

    /// The moves of [`STEPS`], in a command buffer each, and in one.
    #[test]
    fn every_device_moves_a_heap_texture_at_a_named_write_beside_two_declared() {
        let library = Library::from_air(&llvm_assemble_text(KERNELS)).expect("the library");
        each_device(|name, _, device| {
            let state = |function| kernel_state(&device, &library, function);
            let kernels = Kernels {
                pattern: state("declared_pattern"),
                white: state("declared_white"),
                red: state("declared_red"),
                none: state("declared_none"),
            };
            let slot = state("declared_slot");
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let usage = TextureUsage::SHADER_READ
                | TextureUsage::SHADER_WRITE
                | TextureUsage::RENDER_TARGET;
            const SIZE: u32 = 256;
            let (block, heap) = private_heap(name, &device);
            let shape = (PixelFormat::RGBA8Unorm, SIZE, usage);
            let a = place(name, &device, heap, shape, FIRST);
            let b = place(name, &device, heap, shape, FIRST + 1);
            let over = (device.new_heap_buffer(heap, 0, 4096))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut arena = Arena::new(&device);
            let ids = [arena.buffer(), arena.buffer()];
            place_id(&ids[0], &a);
            place_id(&ids[1], &b);
            let out = arena.buffer();
            let row = Row {
                name,
                kernels: &kernels,
                a,
                b,
                ids,
                out,
            };
            let encode = |cb: &CommandBuffer, step: Step| {
                let both = [&row.a, &row.b];
                let one = |declared: &[&Texture], dispatch: (&ComputePipelineState, usize)| {
                    let mut e = row.encoder(cb, declared);
                    row.dispatch(&mut e, dispatch, SIZE);
                    e.end_encoding();
                };
                let at_slot = |declared: &[&Texture]| {
                    let mut e = row.encoder(cb, declared);
                    row.done(e.set_texture(Some(&row.b), 0));
                    row.done(e.set_compute_pipeline_state(&slot));
                    row.done(e.dispatch_threads([SIZE, SIZE, 1], [8, 8, 1]));
                    e.end_encoding();
                };
                match step {
                    Step::ClearsA => {
                        let pass = pass_of(&row.a, LoadAction::Clear);
                        (cb.render_command_encoder(&pass).expect("a pass")).end_encoding();
                    }
                    Step::NoTexture => one(&both, (&kernels.none, 0)),
                    Step::ReadsA => one(&both, (&kernels.red, 0)),
                    Step::ReadsB => one(&both, (&kernels.red, 1)),
                    Step::WritesB => at_slot(&both),
                    Step::WritesBBesideA => at_slot(&[&row.a]),
                    Step::AloneB => one(&[&row.b], (&kernels.white, 1)),
                    Step::AloneA => one(&[&row.a], (&kernels.pattern, 0)),
                    Step::WithABuffer => {
                        let mut e = row.encoder(cb, &[&row.a]);
                        let usage = ResourceUsage::READ | ResourceUsage::WRITE;
                        row.done(e.use_resource(Resource::Buffer(&over), usage));
                        row.dispatch(&mut e, (&kernels.pattern, 0), SIZE);
                        e.end_encoding();
                    }
                }
            };
            let moves = || device.counters().metrics().heap_moves;
            let mut wrong = Vec::new();
            for together in [false, true] {
                // Both have left the layout they are made in, and B was written last.
                let cb = queue.command_buffer().expect("a command buffer");
                encode(&cb, Step::AloneA);
                encode(&cb, Step::AloneB);
                ran(name, &cb);
                let start = moves();
                if together {
                    let cb = queue.command_buffer().expect("a command buffer");
                    for (step, _) in STEPS {
                        encode(&cb, step);
                    }
                    ran(name, &cb);
                    let want: u64 = STEPS.iter().map(|(_, moves)| moves).sum();
                    let made = moves() - start;
                    println!("ROW: {name}: in one command buffer: {made} moves of {want}");
                    if made != want {
                        wrong.push(format!("in one command buffer: {made} moves, not {want}"));
                    }
                    continue;
                }
                for (at, (step, want)) in STEPS.into_iter().enumerate() {
                    let before = moves();
                    let cb = queue.command_buffer().expect("a command buffer");
                    encode(&cb, step);
                    ran(name, &cb);
                    let made = moves() - before;
                    println!("ROW: {name}: {at:02} {step:?}: {made} moves of {want}");
                    if made != want {
                        wrong.push(format!("{at} {step:?}: {made} moves, not {want}"));
                    }
                }
            }
            drop((row, over, arena));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            assert!(wrong.is_empty(), "{name}:\n{}", wrong.join("\n"));
        });
    }

    /// A holds its clear behind an encoder that declares B read, whose kernel reaches no texture.
    #[test]
    fn every_device_keeps_a_heap_texture_beside_another_declared_read() {
        let library = Library::from_air(&llvm_assemble_text(KERNELS)).expect("the library");
        each_device(|name, _, device| {
            let state = |function| kernel_state(&device, &library, function);
            let kernels = Kernels {
                pattern: state("declared_pattern"),
                white: state("declared_white"),
                red: state("declared_red"),
                none: state("declared_none"),
            };
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let usage = TextureUsage::SHADER_READ
                | TextureUsage::SHADER_WRITE
                | TextureUsage::RENDER_TARGET;
            let moves = || device.counters().metrics().heap_moves;
            let mut wrong = Vec::new();
            for side in [256, 1024] {
                for (used, apart) in [(false, false), (false, true), (true, false), (true, true)] {
                    let (block, heap) = private_heap(name, &device);
                    let shape = (PixelFormat::RGBA8Unorm, side, usage);
                    let a = place(name, &device, heap, shape, FIRST);
                    let b = place(name, &device, heap, shape, FIRST + 1);
                    let mut arena = Arena::new(&device);
                    let ids = [arena.buffer(), arena.buffer()];
                    place_id(&ids[0], &a);
                    place_id(&ids[1], &b);
                    let out = arena.buffer();
                    let row = Row {
                        name,
                        kernels: &kernels,
                        a,
                        b,
                        ids,
                        out,
                    };
                    if used {
                        let cb = queue.command_buffer().expect("a command buffer");
                        let mut e = row.encoder(&cb, &[&row.b]);
                        row.dispatch(&mut e, (&kernels.white, 1), side);
                        e.end_encoding();
                        ran(name, &cb);
                    }
                    let before = moves();
                    let mut cb = queue.command_buffer().expect("a command buffer");
                    let mut pass = pass_of(&row.a, LoadAction::Clear);
                    pass.color_attachments[0].clear_color = ClearColor::new(0.2, 0.4, 0.6, 1.0);
                    (cb.render_command_encoder(&pass).expect("a pass")).end_encoding();
                    if apart {
                        ran(name, &cb);
                        cb = queue.command_buffer().expect("a command buffer");
                    }
                    let mut e =
                        (cb.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
                    row.done(e.use_resource(Resource::Texture(&row.b), ResourceUsage::READ));
                    row.dispatch(&mut e, (&kernels.none, 1), 1);
                    e.end_encoding();
                    ran(name, &cb);
                    let made = moves() - before;
                    let differ = differing(&row, (&device, &queue), (0, side), (First::Clear, 0));
                    let line = format!(
                        "{side}, B used before {used}, apart {apart}: {made} moves, {} of {} texels \
                         lost{}",
                        differ.0,
                        side * side,
                        differ.1
                    );
                    println!("declared aliases: {name}: read: {line}");
                    // A's clear moves A where B was written last.
                    if made != u64::from(used) || differ.0 != 0 {
                        wrong.push(line);
                    }
                    drop((row, arena));
                    (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
                }
            }
            assert!(wrong.is_empty(), "{name}:\n{}", wrong.join("\n"));
        });
    }

    /// How many texels of texture `of`, `side` a side, outside the `corner` a later dispatch wrote,
    /// are not `first`'s, and the first of them, by a copy of it into a buffer.
    fn differing(
        row: &Row<'_>,
        (device, queue): (&Device, &CommandQueue),
        (of, side): (usize, u32),
        (first, corner): (First, u32),
    ) -> (u32, String) {
        let name = row.name;
        let len = u64::from(side) * u64::from(side) * 4;
        let block = (device.take_block(MemoryClass::Shared, len))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let read = (device.new_buffer(block.id, 0, len, Some(0)))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let cb = queue.command_buffer().expect("a command buffer");
        let mut e = cb.blit_command_encoder().expect("an encoder");
        let layout = BufferLayout {
            offset: 0,
            bytes_per_row: u64::from(side) * 4,
            bytes_per_image: len,
        };
        let at = TexturePlace::default();
        let texture = [&row.a, &row.b][of];
        row.done(e.copy_from_texture_to_buffer(texture, at, [side, side, 1], &read, layout));
        e.end_encoding();
        ran(name, &cb);
        let texels = bytes_of(&read);
        let mut lost = (0, String::new());
        for (at, got) in (0u32..).zip(texels.as_chunks::<4>().0) {
            let (x, y) = (at % side, at / side);
            if x < corner && y < corner {
                continue;
            }
            let want = match first {
                First::Handle => [x as u8, y as u8, 64, 255],
                First::Clear => [51, 102, 153, 255],
            };
            if *got != want {
                if lost.0 == 0 {
                    lost.1 = format!(", the first ({x}, {y}): {got:?}, not {want:?}");
                }
                lost.0 += 1;
            }
        }
        drop((read, cb));
        (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        lost
    }
}
