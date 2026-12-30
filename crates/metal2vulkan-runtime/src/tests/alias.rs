//! The placements of a heap whose bytes meet (`crate::alias`), under a device cfg, on every device
//! of the cfg's kind, read through `Metrics::heap_moves` and through the checks each segment of a
//! command buffer holds before its commit. P and Q are textures at offset 0 of one heap, P placed
//! first, so Q is stale from its making; each is written through its view (`rows_write`).
//!
//! - The same behind a draw that reads the heap memory as its index buffer, its indirect arguments
//!   or a vertex stream of its vertex descriptor.
//! - Writes of P, Q and P in one command buffer: the second and third move in place.
//! - So where an encoder declared the buffer (`useResource:`) and the texture is placed with the
//!   encoder open, whatever its commands so far found of the declarations.
//! - So where the last placements that met were released before the read; and a pair placed in a
//!   command buffer under way ends at most one segment of it.
//! - A `useHeap:` that follows an event signal: its checks lead the segment behind the signal.
//! - A `useHeap:` ahead of a cut of its pass: each piece checks the heap's textures.
//! - The instructions the release of one placement among many over the same bytes retires, by each
//!   it meets.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::buffer::BufferObject;
    use crate::tests::command::on_device::{
        each_device, each_device_in_both_forms, finished, private_heap, ran, within, Arena,
    };
    use crate::tests::compute::on_device::{add, WORDS};
    use crate::tests::draw::on_device::{
        descriptor, examples, kernel_state, library, pass, read as texels, state, target,
        SIDE as TARGET,
    };
    use crate::tests::failed_records::exported;
    use crate::tests::heap_alias::on_device::{
        floats, input, kernels, libraries, place, place_at, read, write, write_rows, Buffers,
        Kernels, Placed,
    };
    use crate::tests::skips::skipped;
    use crate::tests::texture_buffers::on_device as texels;
    use crate::texture::TextureObject;
    use crate::{
        Buffer, BufferLayout, ColorAttachmentDescriptor, CommandBuffer, CommandQueue,
        ComputeCommandEncoder, CullMode, Device, DispatchType, Error, FunctionDescriptor, Gap,
        HeapRange, HostBytes, IndexBuffer, IndexClass, IndexType, LoadAction, PassCut, PixelFormat,
        PrimitiveType, Region, RenderCommandEncoder, RenderPassDescriptor,
        RenderPipelineDescriptor, RenderPipelineState, Resource, ResourceUsage, ScissorRect,
        StageSource, StorageMode, StoreAction, Texture, TextureDescriptor, TexturePlace,
        TextureType, TextureUsage, VisibilityResultMode,
    };
    use metal2vulkan::library::{FunctionConstantValue, FunctionConstantValues, Library};
    use metal2vulkan::metal::{DataType, VertexFormat};
    use metal2vulkan::pipeline::{
        VertexAttributeDescriptor, VertexBufferLayoutDescriptor, VertexDescriptor,
    };
    use metal2vulkan_devtools::{engine_dir, fixtures_dir, llvm_assemble};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    /// The first texture index the tests grant.
    const FIRST: u32 = 4600;

    /// The bytes of a 64 by 64 `RGBA32Float` texture's texels.
    const TEXELS: u64 = 64 * 64 * 16;
    const F32: PixelFormat = PixelFormat::RGBA32Float;

    fn done(name: &str, result: Result<(), Error>) {
        result.unwrap_or_else(|error| panic!("{name}: {error}"));
    }

    fn moves(device: &Device) -> u64 {
        device.counters().metrics().heap_moves
    }

    /// [`moves`] with those `command_buffer`, still open, recorded.
    fn moves_with(command_buffer: &CommandBuffer) -> u64 {
        command_buffer.metrics_for_test().heap_moves
    }

    /// P and Q, 64 by 64 `RGBA16Float` at offset 0 of `heap`, P placed first, and the inputs
    /// `rows_write` writes into each.
    struct Pair {
        p: Placed,
        q: Placed,
        inputs: [Buffer; 2],
        _buffers: Buffers,
    }

    fn pair(name: &str, device: &Device, heap: HeapRange) -> Pair {
        let format = PixelFormat::RGBA16Float;
        let p = place(name, device, heap, (0, format, 64, 64), FIRST);
        let q = place(name, device, heap, (1, format, 64, 64), FIRST + 2);
        let mut buffers = Buffers::new(name, device, 4);
        let inputs = [&p, &q].map(|t| buffers.of(name, device, &input(t)));
        Pair {
            p,
            q,
            inputs,
            _buffers: buffers,
        }
    }

    /// Runs one command buffer of `queue` that writes `order`'s textures in turn.
    fn settle(name: &str, queue: &CommandQueue, kernels: &Kernels, order: [(&Placed, &Buffer); 2]) {
        let cb = queue.command_buffer().expect("a command buffer");
        for (t, input) in order {
            write(name, &cb, kernels, t, input);
        }
        ran(name, &cb);
    }

    /// Commit order against encode order: A writes P and B writes Q, encoded A then B, committed
    /// B then A, after a command buffer that wrote Q then P (Q's move from its making, P's in
    /// place). Q is stale and P is not as B runs; B's write of Q leaves P stale for A, so each
    /// check finds a move owed, as the queue runs them.
    #[test]
    fn every_device_resolves_heap_checks_in_the_order_the_queue_runs_them() {
        let libraries = libraries();
        each_device(|name, _, device| {
            let kernels = kernels(name, &device, &libraries);
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (block, heap) = private_heap(name, &device);
            let Pair { p, q, inputs, .. } = pair(name, &device, heap);
            let queue = device.new_command_queue(4).expect("a queue");
            let start = moves(&device);
            settle(name, &queue, &kernels, [(&q, &inputs[1]), (&p, &inputs[0])]);
            assert_eq!(
                moves(&device) - start,
                2,
                "{name}: Q from its making, P in place"
            );
            let before = moves(&device);
            let a = queue.command_buffer().expect("a command buffer");
            write(name, &a, &kernels, &p, &inputs[0]);
            let b = queue.command_buffer().expect("a command buffer");
            write(name, &b, &kernels, &q, &inputs[1]);
            assert_eq!(a.alias_checks_for_test(), [1], "{name}: A");
            assert_eq!(b.alias_checks_for_test(), [1], "{name}: B");
            assert_eq!(moves_with(&a), before, "{name}: A moves nothing in place");
            assert_eq!(moves_with(&b), before, "{name}: nor does B");
            ran(name, &b);
            ran(name, &a);
            assert_eq!(moves(&device) - before, 2, "{name}: Q's move, then P's");
            drop((p, q, inputs, queue));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            println!("heap checks: {name}: resolved in the order the queue ran them");
        });
    }

    /// Another queue's command buffer, B, runs between the halves of A, which signals an event and
    /// waits for the next value of it:
    /// - A writes P, B writes Q, A writes P again: that write moves P, as Q was written over it
    ///   since, and leaves nothing for the next command buffer's write of half of P's rows to move,
    ///   whose other half keeps its texels;
    /// - A writes Q, B writes P, A writes half of P's rows: that write moves nothing, as P was
    ///   written last, and the other half keeps B's texels.
    ///
    /// What A did before the wait says neither.
    #[test]
    fn every_device_resolves_a_heap_texture_s_move_after_an_event_wait_as_the_queue_ran() {
        let libraries = libraries();
        each_device(|name, _, device| {
            let kernels = kernels(name, &device, &libraries);
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (block, heap) = private_heap(name, &device);
            let Pair {
                p,
                q,
                inputs,
                _buffers: mut buffers,
            } = pair(name, &device, heap);
            let texels = input(&p);
            let half = |t: &[f32]| t.iter().map(|value| value * 0.5).collect::<Vec<f32>>();
            let halved = buffers.of(name, &device, &half(&texels));
            let out = buffers.of(name, &device, &vec![0.0; texels.len()]);
            let queues = [(); 2].map(|()| device.new_command_queue(4).expect("a queue"));
            settle(
                name,
                &queues[0],
                &kernels,
                [(&q, &inputs[1]), (&p, &inputs[0])],
            );
            let event = device.new_event().expect("an event");
            let mut value = 0;
            // A's first write, B's between A's halves, and the rows of P A writes after them: the
            // checks of A by segment, and the moves both record.
            let mut halves = |first: (&Placed, &Buffer), between: (&Placed, &Buffer), rows| {
                let before = moves(&device);
                let [a, b] = [0, 1].map(|at| queues[at].command_buffer().expect("a buffer"));
                write(name, &a, &kernels, first.0, first.1);
                done(name, a.encode_signal_event(&event, value + 1));
                done(name, a.encode_wait_for_event(&event, value + 2));
                write_rows(name, &a, &kernels, (&p, rows), &inputs[0]);
                done(name, b.encode_wait_for_event(&event, value + 1));
                write(name, &b, &kernels, between.0, between.1);
                done(name, b.encode_signal_event(&event, value + 2));
                value += 2;
                let checks = a.alias_checks_for_test();
                a.commit().expect("a commit");
                ran(name, &b);
                finished(name, &a);
                assert_eq!(a.error(), None, "{name}");
                (checks, moves(&device) - before)
            };
            // P's texels after a command buffer that writes its first 32 rows of `rows`' input, or
            // none, and the moves that one records.
            let after = |rows: Option<&Buffer>| {
                let before = moves(&device);
                let cb = queues[0].command_buffer().expect("a command buffer");
                if let Some(input) = rows {
                    write_rows(name, &cb, &kernels, (&p, 32), input);
                }
                read(name, &cb, &kernels, &p, &out);
                ran(name, &cb);
                (floats(&out), moves(&device) - before)
            };
            let middle = texels.len() / 2;
            let q_between = halves((&p, &halved), (&q, &inputs[1]), p.height);
            let (got, next) = after(Some(&halved));
            let kept =
                got[middle..] == texels[middle..] && got[..middle] == half(&texels)[..middle];
            println!("heap events: {name}: Q between: {q_between:?}, then {next}, kept {kept}");
            let p_between = halves((&q, &inputs[1]), (&p, &halved), 32);
            let (got, none) = after(None);
            let kept_too =
                got[..middle] == texels[..middle] && got[middle..] == half(&texels)[middle..];
            println!("heap events: {name}: P between: {p_between:?}, then {none}, kept {kept_too}");
            // Q was stale in both: its write is one move of each.
            assert_eq!(q_between, (vec![1, 1], 2), "{name}: Q between");
            assert_eq!((next, kept), (0, true), "{name}: P's next write");
            assert_eq!(p_between, (vec![1, 1], 2), "{name}: P between");
            assert_eq!((none, kept_too), (0, true), "{name}: P's texels");
            drop((p, q, inputs, halved, out, buffers, queues));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A read of Q, then a write of P, which nothing earlier in the command buffer wrote nor an
    /// alias of it: the segment ends between them, and P's check heads the second, where the
    /// move it finds owed (P stale after a command buffer that wrote P then Q) runs after the
    /// read. A command buffer with no such read holds the check in its one segment.
    #[test]
    fn every_device_ends_a_segment_before_a_heap_check_behind_an_alias_s_read() {
        let libraries = libraries();
        each_device(|name, _, device| {
            let kernels = kernels(name, &device, &libraries);
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (block, heap) = private_heap(name, &device);
            let Pair { p, q, inputs, .. } = pair(name, &device, heap);
            let mut buffers = Buffers::new(name, &device, 1);
            let out = buffers.of(name, &device, &vec![0.0; input(&q).len()]);
            let queue = device.new_command_queue(4).expect("a queue");
            settle(name, &queue, &kernels, [(&p, &inputs[0]), (&q, &inputs[1])]);
            let before = moves(&device);
            let cb = queue.command_buffer().expect("a command buffer");
            read(name, &cb, &kernels, &q, &out);
            assert!(
                !cb.has_alias_marks_for_test(),
                "{name}: Q has moved already"
            );
            write(name, &cb, &kernels, &p, &inputs[0]);
            assert_eq!(cb.alias_checks_for_test(), [0, 1], "{name}: split");
            ran(name, &cb);
            assert_eq!(
                moves(&device) - before,
                1,
                "{name}: P's move after Q's read"
            );
            let cb = queue.command_buffer().expect("a command buffer");
            write(name, &cb, &kernels, &q, &inputs[1]);
            assert_eq!(cb.alias_checks_for_test(), [1], "{name}: no read, no split");
            ran(name, &cb);
            drop((p, q, inputs, out, buffers, queue));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            println!("heap checks: {name}: a check behind an alias's read heads a segment");
        });
    }

    /// One encoder with a buffer in a block another API shares bound: a dispatch that reads P into
    /// it, then one that writes Q from it, before which the segment ends for Q's check. Both
    /// segments use the buffer, so both hand it over, though it was bound in the first alone.
    #[test]
    fn every_device_hands_shared_memory_over_on_both_sides_of_a_heap_check() {
        let libraries = libraries();
        each_device(|name, _, device| {
            let Some(handle) = exported(name, &device) else {
                return;
            };
            let kernels = kernels(name, &device, &libraries);
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (block, heap) = private_heap(name, &device);
            let Pair { p, q, inputs, .. } = pair(name, &device, heap);
            let (shared, export) = (device.new_exported_block(handle, TEXELS))
                .unwrap_or_else(|error| panic!("{name}: {handle:?}: {error}"));
            let texels = (device.new_buffer(shared.id, 0, TEXELS, None))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            settle(name, &queue, &kernels, [(&q, &inputs[1]), (&p, &inputs[0])]);
            let encode = || {
                let cb = queue.command_buffer().expect("a command buffer");
                let mut e = (cb.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
                done(name, e.set_buffer(Some(&texels), 0, 0));
                done(name, e.set_bytes(&p.width.to_ne_bytes(), 1));
                for (state, texture) in [(&kernels.read, &p.texture), (&kernels.write, &q.view)] {
                    done(name, e.set_compute_pipeline_state(state));
                    done(name, e.set_texture(Some(texture), 0));
                    done(name, e.dispatch_threads([p.width, p.height, 1], [8, 8, 1]));
                }
                e.end_encoding();
                cb
            };
            let listed = encode();
            let (checks, handed) = (
                listed.alias_checks_for_test(),
                listed.handed_over_for_test(),
            );
            println!("heap checks: {name}: {handle:?}: checks {checks:?}, handed over {handed:?}");
            // And one that runs, under the validation layer.
            ran(name, &encode());
            assert_eq!(checks, [0, 1], "{name}: a segment ended for Q's check");
            assert_eq!(
                handed,
                [1, 1],
                "{name}: the segments that hand the block over"
            );
            drop((listed, p, q, inputs, texels, export, queue));
            for block in [block, shared] {
                (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            }
        });
    }

    /// An indirect dispatch that reads its arguments in B, a heap buffer over P's bytes, then a
    /// write of P, which nothing earlier in the command buffer wrote nor an alias of it: the
    /// dispatch reads B's bytes, so the segment ends between them, and P's check heads the second,
    /// where the move it finds owed (P stale after a command buffer that wrote P then B) runs
    /// after the read. The dispatch runs the four threadgroups B asks.
    #[test]
    fn every_device_ends_a_segment_before_a_heap_check_behind_an_indirect_dispatch() {
        let libraries = libraries();
        each_device(|name, _, device| {
            let done = |result: Result<(), Error>| {
                result.unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let kernels = kernels(name, &device, &libraries);
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (block, heap) = private_heap(name, &device);
            let of = (0, PixelFormat::RGBA16Float, 64, 64);
            let p = place(name, &device, heap, of, FIRST);
            let b = (device.new_heap_buffer(heap, 0, 256))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(name, &device, 2);
            let p_in = buffers.of(name, &device, &input(&p));
            let groups = buffers.of(name, &device, &[4u32, 1, 1].map(f32::from_bits));
            let mut arena = Arena::new(&device);
            let [one, two, out] = [1u32, 2, 0].map(|value| {
                let buffer = arena.buffer();
                let contents = buffer.contents().expect("a Shared buffer");
                // SAFETY: the buffer holds `WORDS` words, and no command uses it yet.
                let words = unsafe {
                    std::slice::from_raw_parts_mut(contents.as_ptr().cast::<u32>(), WORDS)
                };
                words.fill(value);
                buffer
            });
            let sum = add(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let cb = queue.command_buffer().expect("a command buffer");
            write(name, &cb, &kernels, &p, &p_in);
            let mut blit = cb.blit_command_encoder().expect("a blit encoder");
            done(blit.copy_from_buffer_to_buffer(&groups, 0, &b, 0, 12));
            blit.end_encoding();
            ran(name, &cb);
            let before = moves(&device);
            let cb = queue.command_buffer().expect("a command buffer");
            let mut e = (cb.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            done(e.set_compute_pipeline_state(&sum));
            for (slot, buffer) in (0..).zip([&one, &two, &out]) {
                done(e.set_buffer(Some(buffer), 0, slot));
            }
            done(e.dispatch_threadgroups_with_indirect_buffer(&b, 0, [16, 1, 1]));
            e.end_encoding();
            write(name, &cb, &kernels, &p, &p_in);
            let checks = cb.alias_checks_for_test();
            ran(name, &cb);
            let moved = moves(&device) - before;
            let sums = floats(&out).iter().filter(|v| v.to_bits() == 3).count();
            println!(
                "heap checks: {name}: behind an indirect dispatch's arguments: checks {checks:?}, \
                 {moved} moves, {sums} sums"
            );
            assert_eq!(sums, WORDS, "{name}: the threadgroups B asks ran");
            assert_eq!(checks, [0, 1], "{name}: split");
            assert_eq!(moved, 1, "{name}: P's move after B's read");
            drop((p, b, p_in, groups, buffers, one, two, out, arena, queue));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A heap buffer read before a texture is placed over its bytes, in one command buffer: no
    /// link joined it as it was read, and the segment ends all the same before the texture's
    /// check, whose move from undefined then runs after the read.
    #[test]
    fn every_device_ends_a_segment_before_a_heap_check_behind_a_read_made_before_the_placement() {
        let libraries = libraries();
        each_device(|name, _, device| {
            let kernels = kernels(name, &device, &libraries);
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (block, heap) = private_heap(name, &device);
            let b = (device.new_heap_buffer(heap, 0, TEXELS))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(name, &device, 2);
            let held: Vec<f32> = (0..TEXELS as u32 / 4).map(|i| i as f32).collect();
            let b_in = buffers.of(name, &device, &held);
            let out = buffers.of(name, &device, &vec![0.0; held.len()]);
            let queue = device.new_command_queue(4).expect("a queue");
            let copy = |cb: &CommandBuffer, from: &Buffer, to: &Buffer| {
                let mut blit = cb.blit_command_encoder().expect("a blit encoder");
                done(
                    name,
                    blit.copy_from_buffer_to_buffer(from, 0, to, 0, TEXELS),
                );
                blit.end_encoding();
            };
            // The device's first meeting comes behind the first read, and another behind the
            // second.
            for turn in 0..2 {
                let cb = queue.command_buffer().expect("a command buffer");
                copy(&cb, &b_in, &b);
                ran(name, &cb);
                let before = moves(&device);
                let cb = queue.command_buffer().expect("a command buffer");
                copy(&cb, &b, &out);
                let t = place(name, &device, heap, (0, F32, 64, 64), FIRST);
                write(name, &cb, &kernels, &t, &b_in);
                assert_eq!(cb.alias_checks_for_test(), [0, 1], "{name}: turn {turn}");
                ran(name, &cb);
                assert_eq!(moves(&device) - before, 1, "{name}: turn {turn}: T's move");
                assert_eq!(floats(&out), held, "{name}: turn {turn}: B before T");
            }
            println!("heap checks: {name}: a read before the placement ends its segment");
            drop((b, b_in, out, buffers, queue));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A render pass right after an event signal, then a texture placed over its attachment's
    /// bytes, in one command buffer: the signal ends a segment, the pass goes in the next, and
    /// that one ends before the texture's check, whose move from undefined then runs after the
    /// pass. Two placements that meet elsewhere keep the device's commands looking all the while,
    /// so what tells the pass's use is the number the attachment kept.
    #[test]
    fn every_device_ends_a_segment_before_a_heap_check_behind_a_pass_after_a_signal() {
        let libraries = libraries();
        each_device(|name, _, device| {
            let kernels = kernels(name, &device, &libraries);
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 7))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (block, heap_a) = private_heap(name, &device);
            let (apart, elsewhere) = private_heap(name, &device);
            let held_pair = [FIRST + 2, FIRST + 4]
                .map(|id| place(name, &device, elsewhere, (0, F32, 64, 64), id));
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA16Float, 64, 64);
            d.usage = TextureUsage::RENDER_TARGET;
            d.storage_mode = StorageMode::Private;
            let a = (device.new_heap_texture(&d, Some(FIRST + 6), heap_a, 0))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(name, &device, 2);
            let queue = device.new_command_queue(4).expect("a queue");
            let event = device.new_event().expect("an event");
            let before = moves(&device);
            let cb = queue.command_buffer().expect("a command buffer");
            done(name, cb.encode_signal_event(&event, 1));
            let encoder = cb.render_command_encoder(&pass(&a, None));
            (encoder.unwrap_or_else(|error| panic!("{name}: {error}"))).end_encoding();
            let b = place(name, &device, heap_a, (1, F32, 64, 64), FIRST);
            let b_in = buffers.of(name, &device, &input(&b));
            let out = buffers.of(name, &device, &vec![0.0; input(&b).len()]);
            write(name, &cb, &kernels, &b, &b_in);
            read(name, &cb, &kernels, &b, &out);
            let checks = cb.alias_checks_for_test();
            ran(name, &cb);
            println!("heap checks: {name}: behind a pass after a signal: checks {checks:?}");
            assert_eq!(
                checks,
                [0, 0, 1],
                "{name}: the signal's, the pass's and B's segments"
            );
            assert_eq!(moves(&device) - before, 1, "{name}: B's move");
            assert_eq!(floats(&out), input(&b), "{name}: B's texels");
            drop((a, b, b_in, out, held_pair, buffers, queue));
            for block in [block, apart] {
                (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            }
        });
    }

    /// A `useHeap:` right after an event signal, of a heap whose texture lies over another's bytes
    /// and is not yet moved: its check leads the segment behind the signal, as the dispatch that
    /// may then reach the texture goes there.
    #[test]
    fn every_device_checks_a_heap_declared_after_a_signal_behind_the_signal() {
        let libraries = libraries();
        each_device(|name, _, device| {
            let kernels = kernels(name, &device, &libraries);
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (block, heap) = private_heap(name, &device);
            let Pair { p, q, inputs, .. } = pair(name, &device, heap);
            let queue = device.new_command_queue(4).expect("a queue");
            let event = device.new_event().expect("an event");
            let cb = queue.command_buffer().expect("a command buffer");
            done(name, cb.encode_signal_event(&event, 1));
            let mut e = (cb.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            done(name, e.use_heap(block.id));
            e.end_encoding();
            let checks = cb.alias_checks_for_test();
            println!("heap checks: {name}: a declaration after a signal: checks {checks:?}");
            assert_eq!(
                checks.len(),
                2,
                "{name}: {checks:?}: the signal ends a segment"
            );
            assert_eq!(checks[0], 0, "{name}: {checks:?}: none ahead of the signal");
            assert!(checks[1] > 0, "{name}: {checks:?}: the declaration's");
            write(name, &cb, &kernels, &p, &inputs[0]);
            ran(name, &cb);
            drop((p, q, inputs, queue));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A `useHeap:` ahead of a cut (`RenderCommandEncoder::continue_in`), of the same heap: the
    /// second piece checks its textures too, whose draws may reach them, for the first may go
    /// without a commit.
    #[test]
    fn every_device_checks_a_heap_declared_before_a_cut_in_both_pieces() {
        let libraries = libraries();
        each_device(|name, _, device| {
            let kernels = kernels(name, &device, &libraries);
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (block, heap) = private_heap(name, &device);
            let Pair { p, q, inputs, .. } = pair(name, &device, heap);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let [first, next] = [0, 1].map(|_| queue.command_buffer().expect("a command buffer"));
            let mut e = (first.render_command_encoder(&pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            done(name, e.use_heap(block.id));
            let cut = e.continue_in(&next);
            assert!(matches!(cut, Ok(PassCut::Cut)), "{name}: {cut:?}");
            e.end_encoding();
            let checks = [&first, &next].map(|piece| piece.alias_checks_for_test());
            println!("heap checks: {name}: a declaration before a cut: checks {checks:?}");
            assert!(checks[0].iter().sum::<usize>() > 0, "{name}: {checks:?}");
            assert_eq!(checks[1], checks[0], "{name}: the second piece's");
            drop(first);
            write(name, &next, &kernels, &p, &inputs[0]);
            ran(name, &next);
            drop((p, q, inputs, queue));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// The device's commands look at the heap placements they use while two meet, and no longer
    /// once the last such pair is released. In a command buffer that a pair's look began in, and
    /// that uses a buffer after that look ended, a texture placed over the buffer's bytes begins
    /// another: the segment ends before the texture's check, as no command kept the buffer's use.
    /// So for a texture written between two looks and a buffer placed over it: the buffer's write
    /// asks for the barrier that reaches every write of memory, as no command kept the texture's.
    /// Then what a program pays that places a pair for each command buffer and releases it: one
    /// more segment where a command is behind the placement, and none where none is.
    #[test]
    fn every_device_ends_a_segment_before_a_heap_check_behind_a_read_between_two_looks() {
        let libraries = libraries();
        each_device(|name, _, device| {
            let kernels = kernels(name, &device, &libraries);
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 6))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (block, heap_a) = private_heap(name, &device);
            let (apart, elsewhere) = private_heap(name, &device);
            let looks = || device.core().heap_ids.any_linked();
            let b = (device.new_heap_buffer(heap_a, 0, TEXELS))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(name, &device, 2);
            let held: Vec<f32> = (0..TEXELS as u32 / 4).map(|i| i as f32).collect();
            let b_in = buffers.of(name, &device, &held);
            let out = buffers.of(name, &device, &vec![0.0; held.len()]);
            let queue = device.new_command_queue(4).expect("a queue");
            let copy = |cb: &CommandBuffer, from: &Buffer, to: &Buffer| {
                let mut blit = cb.blit_command_encoder().expect("a blit encoder");
                done(
                    name,
                    blit.copy_from_buffer_to_buffer(from, 0, to, 0, TEXELS),
                );
                blit.end_encoding();
            };
            let pair = |first| {
                [first, first + 1].map(|id| place(name, &device, elsewhere, (0, F32, 64, 64), id))
            };
            // A retired command buffer lets go of its resources just after its wait returns.
            let settled = || {
                let deadline = Instant::now() + Duration::from_secs(10);
                while looks() {
                    assert!(
                        Instant::now() < deadline,
                        "{name}: a look that nothing holds"
                    );
                    std::thread::yield_now();
                }
            };
            for turn in 0..2 {
                settled();
                let held_pair = pair(FIRST + 2);
                assert!(looks(), "{name}: turn {turn}: a pair's look");
                let cb = queue.command_buffer().expect("a command buffer");
                copy(&cb, &b_in, &b);
                ran(name, &cb);
                let cb = queue.command_buffer().expect("a command buffer");
                copy(&cb, &b_in, &out);
                drop(held_pair);
                assert!(!looks(), "{name}: turn {turn}: the look ends with the pair");
                copy(&cb, &b, &out);
                let t = place(name, &device, heap_a, (0, F32, 64, 64), FIRST);
                assert!(looks(), "{name}: turn {turn}: another look");
                let before = moves(&device);
                write(name, &cb, &kernels, &t, &b_in);
                assert_eq!(cb.alias_checks_for_test(), [0, 1], "{name}: turn {turn}");
                ran(name, &cb);
                assert_eq!(moves(&device) - before, 1, "{name}: turn {turn}: T's move");
                assert_eq!(floats(&out), held, "{name}: turn {turn}: B before T");
                drop((t, cb));
                settled();
                let held_pair = pair(FIRST + 2);
                let cb = queue.command_buffer().expect("a command buffer");
                copy(&cb, &b_in, &out);
                drop(held_pair);
                let t = place(name, &device, elsewhere, (0, F32, 64, 64), FIRST + 4);
                assert!(!looks(), "{name}: turn {turn}: T alone");
                write(name, &cb, &kernels, &t, &b_in);
                let over = (device.new_heap_buffer(elsewhere, 0, TEXELS))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let before = device.counters().takeovers();
                copy(&cb, &b_in, &over);
                let took = device.counters().takeovers() - before;
                assert_eq!(took, 1, "{name}: turn {turn}: the barrier over T's bytes");
                copy(&cb, &over, &out);
                ran(name, &cb);
                assert_eq!(floats(&out), held, "{name}: turn {turn}: the buffer over T");
            }
            let mut ended = [0; 2];
            for (behind, ended) in ended.iter_mut().enumerate() {
                for _ in 0..8 {
                    settled();
                    let cb = queue.command_buffer().expect("a command buffer");
                    if behind == 1 {
                        copy(&cb, &b_in, &out);
                    }
                    let [p, q] = pair(FIRST + 2);
                    for texture in [&p, &q, &p, &q] {
                        write(name, &cb, &kernels, texture, &b_in);
                    }
                    *ended += cb.alias_checks_for_test().len() - 1;
                    ran(name, &cb);
                    drop((p, q));
                }
            }
            println!(
                "heap checks: {name}: a pair for each of 8 command buffers ends {} more segments, \
                 behind a command {}",
                ended[0], ended[1]
            );
            assert_eq!(ended, [0, 8], "{name}: segments ended");
            drop((b, b_in, out, buffers, queue));
            for block in [block, apart] {
                (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            }
        });
    }

    /// A `useHeap:` of a heap whose texture lies over a buffer written since the texture was
    /// placed: the bytes are the buffer's, and the declaration moves no texture over them, whether
    /// the write is in an earlier command buffer or in this one. The texture's own write moves it.
    #[test]
    fn every_device_moves_no_heap_texture_over_bytes_written_since_for_a_use_heap() {
        let libraries = libraries();
        each_device(|name, _, device| {
            let kernels = kernels(name, &device, &libraries);
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (block, heap) = private_heap(name, &device);
            let b = (device.new_heap_buffer(heap, 0, TEXELS))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let t = place(name, &device, heap, (0, F32, 64, 64), FIRST);
            let mut buffers = Buffers::new(name, &device, 3);
            let held: Vec<f32> = (0..TEXELS as u32 / 4).map(|i| i as f32).collect();
            let b_in = buffers.of(name, &device, &held);
            let t_in = buffers.of(name, &device, &input(&t));
            let out = buffers.of(name, &device, &vec![0.0; held.len()]);
            let queue = device.new_command_queue(4).expect("a queue");
            let copy = |cb: &CommandBuffer, from: &Buffer, to: &Buffer| {
                let mut blit = cb.blit_command_encoder().expect("a blit encoder");
                done(
                    name,
                    blit.copy_from_buffer_to_buffer(from, 0, to, 0, TEXELS),
                );
                blit.end_encoding();
            };
            let declare = |cb: &CommandBuffer| {
                let mut e = (cb.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
                done(name, e.use_heap(block.id));
                e.end_encoding();
            };
            let before = moves(&device);
            let cb = queue.command_buffer().expect("a command buffer");
            copy(&cb, &b_in, &b);
            declare(&cb);
            copy(&cb, &b, &out);
            ran(name, &cb);
            assert_eq!(floats(&out), held, "{name}: B behind the declaration");
            let cb = queue.command_buffer().expect("a command buffer");
            declare(&cb);
            copy(&cb, &b, &out);
            ran(name, &cb);
            assert_eq!(floats(&out), held, "{name}: B in the next command buffer");
            assert_eq!(moves(&device) - before, 0, "{name}: T over B's bytes stays");
            let cb = queue.command_buffer().expect("a command buffer");
            write(name, &cb, &kernels, &t, &t_in);
            read(name, &cb, &kernels, &t, &out);
            ran(name, &cb);
            assert_eq!(floats(&out), input(&t), "{name}: T's texels");
            assert_eq!(moves(&device) - before, 1, "{name}: T's write moves it");
            println!("heap checks: {name}: a declaration leaves bytes written since alone");
            drop((b, t, b_in, t_in, out, buffers, queue));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// Writes of P, Q and P in one command buffer, after one that wrote P then Q: P's first write
    /// is a check, which finds P stale; Q's and P's second move in place, each after its alias's
    /// write.
    #[test]
    fn every_device_moves_heap_textures_in_place_after_their_alias_s_write() {
        let libraries = libraries();
        each_device(|name, _, device| {
            let kernels = kernels(name, &device, &libraries);
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (block, heap) = private_heap(name, &device);
            let Pair { p, q, inputs, .. } = pair(name, &device, heap);
            let queue = device.new_command_queue(4).expect("a queue");
            settle(name, &queue, &kernels, [(&p, &inputs[0]), (&q, &inputs[1])]);
            let before = moves(&device);
            let cb = queue.command_buffer().expect("a command buffer");
            write(name, &cb, &kernels, &p, &inputs[0]);
            write(name, &cb, &kernels, &q, &inputs[1]);
            write(name, &cb, &kernels, &p, &inputs[0]);
            assert_eq!(cb.alias_checks_for_test(), [1], "{name}: P's first write");
            assert_eq!(moves_with(&cb) - before, 2, "{name}: Q and P in place");
            ran(name, &cb);
            assert_eq!(moves(&device) - before, 3, "{name}: and P's check");
            drop((p, q, inputs, queue));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            println!("heap checks: {name}: moves in place after an alias's write");
        });
    }

    /// Each write of a buffer leaves the textures over its bytes stale, a write after the texture's
    /// own in the same command buffer among them: B filled, T written, B filled and T written move
    /// T in place twice, and the last fill of a command buffer leaves T a move for the next one.
    #[test]
    fn every_device_moves_a_heap_texture_after_each_write_of_a_buffer_over_its_bytes() {
        let libraries = libraries();
        each_device(|name, _, device| {
            let kernels = kernels(name, &device, &libraries);
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (block, heap) = private_heap(name, &device);
            let of = (0, PixelFormat::RGBA16Float, 64, 64);
            let t = place(name, &device, heap, of, FIRST);
            let b = (device.new_heap_buffer(heap, 0, 4096))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(name, &device, 1);
            let texels = buffers.of(name, &device, &input(&t));
            let queue = device.new_command_queue(4).expect("a queue");
            let fill = |cb: &CommandBuffer| {
                let mut blit = cb.blit_command_encoder().expect("a blit encoder");
                (blit.fill_buffer(&b, 0..b.length(), 0xa5))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                blit.end_encoding();
            };
            let before = moves(&device);
            let cb = queue.command_buffer().expect("a command buffer");
            for _ in 0..2 {
                fill(&cb);
                write(name, &cb, &kernels, &t, &texels);
            }
            let in_place = moves_with(&cb) - before;
            fill(&cb);
            ran(name, &cb);
            let before = moves(&device);
            let cb = queue.command_buffer().expect("a command buffer");
            write(name, &cb, &kernels, &t, &texels);
            ran(name, &cb);
            let next = moves(&device) - before;
            println!("heap checks: {name}: {in_place} moves in place after two fills, {next} next");
            assert_eq!(
                (in_place, next),
                (2, 1),
                "{name}: the moves in place, and the next command buffer's"
            );
            drop((t, b, texels, buffers, queue));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A kernel's write of a texture buffer over B, a heap buffer over T's bytes, is a write of
    /// B's bytes: T, written before it, moves from undefined at its next write, in place in the
    /// same command buffer and at the head of the next one's, and reads back what that write
    /// wrote.
    #[test]
    fn every_device_moves_a_heap_texture_after_a_write_through_a_texture_over_a_heap_buffer() {
        let libraries = libraries();
        let fixture = "ob1_texel_buffer";
        let path = engine_dir().join(format!("{fixture}.ll"));
        let texel = texels::library(llvm_assemble(&path));
        each_device(|name, _, device| {
            let done = |result: Result<(), Error>| {
                result.unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let kernels = kernels(name, &device, &libraries);
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (block, heap) = private_heap(name, &device);
            let of = (0, PixelFormat::RGBA16Float, 64, 64);
            let t = place(name, &device, heap, of, FIRST);
            let b = (device.new_heap_buffer(heap, 0, 4096))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(name, &device, 5);
            let written = input(&t);
            let t_in = buffers.of(name, &device, &written);
            let t_out = buffers.of(name, &device, &vec![0.0; written.len()]);
            // Threads 0 to 7: each one's texel to read, and the texel it writes, past the four of
            // the texture buffer from the fifth on.
            let at: Vec<f32> = (0..16u32).map(|word| f32::from_bits(word % 8)).collect();
            let at = buffers.of(name, &device, &at);
            let source = buffers.of(name, &device, &[0.0; 4]);
            let read_out = buffers.of(name, &device, &[0.0; 8]);
            let mut d =
                TextureDescriptor::new(TextureType::TextureBuffer, PixelFormat::R32Uint, 4, 1);
            let mut over = |buffer: &Buffer, index, usage| {
                d.usage = usage;
                (buffer.new_texture(&d, Some(index), 0, 16))
                    .unwrap_or_else(|error| panic!("{name}: a texture buffer: {error}"))
            };
            let from = over(&source, FIRST + 2, TextureUsage::SHADER_READ);
            let onto = over(&b, FIRST + 3, TextureUsage::SHADER_WRITE);
            let state = kernel_state(&device, &texel, fixture);
            // The kernel writes four texels of B through the texture buffer at its slot.
            let store = |cb: &CommandBuffer| {
                let mut e = (cb.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
                done(e.set_compute_pipeline_state(&state));
                done(e.set_texture(Some(&from), 0));
                done(e.set_texture(Some(&onto), 1));
                done(e.set_buffer(Some(&at), 0, 0));
                done(e.set_buffer(Some(&read_out), 0, 1));
                let stored = e.dispatch_threadgroups([1; 3], [8, 1, 1]);
                e.end_encoding();
                stored
            };
            let queue = device.new_command_queue(4).expect("a queue");
            let cb = queue.command_buffer().expect("a command buffer");
            write(name, &cb, &kernels, &t, &t_in);
            ran(name, &cb);
            let before = moves(&device);
            let cb = queue.command_buffer().expect("a command buffer");
            match store(&cb) {
                Ok(()) => {}
                Err(Error::Unsupported(gap @ Gap::StorageElement { .. })) => {
                    skipped(name, format_args!("no texture buffer write: {gap:?}"));
                    drop(cb);
                    return;
                }
                Err(error) => panic!("{name}: the texture buffer's write: {error}"),
            }
            write(name, &cb, &kernels, &t, &t_in);
            let in_place = moves_with(&cb) - before;
            done(store(&cb));
            ran(name, &cb);
            let before = moves(&device);
            let cb = queue.command_buffer().expect("a command buffer");
            write(name, &cb, &kernels, &t, &t_in);
            read(name, &cb, &kernels, &t, &t_out);
            ran(name, &cb);
            let next = moves(&device) - before;
            println!(
                "heap checks: {name}: after a write through a texture buffer: {in_place} moves in \
                 place, {next} next"
            );
            assert_eq!(
                (in_place, next),
                (1, 1),
                "{name}: the moves in place, and the next command buffer's"
            );
            assert_eq!(floats(&t_out), written, "{name}: T's last write");
            drop((t, from, onto, b, t_in, t_out, at, source, read_out, buffers));
            drop(queue);
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A texture's staleness outlives its links. T is written and read; U is placed over T's
    /// bytes and written; then U is released, every command buffer that held it complete and
    /// every handle of it dropped, which leaves T with no link. T's next write, of its first half
    /// of rows, moves it from undefined first, one move, and T's read holds those rows.
    #[test]
    fn every_device_moves_a_heap_texture_written_over_by_an_alias_since_released() {
        let libraries = libraries();
        each_device(|name, _, device| {
            let kernels = kernels(name, &device, &libraries);
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (block, heap) = private_heap(name, &device);
            let format = PixelFormat::RGBA16Float;
            let t = place(name, &device, heap, (0, format, 64, 64), FIRST);
            let mut buffers = Buffers::new(name, &device, 3);
            let written = input(&t);
            let t_input = buffers.of(name, &device, &written);
            let out = buffers.of(name, &device, &vec![0.0; written.len()]);
            let queue = device.new_command_queue(4).expect("a queue");
            let cb = queue.command_buffer().expect("a command buffer");
            write(name, &cb, &kernels, &t, &t_input);
            read(name, &cb, &kernels, &t, &out);
            ran(name, &cb);
            assert_eq!(floats(&out), written, "{name}: T's first read");
            let u = place(name, &device, heap, (1, format, 64, 64), FIRST + 2);
            let u_input = buffers.of(name, &device, &input(&u));
            let cb = queue.command_buffer().expect("a command buffer");
            write(name, &cb, &kernels, &u, &u_input);
            ran(name, &cb);
            drop((cb, u));
            let place_t = Arc::clone((t.texture.object().placement()).expect("T's placement"));
            within("U's release", || place_t.links() == 0);
            let before = moves(&device);
            let cb = queue.command_buffer().expect("a command buffer");
            write_rows(name, &cb, &kernels, (&t, 32), &t_input);
            read(name, &cb, &kernels, &t, &out);
            ran(name, &cb);
            let moved = moves(&device) - before;
            let half = written.len() / 2;
            assert_eq!(
                floats(&out)[..half],
                written[..half],
                "{name}: T's written rows after U's release"
            );
            assert_eq!(moved, 1, "{name}: T's write after U's release moves it");
            drop((t, place_t, buffers, queue));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            println!("heap checks: {name}: a write after an alias's release moved {moved}");
        });
    }

    /// The draw's target and fragment texture's extent.
    const WIDTH: u32 = 32;
    const HEIGHT: u32 = 16;

    /// The state of a draw over the whole target whose fragment writes the texture at its slot and a
    /// word of the buffer at its slot (`lw_late_write` of `writes`), and its target.
    fn late_write(name: &str, device: &Device, writes: &Library) -> (RenderPipelineState, Texture) {
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                writes.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function("lw_cover"));
        d.fragment = Some(function("lw_late_write"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        let drawn = state(name, device, &d);
        let mut target =
            TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, WIDTH, HEIGHT);
        target.usage = TextureUsage::RENDER_TARGET;
        target.storage_mode = StorageMode::Private;
        let target = (device.new_texture_for_views(&target))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        (drawn, target)
    }

    /// Heap resources an encoder declares, and no slot binds, none of which shares its bytes while
    /// its first commands run, a pair elsewhere on the device sharing theirs: those commands look
    /// at the declarations once a segment, and a texture placed over the declared buffer's bytes
    /// with the encoder open finds their uses all the same. Both encoders end the segment
    /// before the texture's check, which moves it. The second write moves nothing: the declared
    /// buffer is one the functions write through no address, so its declaration is no write of the
    /// texture's bytes. The barrier among the first commands gives the ones behind it a new number,
    /// which the declared texture, written, keeps (an unoptimised build asserts it).
    #[test]
    fn every_device_finds_a_declared_heap_resource_s_uses_as_a_texture_is_placed_over_it() {
        let libraries = libraries();
        let writes = library(&fixtures_dir().join("examples/lost_writes.ll"));
        each_device(|name, _, device| {
            let kernels = kernels(name, &device, &libraries);
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 11))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (block, over) = private_heap(name, &device);
            let (apart, elsewhere) = private_heap(name, &device);
            let pair = pair(name, &device, elsewhere);
            let shape = |t| (t, F32, WIDTH, HEIGHT);
            let far = place_at(name, &device, (over, over.len / 2), shape(2), FIRST + 4);
            let mut d = TextureDescriptor::new(TextureType::Type2D, F32, WIDTH, HEIGHT);
            d.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
            d.storage_mode = StorageMode::Private;
            let plain = (device.new_texture(&d, Some(FIRST + 6)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(name, &device, 2);
            let texels = buffers.of(name, &device, &input(&far));
            let runs = buffers.of(name, &device, &[0.0]);
            let (drawn, target) = late_write(name, &device, &writes);
            let queue = device.new_command_queue(4).expect("a queue");
            let bytes = u64::from(WIDTH * HEIGHT) * 16;
            // The declared buffer, and the texture over it, at a place of the encoder's own.
            let buffer = |at: u64| {
                (device.new_heap_buffer(over, at * over.len / 4, bytes))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let texture = |at: u64| {
                let index = FIRST + 7 + 2 * at as u32;
                place_at(name, &device, (over, at * over.len / 4), shape(3), index)
            };
            let done = |result: Result<(), Error>| done(name, result);

            let b = buffer(0);
            let before = moves(&device);
            let cb = queue.command_buffer().expect("a command buffer");
            let mut e = (cb.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
            done(e.use_resource(Resource::Buffer(&b), ResourceUsage::WRITE));
            done(e.use_resource(Resource::Texture(&far.texture), ResourceUsage::WRITE));
            done(e.set_compute_pipeline_state(&kernels.write));
            done(e.set_buffer(Some(&texels), 0, 0));
            done(e.set_bytes(&WIDTH.to_ne_bytes(), 1));
            let fill = |e: &mut ComputeCommandEncoder, to: &Texture| {
                done(e.set_texture(Some(to), 0));
                done(e.dispatch_threads([WIDTH, HEIGHT, 1], [8, 8, 1]));
            };
            fill(&mut e, &plain);
            fill(&mut e, &plain);
            e.memory_barrier();
            fill(&mut e, &plain);
            let t = texture(0);
            fill(&mut e, &t.view);
            fill(&mut e, &t.view);
            e.end_encoding();
            assert_eq!(cb.alias_checks_for_test(), [0, 1], "{name}: dispatches");
            ran(name, &cb);
            assert_eq!(moves(&device) - before, 1, "{name}: dispatches: T's moves");

            let drawn_over = buffer(1);
            let before = moves(&device);
            let cb = queue.command_buffer().expect("a command buffer");
            let mut e = (cb.render_command_encoder(&pass(&target, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            done(e.use_resource(Resource::Buffer(&drawn_over), ResourceUsage::WRITE));
            done(e.use_resource(Resource::Texture(&far.texture), ResourceUsage::WRITE));
            done(e.set_render_pipeline_state(&drawn));
            e.set_cull_mode(CullMode::None);
            done(e.set_fragment_buffer(Some(&runs), 0, 0));
            let draw = |e: &mut RenderCommandEncoder, to: &Texture| {
                done(e.set_fragment_texture(Some(to), 0));
                done(e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            };
            draw(&mut e, &plain);
            draw(&mut e, &plain);
            done(e.memory_barrier());
            draw(&mut e, &plain);
            let drawn_into = texture(1);
            draw(&mut e, &drawn_into.texture);
            draw(&mut e, &drawn_into.texture);
            e.end_encoding();
            assert_eq!(cb.alias_checks_for_test(), [0, 1], "{name}: draws");
            ran(name, &cb);
            assert_eq!(moves(&device) - before, 1, "{name}: draws: T's moves");

            println!("heap checks: {name}: a placement over what an open encoder declared");
            drop((b, t, drawn_over, drawn_into, cb, far, plain, pair));
            drop((texels, runs, buffers, target, queue));
            for block in [block, apart] {
                (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            }
        });
    }

    /// A dispatch writes Q, then a draw whose fragment (`lw_late_write`) writes P, an
    /// `RGBA32Float` texture at Q's offset: P moves in place, through the pass's interruption,
    /// and the fragment runs.
    #[test]
    fn every_device_moves_a_draw_s_written_heap_texture_through_the_pass() {
        let libraries = libraries();
        let writes = library(&fixtures_dir().join("examples/lost_writes.ll"));
        each_device(|name, _, device| {
            let kernels = kernels(name, &device, &libraries);
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (block, heap) = private_heap(name, &device);
            let format = PixelFormat::RGBA16Float;
            let q = place(name, &device, heap, (1, format, 64, 64), FIRST);
            let p = place(
                name,
                &device,
                heap,
                (0, PixelFormat::RGBA32Float, WIDTH, HEIGHT),
                FIRST + 2,
            );
            let mut buffers = Buffers::new(name, &device, 2);
            let q_in = buffers.of(name, &device, &input(&q));
            let runs = buffers.of(name, &device, &[0.0]);
            let (drawn, target) = late_write(name, &device, &writes);
            let queue = device.new_command_queue(4).expect("a queue");
            let before = moves(&device);
            let cb = queue.command_buffer().expect("a command buffer");
            write(name, &cb, &kernels, &q, &q_in);
            let mut encoder = (cb.render_command_encoder(&pass(&target, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let done = |result: Result<(), crate::Error>| {
                result.unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            done(encoder.set_render_pipeline_state(&drawn));
            encoder.set_cull_mode(CullMode::None);
            done(encoder.set_fragment_texture(Some(&p.texture), 0));
            done(encoder.set_fragment_buffer(Some(&runs), 0, 0));
            done(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
            encoder.end_encoding();
            assert_eq!(cb.alias_checks_for_test(), [1], "{name}: Q's write");
            assert_eq!(
                moves_with(&cb) - before,
                1,
                "{name}: P in place, in the pass"
            );
            ran(name, &cb);
            let contents = runs.contents().expect("a Shared buffer");
            // SAFETY: the buffer holds one word, which the finished draw wrote and whose writes
            // reach the host.
            let ran = unsafe { contents.as_ptr().cast::<u32>().read_unaligned() };
            assert!(ran > 0, "{name}: the fragment ran");
            drop((p, q, q_in, runs, buffers, target, cb, queue));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            println!("heap checks: {name}: a draw's write moved through the pass ({ran} runs)");
        });
    }

    /// A vertex function's `[[stage_in]]` state (`fca_vertex_unread_attribute`), its position and
    /// colour in one vertex stream of 32 bytes.
    fn stream_state(name: &str, device: &Device, library: &Library) -> RenderPipelineState {
        let constants = FunctionConstantValues::defaults()
            .with_index(0, FunctionConstantValue::new(DataType::Bool, [1]));
        let function = |name| {
            let mut f = FunctionDescriptor::new(library.function(name).expect("the function"));
            f.constants = constants.clone();
            f.specialized = true;
            StageSource::Function(f)
        };
        let mut d = RenderPipelineDescriptor::new(function("fca_vertex_unread_attribute"));
        d.fragment = Some(function("fca_fragment_unread_attribute"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        let mut vertex = VertexDescriptor::new();
        for a in 0..2 {
            let attribute = VertexAttributeDescriptor::new(VertexFormat::Float4, 16 * a, 0);
            vertex.attributes.insert(a, attribute);
        }
        (vertex.layouts).insert(0, VertexBufferLayoutDescriptor::new(Some(32)));
        d.vertex_descriptor = Some(vertex);
        state(name, device, &d)
    }

    /// What a draw reads of B, a heap buffer over P's bytes.
    #[derive(Clone, Copy, Debug)]
    enum Reads {
        /// Three 16-bit indices.
        Indices,
        /// An indirect draw's arguments.
        Arguments,
        /// Three vertices of the stream its vertex descriptor binds.
        Stream,
    }

    /// A draw that reads B, a heap buffer over P's bytes, through no buffer slot of a function, as
    /// each of [`Reads`], then a write of P, which nothing earlier in the command buffer wrote nor
    /// an alias of it: the draw reads B's bytes, so the segment ends between them, and P's check
    /// heads the second, where the move it finds owed (P stale after a command buffer that wrote P
    /// then B) runs after the read. The draw covers its target.
    #[test]
    fn every_device_ends_a_segment_before_a_heap_check_behind_what_a_draw_reads() {
        let (libraries, drawn, streamed) = (
            libraries(),
            examples(),
            library(&engine_dir().join("fca_vertex_unread_attribute.ll")),
        );
        each_device(|name, _, device| {
            let done = |result: Result<(), Error>| {
                result.unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let kernels = kernels(name, &device, &libraries);
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (block, heap) = private_heap(name, &device);
            let of = (0, PixelFormat::RGBA16Float, 64, 64);
            let p = place(name, &device, heap, of, FIRST);
            let b = (device.new_heap_buffer(heap, 0, 256))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(name, &device, 6);
            let p_in = buffers.of(name, &device, &input(&p));
            let corners = [[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]];
            let positions = buffers.of(name, &device, &corners.concat());
            let colors = buffers.of(name, &device, &[1.0; 12]);
            let words = |words: [u32; 4]| words.map(f32::from_bits);
            let indices = buffers.of(name, &device, &words([1 << 16, 2, 0, 0]));
            let arguments = buffers.of(name, &device, &words([3, 1, 0, 0]));
            let records: Vec<f32> = (corners.iter())
                .flat_map(|[x, y]| [*x, *y, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0])
                .collect();
            let records = buffers.of(name, &device, &records);
            let plain = state(
                name,
                &device,
                &descriptor(&drawn, "colored_fragment", PixelFormat::RGBA8Unorm),
            );
            let stream = stream_state(name, &device, &streamed);
            let queue = device.new_command_queue(4).expect("a queue");
            let mut wrong = Vec::new();
            for reads in [Reads::Indices, Reads::Arguments, Reads::Stream] {
                let from = match reads {
                    Reads::Indices => &indices,
                    Reads::Arguments => &arguments,
                    Reads::Stream => &records,
                };
                let color = target(
                    &device,
                    PixelFormat::RGBA8Unorm,
                    TextureUsage::RENDER_TARGET,
                );
                let cb = queue.command_buffer().expect("a command buffer");
                write(name, &cb, &kernels, &p, &p_in);
                let mut blit = cb.blit_command_encoder().expect("a blit encoder");
                done(blit.copy_from_buffer_to_buffer(from, 0, &b, 0, from.length()));
                blit.end_encoding();
                ran(name, &cb);
                let before = moves(&device);
                let cb = queue.command_buffer().expect("a command buffer");
                let mut e = (cb.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                done(e.set_render_pipeline_state(match reads {
                    Reads::Stream => &stream,
                    _ => &plain,
                }));
                e.set_cull_mode(CullMode::None);
                let triangle = PrimitiveType::Triangle;
                if !matches!(reads, Reads::Stream) {
                    done(e.set_vertex_buffer(Some(&positions), 0, 0));
                    done(e.set_vertex_buffer(Some(&colors), 0, 1));
                }
                done(match reads {
                    Reads::Indices => {
                        let indices = IndexBuffer {
                            buffer: &b,
                            offset: 0,
                            index_type: IndexType::UInt16,
                        };
                        e.draw_indexed_primitives(triangle, 3, indices, 1, 0, 0)
                    }
                    Reads::Arguments => e.draw_primitives_indirect(triangle, &b, 0),
                    Reads::Stream => (e.set_vertex_buffer(Some(&b), 0, 0))
                        .and_then(|()| e.draw_primitives(triangle, 0, 3, 1, 0)),
                });
                e.end_encoding();
                write(name, &cb, &kernels, &p, &p_in);
                let checks = cb.alias_checks_for_test();
                ran(name, &cb);
                let moved = moves(&device) - before;
                let covered = (texels(&color, 4).chunks(4))
                    .filter(|texel| texel[..3] != [0; 3])
                    .count();
                println!(
                    "heap checks: {name}: behind a draw's {reads:?}: checks {checks:?}, {moved} \
                     moves, {covered} pixels"
                );
                if (checks.as_slice(), moved, covered) != (&[0, 1], 1, 64) {
                    wrong.push(format!("{reads:?}: {checks:?}, {moved}, {covered}"));
                }
            }
            assert!(
                wrong.is_empty(),
                "{name}: want checks [0, 1], 1 move, 64 pixels: {wrong:?}"
            );
            drop((p, b, p_in, positions, colors, indices, arguments, records));
            drop((buffers, queue));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// A pass's visibility results are a write of the bytes of its visibility result buffer, B, a
    /// heap buffer over T's bytes: T, written before the pass, moves from undefined at its next
    /// write, in place in the same command buffer and at the head of the next one's, and reads back
    /// what that write wrote.
    #[test]
    fn every_device_moves_a_heap_texture_after_visibility_results_over_its_bytes() {
        let (libraries, drawn) = (libraries(), examples());
        each_device(|name, _, device| {
            let done = |result: Result<(), Error>| {
                result.unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let kernels = kernels(name, &device, &libraries);
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (block, heap) = private_heap(name, &device);
            let of = (0, PixelFormat::RGBA16Float, 64, 64);
            let t = place(name, &device, heap, of, FIRST);
            let b = (device.new_heap_buffer(heap, 0, 256))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(name, &device, 5);
            let written = input(&t);
            let t_in = buffers.of(name, &device, &written);
            let t_out = buffers.of(name, &device, &vec![0.0; written.len()]);
            let corners = [[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]];
            let positions = buffers.of(name, &device, &corners.concat());
            let colors = buffers.of(name, &device, &[1.0; 12]);
            let counts = buffers.of(name, &device, &[0.0; 2]);
            let plain = state(
                name,
                &device,
                &descriptor(&drawn, "colored_fragment", PixelFormat::RGBA8Unorm),
            );
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let mut d = pass(&color, None);
            d.visibility_result_buffer = Some(b.clone());
            // A pass whose `Counting` mode counts a draw that covers its target.
            let counted = |cb: &CommandBuffer| {
                let mut e = (cb.render_command_encoder(&d))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                done(e.set_render_pipeline_state(&plain));
                e.set_cull_mode(CullMode::None);
                done(e.set_vertex_buffer(Some(&positions), 0, 0));
                done(e.set_vertex_buffer(Some(&colors), 0, 1));
                done(e.set_visibility_result_mode(VisibilityResultMode::Counting, 0));
                done(e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                e.end_encoding();
            };
            let queue = device.new_command_queue(4).expect("a queue");
            let cb = queue.command_buffer().expect("a command buffer");
            write(name, &cb, &kernels, &t, &t_in);
            ran(name, &cb);
            let before = moves(&device);
            let cb = queue.command_buffer().expect("a command buffer");
            counted(&cb);
            let mut blit = cb.blit_command_encoder().expect("a blit encoder");
            done(blit.copy_from_buffer_to_buffer(&b, 0, &counts, 0, 8));
            blit.end_encoding();
            write(name, &cb, &kernels, &t, &t_in);
            let in_place = moves_with(&cb) - before;
            counted(&cb);
            ran(name, &cb);
            let samples = floats(&counts)[0].to_bits();
            let before = moves(&device);
            let cb = queue.command_buffer().expect("a command buffer");
            write(name, &cb, &kernels, &t, &t_in);
            read(name, &cb, &kernels, &t, &t_out);
            ran(name, &cb);
            let next = moves(&device) - before;
            println!(
                "heap checks: {name}: after visibility results: {in_place} moves in place, {next} \
                 next, {samples} samples"
            );
            assert_eq!(samples, 64, "{name}: the samples counted");
            assert_eq!(
                (in_place, next),
                (1, 1),
                "{name}: the moves in place, and the next command buffer's"
            );
            assert_eq!(floats(&t_out), written, "{name}: T's last write");
            drop((d, t, b, t_in, t_out, positions, colors, counts, buffers));
            drop(queue);
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// Two textures of one heap whose bytes do not meet, written in turn: no links, no check, no
    /// move and one segment, in one command buffer and across two.
    #[test]
    fn every_device_takes_no_check_or_move_on_a_heap_of_apart_placements() {
        let libraries = libraries();
        each_device(|name, _, device| {
            let kernels = kernels(name, &device, &libraries);
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (block, heap) = private_heap(name, &device);
            let format = PixelFormat::RGBA16Float;
            let mut d = TextureDescriptor::new(TextureType::Type2D, format, 64, 64);
            d.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
            d.storage_mode = StorageMode::Private;
            let fit = (device.heap_texture_size_and_align(&d))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let apart = fit.size.next_multiple_of(fit.align);
            let p = place(name, &device, heap, (0, format, 64, 64), FIRST);
            let r = place_at(name, &device, (heap, apart), (1, format, 64, 64), FIRST + 2);
            for t in [&p, &r] {
                let place = (t.texture.object().placement()).expect("a heap texture's placement");
                assert!(!place.linked(), "{name}: no links");
            }
            let mut buffers = Buffers::new(name, &device, 2);
            let inputs = [&p, &r].map(|t| buffers.of(name, &device, &input(t)));
            let queue = device.new_command_queue(4).expect("a queue");
            let before = moves(&device);
            let cb = queue.command_buffer().expect("a command buffer");
            for _ in 0..2 {
                write(name, &cb, &kernels, &p, &inputs[0]);
                write(name, &cb, &kernels, &r, &inputs[1]);
            }
            assert_eq!(
                cb.alias_checks_for_test(),
                [0],
                "{name}: one segment, no check"
            );
            ran(name, &cb);
            settle(name, &queue, &kernels, [(&r, &inputs[1]), (&p, &inputs[0])]);
            assert_eq!(moves(&device), before, "{name}: no move");
            drop((p, r, inputs, buffers, queue));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            println!("heap checks: {name}: apart placements take no check or move");
        });
    }

    /// Two buffers at offset 0 of one heap take no part: a buffer whose bytes meet only buffers'
    /// is never moved and stales no texture, so its uses look at nothing. A texture placed over
    /// their bytes makes both take part; once it is released they take none again, and the
    /// device's commands look at no placement they use, as before.
    #[test]
    fn every_device_takes_no_part_for_heap_buffers_that_meet_only_buffers() {
        each_device(|name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (block, heap) = private_heap(name, &device);
            let taking = || device.core().heap_ids.any_linked();
            let was = taking();
            let buffer = |offset| {
                (device.new_heap_buffer(heap, offset, 4096))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let [a, b] = [buffer(0), buffer(0)];
            let placement = |x: &Buffer| {
                let place = BufferObject::object(x).placement();
                Arc::clone(place.expect("a heap buffer's placement"))
            };
            let part = |x: &Buffer| placement(x).linked();
            assert!(
                !part(&a) && !part(&b),
                "{name}: buffers meeting buffers take no part"
            );
            assert_eq!(
                [placement(&a).links(), placement(&b).links()],
                [0, 0],
                "{name}: no link joins two buffers"
            );
            assert_eq!(taking(), was, "{name}: no placement takes part");
            let format = PixelFormat::RGBA16Float;
            let t = place(name, &device, heap, (0, format, 64, 64), FIRST);
            assert!(
                part(&a) && part(&b),
                "{name}: a texture over them makes them take part"
            );
            assert_eq!(
                [placement(&a).links(), placement(&b).links()],
                [1, 1],
                "{name}: each buffer linked with the texture alone"
            );
            assert!(taking(), "{name}: placements take part");
            drop(t);
            assert!(
                !part(&a) && !part(&b),
                "{name}: the texture released, none again"
            );
            assert_eq!(taking(), was, "{name}: the device's commands look no more");
            drop((a, b));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            println!("heap checks: {name}: buffers meeting only buffers take no part");
        });
    }

    /// The entries a new heap placement looks at: a buffer's are the heap's live textures, as many
    /// with 10,000 live buffers as with 100 (and as with none); a texture's are the heap's live
    /// placements at most. The buffers' bytes and the textures' are apart.
    #[test]
    fn every_device_looks_at_a_heap_s_textures_alone_to_place_a_buffer() {
        each_device(|name, _, device| {
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 6))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (block, heap) = private_heap(name, &device);
            let format = PixelFormat::RGBA16Float;
            let tail = heap.len / 4 * 3;
            let texture = |t: u32| {
                let at = (heap, tail + u64::from(t) * (1 << 20));
                place_at(name, &device, at, (t, format, 64, 64), FIRST + 2 * t)
            };
            let stride = device.heap_buffer_size_and_align(256, 0).align.max(256);
            let buffer = |n: usize| {
                let at = u64::try_from(n).expect("a count") * stride;
                assert!(at + 256 <= tail, "{name}: buffer {n} before the textures");
                (device.new_heap_buffer(heap, at, 256))
                    .unwrap_or_else(|error| panic!("{name}: buffer {n}: {error}"))
            };
            let examined = |x: &Buffer| {
                let place = BufferObject::object(x).placement();
                place.expect("a heap buffer's placement").examined()
            };
            let _textures = [texture(0), texture(1)];
            let first = buffer(0);
            let textures = examined(&first);
            assert!(textures <= 2, "{name}: the two textures at most");
            let mut buffers = vec![first];
            for live in [100, 10_000] {
                while buffers.len() < live {
                    buffers.push(buffer(buffers.len()));
                }
                let probe = buffer(live);
                assert_eq!(
                    examined(&probe),
                    textures,
                    "{name}: with {live} live buffers, a new buffer looks at the textures alone"
                );
            }
            let t = texture(2);
            let place = (t.texture.object().placement()).expect("a heap texture's placement");
            assert!(
                place.examined() <= buffers.len() + 3,
                "{name}: a new texture looks at {} entries, past the heap's placements",
                place.examined()
            );
            drop(t);
            drop(buffers);
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            println!("heap checks: {name}: a new buffer looks at {textures} textures alone");
        });
    }

    /// The release of one texture's placement among many over the same bytes costs instructions by
    /// each placement it meets, and no more for each where they are many: at 512 at most 1.5 times
    /// what it is at 32, on the thread that releases it, where a look at every link of each it
    /// meets made it several times. Counted, and held, in an optimised build where the kernel
    /// offers the counter (`crate::tests::budget`).
    #[test]
    fn every_device_releases_one_of_many_placements_over_the_same_bytes_at_a_flat_cost_each() {
        use crate::alias::{Homed, Moved, Placement};
        use ash::vk;
        each_device(|name, _, device| {
            let Some(mut counter) = crate::tests::budget::counter(name) else {
                return;
            };
            let (block, heap) = private_heap(name, &device);
            let id = device.core().heap_ids.of(device.core(), &heap);
            // No command names it, so nothing looks at its images.
            let own = Homed {
                image: vk::Image::null(),
                home: vk::ImageLayout::GENERAL,
                aspects: vk::ImageAspectFlags::COLOR,
            };
            let place = || Placement::new(&id, 0, TEXELS, Some(Moved { own, plane: None }));
            let each = [32_u64, 512].map(|met| {
                let mut places: Vec<_> = (0..=met).map(|_| place()).collect();
                let mut least = u64::MAX;
                for _ in 0..16 {
                    // The oldest but one: neither the first nor the last link of those it meets.
                    let released = places.remove(1);
                    let ((), counted) = counter.measure(|| drop(released)).expect("a count");
                    least = least.min(counted / met);
                    places.push(place());
                    let links = places.iter().map(|place| place.links());
                    assert!(
                        links.into_iter().all(|links| links as u64 == met),
                        "{name}: each links with the {met} others"
                    );
                }
                least
            });
            println!(
                "{name}: user-space instructions a release retires for each placement it meets: \
                 {} where it meets 32, {} where it meets 512",
                each[0], each[1]
            );
            crate::tests::budget::measured(name);
            drop(id);
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            assert!(
                2 * each[1] <= 3 * each[0],
                "{name}: {} instructions for each of 512, past 1.5 times the {} for each of 32",
                each[1],
                each[0]
            );
        });
    }

    /// The host write's texture's extent, and the region of its first level the host writes.
    const SIDE: u32 = 64;
    const WRITTEN: Region = Region {
        origin: [8, 8, 0],
        size: [16, 16, 1],
    };

    /// The bytes of a row of [`WRITTEN`]'s `RGBA8Unorm` texels.
    const ROW: u64 = 16 * 4;

    /// The GPU writes of T after the host's, none of which covers [`WRITTEN`]: its mipmaps, a blit
    /// from a buffer into another region of its first level, and a pass that loads its first level.
    const LATER: [&str; 3] = ["mipmaps", "blit", "load"];

    /// The host's write of a heap texture an alias's write left stale defines the texels it
    /// writes, as Metal's `replaceRegion` does. T, 64 by 64 `RGBA8Unorm` of two levels, is placed
    /// first, then B, a buffer over its bytes. Each round fills B by a blit, which leaves T stale
    /// as the submit thread stages it, then writes [`WRITTEN`] of T's first level by
    /// `replace_region`, then writes T on the GPU elsewhere ([`LATER`]). The host write moves T
    /// from undefined, one move; the GPU write moves nothing, and [`WRITTEN`] holds the host's
    /// texels after it. Only those texels are read: Metal leaves T's others undefined.
    #[test]
    fn every_device_keeps_a_host_write_into_a_stale_heap_texture_through_its_next_gpu_write() {
        each_device(|name, _, device| {
            let done = |result: Result<(), Error>| {
                result.unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (block, heap) = private_heap(name, &device);
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, SIDE, SIDE);
            d.mipmap_level_count = 2;
            d.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            let fit = (device.heap_texture_size_and_align(&d))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let t = (device.new_heap_texture(&d, Some(FIRST), heap, 0))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let b = (device.new_heap_buffer(heap, 0, fit.size.next_multiple_of(4)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let mut buffers = Buffers::new(name, &device, 1);
            let source = buffers.of(name, &device, &[0.5; 16 * 16]);
            let queue = device.new_command_queue(4).expect("a queue");
            let mut rounds = Vec::new();
            for (round, later) in (0u32..).zip(LATER) {
                let cb = queue.command_buffer().expect("a command buffer");
                let mut blit = cb.blit_command_encoder().expect("a blit encoder");
                done(blit.fill_buffer(&b, 0..b.length(), 0xa5));
                blit.end_encoding();
                ran(name, &cb);
                let [width, height, _] = WRITTEN.size;
                let written: Vec<u8> = (0..height)
                    .flat_map(|y| (0..width).flat_map(move |x| (0..4).map(move |c| (x, y, c))))
                    .map(|(x, y, c)| ((x * 7 + y * 13 + c * 61 + 5 + round * 29) % 256) as u8)
                    .collect();
                let before = moves(&device);
                done(t.replace_region(WRITTEN, 0, 0, HostBytes::from(&written[..]), ROW, 0));
                let host = moves(&device) - before;
                let cb = queue.command_buffer().expect("a command buffer");
                match later {
                    "mipmaps" | "blit" => {
                        let mut blit = cb.blit_command_encoder().expect("a blit encoder");
                        done(match later {
                            "mipmaps" => blit.generate_mipmaps(&t),
                            _ => blit.copy_from_buffer(
                                &source,
                                BufferLayout {
                                    offset: 0,
                                    bytes_per_row: ROW,
                                    bytes_per_image: 0,
                                },
                                [16, 16, 1],
                                &t,
                                TexturePlace {
                                    slice: 0,
                                    level: 0,
                                    origin: [40, 40, 0],
                                },
                            ),
                        });
                        blit.end_encoding();
                    }
                    _ => {
                        let mut pass = RenderPassDescriptor::default();
                        let color = &mut pass.color_attachments[0];
                        color.texture = Some(t.clone());
                        color.load_action = LoadAction::Load;
                        color.store_action = StoreAction::Store;
                        let encoder = (cb.render_command_encoder(&pass))
                            .unwrap_or_else(|error| panic!("{name}: {error}"));
                        encoder.end_encoding();
                    }
                }
                ran(name, &cb);
                let gpu = moves(&device) - before - host;
                let mut read = vec![0; written.len()];
                done(t.get_bytes(&mut read, ROW, 0, WRITTEN, 0, 0));
                println!(
                    "host write: {name}: {later}: heap_moves +{host} at the host write, +{gpu} at \
                     the GPU write; the host's texels {}",
                    if read == written { "kept" } else { "lost" }
                );
                rounds.push((later, host, gpu, read == written));
            }
            let want = LATER.map(|later| (later, 1_u64, 0_u64, true));
            assert_eq!(
                rounds, want,
                "{name}: (the GPU write, heap_moves at the host write, at the GPU write, the host's \
                 texels kept)"
            );
            drop((t, b, source, buffers, queue));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    fn uploads(device: &Device) -> u64 {
        device.counters().metrics().upload_barriers
    }

    /// A texture placed over another's bytes moves from undefined at its first use alone, after
    /// every earlier command of its command buffer that read those bytes, and no upload moves it:
    /// a move may write the image's memory, which those reads still need. P, 64 by 64
    /// `RGBA16Float`, is written; then, each placed over P's bytes in turn:
    /// - Q, whose command buffer reads P, then writes Q: the segment ends between them, and Q's
    ///   check heads the second, its one move;
    /// - R, whose command buffer reads P, then reads R: the same for a first use that reads;
    /// - S, whose command buffer declares the heap (`useHeap:`), then reads P: S's check heads
    ///   the segment, as a kernel may reach S through the heap; a later declaration of the heap
    ///   finds nothing to move;
    /// - U, an `RGBA8Unorm` texture the host reads (`getBytes:`): its upload moves it, once.
    ///
    /// Each command buffer's uploads record no barrier.
    #[test]
    fn every_device_moves_a_texture_placed_over_another_s_bytes_at_its_first_use_alone() {
        let libraries = libraries();
        each_device(|name, _, device| {
            let done = |result: Result<(), Error>| {
                result.unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let kernels = kernels(name, &device, &libraries);
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 8))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (block, heap) = private_heap(name, &device);
            let format = PixelFormat::RGBA16Float;
            let p = place(name, &device, heap, (0, format, 64, 64), FIRST);
            let mut buffers = Buffers::new(name, &device, 3);
            let p_in = buffers.of(name, &device, &input(&p));
            let out = buffers.of(name, &device, &vec![0.0; input(&p).len()]);
            let queue = device.new_command_queue(4).expect("a queue");
            let cb = queue.command_buffer().expect("a command buffer");
            write(name, &cb, &kernels, &p, &p_in);
            ran(name, &cb);
            let mut lines = Vec::new();
            // Each newer texture's command buffer, its checks by segment, and the moves and upload
            // barriers from its placement to its command buffer's completion.
            let mut first_use = |what: &str, encode: &dyn Fn(&CommandBuffer)| {
                let (moved, uploaded) = (moves(&device), uploads(&device));
                let cb = queue.command_buffer().expect("a command buffer");
                encode(&cb);
                let checks = cb.alias_checks_for_test();
                ran(name, &cb);
                let got = (checks, moves(&device) - moved, uploads(&device) - uploaded);
                println!(
                    "heap first use: {name}: {what}: (checks, moves, upload barriers) {got:?}"
                );
                lines.push((what.to_owned(), got));
            };
            let q = place(name, &device, heap, (1, format, 64, 64), FIRST + 2);
            let q_in = buffers.of(name, &device, &input(&q));
            first_use("Q written after P's read", &|cb| {
                read(name, cb, &kernels, &p, &out);
                write(name, cb, &kernels, &q, &q_in);
            });
            let r = place(name, &device, heap, (2, format, 64, 64), FIRST + 4);
            first_use("R read after P's read", &|cb| {
                read(name, cb, &kernels, &p, &out);
                read(name, cb, &kernels, &r, &out);
            });
            let s = place(name, &device, heap, (3, format, 64, 64), FIRST + 6);
            let use_heap = |cb: &CommandBuffer| {
                let mut e = (cb.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
                done(e.use_heap(block.id));
                e.end_encoding();
            };
            first_use("S's heap declared, then P read", &|cb| {
                use_heap(cb);
                read(name, cb, &kernels, &p, &out);
            });
            first_use("the heap declared again, then P read", &|cb| {
                use_heap(cb);
                read(name, cb, &kernels, &p, &out);
            });
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 64, 64);
            d.usage = TextureUsage::SHADER_READ;
            let u = (device.new_heap_texture_for_views(&d, heap, 0))
                .unwrap_or_else(|error| panic!("{name}: U: {error}"));
            let whole = Region {
                origin: [0; 3],
                size: [64, 64, 1],
            };
            let mut bytes = vec![0; 64 * 64 * 4];
            let mut host_reads = Vec::new();
            for _ in 0..2 {
                let before = moves(&device);
                done(u.get_bytes(&mut bytes, 64 * 4, 0, whole, 0, 0));
                host_reads.push(moves(&device) - before);
            }
            println!("heap first use: {name}: U's host reads moved {host_reads:?}");
            let want = [
                ("Q written after P's read", (vec![0, 1], 1, 0)),
                ("R read after P's read", (vec![0, 1], 1, 0)),
                ("S's heap declared, then P read", (vec![1], 1, 0)),
                ("the heap declared again, then P read", (vec![0], 0, 0)),
            ]
            .map(|(what, got)| (what.to_owned(), got));
            assert_eq!(lines, want, "{name}: (checks, moves, upload barriers)");
            assert_eq!(host_reads, [1, 0], "{name}: U's host reads");
            drop((p, q, r, s, u, p_in, q_in, out, buffers, queue));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// T, placed over P's bytes and never used, in a heap a compute or a render encoder declares
    /// (`useHeap:`), which adds a check that moves T's image as the submit thread stages the
    /// segment. T is released before the commit, or once the command buffer is committed and held
    /// behind an event wait. Its image lives until the command buffer retires, and goes then; a
    /// second `useHeap:` keeps it no second time. Where the image is gone too early the command
    /// buffer never runs, as its move would name a destroyed image.
    #[test]
    fn every_device_keeps_the_image_of_a_texture_released_after_its_heap_s_declaration() {
        let libraries = libraries();
        each_device(|name, _, device| {
            let kernels = kernels(name, &device, &libraries);
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 5))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (block, heap) = private_heap(name, &device);
            let format = PixelFormat::RGBA16Float;
            let p = place(name, &device, heap, (0, format, 64, 64), FIRST);
            let mut buffers = Buffers::new(name, &device, 1);
            let out = buffers.of(name, &device, &vec![0.0; input(&p).len()]);
            let color = target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            let event = device.new_shared_event().expect("a shared event");
            let mut value = 0;
            let mut lines = Vec::new();
            for (rendering, held) in [(false, false), (false, true), (true, false), (true, true)] {
                let t = place(name, &device, heap, (1, format, 64, 64), FIRST + 2);
                let image = {
                    let placed = t.texture.object().placement().expect("a placement");
                    assert!(placed.unmoved(), "{name}: T placed over P's bytes");
                    placed.image()
                };
                let before = moves(&device);
                let cb = queue.command_buffer().expect("a command buffer");
                if held {
                    value += 1;
                    done(name, cb.encode_wait_for_event(event.as_event(), value));
                }
                for _ in 0..2 {
                    match rendering {
                        true => {
                            let mut e = (cb.render_command_encoder(&pass(&color, None)))
                                .unwrap_or_else(|error| panic!("{name}: {error}"));
                            done(name, e.use_heap(block.id));
                            e.end_encoding();
                        }
                        false => {
                            let mut e = (cb.compute_command_encoder(DispatchType::Serial))
                                .expect("an encoder");
                            done(name, e.use_heap(block.id));
                            e.end_encoding();
                        }
                    }
                }
                read(name, &cb, &kernels, &p, &out);
                // The reaper looks at the release of a texture whose image something else keeps
                // through a handle of its own, for a moment: the handles are counted past it.
                let kept = || {
                    within("the reaper", || device.core().reaper.idle());
                    image.strong_count()
                };
                let mut t = Some(t);
                if !held {
                    drop(t.take());
                }
                let handles = kept();
                if handles == 0 {
                    lines.push((rendering, held, 0, 0, false));
                    continue;
                }
                cb.commit().expect("a commit");
                drop(t.take());
                let handles = kept();
                if held {
                    match handles {
                        0 => queue.abandon(),
                        _ => event.set_signaled_value(value),
                    }
                }
                finished(name, &cb);
                if handles > 0 {
                    assert_eq!(cb.error(), None, "{name}");
                }
                drop(cb);
                // A retired command buffer lets go of its resources just after its wait returns.
                let deadline = Instant::now() + Duration::from_secs(10);
                while image.strong_count() > 0 && Instant::now() < deadline {
                    std::thread::yield_now();
                }
                let freed = image.strong_count() == 0;
                lines.push((rendering, held, handles, moves(&device) - before, freed));
            }
            println!(
                "heap released: {name}: (in a pass, held, handles of the image after the release, \
                 moves, freed after) {lines:?}"
            );
            let wrong: Vec<_> = (lines.iter())
                .filter(|&&(_, held, handles, moved, freed)| {
                    // Not held, the command buffer may have retired by now, which let it go.
                    !(moved == 1 && freed && (handles == 1 || (!held && handles == 0)))
                })
                .collect();
            assert!(wrong.is_empty(), "{name}: {wrong:?}");
            drop((p, out, buffers, color, event, queue));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// How [`every_device_keeps_what_a_shader_writes_into_a_buffer_over_a_texture_s_bytes`] writes
    /// T and then B, over one memory.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Over {
        /// Two dispatches of one serial encoder, both made before the first.
        OneEncoder,
        /// So, B written once more behind its first write.
        Twice,
        /// So, B made once T is written and its last handle dropped.
        MadeAfter,
        /// Two dispatches in an encoder each.
        TwoEncoders,
        /// B's bytes copied into it by a blit.
        Copied,
        /// B written through a linear texture over its bytes.
        Through,
        /// Two command buffers of one queue, committed with no wait between.
        CommandBuffers,
        /// Two command buffers of two queues, an event between.
        Queues,
    }

    /// T, a 64 by 64 `RGBA32Float` texture of texels a device may compress, and B, a buffer over
    /// its whole bytes, both at offset 0 of one heap. A kernel writes T, a second one writes B, and
    /// B is read: it holds what the second wrote, bit for bit. A device may keep both writes' lines
    /// in its caches at once, T's compressed ones and B's own, and write T's back last, unless the
    /// barrier between them reaches every write of memory: the write of B asks for that one
    /// barrier, however the two commands are encoded, and a write of B behind it for none. The
    /// first of the cases is the first of the device's heap placements to meet: T was then written
    /// before a command looked at any. Then the other way round: B written and T behind it, whose
    /// move from undefined is in the barrier between them, and T's read holds its own texels.
    #[test]
    fn every_device_keeps_what_a_shader_writes_into_a_buffer_over_a_texture_s_bytes() {
        let libraries = libraries();
        const RUNS: usize = 4;
        each_device(|name, _, device| {
            let kernels = kernels(name, &device, &libraries);
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 6))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (block, over) = private_heap(name, &device);
            let (apart, elsewhere) = private_heap(name, &device);
            let queues = [0, 1].map(|_| device.new_command_queue(4).expect("a queue"));
            let source = place(name, &device, elsewhere, (3, F32, 64, 64), FIRST);
            let mut buffers = Buffers::new(name, &device, 3);
            let source_in = buffers.of(name, &device, &input(&source));
            // One float of few bits a texel and three zeros.
            let texels: Vec<f32> = (0..TEXELS as u32 / 4)
                .map(|i| match i % 4 {
                    0 => 0.25 + (i % 977) as f32 / 1024.0,
                    _ => 0.0,
                })
                .collect();
            let t_in = buffers.of(name, &device, &texels);
            let out = buffers.of(name, &device, &vec![0.0; texels.len()]);
            let bits = |floats: &[f32]| floats.iter().map(|f| f.to_bits()).collect::<Vec<u32>>();
            let want = bits(&input(&source));
            let cb = queues[0].command_buffer().expect("a command buffer");
            write(name, &cb, &kernels, &source, &source_in);
            ran(name, &cb);
            let place_t = || place(name, &device, over, (5, F32, 64, 64), FIRST + 2);
            let place_b = || {
                (device.new_heap_buffer(over, 0, TEXELS))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let serial = |cb: &CommandBuffer| {
                (cb.compute_command_encoder(DispatchType::Serial)).expect("an encoder")
            };
            let write_t = |e: &mut ComputeCommandEncoder, t: &Placed| {
                done(name, e.set_compute_pipeline_state(&kernels.write));
                done(name, e.set_buffer(Some(&t_in), 0, 0));
                done(name, e.set_bytes(&64u32.to_ne_bytes(), 1));
                done(name, e.set_texture(Some(&t.view), 0));
                done(name, e.dispatch_threads([64, 64, 1], [8, 8, 1]));
            };
            let write_b = |e: &mut ComputeCommandEncoder, b: &Buffer| {
                done(name, e.set_compute_pipeline_state(&kernels.read));
                done(name, e.set_texture(Some(&source.texture), 0));
                done(name, e.set_buffer(Some(b), 0, 0));
                done(name, e.set_bytes(&64u32.to_ne_bytes(), 1));
                done(name, e.dispatch_threads([64, 64, 1], [8, 8, 1]));
            };
            let read_b = |cb: &CommandBuffer, b: &Buffer| {
                let mut blit = cb.blit_command_encoder().expect("a blit encoder");
                done(name, blit.copy_from_buffer_to_buffer(b, 0, &out, 0, TEXELS));
                blit.end_encoding();
            };
            let mut linear = TextureDescriptor::new(TextureType::Type2D, F32, 64, 64);
            linear.usage = TextureUsage::SHADER_WRITE;
            linear.storage_mode = StorageMode::Private;
            let mut lines = Vec::new();
            for how in [
                Over::MadeAfter,
                Over::OneEncoder,
                Over::MadeAfter,
                Over::Twice,
                Over::TwoEncoders,
                Over::Copied,
                Over::Through,
                Over::CommandBuffers,
                Over::Queues,
            ] {
                let before = device.counters().takeovers();
                let mut wrong = Vec::new();
                for _ in 0..RUNS {
                    let t = place_t();
                    let cb = queues[0].command_buffer().expect("a command buffer");
                    let mut e = serial(&cb);
                    let (b, cb) = match how {
                        Over::MadeAfter => {
                            write_t(&mut e, &t);
                            drop(t);
                            let b = place_b();
                            write_b(&mut e, &b);
                            e.end_encoding();
                            (b, cb)
                        }
                        Over::OneEncoder | Over::Twice => {
                            let b = place_b();
                            write_t(&mut e, &t);
                            write_b(&mut e, &b);
                            if how == Over::Twice {
                                write_b(&mut e, &b);
                            }
                            e.end_encoding();
                            (b, cb)
                        }
                        Over::TwoEncoders => {
                            let b = place_b();
                            write_t(&mut e, &t);
                            e.end_encoding();
                            let mut e = serial(&cb);
                            write_b(&mut e, &b);
                            e.end_encoding();
                            (b, cb)
                        }
                        Over::Copied => {
                            let b = place_b();
                            write_t(&mut e, &t);
                            e.end_encoding();
                            let mut blit = cb.blit_command_encoder().expect("a blit encoder");
                            done(
                                name,
                                blit.copy_from_buffer_to_buffer(&source_in, 0, &b, 0, TEXELS),
                            );
                            blit.end_encoding();
                            (b, cb)
                        }
                        Over::Through => {
                            let b = place_b();
                            let linear = (b.new_texture(&linear, Some(FIRST + 4), 0, 64 * 16))
                                .unwrap_or_else(|error| panic!("{name}: {error}"));
                            write_t(&mut e, &t);
                            done(name, e.set_texture(Some(&linear), 0));
                            done(name, e.set_buffer(Some(&source_in), 0, 0));
                            done(name, e.dispatch_threads([64, 64, 1], [8, 8, 1]));
                            e.end_encoding();
                            (b, cb)
                        }
                        Over::CommandBuffers | Over::Queues => {
                            let b = place_b();
                            write_t(&mut e, &t);
                            e.end_encoding();
                            let queue = &queues[usize::from(how == Over::Queues)];
                            let next = queue.command_buffer().expect("a command buffer");
                            if how == Over::Queues {
                                let event = device.new_event().expect("an event");
                                done(name, cb.encode_signal_event(&event, 1));
                                done(name, next.encode_wait_for_event(&event, 1));
                            }
                            cb.commit().expect("a commit");
                            let mut e = serial(&next);
                            write_b(&mut e, &b);
                            e.end_encoding();
                            (b, next)
                        }
                    };
                    read_b(&cb, &b);
                    ran(name, &cb);
                    let got = bits(&floats(&out));
                    wrong.push((0..got.len()).filter(|&i| got[i] != want[i]).count());
                }
                let took = device.counters().takeovers() - before;
                println!("heap takeover: {name}: {how:?}: {took} in {RUNS}, wrong words {wrong:?}");
                lines.push((how, took, wrong));
            }
            let mut moved = Vec::new();
            for _ in 0..RUNS {
                let (t, b) = (place_t(), place_b());
                let before = moves(&device);
                let cb = queues[0].command_buffer().expect("a command buffer");
                let mut e = serial(&cb);
                write_b(&mut e, &b);
                write_t(&mut e, &t);
                e.end_encoding();
                read(name, &cb, &kernels, &t, &out);
                ran(name, &cb);
                let got = floats(&out);
                let wrong = (0..got.len()).filter(|&i| got[i] != texels[i]).count();
                moved.push((moves(&device) - before, wrong));
            }
            println!("heap takeover: {name}: T behind B: (moves, wrong words) {moved:?}");
            for (how, took, wrong) in lines {
                let runs = match how {
                    Over::CommandBuffers | Over::Queues => 0,
                    _ => RUNS as u64,
                };
                assert_eq!(wrong, [0; RUNS], "{name}: {how:?}: B's wrong words");
                assert_eq!(took, runs, "{name}: {how:?}: barriers asked for");
            }
            assert_eq!(moved, [(1, 0); RUNS], "{name}: T written behind B");
            drop((source, source_in, t_in, out, buffers, queues));
            for block in [block, apart] {
                (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            }
        });
    }

    /// A draw whose fragment writes P, and a second whose fragment writes a buffer over P's bytes,
    /// in one pass: the write of the buffer interrupts the rendering for the barrier between them.
    /// With `memoryBarrier` between the draws its barrier is that one, and nothing more is asked
    /// for; nor by a dispatch that writes the buffer behind the pass, whose end is one too.
    #[test]
    fn every_device_orders_a_draw_s_write_of_a_buffer_over_a_texture_s_bytes() {
        let libraries = libraries();
        let writes = library(&fixtures_dir().join("examples/lost_writes.ll"));
        each_device(|name, _, device| {
            let kernels = kernels(name, &device, &libraries);
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 6))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let (block, over) = private_heap(name, &device);
            let (apart, elsewhere) = private_heap(name, &device);
            let shape = (0, PixelFormat::RGBA32Float, WIDTH, HEIGHT);
            let source = place(name, &device, elsewhere, shape, FIRST);
            let mut buffers = Buffers::new(name, &device, 2);
            let source_in = buffers.of(name, &device, &input(&source));
            let runs = buffers.of(name, &device, &[0.0]);
            let (drawn, target) = late_write(name, &device, &writes);
            let queue = device.new_command_queue(4).expect("a queue");
            let cb = queue.command_buffer().expect("a command buffer");
            write(name, &cb, &kernels, &source, &source_in);
            ran(name, &cb);
            let mut counted = Vec::new();
            for (what, barrier, dispatched) in [
                ("two draws", false, false),
                ("two draws and a barrier", true, false),
                ("a draw and a dispatch", false, true),
            ] {
                let p = place(name, &device, over, shape, FIRST + 2);
                let b = (device.new_heap_buffer(over, 0, u64::from(WIDTH * HEIGHT) * 16))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let before = device.counters().takeovers();
                let interrupts = device.counters().metrics().rendering_interrupts;
                let cb = queue.command_buffer().expect("a command buffer");
                let mut encoder = (cb.render_command_encoder(&pass(&target, None)))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                done(name, encoder.set_render_pipeline_state(&drawn));
                encoder.set_cull_mode(CullMode::None);
                done(name, encoder.set_fragment_texture(Some(&p.texture), 0));
                done(name, encoder.set_fragment_buffer(Some(&runs), 0, 0));
                done(
                    name,
                    encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0),
                );
                if barrier {
                    done(name, encoder.memory_barrier());
                }
                if !dispatched {
                    done(name, encoder.set_fragment_texture(Some(&source.texture), 0));
                    done(name, encoder.set_fragment_buffer(Some(&b), 0, 0));
                    done(
                        name,
                        encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0),
                    );
                }
                encoder.end_encoding();
                if dispatched {
                    read(name, &cb, &kernels, &source, &b);
                }
                let after = cb.metrics_for_test().rendering_interrupts;
                counted.push((
                    what,
                    device.counters().takeovers() - before,
                    after - interrupts,
                ));
                ran(name, &cb);
            }
            println!("heap takeover: {name}: (asked for, interrupts) {counted:?}");
            let want = [
                ("two draws", 1, 1),
                ("two draws and a barrier", 0, 1),
                ("a draw and a dispatch", 0, 0),
            ];
            assert_eq!(
                counted, want,
                "{name}: (what, barriers asked for, interrupts)"
            );
            drop((source, source_in, runs, buffers, target, queue));
            for block in [block, apart] {
                (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            }
        });
    }

    /// P is read by a pass's first draw, and Q, over the same bytes, first used by its second, by
    /// slot or through a `useHeap:`: the segment ends between them, so Q's move goes behind the
    /// read. Q's texels are undefined, so only P's half of the target is looked at where the second
    /// draw samples Q. With it: Q placed inside the pass, a target over a buffer in an image of its
    /// own, which one copy brings back, and the next command buffer's begin or this one's end that
    /// fails.
    #[test]
    fn every_device_orders_the_first_heap_move_after_earlier_reads() {
        use crate::tests::draw::on_device::{put, SIDE};
        use std::sync::atomic::Ordering::Relaxed;
        let draws = library(&fixtures_dir().join("examples/heap_draws.ll"));
        let libraries = libraries();
        each_device(|name, _, device| {
            let kernels = kernels(name, &device, &libraries);
            let _grant = device.grant_indices(IndexClass::Texture, FIRST, 6).unwrap();
            let queue = device.new_command_queue(4).unwrap();
            let format = PixelFormat::RGBA8Unorm;
            let target = target(&device, format, TextureUsage::RENDER_TARGET);
            let mut d = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
            d.storage_mode = StorageMode::Shared;
            d.usage = TextureUsage::SHADER_READ;
            let green = device.new_texture(&d, Some(FIRST + 4)).unwrap();
            put(
                &green,
                0,
                0,
                &[0, 255, 0, 255].repeat((SIDE * SIDE) as usize),
            );
            let (depth_block, depth_heap) = private_heap(name, &device);
            let depth = || {
                let mut d = TextureDescriptor::new(
                    TextureType::Type2D,
                    PixelFormat::Depth32Float,
                    SIDE,
                    SIDE,
                );
                d.storage_mode = StorageMode::Private;
                d.usage = TextureUsage::RENDER_TARGET;
                device
                    .new_heap_texture_for_views(&d, depth_heap, 0)
                    .unwrap()
            };
            let function =
                |f| StageSource::Function(FunctionDescriptor::new(draws.function(f).unwrap()));
            let mut pipeline = RenderPipelineDescriptor::new(function("cover_vertex"));
            pipeline.fragment = Some(function("read_fragment"));
            pipeline.color_attachments[0] = Some(ColorAttachmentDescriptor::new(format));
            pipeline.depth_format = Some(PixelFormat::Depth32Float);
            let drawn = state(name, &device, &pipeline);
            let mut test = crate::DepthStencilDescriptor::default();
            test.depth_write_enabled = true;
            let store = device.new_depth_stencil_state(&test);
            test.depth_write_enabled = false;
            test.depth_compare_function = crate::CompareFunction::Equal;
            let equal = device.new_depth_stencil_state(&test);
            for mode in ["draw", "heap", "late", "copy", "begin", "end"] {
                let (block, heap) = private_heap(name, &device);
                let image = |index| {
                    place(
                        name,
                        &device,
                        heap,
                        (0, PixelFormat::RGBA16Float, 64, 64),
                        index,
                    )
                };
                let p = image(FIRST);
                let mut buffers = Buffers::new(name, &device, 2);
                let red = buffers.of(name, &device, &[1., 0., 0., 1.].repeat(64 * 64));
                let init = queue.command_buffer().unwrap();
                write(name, &init, &kernels, &p, &red);
                ran(name, &init);
                let early = (mode != "late").then(|| image(FIRST + 2));
                let before = moves(&device);
                let cb = queue.command_buffer().unwrap();
                // A padded row forces the texture over a buffer to use a separate image.
                let copies = device.counters().metrics().over_copies;
                let copied = (mode == "copy").then(|| {
                    let pitch = 4096u64
                        .next_multiple_of(device.minimum_linear_texture_alignment(format).unwrap());
                    let buffer =
                        buffers.of(name, &device, &vec![0.; pitch as usize * SIDE as usize / 4]);
                    let mut d = TextureDescriptor::new(TextureType::Type2D, format, SIDE, SIDE);
                    d.usage = TextureUsage::RENDER_TARGET;
                    let image = buffer.new_texture(&d, Some(FIRST + 5), 0, pitch).unwrap();
                    assert!(image.copied_shared());
                    (image, buffer, pitch as usize)
                });
                let mut desc = pass(copied.as_ref().map_or(&target, |(image, ..)| image), None);
                desc.depth_attachment.texture = Some(depth());
                desc.depth_attachment.load_action = LoadAction::Clear;
                desc.depth_attachment.clear_depth = 1.;
                desc.depth_attachment.store_action = StoreAction::Store;
                let mut e = cb.render_command_encoder(&desc).unwrap();
                done(name, e.set_render_pipeline_state(&drawn));
                e.set_cull_mode(CullMode::None);
                done(name, e.set_depth_stencil_state(Some(&store)));
                done(name, e.set_fragment_texture(Some(&p.texture), 0));
                if mode == "draw" {
                    done(
                        name,
                        e.use_resource(Resource::Texture(&p.texture), ResourceUsage::READ),
                    );
                }
                done(name, e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                let q = early.unwrap_or_else(|| image(FIRST + 2));
                let stands = &device.core().stands;
                if mode == "begin" {
                    let ends = stands.segment_ends.load(Relaxed);
                    stands.fail_begins.store(1, Relaxed);
                    assert!(matches!(
                        e.use_heap(block.id),
                        Err(Error::Vulkan {
                            call: "vkBeginCommandBuffer",
                            ..
                        })
                    ));
                    assert_eq!(stands.segment_ends.load(Relaxed), ends);
                }
                if mode == "end" {
                    stands.fail_segment_ends.store(1, Relaxed);
                    assert!(matches!(
                        e.use_heap(block.id),
                        Err(Error::Vulkan {
                            call: "vkEndCommandBuffer",
                            ..
                        })
                    ));
                    e.end_encoding();
                    for _ in 0..2 {
                        assert!(matches!(
                            cb.commit(),
                            Err(Error::Vulkan {
                                call: "vkEndCommandBuffer",
                                ..
                            })
                        ));
                    }
                } else {
                    let color = if mode == "draw" {
                        &q.texture
                    } else {
                        done(name, e.use_heap(block.id));
                        &green
                    };
                    done(name, e.set_depth_stencil_state(Some(&equal)));
                    e.set_scissor_rect(crate::ScissorRect {
                        x: u64::from(SIDE / 2),
                        y: 0,
                        width: u64::from(SIDE / 2),
                        height: u64::from(SIDE),
                    });
                    done(name, e.set_fragment_texture(Some(color), 0));
                    done(name, e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                    e.end_encoding();
                    assert_eq!(cb.alias_checks_for_test(), [0, 1], "{name}: {mode}");
                    // Reuse the depth bytes only after the resumed draw loaded them.
                    let mut reuse = RenderPassDescriptor::default();
                    reuse.depth_attachment.texture = Some(depth());
                    reuse.depth_attachment.load_action = LoadAction::Clear;
                    reuse.depth_attachment.store_action = StoreAction::Store;
                    cb.render_command_encoder(&reuse).unwrap().end_encoding();
                    assert_eq!(
                        cb.alias_checks_for_test(),
                        [0, 1, 1],
                        "{name}: {mode} depth"
                    );
                    ran(name, &cb);
                    assert_eq!(moves(&device) - before, 2, "{name}: {mode}");
                    let bytes = if let Some((_, buffer, pitch)) = copied {
                        assert_eq!(
                            device.counters().metrics().over_copies - copies,
                            1,
                            "{name}: copy back"
                        );
                        crate::tests::surface::on_device::bytes_of(&buffer)
                            .chunks(pitch)
                            .flat_map(|row| row[..4 * SIDE as usize].iter().copied())
                            .collect()
                    } else {
                        texels(&target, 4)
                    };
                    assert_eq!(bytes.len(), (SIDE * SIDE * 4) as usize);
                    for (i, &pixel) in bytes.as_chunks::<4>().0.iter().enumerate() {
                        if i % (SIDE as usize) < (SIDE / 2) as usize {
                            assert_eq!(pixel, [255, 0, 0, 255], "{name}: {mode} pixel {i}");
                        } else if mode != "draw" {
                            assert_eq!(pixel, [0, 255, 0, 255], "{name}: {mode} pixel {i}");
                        }
                    }
                }
                drop((cb, init, p, q, red, buffers));
                device.release_block(block).unwrap();
            }
            device.release_block(depth_block).unwrap();
        });
    }
    /// The state of a draw over its target whose fragment reads the texture at its slot, with
    /// `samples` samples.
    fn reading(name: &str, device: &Device, draws: &Library, samples: u32) -> RenderPipelineState {
        let function =
            |f| StageSource::Function(FunctionDescriptor::new(draws.function(f).expect(f)));
        let mut d = RenderPipelineDescriptor::new(function("cover_vertex"));
        d.fragment = Some(function("read_fragment"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        d.raster_sample_count = samples;
        state(name, device, &d)
    }

    /// P at offset 0 of `heap`, red, and Q placed over its bytes, which no command used.
    fn red_under_unused(
        name: &str,
        device: &Device,
        queue: &CommandQueue,
        kernels: &Kernels,
        (heap, buffers): (HeapRange, &mut Buffers),
    ) -> [Placed; 2] {
        let shape = (0, PixelFormat::RGBA16Float, 64, 64);
        let p = place(name, device, heap, shape, FIRST);
        let red = buffers.of(name, device, &[1.0, 0.0, 0.0, 1.0].repeat(64 * 64));
        let cb = queue.command_buffer().expect("a command buffer");
        write(name, &cb, kernels, &p, &red);
        ran(name, &cb);
        [p, place(name, device, heap, shape, FIRST + 2)]
    }

    /// Two draws of `e`, or of `e` and the encoder `next` makes behind it: P over the whole target,
    /// then Q over its right half, `between` before that one.
    fn read_both(
        name: &str,
        mut e: RenderCommandEncoder,
        [p, q]: &[Placed; 2],
        between: impl FnOnce(RenderCommandEncoder) -> RenderCommandEncoder,
    ) {
        done(name, e.set_fragment_texture(Some(&p.texture), 0));
        done(name, e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
        let mut e = between(e);
        e.set_scissor_rect(ScissorRect {
            x: u64::from(TARGET / 2),
            y: 0,
            width: u64::from(TARGET / 2),
            height: u64::from(TARGET),
        });
        done(name, e.set_fragment_texture(Some(&q.texture), 0));
        done(name, e.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
        e.end_encoding();
    }

    /// The left half of `target`, which P's draw alone covered, holds P's red.
    #[track_caller]
    fn holds_red(what: &str, target: &Texture) {
        let held = texels(target, 4);
        for (at, texel) in held.as_chunks::<4>().0.iter().enumerate() {
            if at % (TARGET as usize) < (TARGET / 2) as usize {
                assert_eq!(*texel, [255, 0, 0, 255], "{what}: texel {at}");
            }
        }
    }

    /// What a pass holds over the segment's end a draw's first use of a heap texture makes in it:
    ///
    /// - `counted`: a visibility result mode's count, of draws on both sides of it;
    /// - `resolved`: four `Memoryless` samples, resolved at the pass's end;
    /// - `joined`: the draw of an earlier encoder, whose rendering this one goes on in;
    /// - `copied`: a buffer bound to a draw behind it, which a copy behind the pass writes: the copy
    ///   goes in its place, and not ahead of the segment.
    #[test]
    fn every_device_keeps_a_pass_whole_over_a_first_heap_use() {
        let draws = library(&fixtures_dir().join("examples/heap_draws.ll"));
        let libraries = libraries();
        each_device_in_both_forms(|name, _, device| {
            let kernels = kernels(name, &device, &libraries);
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 4)).expect("a grant");
            let queue = device.new_command_queue(4).expect("a queue");
            let format = PixelFormat::RGBA8Unorm;
            let states = [1, 4].map(|samples| reading(name, &device, &draws, samples));
            for mode in ["counted", "resolved", "joined", "copied"] {
                let what = format!("{name}: {mode}");
                let (block, heap) = private_heap(name, &device);
                let mut buffers = Buffers::new(name, &device, 3);
                let read = red_under_unused(name, &device, &queue, &kernels, (heap, &mut buffers));
                let words = buffers.of(name, &device, &[0.0; 2]);
                let sevens = buffers.of(name, &device, &[7.0; 2]);
                let color = target(&device, format, TextureUsage::RENDER_TARGET);
                let mut d = pass(&color, None);
                if mode == "counted" {
                    d.visibility_result_buffer = Some(words.clone());
                }
                if mode == "resolved" {
                    let mut held = TextureDescriptor::new(
                        TextureType::Type2DMultisample,
                        format,
                        TARGET,
                        TARGET,
                    );
                    held.sample_count = 4;
                    held.usage = TextureUsage::RENDER_TARGET;
                    held.storage_mode = StorageMode::Memoryless;
                    let held = device.new_texture_for_views(&held).expect("four samples");
                    let attached = &mut d.color_attachments[0];
                    attached.texture = Some(held);
                    attached.store_action = StoreAction::MultisampleResolve;
                    attached.resolve_texture = Some(color.clone());
                }
                let before = device.counters().metrics();
                let cb = queue.command_buffer().expect("a command buffer");
                let encoder = |d: &RenderPassDescriptor| {
                    let mut e = cb.render_command_encoder(d).expect("a render encoder");
                    let drawn = &states[usize::from(mode == "resolved")];
                    done(name, e.set_render_pipeline_state(drawn));
                    e.set_cull_mode(CullMode::None);
                    e
                };
                let mut first = encoder(&d);
                if mode == "counted" {
                    let counting = VisibilityResultMode::Counting;
                    done(name, first.set_visibility_result_mode(counting, 0));
                }
                read_both(name, first, &read, |mut e| match mode {
                    "joined" => {
                        e.end_encoding();
                        d.color_attachments[0].load_action = LoadAction::Load;
                        encoder(&d)
                    }
                    "copied" => {
                        done(name, e.set_fragment_buffer(Some(&words), 0, 0));
                        e
                    }
                    _ => e,
                });
                assert_eq!(cb.alias_checks_for_test(), [0, 1], "{what}: the checks");
                if mode == "copied" {
                    let mut blit = cb.blit_command_encoder().expect("a blit encoder");
                    done(
                        name,
                        blit.copy_from_buffer_to_buffer(&sevens, 0, &words, 0, 8),
                    );
                    blit.end_encoding();
                }
                ran(name, &cb);
                let after = device.counters().metrics();
                assert_eq!(
                    [
                        after.rendering_interrupts - before.rendering_interrupts,
                        after.renderings_joined - before.renderings_joined,
                        after.copies_ahead - before.copies_ahead,
                    ],
                    [1, u64::from(mode == "joined"), 0],
                    "{what}: interruptions, renderings joined and copies ahead"
                );
                holds_red(&what, &color);
                let words = floats(&words);
                match mode {
                    // The whole target, and half of it.
                    "counted" => assert_eq!(words[0].to_bits(), 3 * TARGET * TARGET / 2, "{what}"),
                    "copied" => assert_eq!(words, [7.0; 2], "{what}"),
                    _ => assert_eq!(words, [0.0; 2], "{what}"),
                }
                drop((cb, d, read, buffers));
                (device.release_block(block)).unwrap_or_else(|error| panic!("{what}: {error}"));
            }
        });
    }
    /// The samples of a transient resolve over a first heap use, without the feedback loop: the
    /// draws before it, a secondary command buffer's, run in a render pass that stores the samples,
    /// and the ones behind it in a pass that loads them.
    #[test]
    fn a_transient_resolve_keeps_its_samples_over_a_first_heap_use() {
        use crate::render_pass::log_begins;
        use crate::tests::transient_resolve::{black, each, resolving, samples};
        let draws = library(&fixtures_dir().join("examples/heap_draws.ll"));
        let libraries = libraries();
        each(|name, device| {
            let kernels = kernels(name, &device, &libraries);
            let _grant = (device.grant_indices(IndexClass::Texture, FIRST, 4)).expect("a grant");
            let queue = device.new_command_queue(4).expect("a queue");
            let format = PixelFormat::RGBA8Unorm;
            let drawn = reading(name, &device, &draws, 4);
            let (block, heap) = private_heap(name, &device);
            let mut buffers = Buffers::new(name, &device, 1);
            let read = red_under_unused(name, &device, &queue, &kernels, (heap, &mut buffers));
            let source = samples(&device, format, StorageMode::Memoryless);
            let color = target(&device, format, TextureUsage::RENDER_TARGET);
            let mut d = RenderPassDescriptor::default();
            resolving(&mut d, 0, (&source, &color), black());
            let cb = queue.command_buffer().expect("a command buffer");
            log_begins();
            let mut e = cb.render_command_encoder(&d).expect("a render encoder");
            done(name, e.set_render_pipeline_state(&drawn));
            e.set_cull_mode(CullMode::None);
            read_both(name, e, &read, |e| e);
            assert_eq!(
                device.core().render_passes.begins(),
                [
                    "secondary clear/store any/store",
                    "inline load/store any/store"
                ],
                "{name}"
            );
            assert_eq!(cb.alias_checks_for_test(), [0, 1], "{name}: the checks");
            ran(name, &cb);
            holds_red(name, &color);
            drop((cb, d, source, read, buffers));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }
}
