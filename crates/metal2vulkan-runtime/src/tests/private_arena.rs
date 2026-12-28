//! The private arena (`crate::arena`), under a device cfg on every device of the cfg's kind: an
//! owned synthetic kernel, `arena`, keeps a private array of `N` words past the translator's
//! floor, fills it with `31 gid + i` and folds it back read at `(7 j + gid) mod N` as
//! `s = 3 s + a[k]`, so each thread's answer depends on every word of its own slot in an order no
//! other slot's words reproduce. Its thread's index is its threadgroup's position times 64 plus
//! its position in it, so it observes its threadgroups and runs in Metal's: a kernel that reads
//! only its position in the grid may run in workgroups of the runtime's own shape, whose pieces
//! differ.
//!
//! It runs at 7176 words (28,704 bytes a thread), 9216 (36 KiB) and 51,200 (200 KiB), over 8
//! threadgroups of 64, under the device's own budget and under a budget of a test's
//! (`Stands::arena_budget`) that splits the dispatch: two threadgroups a piece at 28,704 bytes, four
//! at 36 KiB and one at 200 KiB. The device's own budget splits a dispatch too where its slots
//! pass it, into the pieces that budget holds. Every answer is the CPU's. The counts show the
//! path: one arena dispatch each, its pieces, a barrier before each piece but the first in a
//! block the dispatch took new, and none for a kernel without an arena, whose dispatches beside
//! it add no barrier.
//!
//! Another runs its threadgroups counted in a buffer, which its workgroups share out in rounds.
//!
//! Another runs it as commands of an indirect command buffer, which share their threadgroups out so
//! too, one command after another on the same slots.
//!
//! Another takes a new arena block while the consumer's map hook (`BlockMappings::map`)
//! holds the dispatching thread, and checks that a dispatch on another thread goes on.
//!
//! On the host alone: the starts of a split grid's pieces (`encoder::next_piece`), how many there
//! are, and the grid of more than one dispatch records (`encoder::pieces`).

/// The pieces of a grid start where three nested loops over its axes, x innermost, step to, each
/// once, for grids and limits up to 5 an axis, and at the end of 32 bits.
#[test]
fn a_split_grid_s_pieces_start_a_limit_apart_along_x_then_y_then_z() {
    let starts = |limit, groups| {
        std::iter::successors(Some([0; 3]), move |&base| {
            crate::encoder::next_piece(base, limit, groups)
        })
    };
    let shapes = || (0..125u32).map(|k| [k % 5 + 1, k / 5 % 5 + 1, k / 25 + 1]);
    for groups in shapes() {
        for limit in shapes() {
            let along = |axis: usize| (0..groups[axis]).step_by(limit[axis] as usize);
            let nested: Vec<[u32; 3]> = along(2)
                .flat_map(|z| along(1).flat_map(move |y| along(0).map(move |x| [x, y, z])))
                .collect();
            assert!(
                starts(limit, groups).eq(nested),
                "{groups:?} in pieces of {limit:?}"
            );
        }
    }
    let half = 1 << 31;
    assert!(starts([half; 3], [u32::MAX, 1, 1]).eq([[0; 3], [half, 0, 0]]));
}

/// A grid within the device's group counts is one piece, one past them as many as the starts
/// above, and a grid of more than 2^20 is refused, so no call records without a bound: one of
/// 32-bit counts along two axes is 4.3 billion pieces where the device takes 65,535 along each.
#[test]
fn a_grid_of_more_pieces_than_one_call_records_is_refused() {
    use crate::encoder::pieces;
    use crate::error::{Error, Limit};
    const WIDE: [u32; 3] = [u32::MAX, 65_535, 65_535];
    for (groups, limit, count) in [
        ([65_535; 3], WIDE, 1),
        ([1, 65_536, 1], WIDE, 2),
        // Every count along one axis, at the least count Vulkan lets a device take.
        ([u32::MAX, 1, 1], [65_535; 3], 65_537),
        ([5, 4, 3], [2, 4, 1], 9),
        ([1 << 10, 1 << 10, 1], [1; 3], 1 << 20),
    ] {
        match pieces(groups, limit) {
            Ok(got) => assert_eq!(got, count, "{groups:?} at {limit:?}"),
            Err(error) => panic!("{groups:?} at {limit:?}: {error}"),
        }
    }
    for (groups, limit, count) in [
        ([1, u32::MAX, u32::MAX], WIDE, 65_537 * 65_537),
        ([(1 << 20) + 1, 1, 1], [1; 3], (1 << 20) + 1),
        ([u32::MAX; 3], [1; 3], u64::MAX),
    ] {
        match pieces(groups, limit) {
            Err(Error::Limit(limit)) => assert_eq!(
                limit,
                Limit::DispatchPieces {
                    groups,
                    pieces: count,
                    max: 1 << 20
                }
            ),
            other => panic!("{groups:?} at {limit:?}: {other:?}"),
        }
    }
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
pub(crate) mod on_device {
    use crate::device::lock;
    use crate::tests::command::on_device::{each_device, each_device_with, ran, PATIENCE};
    use crate::tests::draw::on_device::{first_words, write};
    use crate::{
        AllocationId, AllocationInfo, BlockMappings, Buffer, CommandBuffer, CommandQueue,
        ComputePipelineDescriptor, ComputePipelineState, Device, DeviceOptions, Dispatch,
        DispatchType, FunctionDescriptor, IndirectCommandBufferDescriptor, IndirectCommandType,
        Library, MemoryClass, Resource, ResourceUsage, StageSource,
    };
    use metal2vulkan_devtools::llvm_assemble_text;
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering::Relaxed;
    use std::sync::{mpsc, Arc, Mutex};
    use std::thread;
    use std::time::Duration;

    /// Threadgroups of a dispatch, and threads of each.
    const GROUPS: u32 = 8;
    const THREADS: u32 = 64;

    /// The kernel `arena` of `n` private words and the kernel `plain`, which writes its thread's
    /// index and keeps no private memory.
    fn module(n: u32) -> String {
        let threads = THREADS;
        format!(
            r#"; Owned synthetic kernels: a private array of {n} words, and none.
source_filename = "private_arena.metal"

define void @arena(ptr addrspace(1) %out, i32 %tg, i32 %tid) {{
entry:
  %a = alloca [{n} x i32], align 4
  %first = mul i32 %tg, {threads}
  %gid = add i32 %first, %tid
  %m = mul i32 %gid, 31
  br label %fill
fill:
  %i = phi i32 [ 0, %entry ], [ %i1, %fill ]
  %v = add i32 %m, %i
  %p = getelementptr inbounds [{n} x i32], ptr %a, i32 0, i32 %i
  store i32 %v, ptr %p, align 4
  %i1 = add i32 %i, 1
  %more = icmp ult i32 %i1, {n}
  br i1 %more, label %fill, label %read
read:
  %j = phi i32 [ 0, %fill ], [ %j1, %read ]
  %s = phi i32 [ 0, %fill ], [ %s1, %read ]
  %j7 = mul i32 %j, 7
  %k0 = add i32 %j7, %gid
  %k = urem i32 %k0, {n}
  %q = getelementptr inbounds [{n} x i32], ptr %a, i32 0, i32 %k
  %x = load i32, ptr %q, align 4
  %s3 = mul i32 %s, 3
  %s1 = add i32 %s3, %x
  %j1 = add i32 %j, 1
  %again = icmp ult i32 %j1, {n}
  br i1 %again, label %read, label %done
done:
  %g = zext i32 %gid to i64
  %o = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %g
  store i32 %s1, ptr addrspace(1) %o, align 4
  ret void
}}

define void @plain(ptr addrspace(1) %out, i32 %gid) {{
entry:
  %g = zext i32 %gid to i64
  %o = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %g
  store i32 %gid, ptr addrspace(1) %o, align 4
  ret void
}}

!air.kernel = !{{!0, !3}}
!0 = !{{ptr @arena, !1, !4}}
!3 = !{{ptr @plain, !1, !2}}
!1 = !{{}}
!2 = !{{!10, !12}}
!4 = !{{!10, !13, !14}}
!10 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}}
!12 = !{{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}}
!13 = !{{i32 1, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tg"}}
!14 = !{{i32 2, !"air.thread_position_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}}
"#
        )
    }

    /// What thread `gid` of `arena` of `n` words writes.
    fn reference(n: u32, gid: u32) -> u32 {
        let a: Vec<u32> = (0..n)
            .map(|i| gid.wrapping_mul(31).wrapping_add(i))
            .collect();
        (0..n).fold(0u32, |s, j| {
            let k = (j.wrapping_mul(7).wrapping_add(gid)) % n;
            s.wrapping_mul(3).wrapping_add(a[k as usize])
        })
    }

    /// The state of kernel `entry` of `library` on `device`.
    pub(crate) fn state(
        name: &str,
        device: &Device,
        library: &Library,
        entry: &str,
    ) -> ComputePipelineState {
        let function = library.function(entry).expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        (device.new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
            .unwrap_or_else(|error| panic!("{name}: {entry}: {error}"))
    }

    /// The barriers of one command buffer that dispatches `kernels` in turn, one encoder, each into
    /// its own of `outs`.
    fn barriers(
        name: &str,
        device: &Device,
        kernels: &[&ComputePipelineState],
        outs: &[Buffer],
    ) -> (u64, crate::Metrics) {
        let counters = device.counters();
        let before = counters.metrics();
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        for (kernel, out) in kernels.iter().zip(outs) {
            encoder.set_compute_pipeline_state(kernel).expect("a state");
            encoder.set_buffer(Some(out), 0, 0).expect("out");
            (encoder.dispatch_threadgroups([GROUPS, 1, 1], [THREADS, 1, 1]))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
        }
        encoder.end_encoding();
        ran(name, &command_buffer);
        let after = counters.metrics();
        (after.barriers - before.barriers, after)
    }

    #[test]
    fn every_device_holds_private_memory_past_the_floor_in_its_arena_split_or_whole() {
        let threads = (GROUPS * THREADS) as usize;
        for n in [7176u32, 9216, 51_200] {
            let bitcode = llvm_assemble_text(&module(n));
            let library = Library::from_air(&bitcode).expect("the library");
            let want: Vec<u32> = (0..threads as u32).map(|gid| reference(n, gid)).collect();
            let slot = u64::from(4 * n);
            let group = u64::from(THREADS) * slot;
            // The pieces of a dispatch under `budget`: as many whole threadgroups a piece as its
            // slots hold, at least one.
            let pieces_under = |budget: u64| {
                u64::from(GROUPS).div_ceil((budget / group).clamp(1, u64::from(GROUPS)))
            };
            // A budget of two threadgroups' slots at 28,704 bytes, four at 36 KiB, one at 200 KiB.
            let per_piece = match n {
                7176 => 2,
                9216 => 4,
                _ => 1,
            };
            let small = per_piece * group;
            each_device(|name, _, device| {
                let arena = state(name, &device, &library, "arena");
                let plain = state(name, &device, &library, "plain");
                let block = (device.take_block(MemoryClass::Shared, 1 << 20)).expect("a block");
                let outs: Vec<Buffer> = (0..4)
                    .map(|k| {
                        (device.new_buffer(block.id, 4096 * k, 4096, Some(0))).expect("a buffer")
                    })
                    .collect();
                // Kernels without an arena: four dispatches into four buffers take the barriers one
                // does, no more.
                let (one, _) = barriers(name, &device, &[&plain], &outs[..1]);
                let (four, _) = barriers(name, &device, &[&plain, &plain, &plain, &plain], &outs);
                assert_eq!(
                    four, one,
                    "{name}: dispatches without an arena add no barrier"
                );
                for budget in [0, small] {
                    device.core().stands.arena_budget.store(budget, Relaxed);
                    let pieces = pieces_under(device.core().arena_budget());
                    if budget != 0 {
                        assert_eq!(pieces, u64::from(GROUPS) / per_piece, "{name}");
                    }
                    let counters = device.counters();
                    let before = counters.metrics();
                    let kernels = [&plain, &arena, &arena, &plain];
                    let (barriers, after) = barriers(name, &device, &kernels, &outs);
                    let what =
                        format!("{name}: {n} words, budget {}", device.core().arena_budget());
                    for k in [1, 2] {
                        assert_eq!(
                            first_words(&outs[k], threads),
                            want,
                            "{what}: arena dispatch {k}"
                        );
                    }
                    assert_eq!(
                        after.private_arena_dispatches - before.private_arena_dispatches,
                        2,
                        "{what}"
                    );
                    assert_eq!(
                        after.private_arena_pieces - before.private_arena_pieces,
                        2 * pieces,
                        "{what}"
                    );
                    // The first dispatch takes a block where none a command buffer keeps holds its
                    // slots; the second reaches the first's.
                    let taken = after.private_arena_blocks - before.private_arena_blocks;
                    assert!(taken <= 1, "{what}: {taken} blocks");
                    let ordered = 2 * pieces - taken;
                    assert_eq!(barriers, one + ordered, "{what}: barriers");
                    // Each counted in its source, the arena's pieces.
                    let pieced =
                        after.dispatch_arena_piece_barriers - before.dispatch_arena_piece_barriers;
                    assert_eq!(pieced, ordered, "{what}: barriers before arena pieces");
                    println!(
                        "{what}: {pieces} pieces a dispatch, {taken} block taken, {ordered} \
                         barriers before arena pieces"
                    );
                }
                device.core().stands.arena_budget.store(0, Relaxed);
                drop((arena, plain, outs));
                (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            });
        }
    }

    /// A dispatch split into pieces stays in the hazard sets past the barriers before its pieces:
    /// in a serial encoder, `plain` after an arena dispatch of 7176 words split into four pieces,
    /// both over one buffer, takes a barrier for its dependency on the arena dispatch's write
    /// (`Metrics::dispatch_after_write_barriers`), and writes its own words over the arena's. The
    /// barriers before the pieces order the pieces among themselves; one that started the sets
    /// again would leave `plain` after the write with no barrier. Lavapipe runs dispatches one
    /// after another, so the values cannot show the order; the count by source does.
    #[test]
    fn every_device_orders_a_dispatch_after_an_arena_dispatch_s_pieces() {
        let n = 7176;
        let bitcode = llvm_assemble_text(&module(n));
        let library = Library::from_air(&bitcode).expect("the library");
        // Two threadgroups' slots a piece: four pieces.
        let small = 2 * u64::from(THREADS) * u64::from(4 * n);
        each_device(|name, _, device| {
            let arena = state(name, &device, &library, "arena");
            let plain = state(name, &device, &library, "plain");
            let block = (device.take_block(MemoryClass::Shared, 1 << 20)).expect("a block");
            let out = (device.new_buffer(block.id, 0, 4096, Some(0))).expect("a buffer");
            device.core().stands.arena_budget.store(small, Relaxed);
            let before = device.counters().metrics();
            let (_, after) = barriers(
                name,
                &device,
                &[&arena, &plain],
                &[out.clone(), out.clone()],
            );
            device.core().stands.arena_budget.store(0, Relaxed);
            let pieces = after.private_arena_pieces - before.private_arena_pieces;
            assert_eq!(pieces, 4, "{name}: the arena dispatch's pieces");
            let ordered =
                after.dispatch_after_write_barriers - before.dispatch_after_write_barriers;
            assert_eq!(
                ordered, 1,
                "{name}: the barrier between the arena dispatch and plain, its dependency"
            );
            let threads = GROUPS * THREADS;
            let own: Vec<u32> = (0..threads).collect();
            assert_eq!(
                first_words(&out, threads as usize),
                own,
                "{name}: plain's words last"
            );
            drop((arena, plain, out));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// An indirect dispatch of `arena` runs the threadgroups its buffer counts, whose number the
    /// runtime never reads: 8 of them, a count of 0, and 1 by 2 by 3 that a dispatch before it in
    /// the encoder writes, each 4 bytes into its buffer, in one piece of the arena, of as many
    /// workgroups as 256 MiB hold and, under a budget of one threadgroup's slots, of one, which
    /// runs them all in rounds.
    #[test]
    fn every_device_runs_an_arena_kernel_whose_threadgroups_a_buffer_counts() {
        let threads = (GROUPS * THREADS) as usize;
        for n in [7176u32, 51_200] {
            let bitcode = llvm_assemble_text(&module(n));
            let library = Library::from_air(&bitcode).expect("the library");
            let want: Vec<u32> = (0..threads as u32).map(|gid| reference(n, gid)).collect();
            let group = u64::from(THREADS) * u64::from(4 * n);
            each_device(|name, _, device| {
                let arena = state(name, &device, &library, "arena");
                let plain = state(name, &device, &library, "plain");
                let block = (device.take_block(MemoryClass::Shared, 1 << 20)).expect("a block");
                let buffer = |at: u64| {
                    (device.new_buffer(block.id, 4096 * at, 4096, Some(0))).expect("a buffer")
                };
                let put = |buffer: &Buffer, words: &[u32]| {
                    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
                    write(buffer, &bytes);
                };
                let outs: Vec<Buffer> = (0..3).map(buffer).collect();
                let (host, none, gpu) = (buffer(3), buffer(4), buffer(5));
                put(&host, &[u32::MAX, GROUPS, 1, 1]);
                put(&none, &[u32::MAX, GROUPS, 0, 1]);
                for budget in [0, group] {
                    for out in &outs {
                        put(out, &[0xEEEE_EEEE; 1024]);
                    }
                    put(&gpu, &[0; 64]);
                    device.core().stands.arena_budget.store(budget, Relaxed);
                    let what =
                        format!("{name}: {n} words, budget {}", device.core().arena_budget());
                    let before = device.counters().metrics();
                    let queue = device.new_command_queue(1).expect("a queue");
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut encoder = (command_buffer
                        .compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                    // Its words are the threads' indices: 1, 2 and 3 from its second.
                    encoder.set_compute_pipeline_state(&plain).expect("a state");
                    encoder.set_buffer(Some(&gpu), 0, 0).expect("the counts");
                    (encoder.dispatch_threadgroups([1, 1, 1], [THREADS, 1, 1]))
                        .unwrap_or_else(|error| panic!("{what}: {error}"));
                    encoder.set_compute_pipeline_state(&arena).expect("a state");
                    for (counts, out) in [&host, &none, &gpu].into_iter().zip(&outs) {
                        encoder.set_buffer(Some(out), 0, 0).expect("out");
                        (encoder.dispatch_threadgroups_with_indirect_buffer(
                            counts,
                            4,
                            [THREADS, 1, 1],
                        ))
                        .unwrap_or_else(|error| panic!("{what}: {error}"));
                    }
                    encoder.end_encoding();
                    ran(&what, &command_buffer);
                    let after = device.counters().metrics();
                    let pieces = after.private_arena_pieces - before.private_arena_pieces;
                    assert_eq!(pieces, 3, "{what}: a piece a dispatch");
                    let untouched = [0xEEEE_EEEE; 1024];
                    assert_eq!(
                        first_words(&outs[0], threads),
                        want,
                        "{what}: 8 threadgroups"
                    );
                    assert_eq!(first_words(&outs[1], 1024), untouched, "{what}: none");
                    // The kernel reads its position along x alone: the six write one threadgroup's
                    // words.
                    let one = THREADS as usize;
                    let got = first_words(&outs[2], 1024);
                    assert_eq!(
                        got[..one],
                        want[..one],
                        "{what}: the counts a dispatch wrote"
                    );
                    assert_eq!(got[one..], untouched[one..], "{what}: past them");
                    println!("{what}: three dispatches counted in buffers, a piece each");
                }
                device.core().stands.arena_budget.store(0, Relaxed);
                drop((arena, plain, outs, host, none, gpu));
                (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            });
        }
    }

    /// The rounds are in the pipelines of the dispatches that need them alone: a program that only
    /// dispatches `arena` directly makes one `VkPipeline`, and its first indirect dispatch one
    /// more, the key of which `prepare_dispatch` makes ahead, so the dispatch waits for none. A
    /// state for commands that declares its threadgroup size makes its commands' with its own in
    /// `finish_pipeline`, so their first execution waits for none.
    #[test]
    fn every_device_makes_an_arena_kernel_s_rounds_where_the_gpu_counts_alone() {
        const N: u32 = 7176;
        const SIZE: [u32; 3] = [THREADS, 1, 1];
        let threads = (GROUPS * THREADS) as usize;
        let library = Library::from_air(&llvm_assemble_text(&module(N))).expect("the library");
        let want: Vec<u32> = (0..threads as u32).map(|gid| reference(N, gid)).collect();
        each_device(|name, _, device| {
            let counters = device.counters();
            let waits = || {
                let metrics = counters.metrics();
                metrics.first_use_own_waits + metrics.first_use_unfinished_waits
            };
            let arena = state(name, &device, &library, "arena");
            let block = (device.take_block(MemoryClass::Shared, 1 << 20)).expect("a block");
            let buffer = |at: u64| {
                (device.new_buffer(block.id, 4096 * at, 4096, Some(0))).expect("a buffer")
            };
            let (out, counts) = (buffer(0), buffer(1));
            write(&counts, &[GROUPS, 1, 1].map(u32::to_le_bytes).concat());
            let queue = device.new_command_queue(4).expect("a queue");
            let run = |what: &str, encode: &dyn Fn(&mut crate::ComputeCommandEncoder)| {
                write(&out, &[0xee; 4096]);
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                encode(&mut encoder);
                encoder.end_encoding();
                ran(what, &command_buffer);
                assert_eq!(first_words(&out, threads), want, "{name}: {what}");
            };
            let before = counters.gauges().kernel_variants;
            for turn in 0..2 {
                run(&format!("direct {turn}"), &|encoder| {
                    encoder.set_compute_pipeline_state(&arena).expect("a state");
                    encoder.set_buffer(Some(&out), 0, 0).expect("out");
                    (encoder.dispatch_threadgroups([GROUPS, 1, 1], SIZE)).expect("a dispatch");
                });
            }
            let made = || counters.gauges().kernel_variants - before;
            assert_eq!(made(), 1, "{name}: direct dispatches make one pipeline");
            let key =
                |dispatch| (arena.dispatch_variant(dispatch, SIZE, &[], [1, 1])).expect("a key");
            let direct = key(Dispatch::Threadgroups([GROUPS, 1, 1]));
            assert!(direct.1, "{name}: the direct dispatch's pipeline is made");
            let indirect = key(Dispatch::Indirect);
            assert_ne!(
                direct.0, indirect.0,
                "{name}: an indirect dispatch's is another"
            );
            assert!(!indirect.1, "{name}: which no direct one makes");
            (arena.prepare_dispatch(Dispatch::Indirect, SIZE, &[], [1, 1])).expect("made ahead");
            assert_eq!(made(), 2, "{name}: made ahead");
            let waited = waits();
            run("indirect", &|encoder| {
                encoder.set_compute_pipeline_state(&arena).expect("a state");
                encoder.set_buffer(Some(&out), 0, 0).expect("out");
                (encoder.dispatch_threadgroups_with_indirect_buffer(&counts, 0, SIZE))
                    .expect("a dispatch");
            });
            assert_eq!(
                waits() - waited,
                0,
                "{name}: the indirect dispatch waits for none"
            );
            assert_eq!(made(), 2, "{name}: and makes none");
            let mut d = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(library.function("arena").expect("the kernel")),
            ));
            d.support_indirect_command_buffers = true;
            d.required_threads_per_threadgroup = Some(SIZE);
            let for_commands = device
                .new_compute_pipeline_state(&d, crate::tests::no_constexpr_samplers)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            for_commands.finish_pipeline().expect("finished");
            let mut d = IndirectCommandBufferDescriptor::new();
            d.command_types = IndirectCommandType::CONCURRENT_DISPATCH;
            d.max_kernel_buffer_bind_count = 1;
            let commands = (device.new_indirect_command_buffer(&d, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let command = commands.indirect_compute_command(0).expect("a command");
            (command.set_compute_pipeline_state(&for_commands)).expect("a state");
            (command.set_kernel_buffer(Some(&out), 0, 0)).expect("out");
            (command.concurrent_dispatch_threadgroups([GROUPS, 1, 1], SIZE)).expect("a command");
            let waited = waits();
            run("a command", &|encoder| {
                (encoder.use_resource(Resource::Buffer(&out), ResourceUsage::WRITE))
                    .expect("a declaration");
                (encoder.execute_commands_in_buffer(&commands, 0..1)).expect("an execution");
            });
            assert_eq!(waits() - waited, 0, "{name}: the command waits for none");
            println!("{name}: one pipeline for direct dispatches, one for the counted ones");
            drop((arena, for_commands, command, commands, out, counts));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }

    /// Commands of an indirect command buffer run `arena`, and the kernel made of it that reads its
    /// thread's position in the grid alone, which may run in tiles of its grid: 8 threadgroups, 100
    /// threads, whose second threadgroup is partial, a command never encoded, and 1 threadgroup.
    /// Each encoded one is a piece of the arena, of as many workgroups as 256 MiB hold and, under a
    /// budget of one threadgroup's slots, of one or a few, and an execution of a range a buffer
    /// holds runs them alike.
    #[test]
    fn every_device_runs_commands_of_an_arena_kernel() {
        const N: u32 = 7176;
        const COUNTS: [u32; 4] = [GROUPS * THREADS, 100, 0, THREADS];
        let sized = module(N);
        let mut tiled = sized.clone();
        for (from, to) in [
            (
                "ptr addrspace(1) %out, i32 %tg, i32 %tid",
                "ptr addrspace(1) %out, i32 %gid",
            ),
            (
                "  %first = mul i32 %tg, 64\n  %gid = add i32 %first, %tid\n",
                "",
            ),
            ("!4 = !{!10, !13, !14}", "!4 = !{!10, !12}"),
        ] {
            assert_eq!(tiled.matches(from).count(), 1, "{from}");
            tiled = tiled.replace(from, to);
        }
        for (kind, text) in [("its threadgroups", sized), ("its grid", tiled)] {
            let library = Library::from_air(&llvm_assemble_text(&text)).expect("the library");
            let group = u64::from(THREADS) * u64::from(4 * N);
            each_device(|name, _, device| {
                let function = library.function("arena").expect("the kernel");
                let mut d = ComputePipelineDescriptor::new(StageSource::Function(
                    FunctionDescriptor::new(function),
                ));
                d.support_indirect_command_buffers = true;
                let arena = device
                    .new_compute_pipeline_state(&d, crate::tests::no_constexpr_samplers)
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let block = (device.take_block(MemoryClass::Shared, 1 << 20)).expect("a block");
                let buffer = |at: u64| {
                    (device.new_buffer(block.id, 4096 * at, 4096, Some(0))).expect("a buffer")
                };
                let outs: Vec<Buffer> = (0..4).map(buffer).collect();
                let range = buffer(4);
                write(&range, &[0u32, 4].map(u32::to_le_bytes).concat());
                let mut d = IndirectCommandBufferDescriptor::new();
                d.command_types = IndirectCommandType::CONCURRENT_DISPATCH
                    | IndirectCommandType::CONCURRENT_DISPATCH_THREADS;
                d.max_kernel_buffer_bind_count = 1;
                let commands = (device.new_indirect_command_buffer(&d, 4))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                for (at, &threads) in (0..).zip(&COUNTS).filter(|(_, &threads)| threads != 0) {
                    let command = commands.indirect_compute_command(at).expect("a command");
                    (command.set_compute_pipeline_state(&arena)).expect("a state");
                    (command.set_kernel_buffer(Some(&outs[at as usize]), 0, 0)).expect("out");
                    let size = [THREADS, 1, 1];
                    match threads % THREADS {
                        0 => command
                            .concurrent_dispatch_threadgroups([threads / THREADS, 1, 1], size),
                        _ => command.concurrent_dispatch_threads([threads, 1, 1], size),
                    }
                    .unwrap_or_else(|error| panic!("{name}: command {at}: {error}"));
                }
                for (budget, held) in [(0, false), (group, false), (group, true)] {
                    for out in &outs {
                        write(out, &[0xee; 4096]);
                    }
                    device.core().stands.arena_budget.store(budget, Relaxed);
                    let what = format!(
                        "{name}: {kind}, budget {}, a range a buffer holds {held}",
                        device.core().arena_budget()
                    );
                    let before = device.counters().metrics().private_arena_pieces;
                    let queue = device.new_command_queue(1).expect("a queue");
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut encoder = (command_buffer
                        .compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                    for out in &outs {
                        (encoder.use_resource(Resource::Buffer(out), ResourceUsage::WRITE))
                            .expect("a declaration");
                    }
                    match held {
                        true => encoder.execute_commands_in_buffer_with_range(&commands, &range, 0),
                        false => encoder.execute_commands_in_buffer(&commands, 0..4),
                    }
                    .unwrap_or_else(|error| panic!("{what}: {error}"));
                    encoder.end_encoding();
                    ran(&what, &command_buffer);
                    let pieces = device.counters().metrics().private_arena_pieces - before;
                    assert_eq!(pieces, 3, "{what}: a piece a command encoded");
                    for (out, threads) in outs.iter().zip(COUNTS) {
                        let want: Vec<u32> = (0..1024)
                            .map(|gid| match gid < threads {
                                true => reference(N, gid),
                                false => 0xeeee_eeee,
                            })
                            .collect();
                        assert_eq!(first_words(out, 1024), want, "{what}: {threads} threads");
                    }
                    println!("{what}: the commands ran, a piece each");
                }
                device.core().stands.arena_budget.store(0, Relaxed);
                drop((arena, commands, outs, range));
                (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
            });
        }
    }

    /// The words of the race's kernel, 36 KiB a thread: the dispatch of [`GROUPS`] threadgroups
    /// takes 18 MiB of slots, a block of [`NEW_BLOCK`] bytes.
    const RACE_WORDS: u32 = 9216;
    /// The new arena block's length: 18 MiB rounded up to a power of two, past the pool's 16 MiB
    /// allocations, so no free range holds it and its take makes an allocation of its own on the
    /// dispatching thread, where the consumer's map hook runs.
    const NEW_BLOCK: u64 = 32 << 20;
    /// The arena budget of the race, past the new block, so the dispatch takes it whole on every
    /// device.
    const RACE_BUDGET: u64 = 64 << 20;
    /// How long the hook waits for the other thread's dispatch to return.
    const HOOK_WAIT: Duration = Duration::from_secs(10);

    /// The consumer's map hook of the race. Armed by a thread, its first map on that thread of a
    /// Private allocation of at least [`NEW_BLOCK`] bytes says so on `inside` and waits up to
    /// [`HOOK_WAIT`] for `returned`; it accepts every map.
    #[derive(Default)]
    struct Racing {
        armed: Mutex<Option<Armed>>,
        /// The armed map ran.
        ran: AtomicBool,
        /// The armed map's wait ended at [`HOOK_WAIT`] with nothing returned.
        waited_out: AtomicBool,
    }

    struct Armed {
        thread: thread::ThreadId,
        inside: mpsc::Sender<()>,
        returned: mpsc::Receiver<()>,
    }

    impl Racing {
        /// Arms the hook for this thread's next map of a new arena block.
        fn arm(&self, inside: mpsc::Sender<()>, returned: mpsc::Receiver<()>) {
            self.ran.store(false, Relaxed);
            self.waited_out.store(false, Relaxed);
            let thread = thread::current().id();
            *lock(&self.armed) = Some(Armed {
                thread,
                inside,
                returned,
            });
        }
    }

    impl BlockMappings for Racing {
        fn map(&self, allocation: &AllocationInfo) -> bool {
            let here = thread::current().id();
            let armed = {
                let mut slot = lock(&self.armed);
                let ours = slot.as_ref().is_some_and(|armed| armed.thread == here)
                    && allocation.class == MemoryClass::Private
                    && allocation.len >= NEW_BLOCK;
                match ours {
                    true => slot.take(),
                    false => None,
                }
            };
            if let Some(armed) = armed {
                self.ran.store(true, Relaxed);
                let _ = armed.inside.send(());
                if armed.returned.recv_timeout(HOOK_WAIT).is_err() {
                    self.waited_out.store(true, Relaxed);
                }
            }
            true
        }

        fn unmap(&self, _: AllocationId) {}
    }

    /// The arena's take runs off the arena's lock (`crate::arena::take`). Thread A dispatches the
    /// kernel of 36 KiB a thread over 8 threadgroups, whose new block of 32 MiB no free range of
    /// the pool holds, so the take makes an allocation on thread A and the consumer's map hook
    /// runs there; the hook waits, up to 10 s, for thread B's dispatch of the same kernel over one
    /// threadgroup, which takes an arena block too, to return. With the arena's lock held across
    /// the take, B's dispatch waits for that lock and the hook waits out its 10 s; off the lock, B
    /// returns first. Both command buffers then complete with the CPU's answers.
    #[test]
    fn every_device_takes_a_new_arena_block_off_the_arena_s_lock() {
        let n = RACE_WORDS;
        let bitcode = llvm_assemble_text(&module(n));
        let library = Library::from_air(&bitcode).expect("the library");
        let hook = Arc::new(Racing::default());
        let options = || DeviceOptions {
            block_mappings: Some(Arc::clone(&hook) as Arc<dyn BlockMappings>),
            ..DeviceOptions::default()
        };
        each_device_with(options, |name, _, device| {
            let arena = state(name, &device, &library, "arena");
            let block = (device.take_block(MemoryClass::Shared, 1 << 20)).expect("a block");
            let outs: Vec<Buffer> = (0..2)
                .map(|k| (device.new_buffer(block.id, 4096 * k, 4096, Some(0))).expect("a buffer"))
                .collect();
            let queues: Vec<CommandQueue> = (0..2)
                .map(|_| device.new_command_queue(1).expect("a queue"))
                .collect();
            device
                .core()
                .stands
                .arena_budget
                .store(RACE_BUDGET, Relaxed);
            let encode = |queue: &CommandQueue, groups: u32, out: &Buffer| -> CommandBuffer {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                encoder.set_compute_pipeline_state(&arena).expect("a state");
                encoder.set_buffer(Some(out), 0, 0).expect("out");
                (encoder.dispatch_threadgroups([groups, 1, 1], [THREADS, 1, 1]))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                encoder.end_encoding();
                command_buffer
            };
            let (inside_sent, inside) = mpsc::channel();
            let (returned, returned_seen) = mpsc::channel();
            let (racing, queues, outs, encode) = (&hook, &queues, &outs, &encode);
            let (a, b) = thread::scope(|scope| {
                let a = scope.spawn(move || {
                    racing.arm(inside_sent, returned_seen);
                    encode(&queues[0], GROUPS, &outs[0])
                });
                // Thread A is in the hook, inside its dispatch's take.
                (inside.recv_timeout(PATIENCE))
                    .unwrap_or_else(|_| panic!("{name}: the new arena block's map on thread A"));
                let b = scope.spawn(move || {
                    let command_buffer = encode(&queues[1], 1, &outs[1]);
                    let _ = returned.send(());
                    command_buffer
                });
                (a.join().expect("thread A"), b.join().expect("thread B"))
            });
            device.core().stands.arena_budget.store(0, Relaxed);
            assert!(hook.ran.load(Relaxed), "{name}: the new arena block's map");
            assert!(
                !hook.waited_out.load(Relaxed),
                "{name}: thread B's arena dispatch did not return while thread A's take ran the \
                 map hook: it waited for the arena's lock"
            );
            for command_buffer in [&a, &b] {
                ran(name, command_buffer);
            }
            for (out, threads) in [(&outs[0], GROUPS * THREADS), (&outs[1], THREADS)] {
                let want: Vec<u32> = (0..threads).map(|gid| reference(n, gid)).collect();
                assert_eq!(
                    first_words(out, threads as usize),
                    want,
                    "{name}: {threads} threads"
                );
            }
            println!(
                "{name}: thread B's arena dispatch returned while thread A's take of a {} MiB \
                 block ran the map hook",
                NEW_BLOCK >> 20
            );
            drop((arena, a, b));
            (device.release_block(block)).unwrap_or_else(|error| panic!("{name}: {error}"));
        });
    }
}
