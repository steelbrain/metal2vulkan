//! Shared memory's coherence (`crate::coherence`). Under a device cfg, on every device of the cfg's
//! kind: the device holds a coherence state exactly where its Shared type, as it reads it, is not
//! host-coherent, and makes no flush or invalidate where it holds none. Where it holds one (every
//! device the floor opens through the refused device's view,
//! `crate::tests::command::on_device::cached_types_incoherent`): the zero source, in the parameter
//! ring's coherent type, is not flushed at its make; a fill into a Shared buffer is flushed over the buffer's atoms before its submission, then
//! flushed and invalidated there before its status reads completed, and its bytes are the fill's; a
//! fill into a Private buffer makes no call; the bytes a texture's `replace_region` stages are
//! flushed once, and those its `get_bytes` reads flushed and invalidated once. Each call is counted
//! with its bytes, and none fails. A device whose one host-visible, host-cached buffer type also
//! holds the parameter ring is refused under the view, with its refusal.
//!
//! Every count is of calls the device made: each reading of its counters first holds its four
//! coherence counters (the flushes, their bytes, the invalidates, their bytes) equal to the
//! `vkFlushMappedMemoryRanges` and `vkInvalidateMappedMemoryRanges` calls the device's recorded
//! table of commands saw it make since it was made, and the bytes of the ranges they named
//! (`crate::tests::layouts::coherence_calls`), so a count with no call behind it, or a call over
//! other bytes, fails where it is read.
//!
//! Every count also checks the points' identity: the flushed bytes by point (before a
//! submission, at a retirement, before an event's value is seen, around the runtime's own host
//! accesses) sum to the flushed bytes, and the invalidated bytes are the retirements' and the
//! events' plus at most the staging's. Each site below asserts its bytes at its own point. A
//! device with no coherence state counts nothing at any point and no time in a call; where calls
//! ran, the host time inside the flushes and the invalidates is not zero. On every device,
//! lavapipe among them, a coherence state the test makes over the viewed Shared type counts a
//! flush and a settle of a Shared buffer's range at each point alone, and a command buffer given
//! such a state records where in its buffers each ranged blit reaches.
//!
//! Under the view, each of these sites makes its calls too, each counted by its ranges' bytes
//! widened to the device's atom, with no call failing, and the bytes read after them are the
//! bytes written:
//!
//! - a texture over a Shared buffer and a view of it, in place and in an image of its own, read
//!   by a blit after a host write to the buffer: the submission flushes the texture's buffer, and
//!   the completion settles the destination alone, the texture being only read;
//! - a texture over a Shared buffer that a kernel writes through its bound slot, in place and in
//!   an image of its own: the submission flushes the texture's buffer, and the completion settles
//!   it, which the kernel writes in place and the segment's copy back writes from the image;
//! - the same written by a fragment function through its bound slot: the same calls, the fragment
//!   writing in place and the segment's copy back from the image;
//! - a Shared buffer a kernel reaches only through an address, declared with `use_resource`:
//!   flushed before the submission, and settled at the completion where the declaration writes;
//! - a Shared heap's block, whose buffer a kernel reaches only through an address, declared with
//!   `use_heap`: flushed whole before the submission and settled whole at the completion;
//! - a Shared block whose buffer a kernel reaches only through an address, declared with
//!   `CommandBuffer::declare_read_block`: flushed whole before the submission, and none of it
//!   settled;
//! - a render target placed in a Shared heap's block, cleared with no `use_heap`: where the device
//!   has unified memory, which places its image in the block, the image's bytes there flushed
//!   before the submission and settled at the completion; elsewhere no call;
//! - a blit's Shared source: flushed before the submission, nothing settled for it;
//! - a visible function table's words, which the host writes: flushed before the submission of a
//!   dispatch that calls through the table, and not settled;
//! - a shared event's value a GPU signal raised: before `signaledValue` or a wait shows it, what
//!   the command buffer in flight that signalled it may write is flushed and invalidated;
//! - a command buffer's end, seen by `CommandBuffer::reached_end` before its status reads completed:
//!   what it may write is flushed and invalidated before the first call that answers true returns,
//!   and by no later one;
//! - a settle whose invalidate failed: made again as an event's next value is seen, or as the
//!   command buffer completes;
//! - a glyph or tile upload's route, a blit of a sub-range of a 4 KiB Shared source the host
//!   wrote, its rows no multiple of 64 bytes apart, into an R8 texture over a Shared buffer that
//!   is also a render attachment: the source and the texture's buffer flushed before the
//!   submission, the texture's buffer settled before the host reads it; a source in host memory's
//!   import, whose type is host-coherent, takes no call;
//! - ranged blits, whose Shared buffers are reached at the bytes the copies and fills name alone,
//!   unless the command buffer also uses the buffer whole: their counts;
//! - a range a submission only writes, a new Shared buffer the host zeroed, written by the GPU
//!   alone in the first submission that reaches it, as a blit's destination and as an
//!   attachment's buffer: flushed before that submission, settled at its completion.
//!
//! On every device, `CommandBuffer::wrote_block` answers before the commit which
//! Shared blocks the recorded commands write: a blit's destination block and a Shared heap's block
//! a pass renders into where the device places the target's image there, and not a blit's source
//! block or a block declared with `CommandBuffer::declare_read_block`; once committed, it,
//! `reads_unbound` and `writes_unbound` answer true. Before the commit, `reads_unbound` and
//! `writes_unbound` answer from the commands recorded, a state's second command in an encoder
//! finding its facts held: neither for draws that reach only their bound slots, reads for draws
//! and dispatches that read a texture through an argument buffer, writes for dispatches that
//! write the textures one holds.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::buffer::BufferObject;
    use crate::coherence::{merge, Coherence, Range, Ranges, SEPARATE};
    use crate::tests::blit::on_device::settled;
    use crate::tests::command::on_device::{
        dispatched_on, each_device, each_device_under_the_view, finished, not_coherent,
        on_each_device, ran, shared_event, within, PATIENCE,
    };
    use crate::tests::copy_over::on_device::FILL;
    use crate::tests::draw::on_device as draw;
    use crate::tests::draw::on_device::{bytes_of, fixture, put, texels_of};
    use crate::tests::import::on_device::{free, host_memory, releasing, wait_until};
    use crate::tests::layouts::{coherence_calls, fail_next_invalidate, Recording};
    use crate::tests::skips::skipped;
    use crate::texture::TextureObject;
    use crate::{
        Buffer, BufferLayout, ClearColor, ColorAttachmentDescriptor, CommandBuffer,
        CommandBufferStatus, CommandQueue, ComputeCommandEncoder, ComputePipelineDescriptor,
        ComputePipelineState, CullMode, Device, DispatchType, Error, FunctionDescriptor,
        FunctionHandle, HeapRange, IndexClass, Library, Limit, LinkedFunction, LoadAction,
        MemoryClass, Metrics, PixelFormat, PrimitiveType, Region, RenderPassDescriptor,
        RenderPipelineDescriptor, Resource, ResourceUsage, SharedEvent, StageSource, StorageMode,
        Texture, TextureDescriptor, TexturePlace, TextureType, TextureUsage,
        VisibleFunctionTableDescriptor,
    };
    use metal2vulkan::bind::function_table_entry_offset;
    use metal2vulkan::pipeline::LinkedFunctions;
    use metal2vulkan_devtools::{engine_dir, fixtures_dir, llvm_assemble_text};
    use std::sync::atomic::Ordering;

    /// From `before` to `after`: the flushes, their bytes, the invalidates, their bytes, the
    /// calls that failed, then the flushed bytes by point: before a submission, at a retirement,
    /// before an event's value is seen, and around the runtime's own host accesses
    /// (`crate::coherence::Point`). Asserts the identity between them: the points' bytes sum to
    /// the flushed bytes, and the invalidated bytes are the retirements' and the events' plus at
    /// most the staging's.
    fn calls(before: &Metrics, after: &Metrics) -> [u64; 9] {
        let made = [
            after.shared_flushes - before.shared_flushes,
            after.shared_flushed_bytes - before.shared_flushed_bytes,
            after.shared_invalidates - before.shared_invalidates,
            after.shared_invalidated_bytes - before.shared_invalidated_bytes,
            after.shared_coherence_failures - before.shared_coherence_failures,
            after.shared_reach_flushed_bytes - before.shared_reach_flushed_bytes,
            after.shared_retire_flushed_bytes - before.shared_retire_flushed_bytes,
            after.shared_event_flushed_bytes - before.shared_event_flushed_bytes,
            after.shared_staging_flushed_bytes - before.shared_staging_flushed_bytes,
        ];
        let [_, flushed, _, invalidated, _, reach, retire, event, staging] = made;
        assert_eq!(
            reach + retire + event + staging,
            flushed,
            "the points' flushed bytes sum to the flushed bytes: {made:?}"
        );
        assert!(
            (retire + event..=retire + event + staging).contains(&invalidated),
            "the invalidated bytes are the retirements' and the events' settles, and get_bytes's: \
             {made:?}"
        );
        made
    }

    /// A device's counters, read through [`Seen::metrics`].
    struct Seen<'a> {
        name: &'a str,
        device: &'a Device,
    }

    impl Seen<'_> {
        /// The device's counters now, once its coherence counters (the flushes, their bytes, the
        /// invalidates, their bytes) equal the `vkFlushMappedMemoryRanges` and
        /// `vkInvalidateMappedMemoryRanges` calls the recorder saw the device make since it was
        /// made and their ranges' bytes (`crate::tests::layouts::coherence_calls`); a call under
        /// way is in the record before the counters, so a reading waits up to a second for them
        /// to agree. A device made while no [`Recording`] lived has no record and fails.
        fn metrics(&self) -> Metrics {
            let handle = self.device.core().device.handle();
            let read = || {
                let metrics = self.device.counters().metrics();
                let claimed = [
                    metrics.shared_flushes,
                    metrics.shared_flushed_bytes,
                    metrics.shared_invalidates,
                    metrics.shared_invalidated_bytes,
                ];
                (coherence_calls(handle), claimed, metrics)
            };
            let mut seen = read();
            for _ in 0..100 {
                if seen.0 == Some(seen.1) {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(10));
                seen = read();
            }
            let (made, claimed, metrics) = seen;
            assert_eq!(
                made,
                Some(claimed),
                "{}: the Vulkan calls made and their ranges' bytes (flushes, flushed bytes, \
                 invalidates, invalidated bytes), against the counters' claim",
                self.name
            );
            metrics
        }
    }

    /// From `before` to `after`: the host nanoseconds inside the flushes, then inside the
    /// invalidates.
    fn nanos(before: &Metrics, after: &Metrics) -> [u64; 2] {
        [
            after.shared_flush_nanos - before.shared_flush_nanos,
            after.shared_invalidate_nanos - before.shared_invalidate_nanos,
        ]
    }

    /// The bytes a flush or an invalidate names of the `len` bytes at `at` in an allocation:
    /// widened to whole atoms of `atom` bytes.
    fn atoms(at: u64, len: u64, atom: u64) -> u64 {
        (at + len).next_multiple_of(atom) - (at - at % atom)
    }

    /// The calls of one command buffer that runs in one submission, reaching `reached` bytes of
    /// Shared memory and maybe writing `written` of them: the submission's flush of every byte it
    /// reaches, then, where it may write any, its completion's flush and invalidate of those; the
    /// first counted at the submission's point, the settle at the retirement's.
    fn one_submission(reached: u64, written: u64) -> [u64; 9] {
        let settles = u64::from(written > 0);
        [
            1 + settles,
            reached + written,
            settles,
            written,
            0,
            reached,
            written,
            0,
            0,
        ]
    }

    /// The device's `nonCoherentAtomSize`, held by the coherence state the view built.
    fn atom(name: &str, device: &Device) -> u64 {
        let atom = (device.core().coherence.as_ref()).map(|coherence| coherence.atom);
        atom.unwrap_or_else(|| panic!("{name}: the view built the coherence state"))
    }

    /// Writes `bytes` over the first bytes of `buffer`, which no command uses meanwhile.
    fn write(buffer: &Buffer, bytes: &[u8]) {
        assert!(bytes.len() as u64 <= buffer.length(), "the bytes fit");
        let contents = buffer.contents().expect("host bytes");
        // SAFETY: the buffer is alive and holds `bytes.len()` bytes, which no command uses
        // meanwhile.
        unsafe {
            (contents.as_ptr()).copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
        }
    }

    /// `len` bytes, the `i`th `seed + 7 i`.
    fn pattern(len: u64, seed: u8) -> Vec<u8> {
        (0..len)
            .map(|i| seed.wrapping_add((i as u8).wrapping_mul(7)))
            .collect()
    }

    /// The `height` rows of `row` bytes that lie `pitch` apart from the start of `bytes`, packed.
    fn rows(bytes: &[u8], (row, pitch, height): (u64, u64, u32)) -> Vec<u8> {
        (0..u64::from(height))
            .flat_map(|at| {
                let start = (at * pitch) as usize;
                bytes[start..start + row as usize].iter().copied()
            })
            .collect()
    }

    /// A command buffer of `queue` with one fill of `range` of `buffer` to `value`, committed and
    /// complete with no error.
    fn fill(
        name: &str,
        queue: &CommandQueue,
        buffer: &Buffer,
        range: std::ops::Range<u64>,
        value: u8,
    ) {
        let command_buffer: CommandBuffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
        (encoder.fill_buffer(buffer, range, value))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        encoder.end_encoding();
        ran(name, &command_buffer);
    }

    /// The calls of the zero source's make, then of a fill into a Shared buffer, of one into a
    /// Private buffer, and of a texture's copies through staging, with `atom` the device's
    /// `nonCoherentAtomSize` where it holds a coherence state, else `None`. Asserts the fill's
    /// bytes and the texture's.
    fn calls_of_the_work(name: &str, device: &Device, atom: Option<u64>) {
        const OFFSET: u64 = 256;
        const LEN: u64 = 64;
        let counters = Seen { name, device };
        settled(device);
        within("the zero source", || {
            device.core().zero_source.get().is_some()
        });
        let made = counters.metrics();
        println!(
            "coherence: {name}: atom {atom:?}; at the zero source's make: flushes {}, bytes {}",
            made.shared_flushes, made.shared_flushed_bytes
        );

        let shared = (device.take_block(MemoryClass::Shared, 4096)).expect("a Shared block");
        let buffer = (device.new_buffer(shared.id, OFFSET, LEN, Some(0))).expect("a buffer");
        let private = (device.take_block(MemoryClass::Private, 4096)).expect("a Private block");
        let unseen = (device.new_buffer(private.id, 0, LEN, None)).expect("a buffer");
        let queue = device.new_command_queue(4).expect("a queue");
        let recording: CommandBuffer = queue.command_buffer().expect("a command buffer");
        assert_eq!(
            (recording.holds_coherence_for_test())
                .unwrap_or_else(|error| panic!("{name}: {error}")),
            atom.is_some(),
            "{name}: a command buffer holds the coherence state exactly where its device does"
        );
        drop(recording);
        // The first fill of each, so the second meets no first use.
        fill(name, &queue, &buffer, 0..LEN, 1);
        fill(name, &queue, &unseen, 0..LEN, 1);

        let before = counters.metrics();
        fill(name, &queue, &buffer, 0..LEN, 0x5a);
        let after = counters.metrics();
        let into_shared = calls(&before, &after);
        let bytes = bytes_of(&buffer);

        let before = counters.metrics();
        fill(name, &queue, &unseen, 0..LEN, 0x5a);
        let into_private = calls(&before, &counters.metrics());

        let d = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 4, 4);
        // A texture with no index: only its copies reach it.
        let texture =
            (device.new_texture_for_views(&d)).unwrap_or_else(|error| panic!("{name}: {error}"));
        let texels: Vec<u8> = (0..64).collect();
        let before = counters.metrics();
        put(&texture, 0, 0, &texels);
        let replaced = counters.metrics();
        let read = texels_of(&texture, 0, 0, 64);
        let staged_in = calls(&before, &replaced);
        let staged_out = calls(&replaced, &counters.metrics());
        println!(
            "coherence: {name}: flushes, flushed bytes, invalidates, invalidated bytes, \
             failures: a fill into Shared {into_shared:?}, into Private {into_private:?}, \
             replace_region {staged_in:?}, get_bytes {staged_out:?}"
        );
        assert!(bytes.iter().all(|&byte| byte == 0x5a), "{name}: the fill");
        assert_eq!(read, texels, "{name}: the texture's bytes");
        assert_eq!(into_private, [0; 9], "{name}: a fill into a Private buffer");
        assert_eq!(
            (made.shared_flushes, made.shared_invalidates),
            (0, 0),
            "{name}: the zero source's make, in a host-coherent type"
        );
        let Some(atom) = atom else {
            for (work, calls) in [
                ("a fill into a Shared buffer", into_shared),
                ("replace_region", staged_in),
                ("get_bytes", staged_out),
            ] {
                assert_eq!(calls, [0; 9], "{name}: {work}, with no coherence state");
            }
            let total = counters.metrics();
            assert_eq!(
                calls(&Metrics::default(), &total),
                [0; 9],
                "{name}: no call over the device's life, with no coherence state"
            );
            assert_eq!(
                nanos(&Metrics::default(), &total),
                [0; 2],
                "{name}: no time in a call, with no coherence state"
            );
            return;
        };
        // The buffer's bytes in its block, widened to whole atoms; a block starts at a multiple
        // of 64 KiB of its allocation.
        let widened = atoms(OFFSET, LEN, atom);
        assert_eq!(
            into_shared,
            [2, 2 * widened, 1, widened, 0, widened, widened, 0, 0],
            "{name}: a fill into a Shared buffer: its submission's flush, then its completion's \
             flush and invalidate, each over the buffer's atoms ({widened} bytes), at the \
             submission's point and the retirement's"
        );
        assert_eq!(
            [staged_in[0], staged_in[2], staged_in[4]],
            [1, 0, 0],
            "{name}: replace_region's flushes, invalidates and failures"
        );
        assert!(
            staged_in[1] >= 64,
            "{name}: replace_region flushed its 64 bytes"
        );
        assert_eq!(
            staged_in[5..],
            [0, 0, 0, staged_in[1]],
            "{name}: replace_region's flush, at the staging point"
        );
        assert_eq!(
            [staged_out[0], staged_out[2], staged_out[4]],
            [1, 1, 0],
            "{name}: get_bytes's flushes, invalidates and failures"
        );
        assert!(
            staged_out[1] >= 64 && staged_out[3] >= 64,
            "{name}: get_bytes flushed and invalidated its 64 bytes"
        );
        assert_eq!(
            [
                staged_out[5],
                staged_out[6],
                staged_out[7],
                staged_out[8],
                staged_out[3]
            ],
            [0, 0, 0, staged_out[1], staged_out[1]],
            "{name}: get_bytes's settle, at the staging point, invalidating what it flushed"
        );
        let total = counters.metrics();
        calls(&Metrics::default(), &total);
        let [flush, invalidate] = nanos(&Metrics::default(), &total);
        println!(
            "coherence: {name}: over the device's life, {} flushes in {flush} ns, {} invalidates \
             in {invalidate} ns",
            total.shared_flushes, total.shared_invalidates
        );
        assert!(
            flush > 0 && invalidate > 0,
            "{name}: the host time inside the flushes ({flush} ns) and the invalidates \
             ({invalidate} ns)"
        );
    }

    /// Every device of the cfg's kind, made as the device tests make it: it holds a coherence
    /// state exactly where its Shared type lacks `HOST_COHERENT` as it reads it, and its work's
    /// calls follow. Through devtools' `cached_types_incoherent_icd` the device reads its types
    /// through the refused device's view, which leaves no cached type coherent, so there every
    /// device builds the state; the job that runs the shim fails where this test's line does not
    /// say so (docs/VALIDATION.md).
    #[test]
    fn every_device_flushes_and_invalidates_only_where_its_shared_type_is_not_coherent() {
        let _recording = Recording::start();
        use ash::vk::MemoryPropertyFlags as F;
        let runtime = crate::tests::validation::instance(&[]);
        let (_, vk_instance) = runtime.raw();
        on_each_device(&runtime, |name, _, device| {
            let physical = device.raw().physical_device;
            // SAFETY: the device's physical device is one of the instance's.
            let memory = unsafe { vk_instance.get_physical_device_memory_properties(physical) };
            let index = device.memory_types().shared;
            let shared = memory.memory_types_as_slice()[index as usize].property_flags;
            let atom = (device.core().coherence.as_ref()).map(|coherence| coherence.atom);
            let state = if atom.is_some() { "built" } else { "none" };
            let flags = crate::floor::flag_names(shared);
            println!(
                "coherence: {name}: Shared type {index} with {flags}; coherence state {state}"
            );
            assert_eq!(
                atom.is_some(),
                !shared.contains(F::HOST_COHERENT),
                "{name}: the coherence state is built exactly where Shared's type is not coherent"
            );
            calls_of_the_work(name, &device, atom);
        });
    }

    /// Every device of the cfg's kind, lavapipe among them, with a coherence state the test makes
    /// of its own over the device's Shared type read through the refused device's view
    /// (`crate::tests::command::on_device::viewed`), which leaves that type not coherent: the
    /// device itself is made as the device tests make it, so this runs where the floor refuses
    /// the view. At each point, the calls the runtime makes there (a flush before a submission, a
    /// settle at a retirement and before an event's value is seen, both around its own host
    /// accesses) over a Shared buffer's range count its atoms at that point alone and at no other,
    /// a settle's invalidate among the invalidated bytes, with no call failing; and the host time
    /// inside the calls is counted, the flushes' apart from the invalidates'.
    #[test]
    fn a_coherence_state_counts_each_call_at_its_point_and_times_it() {
        let _recording = Recording::start();
        use crate::coherence::Point;
        const OFFSET: u64 = 320;
        const LEN: u64 = 100;
        let runtime = crate::tests::validation::instance(&[]);
        let (_, vk_instance) = runtime.raw();
        on_each_device(&runtime, |name, _, device| {
            let physical = device.raw().physical_device;
            // SAFETY: the device's physical device is one of the instance's.
            let (memory, limits) = unsafe {
                (
                    vk_instance.get_physical_device_memory_properties(physical),
                    vk_instance.get_physical_device_properties(physical).limits,
                )
            };
            let memory = crate::tests::command::on_device::viewed(memory);
            let atom = limits.non_coherent_atom_size;
            let coherence = (Coherence::of(&memory, device.memory_types(), atom))
                .unwrap_or_else(|| panic!("{name}: the view leaves the Shared type not coherent"));
            settled(&device);
            let counters = Seen {
                name,
                device: &device,
            };
            let block = (device.take_block(MemoryClass::Shared, 4096)).expect("a Shared block");
            let buffer = (device.new_buffer(block.id, OFFSET, LEN, Some(0))).expect("a buffer");
            let range = (buffer.shared_range(coherence.atom))
                .unwrap_or_else(|| panic!("{name}: the buffer's range in mapped Shared memory"));
            let widened = atoms(block.offset + OFFSET, LEN, coherence.atom);
            let core = device.core();
            let start = counters.metrics();
            // Each point with the calls the runtime makes there: whether it flushes, whether it
            // settles.
            let points = [
                ("the submission's", Point::Reach, [true, false]),
                ("the retirement's", Point::Retirement, [false, true]),
                ("the event's", Point::EventSeen, [false, true]),
                ("the staging's", Point::Staging, [true, true]),
            ];
            for (at, (what, point, [flushes, settles])) in points.into_iter().enumerate() {
                let mut alone = [1, widened, 0, 0, 0, 0, 0, 0, 0];
                alone[5 + at] = widened;
                if flushes {
                    let before = counters.metrics();
                    coherence.flush(core, point, &[range]);
                    let flush = calls(&before, &counters.metrics());
                    println!(
                        "coherence_points: {name}: a flush at {what} point {flush:?}; the buffer \
                         {widened} bytes"
                    );
                    assert_eq!(
                        flush, alone,
                        "{name}: a flush at {what} point, counted there alone"
                    );
                }
                if settles {
                    let mut settled_alone = alone;
                    settled_alone[2..4].copy_from_slice(&[1, widened]);
                    let before = counters.metrics();
                    coherence.settle(core, point, &[range]);
                    let settle = calls(&before, &counters.metrics());
                    println!(
                        "coherence_points: {name}: a settle at {what} point {settle:?}; the \
                         buffer {widened} bytes"
                    );
                    assert_eq!(
                        settle, settled_alone,
                        "{name}: a settle at {what} point, its flush counted there alone"
                    );
                }
            }
            let [flush, invalidate] = nanos(&start, &counters.metrics());
            println!(
                "coherence_points: {name}: 5 flushes in {flush} ns, 3 invalidates in {invalidate} \
                 ns"
            );
            assert!(
                flush > 0 && invalidate > 0,
                "{name}: the host time inside the flushes ({flush} ns) and the invalidates \
                 ({invalidate} ns)"
            );
        });
    }

    /// Every device of the cfg's kind, read through the refused device's view
    /// (`crate::tests::command::on_device::cached_types_incoherent`), decided by the floor's choice
    /// over the view (`each_device_under_the_view`). A device the choice opens has a Shared type
    /// that is cached and not coherent, so it holds the coherence state and makes the calls, on
    /// memory that is coherent in fact. A device whose one host-visible, host-cached buffer type
    /// also holds the parameter ring is left with no coherent type for the ring, so the floor
    /// refuses it under the view, with that choice's refusal, which is printed.
    #[test]
    fn every_device_opened_under_the_view_flushes_and_invalidates_the_shared_memory_work_reaches() {
        let _recording = Recording::start();
        each_device_under_the_view(|name, _, device, _| {
            let atom = (device.core().coherence.as_ref()).map(|coherence| coherence.atom);
            assert!(atom.is_some(), "{name}: the view built the coherence state");
            calls_of_the_work(name, &device, atom);
        });
    }

    /// Under the view: a texture over a Shared buffer, in place at the device's own pitch and in
    /// an image of its own at one alignment past it, and a view of each, read by a blit into a
    /// Shared buffer after a host write to the texture's buffer. The blit's submission flushes the
    /// texture's buffer and the destination, each over its atoms; its completion flushes and
    /// invalidates the destination alone, the blit only reading the texture, in either form. The
    /// destination holds the host's texels.
    #[test]
    fn every_device_opened_under_the_view_flushes_a_texture_over_a_shared_buffer_and_its_view() {
        let _recording = Recording::start();
        const HEIGHT: u32 = 4;
        each_device_under_the_view(|name, _, device, _| {
            let atom = atom(name, &device);
            let counters = Seen {
                name,
                device: &device,
            };
            let format = PixelFormat::RGBA8Unorm;
            let align = (device.minimum_linear_texture_alignment(format))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            // Rows of the device's own pitch, a row of texels each: a linear image takes them.
            let row = align.max(256);
            let width = u32::try_from(row / 4).expect("a width");
            let mut d = TextureDescriptor::new(TextureType::Type2D, format, width, HEIGHT);
            d.usage = TextureUsage::SHADER_READ;
            let _grant = (device.grant_indices(IndexClass::Texture, 4096, 4))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let packed = row * u64::from(HEIGHT);
            let out_block = (device.take_block(MemoryClass::Shared, packed)).expect("a block");
            let out = (device.new_buffer(out_block.id, 0, packed, Some(0))).expect("a buffer");
            // Writes the host's bytes into `buffer`, then reads `texture` into `out` by a blit of
            // a command buffer of its own: the calls it made.
            let read = |texture: &Texture, buffer: &Buffer, bytes: &[u8]| {
                write(buffer, bytes);
                let before = counters.metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
                let layout = BufferLayout {
                    offset: 0,
                    bytes_per_row: row,
                    bytes_per_image: 0,
                };
                let size = [width, HEIGHT, 1];
                let at = TexturePlace::default();
                (encoder.copy_from_texture_to_buffer(texture, at, size, &out, layout))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                encoder.end_encoding();
                ran(name, &command_buffer);
                calls(&before, &counters.metrics())
            };
            let mut indices = 4096..;
            let mut seeds = 1..;
            for (form, pitch) in [("in place", row), ("an image of its own", row + align)] {
                let len = pitch * u64::from(HEIGHT);
                let block = (device.take_block(MemoryClass::Shared, len)).expect("a block");
                let buffer = (device.new_buffer(block.id, 0, len, None)).expect("a buffer");
                let texture = (buffer.new_texture(&d, indices.next(), 0, pitch))
                    .unwrap_or_else(|error| panic!("{name}: {form}: {error}"));
                let copied = texture.copied_over().is_some();
                assert_eq!(copied, pitch != row, "{name}: {form}");
                let view = (texture.new_texture_view(
                    format,
                    TextureType::Type2D,
                    0..1,
                    0..1,
                    indices.next(),
                ))
                .unwrap_or_else(|error| panic!("{name}: {form}: a view: {error}"));
                let own = atoms(block.offset, len, atom);
                let into = atoms(out_block.offset, packed, atom);
                let written = into;
                for (what, texture) in [("the texture", &texture), ("its view", &view)] {
                    // The first read takes the image's first use; the second is counted.
                    read(
                        texture,
                        &buffer,
                        &pattern(len, seeds.next().expect("a seed")),
                    );
                    let host = pattern(len, seeds.next().expect("a seed"));
                    let made = read(texture, &buffer, &host);
                    println!(
                        "coherence_over: {name}: {form}, {what}: {made:?}; the texture's buffer \
                         {own} bytes, the destination {into}"
                    );
                    assert_eq!(
                        made,
                        one_submission(own + into, written),
                        "{name}: {form}, {what}: the submission flushes the texture's buffer and \
                         the destination; the completion settles only the destination"
                    );
                    assert!(
                        bytes_of(&out) == rows(&host, (row, pitch, HEIGHT)),
                        "{name}: {form}, {what}: the host's texels"
                    );
                }
            }
        });
    }

    /// The words `ab_address` reads and writes, one a thread.
    const THREADS: u32 = 64;

    /// The bytes of [`THREADS`] words.
    const WORDS: u64 = THREADS as u64 * 4;

    /// The state of `ab_pointers`' `ab_address`: thread `i` stores at `out[i]` (buffer 1) the
    /// word `i` past the address the constant buffer at buffer 0 holds.
    fn ab_address(name: &str, device: &Device, library: &Library) -> ComputePipelineState {
        let function = library.function("ab_address").expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        (device.new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
            .unwrap_or_else(|error| panic!("{name}: ab_address: {error}"))
    }

    /// One dispatch of `ab_address` over [`THREADS`] threads, in a command buffer of its own,
    /// with `held` at buffer 0 and `out` at buffer 1, the encoder's declarations made by
    /// `declare`: the calls it made.
    fn by_address(
        name: &str,
        device: &Device,
        (queue, state): (&CommandQueue, &ComputePipelineState),
        [held, out]: [&Buffer; 2],
        declare: impl FnOnce(&mut ComputeCommandEncoder),
    ) -> [u64; 9] {
        let counters = Seen { name, device };
        let before = counters.metrics();
        dispatched_on(name, queue, state, |encoder| {
            encoder.set_buffer(Some(held), 0, 0)?;
            encoder.set_buffer(Some(out), 0, 1)?;
            declare(encoder);
            encoder.dispatch_threadgroups([2, 1, 1], [THREADS / 2, 1, 1])
        });
        calls(&before, &counters.metrics())
    }

    /// Under the view: a Shared buffer that `ab_address` reaches only through an address the host
    /// wrote into the constant buffer at buffer 0, declared with `use_resource`, a read and then a
    /// read and a write. The dispatch's submission flushes it with the two bound buffers, each
    /// over its atoms; its completion flushes and invalidates the bound buffer the kernel writes,
    /// and the declared buffer too where its declaration writes. The kernel reads the words the
    /// host wrote there.
    #[test]
    fn every_device_opened_under_the_view_flushes_a_buffer_declared_with_use_resource() {
        let _recording = Recording::start();
        let library = fixture("ab_pointers");
        each_device_under_the_view(|name, _, device, _| {
            let atom = atom(name, &device);
            let state = ab_address(name, &device, &library);
            let queue = device.new_command_queue(4).expect("a queue");
            let bound = (device.take_block(MemoryClass::Shared, 1)).expect("a block");
            let held = (device.new_buffer(bound.id, 0, 8, Some(0))).expect("a buffer");
            let out = (device.new_buffer(bound.id, 256, WORDS, Some(0))).expect("a buffer");
            let block = (device.take_block(MemoryClass::Shared, 1)).expect("a block");
            let far = (device.new_buffer(block.id, 512, WORDS, None)).expect("a buffer");
            write(&held, &far.gpu_address().to_le_bytes());
            let both = atoms(bound.offset, 8, atom) + atoms(bound.offset + 256, WORDS, atom);
            let into = atoms(bound.offset + 256, WORDS, atom);
            let declared = atoms(block.offset + 512, WORDS, atom);
            let mut seeds = 1..;
            for (what, usage, writes) in [
                ("a read", ResourceUsage::READ, false),
                (
                    "a read and a write",
                    ResourceUsage::READ | ResourceUsage::WRITE,
                    true,
                ),
            ] {
                let dispatch = |host: &[u8]| {
                    write(&far, host);
                    let declare = |encoder: &mut ComputeCommandEncoder| {
                        (encoder.use_resource(Resource::Buffer(&far), usage))
                            .unwrap_or_else(|error| panic!("{name}: {error}"));
                    };
                    by_address(name, &device, (&queue, &state), [&held, &out], declare)
                };
                // The first dispatch takes the first uses; the second is counted.
                dispatch(&pattern(WORDS, seeds.next().expect("a seed")));
                let host = pattern(WORDS, seeds.next().expect("a seed"));
                let made = dispatch(&host);
                println!(
                    "coherence_use_resource: {name}: {what}: {made:?}; the declared buffer \
                     {declared} bytes, the bound ones {both}"
                );
                let written = into + if writes { declared } else { 0 };
                assert_eq!(
                    made,
                    one_submission(both + declared, written),
                    "{name}: {what}: the submission flushes the declared buffer with the bound \
                     ones; the completion settles the written ones"
                );
                assert_eq!(bytes_of(&out), host, "{name}: {what}: the words read");
            }
        });
    }

    /// Under the view: a buffer in a Shared heap's block that `ab_address` reaches only through
    /// an address the host wrote into the constant buffer at buffer 0, the block declared with
    /// `use_heap`. The dispatch's submission flushes the whole block with the two bound buffers;
    /// its completion flushes and invalidates the whole block and the bound buffer the kernel
    /// writes. The kernel reads the words the host wrote in the heap.
    #[test]
    fn every_device_opened_under_the_view_flushes_and_settles_a_shared_heap_named_by_use_heap() {
        let _recording = Recording::start();
        let library = fixture("ab_pointers");
        each_device_under_the_view(|name, _, device, _| {
            let atom = atom(name, &device);
            let state = ab_address(name, &device, &library);
            let queue = device.new_command_queue(4).expect("a queue");
            let bound = (device.take_block(MemoryClass::Shared, 1)).expect("a block");
            let held = (device.new_buffer(bound.id, 0, 8, Some(0))).expect("a buffer");
            let out = (device.new_buffer(bound.id, 256, WORDS, Some(0))).expect("a buffer");
            let heap = (device.take_block(MemoryClass::Shared, 1)).expect("a heap's block");
            let inside = (device.new_buffer(heap.id, 4096, WORDS, None)).expect("a buffer");
            write(&held, &inside.gpu_address().to_le_bytes());
            let both = atoms(bound.offset, 8, atom) + atoms(bound.offset + 256, WORDS, atom);
            let into = atoms(bound.offset + 256, WORDS, atom);
            let whole = atoms(heap.offset, heap.len, atom);
            let dispatch = |host: &[u8]| {
                write(&inside, host);
                let declare = |encoder: &mut ComputeCommandEncoder| {
                    (encoder.use_heap(heap.id)).unwrap_or_else(|error| panic!("{name}: {error}"));
                };
                by_address(name, &device, (&queue, &state), [&held, &out], declare)
            };
            // The first dispatch takes the first uses; the second is counted.
            dispatch(&pattern(WORDS, 1));
            let host = pattern(WORDS, 2);
            let made = dispatch(&host);
            println!(
                "coherence_use_heap: {name}: {made:?}; the heap's block {whole} bytes, the bound \
                 buffers {both}"
            );
            assert_eq!(
                made,
                one_submission(both + whole, into + whole),
                "{name}: the submission flushes the heap's block with the bound buffers; the \
                 completion settles the block and the buffer the kernel writes"
            );
            assert_eq!(bytes_of(&out), host, "{name}: the words read");
        });
    }

    /// Under the view: a blit's Shared source, which the host writes before the commit. A copy
    /// from it into a Private buffer is flushed over the source's atoms before its submission,
    /// and settles nothing, the command buffer writing no Shared memory; a copy of that Private
    /// buffer into a Shared one is flushed and settled over the destination's atoms, which then
    /// hold the source's bytes.
    #[test]
    fn every_device_opened_under_the_view_flushes_a_blits_shared_source_before_its_submission() {
        let _recording = Recording::start();
        const LEN: u64 = 1000;
        each_device_under_the_view(|name, _, device, _| {
            let atom = atom(name, &device);
            let counters = Seen {
                name,
                device: &device,
            };
            let queue = device.new_command_queue(4).expect("a queue");
            let shared = (device.take_block(MemoryClass::Shared, 1)).expect("a block");
            let source = (device.new_buffer(shared.id, 256, LEN, None)).expect("a buffer");
            let destination = (device.new_buffer(shared.id, 2048, LEN, None)).expect("a buffer");
            let private = (device.take_block(MemoryClass::Private, 1)).expect("a block");
            let between = (device.new_buffer(private.id, 0, LEN, None)).expect("a buffer");
            let copy = |from: &Buffer, to: &Buffer| {
                let before = counters.metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
                (encoder.copy_from_buffer_to_buffer(from, 0, to, 0, LEN))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                encoder.end_encoding();
                ran(name, &command_buffer);
                calls(&before, &counters.metrics())
            };
            let round = |host: &[u8]| {
                write(&source, host);
                (copy(&source, &between), copy(&between, &destination))
            };
            // The first copies take the first uses; the second are counted.
            round(&pattern(LEN, 1));
            let host = pattern(LEN, 2);
            let (out, back) = round(&host);
            let from = atoms(shared.offset + 256, LEN, atom);
            let into = atoms(shared.offset + 2048, LEN, atom);
            println!(
                "coherence_blit_source: {name}: into Private {out:?}, back into Shared {back:?}; \
                 the source {from} bytes, the destination {into}"
            );
            assert_eq!(
                out,
                one_submission(from, 0),
                "{name}: the copy from the Shared source flushes it, and settles nothing"
            );
            assert_eq!(
                back,
                one_submission(into, into),
                "{name}: the copy into the Shared destination flushes and settles it"
            );
            assert_eq!(bytes_of(&destination), host, "{name}: the source's bytes");
        });
    }

    /// Under the view: a visible function table's words, which the host writes
    /// (`setFunctions:withRange:`), read by a dispatch of `visible_table_caller`'s
    /// `visible_table_dispatch` (linking `visible_table_functions`' `table_add` and `table_mul`)
    /// that calls entry `tid % 2` with `(tid, 3)` and writes the result at buffer 0. The
    /// dispatch's submission flushes the table's words with the bound buffer, each over its
    /// atoms; its completion flushes and invalidates the bound buffer alone. Each thread's word is
    /// what the function its entry holds returns, the entries swapped between two dispatches.
    #[test]
    fn every_device_opened_under_the_view_flushes_a_function_tables_words_before_a_call() {
        let _recording = Recording::start();
        const CALLS: u32 = 12;
        let (caller, functions) = (
            fixture("visible_table_caller"),
            fixture("visible_table_functions"),
        );
        let function = |name: &str| functions.function(name).expect(name);
        let linked = LinkedFunctions::new()
            .with_function(function("table_add"))
            .with_function(function("table_mul"));
        let kernel = caller
            .function("visible_table_dispatch")
            .expect("the kernel");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(kernel).with_linked(linked),
        ));
        each_device_under_the_view(|name, _, device, _| {
            let atom = atom(name, &device);
            let counters = Seen {
                name,
                device: &device,
            };
            let state = (device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
            let handle = |f: &str| state.function_handle(&LinkedFunction::new(function(f)));
            let (add, mul) = (handle("table_add"), handle("table_mul"));
            let table = (state.new_visible_function_table(&VisibleFunctionTableDescriptor::new(2)))
                .unwrap_or_else(|error| panic!("{name}: a table: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            let block = (device.take_block(MemoryClass::Shared, 1)).expect("a block");
            let len = u64::from(CALLS) * 4;
            let out = (device.new_buffer(block.id, 0, len, Some(0))).expect("a buffer");
            let dispatch = |entries: &[Option<FunctionHandle>]| {
                (table.set_functions(entries, 0)).unwrap_or_else(|error| panic!("{name}: {error}"));
                let before = counters.metrics();
                dispatched_on(name, &queue, &state, |encoder| {
                    encoder.set_buffer(Some(&out), 0, 0)?;
                    encoder.set_visible_function_table(Some(&table), 1)?;
                    encoder.dispatch_threads([CALLS, 1, 1], [CALLS, 1, 1])
                });
                calls(&before, &counters.metrics())
            };
            // The first dispatch takes the first uses; the second, its entries swapped by the
            // host, is counted.
            dispatch(&[add, mul]);
            let made = dispatch(&[mul, add]);
            // The table's words: its header and two entries, at the start of a block of its own,
            // which starts at a multiple of 64 KiB of its allocation.
            let words = atoms(0, function_table_entry_offset(2), atom);
            let into = atoms(block.offset, len, atom);
            println!(
                "coherence_function_table: {name}: {made:?}; the table's words {words} bytes, the \
                 bound buffer {into}"
            );
            assert_eq!(
                made,
                one_submission(words + into, into),
                "{name}: the submission flushes the table's words with the bound buffer; the \
                 completion settles the bound buffer alone"
            );
            let expected: Vec<u8> = (0..CALLS)
                .map(|tid| if tid % 2 == 0 { tid * 3 } else { tid + 3 })
                .flat_map(u32::to_le_bytes)
                .collect();
            assert_eq!(
                bytes_of(&out),
                expected,
                "{name}: the swapped entries' calls"
            );
        });
    }

    /// Under the view, a fill of a Shared buffer whose end the host sees by
    /// `CommandBuffer::reached_end`, the completion side held: the first call that answers true
    /// flushes and invalidates the buffer over its atoms, once, and the host reads the fill's bytes;
    /// calls after it, and one before the commit, make none. The completion skips settling the
    /// buffer again, and a byte the host wrote there in between stays.
    #[test]
    fn every_device_opened_under_the_view_settles_the_writes_once_as_an_end_is_seen() {
        let _recording = Recording::start();
        const OFFSET: u64 = 256;
        const LEN: u64 = 64;
        each_device_under_the_view(|name, _, device, _| {
            let atom = atom(name, &device);
            let counters = Seen {
                name,
                device: &device,
            };
            let queue = device.new_command_queue(4).expect("a queue");
            let block = (device.take_block(MemoryClass::Shared, 1)).expect("a block");
            let buffer = (device.new_buffer(block.id, OFFSET, LEN, Some(0))).expect("a buffer");
            // The first fill, so the counted one meets no first use.
            fill(name, &queue, &buffer, 0..LEN, 1);
            let widened = atoms(block.offset + OFFSET, LEN, atom);
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
            (encoder.fill_buffer(&buffer, 0..LEN, 0x47))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            encoder.end_encoding();
            let uncommitted = command_buffer.reached_end();
            let rounds = device.core().done.hold_rounds();
            command_buffer.commit().expect("a commit");
            within("the end", || command_buffer.reached_end());
            let bytes = bytes_of(&buffer);
            let first = counters.metrics();
            let again = (0..3).all(|_| command_buffer.reached_end());
            let second = counters.metrics();
            let status = command_buffer.status();
            write(&buffer, &[0x99]);
            drop(rounds);
            finished(name, &command_buffer);
            let after = counters.metrics();
            assert_eq!(command_buffer.error(), None, "{name}");
            let [seen, asked, completed] =
                [(&before, &first), (&first, &second), (&second, &after)]
                    .map(|(from, to)| calls(from, to));
            println!(
                "coherence_end: {name}: to the end seen {seen:?}, asked again {asked:?}, to the \
                 completion {completed:?}; the buffer {widened} bytes"
            );
            assert!(!uncommitted && again, "{name}: the answers around it");
            assert_ne!(
                status,
                CommandBufferStatus::Completed,
                "{name}: in flight when its end was seen"
            );
            assert_eq!(
                seen,
                one_submission(widened, widened),
                "{name}: the submission's flush, then the settle before the end is told"
            );
            assert!(
                bytes.iter().all(|&byte| byte == 0x47),
                "{name}: the fill's bytes when the end is seen"
            );
            assert_eq!(asked, [0; 9], "{name}: a second true settles nothing");
            assert_eq!(
                completed, [0; 9],
                "{name}: already settled when its end was seen, so completion skips settling again"
            );
            let bytes = bytes_of(&buffer);
            assert!(
                bytes[0] == 0x99 && bytes[1..].iter().all(|&byte| byte == 0x47),
                "{name}: the host's byte and the fill's, past the completion"
            );
        });
    }

    /// How the host sees a shared event's value: its `signaledValue` reaching it, or a wait for
    /// it returning.
    type Sees = fn(&SharedEvent, u64);

    /// Under the view: a shared event's value a GPU signal raised, seen while the command buffer
    /// that signalled it is in flight, waiting for a value only the host sets after: the command
    /// buffer fills a Shared buffer, signals the value, then waits. Before `signaledValue` shows
    /// the value, and before a wait for it returns, the buffer is flushed and invalidated over
    /// its atoms, once, after the submission's flush of it, and the host reads the fill's bytes.
    /// Once the host sets the value waited for, the submission of the command buffer's segment
    /// after its wait flushes the buffer again, and its completion flushes and invalidates it once
    /// more.
    #[test]
    fn every_device_opened_under_the_view_settles_the_writes_in_flight_before_a_signal_is_seen() {
        let _recording = Recording::start();
        const OFFSET: u64 = 256;
        const LEN: u64 = 64;
        each_device_under_the_view(|name, _, device, _| {
            let atom = atom(name, &device);
            let counters = Seen {
                name,
                device: &device,
            };
            let queue = device.new_command_queue(4).expect("a queue");
            let block = (device.take_block(MemoryClass::Shared, 1)).expect("a block");
            let buffer = (device.new_buffer(block.id, OFFSET, LEN, Some(0))).expect("a buffer");
            // The first fill, so the counted ones meet no first use.
            fill(name, &queue, &buffer, 0..LEN, 1);
            let event = shared_event(&device);
            let ways: [(&str, Sees); 2] = [
                ("signaledValue", |event, value| {
                    within("the signal", || event.signaled_value() >= value);
                }),
                ("a wait", |event, value| {
                    let met = (event.wait_until_signaled_value(value, PATIENCE)).expect("a wait");
                    assert!(met, "the wait met its value");
                }),
            ];
            let widened = atoms(block.offset + OFFSET, LEN, atom);
            for ((way, sees), (signal, value)) in ways.into_iter().zip([(1, 0x31), (3, 0x32)]) {
                let before = counters.metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
                (encoder.fill_buffer(&buffer, 0..LEN, value))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                encoder.end_encoding();
                (command_buffer.encode_signal_event(event.as_event(), signal)).expect("a signal");
                (command_buffer.encode_wait_for_event(event.as_event(), signal + 1))
                    .expect("a wait");
                command_buffer.commit().expect("a commit");
                sees(&event, signal);
                let seen = counters.metrics();
                let status = command_buffer.status();
                let bytes = bytes_of(&buffer);
                // The command buffer goes on, so a failed assertion leaves no device in flight.
                event.set_signaled_value(signal + 1);
                finished(name, &command_buffer);
                let after = counters.metrics();
                assert_eq!(command_buffer.error(), None, "{name}: {way}");
                let at_sight = calls(&before, &seen);
                let at_completion = calls(&seen, &after);
                println!(
                    "coherence_event: {name}: {way}: to the value seen {at_sight:?}, then to the \
                     completion {at_completion:?}; the buffer {widened} bytes"
                );
                assert_ne!(
                    status,
                    CommandBufferStatus::Completed,
                    "{name}: {way}: in flight when the value was seen"
                );
                assert_eq!(
                    at_sight,
                    [2, 2 * widened, 1, widened, 0, widened, 0, widened, 0],
                    "{name}: {way}: the submission's flush, then the settle before the value is \
                     seen, each over the buffer's atoms, at the submission's point and the \
                     event's"
                );
                assert!(
                    bytes.iter().all(|&byte| byte == value),
                    "{name}: {way}: the fill's bytes when the value is seen"
                );
                assert_eq!(
                    [at_completion[2], at_completion[3], at_completion[4]],
                    [1, widened, 0],
                    "{name}: {way}: the completion's invalidate"
                );
                assert_eq!(
                    [at_completion[0], at_completion[1]],
                    [2, 2 * widened],
                    "{name}: {way}: the flush of the segment after the wait, then the completion's"
                );
                assert_eq!(
                    at_completion[5..],
                    [widened, widened, 0, 0],
                    "{name}: {way}: the submission of the segment after the wait flushes the \
                     buffer at the submission's point, and the completion settles it at the \
                     retirement's"
                );
            }
        });
    }

    /// Under the view: observing a GPU-raised shared event settles only command buffers whose
    /// submitted segment has completed since their last settle, skips both command buffers waiting
    /// on an unsignaled event (unsubmitted) and command buffers already submitted to the GPU but
    /// not yet completed, skips command buffers already settled at their final segment on
    /// subsequent events, and skips a duplicate retirement settle when the final segment was
    /// already settled on the event.
    #[test]
    fn every_device_opened_under_the_view_skips_uncompleted_and_already_settled_writes_on_event_seen(
    ) {
        use crate::submit::HoldAt;
        use crate::tests::command::on_device::Latch;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        let _recording = Recording::start();
        const LEN: u64 = 64;
        each_device_under_the_view(|name, _, device, _| {
            let atom = atom(name, &device);
            let counters = Seen {
                name,
                device: &device,
            };
            let queue_a = device.new_command_queue(4).expect("queue a");
            let queue_b = device.new_command_queue(4).expect("queue b");
            let queue_c = device.new_command_queue(4).expect("queue c");
            let block_a = (device.take_block(MemoryClass::Shared, 1)).expect("block a");
            let block_b = (device.take_block(MemoryClass::Shared, 1)).expect("block b");
            let block_c = (device.take_block(MemoryClass::Shared, 1)).expect("block c");
            let buf_a = (device.new_buffer(block_a.id, 0, LEN, Some(0))).expect("buf a");
            let buf_b = (device.new_buffer(block_b.id, 0, LEN, Some(0))).expect("buf b");
            let buf_c = (device.new_buffer(block_c.id, 0, LEN, Some(0))).expect("buf c");
            // First fills so the counted ones meet no first use.
            fill(name, &queue_a, &buf_a, 0..LEN, 1);
            fill(name, &queue_b, &buf_b, 0..LEN, 2);
            fill(name, &queue_c, &buf_c, 0..LEN, 3);
            let event_a = shared_event(&device);
            let event_b = shared_event(&device);
            let widened_a = atoms(block_a.offset, LEN, atom);
            let widened_b = atoms(block_b.offset, LEN, atom);
            let widened_c = atoms(block_c.offset, LEN, atom);

            // Phase 1: unsubmitted waiting cb_b + completed in-flight cb_a (rounds held).
            let rounds = device.core().done.hold_rounds();

            let cb_b = queue_b.command_buffer().expect("cb b");
            (cb_b.encode_wait_for_event(event_b.as_event(), 1)).expect("wait b");
            let mut enc_b = cb_b.blit_command_encoder().expect("enc b");
            (enc_b.fill_buffer(&buf_b, 0..LEN, 0x5b))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            enc_b.end_encoding();
            cb_b.commit().expect("commit b");

            let before_a = counters.metrics();
            let cb_a = queue_a.command_buffer().expect("cb a");
            let mut enc_a = cb_a.blit_command_encoder().expect("enc a");
            (enc_a.fill_buffer(&buf_a, 0..LEN, 0x4a))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            enc_a.end_encoding();
            (cb_a.encode_signal_event(event_a.as_event(), 1)).expect("signal a 1");
            cb_a.commit().expect("commit a");

            let met_a1 = (event_a.wait_until_signaled_value(1, PATIENCE)).expect("wait a 1");
            let after_first_event = counters.metrics();
            let a_bytes = bytes_of(&buf_a);
            let a_status = cb_a.status();

            // Another GPU signal while cb_a is still in flight and cb_b is still waiting must
            // settle neither cb_a (already settled at its final segment) nor cb_b (not completed).
            let cb_sig = queue_a.command_buffer().expect("cb sig");
            (cb_sig.encode_signal_event(event_a.as_event(), 2)).expect("signal a 2");
            cb_sig.commit().expect("commit sig");
            let met_a2 = (event_a.wait_until_signaled_value(2, PATIENCE)).expect("wait a 2");
            let after_second_event = counters.metrics();

            // Release rounds and event_b before asserting so a failure never leaves work hung.
            drop(rounds);
            finished(name, &cb_a);
            finished(name, &cb_sig);
            let after_a_retire = counters.metrics();

            event_b.set_signaled_value(1);
            finished(name, &cb_b);
            let after_b = counters.metrics();
            let b_bytes = bytes_of(&buf_b);

            assert!(met_a1 && met_a2, "{name}: event_a signals reached");
            assert_eq!(cb_a.error(), None, "{name}: cb_a");
            assert_eq!(cb_b.error(), None, "{name}: cb_b");
            assert_eq!(
                calls(&before_a, &after_first_event),
                [
                    2,
                    2 * widened_a,
                    1,
                    widened_a,
                    0,
                    widened_a,
                    0,
                    widened_a,
                    0
                ],
                "{name}: event_a=1 flushes cb_a and settles cb_a alone (skipping waiting cb_b)"
            );
            assert!(
                a_bytes.iter().all(|&b| b == 0x4a),
                "{name}: cb_a's bytes visible at event_a=1"
            );
            assert_ne!(
                a_status,
                CommandBufferStatus::Completed,
                "{name}: cb_a still in flight while rounds are held"
            );
            assert_eq!(
                calls(&after_first_event, &after_second_event),
                [0; 9],
                "{name}: second event neither re-settles cb_a nor settles uncompleted cb_b"
            );
            assert_eq!(
                calls(&after_second_event, &after_a_retire),
                [0; 9],
                "{name}: cb_a retirement skips duplicate settle"
            );
            assert_eq!(
                calls(&after_a_retire, &after_b),
                one_submission(widened_b, widened_b),
                "{name}: cb_b flushes on submission and settles once on retirement"
            );
            assert!(
                b_bytes.iter().all(|&b| b == 0x5b),
                "{name}: cb_b's bytes visible at retirement"
            );

            // Phase 2: submitted-but-uncompleted cb_c held on the GPU via Latch is also skipped
            // when earlier cb_a2 signals event_a=3.
            let rounds2 = device.core().done.hold_rounds();
            let before_p2 = counters.metrics();
            let cb_a2 = queue_a.command_buffer().expect("cb a2");
            let mut enc_a2 = cb_a2.blit_command_encoder().expect("enc a2");
            (enc_a2.fill_buffer(&buf_a, 0..LEN, 0x4b))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            enc_a2.end_encoding();
            (cb_a2.encode_signal_event(event_a.as_event(), 3)).expect("signal a 3");
            let a2_submitted = Arc::new(AtomicBool::new(false));
            let a2_flag = Arc::clone(&a2_submitted);
            (cb_a2.add_submitted_handler(move |_| a2_flag.store(true, Ordering::Release)))
                .expect("a2 submitted handler");
            cb_a2.commit().expect("commit a2");
            within("cb_a2 submitted", || a2_submitted.load(Ordering::Acquire));

            let latch = Latch::on_the_next(&device, HoldAt::First);
            let cb_c = queue_c.command_buffer().expect("cb c");
            let mut enc_c = cb_c.blit_command_encoder().expect("enc c");
            (enc_c.fill_buffer(&buf_c, 0..LEN, 0x6c))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            enc_c.end_encoding();
            let c_submitted = Arc::new(AtomicBool::new(false));
            let c_flag = Arc::clone(&c_submitted);
            (cb_c.add_submitted_handler(move |_| c_flag.store(true, Ordering::Release)))
                .expect("c submitted handler");
            cb_c.commit().expect("commit c");
            within("cb_c submitted", || c_submitted.load(Ordering::Acquire));

            let met_a3 = (event_a.wait_until_signaled_value(3, PATIENCE)).expect("wait a 3");
            let after_a3 = counters.metrics();
            let a2_bytes = bytes_of(&buf_a);

            // Drop rounds2 before latch (Latch::drop calls wait_idle).
            drop(rounds2);
            drop(latch);
            finished(name, &cb_a2);
            finished(name, &cb_c);
            let after_c = counters.metrics();
            let c_bytes = bytes_of(&buf_c);

            assert!(met_a3, "{name}: event_a reached 3");
            assert_eq!(cb_a2.error(), None, "{name}: cb_a2");
            assert_eq!(cb_c.error(), None, "{name}: cb_c");
            let p2_event = calls(&before_p2, &after_a3);
            assert_eq!(
                [p2_event[2], p2_event[3], p2_event[4]],
                [1, widened_a, 0],
                "{name}: event_a=3 settles cb_a2 alone (skipping submitted-but-held cb_c)"
            );
            assert_eq!(
                p2_event[5..],
                [widened_a + widened_c, 0, widened_a, 0],
                "{name}: reach flushes cb_a2 and cb_c; event settle covers cb_a2 alone"
            );
            assert!(
                a2_bytes.iter().all(|&b| b == 0x4b),
                "{name}: cb_a2's bytes visible at event_a=3"
            );
            assert_eq!(
                calls(&after_a3, &after_c),
                [1, widened_c, 1, widened_c, 0, 0, widened_c, 0, 0],
                "{name}: cb_a2 skips retirement settle; cb_c settles once on retirement"
            );
            assert!(
                c_bytes.iter().all(|&b| b == 0x6c),
                "{name}: cb_c's bytes visible at retirement"
            );
        });
    }

    /// Under the view: a split command buffer paused between its first signal and its wait is not
    /// re-settled when an unrelated event advances on another queue, settles its second segment
    /// when that segment's signal is seen, and skips a duplicate settle on retirement.
    #[test]
    fn every_device_opened_under_the_view_does_not_resettle_a_waiting_split_command_buffer() {
        let _recording = Recording::start();
        const LEN: u64 = 64;
        each_device_under_the_view(|name, _, device, _| {
            let atom = atom(name, &device);
            let counters = Seen {
                name,
                device: &device,
            };
            let queue_a = device.new_command_queue(4).expect("queue a");
            let queue_b = device.new_command_queue(4).expect("queue b");
            let block = (device.take_block(MemoryClass::Shared, 1)).expect("block");
            let buffer = (device.new_buffer(block.id, 0, LEN, Some(0))).expect("buffer");
            fill(name, &queue_a, &buffer, 0..LEN, 1);
            let event_a = shared_event(&device);
            let event_b = shared_event(&device);
            let widened = atoms(block.offset, LEN, atom);

            let cb = queue_a.command_buffer().expect("split cb");
            let mut enc1 = cb.blit_command_encoder().expect("enc 1");
            (enc1.fill_buffer(&buffer, 0..LEN, 0x61))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            enc1.end_encoding();
            (cb.encode_signal_event(event_a.as_event(), 1)).expect("signal 1");
            (cb.encode_wait_for_event(event_a.as_event(), 2)).expect("wait 2");
            let mut enc2 = cb.blit_command_encoder().expect("enc 2");
            (enc2.fill_buffer(&buffer, 0..LEN, 0x62))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            enc2.end_encoding();
            (cb.encode_signal_event(event_a.as_event(), 3)).expect("signal 3");
            cb.commit().expect("commit split");

            let met_1 = (event_a.wait_until_signaled_value(1, PATIENCE)).expect("wait a 1");
            let seg1_bytes = bytes_of(&buffer);

            let before_other = counters.metrics();
            let cb_other = queue_b.command_buffer().expect("other cb");
            (cb_other.encode_signal_event(event_b.as_event(), 1)).expect("signal b 1");
            cb_other.commit().expect("commit other");
            let met_other = (event_b.wait_until_signaled_value(1, PATIENCE)).expect("wait b 1");
            finished(name, &cb_other);
            let after_other = counters.metrics();

            // Hold completion rounds so segment 2's signal is observed before retirement.
            let rounds = device.core().done.hold_rounds();
            event_a.set_signaled_value(2);
            let met_3 = (event_a.wait_until_signaled_value(3, PATIENCE)).expect("wait a 3");
            let after_seg2_event = counters.metrics();
            let seg2_bytes = bytes_of(&buffer);

            drop(rounds);
            finished(name, &cb);
            let after_done = counters.metrics();

            assert!(met_1 && met_other && met_3, "{name}: events signaled");
            assert_eq!(cb.error(), None, "{name}: split cb");
            assert!(
                seg1_bytes.iter().all(|&b| b == 0x61),
                "{name}: segment 1 bytes visible"
            );
            assert_eq!(
                calls(&before_other, &after_other),
                [0; 9],
                "{name}: unrelated event does not re-settle paused split command buffer"
            );
            assert_eq!(
                calls(&after_other, &after_seg2_event),
                [2, 2 * widened, 1, widened, 0, widened, 0, widened, 0],
                "{name}: segment 2 flushes on submission and settles once on event_a=3"
            );
            assert!(
                seg2_bytes.iter().all(|&b| b == 0x62),
                "{name}: segment 2 bytes visible at event_a=3"
            );
            assert_eq!(
                calls(&after_seg2_event, &after_done),
                [0; 9],
                "{name}: split cb retirement skips duplicate settle after segment 2 event"
            );
        });
    }

    /// Under the view: an invalidate that failed leaves the command buffer's writes to be settled
    /// again. One that failed as a shared event's value was seen is made again as the event's next
    /// value is seen, and one that failed as an end was seen as the command buffer completes; the
    /// completion behind a settle that went well makes none.
    #[test]
    fn every_device_opened_under_the_view_settles_again_what_a_failed_call_left() {
        let _recording = Recording::start();
        const LEN: u64 = 64;
        each_device_under_the_view(|name, _, device, _| {
            let atom = atom(name, &device);
            let counters = Seen {
                name,
                device: &device,
            };
            let handle = device.core().device.handle();
            let queue = device.new_command_queue(4).expect("a queue");
            let block = (device.take_block(MemoryClass::Shared, 1)).expect("a block");
            let buffer = (device.new_buffer(block.id, 0, LEN, Some(0))).expect("a buffer");
            // The first fill, so the counted ones meet no first use.
            fill(name, &queue, &buffer, 0..LEN, 1);
            let event = shared_event(&device);
            let widened = atoms(block.offset, LEN, atom);
            let signalled = |value, filled: Option<u8>| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                if let Some(byte) = filled {
                    let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
                    (encoder.fill_buffer(&buffer, 0..LEN, byte))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    encoder.end_encoding();
                }
                (command_buffer.encode_signal_event(event.as_event(), value)).expect("a signal");
                command_buffer.commit().expect("a commit");
                command_buffer
            };

            // The completion side held, so that each value and the end are seen in flight.
            let before = counters.metrics();
            let rounds = device.core().done.hold_rounds();
            fail_next_invalidate(handle);
            let filled = signalled(1, Some(0x51));
            let first = (event.wait_until_signaled_value(1, PATIENCE)).expect("a wait");
            let failed = counters.metrics();
            let empty = signalled(2, None);
            let second = (event.wait_until_signaled_value(2, PATIENCE)).expect("a wait");
            let again = counters.metrics();
            let bytes = bytes_of(&buffer);
            drop(rounds);
            finished(name, &filled);
            finished(name, &empty);
            let completed = counters.metrics();

            let rounds = device.core().done.hold_rounds();
            fail_next_invalidate(handle);
            let ended = signalled(3, Some(0x52));
            within("the end", || ended.reached_end());
            let end_failed = counters.metrics();
            drop(rounds);
            finished(name, &ended);
            let end_completed = counters.metrics();

            assert!(first && second, "{name}: the values seen");
            for command_buffer in [&filled, &empty, &ended] {
                assert_eq!(command_buffer.error(), None, "{name}");
            }
            assert_eq!(
                calls(&before, &failed),
                [2, 2 * widened, 1, widened, 1, widened, 0, widened, 0],
                "{name}: the settle that failed as the first value was seen"
            );
            assert_eq!(
                calls(&failed, &again),
                [1, widened, 1, widened, 0, 0, 0, widened, 0],
                "{name}: the settle made again as the second value was seen"
            );
            assert!(
                bytes.iter().all(|&byte| byte == 0x51),
                "{name}: the fill's bytes past it"
            );
            assert_eq!(
                calls(&again, &completed),
                [0; 9],
                "{name}: none at the completion behind it"
            );
            assert_eq!(
                calls(&completed, &end_failed),
                [2, 2 * widened, 1, widened, 1, widened, widened, 0, 0],
                "{name}: the settle that failed as the end was seen"
            );
            assert_eq!(
                calls(&end_failed, &end_completed),
                [1, widened, 1, widened, 0, 0, widened, 0, 0],
                "{name}: the settle made again at the completion"
            );
            assert!(
                bytes_of(&buffer).iter().all(|&byte| byte == 0x52),
                "{name}: the second fill's bytes past the completion"
            );
        });
    }

    /// Under the view, the route of a glyph or tile upload: a blit of a sub-range of a 4 KiB
    /// Shared source in a pool block, at an offset of 64 there, its rows 100 bytes apart (no
    /// multiple of 64), into an R8 texture over a Shared buffer that is also a render attachment,
    /// whose buffer the host then reads. The host writes the source right before the commit. The
    /// submission's flush counts the source by its copied byte span widened to the atom, with the texture's
    /// buffer; the completion flushes and invalidates the texture's buffer, which then holds the
    /// source's rows in the region and the zeros of its make elsewhere. From a source of the same
    /// layout in host memory's import, whose type is host-coherent, the submission flushes the
    /// texture's buffer alone, and the completion settles it as before. A device that imports no
    /// host memory, or whose host-pointer query offers no type coherent under the view, refuses
    /// the import, with its refusal, which is printed.
    #[test]
    fn every_device_opened_under_the_view_flushes_an_uploads_source_and_settles_its_texture() {
        let _recording = Recording::start();
        const SOURCE: u64 = 4096;
        const AT: u64 = 64;
        const HEIGHT: u32 = 16;
        // The region: its rows in the source, its place and size in the texture.
        const LAYOUT: BufferLayout = BufferLayout {
            offset: 5,
            bytes_per_row: 100,
            bytes_per_image: 0,
        };
        const ORIGIN: [u32; 2] = [3, 2];
        const SIZE: [u32; 2] = [90, 12];
        each_device_under_the_view(|name, _, device, _| {
            let atom = atom(name, &device);
            let counters = Seen {
                name,
                device: &device,
            };
            let format = PixelFormat::R8Unorm;
            let align = (device.minimum_linear_texture_alignment(format))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            // Rows of the device's own pitch, a row of texels each.
            let pitch = align.max(256);
            let width = u32::try_from(pitch).expect("a width");
            let len = pitch * u64::from(HEIGHT);
            let mut d = TextureDescriptor::new(TextureType::Type2D, format, width, HEIGHT);
            d.usage = TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET;
            let _grant = (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let block = (device.take_block(MemoryClass::Shared, len)).expect("a block");
            let buffer = (device.new_buffer(block.id, 0, len, Some(0))).expect("a buffer");
            let texture = (buffer.new_texture(&d, Some(4096), 0, pitch))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let form = match texture.copied_over() {
                Some(_) => "an image of its own",
                None => "in place",
            };
            let queue = device.new_command_queue(4).expect("a queue");
            let upload = |source: &Buffer, host: &[u8]| {
                write(source, host);
                let before = counters.metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
                let size = [SIZE[0], SIZE[1], 1];
                let to = TexturePlace {
                    origin: [ORIGIN[0], ORIGIN[1], 0],
                    ..TexturePlace::default()
                };
                (encoder.copy_from_buffer(source, LAYOUT, size, &texture, to))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                encoder.end_encoding();
                ran(name, &command_buffer);
                calls(&before, &counters.metrics())
            };
            // The texture's buffer once the region took `host`'s rows: the zeros of its make
            // elsewhere.
            let expected = |host: &[u8]| {
                let mut bytes = vec![0; len as usize];
                for row in 0..u64::from(SIZE[1]) {
                    let from = (LAYOUT.offset + row * LAYOUT.bytes_per_row) as usize;
                    let to = ((u64::from(ORIGIN[1]) + row) * pitch + u64::from(ORIGIN[0])) as usize;
                    let span = SIZE[0] as usize;
                    bytes[to..to + span].copy_from_slice(&host[from..from + span]);
                }
                bytes
            };
            let into = atoms(block.offset, len, atom);
            let upload_span = (u64::from(SIZE[1]) - 1) * LAYOUT.bytes_per_row + u64::from(SIZE[0]);
            let shared = (device.take_block(MemoryClass::Shared, 1)).expect("a pool block");
            let source = (device.new_buffer(shared.id, AT, SOURCE, None)).expect("a buffer");
            let from = atoms(shared.offset + AT + LAYOUT.offset, upload_span, atom);
            // The first upload takes the first uses; the second is counted.
            upload(&source, &pattern(SOURCE, 1));
            let host = pattern(SOURCE, 2);
            let made = upload(&source, &host);
            println!(
                "coherence_upload: {name}: into an R8 attachment over a Shared buffer ({form}), \
                 from a Shared source: {made:?}; before the submission {} bytes: the source \
                 {from}, the texture's buffer {into}",
                made[1] - made[3]
            );
            assert_eq!(
                made,
                one_submission(from + into, into),
                "{name}: the submission flushes the source and the texture's buffer; the \
                 completion settles the texture's buffer"
            );
            assert_eq!(
                made[1] - made[3],
                from + into,
                "{name}: the flush before the submission counts the source's bytes"
            );
            assert!(
                bytes_of(&buffer) == expected(&host),
                "{name}: the source's rows in the region, the zeros elsewhere"
            );

            let Some((_, alignment)) = device.core().imports.host.as_ref() else {
                skipped(name, "imports no host memory");
                return;
            };
            let imported = (AT + SOURCE).next_multiple_of(*alignment);
            let (pointer, mapping) = host_memory(imported, *alignment);
            let (release, released) = releasing();
            // SAFETY: the memory is the test's, allocated until it frees it after the import's
            // release, or at once where the import is refused.
            let (import, _) = match unsafe { device.import_host_memory(pointer, imported, release) }
            {
                Ok(import) => import,
                Err(error @ Error::Limit(Limit::ImportType { .. })) => {
                    free(mapping);
                    skipped(name, format_args!("an import under the view: {error}"));
                    return;
                }
                Err(error) => panic!("{name}: an import: {error}"),
            };
            let source = (device.new_buffer(import.id, AT, SOURCE, None)).expect("a buffer");
            upload(&source, &pattern(SOURCE, 3));
            let host = pattern(SOURCE, 4);
            let made = upload(&source, &host);
            println!(
                "coherence_upload: {name}: from an imported source {made:?}; the texture's \
                 buffer {into} bytes"
            );
            assert_eq!(
                made,
                one_submission(into, into),
                "{name}: an imported source takes no call; the texture's buffer is flushed and \
                 settled"
            );
            assert!(
                bytes_of(&buffer) == expected(&host),
                "{name}: the imported source's rows in the region, the zeros elsewhere"
            );
            drop((source, import));
            wait_until(&device, "the release", || released.load(Ordering::SeqCst));
            free(mapping);
        });
    }

    /// Under the view, a range a submission only writes, flushed before that submission: a new
    /// Shared buffer, zeroed by the host at its make, which the GPU alone writes in the first
    /// submission that reaches it, as a blit's destination (a copy from a Private buffer a fill
    /// wrote) and as a render pass's attachment (a texture over it, cleared). The submission's
    /// flush counts the buffer by its bytes widened to the atom, so the host's zeros reach the
    /// device before the GPU writes there, and nothing of the host's is left to land over the
    /// GPU's bytes at the completion's flush; the completion flushes and invalidates it. The host
    /// reads the GPU's bytes, not the zeros.
    #[test]
    fn every_device_opened_under_the_view_flushes_a_range_a_submission_only_writes_before_it() {
        let _recording = Recording::start();
        const AT: u64 = 192;
        const LEN: u64 = 1000;
        const HEIGHT: u32 = 4;
        each_device_under_the_view(|name, _, device, _| {
            let atom = atom(name, &device);
            let counters = Seen {
                name,
                device: &device,
            };
            settled(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let private = (device.take_block(MemoryClass::Private, 1)).expect("a block");
            let filled = (device.new_buffer(private.id, 0, LEN, None)).expect("a buffer");
            fill(name, &queue, &filled, 0..LEN, 0x6b);

            let shared = (device.take_block(MemoryClass::Shared, 1)).expect("a block");
            let written = (device.new_buffer(shared.id, AT, LEN, Some(0))).expect("a buffer");
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
            (encoder.copy_from_buffer_to_buffer(&filled, 0, &written, 0, LEN))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            encoder.end_encoding();
            ran(name, &command_buffer);
            let copied = calls(&before, &counters.metrics());
            let into = atoms(shared.offset + AT, LEN, atom);

            let format = PixelFormat::RGBA8Unorm;
            let align = (device.minimum_linear_texture_alignment(format))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let row = align.max(256);
            let len = row * u64::from(HEIGHT);
            let width = u32::try_from(row / 4).expect("a width");
            let mut d = TextureDescriptor::new(TextureType::Type2D, format, width, HEIGHT);
            d.usage = TextureUsage::RENDER_TARGET;
            let _grant = (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let block = (device.take_block(MemoryClass::Shared, len)).expect("a block");
            let attached = (device.new_buffer(block.id, 0, len, Some(0))).expect("a buffer");
            let texture = (attached.new_texture(&d, Some(4096), 0, row))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let form = match texture.copied_over() {
                Some(_) => "an image of its own",
                None => "in place",
            };
            let mut pass = RenderPassDescriptor::default();
            let color = &mut pass.color_attachments[0];
            color.texture = Some(texture.clone());
            color.load_action = LoadAction::Clear;
            color.clear_color = ClearColor::new(1.0, 0.0, 1.0, 1.0);
            let before = counters.metrics();
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let encoder = (command_buffer.render_command_encoder(&pass))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            encoder.end_encoding();
            ran(name, &command_buffer);
            let cleared = calls(&before, &counters.metrics());
            let over = atoms(block.offset, len, atom);
            println!(
                "coherence_written: {name}: a copy into a new Shared buffer {copied:?}, before \
                 the submission {} bytes, the buffer {into}; a clear of an attachment over one \
                 ({form}) {cleared:?}, before the submission {} bytes, the buffer {over}",
                copied[1] - copied[3],
                cleared[1] - cleared[3]
            );
            for (what, made, bytes) in [
                ("a blit's destination", copied, into),
                ("an attachment's buffer", cleared, over),
            ] {
                assert_eq!(
                    made,
                    one_submission(bytes, bytes),
                    "{name}: {what}: flushed before the submission and settled at the completion"
                );
                assert_eq!(
                    made[1] - made[3],
                    bytes,
                    "{name}: {what}: the flush before the submission counts the bytes it only \
                     writes"
                );
            }
            assert!(
                bytes_of(&written).iter().all(|&byte| byte == 0x6b),
                "{name}: the copy's bytes, not the zeros"
            );
            assert!(
                (bytes_of(&attached).chunks(4)).all(|texel| texel == [255, 0, 255, 255]),
                "{name}: the clear's texels, not the zeros"
            );
        });
    }

    /// Under the view: a texture over a Shared buffer that a kernel writes through its bound slot
    /// (`copy_over`'s `fill`), at the device's own pitch and in an image of its own at one
    /// alignment past it, the texture's one use in its command buffer. The dispatch's submission
    /// flushes the texture's buffer over its atoms, and its completion flushes and invalidates it:
    /// the kernel's write of the texture names the buffer, which the kernel writes where the
    /// texture is in place and the copy back that ends the segment writes where it is an image of
    /// its own (`crate::over`). The buffer then holds the kernel's texels.
    #[test]
    fn every_device_opened_under_the_view_settles_the_buffer_under_a_texture_a_kernel_writes() {
        let _recording = Recording::start();
        const HEIGHT: u32 = 4;
        let bitcode = llvm_assemble_text(FILL);
        let library = Library::from_air(&bitcode).expect("the library");
        let function = library.function("fill").expect("the kernel");
        let kernel = ComputePipelineDescriptor::new(StageSource::Function(
            FunctionDescriptor::new(function),
        ));
        each_device_under_the_view(|name, _, device, _| {
            let atom = atom(name, &device);
            let counters = Seen {
                name,
                device: &device,
            };
            let fill = (device
                .new_compute_pipeline_state(&kernel, crate::tests::no_constexpr_samplers))
            .unwrap_or_else(|error| panic!("{name}: fill: {error}"));
            let format = PixelFormat::RGBA8Unorm;
            let align = (device.minimum_linear_texture_alignment(format))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            // Rows of the device's own pitch, a row of texels each.
            let row = align.max(256);
            let width = u32::try_from(row / 4).expect("a width");
            let mut d = TextureDescriptor::new(TextureType::Type2D, format, width, HEIGHT);
            d.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
            let _grant = (device.grant_indices(IndexClass::Texture, 4096, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            // `fill`'s texel, (0.2, 0.4, 0.6, 0.8) as RGBA8Unorm codes.
            let texels = [51, 102, 153, 204].repeat((row / 4) as usize * HEIGHT as usize);
            let mut indices = 4096..;
            let mut seeds = 1..;
            for pitch in [row, row + align] {
                let len = pitch * u64::from(HEIGHT);
                let block = (device.take_block(MemoryClass::Shared, len)).expect("a block");
                let buffer = (device.new_buffer(block.id, 0, len, None)).expect("a buffer");
                let texture = (buffer.new_texture(&d, indices.next(), 0, pitch))
                    .unwrap_or_else(|error| panic!("{name}: pitch {pitch}: {error}"));
                let form = match texture.copied_over() {
                    Some(_) => "an image of its own",
                    None => "in place",
                };
                assert!(
                    pitch == row || texture.copied_over().is_some(),
                    "{name}: one alignment past the device's pitch: an image of its own"
                );
                // Writes the host's bytes into the buffer, then runs `fill` over the texture in a
                // command buffer of its own: the calls it made.
                let dispatch = |host: &[u8]| {
                    write(&buffer, host);
                    let before = counters.metrics();
                    dispatched_on(name, &queue, &fill, |encoder| {
                        encoder.set_texture(Some(&texture), 0)?;
                        encoder.dispatch_threads([width, HEIGHT, 1], [16, 1, 1])
                    });
                    calls(&before, &counters.metrics())
                };
                // The first dispatch takes the texture's first use; the second is counted.
                dispatch(&pattern(len, seeds.next().expect("a seed")));
                let made = dispatch(&pattern(len, seeds.next().expect("a seed")));
                let own = atoms(block.offset, len, atom);
                println!(
                    "coherence_kernel_over: {name}: {form}, pitch {pitch}: {made:?}; the \
                     texture's buffer {own} bytes"
                );
                assert_eq!(
                    made,
                    one_submission(own, own),
                    "{name}: {form}: the submission flushes the texture's buffer; the completion \
                     settles it, as the kernel's write of the texture names it"
                );
                assert!(
                    rows(&bytes_of(&buffer), (row, pitch, HEIGHT)) == texels,
                    "{name}: {form}: the kernel's texels in the buffer"
                );
            }
        });
    }

    /// Under the view: a texture over a Shared buffer that a fragment function writes through its
    /// bound texture slot (`examples/lost_writes`' `lw_late_write` over `lw_cover`'s triangle,
    /// which covers the target), at the device's own pitch and in an image of its own at one
    /// alignment past it, the texture's one use in its command buffer beside a Private target and
    /// a Private run count. The draw's submission flushes the texture's buffer over its atoms,
    /// and its completion flushes and invalidates it: the draw's write of the texture names the
    /// buffer, which the fragment writes where the texture is in place and the copy back that
    /// ends the segment writes where it is an image of its own (`crate::over`). The buffer then
    /// holds each pixel's coordinates, `(x, y, 0.25, 1)`.
    #[test]
    fn every_device_opened_under_the_view_settles_the_buffer_under_a_texture_a_draw_writes() {
        let _recording = Recording::start();
        const HEIGHT: u32 = 4;
        let writes = draw::library(&fixtures_dir().join("examples/lost_writes.ll"));
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                writes.function(name).expect("the function"),
            ))
        };
        let mut d = RenderPipelineDescriptor::new(function("lw_cover"));
        d.fragment = Some(function("lw_late_write"));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        each_device_under_the_view(|name, _, device, _| {
            let atom = atom(name, &device);
            let counters = Seen {
                name,
                device: &device,
            };
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let drawn = draw::state(name, &device, &d);
            let format = PixelFormat::RGBA32Float;
            let align = (device.minimum_linear_texture_alignment(format))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            // Rows of the device's own pitch, a row of texels each.
            let row = align.max(256);
            let width = u32::try_from(row / 16).expect("a width");
            let mut t = TextureDescriptor::new(TextureType::Type2D, format, width, HEIGHT);
            t.usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
            let mut target =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, width, HEIGHT);
            target.usage = TextureUsage::RENDER_TARGET;
            target.storage_mode = StorageMode::Private;
            let target = (device.new_texture_for_views(&target))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let private = (device.take_block(MemoryClass::Private, 256)).expect("a block");
            let runs = (device.new_buffer(private.id, 0, 4, None)).expect("a buffer");
            let _grant = (device.grant_indices(IndexClass::Texture, 4096, 2))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let queue = device.new_command_queue(4).expect("a queue");
            // Each pixel's coordinates, as `lw_late_write` writes them.
            let texels: Vec<u8> = (0..HEIGHT)
                .flat_map(|y| (0..width).flat_map(move |x| [x as f32, y as f32, 0.25, 1.0]))
                .flat_map(f32::to_le_bytes)
                .collect();
            let mut indices = 4096..;
            let mut seeds = 1..;
            for pitch in [row, row + align] {
                let len = pitch * u64::from(HEIGHT);
                let block = (device.take_block(MemoryClass::Shared, len)).expect("a block");
                let buffer = (device.new_buffer(block.id, 0, len, None)).expect("a buffer");
                let texture = (buffer.new_texture(&t, indices.next(), 0, pitch))
                    .unwrap_or_else(|error| panic!("{name}: pitch {pitch}: {error}"));
                let form = match texture.copied_over() {
                    Some(_) => "an image of its own",
                    None => "in place",
                };
                assert!(
                    pitch == row || texture.copied_over().is_some(),
                    "{name}: one alignment past the device's pitch: an image of its own"
                );
                // Writes the host's bytes into the buffer, then draws the triangle that writes
                // the texture in a command buffer of its own: the calls it made.
                let drawing = |host: &[u8]| {
                    write(&buffer, host);
                    let before = counters.metrics();
                    let command_buffer = queue.command_buffer().expect("a command buffer");
                    let mut encoder = (command_buffer
                        .render_command_encoder(&draw::pass(&target, None)))
                    .unwrap_or_else(|error| panic!("{name}: {form}: {error}"));
                    ok(encoder.set_render_pipeline_state(&drawn));
                    encoder.set_cull_mode(CullMode::None);
                    ok(encoder.set_fragment_texture(Some(&texture), 0));
                    ok(encoder.set_fragment_buffer(Some(&runs), 0, 0));
                    ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                    encoder.end_encoding();
                    ran(name, &command_buffer);
                    calls(&before, &counters.metrics())
                };
                // The first draw takes the texture's first use; the second is counted.
                drawing(&pattern(len, seeds.next().expect("a seed")));
                let made = drawing(&pattern(len, seeds.next().expect("a seed")));
                let own = atoms(block.offset, len, atom);
                println!(
                    "coherence_render_over: {name}: {form}, pitch {pitch}: {made:?}; the \
                     texture's buffer {own} bytes"
                );
                assert_eq!(
                    made,
                    one_submission(own, own),
                    "{name}: {form}: the submission flushes the texture's buffer; the completion \
                     settles it, as the draw's write of the texture names it"
                );
                assert!(
                    rows(&bytes_of(&buffer), (u64::from(width) * 16, pitch, HEIGHT)) == texels,
                    "{name}: {form}: the fragments' texels in the buffer"
                );
            }
        });
    }

    /// Under the view: a buffer in a Shared block that `ab_address` reaches only through an
    /// address the host wrote into the constant buffer at buffer 0, the block declared with
    /// `CommandBuffer::declare_read_block` and named by no encoder call. The dispatch's
    /// submission flushes the whole block with the two bound buffers; its completion flushes and
    /// invalidates the bound buffer the kernel writes and none of the declared block, which the
    /// declaration does not count as written, nor does `CommandBuffer::wrote_block` but where the
    /// command buffer writes through something other than its bound slots. The kernel reads the
    /// words the host wrote in the block.
    #[test]
    fn every_device_opened_under_the_view_flushes_a_block_declared_read_and_settles_none_of_it() {
        let _recording = Recording::start();
        let library = fixture("ab_pointers");
        each_device_under_the_view(|name, _, device, _| {
            let atom = atom(name, &device);
            let counters = Seen {
                name,
                device: &device,
            };
            let state = ab_address(name, &device, &library);
            let queue = device.new_command_queue(4).expect("a queue");
            let bound = (device.take_block(MemoryClass::Shared, 1)).expect("a block");
            let held = (device.new_buffer(bound.id, 0, 8, Some(0))).expect("a buffer");
            let out = (device.new_buffer(bound.id, 256, WORDS, Some(0))).expect("a buffer");
            let block = (device.take_block(MemoryClass::Shared, 1)).expect("a block");
            let inside = (device.new_buffer(block.id, 4096, WORDS, None)).expect("a buffer");
            write(&held, &inside.gpu_address().to_le_bytes());
            let both = atoms(bound.offset, 8, atom) + atoms(bound.offset + 256, WORDS, atom);
            let into = atoms(bound.offset + 256, WORDS, atom);
            let whole = atoms(block.offset, block.len, atom);
            let dispatch = |host: &[u8]| {
                write(&inside, host);
                let before = counters.metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                (command_buffer.declare_read_block(block.id))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                encoder.set_compute_pipeline_state(&state).expect("a state");
                encoder.set_buffer(Some(&held), 0, 0).expect("held");
                encoder.set_buffer(Some(&out), 0, 1).expect("out");
                (encoder.dispatch_threadgroups([2, 1, 1], [THREADS / 2, 1, 1]))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                encoder.end_encoding();
                assert_eq!(
                    command_buffer.wrote_block(block.id),
                    command_buffer.writes_unbound(),
                    "{name}: the declared block is written only by the conservative answer"
                );
                ran(name, &command_buffer);
                calls(&before, &counters.metrics())
            };
            // The first dispatch takes the first uses; the second is counted.
            dispatch(&pattern(WORDS, 1));
            let host = pattern(WORDS, 2);
            let made = dispatch(&host);
            println!(
                "coherence_read_block: {name}: {made:?}; the declared block {whole} bytes, the \
                 bound buffers {both}"
            );
            assert_eq!(
                made,
                one_submission(both + whole, into),
                "{name}: the submission flushes the declared block with the bound buffers; the \
                 completion settles only the buffer the kernel writes"
            );
            assert_eq!(bytes_of(&out), host, "{name}: the words read");
        });
    }

    /// Under the view: a render target placed in a Shared heap's block, cleared by a pass with no
    /// `use_heap`. On a device with unified memory its image lies in the block
    /// (`Device::new_heap_texture`): the pass's submission flushes the image's bytes there, its
    /// completion flushes and invalidates them, and `CommandBuffer::wrote_block` names the block
    /// before the commit. On a device without, it is an image of its own in device memory: no
    /// call names it, and the block is not written. The texture holds the clear.
    #[test]
    fn every_device_opened_under_the_view_settles_a_heap_target_rendered_with_no_use_heap() {
        let _recording = Recording::start();
        const SIDE: u32 = 16;
        each_device_under_the_view(|name, _, device, _| {
            let atom = atom(name, &device);
            let counters = Seen {
                name,
                device: &device,
            };
            let queue = device.new_command_queue(4).expect("a queue");
            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, SIDE, SIDE);
            d.usage = TextureUsage::RENDER_TARGET;
            d.storage_mode = StorageMode::Shared;
            let fit = (device.heap_texture_size_and_align(&d))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let block = (device.take_block(MemoryClass::Shared, fit.size)).expect("a heap's block");
            let heap = HeapRange {
                block: block.id,
                offset: 0,
                len: block.len,
            };
            let _grant = (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let texture = (device.new_heap_texture(&d, Some(4096), heap, 0))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            // Its image's bytes in the block, where it lies there.
            let placed = texture.bound().map(|span| span.len);
            assert_eq!(
                placed.is_some(),
                device.has_unified_memory(),
                "{name}: in the heap's block exactly where the device has unified memory"
            );
            let render = || {
                let before = counters.metrics();
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut pass = RenderPassDescriptor::default();
                let color = &mut pass.color_attachments[0];
                color.texture = Some(texture.clone());
                color.load_action = LoadAction::Clear;
                color.clear_color = ClearColor::new(1.0, 0.0, 1.0, 1.0);
                let encoder = (command_buffer.render_command_encoder(&pass))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                encoder.end_encoding();
                assert_eq!(
                    command_buffer.wrote_block(block.id),
                    placed.is_some(),
                    "{name}: the pass writes the heap's block where the image lies in it"
                );
                ran(name, &command_buffer);
                calls(&before, &counters.metrics())
            };
            // The first pass takes the texture's first use; the second is counted.
            render();
            let made = render();
            println!("coherence_heap_target: {name}: {made:?}; the image's bytes {placed:?}");
            let expected = match placed {
                Some(len) => {
                    let image = atoms(block.offset, len, atom);
                    one_submission(image, image)
                }
                None => [0; 9],
            };
            assert_eq!(
                made, expected,
                "{name}: the image's bytes in the block flushed before the submission and settled \
                 at the completion, and no call where it is an image of its own"
            );
            let mut texel = [0; 4];
            let region = Region {
                origin: [SIDE - 1, SIDE - 1, 0],
                size: [1, 1, 1],
            };
            (texture.get_bytes(&mut texel, 4, 0, region, 0, 0))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(texel, [255, 0, 255, 255], "{name}: the clear's texel");
        });
    }

    /// On every device, `CommandBuffer::wrote_block` before the commit: false for a blit's source
    /// block and for a block declared with `CommandBuffer::declare_read_block`, true for the
    /// blit's destination block; and for a render target placed in a Shared heap's block and
    /// cleared with no `use_heap`, true exactly where the device has unified memory, which places
    /// its image in the block. Once committed, it and `reads_unbound` and `writes_unbound` answer
    /// true.
    #[test]
    fn every_device_answers_which_shared_blocks_a_command_buffer_writes() {
        let _recording = Recording::start();
        let runtime = crate::tests::validation::instance(&[]);
        on_each_device(&runtime, |name, _, device| {
            let queue = device.new_command_queue(4).expect("a queue");
            let take = || (device.take_block(MemoryClass::Shared, 4096)).expect("a block");
            let (source, destination, read) = (take(), take(), take());
            let from = (device.new_buffer(source.id, 0, 4096, None)).expect("a buffer");
            let into = (device.new_buffer(destination.id, 0, 4096, None)).expect("a buffer");
            let command_buffer = queue.command_buffer().expect("a command buffer");
            assert!(
                !command_buffer.reads_unbound() && !command_buffer.writes_unbound(),
                "{name}: nothing recorded reaches past its bound slots"
            );
            assert!(
                !command_buffer.wrote_block(source.id)
                    && !command_buffer.wrote_block(destination.id),
                "{name}: nothing recorded writes"
            );
            let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
            (encoder.copy_from_buffer_to_buffer(&from, 0, &into, 0, 256))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            encoder.end_encoding();
            (command_buffer.declare_read_block(read.id))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            assert!(
                !command_buffer.wrote_block(source.id) && !command_buffer.wrote_block(read.id),
                "{name}: the blit's source and the declared block are not written"
            );
            assert!(
                command_buffer.wrote_block(destination.id),
                "{name}: the blit's destination is written"
            );
            ran(name, &command_buffer);
            assert!(
                command_buffer.wrote_block(source.id)
                    && command_buffer.reads_unbound()
                    && command_buffer.writes_unbound(),
                "{name}: a committed command buffer answers true"
            );

            let mut d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 16, 16);
            d.usage = TextureUsage::RENDER_TARGET;
            d.storage_mode = StorageMode::Shared;
            let fit = (device.heap_texture_size_and_align(&d))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let block = (device.take_block(MemoryClass::Shared, fit.size)).expect("a heap's block");
            let heap = HeapRange {
                block: block.id,
                offset: 0,
                len: block.len,
            };
            let _grant = (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let texture = (device.new_heap_texture(&d, Some(4096), heap, 0))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let command_buffer = queue.command_buffer().expect("a command buffer");
            let mut pass = RenderPassDescriptor::default();
            let color = &mut pass.color_attachments[0];
            color.texture = Some(texture);
            color.load_action = LoadAction::Clear;
            let encoder = (command_buffer.render_command_encoder(&pass))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            encoder.end_encoding();
            assert_eq!(
                command_buffer.wrote_block(block.id),
                device.has_unified_memory(),
                "{name}: a Shared heap's render target writes its block where its image lies there"
            );
            ran(name, &command_buffer);
        });
    }

    /// On every device, `CommandBuffer::reads_unbound` and `writes_unbound` before the commit, from
    /// the commands recorded, each state drawn or dispatched twice in one encoder so its second
    /// command finds its facts held: neither after draws of `colored_fragment`, which reach only
    /// their bound slots; reads after draws of `examples/heap_draws`' `read_argument_fragment` and
    /// dispatches of its `read_argument_kernel`, each reading a texture through an argument
    /// buffer; writes after dispatches of `engine/a8r_buffers`' `a8r_held`, which writes the
    /// textures an argument buffer holds. Nothing is committed.
    #[test]
    fn every_device_answers_whether_its_commands_reach_past_their_bound_slots() {
        let examples = draw::examples();
        let heap = draw::library(&fixtures_dir().join("examples/heap_draws.ll"));
        let writes = draw::library(&engine_dir().join("a8r_buffers.ll"));
        let colored = draw::descriptor(&examples, "colored_fragment", PixelFormat::RGBA8Unorm);
        let function = |name| {
            StageSource::Function(FunctionDescriptor::new(
                heap.function(name).expect("the function"),
            ))
        };
        let mut reading = RenderPipelineDescriptor::new(function("cover_vertex"));
        reading.fragment = Some(function("read_argument_fragment"));
        reading.color_attachments[0] =
            Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        let kernel = |library: &Library, entry: &str| {
            ComputePipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
                library.function(entry).expect("the kernel"),
            )))
        };
        let (read_kernel, write_kernel) = (
            kernel(&heap, "read_argument_kernel"),
            kernel(&writes, "a8r_held"),
        );
        each_device(|name, _, device| {
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            let compute = |d: &ComputePipelineDescriptor| {
                (device.new_compute_pipeline_state(d, |samplers| Ok(vec![0; samplers.len()])))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let (colored, reading) = (
                draw::state(name, &device, &colored),
                draw::state(name, &device, &reading),
            );
            let (read_kernel, write_kernel) = (compute(&read_kernel), compute(&write_kernel));
            let mut buffers = draw::Buffers::new(&device);
            let (positions, colors) = draw::vertices(&device, &mut buffers);
            let zeros = buffers.of(&device, &[0; 256]);
            let color = draw::target(
                &device,
                PixelFormat::RGBA8Unorm,
                TextureUsage::RENDER_TARGET,
            );
            let queue = device.new_command_queue(4).expect("a queue");
            // Two draws of `state` in one encoder of a command buffer of their own: its answers.
            let drawn = |state: &crate::RenderPipelineState| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer
                    .render_command_encoder(&draw::pass(&color, None)))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
                ok(encoder.set_render_pipeline_state(state));
                ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
                ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
                // The argument buffer's texture: a nil resource ID.
                ok(encoder.set_fragment_bytes(&[0; 8], 0));
                for _ in 0..2 {
                    ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                }
                encoder.end_encoding();
                (
                    command_buffer.reads_unbound(),
                    command_buffer.writes_unbound(),
                )
            };
            // Two dispatches of `state` the same way, every buffer index it reads bound to zeros.
            let dispatched = |state: &ComputePipelineState| {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                encoder.set_compute_pipeline_state(state).expect("a state");
                for index in 0..3 {
                    ok(encoder.set_buffer(Some(&zeros), 0, index));
                }
                for _ in 0..2 {
                    ok(encoder.dispatch_threadgroups([1, 1, 1], [1, 1, 1]));
                }
                encoder.end_encoding();
                (
                    command_buffer.reads_unbound(),
                    command_buffer.writes_unbound(),
                )
            };
            assert_eq!(
                drawn(&colored),
                (false, false),
                "{name}: draws that reach only their bound slots"
            );
            assert_eq!(
                drawn(&reading),
                (true, false),
                "{name}: draws that read a texture through an argument buffer"
            );
            assert_eq!(
                dispatched(&read_kernel),
                (true, false),
                "{name}: dispatches that read a texture through an argument buffer"
            );
            assert!(
                dispatched(&write_kernel).1,
                "{name}: dispatches that write the textures an argument buffer holds"
            );
        });
    }

    /// Under the view: ranged blits on large Shared buffers placed at nonzero offsets in their
    /// blocks (`copy_from_buffer_to_buffer` including a second copy in the same run, disjoint and
    /// overlapping self-copies, and `goes_ahead` past an open render pass;
    /// `copy_from_texture_to_buffer`; and ascending `fill_buffer` calls on `Run::Fills`) flush and
    /// settle only the atom-widened byte spans they touch, not the whole backing buffer. A
    /// non-ranged keep of the same buffer in the same command buffer (`use_resource` via
    /// `lend_buffer_object` in either order, or an indirect compute dispatch via `keep_object`)
    /// promotes its reach flush back to the whole buffer.
    #[test]
    fn every_device_opened_under_the_view_narrows_ranged_blit_coherence_to_touched_spans() {
        let _recording = Recording::start();
        const BIG: u64 = 65_536;
        // Nonzero offsets that are 16-byte aligned (valid for fills, indirect args, and RGBA8
        // texture copies) yet not multiples of 64 or 256, paired with spans that cross atom
        // boundaries so a shifted or dropped base offset changes the exact byte count.
        const SRC_BASE: u64 = 32;
        const DST_BASE: u64 = 48;
        let fill_air = llvm_assemble_text(FILL);
        let fill_lib = Library::from_air(&fill_air).expect("the library");
        let fill_fn = fill_lib.function("fill").expect("the kernel");
        let fill_desc =
            ComputePipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(fill_fn)));
        let examples = draw::examples();
        let colored_desc = draw::descriptor(&examples, "colored_fragment", PixelFormat::RGBA8Unorm);
        each_device_under_the_view(|name, _, device, _| {
            let atom = atom(name, &device);
            let counters = Seen {
                name,
                device: &device,
            };
            let ok = |result: Result<(), Error>| result.unwrap_or_else(|e| panic!("{name}: {e}"));
            settled(&device);
            let queue = device.new_command_queue(4).expect("a queue");
            let shared_src =
                (device.take_block(MemoryClass::Shared, BIG + 1024)).expect("src block");
            let shared_dst =
                (device.take_block(MemoryClass::Shared, BIG + 1024)).expect("dst block");
            let src =
                (device.new_buffer(shared_src.id, SRC_BASE, BIG, Some(0))).expect("src buffer");
            let dst =
                (device.new_buffer(shared_dst.id, DST_BASE, BIG, Some(0))).expect("dst buffer");
            let priv_blk = (device.take_block(MemoryClass::Private, BIG)).expect("priv block");
            let priv_buf = (device.new_buffer(priv_blk.id, 0, BIG, None)).expect("priv buffer");
            let src_at = |off: u64| shared_src.offset + SRC_BASE + off;
            let dst_at = |off: u64| shared_dst.offset + DST_BASE + off;
            let whole_src = atoms(src_at(0), BIG, atom);

            // 1. Sub-range copy_from_buffer_to_buffer (two copies in one run: copy_into + copy_beside).
            const C1_SRC: u64 = 4096 - 13;
            const C1_DST: u64 = 8192 - 7;
            const C1_LEN: u64 = 528;
            const C2_SRC: u64 = 16384 + 19;
            const C2_DST: u64 = 24576 + 11;
            const C2_LEN: u64 = 520;
            let src_copy = |seed: u8| {
                let mut host = vec![0u8; BIG as usize];
                let p1 = pattern(C1_LEN, seed);
                let p2 = pattern(C2_LEN, seed.wrapping_add(1));
                host[C1_SRC as usize..(C1_SRC + C1_LEN) as usize].copy_from_slice(&p1);
                host[C2_SRC as usize..(C2_SRC + C2_LEN) as usize].copy_from_slice(&p2);
                write(&src, &host);
                let before = counters.metrics();
                let cb = queue.command_buffer().expect("cb");
                let mut enc = cb.blit_command_encoder().expect("enc");
                (enc.copy_from_buffer_to_buffer(&src, C1_SRC, &dst, C1_DST, C1_LEN))
                    .unwrap_or_else(|e| panic!("{name}: copy 1: {e}"));
                (enc.copy_from_buffer_to_buffer(&src, C2_SRC, &dst, C2_DST, C2_LEN))
                    .unwrap_or_else(|e| panic!("{name}: copy 2: {e}"));
                enc.end_encoding();
                ran(name, &cb);
                let made = calls(&before, &counters.metrics());
                (made, p1, p2)
            };
            src_copy(1);
            let (made, p1, p2) = src_copy(3);
            let exp_src = atoms(src_at(C1_SRC), C1_LEN, atom) + atoms(src_at(C2_SRC), C2_LEN, atom);
            let exp_dst = atoms(dst_at(C1_DST), C1_LEN, atom) + atoms(dst_at(C2_DST), C2_LEN, atom);
            assert!(
                exp_src < BIG && exp_dst < BIG,
                "{name}: test spans must stay below BIG"
            );
            assert_eq!(
                made,
                one_submission(exp_src + exp_dst, exp_dst),
                "{name}: buffer-to-buffer copy run flushes/settles only copied spans"
            );
            let got = bytes_of(&dst);
            assert_eq!(
                &got[C1_DST as usize..(C1_DST + C1_LEN) as usize],
                p1.as_slice()
            );
            assert_eq!(
                &got[C2_DST as usize..(C2_DST + C2_LEN) as usize],
                p2.as_slice()
            );

            // 2. Ascending disjoint fill_buffer calls sharing one Run::Fills fast path.
            const F1_OFF: u64 = 1024 - 4;
            const F1_LEN: u64 = 520;
            const F2_OFF: u64 = 32768 - 8;
            const F2_LEN: u64 = 524;
            let fills = |v1: u8, v2: u8| {
                let before = counters.metrics();
                let cb = queue.command_buffer().expect("cb");
                let mut enc = cb.blit_command_encoder().expect("enc");
                (enc.fill_buffer(&dst, F1_OFF..F1_OFF + F1_LEN, v1))
                    .unwrap_or_else(|e| panic!("{name}: fill 1: {e}"));
                (enc.fill_buffer(&dst, F2_OFF..F2_OFF + F2_LEN, v2))
                    .unwrap_or_else(|e| panic!("{name}: fill 2: {e}"));
                enc.end_encoding();
                ran(name, &cb);
                calls(&before, &counters.metrics())
            };
            fills(0x11, 0x22);
            let made = fills(0x33, 0x44);
            let exp_fills =
                atoms(dst_at(F1_OFF), F1_LEN, atom) + atoms(dst_at(F2_OFF), F2_LEN, atom);
            assert_eq!(
                made,
                one_submission(exp_fills, exp_fills),
                "{name}: Run::Fills flushes and settles both filled spans alone"
            );
            let got = bytes_of(&dst);
            assert!(got[F1_OFF as usize..(F1_OFF + F1_LEN) as usize]
                .iter()
                .all(|&b| b == 0x33));
            assert!(got[F2_OFF as usize..(F2_OFF + F2_LEN) as usize]
                .iter()
                .all(|&b| b == 0x44));

            // 3. Sub-range copy_from_texture_to_buffer into a large Shared staging buffer.
            let td = TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 8, 8);
            let tex = (device.new_texture_for_views(&td)).expect("standalone texture");
            let tex_row = 32u64;
            let tex_span = tex_row * 8;
            const RB_OFF: u64 = 4096 - 16;
            let tex_data = pattern(tex_span, 9);
            tex.replace_region(
                Region {
                    origin: [0, 0, 0],
                    size: [8, 8, 1],
                },
                0,
                0,
                crate::HostBytes::from(tex_data.as_slice()),
                tex_row,
                0,
            )
            .unwrap_or_else(|e| panic!("{name}: replace_region: {e}"));
            let readback = || {
                let before = counters.metrics();
                let cb = queue.command_buffer().expect("cb");
                let mut enc = cb.blit_command_encoder().expect("enc");
                let layout = BufferLayout {
                    offset: RB_OFF,
                    bytes_per_row: tex_row,
                    bytes_per_image: 0,
                };
                (enc.copy_from_texture_to_buffer(
                    &tex,
                    TexturePlace::default(),
                    [8, 8, 1],
                    &dst,
                    layout,
                ))
                .unwrap_or_else(|e| panic!("{name}: tex to buf: {e}"));
                enc.end_encoding();
                ran(name, &cb);
                calls(&before, &counters.metrics())
            };
            readback();
            let made = readback();
            let exp_rb = atoms(dst_at(RB_OFF), tex_span, atom);
            assert_eq!(
                made,
                one_submission(exp_rb, exp_rb),
                "{name}: texture-to-buffer copy flushes and settles only destination span"
            );
            assert_eq!(
                &bytes_of(&dst)[RB_OFF as usize..(RB_OFF + tex_span) as usize],
                tex_data.as_slice()
            );

            // 4. Promotion via lend_buffer_object: ranged blit followed by use_resource.
            let promoted = || {
                let before = counters.metrics();
                let cb = queue.command_buffer().expect("cb");
                let mut enc = cb.blit_command_encoder().expect("enc");
                (enc.copy_from_buffer_to_buffer(&src, 0, &priv_buf, 0, C1_LEN))
                    .unwrap_or_else(|e| panic!("{name}: copy to priv: {e}"));
                enc.end_encoding();
                let mut compute = cb
                    .compute_command_encoder(DispatchType::Serial)
                    .expect("compute");
                (compute.use_resource(Resource::Buffer(&src), ResourceUsage::READ))
                    .unwrap_or_else(|e| panic!("{name}: use_resource: {e}"));
                compute.end_encoding();
                ran(name, &cb);
                calls(&before, &counters.metrics())
            };
            promoted();
            let made = promoted();
            assert_eq!(
                made,
                one_submission(whole_src, 0),
                "{name}: non-ranged use_resource promotes ranged blit buffer to whole reach flush"
            );

            // 5. Reverse order: whole keep before a ranged blit never downgrades to ranged.
            let reverse = || {
                let before = counters.metrics();
                let cb = queue.command_buffer().expect("cb");
                let mut compute = cb
                    .compute_command_encoder(DispatchType::Serial)
                    .expect("compute");
                (compute.use_resource(Resource::Buffer(&src), ResourceUsage::READ))
                    .unwrap_or_else(|e| panic!("{name}: use_resource first: {e}"));
                compute.end_encoding();
                let mut enc = cb.blit_command_encoder().expect("enc");
                (enc.copy_from_buffer_to_buffer(&src, 0, &priv_buf, 0, C1_LEN))
                    .unwrap_or_else(|e| panic!("{name}: copy after use_resource: {e}"));
                enc.end_encoding();
                ran(name, &cb);
                calls(&before, &counters.metrics())
            };
            reverse();
            let made = reverse();
            assert_eq!(
                made,
                one_submission(whole_src, 0),
                "{name}: ranged blit after non-ranged keep preserves whole reach flush"
            );

            // 6. Promotion via keep_object: ranged blit followed by indirect compute dispatch.
            let fill = (device
                .new_compute_pipeline_state(&fill_desc, crate::tests::no_constexpr_samplers))
            .unwrap_or_else(|e| panic!("{name}: fill: {e}"));
            let mut priv_tex_d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 8, 8);
            priv_tex_d.storage_mode = StorageMode::Private;
            priv_tex_d.usage = TextureUsage::SHADER_WRITE;
            let _grant = (device.grant_indices(IndexClass::Texture, 4096, 1))
                .unwrap_or_else(|e| panic!("{name}: grant_indices: {e}"));
            let priv_tex = (device.new_texture(&priv_tex_d, Some(4096)))
                .unwrap_or_else(|e| panic!("{name}: priv_tex: {e}"));
            let mut indirect_args = vec![0u8; BIG as usize];
            for (i, word) in [1u32, 1, 1].into_iter().enumerate() {
                indirect_args[i * 4..(i + 1) * 4].copy_from_slice(&word.to_le_bytes());
            }
            write(&src, &indirect_args);
            let promoted_keep = || {
                let before = counters.metrics();
                let cb = queue.command_buffer().expect("cb");
                let mut enc = cb.blit_command_encoder().expect("enc");
                (enc.copy_from_buffer_to_buffer(&src, C1_SRC, &priv_buf, 0, C1_LEN))
                    .unwrap_or_else(|e| panic!("{name}: copy before indirect: {e}"));
                enc.end_encoding();
                let mut compute = cb
                    .compute_command_encoder(DispatchType::Serial)
                    .expect("compute");
                ok(compute.set_compute_pipeline_state(&fill));
                ok(compute.set_texture(Some(&priv_tex), 0));
                ok(compute.dispatch_threadgroups_with_indirect_buffer(&src, 0, [1, 1, 1]));
                compute.end_encoding();
                ran(name, &cb);
                calls(&before, &counters.metrics())
            };
            promoted_keep();
            let made = promoted_keep();
            assert_eq!(
                made,
                one_submission(whole_src, 0),
                "{name}: indirect dispatch (keep_object) promotes ranged blit buffer to whole reach flush"
            );

            // 7. Disjoint self-copy on one Shared buffer narrows both read and write spans.
            const DSELF_SRC: u64 = 2048 - 7;
            const DSELF_DST: u64 = 40960 + 13;
            const DSELF_LEN: u64 = 520;
            let self_copy = |seed: u8| {
                let mut host = vec![0u8; BIG as usize];
                let p = pattern(DSELF_LEN, seed);
                host[DSELF_SRC as usize..(DSELF_SRC + DSELF_LEN) as usize].copy_from_slice(&p);
                write(&dst, &host);
                let before = counters.metrics();
                let cb = queue.command_buffer().expect("cb");
                let mut enc = cb.blit_command_encoder().expect("enc");
                (enc.copy_from_buffer_to_buffer(&dst, DSELF_SRC, &dst, DSELF_DST, DSELF_LEN))
                    .unwrap_or_else(|e| panic!("{name}: disjoint self copy: {e}"));
                enc.end_encoding();
                ran(name, &cb);
                (calls(&before, &counters.metrics()), p)
            };
            self_copy(5);
            let (made, p) = self_copy(7);
            let exp_self_src = atoms(dst_at(DSELF_SRC), DSELF_LEN, atom);
            let exp_self_dst = atoms(dst_at(DSELF_DST), DSELF_LEN, atom);
            assert_eq!(
                made,
                one_submission(exp_self_src + exp_self_dst, exp_self_dst),
                "{name}: disjoint self-copy flushes both spans and settles only destination span"
            );
            assert_eq!(
                &bytes_of(&dst)[DSELF_DST as usize..(DSELF_DST + DSELF_LEN) as usize],
                p.as_slice()
            );

            // 8. Overlapping self-copy covers the full source and destination extents, not one chunk.
            const OSELF_SRC: u64 = 2048 - 12;
            const OSELF_DST: u64 = OSELF_SRC + 128;
            const OSELF_LEN: u64 = 520;
            let overlap_copy = |seed: u8| {
                let mut host = vec![0u8; BIG as usize];
                let p = pattern(OSELF_LEN, seed);
                host[OSELF_SRC as usize..(OSELF_SRC + OSELF_LEN) as usize].copy_from_slice(&p);
                write(&dst, &host);
                let before = counters.metrics();
                let cb = queue.command_buffer().expect("cb");
                let mut enc = cb.blit_command_encoder().expect("enc");
                (enc.copy_from_buffer_to_buffer(&dst, OSELF_SRC, &dst, OSELF_DST, OSELF_LEN))
                    .unwrap_or_else(|e| panic!("{name}: overlapping self copy: {e}"));
                enc.end_encoding();
                ran(name, &cb);
                (calls(&before, &counters.metrics()), p)
            };
            overlap_copy(11);
            let (made, p) = overlap_copy(13);
            // Source and destination overlap, so their reach spans merge into one contiguous span.
            let exp_overlap_reach =
                atoms(dst_at(OSELF_SRC), OSELF_DST + OSELF_LEN - OSELF_SRC, atom);
            let exp_overlap_dst = atoms(dst_at(OSELF_DST), OSELF_LEN, atom);
            assert_eq!(
                made,
                one_submission(exp_overlap_reach, exp_overlap_dst),
                "{name}: overlapping self-copy flushes full union and settles full destination span"
            );
            assert_eq!(
                &bytes_of(&dst)[OSELF_DST as usize..(OSELF_DST + OSELF_LEN) as usize],
                p.as_slice()
            );

            // 9. Copy recorded on the goes_ahead path past an open render pass.
            let colored = draw::state(name, &device, &colored_desc);
            let mut rt_d =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA8Unorm, 8, 8);
            rt_d.storage_mode = StorageMode::Private;
            rt_d.usage = TextureUsage::RENDER_TARGET;
            let rt =
                (device.new_texture_for_views(&rt_d)).unwrap_or_else(|e| panic!("{name}: {e}"));
            const AHEAD_SRC: u64 = 6144 - 5;
            const AHEAD_DST: u64 = 12288 + 9;
            const AHEAD_LEN: u64 = 520;
            let ahead_copy = |seed: u8| {
                let mut host = vec![0u8; BIG as usize];
                let p = pattern(AHEAD_LEN, seed);
                host[AHEAD_SRC as usize..(AHEAD_SRC + AHEAD_LEN) as usize].copy_from_slice(&p);
                write(&src, &host);
                let before = counters.metrics();
                let cb = queue.command_buffer().expect("cb");
                let mut render = (cb.render_command_encoder(&draw::pass(&rt, None)))
                    .unwrap_or_else(|e| panic!("{name}: render: {e}"));
                ok(render.set_render_pipeline_state(&colored));
                ok(render.set_vertex_buffer(Some(&priv_buf), 0, 0));
                ok(render.set_vertex_buffer(Some(&priv_buf), 0, 1));
                ok(render.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                render.end_encoding();
                let mut enc = cb.blit_command_encoder().expect("enc");
                (enc.copy_from_buffer_to_buffer(&src, AHEAD_SRC, &dst, AHEAD_DST, AHEAD_LEN))
                    .unwrap_or_else(|e| panic!("{name}: copy ahead: {e}"));
                enc.end_encoding();
                ran(name, &cb);
                let after = counters.metrics();
                (
                    calls(&before, &after),
                    after.copies_ahead - before.copies_ahead,
                    p,
                )
            };
            ahead_copy(15);
            let (made, ahead_count, p) = ahead_copy(17);
            assert_eq!(
                ahead_count, 1,
                "{name}: copy past open render pass must take the goes_ahead path"
            );
            let exp_ahead_src = atoms(src_at(AHEAD_SRC), AHEAD_LEN, atom);
            let exp_ahead_dst = atoms(dst_at(AHEAD_DST), AHEAD_LEN, atom);
            assert_eq!(
                made,
                one_submission(exp_ahead_src + exp_ahead_dst, exp_ahead_dst),
                "{name}: goes_ahead copy flushes and settles only copied spans"
            );
            assert_eq!(
                &bytes_of(&dst)[AHEAD_DST as usize..(AHEAD_DST + AHEAD_LEN) as usize],
                p.as_slice()
            );
        });
    }

    /// On every device, lavapipe among them, where in its buffers each ranged blit reaches, read
    /// before any commit from what a command buffer records, given the state that one of a device
    /// whose Shared type is not host-coherent holds. Two buffers that each start past the first byte
    /// of their blocks: copies between them and within one, a run of fills, and copies from and into
    /// a buffer of one row, rows apart, rows of a compressed format's blocks, a slice and a volume's
    /// images, each to the last byte its layout names. A buffer also declared whole is reached whole,
    /// whichever came first, and where another command buffer kept it in between; and so is one that
    /// more blits than its record holds reach apart.
    #[test]
    fn every_device_names_the_bytes_each_ranged_blit_reaches_of_memory_not_coherent() {
        type Spans<'a> = &'a [(&'a Buffer, u64, u64)];
        type Blit<'a> = &'a dyn Fn(&mut crate::BlitCommandEncoder) -> Result<(), Error>;
        const LEN: u64 = 16_384;
        each_device(|name, instance, device| {
            let coherence = not_coherent(instance, &device);
            let atom = coherence.atom;
            let queue = device.new_command_queue(4).expect("a queue");
            let recording = || {
                let command_buffer = queue.command_buffer().expect("a command buffer");
                (command_buffer.building(|building| {
                    building.hold_coherence_for_test(coherence.recording());
                    Ok(())
                }))
                .unwrap_or_else(|error| panic!("{name}: {error}"));
                command_buffer
            };
            let made = |at: u64| {
                let block = (device.take_block(MemoryClass::Shared, at + LEN)).expect("a block");
                (device.new_buffer(block.id, at, LEN, None)).expect("a buffer")
            };
            let (one, two) = (&made(4096), &made(8192));
            let texture = |kind, format, [w, h, d]: [u32; 3], slices| {
                let mut descriptor = TextureDescriptor::new(kind, format, w, h);
                (descriptor.depth, descriptor.array_length) = (d, slices);
                device.new_texture_for_views(&descriptor)
            };
            let expected = |reads: Spans, writes: Spans| {
                let ranges = |spans: Spans| -> Vec<Range> {
                    (spans.iter())
                        .filter_map(|(buffer, at, len)| buffer.shared_span(*at, *len, atom))
                        .collect()
                };
                let (mut reached, mut written) = (ranges(reads), ranges(writes));
                assert_eq!(reached.len() + written.len(), reads.len() + writes.len());
                reached.extend_from_slice(&written);
                merge(&mut reached);
                merge(&mut written);
                Some(Ranges { reached, written })
            };
            let reach = |command_buffer: &CommandBuffer| {
                (command_buffer.building(|building| Ok(building.reach_for_test())))
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
                    .map(|ranges| Ranges {
                        reached: ranges.reached.clone(),
                        written: ranges.written.clone(),
                    })
            };
            let blit = |command_buffer: &CommandBuffer, what: &str, record: Blit| {
                let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
                record(&mut encoder).unwrap_or_else(|error| panic!("{name}: {what}: {error}"));
                encoder.end_encoding();
            };
            let holds = |what: &str, record: Blit, reads: Spans, writes: Spans| {
                let command_buffer = recording();
                blit(&command_buffer, what, record);
                assert_eq!(
                    reach(&command_buffer),
                    expected(reads, writes),
                    "{name}: {what}"
                );
            };

            holds(
                "two copies between the buffers, then one within the first",
                &|encoder| {
                    encoder.copy_from_buffer_to_buffer(one, 1028, two, 4100, 516)?;
                    encoder.copy_from_buffer_to_buffer(one, 6000, two, 9000, 300)?;
                    encoder.copy_from_buffer_to_buffer(one, 0, one, 12_288, 4096)
                },
                &[(one, 1028, 516), (one, 6000, 300), (one, 0, 4096)],
                &[(two, 4100, 516), (two, 9000, 300), (one, 12_288, 4096)],
            );
            holds(
                "a run of fills up the buffer, one of them of its last byte",
                &|encoder| {
                    encoder.fill_buffer(one, 1000..1300, 7)?;
                    encoder.fill_buffer(one, 5000..5004, 7)?;
                    encoder.fill_buffer(one, LEN - 1..LEN, 7)
                },
                &[],
                &[(one, 1000, 300), (one, 5000, 4), (one, LEN - 1, 1)],
            );

            let layout = |offset, bytes_per_row, bytes_per_image| BufferLayout {
                offset,
                bytes_per_row,
                bytes_per_image,
            };
            let rgba = PixelFormat::RGBA8Unorm;
            let flat = texture(TextureType::Type2D, rgba, [16, 16, 1], 1).expect("a texture");
            let slices = texture(TextureType::Type2DArray, rgba, [16, 16, 1], 3).expect("slices");
            let volume = texture(TextureType::Type3D, rgba, [16, 16, 4], 1).expect("a volume");
            let third = TexturePlace {
                slice: 2,
                ..TexturePlace::default()
            };
            let mut copies = vec![
                (
                    "one row",
                    &flat,
                    TexturePlace::default(),
                    [4, 1, 1],
                    layout(260, 0, 0),
                    16,
                ),
                (
                    "rows apart",
                    &flat,
                    TexturePlace::default(),
                    [5, 7, 1],
                    layout(516, 300, 0),
                    6 * 300 + 20,
                ),
                (
                    "a slice",
                    &slices,
                    third,
                    [16, 16, 1],
                    layout(1024, 64, 0),
                    1024,
                ),
                (
                    "a volume's images",
                    &volume,
                    TexturePlace::default(),
                    [16, 3, 4],
                    layout(2048, 128, 1024),
                    3 * 1024 + 2 * 128 + 64,
                ),
            ];
            let blocks = texture(TextureType::Type2D, PixelFormat::BC1RGBA, [16, 16, 1], 1);
            match &blocks {
                Ok(blocks) => copies.push((
                    "rows of 4x4 blocks",
                    blocks,
                    TexturePlace::default(),
                    [16, 12, 1],
                    layout(1032, 256, 0),
                    2 * 256 + 32,
                )),
                Err(error) => skipped(name, format_args!("no compressed texture: {error}")),
            }
            // No Vulkan format has these blocks: the runtime copies them between buffers.
            let unpacked = texture(
                TextureType::Type2DArray,
                PixelFormat::ASTC8x4LDR,
                [16, 16, 1],
                3,
            )
            .expect("a texture whose blocks are unpacked");
            let first = TexturePlace::default();
            copies.push((
                "rows of 8x4 blocks",
                &unpacked,
                first,
                [16, 12, 1],
                layout(1040, 256, 0),
                2 * 256 + 32,
            ));
            let [near, far] = [layout(2064, 32, 0), layout(8208, 64, 0)];
            holds(
                "two copies of 8x4 blocks beside each other",
                &|encoder| {
                    encoder.copy_from_buffer(one, near, [16, 16, 1], &unpacked, first)?;
                    encoder.copy_from_buffer(two, far, [8, 8, 1], &unpacked, third)
                },
                &[(one, near.offset, 128), (two, far.offset, 64 + 16)],
                &[],
            );
            for (what, texture, place, size, layout, len) in copies {
                holds(
                    &format!("{what}, from the buffer"),
                    &|encoder| encoder.copy_from_buffer(one, layout, size, texture, place),
                    &[(one, layout.offset, len)],
                    &[],
                );
                holds(
                    &format!("{what}, into the buffer"),
                    &|encoder| {
                        encoder.copy_from_texture_to_buffer(texture, place, size, two, layout)
                    },
                    &[],
                    &[(two, layout.offset, len)],
                );
            }

            // As many ranges apart as a buffer's record holds, read and written, then one more.
            let step = 2 * atom;
            let len = step * (SEPARATE as u64 + 1);
            let [from, into] = &[4096, 8192].map(|at| {
                let block = (device.take_block(MemoryClass::Shared, at + len)).expect("a block");
                (device.new_buffer(block.id, at, len, None)).expect("a buffer")
            });
            let apart = |count: u64| {
                move |encoder: &mut crate::BlitCommandEncoder| {
                    (0..count).try_for_each(|n| {
                        encoder.copy_from_buffer_to_buffer(from, n * step, into, n * step, 4)
                    })
                }
            };
            let each = |buffer| -> Vec<(&Buffer, u64, u64)> {
                (0..SEPARATE as u64)
                    .map(|n| (buffer, n * step, 4))
                    .collect()
            };
            let held = SEPARATE as u64;
            holds(
                "copies of ranges apart",
                &apart(held),
                &each(from),
                &each(into),
            );
            let whole = "one copy more of a range apart";
            holds(
                whole,
                &apart(held + 1),
                &[(from, 0, len)],
                &[(into, 0, len)],
            );

            let ranged: Blit = &|encoder| encoder.copy_from_buffer_to_buffer(one, 0, two, 0, 256);
            let orders =
                [[true, false], [false, true]].map(|order| [(order, true), (order, false)]);
            for (order, between) in orders.into_iter().flatten() {
                let command_buffer = recording();
                for whole in order {
                    if !whole {
                        blit(&command_buffer, "the ranged copy", ranged);
                        if between {
                            // Another command buffer's use, which the buffer notes.
                            let other = queue.command_buffer().expect("a command buffer");
                            blit(&other, "the other's copy", ranged);
                        }
                        continue;
                    }
                    let mut encoder = (command_buffer
                        .compute_command_encoder(DispatchType::Serial))
                    .expect("an encoder");
                    (encoder.use_resource(Resource::Buffer(one), ResourceUsage::READ))
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    encoder.end_encoding();
                }
                assert_eq!(
                    reach(&command_buffer),
                    expected(&[(one, 0, LEN)], &[(two, 0, 256)]),
                    "{name}: declared whole {order:?}, another's use between {between}"
                );
            }
        });
    }
}
