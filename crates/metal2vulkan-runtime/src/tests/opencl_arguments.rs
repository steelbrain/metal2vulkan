//! Kernels of OpenCL mode of more buffer-indexed arguments than Metal's table has entries, under
//! a device cfg on every device of the cfg's kind: `metal2vulkan_devtools::opencl_arguments`'s
//! kernel, each argument bound 3 past its own index, as its reflection states it. Apple's OpenCL
//! runs such kernels on an M3 Max and answers what is computed here (the conformance crate's probe
//! `opencl_arguments`).

use crate::tests::command::on_device::{
    dispatched, each_device, each_device_in_both_forms, within,
};
use crate::tests::draw::on_device::write;
use crate::tests::import::on_device::HostImport;
use crate::tests::opencl_mode::{state, words, words_buffer};
use crate::{
    Block, Buffer, ComputeCommandEncoder, ComputePipelineState, Device, DispatchType, Error,
    Library, MemoryClass, Refusal,
};
use metal2vulkan_devtools::llvm_assemble_text;
use metal2vulkan_devtools::opencl_arguments::{after, arguments, before, held, hinted, module};
use metal2vulkan_devtools::opencl_arguments::{
    fold_module, fold_word, folded, Argument, FOLD_THREADS, THREADS, WORDS,
};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

fn library(arguments: &[Argument]) -> Library {
    Library::from_air(&llvm_assemble_text(&module(arguments))).expect("the library")
}

/// The word bytes of `words`.
fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// Binds the hidden buffers, `hidden` the second and third.
fn bind_hidden(encoder: &mut ComputeCommandEncoder, hidden: &Buffer) -> Result<(), Error> {
    encoder.set_bytes(&bytes(&[0, 0, 0, 1]), 0)?;
    encoder.set_buffer(Some(hidden), 0, 1)?;
    encoder.set_buffer(Some(hidden), 0, 2)
}

/// A buffer for each pointer of `all`, holding its words after `lead` words of padding.
fn buffers(device: &Device, all: &[Argument], lead: usize) -> Vec<Option<Buffer>> {
    (0..all.len())
        .map(|k| {
            (all[k] == Argument::Pointer).then(|| {
                let mut words = vec![0xDDDD_DDDD; lead];
                words.extend(before(all, k));
                words_buffer(device, &words)
            })
        })
        .collect()
}

/// Binds argument `k` of `all` at its slot.
fn bind(
    encoder: &mut ComputeCommandEncoder,
    all: &[Argument],
    held: &[Option<Buffer>],
    k: usize,
) -> Result<(), Error> {
    let slot = k as u32 + 3;
    match &held[k] {
        Some(buffer) => encoder.set_buffer(Some(buffer), 0, slot),
        None => encoder.set_bytes(&bytes(&before(all, k)), slot),
    }
}

#[test]
fn an_opencl_kernel_reads_and_writes_every_argument_it_takes() {
    let shapes = [
        (28, 0),
        (29, 0),
        (31, 0),
        (32, 0),
        (36, 0),
        (1, 35),
        (26, 10),
        (200, 100),
    ];
    let libraries: Vec<(Vec<Argument>, Library)> = shapes
        .iter()
        .map(|&(pointers, values)| arguments(pointers, values))
        .map(|all| (all.clone(), library(&all)))
        .collect();
    // Pointers and values in turn, so that both kinds lie at each side of the table's end.
    let turns: Vec<Argument> = (0..64)
        .map(|k| match k % 3 {
            1 => Argument::Value,
            _ => Argument::Pointer,
        })
        .collect();
    let turned = (turns.clone(), library(&turns));
    each_device(|name, _, device| {
        let hidden = words_buffer(&device, &[0; 16]);
        for (all, library) in libraries.iter().chain([&turned]) {
            let what = format!("{name}: {} arguments", all.len());
            let state = state(&device, library, "__entry_many");
            let bound = buffers(&device, all, 0);
            dispatched(&what, &device, &state, |encoder| {
                bind_hidden(encoder, &hidden)?;
                (0..all.len()).try_for_each(|k| bind(encoder, all, &bound, k))?;
                encoder.dispatch_threads([THREADS, 1, 1], [THREADS, 1, 1])
            });
            for (k, buffer) in bound.iter().enumerate() {
                if let Some(buffer) = buffer {
                    let want = after(all, k, |n, i| held(all, n, i));
                    assert_eq!(words(buffer), want, "{what}: argument {k}");
                }
            }
            // The masks name the table's slots, and every slot past it by their one bit.
            let past = all.len() + 3 > 31;
            let (used, writable) = state.buffer_masks();
            assert_eq!(used >> 31 == 1, past, "{what}: {used:#x}");
            let wrote = (all.iter().skip(28)).any(|&a| a == Argument::Pointer);
            assert_eq!(writable >> 31 == 1, wrote, "{what}: {writable:#x}");
        }
        println!("{name}: {} kernels past the table", libraries.len() + 1);
    });
}

/// OpenCL C's `work_group_size_hint` and `vec_type_hint` change nothing: the kernel makes a
/// pipeline, with the same threads a threadgroup, and answers what it does without them.
#[test]
fn a_hinted_opencl_kernel_runs_as_one_without_hints() {
    let all = arguments(3, 2);
    let hinted = Library::from_air(&llvm_assemble_text(&hinted(&module(&all)))).expect("a library");
    let plain = library(&all);
    each_device(|name, _, device| {
        let hidden = words_buffer(&device, &[0; 16]);
        let states = [&plain, &hinted].map(|library| state(&device, library, "__entry_many"));
        let [without, with] = states
            .each_ref()
            .map(ComputePipelineState::max_total_threads_per_threadgroup);
        assert_eq!(with, without, "{name}");
        let bound = buffers(&device, &all, 0);
        dispatched(name, &device, &states[1], |encoder| {
            bind_hidden(encoder, &hidden)?;
            (0..all.len()).try_for_each(|k| bind(encoder, &all, &bound, k))?;
            encoder.dispatch_threads([THREADS, 1, 1], [THREADS, 1, 1])
        });
        for (k, buffer) in bound.iter().enumerate() {
            if let Some(buffer) = buffer {
                let want = after(&all, k, |n, i| held(&all, n, i));
                assert_eq!(words(buffer), want, "{name}: argument {k}");
            }
        }
    });
}

/// What an encoder keeps between dispatches, of slots at each side of the table's end: a buffer
/// moved by `setBufferOffset:atIndex:`, one replaced, bytes replaced, a slot unbound, whose reads
/// give zero and whose writes go nowhere, a dispatch that changes nothing, and a dispatch that
/// reads what the one before it wrote; then a kernel within the table, which none of it reaches.
#[test]
fn an_encoder_changes_arguments_past_the_table_between_dispatches() {
    let all = arguments(34, 6);
    let (many, few) = (library(&all), library(&all[..4]));
    each_device(|name, _, device| {
        let hidden = words_buffer(&device, &[0; 16]);
        let state =
            |library: &Library| -> ComputePipelineState { state(&device, library, "__entry_many") };
        let (many, few) = (state(&many), state(&few));
        // Arguments 20 (slot 23) and 33 (slot 36) sit 16 words into theirs once moved.
        let first = buffers(&device, &all, 0);
        let moved = buffers(&device, &all, 16);
        let out: Vec<Buffer> = (0..5).map(|_| words_buffer(&device, &[0; WORDS])).collect();
        let short = buffers(&device, &all[..4], 0);
        let size = ([THREADS, 1, 1], [THREADS, 1, 1]);
        dispatched(name, &device, &many, |encoder| {
            bind_hidden(encoder, &hidden)?;
            (0..all.len()).try_for_each(|k| bind(encoder, &all, &first, k))?;
            // 0: moved buffers, at both sides of the end.
            for k in [20usize, 33] {
                encoder.set_buffer(moved[k].as_ref(), 0, k as u32 + 3)?;
                encoder.set_buffer_offset(64, k as u32 + 3)?;
            }
            encoder.set_buffer(Some(&out[0]), 0, 3)?;
            encoder.dispatch_threads(size.0, size.1)?;
            // 1: nothing past the table changed; 2: a value past it did.
            encoder.set_buffer(Some(&out[1]), 0, 3)?;
            encoder.dispatch_threads(size.0, size.1)?;
            encoder.set_bytes(&bytes(&[5]), 38)?;
            encoder.set_buffer(Some(&out[2]), 0, 3)?;
            encoder.dispatch_threads(size.0, size.1)?;
            // 3: slots 34 and 35 unbound, one of them after a refused move of slot 1026.
            assert_eq!(
                encoder.set_buffer_offset(0, 1026).map_err(refusal),
                Err(Refusal::NoBufferAtIndex { index: 1026 })
            );
            for slot in [34, 35] {
                encoder.set_buffer(None, 0, slot)?;
            }
            assert_eq!(
                encoder.set_buffer_offset(0, 35).map_err(refusal),
                Err(Refusal::NoBufferAtIndex { index: 35 })
            );
            encoder.set_buffer(Some(&out[3]), 0, 3)?;
            encoder.dispatch_threads(size.0, size.1)?;
            // 4: slot 34 reads what dispatch 0 wrote through slot 30, from its bind offset on.
            encoder.set_buffer(first[27].as_ref(), 16, 34)?;
            encoder.set_buffer(Some(&out[4]), 0, 3)?;
            encoder.dispatch_threads(size.0, size.1)?;
            encoder.set_compute_pipeline_state(&few)?;
            (0..4).try_for_each(|k| bind(encoder, &all[..4], &short, k))?;
            encoder.dispatch_threads(size.0, size.1)
        });
        // Argument 0 is each dispatch's own `out`, of zeros.
        let base = |n: usize, i: u32| if n == 0 { 0 } else { held(&all, n, i) };
        let changed = |n: usize, i: u32| if n == 35 { 5 } else { base(n, i) };
        let unbound = |n: usize, i: u32| if n == 31 || n == 32 { 0 } else { changed(n, i) };
        let reread = |n: usize, i: u32| match n {
            31 => 2 * held(&all, 27, i) + 27,
            _ => unbound(n, i),
        };
        let sum = |of: &dyn Fn(usize, u32) -> u32| -> Vec<u32> {
            after(&all, 0, of)[2 * THREADS as usize..].to_vec()
        };
        let got = |buffer: &Buffer| words(buffer)[2 * THREADS as usize..].to_vec();
        assert_eq!(got(&out[0]), sum(&base), "{name}: moved");
        assert_eq!(got(&out[1]), sum(&base), "{name}: kept");
        assert_eq!(got(&out[2]), sum(&changed), "{name}: a value");
        assert_eq!(got(&out[3]), sum(&unbound), "{name}: unbound");
        assert_eq!(got(&out[4]), sum(&reread), "{name}: read after a write");
        for k in [20usize, 33] {
            let whole = words(moved[k].as_ref().expect("a pointer"));
            assert_eq!(whole[..16], [0xDDDD_DDDD; 16], "{name}: argument {k}");
            assert_eq!(whole[16..], after(&all, k, base), "{name}: argument {k}");
            let left = words(first[k].as_ref().expect("a pointer"));
            assert_eq!(left, before(&all, k), "{name}: argument {k}, replaced");
        }
        for (k, buffer) in short.iter().enumerate() {
            let want = after(&all[..4], k, |n, i| held(&all, n, i));
            assert_eq!(words(buffer.as_ref().expect("a pointer")), want, "{name}");
        }
    });
}

/// `kept_addresses` names a slot by the index its buffer binds at, 3 past the argument's own: no
/// bit for the kernel, which only reads and writes through its pointers, that argument's alone
/// where it also stores the argument's address, and every bit where that slot has none (32 up).
#[test]
fn kept_addresses_are_of_the_indices_a_buffer_binds_at() {
    let all = arguments(40, 0);
    let text = module(&all);
    let end = "  %q = getelementptr";
    assert_eq!(text.matches(end).count(), 1);
    let kept: Vec<(usize, Library)> = [4, 27, 28, 29, 39]
        .map(|k| {
            let store = format!(
                "  %z = ptrtoint ptr addrspace(1) %a{k} to i64\n  \
store i64 %z, ptr addrspace(1) %a1, align 8\n{end}"
            );
            let module = llvm_assemble_text(&text.replace(end, &store));
            (k, Library::from_air(&module).expect("the library"))
        })
        .into();
    let none = library(&all);
    each_device(|name, _, device| {
        let answer = |library| state(&device, library, "__entry_many").kept_addresses();
        assert_eq!(answer(&none), 0, "{name}");
        for (k, library) in &kept {
            let slot = *k as u32 + 3;
            let want = 1u32.checked_shl(slot).unwrap_or(u32::MAX);
            assert_eq!(answer(library), want, "{name}: argument {k}");
        }
    });
}

/// The refusal `error` is.
fn refusal(error: Error) -> Refusal {
    match error {
        Error::Refused(refusal) => refusal,
        other => panic!("{other}"),
    }
}

/// The last slot a kernel takes binds, and one past it is refused; a buffer bound at a slot past
/// the table off a multiple of 4 is refused at the dispatch, as one within it is.
#[test]
fn a_slot_past_the_table_is_checked_as_any_other() {
    let all = arguments(32, 0);
    let many = library(&all);
    each_device(|name, _, device| {
        let hidden = words_buffer(&device, &[0; 16]);
        let state = state(&device, &many, "__entry_many");
        let bound = buffers(&device, &all, 0);
        let queue = device.new_command_queue(1).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder =
            (command_buffer.compute_command_encoder(DispatchType::Serial)).expect("an encoder");
        encoder.set_compute_pipeline_state(&state).expect("a state");
        bind_hidden(&mut encoder, &hidden).expect("the hidden buffers");
        for k in 0..all.len() {
            bind(&mut encoder, &all, &bound, k).unwrap_or_else(|e| panic!("{name}: {k}: {e}"));
        }
        (encoder.set_buffer(Some(&hidden), 0, 1026)).expect("the last slot");
        encoder.set_bytes(&[0; 4], 1026).expect("the last slot");
        let past = Err(Refusal::BufferIndex { index: 1027 });
        let set = encoder.set_buffer(Some(&hidden), 0, 1027);
        assert_eq!(set.map_err(refusal), past, "{name}");
        assert_eq!(encoder.set_bytes(&[0; 4], 1027).map_err(refusal), past);
        assert_eq!(encoder.set_buffer_offset(0, 1027).map_err(refusal), past);
        for slot in [30, 34] {
            encoder.set_buffer_offset(2, slot).expect("an offset");
            let refused = refusal(
                (encoder.dispatch_threads([THREADS, 1, 1], [THREADS, 1, 1]))
                    .expect_err("a dispatch off its alignment"),
            );
            assert!(
                matches!(refused, Refusal::BufferOffsetAlignment { index, .. } if index == slot),
                "{name}: {refused:?}"
            );
            encoder.set_buffer_offset(0, slot).expect("an offset");
        }
        encoder.end_encoding();
    });
}

/// The bytes of one of a fold's inputs.
const INPUT: u64 = FOLD_THREADS as u64 * 4;

/// The imported form's step from one buffer to the next, and the buffers of an import.
const PAGE: u64 = 4096;
const SLAB: usize = 128;

/// How a fold's inputs are made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Made {
    /// Shared buffers.
    Shared,
    /// Managed buffers whose bytes are named by `didModifyRange:`.
    Named,
    /// Managed buffers made with their bytes, as `newBufferWithBytes:` makes them.
    WithBytes,
    /// The same over imports of the host's pages, 128 buffers an import, each at a page of
    /// its own.
    Imported,
}

/// A fold's inputs and what holds their bytes.
struct Inputs {
    buffers: Vec<Buffer>,
    blocks: Vec<Block>,
    imports: Vec<HostImport>,
}

impl Inputs {
    /// `count` buffers, each `made` so and holding `word(k, i)`, their bytes in one block, or each
    /// in its `own`. `None`, said, where the device imports no host memory.
    fn new(
        name: &str,
        device: &Device,
        count: usize,
        (made, own): (Made, bool),
        word: impl Fn(usize, u32) -> u32,
    ) -> Option<Inputs> {
        let mut made_of = Inputs {
            buffers: Vec::new(),
            blocks: Vec::new(),
            imports: Vec::new(),
        };
        let len = if own { INPUT } else { INPUT * count as u64 };
        let mut last = None;
        for k in 0..count {
            let copied = made != Made::Shared && !device.has_unified_memory();
            let mut take = |class| {
                let block = device.take_block(class, len).expect("a block");
                let id = block.id;
                made_of.blocks.push(block);
                id
            };
            if own || k == 0 {
                let shared = (made != Made::Imported).then(|| take(MemoryClass::Shared));
                last = Some((shared, copied.then(|| take(MemoryClass::Private))));
            }
            let (shared, copy) = last.expect("a block");
            let at = if own { 0 } else { k as u64 * INPUT };
            let copy = copy.map(|copy| (copy, at));
            let (shared, at) = match shared {
                Some(shared) => (shared, at),
                None => {
                    if k % SLAB == 0 {
                        let slab = HostImport::sized(name, device, SLAB as u64 * PAGE)?;
                        made_of.imports.push(slab);
                    }
                    (made_of.imports[k / SLAB].block.id, (k % SLAB) as u64 * PAGE)
                }
            };
            let words = bytes(&(0..FOLD_THREADS).map(|i| word(k, i)).collect::<Vec<_>>());
            // The buffer over the same bytes that the test writes them through.
            let host = (device.new_buffer(shared, at, INPUT, None)).expect("a buffer");
            write(&host, &words);
            made_of.buffers.push(match made {
                Made::Shared => host,
                Made::Named => {
                    let buffer = (device.new_managed_buffer((shared, at), copy, INPUT, 0))
                        .expect("a buffer");
                    buffer.did_modify_range(0, INPUT).expect("the range");
                    buffer
                }
                Made::WithBytes | Made::Imported => {
                    (device.new_managed_buffer((shared, at), copy, INPUT, INPUT)).expect("a buffer")
                }
            });
        }
        Some(made_of)
    }

    /// Lets them go.
    fn end(self, device: &Device) {
        drop(self.buffers);
        for import in self.imports {
            import.end(device);
        }
        for block in self.blocks {
            device.release_block(block).expect("the block");
        }
    }
}

/// The folds whose inputs live on past them: their device copies' blocks fill several of the
/// pool's allocations, so a later fold's lie in more than one, some made as its inputs are.
const KEPT: usize = 6;

/// One fold of `count` inputs made as `how`, its words those of `round`, dispatched on a queue of
/// its own: what it read wrong, or nothing. `parts` is `count` where the kernel writes each partial
/// result, else 1. `bound` runs between the last binding and the dispatch.
/// Its inputs join `kept`, and the oldest there past [`KEPT`] go.
fn fold(
    name: &str,
    device: &Device,
    (state, count, parts): (&ComputePipelineState, usize, usize),
    (how, round): ((Made, bool), usize),
    kept: &mut VecDeque<Inputs>,
    bound: impl FnOnce(),
) -> Vec<String> {
    let word = |k: usize, i: u32| fold_word(k + 1000 * round, i);
    let mut wrong = Vec::new();
    let Some(inputs) = Inputs::new(name, device, count, how, word) else {
        return wrong;
    };
    let hidden = words_buffer(device, &[0; 16]);
    let out = words_buffer(device, &vec![0xAAAA_AAAA; FOLD_THREADS as usize * parts]);
    dispatched(name, device, state, |encoder| {
        bind_hidden(encoder, &hidden)?;
        for (k, buffer) in inputs.buffers.iter().chain([&out]).enumerate() {
            encoder.set_buffer(Some(buffer), 0, k as u32 + 3)?;
        }
        bound();
        encoder.dispatch_threads([FOLD_THREADS, 1, 1], [64, 1, 1])
    });
    let got = words(&out);
    let row = |part: usize| &got[part * FOLD_THREADS as usize..];
    let what = format!("{count} inputs, parts {parts}, round {round} {how:?}");
    let at = |part: usize| if parts == 1 { count } else { part + 1 };
    let bad: Vec<(usize, u32)> = (0..parts)
        .flat_map(|part| (0..FOLD_THREADS).map(move |i| (part, i)))
        .filter(|&(part, i)| row(part)[i as usize] != folded(at(part), i, word))
        .collect();
    if let Some(&(part, i)) = bad.first() {
        wrong.push(format!(
            "{what}: {} wrong, the first part {part} thread {i}: {:08x} for {:08x}",
            bad.len(),
            row(part)[i as usize],
            folded(at(part), i, word)
        ));
    }
    if parts > 1 {
        // An input's word is what its part has less 31 times what the one before has.
        for part in 0..parts {
            let last = if part == 0 { 0 } else { row(part - 1)[0] };
            let read = row(part)[0].wrapping_sub(last.wrapping_mul(31));
            if read != word(part, 0) {
                let whose = (0..=round * 1000 + count).find(|&k| fold_word(k, 0) == read);
                wrong.push(format!(
                    "{what}: input {part}: {read:08x}, that of {whose:?}"
                ));
            }
        }
    }
    drop(out);
    kept.push_back(inputs);
    if kept.len() > KEPT {
        kept.pop_front().expect("the oldest").end(device);
    }
    wrong
}

/// The kernel that folds `count` inputs, writing each partial result where `each`.
fn fold_library(count: usize, each: bool) -> Library {
    Library::from_air(&llvm_assemble_text(&fold_module(count, each))).expect("the library")
}

const FORMS: [Made; 4] = [Made::Imported, Made::WithBytes, Made::Named, Made::Shared];

/// Fails with what was read `wrong`, each line printed.
#[track_caller]
fn none_wrong(name: &str, wrong: &[String]) {
    for line in wrong {
        println!("{name}: {line}");
    }
    assert!(wrong.is_empty(), "{name}: {} wrong", wrong.len());
}

/// Kernels that read up to 901 buffers, each of its own, in one order: a buffer read before its
/// bytes are there, or another's in its place, moves every thread's answer. No round's words are
/// another's, so bytes left of an earlier one show.
#[test]
fn an_opencl_kernel_reads_hundreds_of_buffers() {
    let counts = [499, 255, 256, 80, 901];
    let libraries = counts.map(|count| {
        let mut each = vec![(fold_library(count, false), 1)];
        if count < 512 {
            each.push((fold_library(count, true), count));
        }
        each
    });
    each_device_in_both_forms(|name, _, device| {
        let (mut wrong, mut kept) = (Vec::new(), VecDeque::new());
        let mut round = 0;
        for (count, pair) in counts.into_iter().zip(&libraries) {
            for (library, parts) in pair {
                let state = state(&device, library, "__entry_many");
                for how in (FORMS.iter().flat_map(|&made| [(made, true), (made, false)]))
                    .cycle()
                    .take(24)
                {
                    round += 1;
                    let kernel = (&state, count, *parts);
                    wrong.extend(fold(name, &device, kernel, (how, round), &mut kept, || ()));
                }
            }
        }
        for inputs in kept {
            inputs.end(&device);
        }
        none_wrong(name, &wrong);
        println!("{name}: folds of {counts:?} inputs");
    });
}

/// The same while other queues commit: the inputs' first bytes go with whichever command buffer is
/// committed next, another queue's while the fold's encoder is open, or one that is held at an
/// event behind which the fold runs. Each kernel is new, so its pipeline is made meanwhile, and the
/// others make, fill and drop Managed buffers of the inputs' size all the while.
#[test]
fn hundreds_of_buffers_are_read_right_beside_other_queues_commits() {
    let counts: [usize; 12] = std::array::from_fn(|n| 499 - 7 * n);
    // Those of an even count write each partial result.
    let each = |count: usize| count.is_multiple_of(2);
    let libraries = counts.map(|count| fold_library(count, each(count)));
    let other = fold_library(120, true);
    each_device_in_both_forms(|name, _, device| {
        let stop = AtomicBool::new(false);
        let (commits, others) = (AtomicUsize::new(0), Mutex::new(Vec::new()));
        let (mut wrong, mut kept) = (Vec::new(), VecDeque::new());
        std::thread::scope(|scope| {
            let (stop, commits, device, others) = (&stop, &commits, &device, &others);
            scope.spawn(|| {
                let (state, mut kept) = (state(device, &other, "__entry_many"), VecDeque::new());
                for round in 1000.. {
                    if stop.load(Ordering::SeqCst) {
                        break;
                    }
                    let how = (Made::WithBytes, round % 2 == 0);
                    let bad = fold(
                        name,
                        device,
                        (&state, 120, 120),
                        (how, round),
                        &mut kept,
                        || (),
                    );
                    others.lock().expect("the others' list").extend(bad);
                    commits.fetch_add(1, Ordering::SeqCst);
                }
                for inputs in kept {
                    inputs.end(device);
                }
            });
            for thread in 0..2 {
                scope.spawn(move || {
                    let queue = device.new_command_queue(8).expect("a queue");
                    let mut round = 0;
                    while !stop.load(Ordering::SeqCst) {
                        round += 1;
                        let word = |k: usize, i: u32| !fold_word(k + 1000 * round, i);
                        let how = (Made::WithBytes, round % 2 == thread);
                        let Some(inputs) = Inputs::new(name, device, 16, how, word) else {
                            return;
                        };
                        let to = words_buffer(device, &vec![0; FOLD_THREADS as usize * 16]);
                        let command_buffer = queue.command_buffer().expect("a command buffer");
                        let mut blit =
                            (command_buffer.blit_command_encoder()).expect("a blit encoder");
                        for (k, buffer) in inputs.buffers.iter().enumerate() {
                            blit.copy_from_buffer_to_buffer(
                                buffer,
                                0,
                                &to,
                                k as u64 * INPUT,
                                INPUT,
                            )
                            .expect("a copy");
                        }
                        blit.end_encoding();
                        command_buffer.commit().expect("the commit");
                        // Every other one's buffers go while it runs.
                        if round % 2 == 0 {
                            command_buffer.wait_until_completed().expect("its end");
                        }
                        commits.fetch_add(1, Ordering::SeqCst);
                        inputs.end(device);
                    }
                });
            }
            let mut round = 0;
            for (&count, library) in counts.iter().zip(&libraries) {
                let state = state(device, library, "__entry_many");
                for (n, how) in (FORMS.iter())
                    .flat_map(|&made| [(made, true), (made, false)])
                    .enumerate()
                {
                    round += 1;
                    let event = device.new_shared_event().expect("an event");
                    let queue = device.new_command_queue(1).expect("a queue");
                    let held = queue.command_buffer().expect("a command buffer");
                    (held.encode_wait_for_event(event.as_event(), 1)).expect("the wait");
                    let kernel = (&state, count, if each(count) { count } else { 1 });
                    wrong.extend(fold(name, device, kernel, (how, round), &mut kept, || {
                        // The inputs are made and bound: one held takes their first bytes in
                        // every other round, and the others' commits do in the rest.
                        if n % 2 == 0 {
                            held.commit().expect("the commit");
                        }
                        let from = commits.load(Ordering::SeqCst);
                        within("two commits of the others", || {
                            commits.load(Ordering::SeqCst) >= from + 2
                        });
                    }));
                    event.set_signaled_value(1);
                }
            }
            stop.store(true, Ordering::SeqCst);
        });
        for inputs in kept {
            inputs.end(&device);
        }
        wrong.extend(others.into_inner().expect("the others' list"));
        none_wrong(name, &wrong);
        let others = commits.load(Ordering::SeqCst);
        println!("{name}: folds of {counts:?} inputs beside {others} commits");
    });
}
