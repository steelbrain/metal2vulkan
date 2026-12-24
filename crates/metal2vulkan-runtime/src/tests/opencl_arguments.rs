//! Kernels of OpenCL mode of more buffer-indexed arguments than Metal's table has entries, under
//! a device cfg on every device of the cfg's kind: `metal2vulkan_devtools::opencl_arguments`'s
//! kernel, each argument bound 3 past its own index, as its reflection states it. Apple's OpenCL
//! runs such kernels on an M3 Max and answers what is computed here (the conformance crate's probe
//! `opencl_arguments`).

use crate::tests::command::on_device::{dispatched, each_device};
use crate::tests::opencl_mode::{state, words, words_buffer};
use crate::{
    Buffer, ComputeCommandEncoder, ComputePipelineState, Device, DispatchType, Error, Library,
    Refusal,
};
use metal2vulkan_devtools::llvm_assemble_text;
use metal2vulkan_devtools::opencl_arguments::{after, arguments, before, held, hinted, module};
use metal2vulkan_devtools::opencl_arguments::{Argument, THREADS, WORDS};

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
