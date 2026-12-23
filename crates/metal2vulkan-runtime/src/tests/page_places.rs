//! Each 4 KiB page a blit copies lands whole in its own place, under a device cfg on every device
//! of the cfg's kind. Threads that share one queue copy buffers of 1 MiB as fast as the device
//! takes them, and the CPU compares every page of every buffer it can read after each turn.
//!
//! On a UHD Graphics 630 with Intel's Windows driver 31.0.101.2140 a program of plain Vulkan copies
//! in this pattern, with eight threads and an allocation for each buffer, found 64-byte blocks of a
//! page wrong 38 times in 1,295 s: they held another page's data, or missed their own. The wrong
//! page now and then lay in the copies' source, which nothing on the GPU writes, so the source is
//! compared too.
//!
//! The runtime's own copies met it there too: the soak below found page 101's data in page 109 of a
//! Shared buffer after 31.7 s.
//!
//! The suite's test runs for seconds and holds the pattern and the comparison. A fault that comes
//! that seldom takes the ignored `soak_` test, which runs alone until its first wrong page, or for
//! 210 s, without the validation layer, whose work a copy would wait for (docs/VALIDATION.md,
//! "Copied pages").

use std::collections::BTreeMap;

/// The words of a page, the pages of a buffer and the words of one of the blocks a wrong page is
/// reported in.
const PAGE: usize = 1024;
const PAGES: usize = 256;
const BLOCK: usize = 16;

/// The turns whose words differ from each other, for one thread: the turns take them in order.
const PATTERNS: u32 = 8;

/// The word at `at` of the buffers of `thread` in a turn of `pattern`: every word of a buffer, of
/// a thread and of a pattern is its own.
fn word(pattern: u32, thread: u32, at: usize) -> u32 {
    pattern << 22 | thread << 18 | at as u32
}

/// The words of a whole buffer of `thread` in a turn of `pattern`.
fn words(pattern: u32, thread: u32) -> Vec<u32> {
    (0..PAGES * PAGE)
        .map(|at| word(pattern, thread, at))
        .collect()
}

/// The pages of `found` that differ from `expected`, `thread`'s words in a turn of `pattern`, a
/// line each: how many of its blocks are wrong, and what they hold.
fn wrong_pages(found: &[u32], expected: &[u32], pattern: u32, thread: u32) -> Vec<String> {
    if found == expected {
        return Vec::new();
    }
    let mut out = Vec::new();
    for (page, (found, expected)) in (found.chunks(PAGE).zip(expected.chunks(PAGE))).enumerate() {
        let mut held: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (at, (found, expected)) in (found.chunks(BLOCK).zip(expected.chunks(BLOCK))).enumerate()
        {
            if found != expected {
                let holds = holds(found, at, pattern, thread);
                held.entry(holds).or_default().push(at);
            }
        }
        if held.is_empty() {
            continue;
        }
        let blocks: usize = held.values().map(Vec::len).sum();
        let held: Vec<String> = (held.iter())
            .map(|(holds, blocks)| format!("{holds} in blocks {blocks:?}"))
            .collect();
        out.push(format!(
            "page {page}: {blocks} of its {} blocks of 64 bytes wrong: {}",
            PAGE / BLOCK,
            held.join("; ")
        ));
    }
    out
}

/// What the wrong block `at` of a page holds: another page's words, in that block's own place, or
/// none of the test's.
fn holds(found: &[u32], at: usize, pattern: u32, thread: u32) -> String {
    let first = found[0];
    let in_order = (found.iter().enumerate()).all(|(i, &w)| w == first.wrapping_add(i as u32));
    let of = (first >> 22, first >> 18 & 15);
    if !in_order || first as usize % PAGE != at * BLOCK || of.0 >= PATTERNS {
        return format!("words that are no page's there, the first {first:#010x},");
    }
    let page = first as usize / PAGE % PAGES;
    match (of.0 == pattern, of.1 == thread) {
        (true, true) => format!("page {page}'s words of this turn"),
        (false, true) => format!("page {page}'s words of an earlier turn"),
        (_, false) => format!("page {page}'s words of thread {}", of.1),
    }
}

/// The report of a page with another page's blocks, an earlier turn's and foreign words, exactly,
/// and none for a whole buffer.
#[test]
fn a_wrong_page_is_reported_with_what_it_holds() {
    let (pattern, thread) = (5, 3);
    let expected = words(pattern, thread);
    assert_eq!(
        wrong_pages(&expected, &expected, pattern, thread),
        [""; 0],
        "a whole buffer"
    );
    let mut found = expected.clone();
    for block in [0, 1, 63] {
        let (from, to) = (57 * PAGE + block * BLOCK, 76 * PAGE + block * BLOCK);
        found[to..to + BLOCK].copy_from_slice(&expected[from..from + BLOCK]);
    }
    let last = PAGES * PAGE - BLOCK;
    found[last..].copy_from_slice(&words(pattern - 1, thread)[last..]);
    found[2 * PAGE + 5] = 0xdead_beef;
    let first = word(pattern, thread, 2 * PAGE);
    assert_eq!(
        wrong_pages(&found, &expected, pattern, thread),
        [
            format!(
                "page 2: 1 of its 64 blocks of 64 bytes wrong: words that are no page's there, \
                 the first {first:#010x}, in blocks [0]"
            ),
            "page 76: 3 of its 64 blocks of 64 bytes wrong: page 57's words of this turn in \
             blocks [0, 1, 63]"
                .to_owned(),
            "page 255: 1 of its 64 blocks of 64 bytes wrong: page 255's words of an earlier turn \
             in blocks [63]"
                .to_owned(),
        ]
    );
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use super::{words, wrong_pages, PAGE, PAGES, PATTERNS};
    use crate::tests::command::on_device::{each_device, on_each_device};
    use crate::tests::labels::Label;
    use crate::tests::validation::unlayered;
    use crate::{Block, Buffer, CommandBufferError, CommandQueue, Device, MemoryClass};
    use ash::vk;
    use std::collections::BTreeSet;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::Mutex;
    use std::thread;
    use std::time::{Duration, Instant};

    /// How long the suite's test copies, and the soak.
    const QUICK: Duration = Duration::from_secs(3);
    const SOAK: Duration = Duration::from_secs(210);

    /// The threads of a soak, and the most of the suite's test, which takes one for every two of
    /// the host's.
    const THREADS: usize = 8;

    /// The bytes of a buffer.
    const BYTES: u64 = (PAGES * PAGE * 4) as u64;

    /// A thread's buffers, in the order of [`Copies::buffers`]: four Shared, then a Private.
    const NAMES: [&str; 5] = ["the source", "the near copy", "one", "two", "the Private"];

    /// How a run ended early.
    enum Ended {
        /// A page was wrong: the turn's report.
        Wrong(String),
        /// The device was lost, or a command buffer failed otherwise.
        Failed(CommandBufferError),
    }

    /// What the threads share.
    struct Run<'a> {
        name: &'a str,
        queue: &'a CommandQueue,
        length: Duration,
        started: Instant,
        /// The pages the completed copies wrote.
        pages: AtomicU64,
        stop: AtomicBool,
        ended: Mutex<Vec<Ended>>,
    }

    /// One thread's buffers and the blocks they lie in.
    struct Copies {
        buffers: Vec<Buffer>,
        blocks: Vec<Block>,
    }

    impl Copies {
        fn new(name: &str, device: &Device) -> Copies {
            let mut made = Copies {
                buffers: Vec::new(),
                blocks: Vec::new(),
            };
            for (index, what) in NAMES.iter().enumerate() {
                let class = match index {
                    4 => MemoryClass::Private,
                    _ => MemoryClass::Shared,
                };
                let block = (device.take_block(class, BYTES))
                    .unwrap_or_else(|error| panic!("{name}: {what}'s block: {error}"));
                let buffer = (device.new_buffer(block.id, 0, BYTES, Some(0)))
                    .unwrap_or_else(|error| panic!("{name}: {what}: {error}"));
                made.buffers.push(buffer);
                made.blocks.push(block);
            }
            made
        }
    }

    /// `buffer`'s words, which the host maps and no command in flight writes.
    fn contents(buffer: &Buffer) -> &[u32] {
        let contents = buffer.contents().expect("a Shared buffer's contents");
        // SAFETY: the buffer's bytes are mapped while it lives, at a multiple of 4, and the thread
        // that owns it has waited for every command buffer that names it.
        unsafe { std::slice::from_raw_parts(contents.as_ptr().cast(), PAGES * PAGE) }
    }

    impl Run<'_> {
        /// One command buffer that copies `from` to each of `to`, waited for. False where it
        /// failed, which ends the run.
        fn copied(&self, from: &Buffer, to: &[&Buffer]) -> bool {
            let command_buffer = self.queue.command_buffer().expect("a command buffer");
            let mut encoder = command_buffer.blit_command_encoder().expect("an encoder");
            for to in to {
                (encoder.copy_from_buffer_to_buffer(from, 0, to, 0, BYTES)).expect("a copy");
            }
            encoder.end_encoding();
            command_buffer.commit().expect("a commit");
            command_buffer
                .wait_until_completed()
                .expect("a wait outside a handler");
            match command_buffer.error() {
                None => {
                    let pages = (to.len() * PAGES) as u64;
                    self.pages.fetch_add(pages, Ordering::Relaxed);
                    true
                }
                Some(error) => {
                    self.end(Ended::Failed(error));
                    false
                }
            }
        }

        fn end(&self, ended: Ended) {
            self.stop.store(true, Ordering::Relaxed);
            self.ended.lock().expect("no thread panicked").push(ended);
        }

        /// A thread's turns, until the time is up or a thread ended the run.
        fn turns(&self, thread: u32, Copies { buffers, .. }: &Copies) {
            let patterns: Vec<Vec<u32>> = (0..PATTERNS).map(|of| words(of, thread)).collect();
            let [source, near, one, two, private] = &buffers[..] else {
                unreachable!("a buffer for each name");
            };
            for turn in 0u64.. {
                if self.stop.load(Ordering::Relaxed) || self.started.elapsed() >= self.length {
                    return;
                }
                let pattern = (turn % u64::from(PATTERNS)) as u32;
                let expected = &patterns[pattern as usize];
                let to = source.contents().expect("a Shared buffer's contents");
                // SAFETY: as in `contents`; the thread holds no slice of the source here.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        expected.as_ptr(),
                        to.as_ptr().cast(),
                        expected.len(),
                    );
                }
                if !(self.copied(source, &[near, private])
                    && self.copied(private, &[one])
                    && self.copied(private, &[two]))
                {
                    return;
                }
                let mut wrong = Vec::new();
                for (what, buffer) in NAMES.iter().zip([source, near, one, two]) {
                    let address = buffer.gpu_address();
                    for page in wrong_pages(contents(buffer), expected, pattern, thread) {
                        wrong.push(format!("  {what} at {address:#x}, {page}"));
                    }
                }
                if !wrong.is_empty() {
                    let after = self.started.elapsed().as_secs_f64();
                    self.end(Ended::Wrong(format!(
                        "after {after:.1} s, thread {thread}, turn {turn}:\n{}",
                        wrong.join("\n")
                    )));
                    return;
                }
            }
        }
    }

    /// The driver's version and the memory types of the Shared and the Private buffers.
    fn driver_and_memory(device: &Device) -> String {
        let raw = device.raw();
        // SAFETY: the device's own instance and physical device.
        let (properties, memory) = unsafe {
            (
                (raw.instance).get_physical_device_properties(raw.physical_device),
                (raw.instance).get_physical_device_memory_properties(raw.physical_device),
            )
        };
        let named = |index: u32| {
            let flags = memory.memory_types[index as usize].property_flags;
            let named: Vec<&str> = [
                (vk::MemoryPropertyFlags::DEVICE_LOCAL, "device-local"),
                (vk::MemoryPropertyFlags::HOST_VISIBLE, "host-visible"),
                (vk::MemoryPropertyFlags::HOST_COHERENT, "host-coherent"),
                (vk::MemoryPropertyFlags::HOST_CACHED, "host-cached"),
            ]
            .into_iter()
            .filter(|(flag, _)| flags.contains(*flag))
            .map(|(_, name)| name)
            .collect();
            format!("type {index} ({})", named.join(", "))
        };
        let types = device.core().memory_types;
        format!(
            "driver version {:#x}, Shared memory {}, Private memory {}",
            properties.driver_version,
            named(types.shared),
            named(types.private)
        )
    }

    /// Copies for `length` on `threads` threads, prints what ran, and
    /// fails at a wrong page, at a command buffer that failed, or where nothing was copied.
    fn run(name: &str, device: Device, threads: usize, length: Duration) {
        let of = driver_and_memory(&device);
        let queue = device.new_command_queue(64).expect("a queue");
        let copies: Vec<Copies> = (0..threads).map(|_| Copies::new(name, &device)).collect();
        let blocks = || copies.iter().flat_map(|copies| &copies.blocks);
        let allocations = (blocks().map(|block| block.allocation.get()))
            .collect::<BTreeSet<_>>()
            .len();
        let in_use = device.counters().gauges().allocations_in_use;
        let run = Run {
            name,
            queue: &queue,
            length,
            started: Instant::now(),
            pages: AtomicU64::new(0),
            stop: AtomicBool::new(false),
            ended: Mutex::new(Vec::new()),
        };
        thread::scope(|scope| {
            for (thread, copies) in copies.iter().enumerate() {
                let run = &run;
                scope.spawn(move || run.turns(thread as u32, copies));
            }
        });
        let took = run.started.elapsed().as_secs_f64();
        let pages = run.pages.load(Ordering::Relaxed);
        let ended = run.ended.into_inner().expect("no thread panicked");
        println!(
            "page places: {}: {of}: {} buffers of 1 MiB in {allocations} allocations ({in_use} \
             of the pool's in use), {threads} threads, {took:.1} s, {pages} pages of 4 KiB \
             copied, {}",
            run.name,
            blocks().count(),
            match ended.first() {
                None => "every page in its place",
                Some(Ended::Wrong(_)) => "WRONG PAGES",
                Some(Ended::Failed(_)) => "A FAILED COMMAND BUFFER",
            }
        );
        // A wrong page first: where both came, the failure may be its consequence.
        let wrong: Vec<&str> = (ended.iter())
            .filter_map(|ended| match ended {
                Ended::Wrong(report) => Some(report.as_str()),
                Ended::Failed(_) => None,
            })
            .collect();
        let failed = ended.iter().find_map(|ended| match ended {
            Ended::Failed(error) => Some(*error),
            Ended::Wrong(_) => None,
        });
        let failure = failed.map(|error| match (error, device.loss()) {
            (CommandBufferError::DeviceLost { .. }, Some(loss)) => {
                format!("the device was lost after {took:.1} s: {loss:?}")
            }
            (error, _) => format!("a command buffer failed after {took:.1} s: {error:?}"),
        });
        assert!(
            wrong.is_empty(),
            "{name} ({of}): pages of finished copies are wrong {}\n{}",
            wrong.join("\n"),
            failure.as_deref().unwrap_or("no command buffer failed")
        );
        if let Some(failure) = failure {
            panic!("{name} ({of}): no page was wrong; {failure}");
        }
        assert!(pages > 0, "{name}: nothing was copied");
    }

    /// The pattern for 3 s, on one thread for every two of the host's and at most eight, beside
    /// the suite's other tests: every page of every buffer in its place.
    #[test]
    fn every_device_leaves_each_copied_page_in_its_place() {
        let cores = thread::available_parallelism().map_or(1, |cores| cores.get());
        let threads = (cores / 2).clamp(1, THREADS);
        each_device(Label::PagePlaces, |name, _, device| {
            run(name, device, threads, QUICK);
        });
    }

    /// The pattern on eight threads until the first wrong page, or for 210 s, on each device of the
    /// cfg's kind in turn, without the validation layer.
    #[test]
    #[ignore = "a soak: 210 s of copies that take the device whole; run it by name"]
    fn soak_every_device_leaves_each_copied_page_in_its_place() {
        let test = Label::PagePlacesSoak;
        let instance = unlayered(test.name());
        on_each_device(test, &instance, |name, _, device| {
            run(name, device, THREADS, SOAK);
        });
    }
}
