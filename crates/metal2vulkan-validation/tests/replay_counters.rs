//! The player's bookkeeping of a runtime's counters (`replay::Player`, `docs/REPLAY-STREAM.md`,
//! section 10), against a backend of the test's own that counts without allocating.
//!
//! - The report's count lines of a fixed stream are these lines: each completed group's, each
//!   frame's and the total's counts, the runtime's counters by name in sorted order whatever order
//!   the backend gives them in, a check's own readback left out of every group and of the
//!   total.
//! - A backend whose counters name others mid-play, or one counter twice, stops the play with the
//!   player's refusal.
//! - Playing 1,000 commits through a backend of 235 counters allocates at most
//!   [`ALLOCATIONS_PER_GROUP`] times per completed group: no counter's name or value is put in
//!   a map of its own, only each group's counts, as two vectors.
//!
//! This binary installs its own counting allocator, so it is a binary of its own (as
//! `tests/integration/main.rs` says of such tests), and runs one test to a process, as nextest
//! runs them, so no other test thread allocates while one measures.

use metal2vulkan_validation::replay::{
    Backend, Call, CounterRead, Gauges, Made, PlayError, Player, StreamReader, StreamWriter, Value,
};
use metal2vulkan_validation::ScratchDir;
use std::alloc::{GlobalAlloc, Layout, System};
use std::fs::File;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

/// The allocations made so far, by every thread of the process.
static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);

/// The system's allocator, each allocation and reallocation counted in [`ALLOCATIONS`].
struct Counting;

// SAFETY: every method forwards to `System` with the caller's arguments; the count decides nothing.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: the caller's layout, as `GlobalAlloc::alloc` requires.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: as above.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from this allocator, which is `System`'s, with `layout`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: as for `dealloc`, and `new_size` as the caller gives it.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The most allocations the player may make for one completed group of the 1,000 commits,
/// the stream's reading and the backend's calls included.
const ALLOCATIONS_PER_GROUP: u64 = 24;

/// A backend that plays nothing and counts: its counters are `names`, given in that order, each
/// the commits so far times its step (its position plus one), but for the last, the reads of
/// objects. It allocates nothing past its making but the bytes of a read.
struct Counted {
    names: Vec<&'static str>,
    /// The names its counters take once a command buffer was committed, where given.
    renamed: Option<Vec<&'static str>>,
    commits: u64,
    reads: u64,
}

impl Counted {
    fn new(names: Vec<&'static str>) -> Counted {
        Counted {
            names,
            renamed: None,
            commits: 0,
            reads: 0,
        }
    }

    /// Each counter with its value now, in the backend's order.
    fn values(&self) -> impl Iterator<Item = (&'static str, u64)> + '_ {
        let names = match &self.renamed {
            Some(renamed) if self.commits > 0 => renamed,
            _ => &self.names,
        };
        let last = names.len() - 1;
        names.iter().enumerate().map(move |(at, &name)| {
            let value = match at == last {
                true => self.reads,
                false => self.commits * (at as u64 + 1),
            };
            (name, value)
        })
    }
}

impl Backend for Counted {
    fn call(&mut self, call: &Call) -> Result<Made, PlayError> {
        if &*call.selector == "commit" {
            self.commits += 1;
        }
        Ok(Made::default())
    }

    fn write(&mut self, _target: u64, _offset: u64, _bytes: &[u8]) -> Result<(), PlayError> {
        Ok(())
    }

    fn wait(&mut self, _command_buffer: u64) -> Result<(), PlayError> {
        Ok(())
    }

    fn gpu_interval(&mut self, _command_buffer: u64) -> Option<(u64, u64)> {
        None
    }

    fn read(&mut self, object: u64) -> Result<Vec<u8>, PlayError> {
        self.reads += 1;
        Ok(object.to_le_bytes().to_vec())
    }

    fn resource_id(&mut self, _object: u64) -> Result<Option<u64>, PlayError> {
        Ok(None)
    }

    fn heap_size_and_align(
        &mut self,
        _call: &Call,
        _descriptor: &[Call],
    ) -> Result<(u64, u64), PlayError> {
        Ok((0, 1))
    }

    fn counters(&mut self, read: &mut CounterRead) {
        read.extend(self.values());
    }

    fn lines(&self) -> Vec<String> {
        Vec::new()
    }

    fn live(&mut self) -> Gauges {
        Gauges::new()
    }
}

/// The stream `build` writes, in `dir`.
fn written(
    dir: &ScratchDir,
    build: impl FnOnce(&mut StreamWriter<File>) -> std::io::Result<()>,
) -> PathBuf {
    let path = dir.path().join("s.m2vr");
    let mut writer = StreamWriter::new(File::create(&path).unwrap()).unwrap();
    build(&mut writer).unwrap();
    writer.finish().unwrap();
    path
}

/// The lines of a report that hold counts: each completed group's, each frame's and the total's.
fn counted(lines: Vec<String>) -> Vec<String> {
    let counts = ["completed ", "frame ", "total "];
    let counted = |line: &String| counts.iter().any(|start| line.starts_with(start));
    lines.into_iter().filter(counted).collect()
}

/// Two frames: the first commits two command buffers, then checks buffer #3, which the backend
/// reads as a read of its own (its last counter, `reads`), then presents; the second commits one
/// and presents. The backend gives its counters out of sorted order, a name that starts another
/// among them.
#[test]
fn a_play_s_counts_are_these_lines() {
    let dir = ScratchDir::new("replay-counters-lines").unwrap();
    let path = written(&dir, |w| {
        w.call("MTLCreateSystemDefaultDevice", 0, 1, &[], &[])?;
        w.call("newCommandQueue", 1, 2, &[], &[])?;
        let buffer = [Value::Uint(16), Value::Uint(0)];
        w.call("newBufferWithLength:options:", 1, 3, &buffer, &[])?;
        for command_buffer in [4, 5] {
            w.call("commandBuffer", 2, command_buffer, &[], &[])?;
            w.call("commit", command_buffer, 0, &[], &[])?;
        }
        w.call("m2v.check", 0, 0, &[Value::Object(3)], &[])?;
        w.call("m2v.present", 1, 0, &[Value::Nil], &[])?;
        w.call("commandBuffer", 2, 6, &[], &[])?;
        w.call("commit", 6, 0, &[], &[])?;
        w.call("m2v.present", 1, 0, &[Value::Nil], &[])
    });
    let names = vec![
        "submissions",
        "passes",
        "barriers",
        "pass",
        "a_first",
        "reads",
    ];
    let mut backend = Counted::new(names);
    let mut reader = StreamReader::open(&[path], None).unwrap();
    let (report, ended) = Player::new(&mut backend).play(&mut reader);
    ended.unwrap();
    let stream = |calls, commits| {
        format!(
            " stream address_arguments=0 address_looking_words=0 blits=0 calls={calls} \
             commits={commits} compute_buffer_binds=0 compute_buffer_changes=0 \
             compute_offset_changes=0 dispatches=0 draws=0 encoders=0 misaligned_address_words=0 \
             noted_words=0 relocated_words=0 remembered_words=0 render_buffer_binds=0 \
             render_buffer_changes=0 render_offset_changes=0 texel_only_words=0 \
             words_moved_under_a_wait=0 written_bytes=0"
        )
    };
    // Each commit adds its step to each counter: a_first 5, barriers 3, pass 4, passes 2,
    // submissions 1.
    let executed = |commits: u64| {
        let step = |at: u64| commits * at;
        format!(
            " executed a_first={} barriers={} pass={} passes={} reads=0 submissions={}",
            step(5),
            step(3),
            step(4),
            step(2),
            step(1)
        )
    };
    let lines = [
        format!("completed #4{}{}", stream(4, 1), executed(1)),
        format!("completed #5{}{}", stream(2, 1), executed(1)),
        format!("completed #6{}{}", stream(4, 1), executed(1)),
        format!("frame 0{}{}", stream(6, 2), executed(2)),
        format!("frame 1{}{}", stream(4, 1), executed(1)),
        format!("total{}{}", stream(12, 3), executed(3)),
    ];
    assert_eq!(counted(report.lines()), lines);
}

/// 1,000 commits, each its own group, with a present after every tenth, through a backend of 235
/// counters given out of sorted order: the play allocates at most [`ALLOCATIONS_PER_GROUP`] times
/// a group.
#[test]
fn a_completed_group_allocates_a_bounded_number_of_times() {
    const COMMITS: u64 = 1_000;
    let dir = ScratchDir::new("replay-counters-allocations").unwrap();
    let path = written(&dir, |w| {
        w.call("MTLCreateSystemDefaultDevice", 0, 1, &[], &[])?;
        w.call("newCommandQueue", 1, 2, &[], &[])?;
        for at in 0..COMMITS {
            let command_buffer = 3 + at;
            w.call("commandBuffer", 2, command_buffer, &[], &[])?;
            w.call("commit", command_buffer, 0, &[], &[])?;
            if at % 10 == 9 {
                w.call("m2v.present", 1, 0, &[Value::Nil], &[])?;
            }
        }
        Ok(())
    });
    let names = (0..235).map(|at| {
        let name = format!("counter_{:03}", at * 97 % 235);
        &*Box::leak(name.into_boxed_str())
    });
    let mut backend = Counted::new(names.collect());
    let mut reader = StreamReader::open(&[path], None).unwrap();
    let before = ALLOCATIONS.load(Ordering::Relaxed);
    let (report, ended) = Player::new(&mut backend).play(&mut reader);
    let allocations = ALLOCATIONS.load(Ordering::Relaxed) - before;
    ended.unwrap();
    let groups = report.completed.len() as u64;
    assert_eq!((groups, report.frames.len()), (COMMITS, 100));
    let per_group = allocations.div_ceil(groups);
    eprintln!("allocations {allocations} groups {groups}: {per_group} a group");
    assert!(
        per_group <= ALLOCATIONS_PER_GROUP,
        "{allocations} allocations for {groups} groups: {per_group} a group, past {ALLOCATIONS_PER_GROUP}"
    );
}

/// The first read of counters `a` and `b` fixes their names: a later read in another order, of
/// fewer or of more stops the play at the group that read it, at the first position that differs,
/// and a first read that names a counter twice stops it before its first call.
#[test]
fn a_read_of_other_counters_stops_the_play() {
    let dir = ScratchDir::new("replay-counters-renamed").unwrap();
    let path = written(&dir, |w| {
        w.call("MTLCreateSystemDefaultDevice", 0, 1, &[], &[])?;
        w.call("newCommandQueue", 1, 2, &[], &[])?;
        w.call("commandBuffer", 2, 3, &[], &[])?;
        w.call("commit", 3, 0, &[], &[])?;
        w.call("m2v.present", 1, 0, &[Value::Nil], &[])
    });
    let differing = [
        (
            vec!["b", "a"],
            "b at position 0, where the play's first read named a",
        ),
        (
            vec!["a"],
            "none at position 1, where the play's first read named b",
        ),
        (
            vec!["a", "b", "c"],
            "c at position 2, where the play's first read named none",
        ),
    ];
    for (renamed, why) in differing {
        let mut backend = Counted::new(vec!["a", "b"]);
        backend.renamed = Some(renamed);
        let mut reader = StreamReader::open(std::slice::from_ref(&path), None).unwrap();
        let (report, ended) = Player::new(&mut backend).play(&mut reader);
        let why = format!("counters: a read named {why}");
        assert_eq!(ended.map_err(|e| e.to_string()), Err(why));
        assert!(report.completed.is_empty(), "{:?}", report.completed);
    }
    let mut backend = Counted::new(vec!["a", "a"]);
    let mut reader = StreamReader::open(&[path], None).unwrap();
    let (report, ended) = Player::new(&mut backend).play(&mut reader);
    let why = "counters: a named twice at the play's first read".to_owned();
    assert_eq!(ended.map_err(|e| e.to_string()), Err(why));
    assert_eq!(backend.commits, 0, "{:?}", report.completed);
}
