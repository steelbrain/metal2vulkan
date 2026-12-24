//! What a command buffer that ended with an error after the GPU ran some of its work reports:
//! its status, its error, the bytes its work wrote and the shape of its `GPUStartTime` and
//! `GPUEndTime`, beside the same queue's next command buffer.
//!
//! - [`CommandBufferErrorTimes`] (`command-buffer-error-times`): one buffer two fills write, and
//!   whether each command buffer's times are positive, ordered and one time.
//! - [`CommandBufferErrorWork`] (`command-buffer-error-work`): the same failed command buffer with
//!   each fill writing a buffer of its own and a shared event signalled after its first fill's
//!   encoder and after its last encoder, so the record says whether any of its work, a signal
//!   included, lands, with the same shape of each command buffer's times.
//!
//! The error is the one plain Metal gives a blit of a `Memoryless` texture: `MTLResource.h` says
//! "Blit operations are disallowed" of such a texture, and plain Metal takes the call and ends
//! the command buffer `MTLCommandBufferErrorInvalidResource` (the probe `memoryless_uses.m`, an
//! Apple M3 Max under macOS 27.0.1), which the runtime's `CommandBufferError::InvalidResource`
//! follows. The blit has an encoder of its own between two fills' encoders, as the probe's has,
//! and the bytes after the command buffer say which fills ran.
//!
//! # Which of the failed command buffer's work lands is undefined
//!
//! Metal's documents leave it undefined (`docs/API.md`, accepted differences, Queues and command
//! buffers), so the sites that hold it are accepted differences in `known-gaps-rt.tsv`, kept for
//! what they show. Metal on the M3 Max kept the work and the signals up to the command buffer's
//! last event signal before the failing encoder and dropped the rest: in the first case's
//! recording neither fill ran, and its validation layer says "Execution of the command buffer was
//! aborted"; in the second's the first fill and the first signal landed, the second fill and the
//! second signal did not. The runtime records nothing for the blit and runs the rest of the
//! command buffer, both fills and both signals. The statuses, the errors, the shape of the times
//! and the next command buffer's work are the sites the two sides answer alike.
//!
//! # The times are the subject, read as their shape
//!
//! A command buffer that ended with an error after the GPU ran it reports its run's times on
//! Metal: an oracle probe measured positive `GPUStartTime` and `GPUEndTime`, spanning the work
//! that ran, for command buffers a protection violation or an invalid input ended, on an Apple M3
//! Max under macOS 27.0.1 and on a Radeon Pro 5300M and a UHD Graphics 630 under macOS 26.7.1.
//! This case asks the same of the memoryless blit's error, which that probe did not time. A time
//! is never recorded ([`crate::command_buffer_facts`] says why): each command buffer's pair comes
//! to four booleans, whether each is positive, whether the end is at or after the start and
//! whether the two are one time, a span of zero.
//!
//! # Why it is safe
//!
//! No shader, no draw, no dispatch, no loop. The GPU never reaches the memoryless texture on
//! either side: Metal ends the command buffer for the blit, the runtime records nothing for it.
//! The error is Metal's answer to the blit, not a fault, and the case's second command buffer, on
//! the same queue, records whether the queue goes on. The runtime's wait is bounded (`WAIT`), and
//! nothing allocates more than a few kibibytes.

use crate::case::{made, Abort, Case, Failure, Input, MetalSource, Side};
use crate::transcript::{ByteLayout, Element, Node, Observed, Sites, Value};
use crate::work::{Done, Resource, Step, Storage, TextureSpec, Work};
use metal2vulkan::metal::PixelFormat;

/// The case's name.
pub const COMMAND_BUFFER_ERROR_TIMES: &str = "command-buffer-error-times";

/// The texels a side of each texture has.
const SIDE: u64 = 16;

/// The bytes of the buffer the fills write.
const LENGTH: u64 = 64;

/// The byte the failed command buffer's first fill writes, into the buffer's first half.
const BEFORE: u8 = 0xa5;

/// The byte its second fill writes, after the blit's encoder, into the buffer's second half.
const AFTER: u8 = 0x5a;

/// The byte the completed command buffer's fill writes over the whole buffer.
const NEXT: u8 = 0x3c;

/// The two `MTLCommandBuffer` getters whose answers the case reads the shape of.
const GETTERS: [&str; 2] = ["GPUStartTime", "GPUEndTime"];

/// A 2D `RGBA8Unorm` render target of `SIDE` by `SIDE` texels in `storage`.
fn target(storage: Storage) -> TextureSpec {
    let mut spec =
        TextureSpec::texture_2d(PixelFormat::RGBA8Unorm.as_raw(), SIDE, SIDE).stored(storage);
    spec.render_target = true;
    spec
}

/// The program: one command buffer whose fill, then blit from a memoryless texture into a private
/// one, then fill, each in an encoder of its own, ends it with the blit's error, its buffer read
/// once it ended; then one whose fill completes, its buffer read again.
fn program() -> Work {
    let mut work = Work::new();
    let memoryless = work.add(Resource::Texture {
        spec: target(Storage::Memoryless),
    });
    let private = work.add(Resource::Texture {
        spec: target(Storage::Private),
    });
    let buffer = work.buffer(vec![0; LENGTH as usize]);
    let half = LENGTH / 2;
    work.step(Step::FillBuffer {
        buffer,
        offset: 0,
        length: half,
        value: BEFORE,
    });
    work.step(Step::EndEncoder);
    work.step(Step::CopyTextureToTexture {
        from: memoryless,
        from_slice: 0,
        from_level: 0,
        from_origin: [0; 3],
        size: [SIDE, SIDE, 1],
        to: private,
        to_slice: 0,
        to_level: 0,
        to_origin: [0; 3],
    });
    work.step(Step::EndEncoder);
    work.step(Step::FillBuffer {
        buffer,
        offset: half,
        length: half,
        value: AFTER,
    });
    work.step(Step::Commit);
    work.step(Step::ReadBuffer {
        buffer,
        offset: 0,
        length: LENGTH as usize,
    });
    work.step(Step::FillBuffer {
        buffer,
        offset: 0,
        length: LENGTH,
        value: NEXT,
    });
    work.step(Step::Commit);
    work.step(Step::ReadBuffer {
        buffer,
        offset: 0,
        length: LENGTH as usize,
    });
    work
}

/// The sites of what the program answered: the statuses and errors in commit order, the buffer
/// after each command buffer, and the shape of each command buffer's GPU times.
fn sites_of(done: &Done) -> Vec<Node> {
    let mut nodes = vec![
        Node::leaf(
            "statuses",
            Observed::value(Value::Lines(done.statuses.clone())),
        ),
        Node::leaf("errors", Observed::value(Value::Lines(done.errors.clone()))),
    ];
    for (at, bytes) in done.reads.iter().enumerate() {
        nodes.push(bytes_site(format!("bytes/{at}"), bytes));
    }
    nodes.extend(time_flags(done));
    nodes
}

/// A read-back buffer's bytes as a site, every byte compared.
fn bytes_site(name: String, bytes: &[u8]) -> Node {
    Node::leaf(
        name,
        Observed::bytes(bytes.to_vec(), ByteLayout::buffer(0, LENGTH, Element::U8)),
    )
}

/// The shape of each command buffer's GPU times: whether each getter answered a positive time,
/// whether the end is at or after the start, and whether the two are the same time.
fn time_flags(done: &Done) -> Vec<Node> {
    let flag = |name: String, held: bool| Node::leaf(name, Observed::value(Value::Bool(held)));
    let mut nodes = Vec::new();
    for (at, times) in done.gpu_times.iter().enumerate() {
        for (getter, time) in GETTERS.iter().zip(times) {
            nodes.push(flag(
                format!("gpu-times/{at}/positive/{getter}"),
                *time > 0.0,
            ));
        }
        nodes.push(flag(
            format!("gpu-times/{at}/interval-is-ordered"),
            times[1] >= times[0],
        ));
        nodes.push(flag(
            format!("gpu-times/{at}/span-is-zero"),
            times[1] == times[0],
        ));
    }
    nodes
}

/// `work`'s answer from `side`, or the abort that says what it left unanswered: a read for each
/// read step, and a status, an error and a pair of GPU times for each commit.
fn whole(side: &mut dyn Side, sites: &mut Sites, work: &Work) -> Result<Done, Abort> {
    let done = made(sites, "work", side.work(work))?;
    let commits = (work.steps.iter())
        .filter(|step| matches!(step, Step::Commit))
        .count();
    let asked = [work.reads(), commits, commits, commits];
    let answered = [
        done.reads.len(),
        done.statuses.len(),
        done.errors.len(),
        done.gpu_times.len(),
    ];
    if answered != asked {
        return Err(Abort {
            at: "work".to_owned(),
            failure: Failure::named(
                "UnansweredRead",
                format!(
                    "the run answered {answered:?} reads, statuses, errors and GPU times, not \
                     {asked:?}"
                ),
            ),
        });
    }
    Ok(done)
}

/// The second case's name.
pub const COMMAND_BUFFER_ERROR_WORK: &str = "command-buffer-error-work";

/// The values the second case's shared event is signalled to: by the failed command buffer after
/// its first fill's encoder and after its last encoder, then by the next command buffer.
const SIGNALS: [u64; 3] = [1, 2, 3];

/// The second case's program: the first case's failed command buffer with each fill writing a
/// buffer of its own, and a shared event signalled after the first fill's encoder and after the
/// last encoder, the buffers and the event's value read once it ended; then a command buffer that
/// fills the first buffer and signals the event once more, both read again.
fn work_program() -> Work {
    let mut work = Work::new();
    let memoryless = work.add(Resource::Texture {
        spec: target(Storage::Memoryless),
    });
    let private = work.add(Resource::Texture {
        spec: target(Storage::Private),
    });
    let first = work.buffer(vec![0; LENGTH as usize]);
    let second = work.buffer(vec![0; LENGTH as usize]);
    let event = work.add(Resource::SharedEvent);
    let fill = |buffer: usize, value: u8| Step::FillBuffer {
        buffer,
        offset: 0,
        length: LENGTH,
        value,
    };
    let read = |buffer: usize| Step::ReadBuffer {
        buffer,
        offset: 0,
        length: LENGTH as usize,
    };
    work.step(fill(first, BEFORE));
    work.step(Step::SignalEvent {
        event,
        value: SIGNALS[0],
    });
    work.step(Step::CopyTextureToTexture {
        from: memoryless,
        from_slice: 0,
        from_level: 0,
        from_origin: [0; 3],
        size: [SIDE, SIDE, 1],
        to: private,
        to_slice: 0,
        to_level: 0,
        to_origin: [0; 3],
    });
    work.step(Step::EndEncoder);
    work.step(fill(second, AFTER));
    work.step(Step::SignalEvent {
        event,
        value: SIGNALS[1],
    });
    work.step(Step::Commit);
    work.step(read(first));
    work.step(read(second));
    work.step(Step::ReadEvent { event });
    work.step(fill(first, NEXT));
    work.step(Step::SignalEvent {
        event,
        value: SIGNALS[2],
    });
    work.step(Step::Commit);
    work.step(read(first));
    work.step(Step::ReadEvent { event });
    work
}

/// The sites of what [`work_program`] answered: the statuses and errors in commit order, each
/// buffer and the event's value after the failed command buffer, the first buffer and the value
/// after the next, and the shape of each command buffer's GPU times.
fn work_sites_of(done: &Done) -> Vec<Node> {
    let read = |at: usize| done.reads.get(at).map_or(&[][..], Vec::as_slice);
    let value = |at: usize| {
        let held = <[u8; 8]>::try_from(read(at)).map_or(Value::Absent, |bytes| {
            Value::Uint(u64::from_le_bytes(bytes))
        });
        Observed::value(held)
    };
    let mut nodes = vec![
        Node::leaf(
            "statuses",
            Observed::value(Value::Lines(done.statuses.clone())),
        ),
        Node::leaf("errors", Observed::value(Value::Lines(done.errors.clone()))),
        bytes_site("after-the-failed/first".to_owned(), read(0)),
        bytes_site("after-the-failed/second".to_owned(), read(1)),
        Node::leaf("after-the-failed/event-value", value(2)),
        bytes_site("after-the-next/first".to_owned(), read(3)),
        Node::leaf("after-the-next/event-value", value(4)),
    ];
    nodes.extend(time_flags(done));
    nodes
}

/// The case.
pub struct CommandBufferErrorTimes;

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    vec![
        Box::new(CommandBufferErrorTimes),
        Box::new(CommandBufferErrorWork),
    ]
}

impl Case for CommandBufferErrorTimes {
    fn name(&self) -> &'static str {
        COMMAND_BUFFER_ERROR_TIMES
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        // The program is fixed by the constants above: each moving makes the recording's answer
        // another program's.
        let mut shape = Vec::new();
        for word in [SIDE, LENGTH] {
            shape.extend(word.to_le_bytes());
        }
        shape.extend([BEFORE, AFTER, NEXT]);
        shape.extend(PixelFormat::RGBA8Unorm.as_raw().to_le_bytes());
        shape.extend(b"fill;copy memoryless to private;fill;commit;read;fill;commit;read");
        Ok(vec![Input::bytes("program", &shape)])
    }

    fn answers_vary(&self) -> bool {
        true
    }

    fn record_runs(&self) -> u32 {
        // Each command buffer's pair is two reads of a clock: more runs do not remove a race, they
        // record one, as a recording holds the set of outcomes with their frequencies.
        5
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let done = whole(side, sites, &program())?;
        for node in sites_of(&done) {
            sites.push(node);
        }
        Ok(())
    }
}

/// The second case: what else of the failed command buffer's work a program observes.
pub struct CommandBufferErrorWork;

impl Case for CommandBufferErrorWork {
    fn name(&self) -> &'static str {
        COMMAND_BUFFER_ERROR_WORK
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        // As the first case's: the program is fixed by the constants it reads.
        let mut shape = Vec::new();
        for word in [SIDE, LENGTH] {
            shape.extend(word.to_le_bytes());
        }
        shape.extend([BEFORE, AFTER, NEXT]);
        for value in SIGNALS {
            shape.extend(value.to_le_bytes());
        }
        shape.extend(PixelFormat::RGBA8Unorm.as_raw().to_le_bytes());
        shape.extend(
            b"fill first;signal;copy memoryless to private;fill second;signal;commit;read first, \
              second, event;fill first;signal;commit;read first, event",
        );
        Ok(vec![Input::bytes("program", &shape)])
    }

    fn answers_vary(&self) -> bool {
        true
    }

    fn record_runs(&self) -> u32 {
        // As the first case's: a clock's two reads are recorded as a set of outcomes.
        5
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let done = whole(side, sites, &work_program())?;
        for node in work_sites_of(&done) {
            sites.push(node);
        }
        Ok(())
    }
}

/// What the runtime answers where the blit failed its command buffer, both fills run, then the
/// next completed, with `gpu_times`.
#[cfg(test)]
fn answered(gpu_times: Vec<[f64; 2]>) -> Done {
    let half = (LENGTH / 2) as usize;
    let mut failed = vec![BEFORE; half];
    failed.resize(LENGTH as usize, AFTER);
    Done {
        reads: vec![failed, vec![NEXT; LENGTH as usize]],
        statuses: vec!["Error".to_owned(), "Completed".to_owned()],
        errors: vec!["InvalidResource".to_owned(), "None".to_owned()],
        gpu_times,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// The value of the site `name` among `nodes`.
    fn flag(nodes: &[Node], name: &str) -> Value {
        let node = (nodes.iter())
            .find(|node| node.name == name)
            .unwrap_or_else(|| panic!("no site {name}"));
        node.observed.value.clone()
    }

    /// Each flag reads the times, and **fails on the times that break it**: a pair of zeros, the
    /// runtime's answer for an errored command buffer before this case, reads as not positive, and
    /// an end before its start as not ordered.
    #[test]
    fn each_time_flag_fails_on_the_times_that_break_it() {
        let held = sites_of(&answered(vec![[100.25, 100.5], [101.0, 101.25]]));
        for at in 0..2 {
            for getter in GETTERS {
                let name = format!("gpu-times/{at}/positive/{getter}");
                assert_eq!(flag(&held, &name), Value::Bool(true), "{name}");
            }
            let name = format!("gpu-times/{at}/interval-is-ordered");
            assert_eq!(flag(&held, &name), Value::Bool(true), "{name}");
        }
        let zeros = sites_of(&answered(vec![[0.0, 0.0], [101.0, 101.25]]));
        for getter in GETTERS {
            let name = format!("gpu-times/0/positive/{getter}");
            assert_eq!(flag(&zeros, &name), Value::Bool(false), "{name}");
        }
        let backwards = sites_of(&answered(vec![[100.5, 100.25], [101.0, 101.25]]));
        let name = "gpu-times/0/interval-is-ordered";
        assert_eq!(flag(&backwards, name), Value::Bool(false), "{name}");
    }

    /// Every answer reaches a site of its own, under a name no sibling shares: two statuses' and
    /// two errors' lines, a buffer read after each command buffer, and four flags of each one's
    /// times.
    #[test]
    fn every_answer_reaches_a_site_of_its_own() {
        let nodes = sites_of(&answered(vec![[100.25, 100.5], [101.0, 101.25]]));
        let names: BTreeSet<String> = nodes.iter().map(|node| node.name.to_string()).collect();
        assert_eq!(names.len(), nodes.len(), "{names:?}");
        assert_eq!(nodes.len(), 2 + 2 + 2 * 4);
    }

    /// Each program commits twice, its one blit names the memoryless texture as its source (each
    /// case is about that blit's error), and it reads what its sites say: the first case a buffer
    /// after each commit, the second two buffers and the event after the failed command buffer and
    /// one buffer and the event after the next, which the failed one signals twice before it.
    #[test]
    fn each_program_fails_its_first_command_buffer_by_a_memoryless_blit() {
        for (work, reads) in [(program(), 2), (work_program(), 5)] {
            let commits = (work.steps.iter())
                .filter(|step| matches!(step, Step::Commit))
                .count();
            assert_eq!((commits, work.reads()), (2, reads));
            let sources: Vec<&Resource> = (work.steps.iter())
                .filter_map(|step| match step {
                    Step::CopyTextureToTexture { from, .. } => work.resources.get(*from),
                    _ => None,
                })
                .collect();
            assert_eq!(
                sources,
                [&Resource::Texture {
                    spec: target(Storage::Memoryless)
                }]
            );
        }
        let work = work_program();
        let signals: Vec<u64> = (work.steps.iter())
            .filter_map(|step| match step {
                Step::SignalEvent { value, .. } => Some(*value),
                _ => None,
            })
            .collect();
        assert_eq!(signals, SIGNALS);
        let first_commit = (work.steps.iter())
            .position(|step| matches!(step, Step::Commit))
            .expect("a commit");
        let failed_signals = (work.steps[..first_commit].iter())
            .filter(|step| matches!(step, Step::SignalEvent { .. }))
            .count();
        assert_eq!(failed_signals, 2);
        let cases = all();
        let names: Vec<&str> = cases.iter().map(|case| case.name()).collect();
        assert_eq!(
            names,
            [COMMAND_BUFFER_ERROR_TIMES, COMMAND_BUFFER_ERROR_WORK]
        );
        for case in &cases {
            assert!(case.allowances().is_empty(), "{}", case.name());
            assert!(case.record_runs() > 1, "{}", case.name());
        }
    }

    /// The span flag reads the times: one time reads as a zero span, two as none.
    /// Its sites each have a name of their own: two lines, three buffers, two event values and
    /// four flags of each command buffer's times.
    #[test]
    fn the_span_flag_reads_the_times_and_every_work_site_is_its_own() {
        let mut done = answered(vec![[100.5, 100.5], [101.0, 101.25]]);
        done.reads = vec![
            vec![0; LENGTH as usize],
            vec![0; LENGTH as usize],
            SIGNALS[0].to_le_bytes().to_vec(),
            vec![NEXT; LENGTH as usize],
            SIGNALS[2].to_le_bytes().to_vec(),
        ];
        let nodes = work_sites_of(&done);
        let names: BTreeSet<String> = nodes.iter().map(|node| node.name.to_string()).collect();
        assert_eq!(names.len(), nodes.len(), "{names:?}");
        assert_eq!(nodes.len(), 2 + 3 + 2 + 2 * 4);
        assert_eq!(flag(&nodes, "gpu-times/0/span-is-zero"), Value::Bool(true));
        assert_eq!(flag(&nodes, "gpu-times/1/span-is-zero"), Value::Bool(false));
        assert_eq!(
            flag(&nodes, "after-the-failed/event-value"),
            Value::Uint(SIGNALS[0])
        );
        assert_eq!(
            flag(&nodes, "after-the-next/event-value"),
            Value::Uint(SIGNALS[2])
        );
    }
}

#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
mod on_device {
    use super::program;
    use crate::case::Side;
    use crate::device::Venues;
    use crate::rt_side::{RtDevice, RtSide};

    const VENUE: Venues = if cfg!(m2v_gpu) {
        Venues::Gpu
    } else {
        Venues::Cpu
    };

    /// The runtime's leg of the case on this cfg's device, with no recording, at the sites it
    /// answers as Metal does: the command buffer the memoryless blit failed ends `InvalidResource`
    /// with GPU times that are positive and ordered, and the queue's next completes with its own.
    /// Its bytes are not held here: which of the failed command buffer's fills land is undefined in
    /// Metal's documents, an accepted difference the ledger holds (`known-gaps-rt.tsv`).
    #[test]
    fn the_runtime_s_leg_reports_the_failed_command_buffer_s_run() {
        let device = RtDevice::open(VENUE).expect("a device of this cfg's kind");
        let mut side = RtSide::new(&device);
        let done = side.work(&program()).expect("the program ran");
        println!("{}: {done:?}", side.venue().device);
        assert_eq!(done.statuses, ["Error", "Completed"]);
        assert_eq!(done.errors, ["InvalidResource", "None"]);
        assert_eq!(done.gpu_times.len(), 2);
        for (at, times) in done.gpu_times.iter().enumerate() {
            assert!(0.0 < times[0] && times[0] <= times[1], "{at}: {times:?}");
        }
    }
}
