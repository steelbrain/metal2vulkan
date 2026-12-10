//! The user-space instructions the calling thread retires, read from the kernel's performance
//! counters: what the matrix's `instructions` records (CPU instructions per draw and per dispatch,
//! docs/VALIDATION.md, "The matrix") are measured with.
//!
//! [`InstructionCounter`] counts one thread, in user space alone. That is the form an unprivileged
//! process may open at `perf_event_paranoid` 2 (the lab's Linux nodes all run at 2): a counter
//! that also counts the kernel is refused there.
//!
//! A hybrid x86 CPU has one performance-monitoring unit per core type (`cpu_core`, `cpu_atom`, and
//! on some parts `cpu_lowpower`), and the generic hardware event counts on one of them only: a
//! thread that ran on another core type loses the instructions it retired there (an i9-13900H read
//! 16.0 million of a 25.6-million-instruction loop moved over its CPUs; a Core Ultra 9 275HX read
//! 0 of one that stayed on its efficiency cores). So where the kernel lists such units, the
//! counter opens the event on each and sums them.
//!
//! [`ProcessInstructions`] counts the whole process in user space: the thread that opens it and
//! every thread started after, through one inherited counter per core type. That is what the
//! harness records per timed run, so work a runtime moves onto its own threads still counts.
//! [`ThreadInstructions`] counts named threads alone, by their OS ids: the harness's own thread and
//! the threads a runtime says it started, apart from the threads a driver starts for itself.
//!
//! [`ProcessEvent`] counts the whole process in user space as [`ProcessInstructions`] does, for a
//! raw event named the way `perf` names it, on one unit or on each core type's of a hybrid CPU,
//! summed: what the runtime's lock budget counts locked instructions with.
//!
//! A count the kernel may have cut short is refused, never returned. The kernel multiplexes an
//! event off its unit's counter when more events want counters than the unit has, and the event
//! then counts nothing while it waits. So every read carries the event's times, `time_enabled`
//! and `time_running`, on its thread's context clock, which runs only while the thread runs: an
//! enabled event's `time_enabled` grows meanwhile, its `time_running` only while it is on a
//! counter (kernel/events/core.c, `__perf_update_times`). On a hybrid CPU the kernel does not
//! schedule a unit's events at all while the thread runs on a CPU of another core type
//! (`visit_groups_merge` returns at once where the unit's `filter` rejects the CPU), so there the
//! event is enabled and not running, as when multiplexed; and the clock stands still while a
//! thread's events are scheduled in and out, so the units' running times split the thread's time
//! with none lost between them. One thread's units are enabled (or opened) in one order and
//! disabled (or read) in the reverse order, so each one's window lies inside the windows of those
//! before it: while the thread runs in the innermost window, exactly one unit is on a counter
//! unless the kernel multiplexed it. A count whose units' running times, summed, fall short of the
//! innermost window's enabled time is refused, as "counter multiplexed: enabled X ns, running Y
//! ns" (a thread that runs on a CPU no listed unit counts on is refused so too, its instructions
//! there uncounted). The windows' edges, the counters' own switching, lie outside the innermost
//! window, so a loss within them alone is not seen.
//!
//! [`InstructionCounter`] and [`ThreadInstructions`] pin their events. The kernel schedules a
//! thread's pinned events before every flexible one, the thread's own and those that count a whole
//! CPU (`perf_event_sched_in`: a CPU's pinned events, then the thread's, then a CPU's flexible
//! ones, then the thread's), and never multiplexes them; where it cannot place one on a CPU of its
//! unit, it puts it in an error state, where it counts nothing and a read gives end-of-file
//! (perf_event_open(2), `pinned`). That read is refused as "counter could not be scheduled". While
//! its thread runs on another core type, a unit's pinned event waits, not in error: the filter
//! above returns before `merge_sched_in`'s pinned check.
//!
//! An event in error gains no time, and when its thread ends, the kernel puts it in the exit state
//! in the error state's place (`__event_disable` keeps the lower of the two): a read then gives the
//! count and the times as they stood at the error, short, but consistent. A thread
//! [`ThreadInstructions`] counts may end (the runtime's cache directory's removal thread ends while
//! its device lives), so it opens each thread's task clock after the thread's events and reads it
//! before them: a software event, which always goes on (`group_can_go_on`), so it is enabled and
//! running for all the time its thread runs, on the same context clock, and its window is the
//! innermost. An event in error runs no more while its thread runs and the clock does, so a count
//! whose events' running times, summed, fall short of the clock's enabled time is refused, as
//! "counter could not be scheduled" too, whether its thread ended or not. Here too the windows'
//! edges, the opens and the reads between them, lie outside the clock's window.
//!
//! A read of another thread's event can come back stale. Where the event is on a counter, the
//! kernel reads it on its thread's CPU; where it finds the event's CPU already cleared, it returns
//! at once, without the context's lock (`perf_event_read`). `event_sched_out` clears that CPU
//! after the unit's `del` has brought the count up to date but before it adds the slice that
//! ends to the event's running time, so a read between the two gives the slice's count without
//! its time, and the thread's events seem to fall short of its clock. So a read that falls short
//! is followed by exactly one more, whole: the clock and every event read again, the second read
//! alone counted or refused. A real loss repeats in it, an event in error reading end-of-file
//! and an ended thread's times standing still; a loss that cleared between the two reads is not
//! seen. Each second read prints one line on standard error, "counter reread: ...", which the
//! matrix's rounds count.
//!
//! The process counters do not pin, because an inherited event in error is not seen at all: the
//! read of the event the program opened checks that event's state alone (`__perf_read`), and
//! `inherit_event` starts a new thread's event off where the parent's is in error
//! ([`ProcessInstructions`], [`ProcessEvent`]). Unpinned, an event kept off its counter goes on
//! gaining enabled time and no running time, and the times refuse the count.
//!
//! Only Linux offers the counters (read here on its little-endian targets): elsewhere
//! [`InstructionCounter::new`], [`ProcessInstructions::new`], [`ThreadInstructions::new`] and
//! [`ProcessEvent::new`] answer [`io::ErrorKind::Unsupported`], and nothing records an
//! `instructions` line there.

use std::io;
use std::marker::PhantomData;

/// The word that opens the line a test prints where it measured nothing:
/// `INSTRUCTIONS-NOT-MEASURED <name>: <why>`, at the line's start, `<why>` what kept it from
/// measuring: the refusal the counter's `new` answered, after the host's refusal of counters where
/// the test asked the host first. The matrix's legs count these lines.
pub const NOT_MEASURED: &str = "INSTRUCTIONS-NOT-MEASURED";

/// User-space instructions retired by the thread that made it, summed over every core type.
///
/// It counts the thread that called [`InstructionCounter::new`], so it is neither `Send` nor
/// `Sync`. Each [`InstructionCounter::measure`] counts its own work alone. Its events are pinned
/// (the module's documentation).
pub struct InstructionCounter {
    #[cfg(all(target_os = "linux", target_endian = "little"))]
    events: Vec<std::fs::File>,
    #[cfg(not(all(target_os = "linux", target_endian = "little")))]
    never: std::convert::Infallible,
    _thread: PhantomData<*const ()>,
}

impl InstructionCounter {
    /// Opens the counters for the calling thread. An error is the kernel's refusal (for one,
    /// `perf_event_paranoid` above 2, or no hardware counters in a virtual machine), or
    /// [`io::ErrorKind::Unsupported`] off Linux.
    pub fn new() -> io::Result<Self> {
        #[cfg(all(target_os = "linux", target_endian = "little"))]
        {
            let events = linux::core_events()?
                .into_iter()
                .map(linux::open)
                .collect::<io::Result<Vec<_>>>()?;
            Ok(Self {
                events,
                _thread: PhantomData,
            })
        }
        #[cfg(not(all(target_os = "linux", target_endian = "little")))]
        {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "user-space instruction counters are read through Linux's perf_event_open alone",
            ))
        }
    }

    /// Runs `work` on this thread and returns its result with the user-space instructions the
    /// thread retired meanwhile. The count includes a few instructions of the counters' own
    /// switching, the same in every call. An error is the kernel's, or the count's refusal where
    /// an event was not on its unit's counter for all the time the thread ran on that unit's
    /// CPUs (the module's documentation): that count would be short.
    pub fn measure<R>(&mut self, work: impl FnOnce() -> R) -> io::Result<(R, u64)> {
        #[cfg(all(target_os = "linux", target_endian = "little"))]
        {
            let before = (self.events.iter())
                .map(linux::read_disabled)
                .collect::<io::Result<Vec<_>>>()?;
            for event in &self.events {
                linux::control(event, linux::IOC_ENABLE)?;
            }
            let result = work();
            for event in self.events.iter().rev() {
                linux::control(event, linux::IOC_DISABLE)?;
            }
            let mut units = Vec::with_capacity(self.events.len());
            for (event, before) in self.events.iter().zip(before) {
                units.push(linux::read(event)?.since(before));
            }
            Ok((result, covered(&units)?))
        }
        #[cfg(not(all(target_os = "linux", target_endian = "little")))]
        {
            let _ = work;
            match self.never {}
        }
    }
}

/// User-space instructions retired by the whole process since [`ProcessInstructions::new`]: the
/// thread that opened it and every thread started after it, summed over every core type.
///
/// A thread started before the open does not count, so a program opens it before it starts its
/// threads (a device's, its driver's). Two [`ProcessInstructions::read`]s bracket a span of work
/// in the whole process, whichever thread did it.
pub struct ProcessInstructions {
    #[cfg(all(target_os = "linux", target_endian = "little"))]
    events: Vec<std::fs::File>,
    #[cfg(not(all(target_os = "linux", target_endian = "little")))]
    never: std::convert::Infallible,
}

impl ProcessInstructions {
    /// Opens the counters, counting from now. An error is the kernel's refusal (for one,
    /// `perf_event_paranoid` above 2, or no hardware counters in a virtual machine), or
    /// [`io::ErrorKind::Unsupported`] off Linux.
    pub fn new() -> io::Result<Self> {
        #[cfg(all(target_os = "linux", target_endian = "little"))]
        {
            let events = linux::core_events()?
                .into_iter()
                .map(linux::open_inherited)
                .collect::<io::Result<Vec<_>>>()?;
            Ok(Self { events })
        }
        #[cfg(not(all(target_os = "linux", target_endian = "little")))]
        {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "user-space instruction counters are read through Linux's perf_event_open alone",
            ))
        }
    }

    /// The user-space instructions the process retired since the open: its threads still running
    /// and those that ended. An error is the kernel's, or the count's refusal where, at any time
    /// since the open, an event was not on its unit's counter while its thread ran on that unit's
    /// CPUs (the module's documentation): that count would be short.
    pub fn read(&self) -> io::Result<u64> {
        #[cfg(all(target_os = "linux", target_endian = "little"))]
        {
            let units = (self.events.iter().rev())
                .map(linux::read)
                .collect::<io::Result<Vec<_>>>()?;
            covered(&units)
        }
        #[cfg(not(all(target_os = "linux", target_endian = "little")))]
        {
            match self.never {}
        }
    }
}

/// User-space instructions retired by the threads of this process whose OS ids were given to
/// [`ThreadInstructions::new`], each alone (not the threads it starts), summed over every core
/// type, since the open.
///
/// Its events are pinned, each thread's beside its task clock (the module's documentation). Its
/// [`Display`](std::fmt::Display) names how many threads it counts and on how many units each.
pub struct ThreadInstructions {
    /// Each thread's events, in the order they were opened.
    #[cfg(all(target_os = "linux", target_endian = "little"))]
    threads: Vec<linux::Thread>,
    /// The units each thread's events count on, one per core type.
    #[cfg(all(target_os = "linux", target_endian = "little"))]
    units: usize,
    #[cfg(not(all(target_os = "linux", target_endian = "little")))]
    never: std::convert::Infallible,
}

impl ThreadInstructions {
    /// Opens the counters on threads `ids` (Linux thread ids, as [`this_thread`] gives), counting
    /// from now. A thread that already ended, or ended before its counters were all open, is
    /// skipped: it retires nothing more. An error is the kernel's refusal, or
    /// [`io::ErrorKind::Unsupported`] off Linux.
    pub fn new(ids: &[u64]) -> io::Result<Self> {
        #[cfg(all(target_os = "linux", target_endian = "little"))]
        {
            let configs = linux::core_events()?;
            let mut threads = Vec::with_capacity(ids.len());
            for &id in ids {
                let thread = libc::pid_t::try_from(id).map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, format!("thread id {id}"))
                })?;
                match linux::Thread::open(thread, &configs) {
                    Ok(events) => threads.push(events),
                    Err(error) if error.raw_os_error() == Some(libc::ESRCH) => {}
                    Err(error) => return Err(error),
                }
            }
            Ok(Self {
                threads,
                units: configs.len(),
            })
        }
        #[cfg(not(all(target_os = "linux", target_endian = "little")))]
        {
            let _ = ids;
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "user-space instruction counters are read through Linux's perf_event_open alone",
            ))
        }
    }

    /// The user-space instructions the threads retired since the open. An error is the kernel's,
    /// or the count's refusal where, at any time since the open, a thread's event was not on its
    /// unit's counter while the thread ran on that unit's CPUs (the module's documentation): that
    /// count would be short.
    pub fn read(&self) -> io::Result<u64> {
        #[cfg(all(target_os = "linux", target_endian = "little"))]
        {
            let mut retired = 0;
            for thread in &self.threads {
                retired += thread.read()?;
            }
            Ok(retired)
        }
        #[cfg(not(all(target_os = "linux", target_endian = "little")))]
        {
            match self.never {}
        }
    }
}

/// "pinned instructions events of N threads, on U units each, each thread's beside its task
/// clock".
impl std::fmt::Display for ThreadInstructions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        #[cfg(all(target_os = "linux", target_endian = "little"))]
        {
            write!(
                f,
                "pinned instructions events of {} threads, on {} units each, each thread's \
                 beside its task clock",
                self.threads.len(),
                self.units
            )
        }
        #[cfg(not(all(target_os = "linux", target_endian = "little")))]
        {
            let _ = f;
            match self.never {}
        }
    }
}

/// A raw event the whole process retires in user space, on one performance-monitoring unit or on
/// several, summed: the thread that opens it and every thread started after it, as
/// [`ProcessInstructions`] counts instructions.
///
/// [`ProcessEvent::new`] takes the event as `perf` names a raw one: `<unit>/r<hex>`, the raw
/// `config` `<hex>` on the unit the kernel lists as `<unit>` (`cpu_core/r21d0`: an Intel
/// performance core's `MEM_INST_RETIRED.LOCK_LOADS`, one per locked instruction), or `r<hex>` on
/// the unit `cpu` (`r1e25`: a Zen 4 core's locked instructions, event 0x25 with unit mask 0x1e). A
/// trailing `/`, `/u` or `:u` changes nothing: the count is user space's alone. Several such
/// names joined by commas, each on a unit of its own, count each on its unit, and their counts and
/// their running times are summed as [`InstructionCounter`] sums its core types':
/// `cpu_core/r21d0,cpu_atom/r21d0` counts an Intel hybrid CPU's locked loads on both its core
/// types, its efficient cores' `MEM_UOPS_RETIRED.LOCK_LOADS` being event 0xd0 with unit mask 0x21
/// as well (`perf list --details` of perf 7.3 on the Core Ultra 9 275HX and the i9-13900H). The
/// unit of one core type of a hybrid CPU counts on that type's CPUs alone
/// ([`ProcessEvent::cpus`]), so a program that names one alone pins itself to them
/// ([`pin_this_thread`]) before it opens the counter and starts its threads.
pub struct ProcessEvent {
    /// One event per unit, in the order the name gives them.
    #[cfg(all(target_os = "linux", target_endian = "little"))]
    events: Vec<std::fs::File>,
    #[cfg(not(all(target_os = "linux", target_endian = "little")))]
    never: std::convert::Infallible,
    cpus: Vec<usize>,
}

impl ProcessEvent {
    /// Opens the event `name`, counting from now. An error is a name of another form, or one that
    /// names a unit twice ([`io::ErrorKind::InvalidInput`]), a unit the kernel does not list, the
    /// kernel's refusal, or [`io::ErrorKind::Unsupported`] off Linux.
    pub fn new(name: &str) -> io::Result<Self> {
        let units = raw_events(name)?;
        #[cfg(all(target_os = "linux", target_endian = "little"))]
        {
            let mut events = Vec::with_capacity(units.len());
            let (mut cpus, mut every_cpu) = (Vec::new(), false);
            for (unit, config) in units {
                let (kind, unit_cpus) = linux::unit(unit)?;
                events.push(linux::open_raw_inherited(kind, config)?);
                // A unit the kernel lists no CPUs for counts on every CPU.
                every_cpu |= unit_cpus.is_empty();
                cpus.extend(unit_cpus);
            }
            if every_cpu {
                cpus.clear();
            }
            cpus.sort_unstable();
            cpus.dedup();
            Ok(Self { events, cpus })
        }
        #[cfg(not(all(target_os = "linux", target_endian = "little")))]
        {
            let _ = units;
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "user-space event counters are read through Linux's perf_event_open alone",
            ))
        }
    }

    /// The events the process retired since the open, summed over its units: its threads still
    /// running and those that ended. An error is the kernel's, or the count's refusal where, at
    /// any time since the open, no unit's event was on its counter while one of the process's
    /// threads ran (multiplexed, or on a CPU no unit named counts on; the module's documentation):
    /// that count would be short.
    pub fn read(&self) -> io::Result<u64> {
        #[cfg(all(target_os = "linux", target_endian = "little"))]
        {
            let units = (self.events.iter().rev())
                .map(linux::read)
                .collect::<io::Result<Vec<_>>>()?;
            covered(&units)
        }
        #[cfg(not(all(target_os = "linux", target_endian = "little")))]
        {
            match self.never {}
        }
    }

    /// The CPUs the units count on, where the kernel lists them (a hybrid CPU's core types), in
    /// order; empty where one counts on every CPU.
    pub fn cpus(&self) -> &[usize] {
        &self.cpus
    }
}

/// One event's read: its count, and the nanoseconds of its thread's context clock it was enabled
/// and running (on its unit's counter), summed over the threads it counts.
#[cfg(any(test, all(target_os = "linux", target_endian = "little")))]
#[derive(Clone, Copy, Debug)]
struct Reading {
    count: u64,
    enabled: u64,
    running: u64,
}

#[cfg(any(test, all(target_os = "linux", target_endian = "little")))]
impl Reading {
    /// What the event counted from `before`, an earlier read of it, to this one.
    #[cfg(all(target_os = "linux", target_endian = "little"))]
    fn since(self, before: Reading) -> Reading {
        Reading {
            count: self.count.saturating_sub(before.count),
            enabled: self.enabled.saturating_sub(before.enabled),
            running: self.running.saturating_sub(before.running),
        }
    }
}

/// The count of one thread's (or one set of threads') events, one per core type's unit, whose
/// windows nest (the module's documentation): their counts summed, or a refusal where their
/// running times, summed, fall short of the innermost window's enabled time, the least of theirs.
#[cfg(any(test, all(target_os = "linux", target_endian = "little")))]
fn covered(units: &[Reading]) -> io::Result<u64> {
    let enabled = units.iter().map(|unit| unit.enabled).min().unwrap_or(0);
    let running: u64 = units.iter().map(|unit| unit.running).sum();
    if running < enabled {
        return Err(io::Error::other(format!(
            "counter multiplexed: enabled {enabled} ns, running {running} ns{}: the kernel \
             kept an event off its counter for part of the time its thread ran, so the count \
             would be short",
            summed(units)
        )));
    }
    Ok(units.iter().map(|unit| unit.count).sum())
}

/// The count of one thread's pinned events, one per core type's unit, opened before the thread's
/// task clock and read after it, so that each one's window holds the clock's (the module's
/// documentation): their counts summed, or a refusal where their running times, summed, fall
/// short of the clock's enabled time, all the time the thread ran in its window.
#[cfg(any(test, all(target_os = "linux", target_endian = "little")))]
fn clocked(units: &[Reading], clock: Reading) -> io::Result<u64> {
    let running: u64 = units.iter().map(|unit| unit.running).sum();
    if running < clock.enabled {
        return Err(io::Error::other(format!(
            "counter could not be scheduled: its thread ran {} ns by its clock, its events ran \
             {running} ns{}: the kernel kept a pinned event off its counter for the rest (in the \
             error state, which the thread's end hides from a read), so the count would be short",
            clock.enabled,
            summed(units)
        )));
    }
    Ok(units.iter().map(|unit| unit.count).sum())
}

/// The count of one thread from `read`, a whole read of its task clock and then its events, as
/// [`clocked`] takes them. Where that read's running times fall short of its clock, which a stale
/// read of an event leaves (the module's documentation), the thread is read once more, whole, and
/// that second read alone counts, or is refused as [`clocked`] refuses it. Each second read prints
/// one line on standard error, "counter reread: ...", with the first read's times.
#[cfg(any(test, all(target_os = "linux", target_endian = "little")))]
fn thread_count(mut read: impl FnMut() -> io::Result<(Reading, Vec<Reading>)>) -> io::Result<u64> {
    let (clock, units) = read()?;
    if let Ok(count) = clocked(&units, clock) {
        return Ok(count);
    }
    let running: u64 = units.iter().map(|unit| unit.running).sum();
    eprintln!(
        "counter reread: its thread ran {} ns by its clock, its events ran {running} ns{}: the \
         thread is read once more, whole, and that read alone counts",
        clock.enabled,
        summed(&units)
    );
    let (clock, units) = read()?;
    clocked(&units, clock)
}

/// How a refusal names the units whose running times it summed: nothing for one.
#[cfg(any(test, all(target_os = "linux", target_endian = "little")))]
fn summed(units: &[Reading]) -> String {
    match units.len() {
        1 => String::new(),
        n => format!(", summed over {n} core types' units"),
    }
}

/// The unit and raw `config` of each event of `name`, raw events joined by commas, each on a unit
/// no other names ([`raw_event`]).
fn raw_events(name: &str) -> io::Result<Vec<(&str, u64)>> {
    let mut units: Vec<(&str, u64)> = Vec::new();
    for part in name.split(',') {
        let (unit, config) = raw_event(part)?;
        if units.iter().any(|&(named, _)| named == unit) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{name:?} names the unit {unit} twice"),
            ));
        }
        units.push((unit, config));
    }
    Ok(units)
}

/// The unit and raw `config` of an event named `<unit>/r<hex>` or `r<hex>` (on the unit `cpu`),
/// with an optional trailing `/`, `/u` or `:u`.
fn raw_event(name: &str) -> io::Result<(&str, u64)> {
    let invalid = || {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{name:?} is not a raw event (`<unit>/r<hex>` or `r<hex>`)"),
        )
    };
    let bare = ["/u", ":u", "/"]
        .iter()
        .find_map(|suffix| name.strip_suffix(suffix))
        .unwrap_or(name);
    let (unit, event) = match bare.split_once('/') {
        Some((unit, event)) if !unit.is_empty() => (unit, event),
        Some(_) => return Err(invalid()),
        None => ("cpu", bare),
    };
    let hex = event.strip_prefix('r').ok_or_else(invalid)?;
    let config = u64::from_str_radix(hex, 16).map_err(|_| invalid())?;
    Ok((unit, config))
}

/// The CPUs of a kernel CPU list (`0-11,16`), as Linux lists a unit's CPUs: read only where the
/// counters are Linux's.
#[cfg(all(target_os = "linux", target_endian = "little"))]
fn cpu_list(text: &str) -> io::Result<Vec<usize>> {
    let invalid = || {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{text:?} is not a CPU list"),
        )
    };
    let mut cpus = Vec::new();
    for part in text.trim().split(',').filter(|part| !part.is_empty()) {
        let (first, last) = part.split_once('-').unwrap_or((part, part));
        let first: usize = first.parse().map_err(|_| invalid())?;
        let last: usize = last.parse().map_err(|_| invalid())?;
        if last < first {
            return Err(invalid());
        }
        cpus.extend(first..=last);
    }
    Ok(cpus)
}

/// Pins the calling thread to `cpus`, and so every thread it starts after. An error is the
/// kernel's refusal, or [`io::ErrorKind::Unsupported`] off Linux.
pub fn pin_this_thread(cpus: &[usize]) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: a zeroed `cpu_set_t` is an empty set.
        let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        for &cpu in cpus {
            if cpu >= libc::CPU_SETSIZE as usize {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("CPU {cpu} is past the set's size"),
                ));
            }
            // SAFETY: `cpu` is below `CPU_SETSIZE`.
            unsafe { libc::CPU_SET(cpu, &mut set) };
        }
        // SAFETY: `set` is a valid `cpu_set_t` of the size passed.
        if unsafe { libc::sched_setaffinity(0, std::mem::size_of_val(&set), &set) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = cpus;
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "threads are pinned through Linux's sched_setaffinity alone",
        ))
    }
}

/// The calling thread's Linux thread id (`gettid`), which [`ThreadInstructions::new`] takes; `None`
/// off Linux.
pub fn this_thread() -> Option<u64> {
    #[cfg(all(target_os = "linux", target_endian = "little"))]
    {
        // SAFETY: `gettid` takes no argument and cannot fail.
        u64::try_from(unsafe { libc::syscall(libc::SYS_gettid) }).ok()
    }
    #[cfg(not(all(target_os = "linux", target_endian = "little")))]
    {
        None
    }
}

#[cfg(all(target_os = "linux", target_endian = "little"))]
mod linux {
    use super::Reading;
    use std::fs::{self, File};
    use std::io::{self, Read};
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

    /// `PERF_TYPE_HARDWARE` and its `PERF_COUNT_HW_INSTRUCTIONS`.
    pub(super) const TYPE_HARDWARE: u32 = 0;
    const HW_INSTRUCTIONS: u64 = 1;
    /// `PERF_TYPE_SOFTWARE` and its `PERF_COUNT_SW_TASK_CLOCK`.
    pub(super) const TYPE_SOFTWARE: u32 = 1;
    pub(super) const SW_TASK_CLOCK: u64 = 1;
    /// `perf_event_attr`'s bit fields `disabled`, `inherit`, `pinned`, `exclude_kernel` and
    /// `exclude_hv`, in a little-endian target's bit order.
    const DISABLED: u64 = 1 << 0;
    const INHERIT: u64 = 1 << 1;
    pub(super) const PINNED: u64 = 1 << 2;
    pub(super) const EXCLUDE_KERNEL: u64 = 1 << 5;
    pub(super) const EXCLUDE_HV: u64 = 1 << 6;
    /// `PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING`: a read gives the count,
    /// then the event's enabled time and its running time, three `u64`s.
    const READ_TIMES: u64 = (1 << 0) | (1 << 1);
    const READ_SIZE: usize = 24;
    /// `PERF_FLAG_FD_CLOEXEC`: the descriptor does not pass to a child the test starts.
    const FLAG_FD_CLOEXEC: libc::c_ulong = 1 << 3;
    /// `PERF_EVENT_IOC_ENABLE` and `_DISABLE` (`_IO('$', n)`).
    pub(super) const IOC_ENABLE: libc::c_ulong = 0x2400;
    pub(super) const IOC_DISABLE: libc::c_ulong = 0x2401;
    /// Where the kernel lists its performance-monitoring units, each with its `type` number.
    const UNITS: &str = "/sys/bus/event_source/devices";

    /// `struct perf_event_attr` as the kernel first defined it (`PERF_ATTR_SIZE_VER0`), which
    /// every later kernel still takes: its `type`, `size`, `config`, `read_format` and bit-field
    /// word, at their byte offsets, everything else zero.
    const ATTR_SIZE: usize = 64;
    const ATTR_TYPE: usize = 0;
    const ATTR_SIZE_FIELD: usize = 4;
    const ATTR_CONFIG: usize = 8;
    const ATTR_READ_FORMAT: usize = 32;
    const ATTR_FLAGS: usize = 40;

    /// The instructions event's `config` for each core type: on a hybrid x86 CPU (units named
    /// `cpu_*`), the event on that unit (its `type` in bits 32 to 63); otherwise the generic one.
    pub(super) fn core_events() -> io::Result<Vec<u64>> {
        let mut events = Vec::new();
        if let Ok(units) = fs::read_dir(UNITS) {
            for unit in units {
                let unit = unit?;
                if !unit.file_name().to_string_lossy().starts_with("cpu_") {
                    continue;
                }
                let kind = fs::read_to_string(unit.path().join("type"))?;
                let kind: u64 = kind.trim().parse().map_err(|error| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("{}/type: {error}", unit.path().display()),
                    )
                })?;
                events.push((kind << 32) | HW_INSTRUCTIONS);
            }
        }
        if events.is_empty() {
            events.push(HW_INSTRUCTIONS);
        }
        Ok(events)
    }

    /// The `type` number and the CPUs (empty: every CPU) of the unit the kernel lists as `unit`.
    pub(super) fn unit(unit: &str) -> io::Result<(u32, Vec<usize>)> {
        let dir = std::path::Path::new(UNITS).join(unit);
        let kind = fs::read_to_string(dir.join("type"))
            .map_err(|error| io::Error::new(error.kind(), format!("{}: {error}", dir.display())))?;
        let kind = kind.trim().parse().map_err(|error| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{}/type: {error}", dir.display()),
            )
        })?;
        let cpus = match fs::read_to_string(dir.join("cpus")) {
            Ok(list) => super::cpu_list(&list)?,
            Err(error) if error.kind() == io::ErrorKind::NotFound => Vec::new(),
            Err(error) => return Err(error),
        };
        Ok((kind, cpus))
    }

    /// The raw user-space event `config` of the unit of `type` `kind`, of the calling thread and
    /// every thread it starts after, counting from now.
    pub(super) fn open_raw_inherited(kind: u32, config: u64) -> io::Result<File> {
        open_on(0, kind, config, INHERIT | EXCLUDE_KERNEL | EXCLUDE_HV)
    }

    /// The calling thread's user-space instructions event of `config`, pinned, disabled until
    /// enabled.
    pub(super) fn open(config: u64) -> io::Result<File> {
        open_with(config, DISABLED | PINNED | EXCLUDE_KERNEL | EXCLUDE_HV)
    }

    /// The user-space instructions event of `config` of the calling thread and every thread it
    /// starts after, counting from now.
    pub(super) fn open_inherited(config: u64) -> io::Result<File> {
        open_with(config, INHERIT | EXCLUDE_KERNEL | EXCLUDE_HV)
    }

    /// One thread's own user-space instructions events, one per core type's unit, pinned, and its
    /// task clock, opened after them, all counting from their open.
    pub(super) struct Thread {
        units: Vec<File>,
        clock: File,
    }

    impl Thread {
        /// Opens the events of `configs` (as [`core_events`] gives them) on thread `thread`, then
        /// its task clock. An error is the kernel's: `ESRCH` where the thread ended first.
        pub(super) fn open(thread: libc::pid_t, configs: &[u64]) -> io::Result<Self> {
            let units = (configs.iter())
                .map(|&config| {
                    let flags = PINNED | EXCLUDE_KERNEL | EXCLUDE_HV;
                    open_on(thread, TYPE_HARDWARE, config, flags)
                })
                .collect::<io::Result<Vec<_>>>()?;
            // A software event goes on whatever holds the counters, so its enabled time is all
            // the time the thread ran. User space alone, as an unprivileged process may open it;
            // the clock's times do not follow the exclusion.
            let clock = open_on(
                thread,
                TYPE_SOFTWARE,
                SW_TASK_CLOCK,
                EXCLUDE_KERNEL | EXCLUDE_HV,
            )?;
            Ok(Self { units, clock })
        }

        /// The user-space instructions the thread retired since the open: the clock read first,
        /// then the events in the reverse order of their open, so that each one's window holds
        /// the clock's; where their running times fall short of the clock's enabled time, all of
        /// that once more ([`super::thread_count`]). A refusal where an event is in the error
        /// state (end-of-file, [`read`]), or where the second read falls short too
        /// ([`super::clocked`]).
        pub(super) fn read(&self) -> io::Result<u64> {
            super::thread_count(|| {
                let clock = read(&self.clock)?;
                let units = (self.units.iter().rev())
                    .map(read)
                    .collect::<io::Result<Vec<_>>>()?;
                Ok((clock, units))
            })
        }
    }

    /// The calling thread's user-space instructions event of `config` with the bit fields `flags`.
    fn open_with(config: u64, flags: u64) -> io::Result<File> {
        open_on(0, TYPE_HARDWARE, config, flags)
    }

    /// Thread `thread`'s (0: the calling thread's) event of `config` on the unit of `type` `kind`,
    /// with the bit fields `flags`, each read giving its times.
    pub(super) fn open_on(
        thread: libc::pid_t,
        kind: u32,
        config: u64,
        flags: u64,
    ) -> io::Result<File> {
        let mut attr = [0u8; ATTR_SIZE];
        attr[ATTR_TYPE..ATTR_TYPE + 4].copy_from_slice(&kind.to_ne_bytes());
        attr[ATTR_SIZE_FIELD..ATTR_SIZE_FIELD + 4]
            .copy_from_slice(&(ATTR_SIZE as u32).to_ne_bytes());
        attr[ATTR_CONFIG..ATTR_CONFIG + 8].copy_from_slice(&config.to_ne_bytes());
        attr[ATTR_READ_FORMAT..ATTR_READ_FORMAT + 8].copy_from_slice(&READ_TIMES.to_ne_bytes());
        attr[ATTR_FLAGS..ATTR_FLAGS + 8].copy_from_slice(&flags.to_ne_bytes());
        let (any_cpu, no_group): (libc::c_int, libc::c_int) = (-1, -1);
        // SAFETY: `attr` is a valid `perf_event_attr` of the size it states and outlives the
        // call; `thread` names a thread (0 the calling one) and cpu -1 any CPU, with no group.
        let fd = unsafe {
            libc::syscall(
                libc::SYS_perf_event_open,
                attr.as_ptr(),
                thread,
                any_cpu,
                no_group,
                FLAG_FD_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: the kernel just returned this descriptor, and nothing else owns it.
        Ok(File::from(unsafe {
            OwnedFd::from_raw_fd(fd as libc::c_int)
        }))
    }

    /// One `ioctl` without an argument on `event`.
    pub(super) fn control(event: &File, request: libc::c_ulong) -> io::Result<()> {
        // SAFETY: an event descriptor this module opened, and a request that takes no argument.
        if unsafe { libc::ioctl(event.as_raw_fd(), request as _, 0) } < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    /// The count and times of `event`; a refusal where the kernel put it in the error state, a
    /// pinned event it could not place, where a read gives end-of-file.
    pub(super) fn read(event: &File) -> io::Result<Reading> {
        read_once(event)?.ok_or_else(|| {
            io::Error::other(
                "counter could not be scheduled: the kernel put its pinned event in the error \
                 state, where it counts nothing (the read gave end-of-file), so the count would \
                 be short",
            )
        })
    }

    /// The count and times of `event`, disabled. One that a count before left in the error state
    /// is enabled and disabled again first, which leaves that state where the kernel can place
    /// it now: a read gives the times its later count starts from.
    pub(super) fn read_disabled(event: &File) -> io::Result<Reading> {
        if let Some(reading) = read_once(event)? {
            return Ok(reading);
        }
        control(event, IOC_ENABLE)?;
        control(event, IOC_DISABLE)?;
        read(event)
    }

    /// One read of `event`: its count and times, or `None` at end-of-file (the error state).
    fn read_once(mut event: &File) -> io::Result<Option<Reading>> {
        let mut bytes = [0; READ_SIZE];
        let got = event.read(&mut bytes)?;
        if got == 0 {
            return Ok(None);
        }
        if got != READ_SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("a counter's read gave {got} bytes, not {READ_SIZE}"),
            ));
        }
        let word = |at: usize| {
            let mut word = [0; 8];
            word.copy_from_slice(&bytes[at..at + 8]);
            u64::from_ne_bytes(word)
        };
        Ok(Some(Reading {
            count: word(0),
            enabled: word(8),
            running: word(16),
        }))
    }
}

#[cfg(test)]
mod names {
    use super::{covered, raw_event, Reading};

    /// The units' running times, summed, must cover the innermost window's enabled time: a
    /// thread's time split over two core types' units, with the outer window longer by the
    /// counters' switching, is counted; a time either unit lost to multiplexing is refused, and a
    /// single unit counts only where it ran for all its enabled time.
    #[test]
    fn a_count_is_refused_where_its_units_ran_less_than_their_thread() {
        let unit = |count, enabled, running| Reading {
            count,
            enabled,
            running,
        };
        for (units, want) in [
            (vec![unit(600, 1_000, 600), unit(400, 1_000, 400)], 1_000),
            (vec![unit(600, 1_003, 603), unit(400, 1_000, 400)], 1_000),
            (vec![unit(1_000, 1_002, 1_002), unit(0, 1_000, 0)], 1_000),
            (vec![unit(10, 50, 50)], 10),
            (vec![unit(0, 0, 0), unit(0, 0, 0)], 0),
            (vec![], 0),
        ] {
            assert_eq!(covered(&units).expect("a count"), want, "{units:?}");
        }
        for (units, message) in [
            (
                vec![unit(500, 1_000, 500), unit(400, 1_000, 400)],
                "counter multiplexed: enabled 1000 ns, running 900 ns, summed over 2 core types' \
                 units",
            ),
            (
                vec![unit(600, 1_003, 600), unit(0, 1_000, 0)],
                "counter multiplexed: enabled 1000 ns, running 600 ns, summed over 2 core types' \
                 units",
            ),
            (
                vec![unit(10, 50, 49)],
                "counter multiplexed: enabled 50 ns, running 49 ns:",
            ),
        ] {
            let refusal = covered(&units).expect_err("a refusal").to_string();
            assert!(refusal.starts_with(message), "{units:?}: {refusal}");
        }
    }

    /// A thread's pinned events' running times, summed, must cover its task clock's enabled time:
    /// a thread's time split over two core types' units, their windows wider than the clock's by
    /// the reads between, is counted; a count whose events went into the error state and lost
    /// part of the thread's time, as a read gives it once the thread ended, is refused, the second
    /// one although its units' times alone are consistent ([`covered`] takes it).
    #[test]
    fn a_thread_count_is_refused_where_its_units_ran_less_than_its_clock() {
        use super::clocked;
        let unit = |count, enabled, running| Reading {
            count,
            enabled,
            running,
        };
        let clock = |time| Reading {
            count: time,
            enabled: time,
            running: time,
        };
        for (units, ran, want) in [
            (
                vec![unit(600, 1_003, 601), unit(400, 1_001, 400)],
                1_000,
                1_000,
            ),
            (vec![unit(1_000, 1_002, 1_002)], 1_000, 1_000),
            (vec![unit(0, 0, 0), unit(0, 0, 0)], 0, 0),
        ] {
            let count = clocked(&units, clock(ran)).expect("a count");
            assert_eq!(count, want, "{units:?}, {ran} ns");
        }
        let short = vec![unit(0, 400, 0), unit(400, 1_000, 400)];
        assert_eq!(covered(&short).expect("consistent times"), 400);
        for (units, message) in [
            (
                vec![unit(300, 300, 300)],
                "counter could not be scheduled: its thread ran 1000 ns by its clock, its events \
                 ran 300 ns:",
            ),
            (
                short,
                "counter could not be scheduled: its thread ran 1000 ns by its clock, its events \
                 ran 400 ns, summed over 2 core types' units:",
            ),
        ] {
            let refusal = (clocked(&units, clock(1_000)).expect_err("a refusal")).to_string();
            assert!(refusal.starts_with(message), "{units:?}: {refusal}");
        }
    }

    /// A thread's read that falls short of its clock is followed by exactly one more, whole: the
    /// second read alone counts (its count, never the first's), or is refused with its own times;
    /// a read that covers its clock, or that the kernel refused (an event in the error state), is
    /// not read again.
    #[test]
    fn a_thread_read_short_of_its_clock_is_read_once_more_whole() {
        use super::thread_count;
        use std::io;
        let unit = |count, enabled, running| Reading {
            count,
            enabled,
            running,
        };
        let clock = |time| Reading {
            count: time,
            enabled: time,
            running: time,
        };
        // Each read in turn; a third read is past the list's end and panics.
        let reads = |list: Vec<io::Result<(Reading, Vec<Reading>)>>| {
            let mut list = list.into_iter();
            let mut calls = 0;
            let count = thread_count(|| {
                calls += 1;
                list.next().expect("at most two reads")
            });
            (count, calls)
        };
        // A stale first read (one unit's last slice missing from its running time), then a whole
        // one: the second's count.
        let stale = (
            clock(1_000),
            vec![unit(5_000, 960, 560), unit(400, 1_003, 400)],
        );
        let whole = (
            clock(1_100),
            vec![unit(7_000, 1_101, 700), unit(400, 1_103, 400)],
        );
        let (count, calls) = reads(vec![Ok(stale.clone()), Ok(whole.clone())]);
        assert_eq!((count.expect("the second read's count"), calls), (7_400, 2));
        // Short twice: refused with the second read's times.
        let short = (
            clock(1_200),
            vec![unit(7_100, 1_201, 700), unit(400, 1_203, 400)],
        );
        let (count, calls) = reads(vec![Ok(stale.clone()), Ok(short)]);
        let refusal = count.expect_err("a refusal").to_string();
        assert!(
            refusal.starts_with(
                "counter could not be scheduled: its thread ran 1200 ns by its clock, its events \
                 ran 1100 ns, summed over 2 core types' units:"
            ),
            "{refusal}"
        );
        assert_eq!(calls, 2);
        // Whole at once: one read.
        let (count, calls) = reads(vec![Ok(whole)]);
        assert_eq!((count.expect("a count"), calls), (7_400, 1));
        // The kernel's refusal: not read again.
        let eof = io::Error::other("counter could not be scheduled: end-of-file");
        let (count, calls) = reads(vec![Err(eof), Ok(stale)]);
        assert!(count.is_err());
        assert_eq!(calls, 1);
    }

    /// A raw event's name gives its unit and config, `cpu` where it names none; a trailing `/`,
    /// `/u` or `:u` is taken; anything else is refused.
    #[test]
    fn a_raw_event_name_gives_its_unit_and_config() {
        for (name, want) in [
            ("cpu_core/r21d0", ("cpu_core", 0x21d0)),
            ("cpu_core/r21d0/", ("cpu_core", 0x21d0)),
            ("cpu_core/r21d0/u", ("cpu_core", 0x21d0)),
            ("r1e25", ("cpu", 0x1e25)),
            ("r1e25:u", ("cpu", 0x1e25)),
        ] {
            assert_eq!(raw_event(name).expect(name), want, "{name}");
        }
        for name in [
            "",
            "r",
            "1e25",
            "/r1e25",
            "cpu_core/mem_inst_retired.lock_loads/u",
            "rxyz",
        ] {
            assert!(raw_event(name).is_err(), "{name:?} was taken");
        }
    }

    /// Raw events joined by commas give each unit and config in order, one alone its own; an empty
    /// part, a part of another form or a unit named twice is refused.
    #[test]
    fn raw_events_joined_by_commas_give_each_unit_and_config() {
        use super::raw_events;
        for (name, want) in [
            (
                "cpu_core/r21d0,cpu_atom/r21d0",
                vec![("cpu_core", 0x21d0), ("cpu_atom", 0x21d0)],
            ),
            (
                "cpu_core/r21d0/u,cpu_atom/r21d0:u",
                vec![("cpu_core", 0x21d0), ("cpu_atom", 0x21d0)],
            ),
            ("r1e25", vec![("cpu", 0x1e25)]),
        ] {
            assert_eq!(raw_events(name).expect(name), want, "{name}");
        }
        for name in [
            "cpu_core/r21d0,",
            ",r1e25",
            "cpu_core/r21d0,cpu_core/r21d0",
            "r1e25,cpu/r1e25",
            "cpu_core/r21d0,cpu_atom/lock_loads",
        ] {
            assert!(raw_events(name).is_err(), "{name:?} was taken");
        }
    }

    /// A kernel CPU list gives its CPUs in order; a list of another form is refused.
    #[cfg(all(target_os = "linux", target_endian = "little"))]
    #[test]
    fn a_cpu_list_gives_its_cpus() {
        use super::cpu_list;
        assert_eq!(
            cpu_list("0-3,8,10-11\n").expect("a list"),
            [0, 1, 2, 3, 8, 10, 11]
        );
        assert_eq!(cpu_list("").expect("an empty list"), Vec::<usize>::new());
        for list in ["3-1", "a", "0-"] {
            assert!(cpu_list(list).is_err(), "{list:?} was taken");
        }
    }
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
mod tests {
    use super::{
        pin_this_thread, this_thread, InstructionCounter, ProcessEvent, ProcessInstructions,
        ThreadInstructions, NOT_MEASURED,
    };
    use std::path::Path;

    /// Iterations of the fixed loop on each CPU.
    const ITERATIONS: u64 = 200_000;

    /// Why this host lets no unprivileged process count its own user-space instructions, or `None`
    /// where it lets one: no hardware unit the kernel lists, `perf_event_paranoid` above 2, or a
    /// sandbox that refuses the system call itself ([`sandbox_refusal`]).
    fn counters_refused() -> Option<String> {
        let units = Path::new("/sys/bus/event_source/devices");
        let unit = units.join("cpu").exists()
            || std::fs::read_dir(units).is_ok_and(|entries| {
                entries
                    .flatten()
                    .any(|entry| entry.file_name().to_string_lossy().starts_with("cpu_"))
            });
        if !unit {
            return Some(format!("no cpu or cpu_* unit in {}", units.display()));
        }
        let paranoid = "/proc/sys/kernel/perf_event_paranoid";
        match std::fs::read_to_string(paranoid) {
            Err(error) => return Some(format!("{paranoid} unread: {error}")),
            Ok(level) => match level.trim().parse::<i32>() {
                Ok(level) if level <= 2 => {}
                Ok(level) => return Some(format!("perf_event_paranoid {level}, above 2")),
                Err(_) => return Some(format!("{paranoid} reads {:?}", level.trim())),
            },
        }
        sandbox_refusal()
    }

    /// The refusal of a sandbox that refuses `perf_event_open` itself, as Docker's default seccomp
    /// profile does in the local gate's container (`scripts/linux-gate`): there every event is
    /// refused with `EPERM`, the calling thread's own user-space task clock among them, which
    /// `perf_event_paranoid` 2 lets any process open. Any other refusal of that clock is not a
    /// sandbox's, so a fault of the opening code fails the tests rather than skip them.
    fn sandbox_refusal() -> Option<String> {
        use super::linux::{open_on, EXCLUDE_HV, EXCLUDE_KERNEL, SW_TASK_CLOCK, TYPE_SOFTWARE};
        open_on(0, TYPE_SOFTWARE, SW_TASK_CLOCK, EXCLUDE_KERNEL | EXCLUDE_HV)
            .err()
            .filter(|error| error.raw_os_error() == Some(libc::EPERM))
            .map(|error| format!("perf_event_open refused with EPERM, a sandbox's: {error}"))
    }

    /// Whether the test that measures as `name` cannot measure on this host. Where it cannot, its
    /// counter, which `open` opens, must be refused too, and it prints its [`NOT_MEASURED`] line:
    /// the host's refusal ([`counters_refused`]), then the counter's own, the errno of its open
    /// where the kernel refused one.
    fn not_measured<T>(name: &str, open: impl FnOnce() -> std::io::Result<T>) -> bool {
        let Some(cause) = counters_refused() else {
            return false;
        };
        match open() {
            Ok(_) => panic!("{name}: the host offers no counters ({cause}), yet a counter opened"),
            Err(refusal) => println!("{NOT_MEASURED} {name}: {cause}; the counter: {refusal}"),
        }
        true
    }

    /// The CPUs this thread may run on.
    fn allowed_cpus() -> Vec<usize> {
        // SAFETY: a zeroed `cpu_set_t` is an empty set, filled in by the call.
        let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        // SAFETY: `set` is a valid `cpu_set_t` of the size passed.
        let got = unsafe { libc::sched_getaffinity(0, std::mem::size_of_val(&set), &mut set) };
        assert_eq!(
            got,
            0,
            "sched_getaffinity: {}",
            std::io::Error::last_os_error()
        );
        (0..libc::CPU_SETSIZE as usize)
            // SAFETY: `cpu` is below `CPU_SETSIZE`.
            .filter(|&cpu| unsafe { libc::CPU_ISSET(cpu, &set) })
            .collect()
    }

    /// Pins this thread to `cpus`.
    fn pin(cpus: &[usize]) {
        pin_this_thread(cpus).unwrap_or_else(|error| panic!("sched_setaffinity: {error}"));
    }

    /// Exactly two instructions per iteration: a decrement and a branch.
    fn fixed_loop(iterations: u64) {
        // SAFETY: the loop touches only its own register.
        unsafe {
            std::arch::asm!(
                "2:",
                "dec {n}",
                "jnz 2b",
                n = inout(reg) iterations => _,
                options(nomem, nostack),
            );
        }
    }

    /// The fixed loop counts its two instructions per iteration although it runs on every CPU
    /// this thread may use in turn, every core type of a hybrid CPU among them: a counter that
    /// counted one core type alone would come up short by the others' share. The record it prints
    /// follows the counter itself across commits in the matrix.
    #[test]
    fn a_fixed_loop_counts_its_instructions_on_every_core_type() {
        if not_measured("instruction_counter", InstructionCounter::new) {
            return;
        }
        let cpus = allowed_cpus();
        let mut counter = InstructionCounter::new().expect("the host offers counters");
        let run = |counter: &mut InstructionCounter| {
            counter
                .measure(|| {
                    for &cpu in &cpus {
                        pin(&[cpu]);
                        fixed_loop(ITERATIONS);
                    }
                })
                .expect("reading the counters")
                .1
        };
        // The first round loads what the later ones reuse.
        run(&mut counter);
        let counts = [run(&mut counter), run(&mut counter)];
        pin(&cpus);
        let expected = 2 * ITERATIONS * cpus.len() as u64;
        for count in counts {
            // The pinning between the loops adds its own instructions, a few hundred per CPU.
            assert!(
                (expected..expected + expected / 200).contains(&count),
                "{count} user-space instructions counted for {expected} on {} CPUs",
                cpus.len()
            );
        }
        println!(
            "M2V-MATRIX instructions instruction_counter/per_1000_iterations {}",
            counts[0] * 1000 / (ITERATIONS * cpus.len() as u64)
        );
    }

    /// The thread counter counts the threads it was given and no other: a thread's fixed loop on
    /// every CPU it may use is in the count of a counter opened on its id, the opening thread's own
    /// loop is not.
    #[test]
    fn the_thread_counter_counts_the_threads_named_and_no_other() {
        if not_measured("thread_counter", || {
            ThreadInstructions::new(&[this_thread().expect("Linux")])
        }) {
            return;
        }
        let cpus = allowed_cpus();
        let expected = 2 * ITERATIONS * cpus.len() as u64;
        let worker_loops = ITERATIONS * cpus.len() as u64;
        let (id_tx, id_rx) = std::sync::mpsc::channel();
        let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
        let worker = std::thread::spawn(move || {
            id_tx.send(this_thread().expect("Linux")).expect("the id");
            go_rx.recv().expect("the go");
            for &cpu in &cpus {
                pin(&[cpu]);
                fixed_loop(ITERATIONS);
            }
        });
        let id = id_rx.recv().expect("the worker's id");
        let counter = ThreadInstructions::new(&[id]).expect("the host offers counters");
        let before = counter.read().expect("reading the counters");
        // The opening thread's own loop, as long as the worker's, which the counter is not on.
        fixed_loop(worker_loops);
        go_tx.send(()).expect("the go");
        worker.join().expect("the loop's thread");
        let counted = counter.read().expect("reading the counters") - before;
        // The wait for the go, the pinning and the thread's end add their own instructions.
        assert!(
            (expected..expected + expected / 20).contains(&counted),
            "{counted} user-space instructions counted for {expected}"
        );
    }

    /// The thread counter counts its thread whole beside flexible events of that thread that
    /// outnumber its units' counters, opened before it: its events are pinned, which the kernel
    /// schedules before every flexible one, so the flexible ones it turns over on the counters
    /// never take theirs (an i9-13900H refused a harness row's count of the runtime's threads as
    /// multiplexed while their events were flexible).
    #[test]
    fn the_thread_counter_counts_whole_beside_flexible_events_that_outnumber_the_counters() {
        if not_measured("thread_counter_beside_flexible_events", || {
            ThreadInstructions::new(&[this_thread().expect("Linux")])
        }) {
            return;
        }
        let cpus = allowed_cpus();
        let expected = 2 * ITERATIONS * cpus.len() as u64;
        let (id_tx, id_rx) = std::sync::mpsc::channel();
        let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
        let worker = std::thread::spawn(move || {
            id_tx.send(this_thread().expect("Linux")).expect("the id");
            go_rx.recv().expect("the go");
            for &cpu in &cpus {
                pin(&[cpu]);
                fixed_loop(ITERATIONS);
            }
        });
        let id = id_rx.recv().expect("the worker's id");
        let flexible = crowd(libc::pid_t::try_from(id).expect("a thread id"), false);
        let counter = ThreadInstructions::new(&[id]).expect("the host offers counters");
        let before = counter.read().expect("reading the counters");
        go_tx.send(()).expect("the go");
        worker.join().expect("the loop's thread");
        let counted = counter
            .read()
            .expect("reading the counters beside the flexible events")
            - before;
        drop((counter, flexible));
        // The wait for the go, the pinning and the thread's end add their own instructions.
        assert!(
            (expected..expected + expected / 20).contains(&counted),
            "{counted} user-space instructions counted for {expected}"
        );
    }

    /// A raw event counts as `perf` names it: `rc0`, the instructions retired on Intel's and on
    /// AMD's x86 cores alike (Intel's architectural event 0xc0, AMD's PMCx0C0), on the performance
    /// cores' unit where the CPU has one, counts a thread's fixed loop, started after it opened, on
    /// every CPU of that unit.
    #[test]
    fn a_raw_event_counts_a_thread_started_after_it_opened() {
        if not_measured("raw_event", || ProcessEvent::new("rc0")) {
            return;
        }
        let hybrid = Path::new("/sys/bus/event_source/devices/cpu_core").exists();
        let name = if hybrid { "cpu_core/rc0/u" } else { "rc0" };
        let allowed = allowed_cpus();
        let cpus = match hybrid {
            true => {
                let unit = std::fs::read_to_string("/sys/bus/event_source/devices/cpu_core/cpus")
                    .expect("the performance cores");
                let unit = super::cpu_list(&unit).expect("a CPU list");
                (allowed.iter().copied())
                    .filter(|cpu| unit.contains(cpu))
                    .collect::<Vec<_>>()
            }
            false => allowed.clone(),
        };
        pin(&cpus);
        let event = ProcessEvent::new(name).expect("the host offers counters");
        if hybrid {
            assert!(!event.cpus().is_empty(), "{name}: the unit's CPUs");
        }
        let expected = 2 * ITERATIONS * cpus.len() as u64;
        let before = event.read().expect("reading the counter");
        let worker = std::thread::spawn(move || {
            for &cpu in &cpus {
                pin(&[cpu]);
                fixed_loop(ITERATIONS);
            }
        });
        worker.join().expect("the loop's thread");
        let counted = event.read().expect("reading the counter") - before;
        pin(&allowed);
        // Starting and ending the thread and the pinning add their own instructions.
        assert!(
            (expected..expected + expected / 20).contains(&counted),
            "{name}: {counted} counted for {expected} instructions"
        );
    }

    /// Instructions events on each core type's unit, more than any unit has counters.
    const CROWD: usize = 64;

    /// [`CROWD`] user-space instructions events on each core type's unit, of thread `thread` (0:
    /// the calling one), counting from now, `pinned` or flexible. The kernel schedules a pinned
    /// event before every flexible one and every pinned one opened after it, so pinned ones take
    /// every counter of the thread's unit wherever it runs; flexible ones take the counters the
    /// pinned events leave, turned over (multiplexed) between them and every flexible event opened
    /// after them.
    fn crowd(thread: libc::pid_t, pinned: bool) -> Vec<std::fs::File> {
        use super::linux::{open_on, EXCLUDE_HV, EXCLUDE_KERNEL, PINNED, TYPE_HARDWARE};
        let units = super::linux::core_events().expect("the units");
        let mut events = Vec::with_capacity(units.len() * CROWD);
        let pinned = if pinned { PINNED } else { 0 };
        for config in units {
            for _ in 0..CROWD {
                let flags = pinned | EXCLUDE_KERNEL | EXCLUDE_HV;
                events.push(
                    open_on(thread, TYPE_HARDWARE, config, flags)
                        .unwrap_or_else(|error| panic!("a crowding event: {error}")),
                );
            }
        }
        events
    }

    /// A counter the kernel cannot keep on its unit's counter refuses its count rather than
    /// count short: with every counter of every core type taken by pinned events opened before
    /// it, each counter's count of the fixed loop on every CPU its thread may use is refused, as
    /// one that could not be scheduled (a pinned counter) or one multiplexed (the others). The
    /// thread counter, whose events are pinned, refuses its count as one that could not be
    /// scheduled both while its thread lives (a read gives end-of-file) and once its thread ended
    /// (the exit state hides the error from a read, and the events' running times fall short of
    /// the thread's clock).
    #[test]
    fn a_counter_crowded_off_its_units_refuses_rather_than_count_short() {
        if not_measured("crowded_counters", InstructionCounter::new) {
            return;
        }
        let cpus = allowed_cpus();
        let expected = 2 * ITERATIONS * cpus.len() as u64;
        let on_every_cpu = |cpus: &[usize]| {
            for &cpu in cpus {
                pin(&[cpu]);
                fixed_loop(ITERATIONS);
            }
        };
        let refused = |what: &str, count: std::io::Result<u64>, expected: u64| match count {
            Err(error) => {
                let error = error.to_string();
                assert!(
                    error.starts_with("counter could not be scheduled")
                        || error.starts_with("counter multiplexed"),
                    "{what}: refused for another cause: {error}"
                );
                println!("{what}: refused: {error}");
            }
            Ok(count) => panic!(
                "{what}: {count} user-space instructions counted for {expected}, with every \
                 counter taken and no word of it"
            ),
        };

        let taken = crowd(0, true);
        let mut counter = InstructionCounter::new().expect("the host offers counters");
        let count = (counter.measure(|| on_every_cpu(&cpus))).map(|((), count)| count);
        pin(&cpus);
        refused("InstructionCounter", count, expected);
        drop((counter, taken));

        let taken = crowd(0, true);
        let process = ProcessInstructions::new().expect("the host offers counters");
        let count = (process.read()).and_then(|before| {
            on_every_cpu(&cpus);
            Ok(process.read()? - before)
        });
        pin(&cpus);
        refused("ProcessInstructions", count, expected);
        drop((process, taken));

        let (id_tx, id_rx) = std::sync::mpsc::channel();
        let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
        let (ran_tx, ran_rx) = std::sync::mpsc::channel::<()>();
        let (end_tx, end_rx) = std::sync::mpsc::channel::<()>();
        let worker_cpus = cpus.clone();
        let worker = std::thread::spawn(move || {
            id_tx.send(this_thread().expect("Linux")).expect("the id");
            go_rx.recv().expect("the go");
            on_every_cpu(&worker_cpus);
            ran_tx.send(()).expect("the loop's end");
            end_rx.recv().expect("the end");
        });
        let id = id_rx.recv().expect("the worker's id");
        let taken = crowd(libc::pid_t::try_from(id).expect("a thread id"), true);
        let threads = ThreadInstructions::new(&[id]).expect("the host offers counters");
        go_tx.send(()).expect("the go");
        ran_rx.recv().expect("the loop's end");
        let running = threads.read();
        end_tx.send(()).expect("the end");
        worker.join().expect("the loop's thread");
        let ended = threads.read();
        drop((threads, taken));
        for (what, count) in [
            ("ThreadInstructions, its thread running", running),
            ("ThreadInstructions, its thread ended", ended),
        ] {
            match count {
                Err(error) => {
                    let error = error.to_string();
                    assert!(
                        error.starts_with("counter could not be scheduled"),
                        "{what}: refused for another cause: {error}"
                    );
                    println!("{what}: refused: {error}");
                }
                Ok(count) => panic!(
                    "{what}: {count} user-space instructions counted for {expected}, with every \
                     counter taken and no word of it"
                ),
            }
        }

        let hybrid = Path::new("/sys/bus/event_source/devices/cpu_core").exists();
        let name = if hybrid { "cpu_core/rc0/u" } else { "rc0" };
        let unit_cpus = match hybrid {
            true => {
                let unit = std::fs::read_to_string("/sys/bus/event_source/devices/cpu_core/cpus")
                    .expect("the performance cores");
                let unit = super::cpu_list(&unit).expect("a CPU list");
                (cpus.iter().copied())
                    .filter(|cpu| unit.contains(cpu))
                    .collect::<Vec<_>>()
            }
            false => cpus.clone(),
        };
        pin(&unit_cpus);
        let taken = crowd(0, true);
        let event = ProcessEvent::new(name).expect("the host offers counters");
        let count = (event.read()).and_then(|before| {
            on_every_cpu(&unit_cpus);
            Ok(event.read()? - before)
        });
        pin(&cpus);
        refused(name, count, 2 * ITERATIONS * unit_cpus.len() as u64);
        drop((event, taken));
    }

    /// Exactly one locked instruction per iteration, beside a decrement and a branch.
    fn locked_loop(iterations: u64) {
        let mut word = 0u64;
        // SAFETY: the loop touches only its own register and `word`, which outlives it.
        unsafe {
            std::arch::asm!(
                "2:",
                "lock inc qword ptr [{word}]",
                "dec {n}",
                "jnz 2b",
                word = in(reg) &mut word as *mut u64,
                n = inout(reg) iterations => _,
                options(nostack),
            );
        }
    }

    /// The node's locked-instruction event, as the runtime's lock budget reads it
    /// (`M2V_LOCK_EVENT`), counts a locked loop on a thread started after it opened, on every CPU
    /// its units count on: one per iteration. Opened after this thread is pinned to those CPUs, so
    /// that no thread of the process runs where its units do not count.
    #[test]
    fn the_lock_event_counts_a_locked_loop_on_every_cpu_its_units_count_on() {
        let Ok(name) = std::env::var("M2V_LOCK_EVENT") else {
            println!("LOCKS locked_loop: not counted, the node names no M2V_LOCK_EVENT");
            return;
        };
        let allowed = allowed_cpus();
        let units = ProcessEvent::new(&name)
            .unwrap_or_else(|error| panic!("{name}: {error}"))
            .cpus()
            .to_vec();
        let cpus = match units.is_empty() {
            true => allowed.clone(),
            false => (allowed.iter().copied())
                .filter(|cpu| units.contains(cpu))
                .collect(),
        };
        pin(&cpus);
        let event = ProcessEvent::new(&name).unwrap_or_else(|error| panic!("{name}: {error}"));
        let expected = ITERATIONS * cpus.len() as u64;
        let before = event
            .read()
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let loop_cpus = cpus.clone();
        let worker = std::thread::spawn(move || {
            for &cpu in &loop_cpus {
                pin(&[cpu]);
                locked_loop(ITERATIONS);
            }
        });
        worker.join().expect("the loop's thread");
        let counted = event
            .read()
            .unwrap_or_else(|error| panic!("{name}: {error}"))
            - before;
        pin(&allowed);
        println!(
            "LOCKS locked_loop: {counted} counted for {expected} locked instructions on {} CPUs \
             ({name})",
            cpus.len()
        );
        // Starting and ending the thread and the pinning add their own locked instructions.
        assert!(
            (expected..expected + expected / 20).contains(&counted),
            "{name}: {counted} counted for {expected} locked instructions"
        );
    }

    /// The process counter counts a thread started after it opened: the fixed loop on every CPU
    /// that thread may use, on a thread of its own, is in the count once the thread ended.
    #[test]
    fn the_process_counter_counts_a_thread_started_after_it_opened() {
        if not_measured("process_counter", ProcessInstructions::new) {
            return;
        }
        let process = ProcessInstructions::new().expect("the host offers counters");
        let cpus = allowed_cpus();
        let expected = 2 * ITERATIONS * cpus.len() as u64;
        let before = process.read().expect("reading the counters");
        let worker = std::thread::spawn(move || {
            for &cpu in &cpus {
                pin(&[cpu]);
                fixed_loop(ITERATIONS);
            }
        });
        worker.join().expect("the loop's thread");
        let counted = process.read().expect("reading the counters") - before;
        // Starting and ending the thread and the pinning add their own instructions.
        assert!(
            (expected..expected + expected / 20).contains(&counted),
            "{counted} user-space instructions counted for {expected}"
        );
    }
}
