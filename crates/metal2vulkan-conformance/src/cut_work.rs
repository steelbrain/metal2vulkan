//! Every recorded case replayed with its work cut into more command buffers than it made.
//!
//! A Metal program cannot cut an open pass, and `RenderCommandEncoder::continue_in` says one cut is
//! the pass it was: so what Metal answered for the whole pass is what the cut one must give. Each
//! case runs with every pass it encodes cut between two command buffers wherever
//! `pass_kept_whole` lets it be: once ahead of each draw, behind the last state call before it, and
//! once ahead of every step of the pass and of its end. The command buffer that held the pass so
//! far is committed at once, but where the host writes what the draws read behind the encoded pass
//! and ahead of the commit. Where the pieces wait so, no pass is cut between an execution or a copy of
//! indirect commands and a later change of them on the GPU: the runtime refuses the change while a
//! command buffer not committed yet executes or copies them, as it does of any program's. The answers
//! are compared with the same recordings, and with the same ledger of known gaps, as the whole
//! passes'. Where that lists the case and the card as one that loses a colour write now and then
//! ([`crate::lost_writes`]), a case that differs so is judged as in a whole replay, by replays cut the
//! same way.
//!
//! In the same way a program's command buffer of several encoders is what its encoders are, each in
//! a command buffer of its own, committed one behind the other, however many of them one
//! `vkQueueSubmit2` takes. A third way gives each encoder its own, wherever a case's work is a
//! list of commands ([`crate::render::RenderWork`], [`crate::work::Step`]).
//!
//! A fourth has the passes cut ahead of each draw and everything encoded on another thread than the
//! one that commits it, a thread a list, as Metal lets a program do.
//!
//! A probe that writes its program out call by call has its passes cut and its encoders left as they
//! are: what it asks is which of its own command buffers did what.
//!
//! The cases are spread over [`PARTS`] tests a way, which cost about the same ([`Case::cost`]), each
//! with a device of its own. A test names, on its output, each case it cut with how often, and each it
//! kept whole with why. Where [`CASES`] names cases, these tests, `moved_blocks`' and
//! `second_process`' replay those alone.

use crate::case::{Answer, Case, Failure};
use crate::device::Venues;
use crate::known_gaps::{self, KnownGap};
use crate::part::Part;
use crate::render::RenderStep;
use crate::replay::{replay, ReplayError, Replayed};
use crate::rt_side::{waited_for, RtDevice, RtSide, WAIT};
use crate::run::part_of;
use metal2vulkan_devtools::waits::{brought, process_cpu, HANGS};
use metal2vulkan_runtime as rt;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::{mpsc, Mutex, MutexGuard, PoisonError};

pub(crate) const VENUE: Venues = if cfg!(m2v_gpu) {
    Venues::Gpu
} else {
    Venues::Cpu
};

/// Where a case's work is cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ahead {
    /// Ahead of each draw, and each execution of an indirect command buffer's commands.
    Draws,
    /// Ahead of each step of a pass, and of its end. Where a probe writes its pass out call by call,
    /// its draws.
    EveryStep,
    /// Ahead of each encoder.
    Encoders,
    /// Ahead of each draw, every piece committed with the case's own commit, and each list of
    /// commands encoded on a thread of its own, or each step of a [`crate::work::Work`].
    Elsewhere,
}

impl Ahead {
    /// Whether every piece waits for the case's own commit.
    fn pieces_wait(self) -> bool {
        self == Ahead::Elsewhere
    }
}

/// The cuts of one case's work.
pub(crate) struct Cuts {
    ahead: Ahead,
    made: Mutex<Made>,
}

/// What [`Cuts`] made so far.
struct Made {
    /// How many cuts.
    cuts: u32,
    /// How many lists, or steps, were encoded on a thread of their own.
    elsewhere: u32,
    /// Why something was left whole, with how often it was asked to be cut.
    kept: BTreeMap<String, u32>,
    /// The command buffers whose work goes on in another, in their order, and how many of them are
    /// committed.
    pieces: Vec<rt::CommandBuffer>,
    committed: usize,
    /// The pieces from this place on lie behind a command buffer of the case's own that has its place
    /// in the queue and no commit yet: committed or not, none of them completes before that commit.
    behind: Option<usize>,
    /// Whether the next wait for the case's own commit.
    waits: bool,
    /// Whether a cut here would part an execution or a copy of indirect commands from a later change
    /// of them on the GPU.
    parts_a_change: bool,
}

impl Made {
    /// Something was left whole, for `why`.
    fn keeps(&mut self, why: String) {
        *self.kept.entry(why).or_default() += 1;
    }

    /// Why nothing is cut here, where that is so: the case is cut [`ENOUGH`] times, from where on only
    /// each 16th place is, or so many pieces wait for its own commit that its queue has no room for
    /// the command buffers it makes itself.
    fn passes_by(&self) -> Option<&'static str> {
        const OFTEN: &str = "the case is cut often enough";
        if self.waits && self.parts_a_change {
            return Some(
                "the GPU changes commands that a piece not committed yet would execute or copy",
            );
        }
        let places = self.cuts + self.kept.get(OFTEN).copied().unwrap_or(0);
        let completes = self.behind.unwrap_or(self.committed).min(self.committed);
        if self.cuts >= ENOUGH && !places.is_multiple_of(16) {
            return Some(OFTEN);
        }
        (self.pieces.len() - completes >= WAITING as usize)
            .then_some("the queue's command buffers are all out")
    }

    /// `next` takes the place of `command_buffer`, whose work so far is a piece.
    fn goes_on_in(
        &mut self,
        next: rt::CommandBuffer,
        command_buffer: &mut rt::CommandBuffer,
    ) -> Answer<()> {
        let of_rt = |error: rt::Error| Failure::of_rt(&error);
        let piece = std::mem::replace(command_buffer, next);
        piece.enqueue().map_err(of_rt)?;
        command_buffer.enqueue().map_err(of_rt)?;
        self.pieces.push(piece);
        self.cuts += 1;
        match self.waits {
            true => Ok(()),
            false => self.commit(),
        }
    }

    /// Commits the pieces not committed yet, in their order.
    fn commit(&mut self) -> Answer<()> {
        let first = std::mem::replace(&mut self.committed, self.pieces.len());
        for piece in &self.pieces[first..] {
            piece.commit().map_err(|error| Failure::of_rt(&error))?;
        }
        Ok(())
    }

    /// What the first committed piece that did not complete ended with, where one did not. A case
    /// that gave its work up commits none of it.
    fn unfinished(&self) -> Option<String> {
        let completed =
            |piece: &&rt::CommandBuffer| piece.status() == rt::CommandBufferStatus::Completed;
        (self.pieces[..self.committed].iter())
            .filter(|piece| !completed(piece))
            .find_map(|piece| match waited_for(piece, WAIT) {
                Some(word) if word == "Completed" => None,
                Some(word) => Some(format!("a piece ended {word}, {:?}", piece.error())),
                None => Some("a piece did not end".to_owned()),
            })
    }
}

impl Cuts {
    fn new(ahead: Ahead) -> Self {
        Self {
            ahead,
            made: Mutex::new(Made {
                cuts: 0,
                elsewhere: 0,
                kept: BTreeMap::new(),
                pieces: Vec::new(),
                committed: 0,
                behind: None,
                waits: false,
                parts_a_change: false,
            }),
        }
    }

    fn made(&self) -> MutexGuard<'_, Made> {
        self.made.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether a pass is cut ahead of `step`, or, where that is `None`, of its end.
    pub(crate) fn takes(&self, step: Option<&RenderStep>) -> bool {
        match self.ahead {
            Ahead::EveryStep => true,
            Ahead::Draws | Ahead::Elsewhere => step.is_some_and(draws),
            Ahead::Encoders => false,
        }
    }

    /// Cuts `encoder`'s pass, which lies in `command_buffer`, of `queue`, where it may be cut: the
    /// pass goes on in a new command buffer, which takes `command_buffer`'s place, and the one that
    /// held it is committed, now or with the case's own commit ([`wait`](Self::wait)). Both keep the
    /// one's place in the queue: whatever the case commits later comes behind them.
    pub(crate) fn cut(
        &self,
        queue: &rt::CommandQueue,
        command_buffer: &mut rt::CommandBuffer,
        encoder: &mut rt::RenderCommandEncoder,
    ) -> Answer<()> {
        let of_rt = |error: rt::Error| Failure::of_rt(&error);
        if self.ahead == Ahead::Encoders {
            return Ok(());
        }
        // Asked first, so that a pass kept whole takes no command buffer of the queue.
        let kept = match encoder.pass_kept_whole() {
            Some(reason) => format!("{reason:?}"),
            None => {
                let passes_by = self.made().passes_by();
                if let Some(why) = passes_by {
                    self.made().keeps(why.to_owned());
                    return Ok(());
                }
                let next = queue.command_buffer().map_err(of_rt)?;
                match encoder.continue_in(&next).map_err(of_rt)? {
                    rt::PassCut::Cut => {
                        return self.made().goes_on_in(next, command_buffer);
                    }
                    rt::PassCut::Whole(reason) => format!("{reason:?}"),
                    other => return Err(Failure::named("PassCut", format!("{other:?}"))),
                }
            }
        };
        self.made().keeps(kept);
        Ok(())
    }

    /// Ahead of an encoder of `command_buffer`, of `queue`, which has none open: where the way says
    /// so, the encoder goes into a new command buffer, as a cut pass does ([`cut`](Self::cut)).
    pub(crate) fn encoder(
        &self,
        queue: &rt::CommandQueue,
        command_buffer: &mut rt::CommandBuffer,
    ) -> Answer<()> {
        if self.ahead != Ahead::Encoders {
            return Ok(());
        }
        let passes_by = self.made().passes_by();
        if let Some(why) = passes_by {
            self.made().keeps(why.to_owned());
            return Ok(());
        }
        let next = (queue.command_buffer()).map_err(|error| Failure::of_rt(&error))?;
        self.made().goes_on_in(next, command_buffer)
    }

    /// How many pieces there are.
    pub(crate) fn pieces_so_far(&self) -> usize {
        self.made().pieces.len()
    }

    /// The pieces from the place `first` on, in their order.
    pub(crate) fn pieces_from(&self, first: usize) -> Vec<rt::CommandBuffer> {
        self.made().pieces[first..].to_vec()
    }

    /// The pieces of the cuts from here on wait for the case's own commit ([`go`](Self::go)) where
    /// the case has them wait, or the way has all of them.
    pub(crate) fn wait(&self, wait: bool) {
        self.made().waits = wait || self.ahead.pieces_wait();
    }

    /// Whether a cut from here on, until this is called again, parts an execution or a copy of indirect
    /// commands from a later change of them on the GPU.
    pub(crate) fn parts_a_change(&self, parts: bool) {
        self.made().parts_a_change = parts;
    }

    /// Ahead of the case's own commit: commits the pieces that waited for it. Those of the cuts from
    /// here on are committed at once.
    pub(crate) fn go(&self) -> Answer<()> {
        let mut made = self.made();
        made.waits = false;
        made.commit()
    }

    /// The first committed piece that ended with an error, once: what the case reads of the command
    /// buffer it was cut from.
    pub(crate) fn failed(&self) -> Option<rt::CommandBuffer> {
        let mut made = self.made();
        let failed = (made.pieces[..made.committed].iter())
            .position(|piece| piece.status() == rt::CommandBufferStatus::Error)?;
        made.committed -= 1;
        Some(made.pieces.remove(failed))
    }

    /// `command_buffer` of the case's own takes its place in its queue, ahead of the pieces of those
    /// the case encodes behind it, and is committed after them ([`commits`](Self::commits)).
    pub(crate) fn takes_its_place(&self, command_buffer: &rt::CommandBuffer) -> Answer<()> {
        let mut made = self.made();
        let pieces = made.pieces.len();
        made.behind.get_or_insert(pieces);
        (command_buffer.enqueue()).map_err(|error| Failure::of_rt(&error))
    }

    /// The case commits every command buffer it encoded.
    pub(crate) fn commits(&self) {
        self.made().behind = None;
    }

    /// Whether a case's lists of commands are encoded on threads of their own.
    pub(crate) fn elsewhere(&self) -> bool {
        let elsewhere = self.ahead == Ahead::Elsewhere;
        self.made().elsewhere += u32::from(elsewhere);
        elsewhere
    }
}

/// How many pieces wait for a case's own commit at most. The case's queues let so many more command
/// buffers live at once than the case is given, which has all of its own.
pub(crate) const WAITING: u32 = 1024;

/// How often a case is cut wherever it may be. One of them has 44,000 draws and 180,000 steps.
const ENOUGH: u32 = 4096;

/// Whether `step` draws.
fn draws(step: &RenderStep) -> bool {
    matches!(
        step,
        RenderStep::Draw { .. }
            | RenderStep::DrawPlain { .. }
            | RenderStep::DrawInstanced { .. }
            | RenderStep::DrawIndirect { .. }
            | RenderStep::DrawIndexed { .. }
            | RenderStep::DrawIndexedPlain { .. }
            | RenderStep::DrawIndexedInstanced { .. }
            | RenderStep::DrawIndexedIndirect { .. }
            | RenderStep::DrawPatches { .. }
            | RenderStep::DrawIndexedPatches { .. }
            | RenderStep::DrawPatchesIndirect { .. }
            | RenderStep::DrawIndexedPatchesIndirect { .. }
            | RenderStep::DrawMeshThreadgroups { .. }
            | RenderStep::DrawObjectThreadgroups { .. }
            | RenderStep::DrawObjectThreads { .. }
            | RenderStep::DrawObjectThreadgroupsIndirect { .. }
            | RenderStep::ExecuteCommands { .. }
            | RenderStep::ExecuteCommandsOfRange { .. }
    )
}

/// How many tests a way the cases are spread over.
pub(crate) const PARTS: usize = 16;

/// Names, comma-separated, the cases these tests replay alone: new ones, ahead of a run of them all.
const CASES: &str = "M2V_CONFORMANCE_CASES";

/// The cases that [`CASES`] names; `None` where all are replayed.
pub(crate) fn named() -> Option<Vec<String>> {
    let named = std::env::var(CASES).ok()?;
    let named = Vec::from_iter(named.split(',').map(str::to_owned));
    let all = crate::cases::all();
    for name in &named {
        let known = all.iter().any(|case| case.name() == name);
        assert!(known, "{CASES} names no case: {name:?}");
    }
    Some(named)
}

/// The cases of the part `part` of [`PARTS`], each with its place of all.
fn of_part(part: usize) -> Vec<(usize, Box<dyn Case>)> {
    let cases = Vec::from_iter(crate::cases::all().into_iter().enumerate());
    part_of(cases, (part + 1, PARTS), |(_, case)| case.cost())
}

/// The cases of the part `part` of [`PARTS`], each with its place of all ([`of_part`]), of those that
/// [`CASES`] names where it does, but for each that `ledger` keeps off `device`, whose driver ends the
/// process in it ([`known_gaps::ending`]).
pub(crate) fn cases_of<'a>(
    part: usize,
    ledger: &'a [KnownGap],
    device: &'a RtDevice,
) -> impl Iterator<Item = (usize, Box<dyn Case>)> + 'a {
    let kept_off = move |case: &dyn Case| {
        let row = known_gaps::ending(ledger, case.name(), device.venue());
        if let Some(row) = row {
            println!("{} is left out: {}", row.case, row.answer);
        }
        row.is_some()
    };
    let named = named();
    let asked = move |case: &dyn Case| {
        named.as_ref().is_none_or(|named| {
            let asked = named.iter().any(|name| name == case.name());
            if asked {
                println!("{CASES} names {}", case.name());
            }
            asked
        })
    };
    (of_part(part).into_iter())
        .filter(move |(_, case)| asked(case.as_ref()) && !kept_off(case.as_ref()))
}

/// What the replay of one case came to.
#[derive(Default)]
struct Outcome {
    cuts: u32,
    elsewhere: u32,
    held: Part,
}

/// What a thread that replays a part tells of it.
enum Told {
    /// The case at this place of all begins.
    Begins(usize, &'static str),
    /// A command buffer the case waited for came to its end.
    GoesOn,
    Ended(Outcome),
}

/// What the thread that replays a part tells next, unless it hangs. The longest a case may take from
/// its begin, or from the end of one of its command buffers, to the next, on a host that has the
/// processors for it, is [`HANGS`] ([`brought`]): one that takes longer hangs, and the rest go on
/// without it. A bound of a whole case would be the host's: a busy one holds up a case of many command
/// buffers for minutes.
fn told_next(told: &mpsc::Receiver<Told>) -> Result<Told, mpsc::RecvTimeoutError> {
    brought(told, (HANGS, HANGS), process_cpu)
}

thread_local! {
    /// Where this thread, which replays a part, tells of it.
    static TELLS: RefCell<Option<mpsc::Sender<Told>>> = const { RefCell::new(None) };
}

/// A command buffer that this thread waited for came to its end ([`waited_for`]).
pub(crate) fn goes_on() {
    TELLS.with_borrow(|tell| {
        if let Some(tell) = tell {
            let _ = tell.send(Told::GoesOn);
        }
    });
}

/// Replays the cases of the part `part` from place `from` on, cut `ahead` of what that
/// names, on a device of its own.
fn replays(ahead: Ahead, part: usize, from: usize, tell: &mpsc::Sender<Told>) {
    TELLS.set(Some(tell.clone()));
    let device = RtDevice::open(VENUE).unwrap_or_else(|why| panic!("{why}"));
    let ledger = known_gaps::ledger().unwrap_or_else(|why| panic!("{why}"));
    for (at, case) in cases_of(part, &ledger, &device).filter(|(at, _)| *at >= from) {
        let _ = tell.send(Told::Begins(at, case.name()));
        let cut = || {
            let mut side = RtSide::new(&device);
            side.cuts = Some(Cuts::new(ahead));
            let replayed = replay(case.as_ref(), &mut side);
            (replayed, side.cuts.take().expect("set above"))
        };
        let (replayed, cuts) = cut();
        let ended = outcome(case.name(), &cuts, replayed, &ledger, || cut().0);
        let _ = tell.send(Told::Ended(ended));
    }
}

/// The [`Outcome`] of the case `name`, `replayed` with `cuts`: nothing of one that nothing cut. `again`
/// replays it cut the same way.
fn outcome(
    name: &str,
    cuts: &Cuts,
    replayed: Result<Replayed, ReplayError>,
    ledger: &[KnownGap],
    again: impl FnMut() -> Result<Replayed, ReplayError>,
) -> Outcome {
    let made = cuts.made();
    if made.cuts + made.elsewhere == 0 && made.kept.is_empty() {
        return Outcome::default();
    }
    println!("{name}: {} cuts, kept whole {:?}", made.cuts, made.kept);
    let mut held = Part::default();
    if let Some(why) = made.unfinished() {
        held.fails(format!("{name}: {why}"));
    }
    held.takes(replayed, ledger, again);
    Outcome {
        cuts: made.cuts,
        elsewhere: made.elsewhere,
        held,
    }
}

/// Replays the part `part` of the cases, cut `ahead` of what that names. A case that hangs is left
/// where it is, and those behind it go on another device.
fn replayed_cut(ahead: Ahead, part: usize) {
    let mut all = Outcome::default();
    let mut from = Some(0);
    while let Some(first) = from.take() {
        let (tell, told) = mpsc::channel();
        let replaying = std::thread::spawn(move || replays(ahead, part, first, &tell));
        let mut now = None;
        loop {
            match told_next(&told) {
                Ok(Told::Begins(at, name)) => now = Some((at, name)),
                Ok(Told::GoesOn) => {}
                Ok(Told::Ended(one)) => {
                    all.cuts += one.cuts;
                    all.elsewhere += one.elsewhere;
                    all.held.extend(one.held);
                }
                Err(ends) => {
                    let how = match ends {
                        mpsc::RecvTimeoutError::Timeout => "did not end",
                        mpsc::RecvTimeoutError::Disconnected => match replaying.join() {
                            Ok(()) => break,
                            Err(_) => "panicked",
                        },
                    };
                    let (at, name) = now.unwrap_or_else(|| panic!("the device {how}"));
                    all.held.fails(format!("{name} {how}"));
                    from = Some(at + 1);
                    break;
                }
            }
        }
    }
    let Outcome {
        cuts,
        elsewhere,
        held,
    } = all;
    println!("{cuts} cuts in all, {elsewhere} lists elsewhere");
    held.holds(&known_gaps::ledger().unwrap_or_else(|why| panic!("{why}")));
    if named().is_some() {
        return;
    }
    assert_ne!(cuts, 0, "nothing was cut");
    assert_eq!(
        elsewhere > 0,
        ahead == Ahead::Elsewhere,
        "{elsewhere} lists"
    );
}

/// A test of each part of the cases, cut `$ahead`.
macro_rules! parts {
    ($way:ident, $ahead:expr, $($part:ident = $at:expr),+) => {
        mod $way {
            use super::*;
            $(#[test]
            fn $part() {
                replayed_cut($ahead, $at);
            })+

            #[test]
            fn every_part_has_a_test() {
                assert_eq!([$($at),+], std::array::from_fn::<usize, PARTS, _>(|at| at));
            }
        }
    };
}

parts!(
    each_case_answers_as_metal_with_its_passes_cut_ahead_of_each_draw,
    Ahead::Draws,
    part_0 = 0,
    part_1 = 1,
    part_2 = 2,
    part_3 = 3,
    part_4 = 4,
    part_5 = 5,
    part_6 = 6,
    part_7 = 7,
    part_8 = 8,
    part_9 = 9,
    part_10 = 10,
    part_11 = 11,
    part_12 = 12,
    part_13 = 13,
    part_14 = 14,
    part_15 = 15
);
parts!(
    each_case_answers_as_metal_with_its_passes_cut_ahead_of_each_step,
    Ahead::EveryStep,
    part_0 = 0,
    part_1 = 1,
    part_2 = 2,
    part_3 = 3,
    part_4 = 4,
    part_5 = 5,
    part_6 = 6,
    part_7 = 7,
    part_8 = 8,
    part_9 = 9,
    part_10 = 10,
    part_11 = 11,
    part_12 = 12,
    part_13 = 13,
    part_14 = 14,
    part_15 = 15
);
parts!(
    each_case_answers_as_metal_with_each_encoder_in_a_command_buffer_of_its_own,
    Ahead::Encoders,
    part_0 = 0,
    part_1 = 1,
    part_2 = 2,
    part_3 = 3,
    part_4 = 4,
    part_5 = 5,
    part_6 = 6,
    part_7 = 7,
    part_8 = 8,
    part_9 = 9,
    part_10 = 10,
    part_11 = 11,
    part_12 = 12,
    part_13 = 13,
    part_14 = 14,
    part_15 = 15
);
parts!(
    each_case_answers_as_metal_with_its_work_encoded_on_another_thread,
    Ahead::Elsewhere,
    part_0 = 0,
    part_1 = 1,
    part_2 = 2,
    part_3 = 3,
    part_4 = 4,
    part_5 = 5,
    part_6 = 6,
    part_7 = 7,
    part_8 = 8,
    part_9 = 9,
    part_10 = 10,
    part_11 = 11,
    part_12 = 12,
    part_13 = 13,
    part_14 = 14,
    part_15 = 15
);

#[cfg(test)]
mod tests {
    use super::*;

    use crate::case::{Abort, PassOutcome, Side as _};
    use crate::indirect_commands::{ComputeCommandStep, EncodedCommand, IcbDescriptor};
    use crate::render::{CommitsAt, PassColor, Queued, RenderPass, RenderWork, TargetSpec};
    use crate::scene::{on_side, Bench};
    use crate::transcript::Sites;
    use metal2vulkan::metal::{IndirectCommandType, PixelFormat};

    /// Each case is in one part, and no part costs more than another by more than a common case: one
    /// that did would hold a case that costs more than a part should, and there are too few.
    #[test]
    fn the_parts_hold_each_case_once_and_cost_alike() {
        let (mut places, mut costs) = (Vec::new(), Vec::new());
        for part in 0..PARTS {
            let cases = of_part(part);
            costs.push(cases.iter().map(|(_, case)| case.cost()).sum::<u32>());
            places.extend(cases.into_iter().map(|(at, _)| at));
        }
        places.sort_unstable();
        assert_eq!(places, Vec::from_iter(0..crate::cases::all().len()));
        let (least, most) = (costs.iter().min(), costs.iter().max());
        assert!(most.unwrap() - least.unwrap() <= 1, "{costs:?}");
    }

    /// A list of two executions around a pass that draws. Behind them it encodes what they run: a
    /// dispatch of `size` threads a threadgroup and one of one more, past what any device takes,
    /// which the commit finds.
    fn refusing(b: &mut Bench<'_>, size: u32) -> Result<Vec<RenderWork>, Abort> {
        let pipeline = b.kernel_for_commands("icb_replay_template", "icb_replay_template")?;
        let of = |command_types| IcbDescriptor {
            command_types,
            ..IcbDescriptor::new()
        };
        let dispatches = of(IndirectCommandType::CONCURRENT_DISPATCH_THREADS);
        let none = || EncodedCommand::Compute(Vec::new());
        let commands = b.commands(&dispatches, &[none(), none()])?;
        let draws = of(IndirectCommandType::DRAW);
        let undrawn = b.commands(&draws, &[EncodedCommand::Render(Vec::new())])?;
        let screen = b.target(&TargetSpec::read(PixelFormat::RGBA8Unorm, [4, 4]))?;
        let executed = |first| RenderWork::ComputeCommands {
            commands,
            first,
            count: 1,
            used: Vec::new(),
        };
        let color = PassColor::cleared(screen, [0.0; 4]);
        let drawn = RenderStep::ExecuteCommands {
            commands: undrawn,
            first: 0,
            count: 1,
        };
        let pass = RenderPass::clearing(vec![color]).drawing(vec![drawn]);
        let mut work = vec![executed(0), RenderWork::Pass(pass), executed(1)];
        work.extend([(0, size), (1, size + 1)].map(|(at, size)| {
            let steps = vec![
                ComputeCommandStep::Pipeline(pipeline),
                ComputeCommandStep::DispatchThreads {
                    threads: [size, 1, 1],
                    per_group: [size, 1, 1],
                },
            ];
            RenderWork::EncodeCommand {
                commands,
                at,
                command: EncodedCommand::Compute(steps),
            }
        }));
        Ok(work)
    }

    /// The bug class: an execution refused as its command buffer commits was asked of the last of
    /// the command buffers a list was cut into alone, so that a cut replay read the words nothing
    /// wrote where the whole one read the refusal. Whatever the cut, each list answers its own
    /// refusals, in the order of its work.
    #[test]
    fn a_cut_list_answers_the_executions_its_pieces_refused() {
        let device = RtDevice::open(VENUE).unwrap();
        let answered = |ahead: Option<Ahead>, commits: CommitsAt| {
            let mut side = RtSide::new(&device);
            side.cuts = ahead.map(Cuts::new);
            let mut queued = Vec::new();
            let mut sites = Sites::default();
            on_side(&mut side, &mut sites, |b| {
                b.row("made", |b| {
                    for size in [1 << 20, 1 << 21] {
                        let work = refusing(b, size)?;
                        queued.push(Queued { other: false, work });
                    }
                    Ok(())
                });
            });
            assert_eq!(queued.len(), 2, "{sites:?}");
            let queued: Vec<_> = queued.iter().map(Queued::on_queue).collect();
            let outcomes = side.render_on_queues(&queued, commits).unwrap();
            let refused = |of: PassOutcome| Vec::from_iter(of.refused.into_iter().flatten());
            let cuts = side.cuts.map_or(0, |cuts| cuts.pieces_so_far());
            assert_eq!(cuts > 0, ahead.is_some(), "{ahead:?}: {cuts} cuts");
            Vec::from_iter(outcomes.into_iter().map(refused))
        };
        for commits in [CommitsAt::AsEncoded, CommitsAt::AfterTheLast] {
            let whole = answered(None, commits);
            let counts = Vec::from_iter(whole.iter().map(Vec::len));
            assert_eq!(counts, [2, 2], "{whole:?}");
            for ahead in [
                Ahead::Draws,
                Ahead::EveryStep,
                Ahead::Encoders,
                Ahead::Elsewhere,
            ] {
                assert_eq!(
                    answered(Some(ahead), commits),
                    whole,
                    "{ahead:?}, {commits:?}"
                );
            }
        }
    }
}
