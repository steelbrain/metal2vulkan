//! The commands of a row's two indirect command buffers, what edits them in a chance order that is the
//! same each time, and what each execution of them must leave.
//!
//! The recording is Metal's own answer and the only one a replay is held to. This one tells which
//! edits and executions a wrong answer needs.

use super::super::by_lot::{self, Lot};
use std::iter::zip;

/// The indirect command buffers of a row, and the commands of each.
pub(super) const BUFFERS: usize = 2;
pub(super) const COMMANDS: u32 = 8;
/// The executions of a row.
pub(super) const TURNS: u32 = 10;
/// The buffers a command binds: a vertex function's two and a fragment function's two, or a kernel's
/// four.
pub(super) const SLOTS: usize = 4;
/// The places of the words and of each kind of indices that commands name. As many lie behind them,
/// which copies bring there.
pub(super) const PLACES: usize = 8;
/// The cells of words the kernels read and write, and the words of each.
pub(super) const CELLS: usize = 8;
pub(super) const CELL: usize = 8;
/// The counters the kernels add to.
pub(super) const COUNTERS: usize = 4;
/// The texels of a target's row, one for each triangle.
pub(super) const ACROSS: usize = 8;
/// The words of a texel: what the vertex and the fragment function read, the last instance, the base
/// instance, the triangle, the functions' numbers, and how many instances drew it.
pub(super) const TEXEL: usize = 9;

/// A command's buffer and its place there.
pub(super) type At = (usize, u32);

/// What a command runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Runs {
    /// A triangle: number `first`, or the one that the indices of the place `first` name, of 32 bits
    /// or of 16, moved on by `moved` triangles.
    Draw {
        strip: bool,
        wide: Option<bool>,
        first: u32,
        moved: u32,
        instances: u32,
        base: u32,
    },
    /// Threadgroups or threads, in threadgroups of `size`: at most [`CELL`] threads.
    Dispatch { groups: bool, count: u32, size: u32 },
}

/// What a command holds. A new one, and one that was reset, holds nothing.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Command {
    pub(super) pipeline: Option<usize>,
    /// The place each slot's buffer begins at.
    pub(super) places: [Option<usize>; SLOTS],
    pub(super) runs: Option<Runs>,
    /// It has a barrier: it begins behind every command before it.
    pub(super) waits: bool,
}

/// The calls made on a command: a reset, then what of it they set.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Calls {
    pub(super) reset: bool,
    pub(super) pipeline: Option<usize>,
    pub(super) places: [Option<usize>; SLOTS],
    pub(super) runs: Option<Runs>,
    pub(super) waits: Option<bool>,
}

/// What a thread of an editing kernel does: a copy of another command, then the calls.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Thread {
    pub(super) at: At,
    pub(super) copies: Option<At>,
    pub(super) calls: Calls,
}

/// What changes commands, or what they read, between two executions.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Edit {
    /// The host puts back a range of commands, ahead of a command buffer.
    HostResets {
        first: At,
        count: u32,
    },
    /// The host's calls on a command, ahead of a command buffer.
    Host {
        at: At,
        calls: Calls,
    },
    /// A dispatch, each thread of which edits a command no other touches.
    Kernel(Vec<Thread>),
    /// A blit's reset, copy and optimization of a range.
    Resets {
        first: At,
        count: u32,
    },
    Copies {
        from: At,
        count: u32,
        into: At,
    },
    Optimizes {
        first: At,
        count: u32,
    },
    /// A blit's copies of a word and of a triangle's indices over those the commands read.
    Word {
        place: usize,
        from: usize,
    },
    Indices {
        wide: bool,
        place: usize,
        from: usize,
    },
}

/// Where the range of an execution is stated.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Range {
    Called,
    /// In a buffer.
    Held,
    /// In a buffer that a blit ahead of the execution writes it to.
    Written,
}

/// An execution of some commands of a buffer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Execution {
    pub(super) first: At,
    pub(super) count: u32,
    pub(super) range: Range,
    /// It goes into the encoder of the execution before it, where nothing lies between them.
    pub(super) joins: bool,
    /// What the encoder sets ahead of it for commands that inherit it.
    pub(super) pipeline: usize,
    pub(super) places: [usize; SLOTS],
}

impl Execution {
    /// Whether both may lie in one render encoder. Of two that share a command and end at different
    /// ones, Metal runs one to the other's end, which one by chance (Apple M3 Max and M4, macOS
    /// 27.0.1): it has no answer to compare. A compute encoder runs each over its own.
    fn draws_beside(&self, other: &Execution) -> bool {
        let [own, others] = [self, other].map(|one| span(one.first, one.count));
        self.first.0 != other.first.0
            || own.end == others.end
            || own.end <= others.start
            || others.end <= own.start
    }
}

pub(super) type Turn = by_lot::Turn<Edit, Execution>;

/// What a command buffer holds behind the host's edits.
pub(super) enum Piece<'a> {
    Edit(&'a Edit),
    /// The range of the execution at this place of the row is written.
    Range(u32),
    /// An encoder of executions, each with its place in the row.
    Encoder(Vec<(u32, &'a Execution)>),
}

/// The host's edits ahead of the command buffer of `turns`, of draws or of dispatches, the resets
/// first, and its pieces.
pub(super) fn pieces(draws: bool, turns: &[Turn]) -> (Vec<&Edit>, Vec<Piece<'_>>) {
    let mut host: Vec<&Edit> = Vec::new();
    let mut pieces = Vec::new();
    for turn in turns {
        for edit in &turn.sets {
            match edit {
                Edit::HostResets { .. } | Edit::Host { .. } => host.push(edit),
                edit => pieces.push(Piece::Edit(edit)),
            }
        }
        let Some(execution) = &turn.drawn else {
            continue;
        };
        if execution.range == Range::Written {
            pieces.push(Piece::Range(turn.at));
        }
        match pieces.last_mut() {
            Some(Piece::Encoder(before))
                if execution.joins
                    && (!draws || before.iter().all(|(_, one)| one.draws_beside(execution))) =>
            {
                before.push((turn.at, execution));
            }
            _ => pieces.push(Piece::Encoder(vec![(turn.at, execution)])),
        }
    }
    host.sort_by_key(|edit| matches!(edit, Edit::Host { .. }));
    (host, pieces)
}

/// The word at `place` of the words the commands bind.
pub(super) fn word(place: usize) -> u32 {
    (place as u32 + 1) * 0x0102_0408
}

/// The triangle that the indices at `place` name, before a base vertex moves it.
pub(super) fn indexed(wide: bool, place: usize) -> u32 {
    (5 * place as u32 + 3 * u32::from(wide) + 1) % (ACROSS as u32 - 1)
}

/// The word `at` of a cell before a row runs.
pub(super) fn cell(cell: usize, at: usize) -> u32 {
    ((cell * CELL + at) as u32 + 1).wrapping_mul(0x9e37_79b9)
}

impl Command {
    fn takes(&mut self, calls: &Calls) {
        if calls.reset {
            *self = Command::default();
        }
        self.pipeline = calls.pipeline.or(self.pipeline);
        for (place, called) in zip(&mut self.places, calls.places) {
            *place = called.or(*place);
        }
        self.runs = calls.runs.or(self.runs);
        self.waits = calls.waits.unwrap_or(self.waits);
    }
}

/// What a row's commands, and all they read and write, hold.
#[derive(Clone)]
struct State {
    commands: [Vec<Command>; BUFFERS],
    words: [u32; PLACES],
    /// The triangles of the indices of 16 bits and of 32.
    indices: [[u32; PLACES]; 2],
    cells: [[u32; CELL]; CELLS],
    counters: [u32; COUNTERS],
    texels: Vec<[u32; TEXEL]>,
    /// Whether a blit optimized the command: Metal's validation allows no range over it again.
    optimized: [[bool; COMMANDS as usize]; BUFFERS],
}

/// Where the `count` commands from `first` on lie in their buffer.
fn span((_, first): At, count: u32) -> std::ops::Range<usize> {
    first as usize..(first + count) as usize
}

impl State {
    fn at(&mut self, (of, at): At) -> &mut Command {
        &mut self.commands[of][at as usize]
    }

    fn range(&mut self, (of, first): At, count: u32) -> &mut [Command] {
        &mut self.commands[of][span((of, first), count)]
    }

    fn edit(&mut self, edit: &Edit) {
        match edit {
            Edit::HostResets { first, count } | Edit::Resets { first, count } => {
                self.range(*first, *count).fill(Command::default());
            }
            Edit::Host { at, calls } => self.at(*at).takes(calls),
            Edit::Kernel(threads) => {
                for thread in threads {
                    if let Some(from) = thread.copies {
                        *self.at(thread.at) = self.at(from).clone();
                    }
                    self.at(thread.at).takes(&thread.calls);
                }
            }
            Edit::Copies { from, count, into } => {
                let from = self.range(*from, *count).to_vec();
                self.range(*into, *count).clone_from_slice(&from);
            }
            Edit::Optimizes { first, count } => {
                self.optimized[first.0][span(*first, *count)].fill(true);
            }
            Edit::Word { place, from } => self.words[*place] = word(*from),
            Edit::Indices { wide, place, from } => {
                self.indices[usize::from(*wide)][*place] = indexed(*wide, *from);
            }
        }
    }
}

/// Why a command may not run.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Fault {
    /// It holds some of what it needs, or a kernel would read the cell it writes.
    Unset,
    /// It shares a cell with a command it may run beside.
    Beside,
}

/// The edits and the executions of a row.
pub(super) struct Row {
    /// It draws, or it dispatches.
    pub(super) draws: bool,
    /// Whether the commands inherit the pipeline, and the buffers.
    pub(super) inherits: [bool; 2],
    /// The editing kernel copies commands too.
    pub(super) copies: bool,
    /// The editing kernel sets the pipelines of commands that bring their own too, and copies commands
    /// of several.
    pub(super) sets: bool,
    /// The calls that encode each command before the first command buffer.
    pub(super) encoded: [Vec<Calls>; BUFFERS],
    pub(super) turns: Vec<Turn>,
}

impl Row {
    /// How many pipelines a row has.
    pub(super) fn pipelines(&self) -> usize {
        if self.draws {
            4
        } else {
            3
        }
    }

    fn start(&self) -> State {
        let commands = self.encoded.each_ref().map(|all| {
            let commands = all.iter().map(|calls| {
                let mut command = Command::default();
                command.takes(calls);
                command
            });
            commands.collect()
        });
        State {
            commands,
            words: std::array::from_fn(word),
            indices: [false, true].map(|wide| std::array::from_fn(|place| indexed(wide, place))),
            cells: std::array::from_fn(|at| std::array::from_fn(|word| cell(at, word))),
            counters: [0; COUNTERS],
            texels: vec![[0; TEXEL]; TURNS as usize * ACROSS],
            optimized: [[false; COMMANDS as usize]; BUFFERS],
        }
    }

    /// The first command of `execution` that may not run, and why.
    fn fault(&self, state: &State, execution: &Execution) -> Option<(At, Fault)> {
        let (of, first) = execution.first;
        // The cells that the commands since the last barrier read, and those they write.
        let mut beside = [0u32; 2];
        for at in first..first + execution.count {
            let command = &state.commands[of][at as usize];
            if *command == Command::default() {
                continue;
            }
            let whole = command.runs.is_some()
                && (self.inherits[0] || command.pipeline.is_some())
                && (self.inherits[1] || command.places.iter().all(Option::is_some));
            if !whole {
                return Some(((of, at), Fault::Unset));
            }
            if self.draws {
                continue;
            }
            let places = self.places(command, execution);
            let [from, into] = [1, 2].map(|slot| 1 << places[slot]);
            if from == into {
                return Some(((of, at), Fault::Unset));
            }
            if command.waits {
                beside = [0; 2];
            }
            let [read, written] = beside;
            if (read | written) & into != 0 || written & from != 0 {
                return Some(((of, at), Fault::Beside));
            }
            beside = [read | from, written | into];
        }
        None
    }

    /// The places the buffers of `command` begin at. Every slot it runs with is set.
    fn places(&self, command: &Command, execution: &Execution) -> [usize; SLOTS] {
        match self.inherits[1] {
            true => execution.places,
            false => command.places.map(|place| place.expect("the slot is set")),
        }
    }

    /// Runs `execution` in an encoder whose first one is the row's `encoder`.
    fn execute(&self, state: &mut State, encoder: u32, execution: &Execution) {
        let (of, first) = execution.first;
        for at in first..first + execution.count {
            let command = state.commands[of][at as usize].clone();
            let Some(runs) = command.runs else {
                continue;
            };
            let places = self.places(&command, execution);
            let pipeline = command.pipeline.unwrap_or(execution.pipeline);
            match runs {
                Runs::Draw {
                    wide,
                    first,
                    moved,
                    instances,
                    base,
                    ..
                } => {
                    let triangle = match wide {
                        None => first,
                        Some(wide) => state.indices[usize::from(wide)][first as usize] + moved,
                    };
                    let [v0, v1, f0, f1] = places.map(|place| state.words[place]);
                    let texel = &mut state.texels[encoder as usize * ACROSS + triangle as usize];
                    let [vertex, fragment] = functions(pipeline);
                    let last = base + instances - 1;
                    let names = (vertex << 4 | fragment) as u32;
                    let drawn = texel[TEXEL - 1] + instances;
                    *texel = [v0, v1, f0, f1, last, base, triangle, names, drawn];
                }
                Runs::Dispatch {
                    groups,
                    count,
                    size,
                } => {
                    let threads = if groups { count * size } else { count };
                    let [bound, from, into, counter] = places;
                    let bound = state.words[bound];
                    for at in 0..threads {
                        let number = pipeline as u32 + 1;
                        let seen = threads | size << 4 | (at / size) << 8 | number << 12;
                        let from = state.cells[from][at as usize];
                        let word = &mut state.cells[into][at as usize];
                        *word = (word.wrapping_mul(31))
                            .wrapping_add((from ^ bound).wrapping_mul(7))
                            .wrapping_add(seen);
                    }
                    state.counters[counter] += threads;
                }
            }
        }
    }

    /// What `turns` leave: the words of each texel, or those of each cell and then the counters; `None`
    /// where a command would run that may not.
    pub(super) fn answers(&self, turns: &[Turn]) -> Option<Vec<Vec<u32>>> {
        let mut state = self.start();
        for turns in turns.chunk_by(|_, next| !next.begins) {
            let (host, pieces) = pieces(self.draws, turns);
            host.into_iter().for_each(|edit| state.edit(edit));
            for piece in pieces {
                match piece {
                    Piece::Edit(edit) => state.edit(edit),
                    Piece::Range(_) => {}
                    Piece::Encoder(executions) => {
                        for &(_, execution) in &executions {
                            if self.fault(&state, execution).is_some() {
                                return None;
                            }
                            self.execute(&mut state, executions[0].0, execution);
                        }
                    }
                }
            }
        }
        Some(match self.draws {
            true => state.texels.iter().map(|texel| texel.to_vec()).collect(),
            false => (state.cells.iter().map(|cell| cell.to_vec()))
                .chain([state.counters.to_vec()])
                .collect(),
        })
    }
}

/// The numbers of the vertex and the fragment function of a pipeline.
pub(super) fn functions(pipeline: usize) -> [usize; 2] {
    [1 + pipeline / 2, 1 + pipeline % 2]
}

// ---- The chance order ----------------------------------------------------------------------------

impl Row {
    pub(super) fn new(lot: &mut Lot, draws: bool, inherits: [bool; 2], sets: bool) -> Row {
        let mut row = Row {
            draws,
            inherits,
            copies: sets || inherits[0] && lot.one_in(2),
            sets,
            encoded: Default::default(),
            turns: Vec::new(),
        };
        let encoded = std::array::from_fn(|_| {
            let commands = (0..COMMANDS).map(|_| match lot.one_in(8) {
                true => Calls::default(),
                false => row.whole(lot, true),
            });
            commands.collect()
        });
        row.encoded = encoded;
        let mut state = row.start();
        let mut last = None;
        for at in 0..TURNS {
            let turn = row.turn(lot, &mut state, at, last);
            last = turn.drawn;
            row.turns.push(turn);
        }
        row
    }

    fn at(&self, lot: &mut Lot) -> At {
        (lot.below(BUFFERS as u32) as usize, lot.below(COMMANDS))
    }

    /// A range of commands from a chance one on, of at most `most`.
    fn range(&self, lot: &mut Lot, most: u32) -> (At, u32) {
        let first = self.at(lot);
        (first, 1 + lot.below(most.min(COMMANDS - first.1)))
    }

    /// The place of a buffer for `slot`.
    fn place(&self, lot: &mut Lot, slot: usize) -> usize {
        let places = match (self.draws, slot) {
            (true, _) | (_, 0) => PLACES,
            (_, 1 | 2) => CELLS,
            _ => COUNTERS,
        };
        lot.below(places as u32) as usize
    }

    /// A place for every slot; a kernel reads one cell and writes another.
    fn all_places(&self, lot: &mut Lot) -> [usize; SLOTS] {
        let mut places = std::array::from_fn(|slot| self.place(lot, slot));
        if !self.draws && places[1] == places[2] {
            places[2] = (places[1] + 1) % CELLS;
        }
        places
    }

    /// What a command runs, as the host or a kernel encodes it.
    fn runs(&self, lot: &mut Lot, host: bool) -> Runs {
        if !self.draws {
            let size = lot.of(&[2, 4, 8]);
            let groups = lot.one_in(2);
            let most = CELL as u32 / if groups { size } else { 1 };
            return Runs::Dispatch {
                groups,
                count: 1 + lot.below(most),
                size,
            };
        }
        let wide = lot.of(&[None, Some(false), Some(true)]);
        // A kernel's indexed strip, and a copy by a kernel of one, are the runtime's listed gaps.
        let strips = wide.is_none() || host && !self.copies;
        Runs::Draw {
            strip: strips && lot.one_in(4),
            wide,
            first: lot.below(PLACES as u32),
            moved: if wide.is_some() { lot.below(2) } else { 0 },
            instances: 1 + lot.below(3),
            base: lot.below(4),
        }
    }

    /// The calls that encode a command whole.
    fn whole(&self, lot: &mut Lot, host: bool) -> Calls {
        let pipeline = lot.below(self.pipelines() as u32) as usize;
        let places = self.all_places(lot);
        Calls {
            reset: host && lot.one_in(3),
            pipeline: ((host || self.sets) && !self.inherits[0]).then_some(pipeline),
            places: places.map(|place| (!self.inherits[1]).then_some(place)),
            runs: Some(self.runs(lot, host)),
            waits: (!self.draws).then(|| self.inherits[1] || lot.one_in(3)),
        }
    }

    /// Calls that set some of a command and leave the rest.
    fn part(&self, lot: &mut Lot, host: bool) -> Calls {
        let whole = self.whole(lot, host);
        Calls {
            reset: false,
            pipeline: whole.pipeline.filter(|_| lot.one_in(3)),
            places: whole.places.map(|place| place.filter(|_| lot.one_in(3))),
            runs: whole.runs.filter(|_| lot.one_in(2)),
            waits: whole.waits.filter(|_| lot.one_in(2)),
        }
    }

    fn calls(&self, lot: &mut Lot, host: bool) -> Calls {
        match lot.below(6) {
            0 => Calls {
                reset: true,
                ..Calls::default()
            },
            1 | 2 => self.whole(lot, host),
            _ => self.part(lot, host),
        }
    }

    /// An edit of the host's.
    fn host_edit(&self, lot: &mut Lot) -> Edit {
        if lot.one_in(5) {
            let (first, count) = self.range(lot, 3);
            return Edit::HostResets { first, count };
        }
        Edit::Host {
            at: self.at(lot),
            calls: self.calls(lot, true),
        }
    }

    /// An edit in a command buffer.
    fn edit(&self, lot: &mut Lot, state: &State) -> Edit {
        match lot.below(10) {
            0..4 => {
                let mut threads: Vec<Thread> = Vec::new();
                for _ in 0..1 + lot.below(4) {
                    let (at, from) = (self.at(lot), self.at(lot));
                    let holds = state.commands[from.0][from.1 as usize].runs.is_some();
                    let copies = (self.copies && holds && from != at && lot.one_in(2))
                        .then_some(from)
                        .filter(|from| threads.iter().all(|thread| thread.at != *from));
                    let calls = match copies {
                        Some(_) => self.part(lot, false),
                        None => self.calls(lot, false),
                    };
                    if apart(&threads, at) {
                        threads.push(Thread { at, copies, calls });
                    }
                }
                Edit::Kernel(threads)
            }
            4 => {
                let (first, count) = self.range(lot, 3);
                Edit::Resets { first, count }
            }
            5 | 6 => loop {
                let (from, count) = self.range(lot, 5);
                let into = self.at(lot);
                // No command is copied over one that is copied.
                if into.1 + count <= COMMANDS
                    && (into.0 != from.0 || into.1.abs_diff(from.1) >= count)
                {
                    break Edit::Copies { from, count, into };
                }
            },
            7 => {
                let (first, count) = self.range(lot, COMMANDS);
                match state.optimized[first.0][span(first, count)].contains(&true) {
                    true => Edit::Word {
                        place: lot.below(PLACES as u32) as usize,
                        from: PLACES + lot.below(PLACES as u32) as usize,
                    },
                    false => Edit::Optimizes { first, count },
                }
            }
            kind => {
                let place = lot.below(PLACES as u32) as usize;
                let from = PLACES + lot.below(PLACES as u32) as usize;
                match self.draws && kind == 9 {
                    true => Edit::Indices {
                        wide: lot.one_in(2),
                        place,
                        from,
                    },
                    false => Edit::Word { place, from },
                }
            }
        }
    }

    /// The turn `at`: up to three edits, and an execution behind those that let each of its commands
    /// run. The first of a command buffer has edits of the host's too.
    fn turn(&self, lot: &mut Lot, state: &mut State, at: u32, last: Option<Execution>) -> Turn {
        let begins = at == 0 || lot.one_in(3);
        let mut sets = Vec::new();
        if begins {
            sets.extend((0..lot.below(4)).map(|_| self.host_edit(lot)));
            sets.sort_by_key(|edit| matches!(edit, Edit::Host { .. }));
            sets.iter().for_each(|edit| state.edit(edit));
        }
        for _ in 0..lot.below(4) {
            let edit = self.edit(lot, state);
            state.edit(&edit);
            sets.push(edit);
        }
        let (first, count) = match last.filter(|_| lot.one_in(4)) {
            Some(last) => (last.first, last.count),
            None => {
                let most = if lot.one_in(4) { COMMANDS } else { 4 };
                self.range(lot, most)
            }
        };
        let execution = Execution {
            first,
            count,
            range: lot.of(&[Range::Called, Range::Called, Range::Held, Range::Written]),
            joins: lot.one_in(2),
            pipeline: lot.below(self.pipelines() as u32) as usize,
            places: self.all_places(lot),
        };
        while let Some((at, fault)) = self.fault(state, &execution) {
            let edit = self.mended(lot, state, at, fault);
            state.edit(&edit);
            let joined = match (sets.last_mut(), &edit) {
                (Some(Edit::Kernel(before)), Edit::Kernel(threads)) if apart(before, at) => {
                    before.extend(threads.iter().cloned());
                    true
                }
                _ => false,
            };
            if !joined {
                sets.push(edit);
            }
        }
        self.execute(state, at, &execution);
        Turn {
            at,
            begins,
            sets,
            drawn: Some(execution),
        }
    }

    /// The edit that lets the command `at` run.
    fn mended(&self, lot: &mut Lot, state: &State, at: At, fault: Fault) -> Edit {
        let kernel = |calls| {
            Edit::Kernel(vec![Thread {
                at,
                copies: None,
                calls,
            }])
        };
        if fault == Fault::Beside {
            return kernel(Calls {
                waits: Some(true),
                ..Calls::default()
            });
        }
        let brings = state.commands[at.0][at.1 as usize].pipeline.is_some();
        if self.inherits[0] || self.sets || brings {
            return kernel(self.whole(lot, false));
        }
        // The row's kernel sets no pipeline: another command is copied over it, or it is put back.
        let from = lot.below(COMMANDS);
        let all = (from..from + COMMANDS).map(|from| (at.0, from % COMMANDS));
        let mut whole = all.filter(|from| {
            let command = &state.commands[from.0][from.1 as usize];
            command.runs.is_some()
                && command.pipeline.is_some()
                && (self.inherits[1] || command.places.iter().all(Option::is_some))
        });
        match whole.next() {
            Some(from) => Edit::Copies {
                from,
                count: 1,
                into: at,
            },
            None => Edit::Resets {
                first: at,
                count: 1,
            },
        }
    }
}

/// Whether no thread of `threads` edits or copies the command `at`.
fn apart(threads: &[Thread], at: At) -> bool {
    (threads.iter()).all(|thread| thread.at != at && thread.copies != Some(at))
}
