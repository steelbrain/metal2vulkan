//! The written words that may be addresses (`docs/REPLAY-STREAM.md`, section 5). A word whose value
//! lies in the range of a buffer the stream noted escaped is an address or plain data that looks
//! like one, and a stream may note every buffer. So it plays as recorded, and is remembered here
//! with where it would move to, until a command may read it as an address or pass it on to memory
//! this cannot follow. The words such a command buffer reaches move just before its commit:
//!
//! - every remembered word, where the backend does not prove that the command buffer reaches
//!   memory through its bound slots alone ([`Backend::reaches_past_slots`]);
//! - the words of each buffer bound for a draw or dispatch whose state may write a buffer
//!   ([`Backend::writer`]), from its bind's offset on, or in the bytes a kernel is proven to reach
//!   ([`Windows`]): it may copy one, or write over it;
//! - the words of each buffer a copy or a fill names, but a copy's source that lands in a texture.
//!
//! A word moves at once, as it is written, where its later readers or writers are not such
//! commands: in a buffer a texture was made over (a pass, a kernel or the CPU may write its bytes
//! as texels), and in a buffer that any call but the ones [`leaves_words`] lists named.
//!
//! The words are found by recorded address, so a buffer reaches those written through another
//! object of the same memory (a block, a buffer made over a released one).
//!
//! [`Backend::reaches_past_slots`]: super::player::Backend::reaches_past_slots
//! [`Backend::writer`]: super::player::Backend::writer

use super::addresses::AddressMap;
use super::binds::Binds;
use super::player::makes_texture_over_buffer;
use super::stream::Call;
use super::value::Value;
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;

/// A remembered word: the object it was written into, its offset there, its value and the address
/// it moves to, as the address map had it at the write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Word {
    pub(super) target: u64,
    pub(super) offset: u64,
    pub(super) value: u64,
    pub(super) to: u64,
}

/// The buffer slots a kernel is proven to reach only within some bytes of (a `constant T &`'s
/// object, constant offsets into a pointer), with those bytes, counted from the bind's offset. It
/// may reach another slot's buffer anywhere from there to its end.
pub type Windows = Vec<(u64, Range<i64>)>;

#[derive(Default)]
pub(super) struct HeldWords {
    /// The remembered words, by the recorded address each lies at.
    words: BTreeMap<u64, Word>,
    /// The recorded range of each object a word was remembered in.
    targets: HashMap<u64, Range<u64>>,
    encoders: HashMap<u64, Encoder>,
    /// What each live pipeline state drawn or dispatched may write (`Backend::writer`).
    writers: HashMap<u64, Option<Windows>>,
    /// For each command buffer not yet committed, the recorded ranges whose words move before it.
    reached: HashMap<u64, Vec<Range<u64>>>,
    /// The recorded ranges whose words move as they are written, by start, apart from each other.
    at_once: BTreeMap<u64, u64>,
}

/// An open encoder.
#[derive(Clone, Copy, Default)]
struct Encoder {
    command_buffer: u64,
    /// Its pipeline state, 0 for none.
    state: u64,
    /// Whether that state is known to write no buffer: its draws and dispatches ask no further.
    reads_alone: bool,
}

/// The whole address space, for a command whose reach nothing says.
const EVERYWHERE: Range<u64> = 0..u64::MAX;

/// Whether the buffers `selector` names keep their remembered words: what it does reads none as an
/// address and writes none, or a draw or dispatch that follows says what it does. A draw or
/// dispatch itself is asked before.
fn leaves_words(selector: &str) -> bool {
    const STARTS: [&str; 8] = [
        "setBuffer",
        "setVertexBuffer",
        "setFragmentBuffer",
        "setTessellationFactorBuffer:",
        "use",
        "memoryBarrier",
        "synchronizeResource:",
        "m2v.newBufferInBlock:",
    ];
    STARTS.iter().any(|start| selector.starts_with(start))
        || selector.starts_with("copyFromBuffer:") && selector.contains("toTexture:")
}

impl HeldWords {
    /// Whether nothing written at `range` need move at once.
    pub(super) fn may_hold(&self, range: &Range<u64>) -> bool {
        let before = self.at_once.range(..range.end).next_back();
        before.is_none_or(|(_, &end)| end <= range.start)
    }

    /// Remember `word`, of an object whose recorded range is `range`.
    pub(super) fn hold(&mut self, word: Word, range: &Range<u64>) {
        let target = self.targets.entry(word.target);
        target.or_insert_with(|| range.clone());
        self.words.insert(range.start + word.offset, word);
    }

    /// Whether no word is remembered.
    pub(super) fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    /// `data` written through `target` at recorded address `start`: the words of `target` there
    /// are gone. Those of another object are given back first, to move before it, as the two may be
    /// the same memory. Given back second are the words of `target` it writes a part of, each with
    /// the value it has then: that one may be an address or not.
    pub(super) fn written(
        &mut self,
        target: u64,
        start: u64,
        data: &[u8],
    ) -> (Vec<Word>, Vec<Word>) {
        let end = start + data.len() as u64;
        let mut parts = Vec::new();
        let mut others = Vec::new();
        for at in self.starts(start.saturating_sub(7)..end) {
            let Some(mut word) = self.words.remove(&at) else {
                continue;
            };
            if word.target != target {
                others.push(word);
            } else if at < start || at + 8 > end {
                let mut value = word.value.to_le_bytes();
                for (byte, at) in value.iter_mut().zip(at..) {
                    if (start..end).contains(&at) {
                        *byte = data[(at - start) as usize];
                    }
                }
                word.value = u64::from_le_bytes(value);
                parts.push(word);
            }
        }
        (others, parts)
    }

    /// Where the remembered words that start in `range` lie.
    fn starts(&self, range: Range<u64>) -> Vec<u64> {
        self.words.range(range).map(|(&at, _)| at).collect()
    }

    /// The remembered words that start in `range`, forgotten here.
    fn take(&mut self, range: Range<u64>) -> Vec<Word> {
        let at = self.starts(range);
        at.iter().filter_map(|at| self.words.remove(at)).collect()
    }

    /// The words at `range` move as they are written from now on: those there now.
    fn at_once_from_now(&mut self, range: Range<u64>) -> Vec<Word> {
        let (mut start, mut end) = (range.start, range.end);
        while let Some((&at, &to)) = self.at_once.range(..=end).next_back() {
            if to < start {
                break;
            }
            (start, end) = (start.min(at), end.max(to));
            self.at_once.remove(&at);
        }
        self.at_once.insert(start, end);
        self.take(range)
    }

    /// Follow `call`, just played: the words to move now. `writer` says what a pipeline state's
    /// functions may write (`Backend::writer`).
    pub(super) fn saw(
        &mut self,
        call: &Call,
        addresses: &AddressMap,
        binds: &Binds,
        writer: impl FnOnce(u64) -> Option<Windows>,
    ) -> Vec<Word> {
        let selector = &*call.selector;
        if makes_texture_over_buffer(selector) {
            let range = addresses.range(call.receiver);
            return range.map_or(Vec::new(), |range| self.at_once_from_now(range));
        }
        if let "setRenderPipelineState:" | "setComputePipelineState:" = selector {
            if let Some(encoder) = self.encoders.get_mut(&call.receiver) {
                encoder.state = call.args.first().and_then(Value::as_object).unwrap_or(0);
                encoder.reads_alone = false;
                return Vec::new();
            }
        }
        if selector.starts_with("draw") || selector.starts_with("dispatch") {
            let Some(encoder) = self.encoders.get_mut(&call.receiver) else {
                return Vec::new();
            };
            if encoder.reads_alone {
                return Vec::new();
            }
            let Encoder {
                command_buffer,
                state,
                ..
            } = *encoder;
            let writer = self.writers.entry(state).or_insert_with(|| writer(state));
            encoder.reads_alone = writer.is_none();
            if let Some(windows) = writer {
                let bound = binds.buffers(call.receiver);
                let bound = bound.filter_map(|(slot, buffer, offset)| {
                    let range = addresses.range(buffer)?;
                    let at = range.start + offset;
                    let window = windows.iter().find(|(of, _)| *of == slot);
                    let reach = window.map_or(at..range.end, |(_, window)| {
                        let to = |by| at.saturating_add_signed(by);
                        to(window.start)..to(window.end)
                    });
                    // A word reaches 7 bytes past its start.
                    let end = reach.end.min(range.end);
                    let start = reach.start.saturating_sub(7).max(range.start);
                    (start < end).then_some(start..end)
                });
                self.reached
                    .entry(command_buffer)
                    .or_default()
                    .extend(bound);
            }
            return Vec::new();
        }
        if leaves_words(selector) {
            return Vec::new();
        }
        if selector == "endEncoding" {
            self.encoders.remove(&call.receiver);
            return Vec::new();
        }
        if call.result != 0 && selector.contains("ommandEncoder") {
            // A parallel encoder's are its command buffer's.
            let parent = self.encoders.get(&call.receiver);
            let encoder = Encoder {
                command_buffer: parent.map_or(call.receiver, |parent| parent.command_buffer),
                ..Encoder::default()
            };
            self.encoders.insert(call.result, encoder);
        }
        let mut named = Vec::new();
        super::covers::named(&call.args, &mut named);
        let ranges = named.iter().filter_map(|&object| addresses.range(object));
        let copies = selector.starts_with("copy") || selector.starts_with("fill");
        match self.encoders.get(&call.receiver).filter(|_| copies) {
            Some(encoder) => {
                self.reached
                    .entry(encoder.command_buffer)
                    .or_default()
                    .extend(ranges);
                Vec::new()
            }
            _ => (ranges.collect::<Vec<_>>().into_iter())
                .flat_map(|range| self.at_once_from_now(range))
                .collect(),
        }
    }

    /// `command_buffer` is about to be committed: the words to move before it, all of them where
    /// it may reach memory `past_slots`.
    pub(super) fn committing(&mut self, command_buffer: u64, past_slots: bool) -> Vec<Word> {
        let reached = self.reached.remove(&command_buffer).unwrap_or_default();
        if past_slots {
            return self.take(EVERYWHERE);
        }
        (reached.into_iter())
            .flat_map(|range| self.take(range))
            .collect()
    }

    /// `object` is about to be released: whether a word is remembered in it.
    pub(super) fn releases(&mut self, object: u64) -> bool {
        self.encoders.remove(&object);
        self.reached.remove(&object);
        self.writers.remove(&object);
        self.targets.contains_key(&object)
    }

    /// The words of released `object` to move now. Those whose memory lives on in `block`, a live
    /// block and its recorded range, are the block's from now on. Others are gone with their
    /// memory, but where a command may still read it (`read_on`): those move.
    pub(super) fn released(
        &mut self,
        object: u64,
        block: Option<(u64, Range<u64>)>,
        read_on: bool,
    ) -> Vec<Word> {
        let Some(range) = self.targets.remove(&object) else {
            return Vec::new();
        };
        let words = self.words.range_mut(range);
        let mut words = words.filter(|(_, word)| word.target == object);
        if let Some((target, range)) = block {
            words.for_each(|(at, word)| {
                (word.target, word.offset) = (target, at - range.start);
            });
            self.targets.insert(target, range);
            return Vec::new();
        }
        let at: Vec<u64> = words.by_ref().map(|(&at, _)| at).collect();
        let words: Vec<Word> = at.iter().filter_map(|at| self.words.remove(at)).collect();
        words.into_iter().filter(|_| read_on).collect()
    }
}
