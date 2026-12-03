//! The second copy of a Managed buffer of a stream recorded with two copies (Metal's
//! `hasUnifiedMemory` false there), played on a device whose Managed buffers are one copy
//! ([`rt::Device::has_unified_memory`]). Metal keeps two copies there: the CPU's bytes, which
//! `contents` answers and the stream's writes change, and the GPU's, which shaders, blits and
//! textures reach. A `didModifyRange:` makes the GPU's copy of the range equal the CPU's at the
//! first commit of a command buffer whose encoders name the buffer, over whatever the GPU wrote
//! there, with the bytes the CPU's copy holds by then; a commit that does not name it takes
//! nothing of it. `synchronizeResource:` copies the GPU's copy into the CPU's. Played as one copy,
//! a kernel's write into the buffer would stay where the recording's next `didModifyRange:` put
//! the CPU's bytes back.
//!
//! So the backend keeps both: the buffer object is the GPU's copy, a Shared buffer in a place of
//! the backend's own, and this keeps the CPU's copy, a second such buffer, and the ranges named
//! and not yet taken. The first commit, on any queue, of a command buffer whose encoders name the
//! buffer, as the runtime takes a Managed buffer's ranges where it keeps two copies (a binding,
//! a residency declaration, a blit, an index, indirect or visibility result buffer, a texture over
//! the buffer or a view of one), copies its ranges into the GPU's copy in a command buffer of the
//! backend's own on the committing command buffer's queue, committed just before it.

use super::places::Place;
use metal2vulkan_runtime as rt;
use std::collections::{HashMap, HashSet};

/// One buffer's CPU copy, its place, its GPU copy, and the ranges of it named and not yet taken,
/// in order, merged where they overlap or touch.
struct Second {
    cpu: rt::Buffer,
    place: Place,
    gpu: rt::Buffer,
    named: Vec<(u64, u64)>,
}

/// The CPU copies of the Managed buffers played with a second copy, and what they cost.
#[derive(Default)]
pub(super) struct Seconds {
    buffers: HashMap<u64, Second>,
    /// Released buffers with ranges named and not yet taken, by object, while a command buffer not
    /// yet committed whose encoders named the buffer, or a texture over it, may still take them.
    leaving: HashMap<u64, Second>,
    /// The textures over buffers with a second copy, and the views of them: each one's buffer.
    overs: HashMap<u64, u64>,
    /// The buffers with a second copy the encoders of each command buffer not yet committed
    /// named, themselves or through a texture over one.
    users: HashMap<u64, HashSet<u64>>,
    /// The buffers made with a second copy, and their bytes.
    made: u64,
    made_bytes: u64,
    /// The ranges copied into the GPU's copies at commits, and their bytes.
    copies: u64,
    copied_bytes: u64,
    /// The named ranges widened to whole 4-byte words for the copy (a blit copies whole words).
    widened: u64,
    /// The bytes of named ranges past a buffer's last whole word, which no blit reaches.
    uncopied_bytes: u64,
    /// The Managed buffers a two-copy stream places in a block of its own, played as one copy:
    /// the stream's addresses in the block are the buffer's, so it has no second copy.
    pub(super) in_block: u64,
}

/// What a commit copies: each buffer's CPU copy, its GPU copy, and its ranges, in whole words.
pub(super) struct Named {
    pub(super) cpu: rt::Buffer,
    pub(super) gpu: rt::Buffer,
    pub(super) ranges: Vec<(u64, u64)>,
}

impl Seconds {
    /// The buffers of the runtime's the CPU copies hold that the stream's live buffers do not: each
    /// live buffer's CPU copy, and both copies of each released buffer whose named ranges a command
    /// buffer may still take.
    pub(super) fn held(&self) -> u64 {
        (self.buffers.len() + 2 * self.leaving.len()) as u64
    }

    /// Object `object`'s CPU copy `cpu`, in `place`, of its GPU copy `gpu`.
    pub(super) fn insert(&mut self, object: u64, cpu: rt::Buffer, place: Place, gpu: rt::Buffer) {
        self.made += 1;
        self.made_bytes += cpu.length();
        let named = Vec::new();
        let second = Second {
            cpu,
            place,
            gpu,
            named,
        };
        self.buffers.insert(object, second);
    }

    /// Object `object`'s CPU copy, where it has one.
    pub(super) fn cpu(&self, object: u64) -> Option<&rt::Buffer> {
        self.buffers.get(&object).map(|second| &second.cpu)
    }

    /// `start..end` of object `object` named for the first commit that names the buffer: false
    /// where it has no second copy.
    pub(super) fn name(&mut self, object: u64, start: u64, end: u64) -> bool {
        let Some(second) = self.buffers.get_mut(&object) else {
            return false;
        };
        if start < end {
            merge(&mut second.named, start, end);
        }
        true
    }

    /// Texture `texture` made over object `buffer`, or a view of texture `buffer`: an encoder that
    /// names it names the buffer, where that has a second copy.
    pub(super) fn over(&mut self, buffer: u64, texture: u64) {
        let under = match self.overs.get(&buffer) {
            Some(&under) => Some(under),
            None => self.buffers.contains_key(&buffer).then_some(buffer),
        };
        if let Some(under) = under {
            self.overs.insert(texture, under);
        }
    }

    /// The objects `named` that an encoder of `command_buffer` named: the buffers with a second
    /// copy among them, and the buffers of the textures over one, are its command buffer's to
    /// take at its commit.
    pub(super) fn used(&mut self, command_buffer: u64, named: &[u64]) {
        if self.buffers.is_empty() && self.leaving.is_empty() {
            return;
        }
        for id in named {
            let buffer = match self.overs.get(id) {
                Some(&buffer) => buffer,
                None if self.buffers.contains_key(id) => *id,
                None => continue,
            };
            self.users.entry(command_buffer).or_default().insert(buffer);
        }
    }

    /// Whether `command_buffer`'s commit has ranges to copy.
    pub(super) fn named(&self, command_buffer: u64) -> bool {
        let Some(used) = self.users.get(&command_buffer) else {
            return false;
        };
        let second = |id| self.buffers.get(id).or_else(|| self.leaving.get(id));
        (used.iter().filter_map(second)).any(|second| !second.named.is_empty())
    }

    /// The ranges named and not yet taken of the buffers `command_buffer`'s encoders named, taken,
    /// each widened to the whole 4-byte words inside its buffer, counted; and the places of the
    /// released buffers no command buffer or texture can take ranges of any more, for the commit
    /// to give back. Every other buffer's ranges stay named.
    pub(super) fn take(&mut self, command_buffer: u64) -> (Vec<Named>, Vec<Place>) {
        let mut out = Vec::new();
        let used = self.users.remove(&command_buffer).unwrap_or_default();
        for id in used {
            let Some(second) = self.buffers.get_mut(&id).or(self.leaving.get_mut(&id)) else {
                continue;
            };
            if second.named.is_empty() {
                continue;
            }
            let words_end = second.cpu.length() / 4 * 4;
            let mut ranges = Vec::new();
            for (start, end) in second.named.drain(..) {
                let (from, to) = (start / 4 * 4, end.next_multiple_of(4).min(words_end));
                if (from, to) != (start, end) {
                    self.widened += 1;
                }
                self.uncopied_bytes += end.saturating_sub(words_end.max(start));
                if from < to {
                    self.copies += 1;
                    self.copied_bytes += to - from;
                    ranges.push((from, to));
                }
            }
            if !ranges.is_empty() {
                let (cpu, gpu) = (second.cpu.clone(), second.gpu.clone());
                out.push(Named { cpu, gpu, ranges });
            }
        }
        (out, self.let_go())
    }

    /// `command_buffer` released uncommitted: it takes nothing, and the places of the released
    /// buffers only it could take ranges of go back.
    pub(super) fn ended(&mut self, command_buffer: u64) -> Vec<Place> {
        match self.users.remove(&command_buffer) {
            Some(_) => self.let_go(),
            None => Vec::new(),
        }
    }

    /// Object `object` released: a buffer's CPU copy's place where it has one and no range of it
    /// waits for a command buffer not yet committed that named it or for a texture over it
    /// (`take` gives the place back once nothing can take its ranges); a texture's hold on its
    /// buffer; and the places of the released buffers nothing can take ranges of any more.
    pub(super) fn remove(&mut self, object: u64) -> Vec<Place> {
        if self.overs.remove(&object).is_some() {
            return self.let_go();
        }
        let Some(second) = self.buffers.remove(&object) else {
            return Vec::new();
        };
        if second.named.is_empty() || !self.taken_by_any(object) {
            return vec![second.place];
        }
        self.leaving.insert(object, second);
        Vec::new()
    }

    /// Whether a command buffer not yet committed named `buffer`, or a texture over it lives.
    fn taken_by_any(&self, buffer: u64) -> bool {
        self.users.values().any(|used| used.contains(&buffer))
            || self.overs.values().any(|&under| under == buffer)
    }

    /// The places of the released buffers with no range left or none that anything can take,
    /// taken out.
    fn let_go(&mut self) -> Vec<Place> {
        if self.leaving.is_empty() {
            return Vec::new();
        }
        let gone: Vec<u64> = (self.leaving.iter())
            .filter(|(&id, second)| second.named.is_empty() || !self.taken_by_any(id))
            .map(|(&id, _)| id)
            .collect();
        let leaving = &mut self.leaving;
        (gone.into_iter())
            .filter_map(|id| leaving.remove(&id))
            .map(|second| second.place)
            .collect()
    }

    /// The report's line: so that a play with second copies is never read as a one-copy guest's.
    pub(super) fn line(&self) -> String {
        format!(
            "managed second copies {}: Managed buffers of a two-copy stream played with a second \
             copy of the player's own on this one-copy device ({} bytes each copy); {} ranges \
             ({} bytes) copied into the GPU's copies at commits; {} ranges widened to whole \
             words; {} bytes past a buffer's last whole word not copied; {} Managed buffers in \
             the stream's blocks played as one copy",
            self.made,
            self.made_bytes,
            self.copies,
            self.copied_bytes,
            self.widened,
            self.uncopied_bytes,
            self.in_block
        )
    }
}

/// `start..end` into `ranges`, kept in order and merged where they overlap or touch.
pub(in crate::replay) fn merge(ranges: &mut Vec<(u64, u64)>, start: u64, end: u64) {
    let at = ranges.partition_point(|&(_, e)| e < start);
    let mut merged = (start, end);
    while at < ranges.len() && ranges[at].0 <= merged.1 {
        let (s, e) = ranges.remove(at);
        merged = (merged.0.min(s), merged.1.max(e));
    }
    ranges.insert(at, merged);
}
