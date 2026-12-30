//! The tables in memory a step finds what it reads and writes in, and what its encoder says of the
//! resources there.

use super::*;
use crate::case::ArgumentSlot;

/// Where the shader's `Things` holds each kind of what a step reads, and of what it writes: images
/// alone of codes and floats, and of words, textures whole of the same two kinds, and buffers.
const READ: [usize; 5] = [0, 14, 20, 22, 46];
const WRITTEN: [usize; 5] = [23, 37, 43, 45, 50];
/// Its places, of eight bytes each.
const PLACES: usize = 54;

/// The tables of a row, and those of the encoder at hand.
#[derive(Default)]
pub(super) struct Things {
    /// Those the command buffers so far are through with, and those they may still read.
    free: Vec<Handle>,
    used: Vec<Handle>,
    /// The tables of the encoder at hand, and what each holds.
    tables: Vec<(Handle, Vec<ArgumentSlot>)>,
    /// How its steps use the resources there, and what it has not said of them yet.
    uses: Vec<(PassResource, u64)>,
    unsaid: Vec<(PassResource, u64)>,
}

impl Things {
    /// The command buffers so far are through: the host may write the tables they read.
    pub(super) fn through(&mut self) {
        self.free.append(&mut self.used);
    }

    /// A step uses `resource`.
    fn uses(&mut self, resource: PassResource, usage: u64) {
        let of = |held: &&mut (PassResource, u64)| held.0 == resource;
        let all = match self.uses.iter_mut().find(of) {
            Some((_, held)) if *held & usage == usage => return,
            Some((_, held)) => {
                *held |= usage;
                *held
            }
            None => {
                self.uses.push((resource, usage));
                usage
            }
        };
        match self.unsaid.iter_mut().find(of) {
            Some((_, held)) => *held = all,
            None => self.unsaid.push((resource, all)),
        }
    }

    /// What the encoder says now of how its steps use the resources: all it has not said yet, or
    /// nothing where it says it `later`.
    pub(super) fn says(&mut self, later: bool) -> impl Iterator<Item = (PassResource, u64)> {
        let unsaid = match later {
            true => 0,
            false => self.unsaid.len(),
        };
        self.unsaid.drain(..unsaid).collect::<Vec<_>>().into_iter()
    }

    /// The tables of the encoder at hand as the host writes them, once its steps are known.
    pub(super) fn written(&mut self) -> impl Iterator<Item = RenderWork> + '_ {
        self.uses.clear();
        (self.tables.drain(..)).map(|(buffer, slots)| RenderWork::WriteArguments { buffer, slots })
    }
}

impl Table {
    /// Another table of the encoder at hand, of those no command buffer may still read. They are
    /// shared and managed by turns.
    pub(super) fn begins_things(&mut self, b: &mut Bench<'_>) -> Result<Handle, Abort> {
        let things = &mut self.things;
        let made = things.free.len() + things.used.len();
        let table = match things.free.pop() {
            Some(table) => table,
            None => match made % 2 {
                0 => b.buffer(&[0; 8 * PLACES])?,
                _ => b.managed(&[0; 8 * PLACES])?,
            },
        };
        things.used.push(table);
        let empty = vec![ArgumentSlot::Plain(0); PLACES];
        things.tables.push((table, empty));
        Ok(table)
    }

    /// Puts what a step reads, and what it writes, in the encoder's one table, or in one of the
    /// step's own: that table, and as the bytes behind the shader's `Step` their places there, each
    /// among those of its kind.
    pub(super) fn finds(
        &mut self,
        b: &mut Bench<'_>,
        one: bool,
        (from, into): (At, Option<At>),
    ) -> Result<(Handle, Vec<u8>), Abort> {
        if !one {
            self.begins_things(b)?;
        }
        let mut bytes = Vec::new();
        for (at, firsts, usage) in [(Some(from), READ, USAGE_READ), (into, WRITTEN, USAGE_WRITE)] {
            let mut index = 0;
            if let Some((at, resource)) = at.and_then(|at| Some((at, self.resource(at)?))) {
                let (kind, place) = self.place(at);
                let slot = match resource {
                    PassResource::Buffer(buffer) => ArgumentSlot::Address { buffer, offset: 0 },
                    PassResource::Texture(texture) => ArgumentSlot::Texture(texture),
                    PassResource::Commands(_) => unreachable!("no step reads commands"),
                };
                let (_, slots) = self.things.tables.last_mut().expect("a table begun");
                slots[firsts[kind] + place] = slot;
                self.things.uses(resource, usage);
                index = place as u32;
            }
            bytes.extend(index.to_le_bytes());
        }
        let (table, _) = self.things.tables.last().expect("a table begun");
        Ok((*table, bytes))
    }

    /// The kind of `at` among [`READ`]'s, and its place among those of the kind.
    fn place(&self, at: At) -> (usize, usize) {
        let bound = match at {
            At::Words(buffer, _) => return (4, buffer),
            At::Texels(bound) => bound,
            _ => unreachable!("a table holds images and buffers"),
        };
        let words = |image: Image| image.format() == 2;
        match (bound.viewed, words(bound.image)) {
            (false, false) => (2, bound.image.texture),
            (false, true) => (3, 0),
            (true, of) => {
                let mut alike = images(self.kinds).into_iter().filter(|&i| words(i) == of);
                let place = alike.position(|image| image == bound.image);
                (usize::from(of), place.expect("an image of the row"))
            }
        }
    }
}
