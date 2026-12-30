//! The encoders' argument tables: what each buffer, texture and sampler slot of a function holds,
//! their objects borrowed from what the command buffer keeps (`crate::kept`). A render encoder
//! holds one table for each of its functions and a compute encoder uses the first, in one
//! allocation that goes from an encoder to the next.

use crate::away;
use crate::buffer::{Buffer, BufferInner, BufferObject};
use crate::command::Building;
use crate::encoder::{bounds, BUFFER_SLOTS, SAMPLER_SLOTS, TEXTURE_SLOTS};
use crate::error::{Error, Refusal};
use crate::index_tables::{IndexTable, IndexTables};
use crate::kept::{Handle, Lent};
use crate::over;
use crate::pipeline::FieldValue;
use crate::render::TABLES;
use crate::ring::Placed;
use crate::sampler::SamplerState;
use crate::texture::{Texture, TextureInner, TextureObject};
use metal2vulkan::metal::format::{integer_channels_word, BICUBIC_TEXELS_UNBOUND};
use std::sync::Arc;

/// What a buffer slot holds. A binding carries the stride its call bound it with, the
/// `attributeStride` (0 for a plain bind, as plain Metal reads a vertex layout of
/// `MTLBufferLayoutStrideDynamic` bound so), which such a layout at the slot fetches at, a
/// kernel's `[[stage_in]]` layout by its low 32 bits (`FieldValue::StageInStride`).
#[derive(Clone, Default)]
pub(crate) enum Bound {
    #[default]
    Empty,
    Buffer {
        buffer: Lent<Buffer>,
        offset: u64,
        stride: u64,
    },
    /// A `set_bytes` or `set_*_bytes` copy in the parameter ring, its length, and its stride.
    Bytes(Placed, u32, u64),
}

impl Bound {
    /// The same, lent by `building`.
    ///
    /// # Safety
    ///
    /// As [`Building::lend_buffer`]: the slot is of an encoder of `building`'s command buffer.
    pub(crate) unsafe fn lent_by(&self, building: &mut Building) -> Bound {
        match self {
            Bound::Buffer {
                buffer,
                offset,
                stride,
            } => Bound::Buffer {
                // SAFETY: the caller's.
                buffer: unsafe { building.lend_buffer_object(buffer) },
                offset: *offset,
                stride: *stride,
            },
            other => other.clone(),
        }
    }
}

/// One function's argument tables: their objects borrowed from what the command buffer keeps
/// (`crate::kept`). A binding only replaces a slot. A copy borrows as they do, for as long as that
/// command buffer records.
#[derive(Clone)]
pub(crate) struct Tables {
    pub(crate) buffers: [Bound; BUFFER_SLOTS as usize],
    pub(crate) textures: [Option<Lent<Texture>>; TEXTURE_SLOTS as usize],
    pub(crate) samplers: [Option<Lent<SamplerState>>; SAMPLER_SLOTS as usize],
    /// The slots of each kind that may hold something, bit `i` slot `i`: every slot a binding
    /// filled since the last [`clear`](Self::clear), one unbound since among them.
    filled: Filled,
    /// The texture slots that hold a texture over a buffer in an image of its own
    /// (`crate::over`), bit `i` slot `i`.
    pub(crate) copied: u128,
    /// The texture slots that hold a texture whose image a draw or a dispatch that samples it
    /// moves from home first (`crate::away`), bit `i` slot `i`.
    pub(crate) samples_away: u128,
    /// The texture slots that hold a texture of `Memoryless` storage, bit `i` slot `i`: a draw
    /// or a dispatch whose function uses one fails its command buffer, as plain Metal's does.
    pub(crate) memoryless: u128,
    /// The texture slots that hold a texture a draw may have to ask more of than its ID, bit `i`
    /// slot `i`: one not known plain ([`TextureObject::plain`]), or of an image the encoder's pass
    /// renders. A new kind of texture is one until its maker says otherwise.
    pub(crate) odd: u128,
}

/// Sets bit `slot` of `slots` to `marked`.
fn mark(slots: &mut u128, slot: u32, marked: bool) {
    *slots = *slots & !(1 << slot) | u128::from(marked) << slot;
}

/// The slots of a function's [`Tables`] that may hold something.
#[derive(Clone, Copy, Default)]
struct Filled {
    buffers: u32,
    textures: u128,
    samplers: u16,
}

const _: () =
    assert!(BUFFER_SLOTS <= u32::BITS && TEXTURE_SLOTS <= u128::BITS && SAMPLER_SLOTS <= u16::BITS);

impl Default for Tables {
    /// Tables that bind nothing.
    fn default() -> Tables {
        Tables {
            buffers: [const { Bound::Empty }; BUFFER_SLOTS as usize],
            textures: [const { None }; TEXTURE_SLOTS as usize],
            samplers: [const { None }; SAMPLER_SLOTS as usize],
            filled: Filled::default(),
            copied: 0,
            samples_away: 0,
            memoryless: 0,
            odd: 0,
        }
    }
}

/// The argument tables of an encoder's functions, by function, in one allocation: from an
/// encoder of a command buffer to its next, and from a retired command buffer to the queue's next
/// (`crate::kept::ByKind::tables`), binding nothing between two encoders.
pub(crate) type ArgumentTables = Box<[Tables; TABLES]>;

/// What [`crate::kept::KEPT_BOUND`] counts of them.
const _: () = assert!(size_of::<[Tables; TABLES]>() <= 12 << 10);

impl Tables {
    /// Drops every binding, visiting the slots a binding filled alone.
    pub(crate) fn clear(&mut self) {
        let Filled {
            mut buffers,
            mut textures,
            mut samplers,
        } = self.filled;
        self.filled = Filled::default();
        while buffers != 0 {
            self.buffers[buffers.trailing_zeros() as usize] = Bound::Empty;
            buffers &= buffers - 1;
        }
        while textures != 0 {
            self.textures[textures.trailing_zeros() as usize] = None;
            textures &= textures - 1;
        }
        while samplers != 0 {
            self.samplers[samplers.trailing_zeros() as usize] = None;
            samplers &= samplers - 1;
        }
        self.copied = 0;
        self.samples_away = 0;
        self.memoryless = 0;
        self.odd = 0;
    }

    /// Binds what `from`, tables of an encoder of another recording, binds, lent by `building`:
    /// whether a slot of it holds bytes in the other recording's part of the ring.
    ///
    /// # Safety
    ///
    /// As [`Building::lend_buffer`]: the tables are of an encoder of `building`'s command buffer.
    pub(crate) unsafe fn carry(&mut self, from: &Tables, building: &mut Building) -> bool {
        let Filled {
            mut buffers,
            mut textures,
            mut samplers,
        } = from.filled;
        let mut bytes = false;
        while buffers != 0 {
            let slot = buffers.trailing_zeros() as usize;
            buffers &= buffers - 1;
            let bound = &from.buffers[slot];
            if matches!(bound, Bound::Empty) {
                continue;
            }
            bytes |= matches!(bound, Bound::Bytes(..));
            // SAFETY: the caller's.
            self.set_buffer(slot, unsafe { bound.lent_by(building) });
        }
        while textures != 0 {
            let slot = textures.trailing_zeros();
            textures &= textures - 1;
            if let Some(texture) = &from.textures[slot as usize] {
                // SAFETY: the caller's.
                let lent = unsafe { building.lend_texture_object(texture) };
                self.set_texture(slot, Some(lent), true);
            }
        }
        while samplers != 0 {
            let slot = samplers.trailing_zeros();
            samplers &= samplers - 1;
            if let Some(sampler) = &from.samplers[slot as usize] {
                // SAFETY: the caller's.
                let lent = unsafe { building.gpu_kept().samplers.keep_object(sampler) };
                self.set_sampler(slot, Some(lent));
            }
        }
        bytes
    }

    /// For the tests: the slots marked [`odd`](Self::odd).
    #[cfg(test)]
    pub(crate) fn odd_for_test(&self) -> u128 {
        self.odd
    }

    /// For the tests: the slots that hold something.
    #[cfg(test)]
    pub(crate) fn bound(&self) -> usize {
        let buffers = (self.buffers.iter()).filter(|slot| !matches!(slot, Bound::Empty));
        buffers.count()
            + self.textures.iter().flatten().count()
            + self.samplers.iter().flatten().count()
    }

    /// Fills buffer slot `slot` with `bound`.
    pub(crate) fn set_buffer(&mut self, slot: usize, bound: Bound) {
        self.filled.buffers |= 1 << slot;
        self.buffers[slot] = bound;
    }

    /// The slots that hold a buffer, each with it: a step for each slot a binding filled.
    pub(crate) fn buffers_bound(&self) -> impl Iterator<Item = (u32, &Arc<BufferInner>)> {
        let mut filled = self.filled.buffers;
        let mut slots = std::iter::from_fn(move || {
            let slot = filled.trailing_zeros();
            filled &= filled.wrapping_sub(1);
            (slot < BUFFER_SLOTS).then_some(slot)
        });
        std::iter::from_fn(move || slots.find_map(|slot| Some((slot, self.buffer(slot)?))))
    }

    /// Binds `sampler` at `slot`.
    pub(crate) fn set_sampler(&mut self, slot: u32, sampler: Option<Lent<SamplerState>>) {
        self.filled.samplers |= 1 << slot;
        self.samplers[slot as usize] = sampler;
    }

    /// `setSamplerState:atIndex:` at slot `index`, with `lodMinClamp:lodMaxClamp:` of `clamps` where
    /// it is `Some`: `sampler`, or its variant of those clamps, kept by the command buffer of
    /// `building`, which the tables' encoder records into and ends before. The resource ID the slot
    /// then pushes, 0 for none; `None` where the slot holds that sampler already, nothing changed.
    ///
    /// Err, binding nothing: [`Refusal::SamplerArgumentIndex`]; [`Refusal::OtherDevice`]; as
    /// [`Building::lend_clamped_sampler`].
    #[inline(always)]
    pub(crate) fn bind_sampler(
        &mut self,
        building: &mut Building,
        index: u32,
        sampler: Option<&SamplerState>,
        clamps: Option<(f32, f32)>,
    ) -> Result<Option<u64>, Error> {
        if index >= SAMPLER_SLOTS {
            return Err(Error::Refused(Refusal::SamplerArgumentIndex { index }));
        }
        let holds = (self.samplers[index as usize].as_ref()).map(Lent::address);
        if clamps.is_none() && holds == sampler.map(Handle::address) {
            return Ok(None);
        }
        let lent = match sampler {
            Some(sampler) => {
                if !sampler.is_of(building.device.core()) {
                    return Err(Error::Refused(Refusal::OtherDevice));
                }
                // SAFETY: the slot holds the borrow, and the tables' encoder ends before its
                // command buffer commits.
                Some(match clamps {
                    None => unsafe { building.lend_sampler(sampler) },
                    Some((lo, hi)) => unsafe { building.lend_clamped_sampler(sampler, lo, hi) }?,
                })
            }
            None => None,
        };
        if holds == lent.as_ref().map(Lent::address) {
            return Ok(None);
        }
        let id = (lent.as_deref()).map_or(0, |sampler| sampler.gpu_resource_id().to_bits());
        self.set_sampler(index, lent);
        Ok(Some(id))
    }

    /// Binds `texture` at `slot`, marking the slot in each mask of the tables whose kind it is of,
    /// and in [`odd`](Self::odd) where it is `odd`; one that is not, in place of one that is not,
    /// is asked none of it.
    pub(crate) fn set_texture(&mut self, slot: u32, texture: Option<Lent<Texture>>, odd: bool) {
        if !odd && !self.is_odd(slot) {
            return self.replace_plain(slot, texture);
        }
        self.filled.textures |= 1 << slot;
        let bound = texture.as_deref();
        mark(&mut self.copied, slot, bound.is_some_and(over::copied));
        mark(&mut self.samples_away, slot, bound.is_some_and(away::moves));
        let memoryless = bound.is_some_and(|texture| texture.memoryless());
        mark(&mut self.memoryless, slot, memoryless);
        mark(&mut self.odd, slot, odd);
        self.textures[slot as usize] = texture;
    }

    /// Binds `texture` at `slot`: neither it nor what the slot holds is of a kind the tables mark
    /// ([`odd`](Self::odd)).
    pub(crate) fn replace_plain(&mut self, slot: u32, texture: Option<Lent<Texture>>) {
        let held = &mut self.textures[slot as usize];
        if held.is_none() {
            self.filled.textures |= 1 << slot;
        }
        *held = texture;
    }

    /// Whether `slot` is marked [`odd`](Self::odd).
    pub(crate) fn is_odd(&self, slot: u32) -> bool {
        self.odd != 0 && self.odd >> slot & 1 == 1
    }

    /// The buffer bound at `slot`, where a buffer is.
    pub(crate) fn buffer(&self, slot: u32) -> Option<&Arc<BufferInner>> {
        match self.buffers.get(slot as usize) {
            Some(Bound::Buffer { buffer, .. }) => Some(buffer),
            _ => None,
        }
    }

    /// The stride buffer slot `slot`'s binding carries, 0 where nothing is bound.
    pub(crate) fn stride(&self, slot: u32) -> u64 {
        match self.buffers.get(slot as usize) {
            Some(Bound::Buffer { stride, .. } | Bound::Bytes(_, _, stride)) => *stride,
            Some(Bound::Empty) | None => 0,
        }
    }

    /// The texture bound at `slot`, where one is.
    pub(crate) fn texture(&self, slot: u32) -> Option<&Arc<TextureInner>> {
        self.textures.get(slot as usize)?.as_deref()
    }

    /// The address of buffer slot `slot`: the buffer's plus its offset, or the bytes' copy; `nil`
    /// where none is bound.
    pub(crate) fn address(&self, slot: u32, nil: u64) -> u64 {
        match self.buffers.get(slot as usize) {
            Some(Bound::Buffer { buffer, offset, .. }) => {
                buffer.gpu_address().wrapping_add(*offset)
            }
            Some(Bound::Bytes(placed, ..)) => placed.address,
            Some(Bound::Empty) | None => nil,
        }
    }

    /// Buffer slot `slot`'s bounds (`FieldValue::BufferBounds`): its buffer's bytes before the
    /// bind offset and its length; 0 and the bytes' length for a copy, 0 and 0 where none is
    /// bound.
    // Inlined: as `OffsetLayout::uses`.
    #[inline(always)]
    pub(crate) fn bounds(&self, slot: u32) -> [u8; 8] {
        match self.buffers.get(slot as usize) {
            Some(Bound::Buffer { buffer, offset, .. }) => bounds(buffer.length(), *offset),
            Some(Bound::Bytes(_, length, _)) => bounds(u64::from(*length), 0),
            Some(Bound::Empty) | None => [0; 8],
        }
    }
    /// The resource ID sampler slot `slot` pushes: its state's, 0 where none is bound.
    pub(crate) fn sampler_id(&self, slot: u32) -> u64 {
        match self.samplers.get(slot as usize) {
            Some(Some(sampler)) => sampler.gpu_resource_id().to_bits(),
            _ => 0,
        }
    }

    /// The channel widths an integer write through texture slot `slot` saturates to
    /// (`FieldValue::IntegerChannels`), 0 where nothing is bound.
    pub(crate) fn integer_channels(&self, slot: u32) -> u32 {
        (self.texture(slot)).map_or(0, |t| integer_channels_word(t.descriptor().pixel_format))
    }

    /// The word of a bicubic sample of texture slot `slot` (`FieldValue::BicubicTexels`): a texture
    /// of no bicubic treatment was refused at the draw's or dispatch's checks.
    pub(crate) fn bicubic_texels(&self, slot: u32) -> u32 {
        (self.texture(slot).and_then(|t| t.bicubic_texels())).unwrap_or(BICUBIC_TEXELS_UNBOUND)
    }

    /// The levels of the texture at slot `slot`, 0 where nothing is bound.
    pub(crate) fn level_count(&self, slot: u32) -> u32 {
        self.texture(slot).map_or(0, |t| t.level_count())
    }

    /// The size word of the texture at slot `slot` (`FieldValue::TextureSize`), 0 where nothing is
    /// bound.
    pub(crate) fn texture_size(&self, slot: u32) -> u32 {
        self.texture(slot).map_or(0, |t| t.size_word())
    }

    /// The first of the level elements of the texture at slot `slot`, 0 where nothing is bound: a
    /// texture of several levels holds its run, which the draw's or dispatch's checks took. `read`
    /// where the function reads the slot as storage.
    pub(crate) fn level_base(&self, slot: u32, read: bool) -> u32 {
        self.texture(slot).map_or(0, |t| t.level_base(read))
    }

    /// The first element of the run of 64-bit views of the texture at `slot`
    /// ([`TextureObject::word_base`]), 0 where none is.
    pub(crate) fn word_base(&self, slot: u32) -> u32 {
        self.texture(slot).map_or(0, |t| t.word_base())
    }

    /// The memory of the texture buffer at `slot` ([`TextureObject::texel_memory`]), zeros where
    /// none is.
    pub(crate) fn texel_memory(&self, slot: u32) -> [u32; 4] {
        self.texture(slot).map_or([0; 4], |t| t.texel_memory())
    }

    /// Writes `value` at the start of `bytes`, where it is one of those that few functions read: the
    /// address of a table of the device (`named`), a texture's run of level elements (`read` says
    /// whether the function reads a slot as storage), or a texture buffer's memory.
    ///
    /// Out of line: a launch that pushes none of them pays nothing for them.
    #[inline(never)]
    pub(crate) fn write_seldom(
        &self,
        named: &IndexTables,
        value: FieldValue,
        read: impl Fn(u32) -> bool,
        bytes: &mut [u8],
    ) {
        let table = |which| {
            let at = named.at(which);
            [at as u32, (at >> 32) as u32, 0, 0]
        };
        let (words, len) = match value {
            FieldValue::TexelSwizzles => (table(IndexTable::TexelSwizzles), 2),
            FieldValue::HandleLevels => (table(IndexTable::HandleLevels), 2),
            FieldValue::HandleWords => (table(IndexTable::HandleWords), 2),
            FieldValue::TextureLevelBase(slot) => ([self.level_base(slot, read(slot)), 0, 0, 0], 1),
            FieldValue::TextureWordBase(slot) => ([self.word_base(slot), 0, 0, 0], 1),
            FieldValue::TexelBufferMemory(slot) => (self.texel_memory(slot), 4),
            _ => {
                debug_assert!(false, "a field another arm writes");
                ([0; 4], 0)
            }
        };
        let places = bytes.as_chunks_mut::<4>().0.iter_mut();
        for (to, word) in places.zip(words).take(len) {
            *to = word.to_le_bytes();
        }
    }
}
