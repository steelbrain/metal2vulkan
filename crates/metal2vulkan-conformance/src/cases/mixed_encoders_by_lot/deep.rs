//! Depths and stencils: a pass's attachment, what a draw is tested by, and what that leaves.

use super::super::by_lot::{compares, stencil_left, Lot};
use super::held::{Held, Texel};
use super::lot::an_action;
use super::{Bound, Image, BOTH, DEPTH, SLICES, STENCIL};
use crate::values::LoadAction;
use metal2vulkan::metal::state::{DepthStencilDescriptor, StencilDescriptor};
use metal2vulkan::metal::{CompareFunction, PixelFormat, StencilOperation};

/// The nearest depth and the farthest are 0 and this many 64ths.
pub(super) const FAR: u32 = 64;
/// The masks a stencil is read and written through.
const MASKS: [u32; 4] = [0xff, 0xff, 0x0f, 0xa5];

/// What a pass does with one plane of its depth and stencil attachment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Kept {
    pub(super) load: LoadAction,
    pub(super) clear: u32,
    pub(super) stored: bool,
}

/// A pass's depth attachment, and the stencil one beside it where the texture has both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Deep {
    pub(super) into: Bound,
    pub(super) depth: Kept,
    pub(super) stencil: Option<Kept>,
}

/// What a draw is tested by: the depth it lies at, in 64ths, the state and the stencil reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Tests {
    pub(super) at: u32,
    pub(super) state: DepthStencilDescriptor,
    pub(super) reference: u32,
}

/// The formats of a pipeline's depth and stencil attachments over a texture.
pub(super) fn formats(texture: usize) -> [Option<PixelFormat>; 2] {
    match texture {
        DEPTH => [Some(PixelFormat::Depth32Float), None],
        _ => [Some(PixelFormat::Depth32FloatStencil8); 2],
    }
}

/// The stencil beside the depths of `image`.
pub(super) fn beside(image: Image) -> Image {
    Image {
        texture: STENCIL,
        ..image
    }
}

impl Deep {
    /// An attachment of `level`, where a stencil has the first alone.
    pub(super) fn drawn(lot: &mut Lot, level: u32) -> Self {
        let both = level == 0 && lot.one_in(2);
        let mut kept = |clear| Kept {
            load: an_action(lot),
            clear: lot.below(clear),
            stored: !lot.one_in(8),
        };
        let (depth, stencil) = (kept(FAR + 1), both.then(|| kept(256)));
        Self {
            into: Bound {
                image: Image {
                    texture: if both { BOTH } else { DEPTH },
                    level,
                    slice: lot.below(SLICES),
                },
                viewed: lot.one_in(2),
            },
            depth,
            stencil,
        }
    }

    /// Its planes, and what the pass does with each.
    pub(super) fn planes(&self) -> impl Iterator<Item = (Image, Kept)> {
        let stencil = self.stencil.map(|kept| (beside(self.into.image), kept));
        [Some((self.into.image, self.depth)), stencil]
            .into_iter()
            .flatten()
    }
}

impl Tests {
    /// Tests of a draw in a pass with a depth attachment and, where `stencil`, one of stencils: Metal
    /// takes no stencil test in a pass without one.
    pub(super) fn drawn(lot: &mut Lot, stencil: bool) -> Self {
        let mut face = StencilDescriptor::default();
        face.stencil_compare_function = a_comparison(lot);
        face.stencil_failure_operation = lot.of(StencilOperation::ALL);
        face.depth_failure_operation = lot.of(StencilOperation::ALL);
        face.depth_stencil_pass_operation = lot.of(StencilOperation::ALL);
        face.read_mask = lot.of(&MASKS);
        face.write_mask = lot.of(&MASKS);
        let mut state = DepthStencilDescriptor::default();
        state.depth_compare_function = a_comparison(lot);
        state.depth_write_enabled = !lot.one_in(3);
        if stencil {
            (state.front_face_stencil, state.back_face_stencil) = (face, face);
        }
        Self {
            at: lot.below(FAR + 1),
            state,
            reference: lot.below(256),
        }
    }

    /// Whether a draw under them may write a depth or a stencil.
    pub(super) fn may_write(&self) -> bool {
        self.state.depth_write_enabled
            || self.state.front_face_stencil != StencilDescriptor::default()
    }

    /// Whether a texel of the draw passes over `deep`'s texel `x`, `y`, and what that leaves there in
    /// `held`. None where what is undefined decides, which leaves both planes undefined.
    pub(super) fn meet(&self, held: &mut Held, deep: &Deep, x: u32, y: u32) -> Option<bool> {
        let image = deep.into.image;
        let depth = held.texel(image, x, y).map(|texel| texel[0]);
        let stencil = deep.stencil.map(|_| held.texel(beside(image), x, y));
        let decided = self.decided(depth, stencil.map(|texel| texel.map(|texel| texel[0])));
        let (passes, depth, stencil) = match decided {
            Some((passes, depth, stencil)) => (Some(passes), depth, stencil),
            None => (None, None, None),
        };
        let texel = |value: Option<u32>| -> Texel { value.map(|value| [value, 0, 0, 0]) };
        held.put(image, x, y, texel(depth));
        if deep.stencil.is_some() {
            held.put(beside(image), x, y, texel(stencil));
        }
        passes
    }

    /// Whether the draw passes over `depth` and, where there is one, `stencil`, and what each holds
    /// then.
    fn decided(
        &self,
        depth: Option<u32>,
        stencil: Option<Option<u32>>,
    ) -> Option<(bool, Option<u32>, Option<u32>)> {
        let face = &self.state.front_face_stencil;
        let compared = |compare: CompareFunction, new: u32, held: Option<u32>| match (compare, held)
        {
            (CompareFunction::Always, _) => Some(true),
            (CompareFunction::Never, _) => Some(false),
            (_, held) => Some(compares(compare, f64::from(new), f64::from(held?))),
        };
        let near = match stencil {
            Some(held) => compared(
                face.stencil_compare_function,
                self.reference & face.read_mask,
                held.map(|held| held & face.read_mask),
            )?,
            None => true,
        };
        let passes = near && compared(self.state.depth_compare_function, self.at, depth)?;
        let operation = match (near, passes) {
            (false, _) => face.stencil_failure_operation,
            (_, false) => face.depth_failure_operation,
            _ => face.depth_stencil_pass_operation,
        };
        let stencil = stencil.flatten();
        let left = stencil.map(|held| stencil_left(face, operation, held, self.reference));
        let depth = match passes && self.state.depth_write_enabled {
            true => Some(self.at),
            false => depth,
        };
        Some((passes, depth, left))
    }
}

fn a_comparison(lot: &mut Lot) -> CompareFunction {
    match lot.one_in(2) {
        true => CompareFunction::Always,
        false => lot.of(CompareFunction::ALL),
    }
}
