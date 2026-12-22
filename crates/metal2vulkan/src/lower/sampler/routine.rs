//! The sampling routines: the emulation a combined binding's sample shape takes, defined once in
//! the module and called by every sample of that shape with its plain data.
//!
//! **Why.** An emulation written at every sample site is compiled again at every site: the
//! consumer's CoreAnimation fragment `Xgc`, a linear filter emulated at each of its 256 sample
//! sites, was 246,000 instructions from 15,800 AIR instructions, about 574 instructions a sample
//! site; NVIDIA's driver compiled every copy, 13 to 26 s a pipeline on the RTX 5080. The same
//! emulation as one routine that 256 sites call, declared `DontInline`, made in 0.39 s on the RTX
//! 3090 where the 256 inlined copies took 10.2 s.
//!
//! **What a routine holds.** One per shape ([`Shape`]): [`Extended`], an extended-range texture's
//! sample (`extended`): the levels its mip filter reads, the filter's footprint and addressing,
//! the fetches and their decodes, the sums' calls, the border and the swizzle.
//!
//! The routine reads its binding's image and sampler variables and its slots' specialization
//! constants (the runtime sampler's word, the offset tests) itself, so no image handle crosses a
//! call, and a device's specialization folds its arithmetic as it folded each site's. The site
//! keeps the word's tests, the device's sample with its level, bias or gradients, and the texel's
//! conversion: no implicit level crosses a call, so every answer is the one the inline code gave.
//!
//! An extended-range sample's call passes its coordinate, the array layer and the level its mip
//! filter reads at (an explicit level, or the level of detail its site takes from derivatives or
//! gradients), and its constant texel offset, which the routine places on each lane, so the
//! samples at every offset call one routine; the site keeps the result's status word.
//!
//! A padded photo plane reached through a handle ([`Padded`]) passes its handle, the coordinate,
//! the sampler's word, the filter its level chooses, and any texel offset: the routine indexes the
//! unsigned image array itself, its access `NonUniform` there, so the handle crosses as a plain
//! integer and the many sites of a function lowered for such planes each add a call.
//!
//! **Not routines.** A heap image's other samples; a switch-at-use's shared emulation
//! (`sampler::shared_value`), which runs once already; a gather's fetches; and the bicubic filter's
//! site code.
//!
//! **The call's control.** A sampling routine is a kept routine (`ModuleBuilder::kept_routine`),
//! declared `DontInline` on every device: a driver that honours the control (NVIDIA's) compiles
//! it once, and Mesa's drivers inline every function whatever it states, so there the module is
//! smaller and the pipeline the same.
//!
//! **Census**. An extended-range sample's routine is counted once per shape the plan notes
//! ([`note_extended`], `sampler::routine_words`), under `sampler.extended_range.routine`
//! (`extended::Sample::words` its site's).

use std::collections::HashMap;

use crate::metal::format::ExtendedRange;
use crate::spirv::ids::{FuncId, TypeId};

use super::bicubic::Bicubic;
use super::extended;
use super::SamplerPlan;

/// The estimated words a routine adds besides its body: `OpFunction`, its parameters, the entry
/// label, the return, and `OpFunctionEnd`.
pub const ROUTINE_WORDS: u32 = 48;

/// The estimated words a sample spends at its site on a routine's call: the call with its
/// arguments, and the arm's label and branch.
pub const CALL_WORDS: u32 = 32;

/// The shape of a sampling routine (module docs): what its body depends on, besides its call's
/// argument types.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Shape {
    /// An extended-range texture's sample (`extended`).
    Extended(Box<Extended>),
    /// A padded photo plane's sample or gather through a handle.
    Padded(Padded),
}

impl Shape {
    /// The census name of the shape's routines.
    pub fn census_name(&self) -> &'static str {
        match self {
            Shape::Extended(_) => "sampler.extended_range.routine",
            Shape::Padded(_) => "sampler.padded_plane.routine",
        }
    }

    /// An upper estimate of the routine's words: its body's, which the site counted previously, and
    /// the function's own.
    pub fn words(&self) -> u32 {
        match self {
            Shape::Extended(e) => e.words + ROUTINE_WORDS,
            Shape::Padded(r) => extended::padded_words(*r) + ROUTINE_WORDS,
        }
    }
}

/// An extended-range texture's sample (`extended::Sample`) without the operands its call passes:
/// its coordinate, layer and the level its mip filter reads at.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Extended {
    /// The texture slot, whose variant binds [`form`](Self::form).
    pub texture: u32,
    /// The extended-range form the slot's texels are decoded from.
    pub form: ExtendedRange,
    /// The sampler's state the sample follows.
    pub state: extended::State,
    /// Metal's bicubic filter of the decoded texels, where the sampler's state is cubic.
    pub cubic: Option<Bicubic>,
    /// A gather of this component instead of a sample.
    pub gather: Option<u32>,
    /// The lanes of the sample's constant texel offset, which the call passes, where it has one.
    pub offset: Option<u8>,
    /// A 3D texture: the sample reads three plane axes.
    pub volume: bool,
    /// The sample reads an array's layer, which the call passes.
    pub layer: bool,
    /// The mip filter the level is read by; a level the call passes but at the base level.
    pub level: extended::Mip,
    /// The result is `half`, else `float`.
    pub half: bool,
    /// The census words of the routine's body (`extended::Sample::body_words`).
    pub words: u32,
}

impl Extended {
    /// The routine extended-range sample `e` calls.
    pub(super) fn of(e: &extended::Sample) -> Extended {
        Extended {
            texture: e.texture,
            form: e.form,
            state: e.state.clone(),
            cubic: e.cubic.clone(),
            gather: e.gather,
            offset: e.offset.as_ref().map(|o| o.len() as u8),
            volume: e.volume,
            layer: e.layer.is_some(),
            level: e.level.mip(),
            half: e.half,
            words: e.body_words(),
        }
    }

    /// The plane axes the sample reads: a 2D texture's two, a 3D texture's three.
    pub(super) fn axes(&self) -> usize {
        match self.volume {
            true => 3,
            false => extended::AXES,
        }
    }
}

/// The texels a sample or gather of a padded plane reads through a handle
/// (`LoweringInputs::padded_handles`), by its operation and its sampler's filters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PlaneTaps {
    /// A gather of this component: the four texels of the linear footprint.
    Gather(u32),
    /// One texel: a pixel fetch, or a constexpr sampler's nearest filters.
    Nearest,
    /// The linear footprint: a constexpr sampler's linear filters.
    Linear,
    /// Either, as the call's `bool` says: a sampler read in the function, or a constexpr one that
    /// minifies and magnifies with different filters.
    Either,
}

/// A padded plane's sample or gather through a handle, without the operands its call passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Padded {
    pub taps: PlaneTaps,
    /// The result is `half`, else `float`.
    pub half: bool,
    /// The call passes a texel offset.
    pub offset: bool,
}

/// Note the routine of extended-range sample `e` in `plan`, its shape once, for the census.
pub(super) fn note_extended(plan: &mut SamplerPlan, e: &extended::Sample) {
    note(plan, Shape::Extended(Box::new(Extended::of(e))));
}

/// Count each distinct routine body once.
pub(super) fn note(plan: &mut SamplerPlan, shape: Shape) {
    if !plan.routines.contains(&shape) {
        plan.routines.push(shape);
    }
}

/// The sampling routines one function's emission has defined, by shape and by the types of their
/// call's arguments: each defined at its first call.
#[derive(Debug, Default)]
pub(crate) struct Routines {
    defined: HashMap<(Shape, Vec<TypeId>), FuncId>,
}

impl Routines {
    /// The routine of `shape` taking arguments of `args`' types, where defined.
    pub(super) fn get(&self, shape: &Shape, args: &[TypeId]) -> Option<FuncId> {
        self.defined.get(&(shape.clone(), args.to_vec())).copied()
    }

    /// Record `f` as the routine of `shape` taking arguments of `args`' types.
    pub(super) fn insert(&mut self, shape: Shape, args: Vec<TypeId>, f: FuncId) {
        self.defined.insert((shape, args), f);
    }
}
