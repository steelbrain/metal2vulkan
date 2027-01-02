//! The device's compiled pipelines by their content ([`KernelKey`]), compute and render alike in
//! one map: every pipeline state of one content shares one translation, its shader modules and
//! their `VkPipeline`s, and a state of a content the map holds costs a lookup. The map holds at
//! most [`KERNEL_ENTRIES`], forgetting the least recently used past it. It bounds what it holds,
//! not what lives: a state keeps the content it took, which goes once its last state and the map
//! have let it go. The translator's keys name their kind (`compute` or `render`), so a key of
//! one kind never meets a content of the other.

use crate::counters::{Counters, Gauge, Metric};
use crate::device::{lock, Core};
use crate::kept::Lent;
use crate::pipeline::Compiled;
use crate::program::{Lives, Program};
use crate::render::{Fold, RenderCompiled};
use crate::sampler::SamplerState;
use crate::texture::{AliasForm, TextureInner, TextureObject};
use metal2vulkan::cache::PipelineKey;
use metal2vulkan::metal::format::ExtendedRange;
use metal2vulkan::metal::resource_word::TextureWord;
use metal2vulkan::metal::sampler::SamplerWord;
use metal2vulkan::metal::TextureSwizzleChannels;
use metal2vulkan::pipeline::{
    LoweringInputs, SlotClass, SlotRef, Stage, StorageImageChoice, StorageImageClass,
    XrSrgbSamplers, XrSrgbState,
};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::Hash;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// The entries the map holds at most.
pub(crate) const KERNEL_ENTRIES: usize = 2048;

/// What a pipeline state compiles: the translator's key of its descriptor
/// (`Device::compute_pipeline_key`: the kernel's AIR and entry, its constant values, linked
/// functions and dynamic libraries, its lowering inputs, the descriptor's fields that change the
/// compile, the device's profile and the translator's semantics version; or
/// `Device::queried_render_descriptor_key`, every field of a render pipeline descriptor with its
/// functions keyed as a kernel is; neither key decodes a function); a compute descriptor's
/// `requiredThreadsPerThreadgroup`, which the state answers as its `maxTotalThreadsPerThreadgroup`
/// and the translator's key leaves out (`None` for a render pipeline); and what the content is
/// made for beside the descriptor ([`MadeFor`]).
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct KernelKey {
    pub(crate) pipeline: PipelineKey,
    pub(crate) required: Option<[u32; 3]>,
    pub(crate) made_for: MadeFor,
    /// The runtime lowers the kernel itself, from its function: false for one the consumer
    /// compiled, and for a render state's content, whose translator's key says it. The
    /// translator's key of a compute descriptor is one for a function and for that function
    /// compiled under the descriptor's inputs, but their contents differ: the runtime lowers its
    /// own under the device's inputs too (`Core::constant_views`), links its functions, and makes
    /// its variants for a grid of partial threadgroups or SIMD groups, which a compiled kernel has
    /// not.
    pub(crate) lowers: bool,
}

/// The colours of a pass a fragment function fetches through elements holding no 2D view, bit `i`
/// colour `i`: those of `arrays` through 2D array views (`LoweringInputs::arrayed_fetches`), and
/// those of `volumes`, whose depth planes the pass renders, through 3D views
/// (`LoweringInputs::volume_fetches`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct Layered {
    pub(crate) arrays: u8,
    pub(crate) volumes: u8,
}

impl Layered {
    /// None.
    pub(crate) const NONE: Layered = Layered {
        arrays: 0,
        volumes: 0,
    };

    /// `colors` of a mask, in order.
    pub(crate) fn colors(mask: u8) -> impl Iterator<Item = u32> {
        (0..8).filter(move |&color| mask >> color & 1 == 1)
    }
}

/// What a content is made for beside its state's descriptor: what a draw or a dispatch binds, the
/// pass it draws in, and the textures alive in its queue's program. Each field is the default for a content
/// made for nothing of its kind.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct MadeFor {
    /// The colours a render state's fragment function fetches through elements holding 2D array or
    /// 3D views, for a pass whose attachments of them are such textures
    /// (`RenderPipelineState::for_pass`).
    pub(crate) layered: Layered,
    /// The buffer slots bound at a multiple of 4 below their argument's alignment, each held to
    /// what its accesses need: bit `i` a kernel's or a vertex function's slot `i`, bit `32 + i` a
    /// fragment function's. A kernel's high half is the constant-space slots it reads through
    /// storage buffers, where no uniform range holds what is bound there.
    pub(crate) words: u64,
    /// The texture slots bound to a texture written through its storage alias, or read as storage
    /// through its swizzle.
    pub(crate) aliases: Aliases,
    /// The textures only a function lowered for them reads, where its draws or dispatches reach
    /// one.
    pub(crate) chroma: Chroma,
    /// What a render state's twin's vertex function folds of the viewport or fetches
    /// (`RenderPipelineState::folded`).
    pub(crate) fold: Fold,
    /// A kernel's slots that may take the rows of the texture bound there, one held as rows of its
    /// buffer, take them (`LoweringInputs::texture_rows`).
    pub(crate) rows: bool,
    /// The kernel runs commands of an indirect command buffer, whose records it reads
    /// (`LoweringInputs::indirect_records`).
    pub(crate) records: bool,
    /// The render state draws in a pass that sets its sample positions, where its fragment
    /// function, which interpolates at a sample, reads at the position the pass gives the sample
    /// (`LoweringInputs::placed_samples`).
    pub(crate) placed: bool,
}

impl MadeFor {
    /// `chroma` alone.
    pub(crate) fn of(chroma: Chroma) -> MadeFor {
        MadeFor {
            chroma,
            ..MadeFor::default()
        }
    }

    /// Whether it is what a state's own content is made for: nothing, but the map of
    /// extended-range textures, held or not ([`Chroma::own`]).
    pub(crate) fn is_own(&self) -> bool {
        !self.chroma.any() && *self == MadeFor::of(self.chroma)
    }
}

impl KernelKey {
    /// The key of the compute state `descriptor` makes on `core`'s device for `program`.
    pub(crate) fn compute(
        core: &Core,
        program: &Program,
        descriptor: &crate::ComputePipelineDescriptor,
    ) -> KernelKey {
        let lowers = matches!(descriptor.kernel, crate::StageSource::Function(_));
        KernelKey {
            pipeline: core.translator.compute_pipeline_key(descriptor),
            required: descriptor.required_threads_per_threadgroup,
            made_for: MadeFor::of(Chroma::own(program.extended(lowers))),
            lowers,
        }
    }
}

/// What a content lowers a function's texture slot under, for the texture bound there.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct SlotForm {
    pub(crate) slot: u32,
    /// The slot holds the texture through a view of its storage alias
    /// (`crate::texture::StorageAlias`), or its codes, converted so.
    pub(crate) alias: Option<AliasForm>,
    /// The function reads the slot as storage, and the texture through this swizzle
    /// (`LoweringInputs::storage_swizzles`).
    pub(crate) swizzle: Option<TextureSwizzleChannels>,
}

/// The texture slots a content's functions are lowered for the textures of, each with what its
/// variant lowers it under ([`SlotForm`]), by slot: the first a kernel's or a vertex function's,
/// the second a fragment function's (`LoweringInputs::storage_images`). Empty for every other
/// content.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct Aliases {
    pub(crate) slots: [Vec<SlotForm>; 2],
}

impl Aliases {
    /// Whether a content is made for it: some slot.
    pub(crate) fn any(&self) -> bool {
        self.slots.iter().any(|slots| !slots.is_empty())
    }

    /// `table`'s slot `slot`, where it is among them.
    fn at(&self, table: usize, slot: u32) -> Option<&SlotForm> {
        self.slots.get(table)?.iter().find(|form| form.slot == slot)
    }

    /// Whether `table`'s slot `slot` is held as its texture's storage alias or codes.
    pub(crate) fn holds(&self, table: usize, slot: u32) -> bool {
        self.at(table, slot)
            .is_some_and(|form| form.alias.is_some())
    }

    /// Whether `table`'s function reads its slot `slot` through its texture's swizzle.
    pub(crate) fn swizzles(&self, table: usize, slot: u32) -> bool {
        (self.at(table, slot)).is_some_and(|form| form.swizzle.is_some())
    }

    /// What `form` answers of each of `table`'s slots, by `stage`'s function's slot.
    fn each<T>(
        &self,
        table: usize,
        stage: Stage,
        form: impl Fn(&SlotForm) -> Option<T>,
    ) -> BTreeMap<SlotRef, T> {
        (self.slots.get(table).into_iter().flatten())
            .filter_map(|slot| Some((texture_slot(stage, slot.slot), form(slot)?)))
            .collect()
    }

    /// The storage choices of `table`'s slots, for `stage`'s function
    /// (`LoweringInputs::storage_images`): each [`AliasForm::Choice`]'s, and for each
    /// [`AliasForm::Codes`] the raw format's own, declared with its format.
    pub(crate) fn choices(
        &self,
        table: usize,
        stage: Stage,
    ) -> BTreeMap<SlotRef, StorageImageChoice> {
        self.each(table, stage, |form| {
            Some(match form.alias? {
                AliasForm::Choice(choice) => choice,
                AliasForm::Codes(codes) => {
                    StorageImageChoice::new(codes.raw_format(), StorageImageClass::Identity)
                }
            })
        })
    }

    /// The raw forms of `table`'s slots of [`AliasForm::Codes`], for `stage`'s function
    /// (`LoweringInputs::extended_range`).
    pub(crate) fn codes(&self, table: usize, stage: Stage) -> BTreeMap<SlotRef, ExtendedRange> {
        self.each(table, stage, |form| match form.alias? {
            AliasForm::Codes(codes) => Some(codes),
            AliasForm::Choice(_) => None,
        })
    }

    /// The swizzles of `table`'s slots, for `stage`'s function
    /// (`LoweringInputs::storage_swizzles`).
    pub(crate) fn storage_swizzles(
        &self,
        table: usize,
        stage: Stage,
    ) -> BTreeMap<SlotRef, TextureSwizzleChannels> {
        self.each(table, stage, |form| form.swizzle)
    }
}

/// `stage`'s texture slot `index`.
fn texture_slot(stage: Stage, index: u32) -> SlotRef {
    SlotRef {
        stage,
        class: SlotClass::Texture,
        index,
    }
}

/// Where a content's functions read a texture that only a function lowered for it reads as
/// Metal's texels. Of `GBGR422` or `BGRG422`, which such a function decodes: `slots`' texture
/// slots bound to one, bit `i` slot `i`, the first a kernel's or a vertex function's and the
/// second a fragment function's (`LoweringInputs::chroma_pairs`). Of a format Metal holds in two
/// planes, whose second plane is its element of set 2: `planes`' texture slots bound to one, by
/// the same bits (`LoweringInputs::two_plane_slots`). Of `BGR10_XR_sRGB` or `BGRA10_XR_sRGB`, whose colours such a
/// function takes through the sRGB transfer: the texture slots bound to one are in both `slots`
/// and `planes`, since a slot holds one texture and none is of two of the kinds
/// (`LoweringInputs::xr_srgb_slots`). `kinds` holds the rest of it ([`Kinds`]).
/// [`pairs`](Self::pairs), [`second_planes`](Self::second_planes) and [`srgb`](Self::srgb) take a
/// function's slots of each kind apart. A content made
/// for a 4:2:2 texture is counted ([`Metric::ChromaContents`]) and each draw or dispatch of one
/// too ([`Metric::ChromaLaunches`]); one made for a texture held in two planes likewise
/// ([`Metric::TwoPlaneContents`], [`Metric::TwoPlaneLaunches`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct Chroma {
    pub(crate) slots: [u128; 2],
    pub(crate) planes: [u128; 2],
    pub(crate) kinds: Kinds,
}

/// What a state's functions may reach through a handle (an argument buffer's texture, a resource
/// ID), as their interface says, and only a content lowered for it reads or writes as Metal does.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Handles {
    /// Read a `float` colour texture (`PipelineInterface::handle_float_images`).
    pub(crate) reads: bool,
    /// Write one (`PipelineInterface::handle_float_writes`).
    pub(crate) writes: bool,
    /// Read a texture buffer, applying no swizzle (`PipelineInterface::handle_texel_reads`).
    pub(crate) texels: bool,
    /// Sample a colour texture through a sampler there (`PipelineInterface::handle_samplers`).
    pub(crate) samplers: bool,
    /// Whether a sampler they sample through at a slot, or a constexpr one, may read a border: what
    /// the encoder last found ([`Handles::borders`]), true until it looks.
    pub(crate) border: bool,
}

impl Handles {
    pub(crate) fn any(self) -> bool {
        self.reads || self.writes || self.texels || self.samplers
    }

    /// These, with `border` as the encoder last found it.
    pub(crate) fn at_border(self, border: bool) -> Handles {
        Handles { border, ..self }
    }

    /// Whether the functions map the border a sampler reads past the edge of an extended-range
    /// texture (`LoweringInputs::extended_borders`), as such a sampler and such a texture may meet in
    /// one of their samples: a texture at a slot (`codes`) or one that lives (`live`, looked at only
    /// where a handle may reach it), where they read one through a handle, with a sampler at a slot
    /// or a constexpr one, of which `reads` answers whether one reads a border; or any with a sampler
    /// state that lives and reads one, where they sample through a handle's. And whether such a
    /// sampler, bound later or beside a texture made later, may still ask it, for
    /// [`at_border`](Self::at_border): `reads` is not asked where no such texture is reached now.
    #[inline]
    pub(crate) fn borders(
        self,
        program: &Program,
        codes: bool,
        live: impl FnOnce() -> bool,
        reads: impl FnOnce() -> bool,
    ) -> (bool, bool) {
        let live = (self.reads && !codes || self.samplers) && live();
        let reached = codes || live && self.reads;
        let border = !reached || reads();
        let stated = self.samplers && live && program.live(Lives::BorderSampler) > 0;
        (reached && border || stated, border)
    }

    /// The kinds of texture that live in `program` now and that functions may reach through a
    /// handle, with the map where one whose codes need it lives, and the map of the border
    /// where [`borders`](Self::borders), of `codes` and `reads`, finds it asked, whose second answer
    /// stands beside them. `aliased` is whether the encoder declared written one stored through its
    /// storage alias. Each gauge is looked at once, and none where nothing asks
    /// ([`Kinds::asked`]).
    #[inline]
    pub(crate) fn kinds(
        self,
        (program, aliased): (&Program, bool),
        codes: bool,
        reads: impl FnOnce() -> bool,
    ) -> (Kinds, bool) {
        match codes || self.any() && Kinds::asked(program, aliased) {
            true => self.look((program, aliased), codes, reads),
            false => (Kinds::default(), true),
        }
    }

    /// [`kinds`](Self::kinds) where something asks.
    ///
    /// Out of line: every other draw and dispatch pays one look and nothing for the rest.
    #[inline(never)]
    fn look(
        self,
        (program, aliased): (&Program, bool),
        codes: bool,
        reads: impl FnOnce() -> bool,
    ) -> (Kinds, bool) {
        let live = |kind| (self.reads || self.samplers) && program.live(kind) > 0;
        let (coded, xr_srgb) = (live(Lives::Coded), live(Lives::XrSrgb));
        let extended = || coded || xr_srgb || live(Lives::ExtendedPlane);
        let (borders, border) = self.borders(program, codes, extended, reads);
        let swizzled = self.texels && program.live(Lives::SwizzledBuffer) > 0;
        let kinds = Kinds::default().texels(swizzled).borders(borders);
        if !(self.reads || self.writes) {
            return (kinds, border);
        }
        let live = |kind| self.reads && program.live(kind) > 0;
        let padded = crate::texture::live_padded_plane(program).is_some();
        let of = Kinds::of(
            live(Lives::Chroma),
            live(Lives::TwoPlane),
            self.reads && xr_srgb,
            padded,
        );
        let of = of
            .extended(self.reads && coded)
            .srgb_planes(live(Lives::SrgbPlane))
            .stored(self.writes && aliased);
        (Kinds(of.0 | kinds.0), border)
    }
}

/// Whether an extended-range texture shaders may read through a handle lives in `program`.
pub(crate) fn codes_live(program: &Program) -> bool {
    let live = |kind| program.live(kind) > 0;
    live(Lives::Coded) || live(Lives::XrSrgb) || live(Lives::ExtendedPlane)
}

/// The kinds of texture a content's functions may reach through a handle while one lives in
/// the program that draws: a 4:2:2 one (`LoweringInputs::chroma_handles`), one held in two planes
/// (`LoweringInputs::two_plane_handles`), and there or at a slot one of an `_sRGB` format
/// (`LoweringInputs::two_plane_srgb`), one of `BGR10_XR_sRGB` or `BGRA10_XR_sRGB`
/// (`LoweringInputs::xr_srgb_handles`) and a padded 10-bit plane
/// (`LoweringInputs::padded_handles`); one the encoder declared written that is stored through a view
/// of another format (`LoweringInputs::alias_handles`); and the state the `BGR10_XR_sRGB` textures at each
/// function's slots are sampled under (`LoweringInputs::xr_srgb_state`), the default where it has
/// none. And whether its functions map the codes of a texture of `BGRA10_XR`, `BGR10_XR` or
/// `RGB10A8_2P_XR10`'s first plane at their other `float` texture slots and through their handles
/// to Metal's values (`LoweringInputs::no_extended_slots` and
/// `LoweringInputs::no_extended_handles`, where they do not): a state's own content holds the map
/// where such a texture lives as the state is made ([`Program::extended`]), and a draw or dispatch
/// that binds one, or that may reach one through a handle while one lives, runs a content that
/// does. In one word, which every bind compares and every lookup of a content hashes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct Kinds(u32);

impl Kinds {
    const PAIRS: u32 = 1;
    const PLANES: u32 = 1 << 1;
    const SRGB: u32 = 1 << 2;
    const PADDED: u32 = 1 << 3;
    /// A slot is bound to a texture of `BGR10_XR_sRGB` or `BGRA10_XR_sRGB`, whose states the bits above hold.
    const SAMPLED: u32 = 1 << 4;
    /// The first function's state: its two facts, then its samplers' in two bits. The second's
    /// takes the four bits above.
    const STATES: u32 = 5;
    /// The functions map an extended-range texture's codes.
    const EXTENDED: u32 = 1 << 13;
    /// A texture held as its planes, at a slot or reached through a handle, may be of an `_sRGB`
    /// format (`LoweringInputs::two_plane_srgb`).
    const SRGB_PLANES: u32 = 1 << 14;
    /// A texture written through its storage alias is declared written, which the functions may
    /// write through a handle (`LoweringInputs::alias_handles`).
    const ALIASED: u32 = 1 << 15;
    /// The functions look up the swizzle of each texture buffer they read
    /// (`LoweringInputs::texel_swizzles`), as one that reads through a swizzle is bound at a slot
    /// they read, or lives where they may read one through a handle.
    const TEXELS: u32 = 1 << 16;
    /// The functions map the border a sampler reads past the edge of an extended-range texture
    /// ([`Handles::borders`]).
    const BORDERS: u32 = 1 << 17;

    /// The kinds reached through a handle, of no slot.
    pub(crate) fn of(pairs: bool, planes: bool, srgb: bool, padded: bool) -> Kinds {
        Kinds(
            (u32::from(pairs) * Kinds::PAIRS)
                | (u32::from(planes) * Kinds::PLANES)
                | (u32::from(srgb) * Kinds::SRGB)
                | (u32::from(padded) * Kinds::PADDED),
        )
    }

    /// Whether anything that lives, or that the encoder declared written through a storage alias
    /// (`aliased`), may ask a content of its own of a function that reaches it through a handle:
    /// none does on a device without such a texture, which one look tells.
    #[inline]
    pub(crate) fn asked(program: &Program, aliased: bool) -> bool {
        aliased || program.live(Lives::Asking) > 0
    }

    /// Those of [`Handles::kinds`] for `through`, with no texture at a slot looked at and its
    /// [`border`](Handles::border) as it was last found.
    #[inline]
    pub(crate) fn reached(program: &Program, through: Handles, aliased: bool) -> Kinds {
        (through.kinds((program, aliased), false, || through.border)).0
    }

    /// Whether a content of kinds `held` reads the textures of these kinds, reached now, as Metal
    /// does and is made for no other its functions reach through a handle; the map, the `_sRGB`
    /// planes' curve, the storage aliases' forms, the texture buffers' swizzles and the borders'
    /// map it may hold for none, as it reads and writes every texture right. So it does where it is
    /// made for others too, which cost each read a question more: where `more`, it may be.
    #[inline]
    pub(crate) fn reads_under(self, held: Kinds, more: bool) -> bool {
        const SPARE: u32 =
            Kinds::EXTENDED | Kinds::SRGB_PLANES | Kinds::ALIASED | Kinds::TEXELS | Kinds::BORDERS;
        let (ours, theirs) = (self.handles(), held.handles());
        (ours == theirs || more && ours.0 & !theirs.0 == 0) && self.0 & !held.0 & SPARE == 0
    }

    /// Its kinds reached through a handle alone.
    pub(crate) fn handles(self) -> Kinds {
        Kinds(self.0 & (Kinds::PAIRS | Kinds::PLANES | Kinds::SRGB | Kinds::PADDED))
    }

    /// Its kinds, with slots of `BGR10_XR_sRGB` textures sampled under `states`, in place of the
    /// states it holds.
    pub(crate) fn sampled(self, states: [XrSrgbState; 2]) -> Kinds {
        let bits = |state: XrSrgbState| {
            let samplers = match state.samplers {
                XrSrgbSamplers::Unfiltered => 2,
                XrSrgbSamplers::Common => 1,
                _ => 0,
            };
            u32::from(state.channels) | u32::from(state.one_level) << 1 | samplers << 2
        };
        let states = bits(states[0]) | bits(states[1]) << 4;
        Kinds(self.0 & !(0xff << Kinds::STATES) | Kinds::SAMPLED | states << Kinds::STATES)
    }

    pub(crate) fn pairs(self) -> bool {
        self.0 & Kinds::PAIRS != 0
    }

    pub(crate) fn planes(self) -> bool {
        self.0 & Kinds::PLANES != 0
    }

    pub(crate) fn srgb(self) -> bool {
        self.0 & Kinds::SRGB != 0
    }

    pub(crate) fn padded(self) -> bool {
        self.0 & Kinds::PADDED != 0
    }

    /// Whether a slot is bound to a texture of `BGR10_XR_sRGB` or `BGRA10_XR_sRGB`.
    pub(crate) fn samples(self) -> bool {
        self.0 & Kinds::SAMPLED != 0
    }

    /// Its kinds, with the map of extended-range textures where `held`.
    pub(crate) fn extended(self, held: bool) -> Kinds {
        Kinds(self.0 & !Kinds::EXTENDED | u32::from(held) << Kinds::EXTENDED.trailing_zeros())
    }

    /// Whether the functions map an extended-range texture's codes, at their other `float` texture
    /// slots and through their handles.
    pub(crate) fn maps(self) -> bool {
        self.0 & Kinds::EXTENDED != 0
    }

    /// Its kinds, with those of the `_sRGB` formats held as their planes too where `held`.
    pub(crate) fn srgb_planes(self, held: bool) -> Kinds {
        Kinds(self.0 | u32::from(held) << Kinds::SRGB_PLANES.trailing_zeros())
    }

    /// Its kinds, with a texture written through its storage alias that the functions may write
    /// through a handle where `held`.
    pub(crate) fn stored(self, held: bool) -> Kinds {
        Kinds(self.0 | u32::from(held) << Kinds::ALIASED.trailing_zeros())
    }

    /// Whether the functions store the texels of a texture written through its storage alias
    /// through a handle.
    pub(crate) fn aliased(self) -> bool {
        self.0 & Kinds::ALIASED != 0
    }

    /// Its kinds, with the look-up of the texture buffers' swizzles where `held`.
    pub(crate) fn texels(self, held: bool) -> Kinds {
        Kinds(self.0 | u32::from(held) << Kinds::TEXELS.trailing_zeros())
    }

    /// Whether the functions look up the swizzle of each texture buffer they read.
    pub(crate) fn has_texels(self) -> bool {
        self.0 & Kinds::TEXELS != 0
    }

    /// Its kinds, with the map of an extended-range texture's border where `held`.
    pub(crate) fn borders(self, held: bool) -> Kinds {
        Kinds(self.0 & !Kinds::BORDERS | u32::from(held) << Kinds::BORDERS.trailing_zeros())
    }

    /// Whether the functions map the border read past the edge of an extended-range texture.
    pub(crate) fn has_borders(self) -> bool {
        self.0 & Kinds::BORDERS != 0
    }

    /// Whether a texture held as its planes may be of an `_sRGB` format.
    pub(crate) fn has_srgb_planes(self) -> bool {
        self.0 & Kinds::SRGB_PLANES != 0
    }

    /// The state such textures at the slots of function `of` are sampled under.
    pub(crate) fn state(self, of: usize) -> XrSrgbState {
        let bits = self.0 >> (Kinds::STATES as usize + 4 * of);
        let mut state = XrSrgbState::default();
        state.channels = bits & 1 != 0;
        state.one_level = bits & 2 != 0;
        state.samplers = match bits >> 2 & 3 {
            2 => XrSrgbSamplers::Unfiltered,
            1 => XrSrgbSamplers::Common,
            _ => XrSrgbSamplers::Any,
        };
        state
    }
}

impl Chroma {
    /// What a state's own content is made for: nothing, or the map of extended-range textures
    /// alone where `extended`.
    pub(crate) fn own(extended: bool) -> Chroma {
        Chroma {
            kinds: Kinds::default().extended(extended),
            ..Chroma::default()
        }
    }

    /// The content of what functions reach through a handle alone, no texture at a slot.
    pub(crate) fn handles(kinds: Kinds) -> Chroma {
        Chroma {
            kinds,
            ..Chroma::default()
        }
    }

    /// Whether it is of what functions reach through a handle alone ([`handles`](Self::handles)),
    /// and of more than a state's own content may be made for ([`own`](Self::own)).
    pub(crate) fn of_handles(self) -> bool {
        self.any() && self.slots == [0; 2] && self.planes == [0; 2]
    }

    /// The content of the map of extended-range textures alone.
    pub(crate) const EXTENDED: Chroma = Chroma {
        slots: [0; 2],
        planes: [0; 2],
        kinds: Kinds(Kinds::EXTENDED),
    };

    /// Whether a content is made for a texture of the first three kinds: some slot, or a handle.
    pub(crate) fn any(self) -> bool {
        self.kinds.0 & !Kinds::EXTENDED != 0 || self.slots != [0; 2] || self.planes != [0; 2]
    }

    /// Whether a content is made for a 4:2:2 texture: some slot, or a handle.
    pub(crate) fn four_two_two(self) -> bool {
        self.kinds.pairs() || (0..2).any(|of| self.pairs(of) != 0)
    }

    /// Whether a content is made for a texture held in two planes: some slot, or a handle.
    pub(crate) fn two_plane(self) -> bool {
        self.kinds.planes() || (0..2).any(|of| self.second_planes(of) != 0)
    }

    /// Whether a content is made for a texture of `BGR10_XR_sRGB` or `BGRA10_XR_sRGB`: some slot, or a handle.
    pub(crate) fn xr_srgb(self) -> bool {
        self.kinds.srgb() || (0..2).any(|of| self.srgb(of) != 0)
    }

    /// The texture slots of its function `of` (0 a kernel's or a vertex function's, 1 a fragment
    /// function's) bound to a 4:2:2 texture.
    pub(crate) fn pairs(self, of: usize) -> u128 {
        self.slots[of] & !self.planes[of]
    }

    /// Those bound to a texture held in two planes.
    pub(crate) fn second_planes(self, of: usize) -> u128 {
        self.planes[of] & !self.slots[of]
    }

    /// Those bound to a texture of `BGR10_XR_sRGB` or `BGRA10_XR_sRGB`.
    pub(crate) fn srgb(self, of: usize) -> u128 {
        self.slots[of] & self.planes[of]
    }
}

/// The slots of `stage` in `class` that `mask` names, bit `i` slot `i`.
pub(crate) fn bound_slots(
    stage: Stage,
    class: SlotClass,
    mask: impl Into<u128>,
) -> BTreeSet<SlotRef> {
    let mask = mask.into();
    (0..u128::BITS)
        .filter(|&index| mask >> index & 1 == 1)
        .map(|index| SlotRef {
            stage,
            class,
            index,
        })
        .collect()
}

/// `inputs`, `stage`'s function's, under what `made_for` holds of its bindings: its half of the
/// buffer slots bound at a multiple of 4 below their argument's alignment
/// (`LoweringInputs::word_bound_buffers`), its texture slots bound to a texture written through its
/// storage alias or read as storage through a swizzle, and the textures only a function lowered for them reads. The one place that
/// writes them, for a kernel, a vertex function and a fragment function alike.
pub(crate) fn under_bindings(inputs: &mut LoweringInputs, stage: Stage, made_for: &MadeFor) {
    let (aliases, chroma) = (&made_for.aliases, made_for.chroma);
    // The half of each that is the function's.
    let of = usize::from(stage == Stage::Fragment);
    let words = (made_for.words >> (32 * of)) as u32;
    let textures = |mask| bound_slots(stage, SlotClass::Texture, mask);
    inputs.word_bound_buffers = bound_slots(stage, SlotClass::Buffer, words);
    inputs.storage_images.extend(aliases.choices(of, stage));
    inputs.extended_range.extend(aliases.codes(of, stage));
    inputs.storage_swizzles = aliases.storage_swizzles(of, stage);
    inputs.chroma_pairs = textures(chroma.pairs(of));
    inputs.two_plane_slots = textures(chroma.second_planes(of));
    inputs.xr_srgb_slots = textures(chroma.srgb(of));
    let kinds = chroma.kinds;
    inputs.chroma_handles = kinds.pairs();
    inputs.two_plane_handles = kinds.planes();
    inputs.two_plane_srgb = kinds.has_srgb_planes();
    inputs.xr_srgb_state = kinds.state(of);
    inputs.xr_srgb_handles = kinds.srgb();
    inputs.padded_handles = kinds.padded();
    inputs.alias_handles = kinds.aliased();
    inputs.texel_swizzles = kinds.has_texels();
    inputs.no_extended_slots = !kinds.maps();
    inputs.no_extended_handles = !kinds.maps();
    inputs.extended_borders = kinds.has_borders();
}

/// The state the `BGR10_XR_sRGB` textures at the texture slots `slots` of a function are sampled
/// under (`LoweringInputs::xr_srgb_state`): `texture` answers what is bound at a slot, and
/// `samplers` each sampler slot the function uses, by what is bound there. The default of a
/// function with no such slot. One that samples through no constexpr sampler (`constexprs`) takes
/// nothing of the textures but through `samplers`, so it has one state for each content.
pub(crate) fn xr_srgb_state<'a>(
    slots: u128,
    texture: impl Fn(u32) -> Option<&'a Arc<TextureInner>>,
    samplers: impl Iterator<Item = Option<&'a Lent<SamplerState>>>,
    constexprs: bool,
) -> XrSrgbState {
    if slots == 0 {
        return XrSrgbState::default();
    }
    let textures = (0..u128::BITS)
        .filter(|slot| slots >> slot & 1 == 1)
        .filter_map(texture)
        .map(|t| (TextureWord(t.gpu_resource_id().word), t.level_count()));
    let samplers = samplers.map(|s| SamplerWord(s.map_or(0, |s| s.gpu_resource_id().word)));
    let mut state = XrSrgbState::of(textures, samplers);
    state.channels |= !constexprs;
    state.one_level |= !constexprs;
    state
}

/// What one content compiles to.
#[derive(Clone)]
pub(crate) enum Content {
    Kernel(Arc<Compiled>),
    Render(Arc<RenderCompiled>),
}

impl Content {
    /// The address of what it holds, which names it.
    fn at(&self) -> *const () {
        match self {
            Content::Kernel(compiled) => Arc::as_ptr(compiled).cast(),
            Content::Render(compiled) => Arc::as_ptr(compiled).cast(),
        }
    }
}

/// The device's map of compiled contents.
pub(crate) struct KernelMap {
    /// Each entry stamped with the host time of its last lookup or keep, which
    /// [`forget_idle`](Self::forget_idle) reads. None once the device is torn down
    /// ([`close`](Self::close)).
    map: Mutex<Option<Lru<KernelKey, Content, Instant>>>,
}

impl KernelMap {
    /// An empty map of [`KERNEL_ENTRIES`] entries.
    pub(crate) fn new() -> KernelMap {
        KernelMap {
            map: Mutex::new(Some(Lru::new(KERNEL_ENTRIES))),
        }
    }

    /// The compiled kernel of `key`, where the map holds it.
    pub(crate) fn find(&self, key: &KernelKey) -> Option<Arc<Compiled>> {
        match lock(&self.map).as_mut()?.get(key, Instant::now())? {
            Content::Kernel(compiled) => Some(compiled),
            Content::Render(_) => None,
        }
    }

    /// The compiled render pipeline of `key`, where the map holds it.
    pub(crate) fn find_render(&self, key: &KernelKey) -> Option<Arc<RenderCompiled>> {
        match lock(&self.map).as_mut()?.get(key, Instant::now())? {
            Content::Render(compiled) => Some(compiled),
            Content::Kernel(_) => None,
        }
    }

    /// The kernel the map holds under `key`: the one it holds already (another thread compiled
    /// the content first), or `compiled`, kept now. Past the cap, the least recently used entry
    /// is forgotten, and goes once no state holds it.
    pub(crate) fn keep(
        &self,
        key: KernelKey,
        compiled: Arc<Compiled>,
        counters: &Counters,
    ) -> Arc<Compiled> {
        match self.keep_content(key, Content::Kernel(Arc::clone(&compiled)), counters) {
            Content::Kernel(kept) => kept,
            Content::Render(_) => compiled,
        }
    }

    /// The render pipeline the map holds under `key`, as [`keep`](Self::keep) keeps a kernel.
    pub(crate) fn keep_render(
        &self,
        key: KernelKey,
        compiled: Arc<RenderCompiled>,
        counters: &Counters,
    ) -> Arc<RenderCompiled> {
        match self.keep_content(key, Content::Render(Arc::clone(&compiled)), counters) {
            Content::Render(kept) => kept,
            Content::Kernel(_) => compiled,
        }
    }

    /// The content the map holds under `key`, `content` kept now where it holds none. Once the
    /// device is torn down it keeps nothing and `content` is its state's alone: a state holds no
    /// handle of the device, so the device may be torn down while its `finish_pipeline` makes one.
    fn keep_content(&self, key: KernelKey, content: Content, counters: &Counters) -> Content {
        // What the map lets go is dropped after its lock, as a content's end gives the reaper
        // work.
        let ours = content.at();
        let (kept, gone) = match &mut *lock(&self.map) {
            Some(map) => map.keep(key, content, Instant::now()),
            None => return content,
        };
        if kept.at() != ours {
            counters.count(Metric::KernelMakesDropped);
        }
        // A new entry beside the others is one more; one in place of the oldest, or the entry
        // held already, leaves as many.
        if gone.is_none() {
            counters.rise(Gauge::KernelEntries);
        }
        drop(gone);
        kept
    }

    /// Forgets every entry, at the device's teardown, and keeps none from then on: each holds the
    /// core, which holds the map, so one kept later would hold both for ever.
    pub(crate) fn close(&self, counters: &Counters) {
        let map = lock(&self.map).take();
        let held = map.map_or_else(Vec::new, |mut map| map.clear());
        for _ in &held {
            counters.fall(Gauge::KernelEntries);
        }
        drop(held);
    }

    /// Forgets every entry whose last lookup or keep is at least `idle` old and that nothing else
    /// holds, for a long-lived consumer's trim: it goes now, and a later state of its content
    /// compiles it again from the cache directory. An entry a live state holds stays, so a
    /// later state of its content shares it rather than compiling a second. Answers the entries
    /// forgotten. The map otherwise keeps its last [`KERNEL_ENTRIES`] contents, with their
    /// `VkPipeline`s and shader modules, for as long as the device lives, though every state of
    /// them is gone (a phone's apps that ended).
    pub(crate) fn forget_idle(&self, idle: Duration, counters: &Counters) -> usize {
        let Some(since) = Instant::now().checked_sub(idle) else {
            return 0;
        };
        // The map's own count is the only one: no state, encoder or command buffer holds the
        // content. A lookup clones its content under the map's lock, which the trim holds while it
        // reads the counts, so a creation that found it holds a second count until it lets go.
        let unheld = |content: &Content| match content {
            Content::Kernel(compiled) => Arc::strong_count(compiled) == 1,
            Content::Render(compiled) => Arc::strong_count(compiled) == 1,
        };
        let gone = match &mut *lock(&self.map) {
            Some(map) => map.forget_unused_since(since, unheld),
            None => return 0,
        };
        for _ in &gone {
            counters.fall(Gauge::KernelEntries);
        }
        let n = gone.len();
        drop(gone);
        n
    }

    /// For the tests: a map of `cap` entries in place of [`KERNEL_ENTRIES`], set before any state.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn set_cap(&self, cap: usize) {
        if let Some(map) = &mut *lock(&self.map) {
            map.cap = cap;
        }
    }
}

/// A map of at most `cap` entries, the least recently used forgotten first. Each entry keeps the
/// stamp `S` its caller gave its last use, which [`forget_unused_since`](Self::forget_unused_since)
/// compares: the host time for the device's map of contents, `()` for a map that forgets only by
/// its cap.
pub(crate) struct Lru<K, V, S = ()> {
    cap: usize,
    clock: u64,
    /// Each entry with its last use: on the map's clock, and its caller's stamp.
    entries: HashMap<K, (V, u64, S)>,
}

impl<K: Eq + Hash + Clone, V: Clone, S: Copy + Ord> Lru<K, V, S> {
    /// An empty map of at most `cap` entries.
    pub(crate) fn new(cap: usize) -> Lru<K, V, S> {
        Lru {
            cap,
            clock: 0,
            entries: HashMap::new(),
        }
    }

    /// The value of `key`, now the most recently used, its use stamped `at`.
    pub(crate) fn get(&mut self, key: &K, at: S) -> Option<V> {
        self.clock += 1;
        let clock = self.clock;
        let (value, used, stamp) = self.entries.get_mut(key)?;
        (*used, *stamp) = (clock, at);
        Some(value.clone())
    }

    /// The value held under `key`, now the most recently used, its use stamped `at`: the one held
    /// already, or `value`, kept now; and what that let go: `value` where `key` held one already,
    /// the least recently used entry's where keeping `value` passed the cap, else nothing.
    pub(crate) fn keep(&mut self, key: K, value: V, at: S) -> (V, Option<V>) {
        self.clock += 1;
        let clock = self.clock;
        if let Some((held, used, stamp)) = self.entries.get_mut(&key) {
            (*used, *stamp) = (clock, at);
            return (held.clone(), Some(value));
        }
        let mut forgotten = None;
        if self.entries.len() >= self.cap.max(1) {
            let oldest = (self.entries.iter())
                .min_by_key(|(_, (_, used, _))| *used)
                .map(|(key, _)| key.clone());
            if let Some((value, _, _)) = oldest.and_then(|oldest| self.entries.remove(&oldest)) {
                forgotten = Some(value);
            }
        }
        self.entries.insert(key, (value.clone(), clock, at));
        (value, forgotten)
    }

    /// Every value, the map left empty.
    pub(crate) fn clear(&mut self) -> Vec<V> {
        self.entries
            .drain()
            .map(|(_, (value, _, _))| value)
            .collect()
    }

    /// Every value unused since `since`, its last use stamped at or before it, that `forget`
    /// takes, forgotten.
    pub(crate) fn forget_unused_since(&mut self, since: S, forget: impl Fn(&V) -> bool) -> Vec<V> {
        let old: Vec<K> = (self.entries.iter())
            .filter(|(_, (value, _, at))| *at <= since && forget(value))
            .map(|(key, _)| key.clone())
            .collect();
        old.iter()
            .filter_map(|key| self.entries.remove(key))
            .map(|(value, _, _)| value)
            .collect()
    }

    /// The entries held.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// For the device tests: at most `cap` entries from now on.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn set_cap(&mut self, cap: usize) {
        self.cap = cap;
    }
}

/// The contents a state keeps beside its own that it was drawn or dispatched through, each under
/// what it was taken for (`RenderPipelineState::for_pass`, `RenderPipelineState::for_draws`,
/// `PipelineInner::variant`): the least recently used forgotten first ([`LastUsed`]). Two hold a
/// state's content for a texture alive in a program and its own, or for two binding shapes, in
/// turn with no lookup of the device's map; what the state holds lives while it does, whatever the
/// map forgets.
///
/// [`LastUsed`]: crate::last_used::LastUsed
pub(crate) const MEMO_ENTRIES: usize = 2;
