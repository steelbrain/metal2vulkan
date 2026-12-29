//! Set 1: the descriptor arrays every pipeline takes its textures and samplers from, each element
//! at the index a `gpuResourceID` holds (`docs/RESOURCE-ID.md`), and the index grants the consumer
//! chooses those indices from. The README's "Set 1 and index grants" states each binding's
//! elements, what an element no object owns answers, who owns an index and when it goes back; this
//! names what holds it.
//!
//! The set is made at device creation ([`Arrays::new`]), which writes every element once, and is
//! never rewritten for layouts. Each element has one owner, which writes it alone. Writes still
//! take the grants' lock: Vulkan asks that the host's access to a set `vkUpdateDescriptorSets`
//! writes be externally synchronized (`VUID-vkUpdateDescriptorSets-pDescriptorWrites-06993`), so a
//! placement or a vacating writes all its elements, set 2's among them, in one call under it, and
//! no call leaves a view the last write of an image array ([`Arrays::update`]).
//!
//! A variant element of the sampler arrays, at an index from 4,000 to 7,999, holds a sampler state
//! bound with LOD clamps of its own (`crate::sampler`), and the runtime pushes that index to the
//! slot that binds it. Shaders declare the arrays unsized, so their length is this layout's, and an
//! argument buffer's sampler index of 4,000 or more reads element 0, so no program-written ID
//! reaches a variant.
//!
//! The answers of a null texture's member functions are the runtime's (`nullDescriptor`'s): the
//! Metal Shading Language leaves every one undefined (section 6.13.18).
//!
//! The sampled-texture array's second elements are written with the texture's own where the
//! attachment feedback loop reads them (`crate::render_encoder`), or at the first draw that reads
//! through the texture's shadow (`crate::shadow`). The storage-texture array's level elements are
//! `floor::LEVEL_ELEMENTS`, in runs of 1 to `floor::LEVEL_RUN` elements, a power of two
//! ([`LevelRuns`]), which `PushField::TextureLevelBase` names ([`Arrays::place_levels`]), and for a
//! texture reached through a handle its entry of the level table ([`Arrays::name_levels`]).
//!
//! Set 2 is the second-plane array (`pipeline::SECOND_PLANE_SET`), its last `floor::PLANE_FETCHES`
//! elements each the alpha plane, in the attachment feedback layout, of a texture over a surface's
//! two planes that a draw reads as its own attachment ([`Arrays::place_plane_fetch`]). Its layout
//! is made with the device; its pool and its one set only with the first texture that has a second
//! plane, kept until the device's drop ([`Gauge::SecondPlaneSets`]).
//!
//! Set 3 is the input attachments (`pipeline::INPUT_ATTACHMENT_SET`), on a device without the
//! attachment feedback loop: binding `c` the input attachment of colour attachment `c`, below
//! `pipeline::IN_PLACE_COLORS`, which a fragment function reads at its own pixel
//! (`crate::render_pass`). Its layout is made with the device ([`with_inputs_layout`]), and a pass
//! writes a set of it (`crate::bound`). A pipeline that reads it takes set 2 too: the second-plane
//! array's layout where the device holds it, else an empty one.
//!
//! The consumer names each range of indices it takes ([`Device::grant_indices`]), so resource IDs
//! are chosen on the guest's side and reproduce in replay.

use crate::bound::Size;
use crate::counters::{Counters, Gauge, Metric, Part};
use crate::device::lock;
use crate::error::{Error, Limit, Refusal};
use crate::floor::{
    BelowFloor, Missing, LEVEL_ELEMENTS, LEVEL_RUN, PLANE_ELEMENTS, SAMPLERS, SAMPLER_ARRAYS,
    SAMPLER_ELEMENTS, SAMPLER_VARIANTS, TEXTURES,
};
use crate::index_tables::{IndexTable, IndexTables};
use crate::Device;
use ash::vk;
use metal2vulkan::device::KERNEL_BUFFER_BINDINGS;
use metal2vulkan::metal::resource_word::{HandleLevels, TexelSwizzle};
use metal2vulkan::pipeline::{INPUT_ATTACHMENT_SET, IN_PLACE_COLORS, SECOND_PLANE_SET};
use std::collections::BTreeSet;
use std::ops::Range;
use std::sync::Mutex;

/// A sampled element's view and the layout its image is in whenever work samples it.
pub(crate) type Sampled = (vk::ImageView, vk::ImageLayout);

/// The binding of the sampled-texture array.
pub(crate) const SAMPLED_BINDING: u32 = 0;
/// The binding of the storage-texture array.
pub(crate) const STORAGE_BINDING: u32 = 1;
/// The binding of each sampler array: the plain, the comparison, the integer-texture and the
/// border one, whose elements are the plain ones with another border colour
/// (`SamplerUse::with_other_border`).
pub(crate) const SAMPLER_BINDINGS: [u32; SAMPLER_ARRAYS as usize] = [2, 3, 4, 7];
/// The binding of the uniform texel-buffer array: the texture buffers shaders read.
pub(crate) const UNIFORM_TEXELS_BINDING: u32 = 5;
/// The binding of the storage texel-buffer array: the texture buffers shaders write.
pub(crate) const STORAGE_TEXELS_BINDING: u32 = 6;

/// The elements of the sampled-texture array: the textures' and their second elements'.
pub(crate) const SAMPLED_ELEMENTS: u32 = 2 * TEXTURES;

/// The element of each image array where [`Arrays::update`] writes its nulls, one no object is
/// placed at and no shader reads. Of the sampled-texture array it is the second element of index 0:
/// a nil texture is no attachment, so no draw pushes it, and a resource ID's index stays below
/// [`TEXTURES`]. Of the storage-texture array it is the last level element: only a run of 16 holds
/// it ([`LevelRuns`]), of which a texture has at most 15 (`Texture::hold_levels`), and an access
/// past its levels reaches none. Of the second-plane array it is index 0's: a nil texture has no
/// second plane.
pub(crate) const SAMPLED_NULL: u32 = TEXTURES;
pub(crate) const STORAGE_NULL: u32 = TEXTURES + LEVEL_ELEMENTS - 1;
pub(crate) const PLANE_NULL: u32 = 0;

/// The element list of an index's every element at its array's default.
const DEFAULTS: [(usize, Option<vk::Sampler>); SAMPLER_ARRAYS as usize] =
    [(0, None), (1, None), (2, None), (3, None)];

/// Set 1's bindings, each its binding, descriptor type and count: the arrays a kernel's layout
/// names under the identity domains, which every pipeline's layout takes from this set. Shaders
/// declare the arrays unsized, and the set's layout holds [`layout_counts`] elements: more in the
/// sampled-texture array with the second elements, in the storage-texture array its level
/// elements, and in each sampler array its variants'.
pub(crate) const BINDINGS: [(u32, vk::DescriptorType, u32); 8] = [
    (SAMPLED_BINDING, vk::DescriptorType::SAMPLED_IMAGE, TEXTURES),
    (STORAGE_BINDING, vk::DescriptorType::STORAGE_IMAGE, TEXTURES),
    (SAMPLER_BINDINGS[0], vk::DescriptorType::SAMPLER, SAMPLERS),
    (SAMPLER_BINDINGS[1], vk::DescriptorType::SAMPLER, SAMPLERS),
    (SAMPLER_BINDINGS[2], vk::DescriptorType::SAMPLER, SAMPLERS),
    (
        UNIFORM_TEXELS_BINDING,
        vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
        TEXTURES,
    ),
    (
        STORAGE_TEXELS_BINDING,
        vk::DescriptorType::STORAGE_TEXEL_BUFFER,
        TEXTURES,
    ),
    (SAMPLER_BINDINGS[3], vk::DescriptorType::SAMPLER, SAMPLERS),
];

/// No Metal counterpart: the class of a texture or sampler index, which sets the range its grants
/// are taken from (`docs/RESOURCE-ID.md`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IndexClass {
    /// A texture of any usage shaders reach: 1 to 65,535, one index valid in both the
    /// sampled-texture and the storage-texture array, and in both texel-buffer arrays. A texture
    /// shaders write through a storage view takes the element of both texture arrays at its
    /// index; any other takes the sampled-texture array's alone, and its storage element stays
    /// null. A texture buffer takes the texel-buffer arrays' elements instead: the uniform one
    /// where shaders read it, the storage one where they write it.
    Texture,
    /// A sampler: 1 to 3,999 of each sampler array. A Metal sampler state takes one, and so does
    /// each constexpr sampler a pipeline state numbers.
    Sampler,
}

impl IndexClass {
    /// The indices the class's grants are taken from.
    pub fn range(self) -> Range<u32> {
        match self {
            IndexClass::Texture => 1..TEXTURES,
            IndexClass::Sampler => 1..SAMPLERS,
        }
    }

    fn slot(self) -> usize {
        match self {
            IndexClass::Texture => 0,
            IndexClass::Sampler => 1,
        }
    }
}

/// No Metal counterpart: indices granted to the consumer, `first..first + count` of `class`
/// ([`Device::grant_indices`]). Plain data: it holds nothing of the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IndexGrant {
    /// The class the indices are of.
    pub class: IndexClass,
    /// The first index.
    pub first: u32,
    /// How many indices.
    pub count: u32,
}

impl IndexGrant {
    fn indices(self) -> Range<u32> {
        self.first..self.first + self.count
    }
}

/// No Metal counterpart: `MTLResourceID`, a texture's or a sampler state's `gpuResourceID`: its
/// index in the low word and the translator's word in the high (`docs/RESOURCE-ID.md`). The guest
/// computes the word from the Metal descriptor alone, so it needs no round trip for it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ResourceId {
    /// The index in its class's arrays; 0 for nil.
    pub index: u32,
    /// The word: a texture's `TextureWord`, a sampler's `SamplerWord`.
    pub word: u32,
}

impl ResourceId {
    /// `MTLResourceID`'s 64-bit value: `index | word << 32`.
    pub fn to_bits(self) -> u64 {
        u64::from(self.index) | u64::from(self.word) << 32
    }
}

/// One bit per index of a class's array.
struct Bits(Vec<u64>);

impl Bits {
    fn new(len: u32) -> Bits {
        Bits(vec![0; len.div_ceil(64) as usize])
    }

    fn get(&self, index: u32) -> bool {
        self.0[(index / 64) as usize] & (1 << (index % 64)) != 0
    }

    fn put(&mut self, index: u32) {
        self.0[(index / 64) as usize] |= 1 << (index % 64);
    }
}

/// The word that names the object an index holds: the one [`Grants::place`] gave it, given to
/// no other object of the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Owner(u64);

/// An object placed at an index ([`Grants::place`]).
pub(crate) struct Placed {
    /// The object's owner word.
    pub(crate) owner: Owner,
    /// Another object held the index, and no longer does.
    pub(crate) displaced: bool,
}

/// The storage-texture array's level elements no texture holds, in runs of 1, 2, 4, 8 and 16
/// ([`LEVEL_RUN`]) elements, each at a multiple of its length past [`TEXTURES`]. A texture's run is
/// the shortest that holds its levels; where none of that length is free, the lowest free longer
/// one is halved, and a run given back joins the other half of the one it was cut from where that
/// is free, so no order of takes and gives leaves the elements in pieces once they are free. The
/// last 16 are never halved: their last element is [`STORAGE_NULL`], which no texture writes.
pub(crate) struct LevelRuns {
    /// The first elements of the free runs of `1 << i` elements, at `i`.
    free: [BTreeSet<u32>; LEVEL_RUN.trailing_zeros() as usize + 1],
}

impl LevelRuns {
    /// The first element of the run that holds [`STORAGE_NULL`].
    const LAST: u32 = STORAGE_NULL + 1 - LEVEL_RUN;

    pub(crate) fn new() -> LevelRuns {
        let mut free: [BTreeSet<u32>; LEVEL_RUN.trailing_zeros() as usize + 1] = Default::default();
        free[LEVEL_RUN.trailing_zeros() as usize] = (TEXTURES..TEXTURES + LEVEL_ELEMENTS)
            .step_by(LEVEL_RUN as usize)
            .collect();
        LevelRuns { free }
    }

    /// Where the runs that hold `levels` levels are in [`free`](Self::free).
    fn class(levels: u32) -> usize {
        levels.next_power_of_two().trailing_zeros() as usize
    }

    /// Takes a run for `levels` levels, 1 to 15: its first element, `None` where no free run
    /// holds them.
    pub(crate) fn take(&mut self, levels: u32) -> Option<u32> {
        let class = Self::class(levels);
        let (from, first) = (class..self.free.len()).find_map(|at| {
            let first = *self.free[at].first()?;
            (at == class || first != Self::LAST).then_some((at, first))
        })?;
        self.free[from].remove(&first);
        for (at, free) in self.free.iter_mut().enumerate().take(from).skip(class) {
            free.insert(first + (1 << at));
        }
        Some(first)
    }

    /// Gives back the run at `first` taken for `levels` levels.
    pub(crate) fn give(&mut self, first: u32, levels: u32) {
        let (mut at, mut first) = (Self::class(levels), first);
        while at + 1 < self.free.len() && self.free[at].remove(&(first ^ (1 << at))) {
            first &= !(1 << at);
            at += 1;
        }
        self.free[at].insert(first);
    }
}

/// The indices granted, one bit per index of each class's array, and of those the indices an
/// object holds, each with its one owner: the object placed there last.
pub(crate) struct Grants {
    granted: [Bits; 2],
    /// Each index's owner word, 0 where no object holds it (owner words start at 1).
    owners: [Box<[u64]>; 2],
    /// The last owner word given.
    last: u64,
    /// The variant elements no variant holds, the lowest last.
    variants: Vec<u32>,
    /// The storage-texture array's level elements no texture holds.
    runs: LevelRuns,
    /// Free fetch-tail elements past `2 * TEXTURES` for unswizzled attachment fetches.
    fetches: Vec<u32>,
    /// The elements of set 2 past its textures no texture holds, the lowest last
    /// ([`PLANE_FETCHES`](crate::floor::PLANE_FETCHES)).
    plane_fetches: Vec<u32>,
}

impl Grants {
    pub(crate) fn new() -> Grants {
        Grants {
            granted: [Bits::new(TEXTURES), Bits::new(SAMPLERS)],
            owners: [
                vec![0; TEXTURES as usize].into_boxed_slice(),
                vec![0; SAMPLERS as usize].into_boxed_slice(),
            ],
            last: 0,
            variants: (SAMPLERS..SAMPLER_ELEMENTS).rev().collect(),
            runs: LevelRuns::new(),
            fetches: Vec::new(),
            plane_fetches: (TEXTURES..PLANE_ELEMENTS).rev().collect(),
        }
    }

    fn bit(&self, class: IndexClass, index: u32) -> bool {
        self.granted[class.slot()].get(index)
    }

    fn set(&mut self, class: IndexClass, index: u32) {
        self.granted[class.slot()].put(index);
    }

    /// Places an object at `index` of `class`, where it is granted: the object owns the index
    /// from now, and an object there before no longer does, as Metal's later texture at a
    /// resource ID takes the ID.
    pub(crate) fn place(&mut self, class: IndexClass, index: u32) -> Result<Placed, Error> {
        if !class.range().contains(&index) || !self.bit(class, index) {
            return Err(Error::Refused(Refusal::IndicesNotGranted { class, index }));
        }
        self.last += 1;
        let owner = Owner(self.last);
        let word = &mut self.owners[class.slot()][index as usize];
        let displaced = *word != 0;
        *word = owner.0;
        Ok(Placed { owner, displaced })
    }

    /// Whether `owner` owns `index` of `class`.
    pub(crate) fn owns(&self, class: IndexClass, index: u32, owner: Owner) -> bool {
        (self.owners[class.slot()].get(index as usize)).is_some_and(|&word| word == owner.0)
    }

    /// Gives back `index` of `class` where `owner` still owns it: whether it did. An object
    /// displaced from the index gives back nothing.
    pub(crate) fn vacate(&mut self, class: IndexClass, index: u32, owner: Owner) -> bool {
        let owns = self.owns(class, index, owner);
        if owns {
            self.owners[class.slot()][index as usize] = 0;
        }
        owns
    }

    /// Grants `first..first + count` of `class` where the range is inside the class's and none of
    /// it is granted.
    pub(crate) fn grant(
        &mut self,
        class: IndexClass,
        first: u32,
        count: u32,
    ) -> Result<IndexGrant, Error> {
        let range = class.range();
        let inside = count > 0
            && first >= range.start
            && first.checked_add(count).is_some_and(|end| end <= range.end);
        if !inside {
            return Err(Error::Limit(Limit::IndexRange {
                class,
                first,
                count,
            }));
        }
        let grant = IndexGrant {
            class,
            first,
            count,
        };
        if let Some(index) = grant.indices().find(|&index| self.bit(class, index)) {
            return Err(Error::Refused(Refusal::IndicesGranted { class, index }));
        }
        for index in grant.indices() {
            self.set(class, index);
        }
        Ok(grant)
    }
}

/// The most elements a placement or a vacating writes at an index: each of [`Elements`]'s.
const ELEMENT_WRITES: usize = 6;

/// The elements one placement or vacating writes at an index, in one call ([`Arrays::write`]):
/// each that is `Some`.
#[derive(Default)]
struct Elements {
    /// The sampled-texture array's, with its layout.
    sampled: Option<Sampled>,
    /// The storage-texture array's, in the general layout; a null view is a null descriptor.
    storage: Option<vk::ImageView>,
    /// The second element, the sampled-texture array's at the index plus [`TEXTURES`], with its
    /// layout.
    second: Option<Sampled>,
    /// Set 2's element, with set 2.
    plane: Option<(vk::DescriptorSet, Sampled)>,
    /// The uniform and the storage texel-buffer arrays'; a null view is a null descriptor.
    texels: Option<[vk::BufferView; 2]>,
}

impl Elements {
    /// A texture's: the sampled-texture array's with `sampled`, a null descriptor where it is
    /// `None`; the storage-texture array's with `storage` where it is `Some`; and the second
    /// element with `second` where it is `Some`.
    fn texture(
        sampled: Option<Sampled>,
        storage: Option<vk::ImageView>,
        second: Option<Sampled>,
    ) -> Elements {
        Elements {
            sampled: Some(sampled.unwrap_or(NULL_SAMPLED)),
            storage,
            second,
            ..Elements::default()
        }
    }
}

/// Set 1, its layouts, its default samplers, and the grants of its indices.
pub(crate) struct Arrays {
    /// Set 0's layout: empty, or, on a device that binds a kernel's buffer arguments
    /// ([`buffer_bindings`]), the kernel's storage buffers.
    first: vk::DescriptorSetLayout,
    /// On such a device, set 0's layout in the pipelines of the kernels of each smaller size
    /// ([`Size`]): the same bindings, of its slots alone.
    smaller: [Option<vk::DescriptorSetLayout>; Size::SMALLER],
    /// Set 1's layout.
    layout: vk::DescriptorSetLayout,
    /// The pool of the one set, which destroying it frees.
    pool: vk::DescriptorPool,
    /// The one set.
    set: vk::DescriptorSet,
    /// Set 2's layout, the second-plane array's, where the device's limits hold it
    /// (`DeviceProfile::second_planes`).
    planes_layout: Option<vk::DescriptorSetLayout>,
    /// Set 3's layout, the input attachments' ([`with_inputs_layout`]), and the layout of set 2 in
    /// a pipeline that reads it: set 2's where the device holds it, else an empty one. Made on a
    /// device without the attachment feedback loop (`crate::render_pass`), which reads a colour
    /// attachment at the fragment's own pixel through its input attachment.
    inputs: Option<[vk::DescriptorSetLayout; 2]>,
    /// Set 2's pool and its one set, made with the first texture that has a second plane
    /// ([`Arrays::plane_set_made`]) and kept until the device's drop. Taken after the grants'
    /// lock where both are.
    planes: crate::made::Made<(vk::DescriptorPool, vk::DescriptorSet)>,
    /// The default sampler of the plain and integer-texture arrays.
    pub(crate) plain: vk::Sampler,
    /// The default sampler of the comparison array.
    pub(crate) compare: vk::Sampler,
    /// Optional fetch-tail elements past [`SAMPLED_ELEMENTS`] in set 1's sampled-texture array.
    pub(crate) fetch_elements: u32,
    pub(crate) grants: Mutex<Grants>,
    /// The tables by the index of a texture's resource ID, whose entries are written under the
    /// grants' lock.
    pub(crate) tables: IndexTables,
    /// The sampler each sampler array's element at each index holds, plain, comparison and
    /// integer texture, as last written: a default, or a sampler the index's owner holds, so a
    /// handle here is never one destroyed. Written under the grants' lock.
    samplers: Mutex<Box<[[vk::Sampler; SAMPLER_ARRAYS as usize]]>>,
    /// For the device tests: each call of [`Arrays::update`] that wrote an image or a texel-buffer
    /// array, each of its writes in the call's order ([`Arrays::updates`], [`Arrays::calls`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    calls: Mutex<Vec<Vec<Written>>>,
}

/// For the device tests: one write of a call of [`Arrays::update`], its set, binding and first
/// element, and whether its last element is a null descriptor.
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) type Written = (vk::DescriptorSet, u32, u32, bool);

impl Arrays {
    /// Makes set 1 and writes every element its default. Set 0's layout holds `buffers` bindings
    /// of a kernel's buffers ([`buffer_bindings`]); none, empty. With `planes`, it makes set 2's
    /// layout, the second-plane array's, and no set of it. With `inputs`, it makes set 3's layout,
    /// the input attachments', and an empty set 2 layout where it makes no set 2 layout.
    ///
    /// # Safety
    ///
    /// `device` is live and was made with the floor's features, `nullDescriptor` and the
    /// update-after-bind features among them, and with `planes` its limits hold the second-plane
    /// array beside set 1's.
    pub(crate) unsafe fn new(
        device: &ash::Device,
        counters: &Counters,
        args: (u32, bool, u32, u32),
    ) -> Result<Arrays, Error> {
        let mut made = Made::default();
        // SAFETY: the caller's contract; what was made is destroyed where a later step fails.
        let arrays = unsafe { made.make(device, counters, args) };
        if arrays.is_err() {
            // SAFETY: nothing else holds what was made.
            unsafe { made.destroy(device, counters) };
        }
        arrays
    }

    /// Set 1, which each command buffer binds once, before its first pipeline.
    pub(crate) fn set(&self) -> vk::DescriptorSet {
        self.set
    }

    /// The set layouts of every pipeline: set 0, then set 1.
    pub(crate) fn set_layouts(&self) -> [vk::DescriptorSetLayout; 2] {
        [self.first, self.layout]
    }

    /// Set 0's layout of `size`, of a kernel's storage buffers on a device that binds them
    /// (`crate::bound`).
    pub(crate) fn buffer_layout(&self, size: Size) -> vk::DescriptorSetLayout {
        (self.smaller.get(size.at()).copied().flatten()).unwrap_or(self.first)
    }

    /// The set layouts of the pipelines of the kernels of each size smaller than the whole
    /// ([`Size`]), on a device that binds a kernel's buffers: set 0, then set 1.
    pub(crate) fn smaller_set_layouts(
        &self,
    ) -> [Option<[vk::DescriptorSetLayout; 2]>; Size::SMALLER] {
        self.smaller
            .map(|first| first.map(|first| [first, self.layout]))
    }

    /// Set 2's layout, the second-plane array's, where the device's limits hold it.
    pub(crate) fn planes_layout(&self) -> Option<vk::DescriptorSetLayout> {
        self.planes_layout
    }

    /// The set layouts of a pipeline whose functions read a second plane: set 0, set 1, then
    /// set 2, where the device holds set 2's layout.
    pub(crate) fn planes_set_layouts(&self) -> Option<[vk::DescriptorSetLayout; 3]> {
        (self.planes_layout()).map(|planes| [self.first, self.layout, planes])
    }

    /// The set layouts of a pipeline whose fragment function reads an input attachment: set 0,
    /// set 1, set 2 (the second-plane array's where the device holds it, else empty), then set 3,
    /// on a device that made set 3's layout.
    pub(crate) fn inputs_set_layouts(&self) -> Option<[vk::DescriptorSetLayout; 4]> {
        (self.inputs).map(|[inputs, second]| [self.first, self.layout, second, inputs])
    }

    /// Set 3's layout, the input attachments', on a device that made it.
    pub(crate) fn inputs_layout(&self) -> Option<vk::DescriptorSetLayout> {
        self.inputs.map(|[inputs, _]| inputs)
    }

    /// Set 2, where a texture with a second plane has made it.
    pub(crate) fn plane_set(&self) -> Option<vk::DescriptorSet> {
        self.planes.get().map(|&(_, set)| set)
    }

    /// Set 2, made where it is not yet ([`make_plane_set`]): every element a null descriptor; the
    /// second-plane sets gauge rises. None where the device holds no second-plane array.
    ///
    /// Err: [`Error::Vulkan`] where the device makes no pool or set.
    ///
    /// # Safety
    ///
    /// `device` is the set's.
    pub(crate) unsafe fn plane_set_made(
        &self,
        device: &ash::Device,
        counters: &Counters,
    ) -> Result<Option<vk::DescriptorSet>, Error> {
        let Some(layout) = self.planes_layout else {
            return Ok(None);
        };
        let made = self.planes.ensure(|| {
            // SAFETY: the caller's contract; the layout is the device's.
            let made = unsafe { make_plane_set(device, layout) }?;
            counters.rise(Gauge::SecondPlaneSets);
            Ok(made)
        });
        made.map(|&(_, set)| Some(set))
    }

    /// Places a texture at `index` ([`Grants::place`]) and writes its elements before another
    /// object can be placed there: the sampled-texture array's with `sampled` and its layout, a
    /// null descriptor where it is `None`, the storage-texture array's with `storage`, and with
    /// `looped` the second element (`index` plus [`TEXTURES`]) with that view, the texture's
    /// sampled view, in the attachment feedback layout: a colour render target shaders do not
    /// read has it there alone. A texture without a storage view, or without a second element
    /// written here, leaves that element null, as every element starts, unless it displaced a
    /// texture, which may have had one: then it writes that element null, so nothing stale
    /// answers there. A null second element is written shader-read-only on every device, as
    /// [`Arrays::vacate_texture`] writes it: it holds no image, so its layout need only be one
    /// every device takes for a sampled image, which the feedback layout is not: a device without
    /// `VK_EXT_attachment_feedback_loop_layout` refuses it
    /// (`VUID-VkWriteDescriptorSet-descriptorType-04149`). Where it displaced, it writes both
    /// texel-buffer elements null too, which a texture buffer there may have held, but where
    /// `texels` gives them: a texture's rows (`crate::texture::TexelRows`), whose view each holds where
    /// it is not null. With `plane`,
    /// the texture's second plane and its layout, it writes set 2's element there, making set 2
    /// first where it is not yet ([`Arrays::plane_set_made`]); without, where it displaced and set
    /// 2 is made, it writes that element null. The
    /// descriptor-slot gauge rises where no object held the index. Its owner word, which
    /// [`Arrays::vacate_texture`] and [`Arrays::place_shadow`] take. Timed as one
    /// [`Metrics::texture_elements`](crate::Metrics::texture_elements).
    ///
    /// Err: [`Refusal::IndicesNotGranted`]; [`Error::Vulkan`] where set 2 cannot be made.
    ///
    /// # Safety
    ///
    /// Each view is live and of the device, of an image in that layout whenever work uses it,
    /// `looped` only where the set was made with the second elements and the image has the
    /// feedback usage, `plane` only where the device holds the second-plane array, and where it
    /// displaces, no work in flight uses the index's elements (the consumer's duty: Vulkan does
    /// not define that write).
    pub(crate) unsafe fn place_texture(
        &self,
        device: &ash::Device,
        counters: &Counters,
        index: u32,
        (sampled, storage, plane): (Option<Sampled>, Option<vk::ImageView>, Option<Sampled>),
        (looped, texels): (Option<vk::ImageView>, Option<[vk::BufferView; 2]>),
    ) -> Result<Owner, Error> {
        counters.time(Part::TextureElements, 0, || {
            // Set 2 before the index, so that a failure to make it places nothing.
            let planes = match plane {
                // SAFETY: the caller's contract.
                Some(_) => unsafe { self.plane_set_made(device, counters) }?,
                None => None,
            };
            let mut grants = lock(&self.grants);
            let Placed { owner, displaced } = grants.place(IndexClass::Texture, index)?;
            if !displaced {
                counters.rise(Gauge::DescriptorSlots);
            }
            let storage = storage.or(displaced.then(vk::ImageView::null));
            let second = match looped {
                Some(view) => Some((view, vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT)),
                None => displaced.then_some(NULL_SAMPLED),
            };
            let mut elements = Elements::texture(sampled, storage, second);
            elements.plane = match (plane, planes) {
                (Some(plane), Some(set)) => Some((set, plane)),
                (None, _) if displaced => self.plane_set().map(|set| (set, NULL_SAMPLED)),
                _ => None,
            };
            if displaced {
                self.unname(index);
            }
            elements.texels = texels.or(displaced.then_some([vk::BufferView::null(); 2]));
            // SAFETY: the caller's contract; the texture owns the index, and the lock is held.
            unsafe { self.write(device, index, &elements) };
            Ok(owner)
        })
    }

    /// Places a texture buffer at `index` ([`Grants::place`]) and writes its elements before
    /// another object can be placed there: the uniform texel-buffer array's with `views[0]` and
    /// the storage one's with `views[1]`, a null descriptor where a view is null. Where it
    /// displaced, it writes the index's texture elements null too (the sampled, the storage, the
    /// second and set 2's), which a texture there may have held. The
    /// descriptor-slot gauge rises where no object held the index. The index's entry of the swizzle
    /// table is `swizzle` from here. Its owner word, which [`Arrays::vacate_texels`] takes.
    ///
    /// Err: [`Refusal::IndicesNotGranted`].
    ///
    /// # Safety
    ///
    /// Each view is live and of the device whenever work uses it, and where it displaces, no work
    /// in flight uses the index's elements (the consumer's duty: Vulkan does not define that
    /// write).
    pub(crate) unsafe fn place_texels(
        &self,
        device: &ash::Device,
        counters: &Counters,
        (index, views): (u32, [vk::BufferView; 2]),
        swizzle: TexelSwizzle,
    ) -> Result<Owner, Error> {
        let mut grants = lock(&self.grants);
        let Placed { owner, displaced } = grants.place(IndexClass::Texture, index)?;
        if !displaced {
            counters.rise(Gauge::DescriptorSlots);
        }
        let mut elements = Elements::default();
        if displaced {
            let null = vk::ImageView::null();
            elements = Elements::texture(None, Some(null), Some(NULL_SAMPLED));
            elements.plane = self.plane_set().map(|set| (set, NULL_SAMPLED));
            self.unname(index);
        }
        elements.texels = Some(views);
        (self.tables).write(IndexTable::TexelSwizzles, index, swizzle.0);
        // SAFETY: the caller's contract; the texture buffer owns the index, and the lock is held.
        unsafe { self.write(device, index, &elements) };
        Ok(owner)
    }

    /// The texture buffer of `owner` goes from `index`: where it still owns the index, the index
    /// is free, its texel-buffer elements are null again and its entry of the swizzle table is each
    /// channel's own, and the descriptor-slot gauge falls.
    /// A displaced texture buffer's going touches nothing.
    ///
    /// # Safety
    ///
    /// No work in flight reads the texture buffer's elements.
    pub(crate) unsafe fn vacate_texels(
        &self,
        device: &ash::Device,
        counters: &Counters,
        (index, owner): (u32, Owner),
    ) {
        let mut grants = lock(&self.grants);
        if grants.vacate(IndexClass::Texture, index, owner) {
            (self.tables).write(IndexTable::TexelSwizzles, index, 0);
            let elements = Elements {
                texels: Some([vk::BufferView::null(); 2]),
                ..Elements::default()
            };
            // SAFETY: the caller's contract; the lock is held, so no object is placed there
            // before its elements are null.
            unsafe { self.write(device, index, &elements) };
            counters.fall(Gauge::DescriptorSlots);
        }
    }

    /// Whether the texture of `owner` still owns `index`: the elements there are its own, not a
    /// displacer's.
    pub(crate) fn owns_texture(&self, (index, owner): (u32, Owner)) -> bool {
        lock(&self.grants).owns(IndexClass::Texture, index, owner)
    }

    /// Writes the second element of the texture of `owner` at `index` with `view`, its view of its
    /// image's shadow, in `layout`, the shadow's home layout (shader-read-only, or general under
    /// unified image layouts), where the texture still owns the index: a draw reads an attachment
    /// through it on a device without the attachment feedback loop (`crate::shadow`). A displaced
    /// texture writes nothing: the element is its displacer's, which wrote it null.
    ///
    /// # Safety
    ///
    /// The set was made with the second elements, and `view` is live and of the device, of an
    /// image in that layout whenever work uses it, until the texture's elements are vacated.
    pub(crate) unsafe fn place_shadow(
        &self,
        device: &ash::Device,
        (index, owner): (u32, Owner),
        (view, layout): Sampled,
    ) {
        let grants = lock(&self.grants);
        if grants.owns(IndexClass::Texture, index, owner) {
            let elements = Elements {
                second: Some((view, layout)),
                ..Elements::default()
            };
            // SAFETY: the caller's contract; the texture owns the index, and the lock is held.
            unsafe { self.write(device, index, &elements) };
        }
    }

    /// The texture of `owner` goes from `index`: where it still owns the index, the index is free
    /// and its elements are null again (the second element too, where `second` says it may hold
    /// one, its texel-buffer elements where `texels` says it has rows there, and set 2's where
    /// set 2 is made), and the descriptor-slot gauge falls. A displaced texture's going touches
    /// nothing.
    ///
    /// # Safety
    ///
    /// No work in flight reads the texture's elements, and `second` holds only where the set was
    /// made with the second elements.
    pub(crate) unsafe fn vacate_texture(
        &self,
        device: &ash::Device,
        counters: &Counters,
        (index, owner): (u32, Owner),
        (second, texels): (bool, bool),
    ) {
        let mut grants = lock(&self.grants);
        if grants.vacate(IndexClass::Texture, index, owner) {
            let null = vk::ImageView::null();
            let mut elements = Elements::texture(None, Some(null), second.then_some(NULL_SAMPLED));
            elements.plane = self.plane_set().map(|set| (set, NULL_SAMPLED));
            elements.texels = texels.then_some([vk::BufferView::null(); 2]);
            self.unname(index);
            // SAFETY: the caller's contract; the lock is held, so no object is placed there
            // before its elements are null.
            unsafe { self.write(device, index, &elements) };
            counters.fall(Gauge::DescriptorSlots);
        }
    }

    /// Writes `elements` at `index` in one call ([`Arrays::update`]), set 1's and set 2's together;
    /// none where it names none.
    ///
    /// # Safety
    ///
    /// The grants' lock is held by a placement or a vacating of the index, which synchronizes the
    /// call's host access to both sets; each view is live and of the device, of an image in its
    /// layout whenever work uses it; and `elements` names the second element only where the set
    /// was made with the second elements.
    unsafe fn write(&self, device: &ash::Device, index: u32, elements: &Elements) {
        let image = |(view, layout): Sampled| {
            [vk::DescriptorImageInfo::default()
                .image_view(view)
                .image_layout(layout)]
        };
        let sampled = elements.sampled.map(image);
        let storage = (elements.storage).map(|view| image((view, vk::ImageLayout::GENERAL)));
        let second = elements.second.map(image);
        let plane = (elements.plane).map(|(set, plane)| (set, image(plane)));
        let texels = (elements.texels).map(|[uniform, storage]| ([uniform], [storage]));
        let (sampled_type, storage_type) = (
            vk::DescriptorType::SAMPLED_IMAGE,
            vk::DescriptorType::STORAGE_IMAGE,
        );
        let named = [
            (second.as_ref()).map(|info| {
                write(self.set, SAMPLED_BINDING, sampled_type, info)
                    .dst_array_element(index + TEXTURES)
            }),
            (sampled.as_ref()).map(|info| {
                write(self.set, SAMPLED_BINDING, sampled_type, info).dst_array_element(index)
            }),
            (storage.as_ref()).map(|info| {
                write(self.set, STORAGE_BINDING, storage_type, info).dst_array_element(index)
            }),
            (plane.as_ref())
                .map(|(set, info)| write(*set, 0, sampled_type, info).dst_array_element(index)),
            (texels.as_ref()).map(|(uniform, _)| {
                let ty = vk::DescriptorType::UNIFORM_TEXEL_BUFFER;
                texel_write(self.set, UNIFORM_TEXELS_BINDING, ty, uniform).dst_array_element(index)
            }),
            (texels.as_ref()).map(|(_, storage)| {
                let ty = vk::DescriptorType::STORAGE_TEXEL_BUFFER;
                texel_write(self.set, STORAGE_TEXELS_BINDING, ty, storage).dst_array_element(index)
            }),
        ];
        let mut writes = [vk::WriteDescriptorSet::default(); ELEMENT_WRITES];
        let mut count = 0;
        for write in named.into_iter().flatten() {
            writes[count] = write;
            count += 1;
        }
        if count > 0 {
            // SAFETY: the caller's contract; the bindings are update-after-bind and
            // update-unused-while-pending, so elements of other owners may be written meanwhile,
            // each element written is the index's owner's alone, and a null image or buffer view is
            // a null descriptor under `nullDescriptor`.
            unsafe { self.update(device, &writes[..count]) };
        }
    }

    /// The one `vkUpdateDescriptorSets` call through which every write of set 1 and set 2 goes
    /// once they are made: `writes`, then, for each image array whose last write of them names a
    /// view, a null descriptor at the array's own null element ([`SAMPLED_NULL`],
    /// [`STORAGE_NULL`], [`PLANE_NULL`]). So no call leaves a view an image array's last write:
    /// after one that does, a driver's precise occlusion queries count their last draw alone, in
    /// bursts (the runtime's README, Known gaps of textures).
    ///
    /// # Safety
    ///
    /// `writes` are valid, at most [`ELEMENT_WRITES`] where one names an image view, and the
    /// grants' lock is held, which synchronizes the call's host access to both sets and to the
    /// null elements.
    unsafe fn update(&self, device: &ash::Device, writes: &[vk::WriteDescriptorSet<'_>]) {
        // The set of each image array whose last write names a view: the sampled textures', the
        // storage textures', the second planes'.
        let mut views = [None; 3];
        for write in writes {
            let array = match (write.dst_set == self.set, write.dst_binding) {
                (true, SAMPLED_BINDING) => 0,
                (true, STORAGE_BINDING) => 1,
                (false, _) => 2,
                (true, _) => continue,
            };
            // SAFETY: an image write points at as many infos as it writes, one at least.
            let last = unsafe { *write.p_image_info.add(write.descriptor_count as usize - 1) };
            views[array] = (last.image_view != vk::ImageView::null()).then_some(write.dst_set);
        }
        let sampled = [vk::DescriptorImageInfo::default().image_layout(NULL_SAMPLED.1)];
        let storage = [vk::DescriptorImageInfo::default().image_layout(vk::ImageLayout::GENERAL)];
        let nulls = [
            (
                SAMPLED_BINDING,
                vk::DescriptorType::SAMPLED_IMAGE,
                SAMPLED_NULL,
                &sampled,
            ),
            (
                STORAGE_BINDING,
                vk::DescriptorType::STORAGE_IMAGE,
                STORAGE_NULL,
                &storage,
            ),
            (0, vk::DescriptorType::SAMPLED_IMAGE, PLANE_NULL, &sampled),
        ];
        let mut ended = [vk::WriteDescriptorSet::default(); ELEMENT_WRITES + 3];
        let mut writes = writes;
        if views.iter().any(Option::is_some) {
            let mut count = writes.len();
            ended[..count].copy_from_slice(writes);
            for (set, (binding, ty, element, info)) in views.into_iter().zip(nulls) {
                if let Some(set) = set {
                    ended[count] = write(set, binding, ty, info).dst_array_element(element);
                    count += 1;
                }
            }
            writes = &ended[..count];
        }
        #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
        self.record(writes);
        // SAFETY: the caller's contract; no shader reads a null element, and only this call, under
        // the grants' lock, writes it.
        unsafe { device.update_descriptor_sets(writes, &[]) };
    }

    /// For the device tests: keeps `writes`, a call of [`Arrays::update`], in [`Arrays::calls`],
    /// but a call of samplers.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    fn record(&self, writes: &[vk::WriteDescriptorSet<'_>]) {
        let written: Vec<Written> = (writes.iter())
            .filter(|write| write.descriptor_type != vk::DescriptorType::SAMPLER)
            .map(|write| {
                let last = write.descriptor_count as usize - 1;
                // SAFETY: each write points at as many image infos or texel-buffer views as it
                // writes, one at least, alive through the call.
                let null = unsafe {
                    match write.p_image_info.is_null() {
                        false => {
                            (*write.p_image_info.add(last)).image_view == vk::ImageView::null()
                        }
                        true => *write.p_texel_buffer_view.add(last) == vk::BufferView::null(),
                    }
                };
                (
                    write.dst_set,
                    write.dst_binding,
                    write.dst_array_element,
                    null,
                )
            })
            .collect();
        if !written.is_empty() {
            lock(&self.calls).push(written);
        }
    }

    /// For the device tests: how many `vkUpdateDescriptorSets` calls wrote an image or a
    /// texel-buffer array ([`Arrays::update`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn updates(&self) -> u64 {
        lock(&self.calls).len() as u64
    }

    /// For the device tests: each such call, each of its writes in the call's order.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn calls(&self) -> Vec<Vec<Written>> {
        lock(&self.calls).clone()
    }

    /// Places a sampler state or a constexpr sampler at `index` ([`Grants::place`]) and writes its
    /// elements before another object can be placed there: each of `elements`, `(array,
    /// sampler)`, the array 0 plain, 1 comparison and 2 integer texture, the array's default where
    /// the sampler is `None`. An array not listed keeps its element, its default, unless the
    /// object displaced another: then that element is written its default too. The
    /// descriptor-slot gauge rises where no object held the index. Its owner word.
    ///
    /// Err: [`Refusal::IndicesNotGranted`].
    ///
    /// # Safety
    ///
    /// Each sampler is live and of the device whenever work uses it, and where it displaces, no
    /// work in flight uses an element it writes (the consumer's duty: Vulkan does not define that
    /// write).
    pub(crate) unsafe fn place_samplers(
        &self,
        device: &ash::Device,
        counters: &Counters,
        index: u32,
        elements: &[(usize, Option<vk::Sampler>)],
    ) -> Result<Owner, Error> {
        let mut grants = lock(&self.grants);
        // SAFETY: the caller's contract, and the lock is held.
        unsafe { self.place_samplers_locked(&mut grants, device, counters, index, elements) }
    }

    /// One more pipeline state numbers the constexpr sampler of `owner` at `index`. Where the
    /// constexpr sampler still owns the index, writes `added`, the elements of the arrays the
    /// state adds, as [`Arrays::place_samplers`] does, and answers `owner`. Where another object
    /// took the index since, the state's numbering is a placement like any other: it places the
    /// constexpr sampler there again with `all`, every element it holds, and answers the new
    /// owner word.
    ///
    /// Err: [`Refusal::IndicesNotGranted`].
    ///
    /// # Safety
    ///
    /// No pending work uses an element of `added`, each sampler is live and of the device
    /// whenever work uses it, and where it displaces, no work in flight uses an element it
    /// writes (the consumer's duty: Vulkan does not define that write).
    pub(crate) unsafe fn hold_samplers(
        &self,
        device: &ash::Device,
        counters: &Counters,
        (index, owner): (u32, Owner),
        added: &[(usize, Option<vk::Sampler>)],
        all: &[(usize, Option<vk::Sampler>)],
    ) -> Result<Owner, Error> {
        let mut grants = lock(&self.grants);
        if grants.owns(IndexClass::Sampler, index, owner) {
            // SAFETY: the caller's contract; the object owns the index, and the lock is held.
            unsafe { self.write_samplers(device, counters, index, added) };
            return Ok(owner);
        }
        // SAFETY: the caller's contract, and the lock is held.
        unsafe { self.place_samplers_locked(&mut grants, device, counters, index, all) }
    }

    /// [`Arrays::place_samplers`] under the grants' lock, `grants`.
    ///
    /// # Safety
    ///
    /// As [`Arrays::place_samplers`]; `grants` is the guard of `self.grants`.
    unsafe fn place_samplers_locked(
        &self,
        grants: &mut Grants,
        device: &ash::Device,
        counters: &Counters,
        index: u32,
        elements: &[(usize, Option<vk::Sampler>)],
    ) -> Result<Owner, Error> {
        let Placed { owner, displaced } = grants.place(IndexClass::Sampler, index)?;
        if !displaced {
            counters.rise(Gauge::DescriptorSlots);
        }
        // Where it displaced another object, the arrays it does not name take their defaults.
        let mut every = DEFAULTS;
        let elements: &[_] = match displaced {
            true => {
                for &(array, sampler) in elements {
                    every[array].1 = sampler;
                }
                &every
            }
            false => elements,
        };
        // SAFETY: the caller's contract; the object owns the index, and the lock is held.
        unsafe { self.write_samplers(device, counters, index, elements) };
        Ok(owner)
    }

    /// The sampler state or constexpr sampler of `owner` goes from `index`: where it still owns
    /// the index, the index is free and each array's element its default again, and the
    /// descriptor-slot gauge falls. A displaced object's going touches nothing.
    ///
    /// # Safety
    ///
    /// No work in flight reads the object's elements.
    pub(crate) unsafe fn vacate_samplers(
        &self,
        device: &ash::Device,
        counters: &Counters,
        index: u32,
        owner: Owner,
    ) {
        let mut grants = lock(&self.grants);
        if grants.vacate(IndexClass::Sampler, index, owner) {
            // SAFETY: the caller's contract; the lock is held, so no object is placed there
            // before every element is its default.
            unsafe { self.write_samplers(device, counters, index, &DEFAULTS) };
            counters.fall(Gauge::DescriptorSlots);
        }
    }

    /// Places a variant of a sampler state at a variant element no variant holds and writes its
    /// elements there, each of `elements` as [`Arrays::place_samplers`] writes them: its index,
    /// which no grant reaches.
    ///
    /// Err: [`Limit::LodClampVariants`] where every variant element is held.
    ///
    /// # Safety
    ///
    /// Each sampler is live and of the device whenever work uses it.
    pub(crate) unsafe fn place_variant(
        &self,
        device: &ash::Device,
        counters: &Counters,
        elements: &[(usize, Option<vk::Sampler>)],
    ) -> Result<u32, Error> {
        let mut grants = lock(&self.grants);
        let index = (grants.variants.pop()).ok_or(Error::Limit(Limit::LodClampVariants {
            max: SAMPLER_VARIANTS,
        }))?;
        // SAFETY: the caller's contract; no variant held the element, so no work uses it, and the
        // lock is held.
        unsafe { self.write_samplers(device, counters, index, elements) };
        Ok(index)
    }

    /// The variant at variant element `index` goes: each array's element is its default again and
    /// the element is free.
    ///
    /// # Safety
    ///
    /// `index` is a variant element a variant held, and no work in flight reads its elements.
    pub(crate) unsafe fn vacate_variant(
        &self,
        device: &ash::Device,
        counters: &Counters,
        index: u32,
    ) {
        let mut grants = lock(&self.grants);
        // SAFETY: the caller's contract; the lock is held, so no variant is placed there before
        // every element is its default.
        unsafe { self.write_samplers(device, counters, index, &DEFAULTS) };
        grants.variants.push(index);
    }

    /// Places the `levels` levels of a texture at a run of the storage-texture array's level
    /// elements no texture holds ([`LevelRuns`]) and writes `views`, each a single-level storage
    /// view of its level, at the run's elements in order; the run's other elements stay null. The
    /// level-elements gauge rises. The run's first element, which no grant reaches.
    ///
    /// Err: [`Limit::LevelElements`] where no free run holds as many levels.
    ///
    /// # Safety
    ///
    /// `levels` is 1 to 15, and `views` are as many or none, each live and of the device, of an
    /// image in the general layout whenever work uses it, until the run is vacated
    /// ([`Arrays::vacate_levels`]).
    pub(crate) unsafe fn place_levels(
        &self,
        device: &ash::Device,
        counters: &Counters,
        levels: u32,
        views: &[vk::ImageView],
    ) -> Result<u32, Error> {
        let mut grants = lock(&self.grants);
        let first = (grants.runs.take(levels)).ok_or(Error::Limit(Limit::LevelElements {
            max: LEVEL_ELEMENTS,
        }))?;
        counters.rise(Gauge::LevelElements);
        // SAFETY: the caller's contract; no texture held the run, so no work uses it, and the
        // lock is held.
        unsafe { self.write_storage(device, first, views) };
        Ok(first)
    }

    /// Writes the storage element of the texture of `owner` at `index` with `view`, where the
    /// texture still owns the index. It goes as the texture vacates the index.
    ///
    /// # Safety
    ///
    /// `view` is live and of the device, of an image in the general layout whenever work uses it,
    /// until the index is vacated ([`Arrays::vacate_texture`]), and no pending work uses the
    /// element.
    pub(crate) unsafe fn place_stored(
        &self,
        device: &ash::Device,
        (index, owner): (u32, Owner),
        view: vk::ImageView,
    ) {
        let grants = lock(&self.grants);
        if grants.owns(IndexClass::Texture, index, owner) {
            // SAFETY: the caller's contract; the lock is held.
            unsafe { self.write_storage(device, index, &[view]) };
        }
    }

    /// Names a run of level elements of the texture of `owner` at `index` in `table`, the textures'
    /// level table or that of their 64-bit views, as `entry`, where the texture still owns the
    /// index. The entry goes as the texture vacates the index, or as another object displaces it
    /// there.
    ///
    /// The run stays the texture's until then, and no pending work reads the entry but by a level
    /// of a texture no program declared: the texture takes its entry at the first launch that may
    /// read it.
    pub(crate) fn name_levels(
        &self,
        table: IndexTable,
        (index, owner): (u32, Owner),
        entry: HandleLevels,
    ) {
        let grants = lock(&self.grants);
        if grants.owns(IndexClass::Texture, index, owner) {
            (self.tables).write(table, index, entry.0);
        }
    }

    /// Clears what [`name_levels`](Self::name_levels) wrote of `index`, whose texture leaves it. The
    /// caller holds the grants' lock.
    fn unname(&self, index: u32) {
        (self.tables).write(IndexTable::HandleLevels, index, 0);
        (self.tables).write(IndexTable::HandleWords, index, 0);
    }

    /// The texture of `levels` levels whose run is at `first` goes: each of its elements is null
    /// again, the run is free, and the level-elements gauge falls.
    ///
    /// # Safety
    ///
    /// `first` is the first element of the run a texture of `levels` levels held, and no work in
    /// flight reads its elements.
    pub(crate) unsafe fn vacate_levels(
        &self,
        device: &ash::Device,
        counters: &Counters,
        (first, levels): (u32, u32),
    ) {
        let mut grants = lock(&self.grants);
        let null = vec![vk::ImageView::null(); levels as usize];
        // SAFETY: the caller's contract; the lock is held, so no texture is placed at the run
        // before its elements are null.
        unsafe { self.write_storage(device, first, &null) };
        grants.runs.give(first, levels);
        counters.fall(Gauge::LevelElements);
    }

    /// Free fetch-tail slots currently available for unswizzled attachment fetches.
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn free_fetches(&self) -> usize {
        lock(&self.grants).fetches.len()
    }

    /// The free elements of set 2 past its textures ([`Arrays::place_plane_fetch`]).
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    pub(crate) fn free_plane_fetches(&self) -> usize {
        lock(&self.grants).plane_fetches.len()
    }

    /// Places an unswizzled fetch view in the fetch tail.
    ///
    /// # Safety
    ///
    /// `sampled.0` is live and of `device`, in `sampled.1` whenever work reads the slot.
    pub(crate) unsafe fn place_fetched(
        &self,
        device: &ash::Device,
        sampled: Sampled,
    ) -> Option<u32> {
        let mut grants = lock(&self.grants);
        let element = grants.fetches.pop()?;
        // SAFETY: the caller's contract; the lock is held and no work uses the free slot.
        unsafe { self.write_sampled(device, (self.set, SAMPLED_BINDING), element, sampled) };
        Some(element)
    }

    /// Vacates `element` in the fetch tail and writes it null.
    ///
    /// # Safety
    ///
    /// `element` came from [`Arrays::place_fetched`] and no work in flight reads it.
    pub(crate) unsafe fn vacate_fetched(&self, device: &ash::Device, element: u32) {
        let mut grants = lock(&self.grants);
        // SAFETY: the caller's contract; the lock is held.
        unsafe { self.write_sampled(device, (self.set, SAMPLED_BINDING), element, NULL_SAMPLED) };
        grants.fetches.push(element);
    }

    /// Places `sampled`, an alpha plane's view, at an element of set 2 past its textures, set 2
    /// made where it is not yet ([`Arrays::plane_set_made`]); `None` where every one is taken or
    /// the device holds no second-plane array.
    ///
    /// Err: [`Error::Vulkan`] where set 2 cannot be made.
    ///
    /// # Safety
    ///
    /// `sampled.0` is live and of `device`, in `sampled.1` whenever work reads the element.
    pub(crate) unsafe fn place_plane_fetch(
        &self,
        device: &ash::Device,
        counters: &Counters,
        sampled: Sampled,
    ) -> Result<Option<u32>, Error> {
        // SAFETY: the device is the set's.
        let Some(set) = unsafe { self.plane_set_made(device, counters) }? else {
            return Ok(None);
        };
        let mut grants = lock(&self.grants);
        let Some(element) = grants.plane_fetches.pop() else {
            return Ok(None);
        };
        // SAFETY: the caller's contract; the lock is held and no work uses the free element.
        unsafe { self.write_sampled(device, (set, 0), element, sampled) };
        Ok(Some(element))
    }

    /// Vacates `element` of set 2 past its textures and writes it null.
    ///
    /// # Safety
    ///
    /// `element` came from [`Arrays::place_plane_fetch`] and no work in flight reads it.
    pub(crate) unsafe fn vacate_plane_fetch(&self, device: &ash::Device, element: u32) {
        let set = self.plane_set();
        let mut grants = lock(&self.grants);
        if let Some(set) = set {
            // SAFETY: the caller's contract; the lock is held.
            unsafe { self.write_sampled(device, (set, 0), element, NULL_SAMPLED) };
        }
        grants.plane_fetches.push(element);
    }

    /// Writes a view and its layout at `element` of the sampled-texture array `binding` of `set`.
    ///
    /// # Safety
    ///
    /// The grants' lock is held, `element` is within the array and no work in flight reads it, and
    /// the view is null (under `nullDescriptor`) or live in the layout given whenever work reads
    /// it.
    unsafe fn write_sampled(
        &self,
        device: &ash::Device,
        (set, binding): (vk::DescriptorSet, u32),
        element: u32,
        (view, layout): Sampled,
    ) {
        let info = [vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(layout)];
        let update = write(set, binding, vk::DescriptorType::SAMPLED_IMAGE, &info);
        // SAFETY: the caller's contract.
        unsafe { self.update(device, &[update.dst_array_element(element)]) };
    }

    /// Writes `views` at the storage-texture array's elements from `first`, in the general layout,
    /// a null descriptor where a view is null.
    ///
    /// # Safety
    ///
    /// The grants' lock is held by a placement or a vacating of the elements, no pending work uses
    /// them, and each view is live and of the device whenever work uses it.
    unsafe fn write_storage(&self, device: &ash::Device, first: u32, views: &[vk::ImageView]) {
        if views.is_empty() {
            return;
        }
        let infos: Vec<vk::DescriptorImageInfo> = (views.iter())
            .map(|&view| {
                vk::DescriptorImageInfo::default()
                    .image_view(view)
                    .image_layout(vk::ImageLayout::GENERAL)
            })
            .collect();
        let write = write(
            self.set,
            STORAGE_BINDING,
            vk::DescriptorType::STORAGE_IMAGE,
            &infos,
        )
        .dst_array_element(first);
        // SAFETY: the caller's contract; the binding is update-after-bind and
        // update-unused-while-pending, so elements of other owners may be written meanwhile, and
        // a null image view is a null descriptor under `nullDescriptor`.
        unsafe { self.update(device, &[write]) };
    }

    /// Writes elements at `index` of the sampler arrays, each `(array, sampler)`, an array listed
    /// once at most, the array 0 plain, 1 comparison, 2 integer texture and 3 border: the array's
    /// default where the sampler is `None`. An element that holds that sampler already is not
    /// written: an equal sampler state, whose create infos share the device's `VkSampler`s, placed
    /// at the index of one that pending work still reads writes nothing. The elements not listed
    /// are left as they are.
    ///
    /// # Safety
    ///
    /// The grants' lock is held by a placement, an addition or a vacating of the index or of the
    /// variant element, no pending work uses an element it changes, and each sampler is live and
    /// of the device whenever work uses it.
    unsafe fn write_samplers(
        &self,
        device: &ash::Device,
        counters: &Counters,
        index: u32,
        elements: &[(usize, Option<vk::Sampler>)],
    ) {
        let defaults = [self.plain, self.compare, self.plain, self.plain];
        let mut all = lock(&self.samplers);
        let held = &mut all[index as usize];
        let mut infos = [[vk::DescriptorImageInfo::default(); 1]; SAMPLER_ARRAYS as usize];
        let mut arrays = [0; SAMPLER_ARRAYS as usize];
        let mut changed = 0;
        for &(array, sampler) in elements {
            let resolved = sampler.unwrap_or(defaults[array]);
            if held[array] == resolved {
                continue;
            }
            held[array] = resolved;
            counters.count(Metric::SamplerElementWrites);
            infos[changed] = [vk::DescriptorImageInfo::default().sampler(resolved)];
            arrays[changed] = array as u32;
            changed += 1;
        }
        if changed == 0 {
            return;
        }
        let mut writes = [vk::WriteDescriptorSet::default(); SAMPLER_ARRAYS as usize];
        for ((slot, array), info) in writes.iter_mut().zip(arrays).zip(&infos) {
            *slot = write(
                self.set,
                SAMPLER_BINDINGS[array as usize],
                vk::DescriptorType::SAMPLER,
                info,
            )
            .dst_array_element(index);
        }
        // SAFETY: the caller's contract; the bindings are update-after-bind and
        // update-unused-while-pending, so elements of other owners may be written meanwhile.
        unsafe { self.update(device, &writes[..changed]) };
    }

    /// Destroys set 1.
    ///
    /// # Safety
    ///
    /// The device is idle, and no pipeline layout made with [`Arrays::set_layouts`] is used again.
    pub(crate) unsafe fn destroy(&self, device: &ash::Device, counters: &Counters) {
        let made = Made {
            first: Some(self.first),
            smaller: self.smaller,
            layout: Some(self.layout),
            pool: Some(self.pool),
            plain: Some(self.plain),
            compare: Some(self.compare),
            planes_layout: self.planes_layout,
            inputs: self.inputs,
        };
        // SAFETY: the caller's contract; destroying set 2's pool frees its set.
        unsafe {
            if let Some(&(pool, _)) = self.planes.get() {
                device.destroy_descriptor_pool(pool, None);
                counters.fall(Gauge::SecondPlaneSets);
            }
            made.destroy(device, counters);
        }
    }
}

/// What [`Arrays::new`] has made so far.
#[derive(Default)]
struct Made {
    first: Option<vk::DescriptorSetLayout>,
    smaller: [Option<vk::DescriptorSetLayout>; Size::SMALLER],
    layout: Option<vk::DescriptorSetLayout>,
    pool: Option<vk::DescriptorPool>,
    plain: Option<vk::Sampler>,
    compare: Option<vk::Sampler>,
    planes_layout: Option<vk::DescriptorSetLayout>,
    /// Set 3's layout and set 2's in a pipeline that reads it ([`Arrays`]'s `inputs`).
    inputs: Option<[vk::DescriptorSetLayout; 2]>,
}

impl Made {
    /// # Safety
    ///
    /// As [`Arrays::new`].
    unsafe fn make(
        &mut self,
        device: &ash::Device,
        counters: &Counters,
        (buffers, planes, inputs, mut fetch_elements): (u32, bool, u32, u32),
    ) -> Result<Arrays, Error> {
        let bindings = buffer_bindings(buffers);
        let first = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: the device is live.
        unsafe { supported(device, &first, 0) }?;
        // SAFETY: the device is live.
        let first = unsafe { device.create_descriptor_set_layout(&first, None) }
            .map_err(Error::vulkan("vkCreateDescriptorSetLayout"))?;
        self.first = Some(first);
        if buffers > 0 {
            for (made, slots) in self.smaller.iter_mut().zip(Size::SLOTS) {
                let bindings: Vec<_> = (bindings.iter().copied())
                    .filter(|binding| binding.binding % KERNEL_BUFFER_BINDINGS < slots)
                    .collect();
                let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
                // SAFETY: the device is live, and it supports the layout these bindings are of.
                let layout = unsafe { device.create_descriptor_set_layout(&info, None) }
                    .map_err(Error::vulkan("vkCreateDescriptorSetLayout"))?;
                *made = Some(layout);
            }
        }
        // SAFETY: the device is live, with the update-after-bind features of each binding's type
        // (the floor's). Fall back to no fetch tail if layout support refuses the extra slots.
        let make_layout = |fetch| {
            with_arrays_layout(layout_counts(fetch), |info| unsafe {
                supported(device, info, 1)?;
                device
                    .create_descriptor_set_layout(info, None)
                    .map_err(Error::vulkan("vkCreateDescriptorSetLayout"))
            })
        };
        let layout = make_layout(fetch_elements).or_else(|e| match (e, fetch_elements > 0) {
            (Error::BelowFloor(_), true) => {
                fetch_elements = 0;
                make_layout(0)
            }
            (e, _) => Err(e),
        })?;
        self.layout = Some(layout);
        // Set 2's layout where the device's limits hold the array and the device answers the
        // layout supported; none otherwise, and the runtime makes no texture with a second plane.
        if planes {
            // SAFETY: the device is live, with the sampled-image update-after-bind feature (the
            // floor's).
            self.planes_layout = unsafe {
                with_planes_layout(|info| match supported(device, info, SECOND_PLANE_SET) {
                    Ok(()) => (device.create_descriptor_set_layout(info, None))
                        .map(Some)
                        .map_err(Error::vulkan("vkCreateDescriptorSetLayout")),
                    Err(_) => Ok(None),
                })
            }?;
        }
        // Set 3's layout and, where the device made no set 2 layout, an empty one for set 2.
        if inputs > 0 {
            // SAFETY: the device is live.
            let made = unsafe {
                with_inputs_layout(inputs, |info| {
                    supported(device, info, INPUT_ATTACHMENT_SET)?;
                    device
                        .create_descriptor_set_layout(info, None)
                        .map_err(Error::vulkan("vkCreateDescriptorSetLayout"))
                })
            }?;
            let second = match self.planes_layout {
                Some(planes) => Ok(planes),
                // SAFETY: the device is live.
                None => unsafe {
                    device.create_descriptor_set_layout(
                        &vk::DescriptorSetLayoutCreateInfo::default(),
                        None,
                    )
                }
                .map_err(Error::vulkan("vkCreateDescriptorSetLayout")),
            };
            match second {
                Ok(second) => self.inputs = Some([made, second]),
                Err(error) => {
                    // SAFETY: nothing uses the layout.
                    unsafe { device.destroy_descriptor_set_layout(made, None) };
                    return Err(error);
                }
            }
        }
        // Each binding's elements: Vulkan adds up the sizes of one type.
        let counts = layout_counts(fetch_elements);
        let sizes: [_; BINDINGS.len()] = std::array::from_fn(|index| vk::DescriptorPoolSize {
            ty: BINDINGS[index].1,
            descriptor_count: counts[index],
        });
        let info = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
            .max_sets(1)
            .pool_sizes(&sizes);
        // SAFETY: the device is live.
        let pool = unsafe { device.create_descriptor_pool(&info, None) }
            .map_err(Error::vulkan("vkCreateDescriptorPool"))?;
        self.pool = Some(pool);
        let layouts = [layout];
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&layouts);
        // SAFETY: the pool is the device's, sized for one set of this layout.
        let set = unsafe { device.allocate_descriptor_sets(&info) }
            .map_err(Error::vulkan("vkAllocateDescriptorSets"))?[0];
        let default = |compare: bool| {
            let info = vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::NEAREST)
                .min_filter(vk::Filter::NEAREST)
                .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .max_lod(vk::LOD_CLAMP_NONE)
                .compare_enable(compare)
                .compare_op(vk::CompareOp::NEVER);
            // SAFETY: the device is live.
            let sampler = unsafe { device.create_sampler(&info, None) }
                .map_err(Error::vulkan("vkCreateSampler"))?;
            counters.rise(Gauge::DeviceSamplers);
            Ok::<_, Error>(sampler)
        };
        let plain = default(false)?;
        self.plain = Some(plain);
        let compare = default(true)?;
        self.compare = Some(compare);
        // SAFETY: the set is the device's and no command buffer uses it yet.
        unsafe { fill(device, set, plain, compare, fetch_elements) };
        let mut grants = Grants::new();
        grants.fetches = (SAMPLED_ELEMENTS..SAMPLED_ELEMENTS + fetch_elements)
            .rev()
            .collect();
        Ok(Arrays {
            first,
            smaller: self.smaller,
            layout,
            pool,
            set,
            planes_layout: self.planes_layout,
            inputs: self.inputs,
            planes: crate::made::Made::default(),
            plain,
            compare,
            fetch_elements,
            grants: Mutex::new(grants),
            tables: IndexTables::default(),
            samplers: Mutex::new(
                vec![[plain, compare, plain, plain]; SAMPLER_ELEMENTS as usize].into_boxed_slice(),
            ),
            #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
            calls: Mutex::new(Vec::new()),
        })
    }

    /// # Safety
    ///
    /// The device is idle, and nothing made from these objects is used again.
    unsafe fn destroy(&self, device: &ash::Device, counters: &Counters) {
        // SAFETY: the caller's contract; destroying the pool frees its set.
        unsafe {
            for sampler in [self.plain, self.compare].into_iter().flatten() {
                device.destroy_sampler(sampler, None);
                counters.fall(Gauge::DeviceSamplers);
            }
            if let Some(pool) = self.pool {
                device.destroy_descriptor_pool(pool, None);
            }
            // Set 2's layout in a pipeline that reads set 3 is destroyed here where it is its own,
            // the empty one, and below where it is the second-plane array's.
            if let Some([inputs, second]) = self.inputs {
                device.destroy_descriptor_set_layout(inputs, None);
                if Some(second) != self.planes_layout {
                    device.destroy_descriptor_set_layout(second, None);
                }
            }
            let others = [self.planes_layout, self.layout, self.first];
            for layout in others.into_iter().chain(self.smaller).flatten() {
                device.destroy_descriptor_set_layout(layout, None);
            }
        }
    }
}

/// Set 0's bindings on a device that binds a kernel's buffer arguments
/// (`DeviceProfile::binds_kernel_buffers`): one storage buffer for each of Metal's 31 buffer
/// slots, at the compute stage alone, bindings `0..31`. A kernel reads the first of them, one
/// for each buffer argument it reaches through its storage view, in slot order (the translator's
/// dense set 0); a draw's stages read none.
///
/// On a device whose kernels read constant-space arguments through uniform buffers
/// (`Core::constant_views`) `count` is twice that, bindings `31..62` one uniform
/// buffer each, binding `31 + k` for a kernel whose `k`-th bound slot is such an argument.
pub(crate) fn buffer_bindings(count: u32) -> Vec<vk::DescriptorSetLayoutBinding<'static>> {
    (0..count)
        .map(|binding| {
            let ty = match binding < KERNEL_BUFFER_BINDINGS {
                true => vk::DescriptorType::STORAGE_BUFFER,
                false => vk::DescriptorType::UNIFORM_BUFFER,
            };
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(ty)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        })
        .collect()
}

/// Runs `f` with set 1's layout, `counts` elements in each binding of [`BINDINGS`].
pub(crate) fn with_arrays_layout<R>(
    counts: [u32; 8],
    f: impl FnOnce(&vk::DescriptorSetLayoutCreateInfo) -> R,
) -> R {
    let bindings: [_; 8] = std::array::from_fn(|index| {
        let (binding, ty, _) = BINDINGS[index];
        vk::DescriptorSetLayoutBinding::default()
            .binding(binding)
            .descriptor_type(ty)
            .descriptor_count(counts[index])
            .stage_flags(vk::ShaderStageFlags::ALL)
    });
    with_partial_layout(&bindings, true, f)
}

/// Runs `f` with the layout of `bindings`, each partially bound, and, where `late`, updated after
/// bind, also while work that uses the set is pending.
fn with_partial_layout<R>(
    bindings: &[vk::DescriptorSetLayoutBinding],
    late: bool,
    f: impl FnOnce(&vk::DescriptorSetLayoutCreateInfo) -> R,
) -> R {
    use vk::DescriptorBindingFlags as B;
    use vk::DescriptorSetLayoutCreateFlags as L;
    let (updates, flags) = match late {
        true => (
            B::UPDATE_AFTER_BIND | B::UPDATE_UNUSED_WHILE_PENDING,
            L::UPDATE_AFTER_BIND_POOL,
        ),
        false => (B::empty(), L::empty()),
    };
    let each = vec![B::PARTIALLY_BOUND | updates; bindings.len()];
    let mut binding_flags =
        vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&each);
    let info = vk::DescriptorSetLayoutCreateInfo::default()
        .flags(flags)
        .bindings(bindings)
        .push_next(&mut binding_flags);
    f(&info)
}

/// The floor's last item, asked of the created device: the device supports the layout `info` of
/// set `set` (`vkGetDescriptorSetLayoutSupport`), which the limits alone do not promise. Else the
/// device is below the floor, [`Missing::SetLayout`].
///
/// # Safety
///
/// `device` is live, with the features `info` needs.
pub(crate) unsafe fn supported(
    device: &ash::Device,
    info: &vk::DescriptorSetLayoutCreateInfo,
    set: u32,
) -> Result<(), Error> {
    let mut support = vk::DescriptorSetLayoutSupport::default();
    // SAFETY: the caller's contract.
    unsafe { device.get_descriptor_set_layout_support(info, &mut support) };
    match support.supported == vk::TRUE {
        true => Ok(()),
        false => Err(Error::BelowFloor(BelowFloor {
            missing: vec![Missing::SetLayout { set }],
        })),
    }
}

/// Runs `f` with set 2's layout, the second-plane array's: binding 0, [`PLANE_ELEMENTS`] sampled images
/// at every stage, partially bound and updated after bind, also while work that uses the set is
/// pending, as set 1's arrays are.
pub(crate) fn with_planes_layout<R>(f: impl FnOnce(&vk::DescriptorSetLayoutCreateInfo) -> R) -> R {
    let bindings = [vk::DescriptorSetLayoutBinding::default()
        .binding(0)
        .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
        .descriptor_count(PLANE_ELEMENTS)
        .stage_flags(vk::ShaderStageFlags::ALL)];
    with_partial_layout(&bindings, true, f)
}

/// Runs `f` with set 3's layout, the input attachments' ([`INPUT_ATTACHMENT_SET`]): binding `c`
/// the input attachment of colour attachment `c`, for each `c` below `count`
/// (`floor::Capabilities::in_place_colors`), at the
/// fragment stage, partially bound, so a pass writes those of its colours that are their own
/// inputs alone (`crate::render_pass`). Input attachments are not updated after bind: a pass
/// writes its set before its first draw that reads it, and its command buffer keeps the set until
/// it retires (`crate::bound`).
pub(crate) fn with_inputs_layout<R>(
    count: u32,
    f: impl FnOnce(&vk::DescriptorSetLayoutCreateInfo) -> R,
) -> R {
    let bindings: Vec<_> = (0..count.min(IN_PLACE_COLORS))
        .map(|binding| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(vk::DescriptorType::INPUT_ATTACHMENT)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
        })
        .collect();
    with_partial_layout(&bindings, false, f)
}

/// Set 2's pool and its one set, of `layout` ([`with_planes_layout`]), every element written a
/// null descriptor.
///
/// Err: [`Error::Vulkan`] where the device makes no pool or set; nothing is left made.
///
/// # Safety
///
/// `layout` is `device`'s set 2 layout, and `nullDescriptor` is enabled.
pub(crate) unsafe fn make_plane_set(
    device: &ash::Device,
    layout: vk::DescriptorSetLayout,
) -> Result<(vk::DescriptorPool, vk::DescriptorSet), Error> {
    let sizes = [vk::DescriptorPoolSize {
        ty: vk::DescriptorType::SAMPLED_IMAGE,
        descriptor_count: PLANE_ELEMENTS,
    }];
    let info = vk::DescriptorPoolCreateInfo::default()
        .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
        .max_sets(1)
        .pool_sizes(&sizes);
    // SAFETY: the device is live.
    let pool = unsafe { device.create_descriptor_pool(&info, None) }
        .map_err(Error::vulkan("vkCreateDescriptorPool"))?;
    let layouts = [layout];
    let info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(&layouts);
    // SAFETY: the pool is the device's, sized for one set of this layout.
    let set = match unsafe { device.allocate_descriptor_sets(&info) } {
        Ok(sets) => sets[0],
        Err(result) => {
            // SAFETY: nothing uses the pool.
            unsafe { device.destroy_descriptor_pool(pool, None) };
            return Err(Error::Vulkan {
                call: "vkAllocateDescriptorSets",
                result,
            });
        }
    };
    let nulls = vec![
        vk::DescriptorImageInfo::default()
            .image_view(NULL_SAMPLED.0)
            .image_layout(NULL_SAMPLED.1);
        PLANE_ELEMENTS as usize
    ];
    let writes = [write(set, 0, vk::DescriptorType::SAMPLED_IMAGE, &nulls)];
    // SAFETY: the set is new and no command buffer uses it; a null image view is a null
    // descriptor under `nullDescriptor`.
    unsafe { device.update_descriptor_sets(&writes, &[]) };
    Ok((pool, set))
}

/// A null sampled-image element, of the sampled-texture array or set 2's: no view, in the layout
/// every device takes for a sampled image.
const NULL_SAMPLED: Sampled = (
    vk::ImageView::null(),
    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
);

/// The elements of each binding of set 1's layout, by [`BINDINGS`]: theirs, the sampled-texture
/// array's [`SAMPLED_ELEMENTS`] and its `fetch` elements past them, the storage-texture array's level elements past its textures,
/// each sampler array's [`SAMPLER_ELEMENTS`], its variant elements past the [`SAMPLERS`] a
/// pipeline's layout names.
pub(crate) fn layout_counts(fetch: u32) -> [u32; 8] {
    let mut counts = BINDINGS.map(|(_, _, count)| count);
    counts[SAMPLED_BINDING as usize] = SAMPLED_ELEMENTS + fetch;
    counts[STORAGE_BINDING as usize] = TEXTURES + LEVEL_ELEMENTS;
    for binding in SAMPLER_BINDINGS {
        counts[binding as usize] = SAMPLER_ELEMENTS;
    }
    counts
}

/// Writes every element of `set` its default: a null descriptor in each texture and texel-buffer
/// array, the sampled-texture array's second elements and the storage-texture array's level
/// elements among them, `plain` in the plain, integer-texture and border sampler arrays and
/// `compare` in the comparison array.
///
/// # Safety
///
/// `set` is set 1 of `device`, `nullDescriptor` is enabled, and no other thread writes an element
/// of it meanwhile.
unsafe fn fill(
    device: &ash::Device,
    set: vk::DescriptorSet,
    plain: vk::Sampler,
    compare: vk::Sampler,
    fetch_elements: u32,
) {
    let sampled = vec![
        vk::DescriptorImageInfo::default()
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        (SAMPLED_ELEMENTS + fetch_elements) as usize
    ];
    let storage = vec![
        vk::DescriptorImageInfo::default().image_layout(vk::ImageLayout::GENERAL);
        (TEXTURES + LEVEL_ELEMENTS) as usize
    ];
    let samplers = |sampler| {
        vec![vk::DescriptorImageInfo::default().sampler(sampler); SAMPLER_ELEMENTS as usize]
    };
    let (plains, compares) = (samplers(plain), samplers(compare));
    let texels = vec![vk::BufferView::null(); TEXTURES as usize];
    let writes = [
        write(
            set,
            SAMPLED_BINDING,
            vk::DescriptorType::SAMPLED_IMAGE,
            &sampled,
        ),
        write(
            set,
            STORAGE_BINDING,
            vk::DescriptorType::STORAGE_IMAGE,
            &storage,
        ),
        write(
            set,
            SAMPLER_BINDINGS[0],
            vk::DescriptorType::SAMPLER,
            &plains,
        ),
        write(
            set,
            SAMPLER_BINDINGS[1],
            vk::DescriptorType::SAMPLER,
            &compares,
        ),
        write(
            set,
            SAMPLER_BINDINGS[2],
            vk::DescriptorType::SAMPLER,
            &plains,
        ),
        write(
            set,
            SAMPLER_BINDINGS[3],
            vk::DescriptorType::SAMPLER,
            &plains,
        ),
        texel_write(
            set,
            UNIFORM_TEXELS_BINDING,
            vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
            &texels,
        ),
        texel_write(
            set,
            STORAGE_TEXELS_BINDING,
            vk::DescriptorType::STORAGE_TEXEL_BUFFER,
            &texels,
        ),
    ];
    // SAFETY: the caller's contract; a null image or buffer view is a null descriptor under
    // `nullDescriptor`, and each sampler is the device's.
    unsafe { device.update_descriptor_sets(&writes, &[]) };
}

/// The write of `views` into texel-buffer `binding` of `set`, from its first element.
fn texel_write(
    set: vk::DescriptorSet,
    binding: u32,
    ty: vk::DescriptorType,
    views: &[vk::BufferView],
) -> vk::WriteDescriptorSet<'_> {
    vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(binding)
        .descriptor_type(ty)
        .texel_buffer_view(views)
}

/// The write of `infos` into `binding` of `set`, from its first element.
fn write(
    set: vk::DescriptorSet,
    binding: u32,
    ty: vk::DescriptorType,
    infos: &[vk::DescriptorImageInfo],
) -> vk::WriteDescriptorSet<'_> {
    vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(binding)
        .descriptor_type(ty)
        .image_info(infos)
}

impl Device {
    /// No Metal counterpart: grants the consumer `first..first + count` of `class`, the range it
    /// names, so the resource IDs it chooses from it reproduce in replay. A texture or a sampler
    /// state is made at an index of a grant of its class, and so is each constexpr sampler a
    /// pipeline state numbers. A grant lasts as long as the device.
    ///
    /// Err: [`Limit::IndexRange`] where the range is empty or leaves the class's
    /// ([`IndexClass::range`]); [`Refusal::IndicesGranted`] where one of its indices is granted
    /// already.
    pub fn grant_indices(
        &self,
        class: IndexClass,
        first: u32,
        count: u32,
    ) -> Result<IndexGrant, Error> {
        lock(&self.core().arrays.grants).grant(class, first, count)
    }
}
