//! What `useResource:usage:` declares, alike for a compute and a render encoder
//! ([`ComputeCommandEncoder::use_resource`](crate::ComputeCommandEncoder::use_resource),
//! [`RenderCommandEncoder::use_resource`](crate::RenderCommandEncoder::use_resource)).

use crate::alias::{Placement, Touch};
use crate::away;
use crate::buffer::{Buffer, BufferObject};
use crate::command::Building;
use crate::command_functions::Written;
use crate::counters::Metric;
use crate::encoder::{Resource, ResourceUsage};
use crate::error::{Error, Refusal};
use crate::hazard::{Access, OVER};
use crate::kept::{AddressHasher, Lent};
use crate::memory::BlockId;
use crate::over::{self, Reached, Through};
use crate::texture::{LevelViews, StorageGap, Texture, TextureObject};
use std::collections::{HashMap, HashSet};
use std::hash::BuildHasherDefault;
use std::ops::Deref;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::Arc;

/// A `use_resource` declaration, by resource id: its own and its id in the hazard sets; its
/// access; the texture or the buffer, where the resource is one; and its placement, where it lies
/// in a heap. A compute encoder's declaration of a buffer over an older one's bytes, or of a texture
/// in place over such a buffer, declares its access of the older one too, by [`OVER`] and that one's
/// id alone ([`DeclaredResources::add_older`]).
pub(crate) type Declared = (
    [u32; 2],
    Access,
    Option<Lent<Texture>>,
    Option<Lent<Buffer>>,
    Option<Placed>,
);

/// Where a resource declared lies in a heap.
pub(crate) struct Placed {
    place: Arc<Placement>,
    /// Whether another resource declared written lies over its bytes, as the last look that found a
    /// placement that takes part left it ([`Apart::looks`]).
    beside: AtomicBool,
}

impl Placed {
    fn new(place: &Arc<Placement>) -> Placed {
        Placed {
            place: Arc::clone(place),
            beside: AtomicBool::new(false),
        }
    }
}

impl Clone for Placed {
    fn clone(&self) -> Placed {
        Placed {
            place: Arc::clone(&self.place),
            beside: AtomicBool::new(self.beside.load(Relaxed)),
        }
    }
}

impl Deref for Placed {
    type Target = Arc<Placement>;

    fn deref(&self) -> &Arc<Placement> {
        &self.place
    }
}

/// An encoder's `use_resource` declarations.
#[derive(Default)]
pub(crate) struct DeclaredResources {
    /// Each resource declared, once, with the union of its declared accesses.
    pub(crate) each: Vec<Declared>,
    /// What few encoders have, none until one does: one word that an encoder's making and end look
    /// at.
    rare: Option<Box<Rare>>,
    /// A declaration writes.
    writes: bool,
    /// A declaration is of a Managed buffer with a device copy, or of a texture over one, one in an
    /// image of its own where it writes ([`over::reaches_managed`]).
    pub(crate) managed: bool,
    /// A declaration is of a texture over a device copy in an image of its own
    /// ([`over::managed_image`]).
    pub(crate) images: bool,
    /// A declaration writes a Shared buffer or a texture the host reads through a copy of its own
    /// making (`Texture::host_reads`).
    pub(crate) host_write: bool,
    /// What the first texture a declaration writes lacks for it: no storage element, or one the
    /// device cannot write without a format ([`TextureObject::handle_write_gap`]).
    pub(crate) unstored_write: Option<StorageGap>,
    /// What the first texture a declaration writes lacks for a function not lowered for it, where
    /// it is written through its storage alias, whose view its storage element holds
    /// ([`TextureObject::stores_by_handle`]): a function that writes `float` textures through
    /// handles runs a content lowered under `LoweringInputs::alias_handles`.
    pub(crate) alias_write: Option<StorageGap>,
    /// A texture declared is over a buffer in an image of its own (`crate::over`).
    pub(crate) copied: bool,
    /// The image of a texture declared is one a command that samples it moves from home first
    /// (`crate::away`).
    pub(crate) samples_away: bool,
    /// Whether a command looks at the declarations' heap placements.
    pub(crate) apart: Apart,
    /// How many of the declarations, from the first, have their textures' levels named, and how many
    /// their 64-bit views ([`DeclaredResources::name_levels`]).
    named: [usize; 2],
}

/// What few encoders have of declarations.
#[derive(Clone, Default)]
struct Rare {
    /// Past [`SEARCHED`] declarations, each one's place in [`DeclaredResources::each`] by its ids
    /// ([`key`]); else empty.
    at: HashMap<u64, usize, BuildHasherDefault<AddressHasher>>,
    /// The indirect command buffers its functions may write, and what they encode of their commands
    /// that no record holds.
    written: Written,
}

/// The most declarations a call looks through for its own; past them it asks a map.
const SEARCHED: usize = 16;

/// A declaration's two ids as one key.
fn key([own, tracked]: [u32; 2]) -> u64 {
    u64::from(own) << 32 | u64::from(tracked)
}

/// What an encoder keeps of its commands' looks at its declarations' heap placements
/// (`crate::alias`), so that a command looks at them only where the look can find something.
#[derive(Clone, Copy, Default)]
pub(crate) struct Apart {
    /// A resource declared lies in a heap.
    placed: bool,
    /// What the last look left, where it found none that takes part.
    left: Option<Left>,
    /// Each placement declared holds whether another declared written lies over its bytes
    /// ([`Placed`]): found once for the declarations, by the first look that finds one that takes
    /// part, and again where they say more.
    told: bool,
}

/// A look at declarations of which no placement took part: each kept the command's number
/// ([`Placement::used_by`]).
#[derive(Clone, Copy)]
struct Left {
    /// The number the command's segment began with, which every such number is from.
    segment: u64,
    /// The command's number, where a texture placed is declared written.
    written: Option<u64>,
    /// How often a placement of the device had begun to take part (`HeapIds::joins`).
    joins: u64,
}

impl Apart {
    /// Whether the next command of `building` looks at the heap placements of the declarations
    /// `each`: where one of them takes part. One that does not keeps the command's number all the
    /// same, by which a resource placed over its bytes later finds the use, and every command
    /// behind it in its segment that would keep no more looks at none: while no other placement of
    /// the device begins to take part, and, where the declarations write a texture placed, until
    /// a barrier that reaches every command.
    #[inline]
    pub(crate) fn looks(&mut self, each: &[Declared], building: &mut Building) -> bool {
        self.placed && self.look(each, building)
    }

    fn look(&mut self, each: &[Declared], building: &mut Building) -> bool {
        let [segment, number] = building.numbers();
        // Before the placements: one that begins to take part behind this look moves it.
        let joins = building.device.core().heap_ids.joins();
        let places =
            (each.iter()).filter_map(|(_, access, .., place)| Some((&**place.as_ref()?, *access)));
        if (self.left).is_some_and(|left| {
            (left.segment, left.joins) == (segment, joins)
                && left.written.is_none_or(|written| written == number)
        }) {
            #[cfg(debug_assertions)]
            assert!(
                places.clone().all(|(place, access)| place.apart(joins)
                    && place.kept([segment, number], access.writes())),
                "a declared heap placement that takes part, or kept no number of its command"
            );
            return false;
        }
        self.left = None;
        if places.clone().any(|(place, _)| place.linked()) {
            if !self.told {
                tell(each);
                self.told = true;
            }
            return true;
        }
        let texture = building.heap_uses_moved(places.map(|(place, access)| (Some(place), access)));
        self.left = Some(Left {
            segment,
            written: texture.then_some(number),
            joins,
        });
        false
    }
}

/// Tells each placement of the declarations `each` whether another declared written lies over its
/// bytes ([`Placed`]). Two placements are linked from the making of the later one on, and both are
/// made once declared, so what it finds holds as long as the declarations.
#[inline(never)]
fn tell(each: &[Declared]) {
    let places =
        || (each.iter()).filter_map(|(_, access, .., place)| Some((place.as_ref()?, *access)));
    let written: HashSet<usize, BuildHasherDefault<AddressHasher>> = places()
        .filter(|(place, access)| access.writes() && place.linked())
        .map(|(place, _)| place.key())
        .collect();
    for (place, access) in places() {
        let beside = access.writes() && place.linked() && place.beside(&written);
        place.beside.store(beside, Relaxed);
    }
}

/// Each heap placement of the declarations `declared`, `None` for a resource in no heap, with what a
/// command makes of it whose functions may write a texture through a handle where `handles`, and a
/// buffer through an address where `addresses` (`crate::alias`).
pub(crate) fn places(
    declared: &[Declared],
    (handles, addresses): (bool, bool),
) -> impl Iterator<Item = (Option<&Arc<Placement>>, Touch)> {
    (declared.iter()).map(move |(_, access, texture, _, place)| {
        let writes = access.writes()
            && if texture.is_some() {
                handles
            } else {
                addresses
            };
        let touch = match (writes, place) {
            (true, Some(place)) if place.beside.load(Relaxed) => Touch::Beside,
            (true, _) => Touch::Declared(*access),
            (false, _) => Touch::Declared(Access::Read),
        };
        (place.as_deref(), touch)
    })
}

/// What one declaration added to those before it ([`DeclaredResources::add`]).
pub(crate) struct Added {
    /// The resource's id in the hazard sets, and its declared access.
    pub(crate) resource: (u32, Access),
    /// Whether the declarations say more than they did.
    pub(crate) changed: bool,
    /// Whether, where they say more, the resource is a Managed buffer with a device copy, or a
    /// texture over one that is declared written ([`over::reaches_managed`]).
    pub(crate) managed: bool,
}

impl DeclaredResources {
    /// `each`, made again of the declarations `from` for an encoder of another command buffer, in
    /// their order.
    pub(crate) fn again(each: Vec<Declared>, from: &DeclaredResources) -> DeclaredResources {
        DeclaredResources {
            each,
            rare: from.rare.clone(),
            ..*from
        }
    }

    /// These, made again for an encoder of `building`, another command buffer, which keeps what they
    /// name.
    pub(crate) fn carried(&self, building: &mut Building) -> DeclaredResources {
        let mut each = Vec::with_capacity(self.each.len());
        for (id, access, texture, buffer, place) in &self.each {
            let texture = texture.as_ref().map(|texture| {
                if access.writes() {
                    building.wrote_texture(&**texture);
                }
                // SAFETY: the declarations of `building`'s encoder hold the borrow.
                unsafe { building.lend_texture_object(texture) }
            });
            let buffer = buffer.as_ref().map(|buffer| {
                if access.writes() {
                    building.wrote_buffer(&**buffer);
                }
                // SAFETY: as above.
                unsafe { building.lend_buffer_object(buffer) }
            });
            each.push((*id, *access, texture, buffer, place.clone()));
        }
        DeclaredResources::again(each, self)
    }

    /// What an execution left for the commit (`crate::deferred`) takes of them: what the kernels it
    /// runs ask of a texture they reach through a handle, its storage alias and its levels' table
    /// entry, and whether the host reads what they write.
    pub(crate) fn left(&self) -> DeclaredResources {
        // Every field is named, with no `..`: the runtime does not compile with a new one until it is
        // said here whether such an execution takes it.
        let DeclaredResources {
            each,
            host_write,
            alias_write,
            // Its place among `each`, and the indirect command buffers its kernels may write: an
            // execution of theirs behind it is recorded by then, without what they encode, so a
            // kernel that encodes is refused there.
            rare: _,
            // The accesses: everything before the execution and behind it waits at the barriers of
            // the segment left for it.
            writes: _,
            apart: _,
            // No execution is left while one of these holds, or while a texture over a Managed
            // buffer's device copy lives (`ComputeCommandEncoder::may_defer`).
            unstored_write: _,
            copied: _,
            samples_away: _,
            managed: _,
            images: _,
            // Counted again: a texture whose levels are named already is passed over.
            named: _,
        } = self;
        let leveled = |(ids, _, texture, ..): &Declared| {
            let texture = texture.as_ref().filter(|texture| texture.stores_levels())?;
            Some((*ids, Access::Read, Some(texture.clone()), None, None))
        };
        DeclaredResources {
            each: each.iter().filter_map(leveled).collect(),
            host_write: *host_write,
            alias_write: *alias_write,
            ..DeclaredResources::default()
        }
    }

    /// The indirect command buffers the encoder's functions may write.
    #[cold]
    pub(crate) fn commands_written(&mut self) -> &mut Written {
        &mut self.rare.get_or_insert_default().written
    }

    /// These of an encoder's next piece, which records into `building`: it lets its functions write
    /// the indirect command buffers the piece before it did.
    ///
    /// Err: as [`Written::again`].
    pub(crate) fn commands_again(&self, building: &mut Building) -> Result<(), Error> {
        match &self.rare {
            Some(rare) => rare.written.again(building),
            None => Ok(()),
        }
    }

    /// These, and each buffer of `bound`, which a dispatch reaches through a buffer slot past
    /// Metal's table (`crate::past`), with its access, as [`add`](Self::add) and
    /// [`add_older`](Self::add_older) declare one.
    pub(crate) fn with_bound<'a>(
        &self,
        bound: impl Iterator<Item = (&'a Lent<Buffer>, Access)>,
    ) -> DeclaredResources {
        let mut all = DeclaredResources::again(self.each.clone(), self);
        (all.apart.left, all.apart.told) = (None, false);
        for (buffer, access) in bound {
            let place = BufferObject::object(&**buffer).placement().map(Placed::new);
            all.apart.placed |= place.is_some();
            all.writes |= access.writes();
            all.host_write |= access.writes() && buffer.is_shared();
            all.managed |= buffer.held().1.is_some();
            let ids = [buffer.id(), buffer.tracked_id()];
            all.join((ids, access, None, Some(buffer.clone()), place));
            for &older in buffer.older() {
                all.join(([OVER, older], access, None, None, None));
            }
        }
        all
    }

    /// Those a command may write through: every one where one of them writes, else none, so a
    /// caller that keeps the writes alone looks through none that only reads.
    pub(crate) fn written(&self) -> &[Declared] {
        match self.writes {
            true => &self.each,
            false => &[],
        }
    }

    /// The place in `each` of the resource of ids `id`, if it was declared.
    #[inline(always)]
    fn find(&self, id: [u32; 2]) -> Option<usize> {
        let search = || (self.each.iter()).position(|(each, ..)| *each == id);
        if self.each.len() <= SEARCHED {
            return search();
        }
        let at = (self.rare.as_ref()).and_then(|rare| rare.at.get(&key(id)).copied());
        debug_assert_eq!(at, search(), "the place of a declared resource");
        at
    }

    /// Declares `one`, of ids no other has.
    #[inline(always)]
    fn push(&mut self, one: Declared) {
        self.each.push(one);
        if self.each.len() > SEARCHED {
            self.keyed();
        }
    }

    /// Keys the last of `each`, past the first [`SEARCHED`], or every one as it is the first
    /// past them.
    #[inline(never)]
    fn keyed(&mut self) {
        let from = match self.each.len() - 1 {
            SEARCHED => 0,
            last => last,
        };
        let new = (self.each.iter().enumerate().skip(from)).map(|(at, (id, ..))| (key(*id), at));
        self.rare.get_or_insert_default().at.extend(new);
    }

    /// `useResource:usage:` in the encoder of `building`: the command buffer keeps `resource`, and
    /// its access joins the declarations. `None` for a call that declares none: a usage of no
    /// access, a texture of `Memoryless` storage, which fails the command buffer as plain Metal's
    /// does, and an indirect command buffer, whose records are kept.
    ///
    /// Err: [`Refusal::OtherDevice`] for another device's resource.
    ///
    /// # Safety
    ///
    /// As [`Building::lend_buffer`]: the declarations are held by the encoder of `building`'s
    /// command buffer, and end before it commits.
    #[inline(always)]
    pub(crate) unsafe fn add(
        &mut self,
        building: &mut Building,
        resource: Resource<'_>,
        usage: ResourceUsage,
    ) -> Result<Option<Added>, Error> {
        let (id, host, unstored, texture, buffer, place) = match resource {
            Resource::Buffer(buffer) => {
                if !buffer.is_of(building.device.core()) {
                    return Err(Error::Refused(Refusal::OtherDevice));
                }
                // SAFETY: the caller's.
                let lent = unsafe { building.lend_buffer(buffer) };
                (
                    [buffer.id(), buffer.tracked_id()],
                    buffer.is_shared(),
                    None,
                    None,
                    Some(lent),
                    BufferObject::object(buffer).placement().map(Placed::new),
                )
            }
            Resource::Texture(texture) => {
                if !texture.is_of(building.device.core()) {
                    return Err(Error::Refused(Refusal::OtherDevice));
                }
                // A texture of `Memoryless` storage: plain Metal fails the command buffer.
                if texture.memoryless() {
                    building.invalid_resource();
                    return Ok(None);
                }
                // SAFETY: the caller's.
                let lent = unsafe { building.lend_texture(texture) };
                // The host reads a texture's bytes through a copy that makes them visible to it
                // itself (`Texture::get_bytes`), but for a texture over a Shared buffer.
                (
                    [texture.hazard_id(), texture.tracked_id()],
                    texture.host_reads(),
                    texture.handle_write_gap(),
                    Some(lent),
                    None,
                    TextureObject::object(texture).placement().map(Placed::new),
                )
            }
            Resource::IndirectCommandBuffer(commands) => {
                if !commands.is_of(building.device.core()) {
                    return Err(Error::Refused(Refusal::OtherDevice));
                }
                building.keep_commands(commands);
                return Ok(None);
            }
        };
        let Some(access) = usage.access() else {
            return Ok(None);
        };
        if let Resource::Texture(texture) = resource {
            texture.declared(access);
            if texture.declared_unread(access) {
                building.count(Metric::UnreadTextureDeclarations);
            }
        }
        let mut changed = false;
        if access.writes() {
            // What it writes of Shared memory is settled before the host sees its progress, where
            // the Shared type is not host-coherent (`crate::coherence`).
            match resource {
                Resource::Buffer(buffer) => building.wrote_buffer(buffer),
                Resource::Texture(texture) => building.wrote_texture(texture),
                Resource::IndirectCommandBuffer(_) => {}
            }
            changed |= host && !self.host_write;
            self.host_write |= host;
            if let Some(gap) = unstored {
                let by_handle = match resource {
                    Resource::Texture(texture) => texture.stores_by_handle()?,
                    _ => false,
                };
                let first = match by_handle {
                    true => &mut self.alias_write,
                    false => &mut self.unstored_write,
                };
                changed |= first.is_none();
                first.get_or_insert(gap);
            }
        }
        let (more, managed) = self.declare((id, access, texture, buffer, place), changed);
        Ok(Some(Added {
            resource: (id[0], access),
            changed: more,
            managed,
        }))
    }

    /// Names the levels of each texture declared in the textures' level table
    /// ([`TextureObject::name_levels`]), for a function that reads or writes a storage texture
    /// through a handle at a level other than the constant 0, or its 64-bit views in theirs, for one
    /// that updates a `ulong` texel through a handle: of those declared since the last call for
    /// `views`.
    ///
    /// Err: as [`TextureObject::name_levels`]; the next call begins at the texture it met.
    pub(crate) fn name_levels(&mut self, views: LevelViews) -> Result<(), Error> {
        let named = &mut self.named[views as usize];
        while let Some((_, _, texture, ..)) = self.each.get(*named) {
            if let Some(texture) = texture {
                texture.name_levels(views)?;
            }
            *named += 1;
        }
        Ok(())
    }

    /// Declares `one`, whose access already adds to the declarations where `changed`: whether they
    /// say more than they did, and, where so, whether the resource is a Managed buffer with a device
    /// copy or a texture over one ([`Added::managed`]).
    #[inline(always)]
    fn declare(&mut self, one: Declared, mut changed: bool) -> (bool, bool) {
        let access = one.1;
        self.apart.placed |= one.4.is_some();
        let (at, more, first) = self.join(one);
        changed |= more;
        if let (true, Some(texture)) = (first, self.each[at].2.as_deref()) {
            self.copied |= over::copied(texture);
            self.samples_away |= away::moves(texture);
        }
        let mut managed = false;
        if changed {
            (self.apart.left, self.apart.told) = (None, false);
            self.writes |= access.writes();
            let this = declared_through(std::slice::from_ref(&self.each[at]), [true; 3]);
            managed = over::reaches_managed(this.clone());
            self.managed |= managed;
            let images = this.map(|(through, _)| through).any(over::managed_image);
            self.images |= images;
            managed |= images;
        }
        (changed, managed)
    }

    /// `useHeap:` of the heap whose memory is block `heap`, in the encoder of `building`: a read of
    /// each texture over the heap's buffers that takes copies of their bytes, which nothing else
    /// names where a function reaches it through a handle. Whether the declarations say more than
    /// they did, and, where so, whether one is over a Managed buffer's device copy.
    ///
    /// # Safety
    ///
    /// As [`add`](Self::add).
    pub(crate) unsafe fn add_heap(
        &mut self,
        building: &mut Building,
        heap: BlockId,
    ) -> (bool, bool) {
        let (mut changed, mut managed) = (false, false);
        for texture in building.device.core().copied_by_block.within(heap) {
            // SAFETY: the caller's.
            let lent = unsafe { building.lend_texture_object(&texture) };
            let ids = [texture.hazard_id(), texture.tracked_id()];
            let place = texture.placement().map(Placed::new);
            let added = self.declare((ids, Access::Read, Some(lent), None, place), false);
            changed |= added.0;
            managed |= added.1;
        }
        (changed, managed)
    }

    /// The access `access` of `resource`, just declared ([`add`](Self::add)), is one of each older
    /// buffer whose bytes the resource lies over too, which the declarations name themselves, so no
    /// dispatch looks for them. Whether they say more than they did.
    pub(crate) fn add_older(&mut self, resource: Resource<'_>, access: Access) -> bool {
        let older = match resource {
            Resource::Buffer(buffer) if buffer.used() => buffer.older(),
            Resource::Texture(texture) if texture.used() => texture.older(),
            _ => &[],
        };
        let mut changed = false;
        for id in older.iter().map(|&older| [OVER, older]) {
            changed |= self.join((id, access, None, None, None)).1;
        }
        changed
    }

    /// Joins `new` to the declarations, by its ids: its place among them, whether they say more
    /// than they did, and whether its resource is declared first.
    #[inline(always)]
    fn join(&mut self, new: Declared) -> (usize, bool, bool) {
        match self.find(new.0) {
            Some(at) => {
                let each = &mut self.each[at].1;
                let merged = merge(*each, new.1);
                let changed = *each != merged;
                *each = merged;
                (at, changed, false)
            }
            None => {
                self.push(new);
                (self.each.len() - 1, true, true)
            }
        }
    }
}

/// What functions reach of the `use_resource` declarations `declared` through something other than
/// their slots, with its access: what they read of each only where they read so (`reads`), and what
/// they write of each buffer and each texture only where they write through an address (`writes`)
/// or through a storage image (`storage`).
pub(crate) fn declared_through<'a>(
    declared: &'a [Declared],
    [reads, writes, storage]: [bool; 3],
) -> impl Iterator<Item = (Through<'a>, Access)> + Clone + 'a {
    (declared.iter()).filter_map(move |(_, access, texture, buffer, _)| {
        let (through, writes) = match (texture, buffer) {
            (Some(texture), _) => (Through::Texture(TextureObject::object(&**texture)), storage),
            (None, Some(buffer)) => (Through::Buffer(BufferObject::object(&**buffer)), writes),
            (None, None) => return None,
        };
        let access = match (reads && access.reads(), writes && access.writes()) {
            (true, true) => Access::ReadWrite,
            (false, true) => Access::Write,
            (true, false) => Access::Read,
            (false, false) => return None,
        };
        Some((through, access))
    })
}

/// Each resource of `declared`, as the copies over buffers read it (`crate::over`): the buffers
/// among them where `buffers`, and every texture; with `written`, those a declaration writes alone,
/// the textures among them only where a function may write one through something other than its
/// slots (`storage`): the image of one it cannot write holds nothing new.
pub(crate) fn overs(
    declared: &[Declared],
    buffers: bool,
    (written, storage): (bool, bool),
) -> impl Iterator<Item = (Reached<'_>, Access)> {
    (declared.iter())
        .filter(move |(_, access, texture, ..)| match texture {
            Some(_) => !written || storage && access.writes(),
            None => buffers && (!written || access.writes()),
        })
        .filter_map(|(_, access, texture, buffer, _)| match (texture, buffer) {
            (Some(texture), _) => Some((Reached::Texture(texture), *access)),
            (None, buffer) => (buffer.as_ref()).map(|b| (Reached::Buffer(b.span()), *access)),
        })
}

/// The union of two declared accesses.
fn merge(a: Access, b: Access) -> Access {
    match (a.reads() || b.reads(), a.writes() || b.writes()) {
        (true, true) => Access::ReadWrite,
        (false, true) => Access::Write,
        _ => Access::Read,
    }
}
