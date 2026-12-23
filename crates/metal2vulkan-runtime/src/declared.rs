//! What `useResource:usage:` declares, alike for a compute and a render encoder
//! ([`ComputeCommandEncoder::use_resource`](crate::ComputeCommandEncoder::use_resource),
//! [`RenderCommandEncoder::use_resource`](crate::RenderCommandEncoder::use_resource)).

use crate::alias::Placement;
use crate::away;
use crate::buffer::{Buffer, BufferObject};
use crate::command::Building;
use crate::counters::Metric;
use crate::encoder::{Resource, ResourceUsage};
use crate::error::{Error, Refusal};
use crate::hazard::Access;
use crate::kept::Lent;
use crate::over::{self, Through};
use crate::texture::{StorageGap, Texture, TextureObject};
use std::sync::Arc;

/// A `use_resource` declaration, by resource id: its own and its id in the hazard sets; its
/// access; the texture or the buffer, where the resource is one; and its placement, where it lies
/// in a heap.
pub(crate) type Declared = (
    [u32; 2],
    Access,
    Option<Lent<Texture>>,
    Option<Lent<Buffer>>,
    Option<Arc<Placement>>,
);

/// An encoder's `use_resource` declarations.
#[derive(Default)]
pub(crate) struct DeclaredResources {
    /// Each resource declared, once, with the union of its declared accesses.
    pub(crate) each: Vec<Declared>,
    /// A declaration writes a Shared buffer or a texture the host reads through a copy of its own
    /// making (`Texture::host_reads`).
    pub(crate) host_write: bool,
    /// What the first texture a declaration writes lacks for it: no storage element, or one the
    /// device cannot write without a format ([`TextureObject::handle_write_gap`]).
    pub(crate) unstored_write: Option<StorageGap>,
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
    /// Of a texture first declared, `over::copied` and `away::moves`; else 0.
    pub(crate) counts: [u32; 2],
}

impl DeclaredResources {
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
                    BufferObject::object(buffer).placement().cloned(),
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
                    TextureObject::object(texture).placement().cloned(),
                )
            }
            Resource::IndirectCommandBuffer(commands) => {
                if !commands.is_of(building.device.core()) {
                    return Err(Error::Refused(Refusal::OtherDevice));
                }
                if usage.access().is_some_and(|access| access.writes()) {
                    commands.states().write(building.uncommitted())?;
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
            if self.unstored_write.is_none() {
                changed |= unstored.is_some();
                self.unstored_write = unstored;
            }
        }
        let mut counts = [0; 2];
        let at = match (self.each.iter()).position(|(each, ..)| *each == id) {
            Some(at) => {
                let each = &mut self.each[at].1;
                let merged = merge(*each, access);
                changed |= *each != merged;
                *each = merged;
                at
            }
            None => {
                changed = true;
                counts = [
                    over::copied(texture.as_deref()),
                    away::moves(texture.as_deref()),
                ];
                self.each.push((id, access, texture, buffer, place));
                self.each.len() - 1
            }
        };
        let this = declared_through(std::slice::from_ref(&self.each[at]), [true; 3]);
        Ok(Some(Added {
            resource: (id[0], access),
            changed,
            managed: changed && over::reaches_managed(this),
            counts,
        }))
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

/// The union of two declared accesses.
fn merge(a: Access, b: Access) -> Access {
    match (a.reads() || b.reads(), a.writes() || b.writes()) {
        (true, true) => Access::ReadWrite,
        (false, true) => Access::Write,
        _ => Access::Read,
    }
}
