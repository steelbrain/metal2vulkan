//! Exported surfaces (`docs/REPLAY-STREAM.md`, section 7, "Exported surfaces"): a picture's
//! planes in memory the consumer shares with another API, a video decoder that writes its
//! pictures there, played as the consumer makes them, through the runtime's surface call.
//!
//! - `m2v.newExportedSurface` (on the device; `[handle, pitchMultiple, startMultiple, planes]`) is
//!   `rt::Device::new_exported_surface` of the recorded spec, each plane at no index of its own;
//!   with `--video-handle` (`with_route`), that route's handle and multiples in place of the
//!   recorded ones. A surface the runtime refuses is a skipped object, counted by its reason.
//! - `m2v.surfacePlane` (on the surface; `[plane]`) is the plane's texture, outside the program's
//!   IDs; views, blits and passes of it are the stream's own calls.
//! - `m2v.exportSurface` (on the surface) is the consumer's export: `rt::Surface::wait_until_ready`,
//!   then, at the surface's first export, the stand-in's import of its handle (`standin`).
//! - `m2v.surfaceWritesDone` (on the surface; `[planes]`) is a picture landed: the player has
//!   waited for every committed command buffer that can complete; the stand-in writes the
//!   picture's bytes, each plane's packed rows at the play's own layout (or, where the stream
//!   holds none, fills the memory with the landing's number on the surface, from 1, as a byte),
//!   and hands the memory over; then `rt::Surface::external_writes_done`.
//! - `release` of the surface drops it, its export and the stand-in's import.
//!
//! The backend also counts what the runtime's hand-overs of shared memory follow from, by frame
//! (`handover`): the stream's commits whose command buffers name a texture in an exported surface
//! (a plane, a view of one, a pass with one as an attachment), the old video path's surfaces among
//! them (`videos`); the surfaces whose making a submission carried; the pictures landed; and the
//! CPU's calls on such a texture, whose submissions the backend does not see.

use super::standin::StandIn;
use super::videos::VideoHandle;
use super::{failed, unaddressed, NewRuntime, Object};
use crate::replay::args::{arg, list, refuse, uint, Fields};
use crate::replay::player::{Made, PlayError};
use crate::replay::stream::Call;
use crate::replay::value::Value;
use metal2vulkan_runtime as rt;
use std::collections::{BTreeMap, HashMap, HashSet};

/// One plane's rows for the stand-in to write: the plane's first byte and row pitch in the memory,
/// the bytes of a row, and the picture's bytes of the plane, rows packed.
pub(super) type Rows<'a> = (u64, u64, u64, &'a [u8]);

/// The counters of what the runtime's hand-overs follow from (`handover`).
pub(in crate::replay) const PARTS: &str = "handover_parts";
pub(in crate::replay) const MAKINGS: &str = "handover_makings";
pub(in crate::replay) const LANDINGS: &str = "handover_landings";
pub(in crate::replay) const UNJUDGED: &str = "handover_unjudged";

/// A surface made, as the play holds it.
struct Live {
    surface: rt::Surface,
    export: rt::SurfaceExport,
    handle: VideoHandle,
    /// Each plane's width and height.
    planes: Vec<(u32, u32)>,
    /// The pictures landed in it so far.
    landings: u64,
    /// Why the stand-in has no import of it, where its import failed.
    unimported: Option<String>,
}

#[derive(Default)]
struct Counts {
    in_place: u64,
    copied: BTreeMap<String, u64>,
    refused: BTreeMap<String, u64>,
    exports: u64,
    imports: u64,
    landings: u64,
    with_bytes: u64,
    bytes: u64,
    patterned: u64,
    unwritten: BTreeMap<String, u64>,
    /// The contract's inputs (`handover`).
    parts: u64,
    makings: u64,
    handed: u64,
    unjudged: u64,
}

/// The play's exported surfaces and the hand-overs' inputs.
#[derive(Default)]
pub(super) struct Exported {
    /// The route `--video-handle` names, in place of the recorded handle and multiples.
    route: Option<VideoHandle>,
    live: HashMap<u64, Live>,
    /// The textures whose texels lie in an exported surface: planes, views of them, and the old
    /// video path's textures over its surfaces' planes.
    shared: HashSet<u64>,
    /// Of those, the planes themselves (`m2v.surfacePlane`), each the surface's own texture: its
    /// surface and the plane's index.
    planes: HashMap<u64, (u64, u64)>,
    /// The surfaces made in the copy form whose buffer over their exported block the runtime
    /// still holds: each while it lives or a plane of it that a live object of the stream is
    /// (`planes`) holds the buffer.
    copied: HashSet<u64>,
    /// The render pass descriptors with such a texture as an attachment: by descriptor, the
    /// attachment slots and properties that hold one now ([`Exported::attached`]). A descriptor
    /// whose slots hold none is not here.
    passes: HashMap<u64, HashSet<Attached>>,
    /// The command buffers not yet committed whose encoders or calls named either.
    users: HashSet<u64>,
    /// Surfaces made whose making no submission has carried yet.
    pending: u64,
    /// The stand-in for the other API, made at the first export; why there is none.
    stand_in: Option<Result<StandIn, String>>,
    counts: Counts,
}

/// One texture property of a render pass descriptor's attachment: the attachment (a color
/// attachment's index, or depth or stencil) and whether it is the resolve texture.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Attached {
    slot: Slot,
    resolve: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Slot {
    Color(u64),
    Depth,
    Stencil,
}

/// The handle an exported surface's record names: `"Opaque"` is this host's opaque one.
fn recorded_handle(name: &str) -> Option<VideoHandle> {
    match name {
        "DmaBuf" => Some(VideoHandle::DmaBuf),
        "OpaqueFd" => Some(VideoHandle::OpaqueFd),
        "OpaqueWin32" => Some(VideoHandle::OpaqueWin32),
        "Opaque" if cfg!(windows) => Some(VideoHandle::OpaqueWin32),
        "Opaque" => Some(VideoHandle::OpaqueFd),
        _ => None,
    }
}

/// Whether this host's runtime can make a surface of `handle`: fds on Unix, NT handles on Windows.
fn on_this_host(handle: VideoHandle) -> bool {
    match handle {
        VideoHandle::DmaBuf | VideoHandle::OpaqueFd => cfg!(unix),
        VideoHandle::OpaqueWin32 => cfg!(windows),
    }
}

/// `counts`' entries as `KEY N, ...`, or `-`.
fn listed(counts: &BTreeMap<String, u64>) -> String {
    match counts.is_empty() {
        true => "-".to_owned(),
        false => (counts.iter())
            .map(|(key, n)| format!("{key} {n}"))
            .collect::<Vec<_>>()
            .join(", "),
    }
}

impl Exported {
    /// The textures of the runtime's the surfaces hold: each live surface's planes, and each
    /// plane of a released surface that a live object of the stream still is
    /// (`m2v.surfacePlane`).
    pub(super) fn held(&self) -> u64 {
        let planes = self
            .live
            .values()
            .map(|live| live.surface.planes().len() as u64);
        let outliving =
            (self.planes.values()).filter(|(surface, _)| !self.live.contains_key(surface));
        planes.sum::<u64>() + outliving.collect::<HashSet<_>>().len() as u64
    }

    /// The buffers of the runtime's the surfaces hold: in the copy form, each surface's buffer
    /// over its exported block, which its planes are textures over, while the surface lives or a
    /// plane of it that a live object of the stream still is.
    pub(super) fn held_buffers(&self) -> u64 {
        self.copied.len() as u64
    }

    /// Whether object `object` is a surface's plane itself, which [`held`](Self::held) counts.
    pub(super) fn is_plane(&self, object: u64) -> bool {
        self.planes.contains_key(&object)
    }

    /// The surfaces made through `--video-handle`'s route.
    pub(super) fn with_route(&mut self, route: VideoHandle) {
        self.route = Some(route);
    }

    /// Whether a call can name a texture in an exported surface.
    pub(super) fn watching(&self) -> bool {
        !self.shared.is_empty()
    }

    /// Texture `texture` lies in an exported surface (the old video path's).
    pub(super) fn share(&mut self, texture: u64) {
        self.shared.insert(texture);
    }

    /// A surface made (the old video path's too), whose making the next submission carries.
    pub(super) fn making(&mut self) {
        self.pending += 1;
    }

    /// A submission went (a commit, or a ready wait): it carried the makings not yet carried.
    pub(super) fn carried(&mut self) {
        self.counts.makings += self.pending;
        self.pending = 0;
    }

    /// A picture landed through the old video path.
    pub(super) fn handed(&mut self) {
        self.counts.handed += 1;
    }

    /// `call`, played on `command_buffer`'s encoder or on the command buffer itself where it has
    /// one: what it names of an exported surface's textures.
    pub(super) fn saw(&mut self, call: &Call, command_buffer: Option<u64>) {
        let mut named = Vec::new();
        super::objects_named(&call.args, &mut named);
        let selector = &*call.selector;
        if selector.starts_with("m2v.set") && selector.ends_with("Attachment") {
            self.attached(call);
            return;
        }
        if self.shared.contains(&call.receiver)
            && (selector.starts_with("replaceRegion") || selector.starts_with("getBytes"))
        {
            self.counts.unjudged += 1;
        }
        if let Some(command_buffer) = command_buffer {
            let used =
                (named.iter()).any(|id| self.shared.contains(id) || self.passes.contains_key(id));
            if used {
                self.users.insert(command_buffer);
            }
        }
    }

    /// An attachment setter (section 9, `m2v.setColorAttachment` `[index, map]`,
    /// `m2v.setDepthAttachment` and `m2v.setStencilAttachment` `[map]`) on descriptor
    /// `call.receiver`: each texture property it sets (`texture`, `resolveTexture`) now holds a
    /// texture in an exported surface or not; one it leaves nil keeps what it held. The
    /// descriptor uses an exported surface while any of its properties holds one.
    fn attached(&mut self, call: &Call) {
        let (slot, at) = match &*call.selector {
            "m2v.setColorAttachment" => match call.args.first().and_then(Value::as_uint) {
                Some(index) => (Slot::Color(index), 1),
                None => return,
            },
            "m2v.setDepthAttachment" => (Slot::Depth, 0),
            "m2v.setStencilAttachment" => (Slot::Stencil, 0),
            _ => return,
        };
        let Some(fields) = call.args.get(at).and_then(Value::as_map) else {
            return;
        };
        let slots = self.passes.entry(call.receiver).or_default();
        for (key, value) in fields {
            let resolve = match &**key {
                "texture" => false,
                "resolveTexture" => true,
                _ => continue,
            };
            let Some(texture) = value.as_object() else {
                continue;
            };
            let attached = Attached { slot, resolve };
            match self.shared.contains(&texture) {
                true => slots.insert(attached),
                false => slots.remove(&attached),
            };
        }
        if slots.is_empty() {
            self.passes.remove(&call.receiver);
        }
    }

    /// What `call` made: a view of a texture in an exported surface lies there too.
    pub(super) fn made(&mut self, call: &Call) {
        if call.selector.starts_with("newTextureView") && self.shared.contains(&call.receiver) {
            self.shared.insert(call.result);
        }
    }

    /// Command buffer `command_buffer` committed, in a submission of its own.
    pub(super) fn committed(&mut self, command_buffer: u64) {
        self.carried();
        if self.users.remove(&command_buffer) {
            self.counts.parts += 1;
        }
    }

    /// `object` released.
    pub(super) fn released(&mut self, object: u64) {
        self.shared.remove(&object);
        self.planes.remove(&object);
        self.passes.remove(&object);
        self.users.remove(&object);
        if self.live.remove(&object).is_some() {
            if let Some(Ok(stand_in)) = &mut self.stand_in {
                stand_in.forget(object);
            }
        }
        // A copy form's buffer goes with the last of its surface and the planes' objects.
        let (live, planes) = (&self.live, &self.planes);
        self.copied.retain(|surface| {
            live.contains_key(surface) || planes.values().any(|&(of, _)| of == *surface)
        });
    }

    /// The stand-in, before the runtime's device goes: its device lives on the runtime's instance.
    pub(super) fn end(&mut self) {
        self.stand_in = None;
    }

    /// The executed counters.
    pub(super) fn counted(&self) -> [(&'static str, u64); 14] {
        let c = &self.counts;
        [
            ("exported_surfaces_in_place", c.in_place),
            ("exported_surfaces_copied", c.copied.values().sum()),
            ("exported_surfaces_refused", c.refused.values().sum()),
            ("exported_exports", c.exports),
            ("exported_stand_in_imports", c.imports),
            ("exported_landings", c.landings),
            ("exported_landings_with_bytes", c.with_bytes),
            ("exported_landing_bytes", c.bytes),
            ("exported_landings_patterned", c.patterned),
            ("exported_landings_unwritten", c.unwritten.values().sum()),
            (PARTS, c.parts),
            (MAKINGS, c.makings),
            (LANDINGS, c.landings + c.handed),
            (UNJUDGED, c.unjudged),
        ]
    }

    /// The report's `exported surfaces` line.
    pub(super) fn line(&self) -> String {
        let c = &self.counts;
        let route = self
            .route
            .map_or("the stream's handles".to_owned(), |route| {
                format!("{} by --video-handle", route.name())
            });
        let stand_in = match &self.stand_in {
            None => "not made (no export)".to_owned(),
            Some(Ok(_)) => {
                "a Vulkan device of the player's own on the runtime's physical device".to_owned()
            }
            Some(Err(why)) => format!("none: {why}"),
        };
        let copied: u64 = c.copied.values().sum();
        let refused: u64 = c.refused.values().sum();
        let unwritten: u64 = c.unwritten.values().sum();
        format!(
            "exported surfaces ({route}): {} made, {} in place, {copied} in the copy form ({}), \
             {refused} refused ({}); {} exports, {} imported by the stand-in; {} landings: {} \
             with the stream's bytes ({} bytes), {} with the stand-in's pattern, {unwritten} \
             unwritten ({}); the stand-in for the other API: {stand_in}",
            c.in_place + copied,
            c.in_place,
            listed(&c.copied),
            listed(&c.refused),
            c.exports,
            c.imports,
            c.landings,
            c.with_bytes,
            c.bytes,
            c.patterned,
            listed(&c.unwritten),
        )
    }
}

impl Drop for Exported {
    fn drop(&mut self) {
        // The imports and the stand-in's device before the surfaces' runtime handles.
        self.stand_in = None;
    }
}

impl NewRuntime {
    /// `m2v.newExportedSurface` (the module's docs).
    pub(super) fn new_exported_surface(
        &mut self,
        call: &Call,
    ) -> Result<Option<(Object, Made)>, PlayError> {
        let name = arg(call, 0)?.as_str().unwrap_or_default();
        let recorded =
            recorded_handle(name).ok_or_else(|| refuse(call, format!("the handle {name:?}")))?;
        let (handle, pitch_multiple, start_multiple) = match self.exported.route {
            Some(route) => {
                let (pitch, start, _) = route.layout(0, 0);
                (route, pitch, start)
            }
            None => (recorded, uint(call, 1)?, uint(call, 2)?),
        };
        if !on_this_host(handle) {
            let why = format!(
                "a surface of {}, which this host has no handle of: --video-handle names one it has",
                handle.name()
            );
            return Err(refuse(call, why));
        }
        let known = ["pixelFormat", "width", "height", "usage", "rowsBelow"];
        let mut specs = Vec::new();
        let mut planes = Vec::new();
        for plane in list(call, 3)? {
            let f = Fields::of(call, plane, &known)?;
            let format = f.required("pixelFormat", Fields::metal)?;
            let (width, height) = (
                f.required("width", Fields::count)?,
                f.required("height", Fields::count)?,
            );
            let mut descriptor =
                rt::TextureDescriptor::new(rt::TextureType::Type2D, format, width, height);
            descriptor.usage = f.required("usage", Fields::metal)?;
            descriptor.storage_mode = rt::StorageMode::Private;
            specs.push(rt::PlaneSpec {
                descriptor,
                index: None,
                rows_below: f.required("rowsBelow", Fields::count)?,
            });
            planes.push((width, height));
        }
        let mut spec = rt::SurfaceSpec::new(handle.export(), &specs);
        spec.pitch_multiple = pitch_multiple;
        spec.start_multiple = start_multiple;
        let (surface, export) = match self.device.new_exported_surface(&spec) {
            Ok(made) => made,
            Err(error) => {
                // The device's limits, gaps and refusals are a counted skip; any other error stops
                // the play.
                let why = match &error {
                    rt::Error::Limit(limit) => Some(format!("{limit:?}")),
                    rt::Error::Unsupported(gap) => Some(format!("{gap:?}")),
                    rt::Error::Refused(refusal) => Some(format!("{refusal:?}")),
                    _ => None,
                };
                let Some(why) = why else {
                    return Err(failed(call)(error));
                };
                *self.exported.counts.refused.entry(why).or_default() += 1;
                return self.skip_object();
            }
        };
        match export.form {
            rt::SurfaceForm::InPlace => self.exported.counts.in_place += 1,
            rt::SurfaceForm::Copy(why) => {
                *self
                    .exported
                    .counts
                    .copied
                    .entry(format!("{why:?}"))
                    .or_default() += 1;
                self.exported.copied.insert(call.result);
            }
        }
        self.exported.making();
        let live = Live {
            surface,
            export,
            handle,
            planes,
            landings: 0,
            unimported: None,
        };
        self.exported.live.insert(call.result, live);
        unaddressed(Object::Surface)
    }

    /// A call on exported surface `call.receiver` (the module's docs).
    pub(super) fn exported_call(
        &mut self,
        call: &Call,
    ) -> Result<Option<(Object, Made)>, PlayError> {
        let id = call.receiver;
        let Some(live) = self.exported.live.get(&id) else {
            return Err(refuse(call, "an exported surface the play did not make"));
        };
        match &*call.selector {
            "m2v.surfacePlane" => {
                let plane = uint(call, 0)?;
                let planes = live.surface.planes();
                let texture = usize::try_from(plane).ok().and_then(|at| planes.get(at));
                let texture = texture.ok_or_else(|| {
                    refuse(
                        call,
                        format!("plane {plane} of a surface of {}", planes.len()),
                    )
                })?;
                let texture = texture.clone();
                self.exported.shared.insert(call.result);
                self.exported.planes.insert(call.result, (id, plane));
                unaddressed(Object::Texture(texture))
            }
            "m2v.exportSurface" => {
                live.surface.wait_until_ready().map_err(failed(call))?;
                self.exported.carried();
                self.exported.counts.exports += 1;
                self.stand_in_import(id);
                Ok(None)
            }
            "m2v.surfaceWritesDone" => {
                self.landed(call)?;
                Ok(None)
            }
            _ => Err(refuse(call, "not played on an exported surface")),
        }
    }

    /// The stand-in's import of surface `id`'s handle, at its first export; the stand-in made at
    /// the play's first export.
    fn stand_in_import(&mut self, id: u64) {
        if self.exported.stand_in.is_none() {
            let made = StandIn::new(&self.device, self.backend);
            self.exported.stand_in = Some(made);
        }
        let Some(Ok(stand_in)) = &mut self.exported.stand_in else {
            return;
        };
        if stand_in.imported(id) {
            return;
        }
        let Some(live) = self.exported.live.get_mut(&id) else {
            return;
        };
        match stand_in.import(id, live.handle, &live.export.export) {
            Ok(()) => self.exported.counts.imports += 1,
            Err(why) => live.unimported = Some(format!("the stand-in's import: {why}")),
        }
    }

    /// `m2v.surfaceWritesDone`: the stand-in's write, then the runtime's call.
    fn landed(&mut self, call: &Call) -> Result<(), PlayError> {
        let id = call.receiver;
        let planes = match arg(call, 0)? {
            Value::Nil => None,
            Value::List(planes) => Some(planes),
            other => return Err(refuse(call, format!("pictures {other}"))),
        };
        let exported = &mut self.exported;
        let Some(live) = exported.live.get_mut(&id) else {
            return Err(refuse(call, "an exported surface the play did not make"));
        };
        live.landings += 1;
        let n = live.landings;
        let rows = match planes {
            None => None,
            Some(planes) => {
                if planes.len() != live.planes.len() {
                    let why = format!(
                        "{} planes' bytes of a surface of {}",
                        planes.len(),
                        live.planes.len()
                    );
                    return Err(refuse(call, why));
                }
                let mut rows = Vec::with_capacity(planes.len());
                for (at, (plane, &(width, height))) in planes.iter().zip(&live.planes).enumerate() {
                    let bytes = plane
                        .as_bytes()
                        .ok_or_else(|| refuse(call, format!("plane {at}'s bytes {plane}")))?;
                    let layout = live.export.planes[at];
                    let len = bytes.len() as u64;
                    let row = len / u64::from(height.max(1));
                    let packed = row * u64::from(height) == len
                        && row.is_multiple_of(u64::from(width.max(1)))
                        && row <= layout.row_pitch;
                    if !packed {
                        let why = format!(
                            "plane {at}'s {len} bytes, not {height} packed rows of a \
                             {width}-texel plane at a pitch of {}",
                            layout.row_pitch
                        );
                        return Err(refuse(call, why));
                    }
                    rows.push((layout.offset, layout.row_pitch, row, bytes));
                }
                Some(rows)
            }
        };
        let written = match &mut exported.stand_in {
            Some(Ok(stand_in)) if stand_in.imported(id) => match &rows {
                Some(rows) => stand_in.write(id, rows).map(|()| true),
                None => stand_in.fill(id, n as u8).map(|()| false),
            },
            Some(Ok(_)) => Err((live.unimported.clone())
                .unwrap_or_else(|| "no export before the landing".to_owned())),
            Some(Err(why)) => Err(format!("no stand-in: {why}")),
            None => Err("no export before the landing".to_owned()),
        };
        let c = &mut exported.counts;
        c.landings += 1;
        match written {
            Ok(true) => {
                c.with_bytes += 1;
                c.bytes += rows
                    .iter()
                    .flatten()
                    .map(|&(_, _, _, bytes)| bytes.len() as u64)
                    .sum::<u64>();
            }
            Ok(false) => c.patterned += 1,
            Err(why) => *c.unwritten.entry(why).or_default() += 1,
        }
        live.surface.external_writes_done().map_err(failed(call))
    }
}
