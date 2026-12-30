//! What a pass must declare before the GPU reaches it, held before anything is encoded.
//!
//! A resource a function reaches through an argument buffer and through no slot of its own is
//! memory Metal holds for the pass only where the encoder was told of it: by `useResource:usage:`
//! and its kin, or by `useHeap:` of the heap it lies in. Without that the access is a GPU page
//! fault, which ends every program's work on that GPU, the desktop's among them. Our runtime reads
//! such a resource all the same, so a case that forgets the call runs well on lavapipe and faults
//! on the Mac that records it.
//!
//! So both sides keep what each argument buffer of a case names ([`Residency`]) and look at each
//! pass before they encode it. A draw or a dispatch that may reach a resource nobody declared ends
//! the run there ([`Residency::hold`]): it is a fault of the case, no answer of either side, and so
//! no recording may hold it.
//!
//! What is seen is what a case says: the slots of [`Side::argument_buffer`], what it encodes by an
//! argument encoder ([`Side::encode_argument`]), and the argument buffers those name in turn. An
//! address a shader or the host writes as plain words is not, nor is what the commands of an
//! indirect command buffer bind.
//!
//! [`Side::argument_buffer`]: crate::case::Side::argument_buffer
//! [`Side::encode_argument`]: crate::case::Side::encode_argument

use crate::argument_encoders::ArgumentWrite;
use crate::case::{ArgumentSlot, Bindings, Handle, MeshSlots, MeshStage, MeshStep, TileStep};
use crate::compute_pass::{ComputeStep, PassResource};
use crate::render::{Dispatch, RenderPass, RenderStep, RenderWork, StepResource};
use crate::texture::Over;
use std::collections::{BTreeMap, BTreeSet};

/// A resource, by its kind ([`StepResource::word`]) and its handle in that kind's space.
type Key = (u8, Handle);

fn key(resource: StepResource) -> Key {
    let handle = match resource {
        StepResource::Buffer(handle)
        | StepResource::Texture(handle)
        | StepResource::Commands(handle) => handle,
    };
    (resource.word(), handle)
}

fn buffer(handle: Handle) -> Key {
    key(StepResource::Buffer(handle))
}

fn texture(handle: Handle) -> Key {
    key(StepResource::Texture(handle))
}

fn of_pass(resource: &PassResource) -> Key {
    match *resource {
        PassResource::Buffer(handle) => buffer(handle),
        PassResource::Texture(handle) => texture(handle),
        PassResource::Commands(handle) => key(StepResource::Commands(handle)),
    }
}

/// The resources the arguments `slots` name.
fn named_by(slots: &[ArgumentSlot]) -> impl Iterator<Item = Key> + '_ {
    slots.iter().filter_map(|slot| match *slot {
        ArgumentSlot::Texture(handle) => Some(texture(handle)),
        ArgumentSlot::Address { buffer: at, .. } => Some(buffer(at)),
        ArgumentSlot::Commands(handle) => Some(key(StepResource::Commands(handle))),
        // States, whose memory is the device's own, and plain bytes.
        ArgumentSlot::Sampler(_)
        | ArgumentSlot::Plain(_)
        | ArgumentSlot::RenderPipeline(_)
        | ArgumentSlot::ComputePipeline(_) => None,
    })
}

/// What a case's argument buffers name, and where the resources it made lie.
#[derive(Debug, Default)]
pub struct Residency {
    /// What each argument buffer names.
    named: BTreeMap<Handle, BTreeSet<Key>>,
    /// The argument buffer each argument encoder writes.
    encoders: BTreeMap<Handle, Handle>,
    /// The heap of each resource made in one.
    heaps: BTreeMap<Key, Handle>,
    /// The texture each view is of: to declare either declares the memory of both.
    views: BTreeMap<Handle, Handle>,
}

impl Residency {
    /// The buffer `of` holds the arguments `slots`.
    pub fn holds(&mut self, of: Handle, slots: &[ArgumentSlot]) {
        self.named.entry(of).or_default().extend(named_by(slots));
    }

    /// The host writes the arguments `slots` over all that the buffer `of` held.
    fn rewrites(&mut self, of: Handle, slots: &[ArgumentSlot]) {
        self.named.insert(of, named_by(slots).collect());
    }

    /// The argument encoder `encoder` writes the buffer `into` from here on.
    pub fn aims(&mut self, encoder: Handle, into: Handle) {
        self.encoders.insert(encoder, into);
    }

    /// The argument encoder `encoder` made `write`.
    pub fn encodes(&mut self, encoder: Handle, write: &ArgumentWrite) {
        let Some(&into) = self.encoders.get(&encoder) else {
            return;
        };
        let commands = |handle: &Handle| key(StepResource::Commands(*handle));
        let named: Vec<Key> = match write {
            ArgumentWrite::Buffer { buffer: at, .. } => at.iter().copied().map(buffer).collect(),
            ArgumentWrite::Buffers { buffers, .. } => (buffers.iter())
                .filter_map(|(at, _)| at.map(buffer))
                .collect(),
            ArgumentWrite::IndirectCommandBuffer { commands: at, .. } => {
                at.iter().map(commands).collect()
            }
            ArgumentWrite::IndirectCommandBuffers { commands: at, .. } => {
                at.iter().flatten().map(commands).collect()
            }
            write => write.textures().into_iter().map(texture).collect(),
        };
        self.named.entry(into).or_default().extend(named);
    }

    /// `resource` was made in `heap`.
    pub fn in_heap(&mut self, resource: StepResource, heap: Handle) {
        self.heaps.insert(key(resource), heap);
    }

    /// The texture `made` lies `over` what its request says.
    pub fn lies(&mut self, made: Handle, over: Option<Over>) {
        match over {
            Some(Over::Heap { heap, .. }) => self.in_heap(StepResource::Texture(made), heap),
            Some(Over::View { texture }) => self.views(made, texture),
            Some(Over::Buffer { buffer, .. }) => self.over_buffer(made, buffer),
            None => {}
        }
    }

    /// The texture `made` lies over the bytes of the buffer `under`: a resource of its own to a use
    /// call, in the heap the buffer lies in.
    pub fn over_buffer(&mut self, made: Handle, under: Handle) {
        if let Some(&heap) = self.heaps.get(&buffer(under)) {
            self.in_heap(StepResource::Texture(made), heap);
        }
    }

    /// The texture `view` is a view of the texture `of`.
    pub fn views(&mut self, view: Handle, of: Handle) {
        self.views.insert(view, of);
    }

    /// Ends the run where `checked` names a resource nobody declared.
    pub fn hold(checked: Result<(), Undeclared>) {
        if let Err(undeclared) = checked {
            panic!("the case is wrong, and nothing of its pass was encoded: {undeclared}");
        }
    }

    /// The pieces `work` of one command buffer.
    pub fn work(&mut self, work: &[RenderWork]) -> Result<(), Undeclared> {
        work.iter().try_for_each(|piece| match piece {
            RenderWork::WriteArguments { buffer, slots } => {
                self.rewrites(*buffer, slots);
                Ok(())
            }
            RenderWork::Pass(pass) => self.render(pass),
            RenderWork::Dispatch(dispatch) => self.dispatch_piece(dispatch),
            RenderWork::Compute { steps, .. } => self.compute(steps),
            RenderWork::Fenced(fenced) => self.work(std::slice::from_ref(&*fenced.command)),
            _ => Ok(()),
        })
    }

    /// The steps of a render pass.
    fn render(&self, pass: &RenderPass) -> Result<(), Undeclared> {
        const VERTEX: u8 = 0;
        const FRAGMENT: u8 = 1;
        const TILE: u8 = 2;
        let mut open = Open::of(self);
        let targets = pass.colors.iter().filter_map(|color| color.texture);
        let depth = pass.depth.iter().map(|depth| depth.texture);
        let stencil = pass.stencil.iter().map(|stencil| stencil.texture);
        (open.declared).extend(targets.chain(depth).chain(stencil).map(texture));
        for step in &pass.steps {
            match step {
                RenderStep::VertexBuffer {
                    buffer: at, index, ..
                }
                | RenderStep::VertexBufferWithStride {
                    buffer: at, index, ..
                } => open.binds((VERTEX, *index), *at),
                RenderStep::FragmentBuffer {
                    buffer: at, index, ..
                } => open.binds((FRAGMENT, *index), *at),
                RenderStep::TileBuffer {
                    buffer: at, index, ..
                } => open.binds((TILE, *index), *at),
                RenderStep::VertexBuffers { buffers, first } => {
                    open.binds_from((VERTEX, *first), buffers.iter().map(|(at, _)| *at));
                }
                RenderStep::VertexBuffersWithStrides { buffers, first } => {
                    open.binds_from((VERTEX, *first), buffers.iter().map(|(at, _, _)| *at));
                }
                RenderStep::FragmentBuffers { buffers, first } => {
                    open.binds_from((FRAGMENT, *first), buffers.iter().map(|(at, _)| *at));
                }
                RenderStep::VertexBytes { index, .. }
                | RenderStep::VertexBytesWithStride { index, .. } => {
                    open.bound.remove(&(VERTEX, *index));
                }
                RenderStep::FragmentBytes { index, .. } => {
                    open.bound.remove(&(FRAGMENT, *index));
                }
                RenderStep::VertexTexture { texture: at, .. }
                | RenderStep::FragmentTexture { texture: at, .. }
                | RenderStep::FragmentTextureSampled { texture: at, .. }
                | RenderStep::TileTexture { texture: at, .. } => {
                    open.declared.insert(texture(*at));
                }
                RenderStep::VertexTextures { textures, .. }
                | RenderStep::FragmentTextures { textures, .. } => {
                    (open.declared).extend(textures.iter().copied().map(texture));
                }
                RenderStep::UseBuffer { buffer: at, .. } => {
                    open.declared.insert(buffer(*at));
                }
                RenderStep::UseResource { resource, .. }
                | RenderStep::UseResourceInStages { resource, .. } => {
                    open.declared.insert(key(*resource));
                }
                RenderStep::UseResources { resources, .. }
                | RenderStep::UseResourcesInStages { resources, .. } => {
                    open.declared.extend(resources.iter().copied().map(key));
                }
                RenderStep::UseHeap(heap) | RenderStep::UseHeapInStages { heap, .. } => {
                    open.heaps.insert(*heap);
                }
                RenderStep::UseHeaps(heaps) | RenderStep::UseHeapsInStages { heaps, .. } => {
                    open.heaps.extend(heaps);
                }
                step if step.call().starts_with("draw")
                    || step.call().starts_with("dispatch")
                    || step.call().starts_with("execute") =>
                {
                    open.runs(step.call())?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// The steps of a compute pass.
    pub fn compute(&self, steps: &[ComputeStep]) -> Result<(), Undeclared> {
        let mut open = Open::of(self);
        for step in steps {
            match step {
                ComputeStep::Buffer {
                    buffer: at, index, ..
                }
                | ComputeStep::BufferWithStride {
                    buffer: at, index, ..
                } => open.binds((0, *index), *at),
                ComputeStep::Buffers { first, buffers } => {
                    open.binds_from((0, *first), buffers.iter().map(|(at, _)| *at));
                }
                ComputeStep::BuffersWithStrides { first, buffers } => {
                    open.binds_from((0, *first), buffers.iter().map(|(at, _, _)| *at));
                }
                ComputeStep::Bytes { index, .. } | ComputeStep::BytesWithStride { index, .. } => {
                    open.bound.remove(&(0, *index));
                }
                ComputeStep::Texture { texture: at, .. } => {
                    open.declared.insert(texture(*at));
                }
                ComputeStep::Textures { textures, .. } => {
                    (open.declared).extend(textures.iter().copied().map(texture));
                }
                ComputeStep::UseResource { resource, .. } => {
                    open.declared.insert(of_pass(resource));
                }
                ComputeStep::UseResources { resources, .. } => {
                    open.declared.extend(resources.iter().map(of_pass));
                }
                ComputeStep::UseHeap { heap } => {
                    open.heaps.insert(*heap);
                }
                ComputeStep::UseHeaps { heaps } => open.heaps.extend(heaps),
                step if step.dispatches() => open.runs(step.call())?,
                _ => {}
            }
        }
        Ok(())
    }

    /// The steps of a mesh pass, whose vocabulary has no call that declares a resource.
    pub fn mesh(&self, steps: &[MeshStep]) -> Result<(), Undeclared> {
        let mut open = Open::of(self);
        for step in steps {
            match step {
                MeshStep::ObjectBuffer {
                    buffer: at, index, ..
                } => open.binds((0, *index), *at),
                MeshStep::MeshBuffer {
                    buffer: at, index, ..
                } => open.binds((1, *index), *at),
                MeshStep::Range {
                    stage,
                    first,
                    slots: MeshSlots::Buffers(buffers),
                } => open.binds_from(
                    (if *stage == MeshStage::Object { 0 } else { 1 }, *first),
                    buffers.iter().map(|(at, _)| *at),
                ),
                MeshStep::ObjectTexture { texture: at, .. }
                | MeshStep::MeshTexture { texture: at, .. } => {
                    open.declared.insert(texture(*at));
                }
                MeshStep::Range {
                    slots: MeshSlots::Textures(textures),
                    ..
                } => (open.declared).extend(textures.iter().copied().map(texture)),
                MeshStep::DrawThreadgroups { .. }
                | MeshStep::DrawThreads { .. }
                | MeshStep::DrawIndirect { .. } => open.runs("a mesh draw")?,
                _ => {}
            }
        }
        Ok(())
    }

    /// The steps of a tile pass, whose vocabulary has no call that declares a resource.
    pub fn tile(&self, steps: &[TileStep]) -> Result<(), Undeclared> {
        let mut open = Open::of(self);
        for step in steps {
            match step {
                TileStep::TileBuffer {
                    buffer: at, index, ..
                } => open.binds((0, *index), *at),
                TileStep::TileTexture { texture: at, .. } => {
                    open.declared.insert(texture(*at));
                }
                TileStep::DispatchThreadsPerTile(_) => open.runs("dispatchThreadsPerTile")?,
                _ => {}
            }
        }
        Ok(())
    }

    /// The buffers the argument buffers among `bound` name, which the side declares for a
    /// [`Dispatch`] as it does the textures and the indirect command buffers they name.
    pub fn buffers_named_by(&self, bound: impl Iterator<Item = Handle>) -> BTreeSet<Handle> {
        let of_buffers = buffer(Handle(0)).0;
        let named = bound.filter_map(|at| self.named.get(&at)).flatten();
        (named.filter(|(kind, _)| *kind == of_buffers))
            .map(|(_, handle)| *handle)
            .collect()
    }

    /// One dispatch of `bindings`, where the side declares the textures and the indirect command
    /// buffers the bound argument buffers name.
    pub fn dispatch(&self, bindings: &Bindings<'_>) -> Result<(), Undeclared> {
        self.declaring(bindings.buffers, bindings.textures, BTreeSet::new())
    }

    /// A [`Dispatch`], where the side declares all the bound argument buffers name.
    fn dispatch_piece(&self, dispatch: &Dispatch) -> Result<(), Undeclared> {
        let buffers: Vec<Handle> = dispatch.buffers.iter().map(|(at, _)| *at).collect();
        let named = self.buffers_named_by(buffers.iter().copied());
        self.declaring(&buffers, &dispatch.textures, named)
    }

    fn declaring(
        &self,
        buffers: &[Handle],
        textures: &[Handle],
        used: BTreeSet<Handle>,
    ) -> Result<(), Undeclared> {
        let mut open = Open::of(self);
        open.declared.extend(textures.iter().copied().map(texture));
        open.declared.extend(used.into_iter().map(buffer));
        open.binds_from((0, 0), buffers.iter().copied());
        let by_the_side = (buffers.iter())
            .filter_map(|at| self.named.get(at))
            .flatten()
            .filter(|(kind, _)| *kind != buffer(Handle(0)).0);
        open.declared.extend(by_the_side);
        open.runs("a dispatch")
    }
}

/// A resource a draw or a dispatch may reach that nothing declared.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Undeclared {
    /// The call that runs the shader.
    call: String,
    /// The argument buffer that names the resource.
    named_by: Handle,
    /// The resource.
    resource: Key,
}

impl std::fmt::Display for Undeclared {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (kind, handle) = self.resource;
        let kind = ["buffer", "texture", "indirect command buffer"][usize::from(kind)];
        write!(
            out,
            "{} runs with an argument buffer (buffer {}) that names {kind} {}, which no useResource, \
             useHeap or slot of the pass declares: on Metal that is a GPU page fault",
            self.call, self.named_by.0, handle.0
        )
    }
}

/// One encoder's state, as its steps are read.
struct Open<'a> {
    of: &'a Residency,
    /// The buffer in each slot, by the stage's table and the index.
    bound: BTreeMap<(u8, u32), Handle>,
    /// What a use call or a slot declared.
    declared: BTreeSet<Key>,
    /// The heaps a use call declared.
    heaps: BTreeSet<Handle>,
}

impl<'a> Open<'a> {
    fn of(of: &'a Residency) -> Self {
        Self {
            of,
            bound: BTreeMap::new(),
            declared: BTreeSet::new(),
            heaps: BTreeSet::new(),
        }
    }

    /// `at` in the slot `slot`. A buffer bound once stays declared for the encoder.
    fn binds(&mut self, slot: (u8, u32), at: Handle) {
        self.bound.insert(slot, at);
        self.declared.insert(buffer(at));
    }

    fn binds_from(&mut self, (table, first): (u8, u32), buffers: impl Iterator<Item = Handle>) {
        for (index, at) in (first..).zip(buffers) {
            self.binds((table, index), at);
        }
    }

    /// Whether `resource`'s memory is held for the encoder.
    fn holds(&self, resource: Key) -> bool {
        let one = |resource: Key| {
            self.declared.contains(&resource)
                || (self.of.heaps.get(&resource)).is_some_and(|heap| self.heaps.contains(heap))
        };
        let same = |a: Handle, b: Handle| self.of.views.get(&a) == Some(&b);
        one(resource)
            || (resource.0 == texture(Handle(0)).0
                && (self.of.views.iter())
                    .flat_map(|(view, of)| [*view, *of])
                    .any(|at| (same(resource.1, at) || same(at, resource.1)) && one(texture(at))))
    }

    /// `call` runs a shader with the slots as they are.
    fn runs(&self, call: &str) -> Result<(), Undeclared> {
        let mut seen = BTreeSet::new();
        let mut next: Vec<Handle> = self.bound.values().copied().collect();
        while let Some(at) = next.pop() {
            if !seen.insert(at) {
                continue;
            }
            for &resource in self.of.named.get(&at).into_iter().flatten() {
                if !self.holds(resource) {
                    return Err(Undeclared {
                        call: call.to_owned(),
                        named_by: at,
                        resource,
                    });
                }
                if resource.0 == buffer(at).0 {
                    next.push(resource.1);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::PassColor;
    use metal2vulkan::metal::{PrimitiveType, RenderStages, ResourceUsage};

    const ARGUMENTS: Handle = Handle(0);
    const MAPS: [Handle; 2] = [Handle(4), Handle(5)];

    /// What a case knows whose argument buffer names [`MAPS`].
    fn maps() -> Residency {
        let mut held = Residency::default();
        held.holds(ARGUMENTS, &MAPS.map(ArgumentSlot::Texture));
        held
    }

    /// A pass of one draw with [`ARGUMENTS`] in fragment slot 0, after `before`.
    fn drawing(before: Vec<RenderStep>, after: Vec<RenderStep>) -> [RenderWork; 1] {
        let mut steps = vec![RenderStep::fragment_buffer(ARGUMENTS, 0)];
        steps.extend(before);
        steps.push(RenderStep::Draw {
            primitive: PrimitiveType::Triangle,
            first: 0,
            count: 3,
            instances: 1,
        });
        steps.extend(after);
        let color = PassColor::cleared(Handle(9), [0.0; 4]);
        [RenderWork::Pass(
            RenderPass::clearing(vec![color]).drawing(steps),
        )]
    }

    fn uses(textures: &[Handle]) -> Vec<RenderStep> {
        vec![RenderStep::UseResourcesInStages {
            resources: textures
                .iter()
                .copied()
                .map(StepResource::Texture)
                .collect(),
            usage: ResourceUsage::READ,
            stages: RenderStages::FRAGMENT,
        }]
    }

    /// A draw whose argument buffer names two textures is refused where the pass declares neither,
    /// one of them, or both after the draw, and taken where it declares both or binds both.
    #[test]
    fn a_draw_declares_the_textures_its_argument_buffer_names() {
        let mut held = maps();
        let undeclared = |map: Handle| {
            Err(Undeclared {
                call: "drawPrimitives".to_owned(),
                named_by: ARGUMENTS,
                resource: texture(map),
            })
        };
        assert_eq!(held.work(&drawing(vec![], vec![])), undeclared(MAPS[0]));
        assert_eq!(
            held.work(&drawing(uses(&MAPS[..1]), vec![])),
            undeclared(MAPS[1])
        );
        assert_eq!(
            held.work(&drawing(vec![], uses(&MAPS))),
            undeclared(MAPS[0])
        );
        assert_eq!(held.work(&drawing(uses(&MAPS), vec![])), Ok(()));
        let bound = RenderStep::FragmentTextures {
            textures: MAPS.to_vec(),
            first: 0,
        };
        assert_eq!(held.work(&drawing(vec![bound], vec![])), Ok(()));
        // A buffer in the argument buffer's place names nothing.
        let other = RenderStep::fragment_buffer(Handle(1), 0);
        assert_eq!(held.work(&drawing(vec![other], vec![])), Ok(()));
    }

    /// The end of a run says what is missing.
    #[test]
    #[should_panic(expected = "names texture 4, which no useResource, useHeap or slot")]
    fn an_undeclared_texture_ends_the_run() {
        Residency::hold(maps().work(&drawing(vec![], vec![])));
    }

    /// A heap declares what lies in it, another heap does not, and a view and the texture it is of
    /// declare each other.
    #[test]
    fn a_heap_and_a_view_declare_the_memory_they_share() {
        let mut held = maps();
        held.in_heap(StepResource::Texture(MAPS[0]), Handle(1));
        held.lies(MAPS[1], Some(Over::View { texture: Handle(7) }));
        let steps = |heap| {
            let mut steps = uses(&[Handle(7)]);
            steps.push(RenderStep::UseHeap(Handle(heap)));
            steps
        };
        assert_eq!(held.work(&drawing(steps(1), vec![])), Ok(()));
        assert!(held.work(&drawing(steps(2), vec![])).is_err());
        assert!(held
            .work(&drawing(vec![RenderStep::UseHeap(Handle(1))], vec![]))
            .is_err());
    }

    /// A texture over a buffer of a heap lies in that heap.
    #[test]
    fn a_heap_declares_the_textures_over_its_buffers() {
        let mut held = maps();
        held.in_heap(StepResource::Buffer(Handle(8)), Handle(1));
        for map in MAPS {
            let over = Over::Buffer {
                buffer: Handle(8),
                offset: 0,
                bytes_per_row: 256,
            };
            held.lies(map, Some(over));
        }
        let using = |heap| drawing(vec![RenderStep::UseHeap(Handle(heap))], vec![]);
        assert_eq!(held.work(&using(1)), Ok(()));
        assert!(held.work(&using(2)).is_err());
    }

    /// A dispatch among a command buffer's pieces has what its argument buffers name declared by
    /// the side, and not what an argument buffer among those names in turn.
    #[test]
    fn a_dispatch_piece_declares_what_its_argument_buffers_name() {
        let mut held = maps();
        let outer = Handle(3);
        let named = ArgumentSlot::Address {
            buffer: Handle(9),
            offset: 0,
        };
        held.holds(outer, &[named, ArgumentSlot::Texture(MAPS[0])]);
        let piece = || {
            [RenderWork::Dispatch(Dispatch {
                pipeline: Handle(0),
                buffers: vec![(outer, 0)],
                textures: Vec::new(),
                grid: [1; 3],
                threads: [1; 3],
            })]
        };
        assert_eq!(held.work(&piece()), Ok(()));
        assert_eq!(
            held.buffers_named_by([outer].into_iter()),
            BTreeSet::from([Handle(9)])
        );
        held.holds(Handle(9), &[ArgumentSlot::Texture(MAPS[1])]);
        assert!(held.work(&piece()).is_err());
    }

    /// An argument buffer another one points to is followed to what it names, in a compute pass and
    /// in a dispatch of its own, whose side declares textures and no buffer. A ring of them ends.
    #[test]
    fn argument_buffers_are_followed() {
        let mut held = maps();
        let outer = Handle(3);
        let at = |buffer| ArgumentSlot::Address { buffer, offset: 0 };
        held.holds(outer, &[at(ARGUMENTS), ArgumentSlot::Plain(7)]);
        held.holds(ARGUMENTS, &[at(outer)]);
        let pass = |declared: &[PassResource]| {
            let mut steps = vec![ComputeStep::Buffer {
                buffer: outer,
                offset: 0,
                index: 2,
            }];
            steps.extend(declared.iter().map(|&resource| ComputeStep::UseResource {
                resource,
                usage: crate::compute_pass::USAGE_READ,
            }));
            steps.push(ComputeStep::DispatchThreads {
                grid: [1; 3],
                threads: [1; 3],
            });
            held.compute(&steps).is_ok()
        };
        let all = [
            PassResource::Buffer(ARGUMENTS),
            PassResource::Texture(MAPS[0]),
            PassResource::Texture(MAPS[1]),
        ];
        assert!(pass(&all));
        for kept in [&all[1..], &all[..2]] {
            assert!(!pass(kept), "{kept:?}");
        }
        assert!(held.dispatch(&Bindings::buffers(&[outer])).is_err());
        assert!(held
            .dispatch(&Bindings::buffers(&[outer, ARGUMENTS]))
            .is_ok());
    }

    /// What an argument encoder writes counts from the buffer it was last aimed at.
    #[test]
    fn an_encoder_s_writes_are_the_buffer_s() {
        let mut held = Residency::default();
        let (encoder, into) = (Handle(0), Handle(2));
        let write = ArgumentWrite::Buffer {
            buffer: Some(Handle(6)),
            offset: 0,
            index: 1,
        };
        held.encodes(encoder, &write);
        assert!(held.dispatch(&Bindings::buffers(&[into])).is_ok());
        held.aims(encoder, into);
        held.encodes(encoder, &write);
        assert!(held.dispatch(&Bindings::buffers(&[into])).is_err());
        assert!(held
            .dispatch(&Bindings::buffers(&[into, Handle(6)]))
            .is_ok());
    }

    /// A mesh pass and a tile pass state no use call, so an argument buffer bound in one may name
    /// only what its slots hold.
    #[test]
    fn mesh_and_tile_passes_declare_by_their_slots() {
        let held = maps();
        let groups = MeshStep::DrawThreadgroups {
            groups: [1; 3],
            object: [1; 3],
            mesh: [1; 3],
        };
        let bound = MeshStep::Range {
            stage: MeshStage::Mesh,
            first: 0,
            slots: MeshSlots::Buffers(vec![(ARGUMENTS, 0)]),
        };
        let maps = MeshStep::Range {
            stage: MeshStage::Mesh,
            first: 0,
            slots: MeshSlots::Textures(MAPS.to_vec()),
        };
        assert!(held.mesh(&[bound.clone(), groups.clone()]).is_err());
        assert!(held.mesh(&[bound, maps, groups]).is_ok());
        let bound = TileStep::TileBuffer {
            buffer: ARGUMENTS,
            offset: 0,
            index: 0,
        };
        assert!(held
            .tile(&[bound, TileStep::DispatchThreadsPerTile([1; 3])])
            .is_err());
    }
}
