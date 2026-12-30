//! What Metal's validation layer would say of a case, read from what its encoders are told, before
//! any Mac is asked.
//!
//! A case's word of the layer is recorded beside its answers ([`crate::validated`]), and a call the
//! layer stops ends the validated leg there. Many of those words are of the case and of no device: a
//! state set twice, a slot bound and never used, a pass's own attachment bound as a texture. The
//! runtime says none of them, so `conformance replay --alone` does: its side listens
//! ([`crate::rt_side::RtSide::listening`]), and [`Heard::words`] goes through each encoder's calls as
//! the layer does.
//!
//! It is a model of one part of the layer, held against the words of the recordings, and never the
//! layer: a case it has no word for is not clean. [`Called::unfollowed`] names the calls whose
//! encoders the side makes by itself, which it hears nothing of, and [`NOT_FOLLOWED`] the kinds of
//! word it does not know.

use crate::case::{Bindings, Handle, MeshSlots, MeshStage, MeshStep};
use crate::compute_pass::ComputeStep;
use crate::render::{AttachmentPlace, NewFunctions, RenderPass, RenderStep, RenderWork};
use crate::values::{LoadAction, StoreAction, VisibilityResultMode};
use crate::watch::Watcher;
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{BindingType, BlendFactor, PixelFormat, VertexStepFunction};
use metal2vulkan::pipeline::ColorAttachmentDescriptor;
use metal2vulkan::reflection::{Binding, RenderPipelineReflection};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Debug;
use std::rc::Rc;

mod words;

pub use words::{Kind, Word};

/// What a pipeline's slot is used for whose buffer its vertex descriptor lays out, or an attribute of
/// it lies in.
const FETCHED: &str = "Fetched";

/// The kinds of the layer's words that [`Heard::words`] does not know.
pub const NOT_FOLLOWED: &str = "strides and alignments of vertex data and buffers, empty grids \
    and draws, a pipeline's formats against its pass's, a load of contents dropped before, the \
    making of objects but for the steps of a patch's buffers and second outputs, blits and \
    copies, the errors of command buffers, imageblocks, tiles and sparse textures, what commands \
    encoded ahead and argument buffers use";

/// The calls of [`Side`](crate::case::Side) that make compute or render encoders of their own.
const OWN_ENCODERS: [&str; 38] = [
    "api_probe",
    "chain_probe",
    "command_buffer_facts",
    "consumers_call",
    "copy_rate_map_parameters",
    "empty_command_buffers",
    "encoded_range",
    "encoders_time",
    "enqueue_order",
    "event_cross_queue_wait",
    "event_wait_behind_a_running_signal",
    "execute_mesh_commands",
    "far_event_values",
    "fence_order",
    "fragment_fill",
    "handler_probe",
    "handler_wait",
    "handlers_with_an_encoder_open",
    "host_writes_behind_a_wait",
    "host_writes_beside_the_gpus",
    "indirect_draw_read_back",
    "linked_run",
    "managed_first_bytes",
    "managed_naming",
    "memory_probe",
    "open_cl_dispatch",
    "order_probe",
    "pipeline_both_paths",
    "program_probe",
    "refusal_probe",
    "resource_probe",
    "surface_turns",
    "table_draws",
    "tile_pass",
    "tiled_texture",
    "visible_function_table",
    "waits_during_a_handler",
    "work",
];

/// The stage a slot is of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Stage {
    Kernel,
    Vertex,
    Fragment,
    Tile,
    Object,
    Mesh,
}

/// The argument table a slot is of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Table {
    Buffer,
    Texture,
    Sampler,
    ThreadgroupMemory,
    FunctionTable,
}

/// One slot of an encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Slot(pub Stage, pub Table, pub u32);

impl std::fmt::Display for Slot {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(out, "{:?} {:?} {}", self.0, self.1, self.2)
    }
}

/// What the words need of a state beside its value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Means {
    /// The pipeline a draw or a dispatch behind it runs.
    Pipeline(u32),
    /// The depth and stencil state.
    DepthState(u32),
    /// Where the visibility result goes; `None` where the draws write none.
    Visibility(Option<u64>),
    /// The tessellation factors, of which the layer says nothing.
    Factors,
    /// Nothing.
    Value,
}

/// What one step does, as Metal's layer follows an encoder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    /// A state of the encoder, by the call that sets it.
    State {
        call: &'static str,
        value: String,
        means: Means,
    },
    /// An object at a slot, or `None` for bytes, with what else the call states of it.
    Bind {
        slot: Slot,
        object: Option<u32>,
        beside: String,
    },
    /// The offset of the buffer at a slot.
    Offset { slot: Slot, beside: String },
    /// A draw or a dispatch.
    Runs(&'static str),
    /// Another call.
    Other(&'static str),
}

/// The calls a case makes of its side.
#[derive(Clone, Debug, Default)]
pub struct Called(Rc<RefCell<BTreeSet<&'static str>>>);

impl Watcher for Called {
    type Span = ();

    fn enter(&self, call: &'static str) {
        self.0.borrow_mut().insert(call);
    }
}

impl Called {
    /// The calls made whose encoders [`Heard`] hears nothing of.
    pub fn unfollowed(&self) -> Vec<&'static str> {
        let called = self.0.borrow();
        (OWN_ENCODERS.into_iter())
            .filter(|call| called.contains(call))
            .collect()
    }
}

fn state(call: &'static str, value: &impl Debug) -> Vec<Event> {
    state_of(call, value, Means::Value)
}

fn state_of(call: &'static str, value: &impl Debug, means: Means) -> Vec<Event> {
    vec![Event::State {
        call,
        value: format!("{value:?}"),
        means,
    }]
}

fn pipeline(call: &'static str, value: &Handle) -> Vec<Event> {
    state_of(call, value, Means::Pipeline(value.0))
}

fn pipeline_of(value: &Handle) -> Vec<Event> {
    pipeline("setComputePipelineState", value)
}

fn depth_state(call: &'static str, value: &Handle) -> Vec<Event> {
    state_of(call, value, Means::DepthState(value.0))
}

fn one(stage: Stage, table: Table, index: u32, object: Handle, beside: String) -> Vec<Event> {
    vec![Event::Bind {
        slot: Slot(stage, table, index),
        object: Some(object.0),
        beside,
    }]
}

fn bytes(stage: Stage, index: u32, bytes: &[u8]) -> Vec<Event> {
    vec![Event::Bind {
        slot: Slot(stage, Table::Buffer, index),
        object: None,
        beside: format!("{}", bytes.len()),
    }]
}

fn moved(stage: Stage, index: u32, beside: String) -> Vec<Event> {
    vec![Event::Offset {
        slot: Slot(stage, Table::Buffer, index),
        beside,
    }]
}

fn range(
    stage: Stage,
    table: Table,
    first: u32,
    objects: impl IntoIterator<Item = (Handle, String)>,
) -> Vec<Event> {
    (first..)
        .zip(objects)
        .flat_map(|(at, (object, beside))| one(stage, table, at, object, beside))
        .collect()
}

fn plain(handles: &[Handle]) -> impl Iterator<Item = (Handle, String)> + '_ {
    handles.iter().map(|handle| (*handle, String::new()))
}

fn memory(stage: Stage, index: u32, beside: String) -> Vec<Event> {
    vec![Event::Bind {
        slot: Slot(stage, Table::ThreadgroupMemory, index),
        object: None,
        beside,
    }]
}

/// The events of one step of a compute encoder.
pub fn of_compute(step: &ComputeStep) -> Vec<Event> {
    use ComputeStep as S;
    use Stage::Kernel as K;
    match step {
        S::Pipeline(value) => pipeline(step.call(), value),
        S::Buffer {
            buffer,
            offset,
            index,
        } => one(K, Table::Buffer, *index, *buffer, offset.to_string()),
        S::BufferWithStride {
            buffer,
            offset,
            stride,
            index,
        } => one(
            K,
            Table::Buffer,
            *index,
            *buffer,
            format!("{offset}/{stride}"),
        ),
        S::BufferOffset { offset, index } => moved(K, *index, offset.to_string()),
        S::BufferOffsetWithStride {
            offset,
            stride,
            index,
        } => moved(K, *index, format!("{offset}/{stride}")),
        S::Buffers { first, buffers } => range(
            K,
            Table::Buffer,
            *first,
            buffers.iter().map(|(at, offset)| (*at, offset.to_string())),
        ),
        S::BuffersWithStrides { first, buffers } => range(
            K,
            Table::Buffer,
            *first,
            (buffers.iter()).map(|(at, offset, stride)| (*at, format!("{offset}/{stride}"))),
        ),
        S::Bytes { bytes: of, index }
        | S::BytesWithStride {
            bytes: of, index, ..
        } => bytes(K, *index, of),
        S::Texture { texture, index } => one(K, Table::Texture, *index, *texture, String::new()),
        S::Textures { first, textures } => range(K, Table::Texture, *first, plain(textures)),
        S::Sampler { sampler, index } => one(K, Table::Sampler, *index, *sampler, String::new()),
        S::Samplers { first, samplers } => range(K, Table::Sampler, *first, plain(samplers)),
        S::ClampedSampler {
            sampler,
            lod_min,
            lod_max,
            index,
        } => one(
            K,
            Table::Sampler,
            *index,
            *sampler,
            format!("{lod_min}..{lod_max}"),
        ),
        S::ClampedSamplers { first, samplers } => range(
            K,
            Table::Sampler,
            *first,
            (samplers.iter()).map(|(at, min, max)| (*at, format!("{min}..{max}"))),
        ),
        S::ThreadgroupMemory { length, index } => memory(K, *index, length.to_string()),
        S::FunctionTable { table, index } => {
            one(K, Table::FunctionTable, *index, *table, String::new())
        }
        step if step.dispatches() => vec![Event::Runs(step.call())],
        step => vec![Event::Other(step.call())],
    }
}

/// The events of one step of a render encoder.
pub fn of_render(step: &RenderStep) -> Vec<Event> {
    use RenderStep as S;
    use Stage::{Fragment as F, Mesh as M, Object as O, Tile as T, Vertex as V};
    let call = step.call();
    match step {
        S::Pipeline(value) => pipeline(call, value),
        S::DepthStencilState(value) => depth_state(call, value),
        S::StencilReference(value) => state(call, &(value, value)),
        S::StencilReferences { front, back } => state(call, &(front, back)),
        S::Viewport(value) => state(call, &[value]),
        S::Viewports(value) => state(call, value),
        S::BlendColor(value) => state(call, value),
        S::VisibilityResultMode { mode, offset } => {
            let counts = *mode != VisibilityResultMode::Disabled;
            let means = Means::Visibility(counts.then_some(*offset));
            state_of(call, &(mode, offset), means)
        }
        S::Scissor(value) => state(call, &[value]),
        S::Scissors(value) => state(call, value),
        S::Cull(value) => state(call, value),
        S::FrontFacing(value) => state(call, value),
        S::FillMode(value) => state(call, value),
        S::DepthClip(value) | S::DepthClipPrivately(value) => state(call, value),
        S::DepthBias(value) => state(call, value),
        S::TessellationFactorBuffer {
            buffer,
            offset,
            instance_stride,
        } => state_of(call, &(buffer, offset, instance_stride), Means::Factors),
        S::TessellationFactorScale { bits } => state(call, bits),
        S::VertexAmplification(value) => state(call, value),
        S::VertexBuffer {
            buffer,
            offset,
            index,
        } => one(V, Table::Buffer, *index, *buffer, offset.to_string()),
        S::VertexBufferWithStride {
            buffer,
            offset,
            stride,
            index,
        } => one(
            V,
            Table::Buffer,
            *index,
            *buffer,
            format!("{offset}/{stride}"),
        ),
        S::FragmentBuffer {
            buffer,
            offset,
            index,
        } => one(F, Table::Buffer, *index, *buffer, offset.to_string()),
        S::TileBuffer {
            buffer,
            offset,
            index,
        } => one(T, Table::Buffer, *index, *buffer, offset.to_string()),
        S::ObjectBuffer {
            buffer,
            offset,
            index,
        } => one(O, Table::Buffer, *index, *buffer, offset.to_string()),
        S::MeshBuffer {
            buffer,
            offset,
            index,
        } => one(M, Table::Buffer, *index, *buffer, offset.to_string()),
        S::VertexBuffers { buffers, first } => range(
            V,
            Table::Buffer,
            *first,
            buffers.iter().map(|(at, offset)| (*at, offset.to_string())),
        ),
        S::FragmentBuffers { buffers, first } => range(
            F,
            Table::Buffer,
            *first,
            buffers.iter().map(|(at, offset)| (*at, offset.to_string())),
        ),
        S::VertexBuffersWithStrides { buffers, first } => range(
            V,
            Table::Buffer,
            *first,
            (buffers.iter()).map(|(at, offset, stride)| (*at, format!("{offset}/{stride}"))),
        ),
        S::VertexBufferOffset { offset, index } => moved(V, *index, offset.to_string()),
        S::VertexBufferOffsetWithStride {
            offset,
            stride,
            index,
        } => moved(V, *index, format!("{offset}/{stride}")),
        S::FragmentBufferOffset { offset, index } => moved(F, *index, offset.to_string()),
        S::ObjectBufferOffset { offset, index } => moved(O, *index, offset.to_string()),
        S::MeshBufferOffset { offset, index } => moved(M, *index, offset.to_string()),
        S::VertexBytes { bytes: of, index }
        | S::VertexBytesWithStride {
            bytes: of, index, ..
        } => bytes(V, *index, of),
        S::FragmentBytes { bytes: of, index } => bytes(F, *index, of),
        S::ObjectBytes { bytes: of, index } => bytes(O, *index, of),
        S::MeshBytes { bytes: of, index } => bytes(M, *index, of),
        S::VertexTexture { texture, index } => {
            one(V, Table::Texture, *index, *texture, String::new())
        }
        S::FragmentTexture { texture, index } => {
            one(F, Table::Texture, *index, *texture, String::new())
        }
        S::TileTexture { texture, index } => {
            one(T, Table::Texture, *index, *texture, String::new())
        }
        S::ObjectTexture { texture, index } => {
            one(O, Table::Texture, *index, *texture, String::new())
        }
        S::MeshTexture { texture, index } => {
            one(M, Table::Texture, *index, *texture, String::new())
        }
        S::VertexTextures { textures, first } => range(V, Table::Texture, *first, plain(textures)),
        S::FragmentTextures { textures, first } => {
            range(F, Table::Texture, *first, plain(textures))
        }
        S::FragmentTextureSampled {
            texture,
            texture_index,
            sampler,
            sampler_index,
        } => {
            let mut both = one(F, Table::Texture, *texture_index, *texture, String::new());
            both.extend(one(
                F,
                Table::Sampler,
                *sampler_index,
                *sampler,
                String::new(),
            ));
            both
        }
        S::VertexSampler { sampler, index } => {
            one(V, Table::Sampler, *index, *sampler, String::new())
        }
        S::FragmentSampler { sampler, index } => {
            one(F, Table::Sampler, *index, *sampler, String::new())
        }
        S::VertexSamplers { samplers, first } => range(V, Table::Sampler, *first, plain(samplers)),
        S::FragmentSamplers { samplers, first } => {
            range(F, Table::Sampler, *first, plain(samplers))
        }
        S::VertexSamplerClamped {
            sampler,
            clamp,
            index,
        } => one(V, Table::Sampler, *index, *sampler, format!("{clamp:?}")),
        S::FragmentSamplerClamped {
            sampler,
            clamp,
            index,
        } => one(F, Table::Sampler, *index, *sampler, format!("{clamp:?}")),
        S::VertexSamplersClamped { samplers, first } => range(
            V,
            Table::Sampler,
            *first,
            (samplers.iter()).map(|(at, clamp)| (*at, format!("{clamp:?}"))),
        ),
        S::FragmentSamplersClamped { samplers, first } => range(
            F,
            Table::Sampler,
            *first,
            (samplers.iter()).map(|(at, clamp)| (*at, format!("{clamp:?}"))),
        ),
        S::TileThreadgroupMemory {
            length,
            offset,
            index,
        } => memory(T, *index, format!("{length}/{offset}")),
        S::ObjectThreadgroupMemory { length, index } => memory(O, *index, length.to_string()),
        S::TileFunctionTable { state, index, .. } => {
            one(T, Table::FunctionTable, *index, *state, String::new())
        }
        _ if ["draw", "dispatch", "execute"]
            .iter()
            .any(|start| call.starts_with(start)) =>
        {
            vec![Event::Runs(call)]
        }
        _ => vec![Event::Other(call)],
    }
}

/// The events of one step of [`Side::mesh_pass`](crate::case::Side::mesh_pass).
pub fn of_mesh(step: &MeshStep) -> Vec<Event> {
    use MeshStep as S;
    use Stage::{Mesh as M, Object as O};
    let call = step.call();
    match step {
        S::Pipeline(value) => pipeline(call, value),
        S::DepthStencilState(value) => depth_state(call, value),
        S::DepthBias(value) => state(call, value),
        S::ObjectBuffer {
            buffer,
            offset,
            index,
        } => one(O, Table::Buffer, *index, *buffer, offset.to_string()),
        S::MeshBuffer {
            buffer,
            offset,
            index,
        } => one(M, Table::Buffer, *index, *buffer, offset.to_string()),
        S::ObjectBytes { bytes: of, index } => bytes(O, *index, of),
        S::MeshBytes { bytes: of, index } => bytes(M, *index, of),
        S::ObjectBufferOffset { offset, index } => moved(O, *index, offset.to_string()),
        S::MeshBufferOffset { offset, index } => moved(M, *index, offset.to_string()),
        S::ObjectTexture { texture, index } => {
            one(O, Table::Texture, *index, *texture, String::new())
        }
        S::MeshTexture { texture, index } => {
            one(M, Table::Texture, *index, *texture, String::new())
        }
        S::ObjectSampler {
            sampler,
            clamp,
            index,
        } => one(O, Table::Sampler, *index, *sampler, format!("{clamp:?}")),
        S::MeshSampler {
            sampler,
            clamp,
            index,
        } => one(M, Table::Sampler, *index, *sampler, format!("{clamp:?}")),
        S::ObjectThreadgroupMemoryLength { length, index } => memory(O, *index, length.to_string()),
        S::Range {
            stage,
            first,
            slots,
        } => {
            let stage = match stage {
                MeshStage::Object => O,
                MeshStage::Mesh => M,
            };
            match slots {
                MeshSlots::Buffers(of) => range(
                    stage,
                    Table::Buffer,
                    *first,
                    of.iter().map(|(at, offset)| (*at, offset.to_string())),
                ),
                MeshSlots::Textures(of) => range(stage, Table::Texture, *first, plain(of)),
                MeshSlots::Samplers(of) => range(stage, Table::Sampler, *first, plain(of)),
                MeshSlots::ClampedSamplers(of) => range(
                    stage,
                    Table::Sampler,
                    *first,
                    of.iter().map(|(at, clamp)| (*at, format!("{clamp:?}"))),
                ),
            }
        }
        S::DrawThreadgroups { .. } | S::DrawThreads { .. } | S::DrawIndirect { .. } => {
            vec![Event::Runs(call)]
        }
        S::BarrierScope { .. } | S::BarrierResources { .. } => vec![Event::Other(call)],
    }
}

/// One encoder of a case.
#[derive(Clone, Debug)]
pub struct Encoder {
    /// The call of [`Side`](crate::case::Side) that makes it, and which of the case's such calls.
    pub call: &'static str,
    pub nth: usize,
    pub render: bool,
    /// Its pass's colour attachments, by index.
    pub targets: Vec<Option<Target>>,
    pub depth: Option<Target>,
    /// Whether its pass clears an attachment and keeps it, which is work of its own.
    pub clears: bool,
    pub events: Vec<Event>,
    /// Each texture its steps or its pass name.
    pub textures: BTreeMap<u32, Texels>,
}

/// An attachment of a pass.
#[derive(Clone, Copy, Debug)]
pub struct Target {
    pub texture: u32,
    pub stored: bool,
    pub level: u32,
    /// Its first slice, or its first plane of a 3D texture, and how many the pass renders into.
    pub slice: u32,
    pub slices: u32,
}

/// What the words need of a texture.
#[derive(Clone, Copy, Debug)]
pub struct Texels {
    pub usage: u64,
    pub format: PixelFormat,
    pub levels: u32,
    pub slices: u32,
    pub swizzled: bool,
}

/// A view: its texture, the texture it is of, and its first level and slice there.
#[derive(Clone, Copy, Debug)]
pub struct View {
    pub view: u32,
    pub of: u32,
    pub level: u32,
    pub slice: u32,
}

/// A pipeline of a case: its handle, and the slots its functions use.
#[derive(Clone, Debug)]
pub struct Pipeline {
    pub render: bool,
    pub handle: u32,
    pub used: Vec<(Slot, String)>,
    /// Whether each colour attachment has a channel it writes.
    pub writes: Vec<bool>,
}

/// What the encoders of a case are told, in the order its calls make them.
#[derive(Clone, Debug, Default)]
pub struct Heard {
    pub encoders: Vec<Encoder>,
    pub pipelines: Vec<Pipeline>,
    pub views: Vec<View>,
    /// Each depth and stencil state's descriptor, and whether it writes depth.
    pub depth_states: Vec<(String, bool)>,
    /// The words of what a call makes, each with the call and the encoders made before it.
    made: Vec<(usize, &'static str, Word)>,
    calls: usize,
}

fn slots(stage: Stage, bindings: &[Binding]) -> impl Iterator<Item = (Slot, String)> + '_ {
    let used = bindings.iter().filter(|binding| binding.is_used());
    used.flat_map(move |binding| {
        let table = match binding.binding_type() {
            BindingType::Buffer => Some(Table::Buffer),
            BindingType::Texture => Some(Table::Texture),
            BindingType::Sampler => Some(Table::Sampler),
            BindingType::ThreadgroupMemory => Some(Table::ThreadgroupMemory),
            BindingType::VisibleFunctionTable => Some(Table::FunctionTable),
            _ => None,
        };
        let many = binding
            .texture()
            .map_or(1, |texture| texture.array_length().max(1));
        (table.into_iter()).flat_map(move |table| {
            (0..many).map(move |at| {
                let access = format!("{:?}", binding.access());
                (Slot(stage, table, binding.index() + at), access)
            })
        })
    })
}

impl Heard {
    /// The words of the first call that earns any, as the layer stops there, with its name.
    pub fn words(&self) -> Option<(&'static str, Vec<Word>)> {
        let mut words = Vec::new();
        let made = |before: usize| {
            let first = self.made.first().filter(|made| made.0 <= before);
            first.map(|(_, call, word)| (*call, vec![word.clone()]))
        };
        for (at, encoder) in self.encoders.iter().enumerate() {
            if let Some(made) = made(at).filter(|_| words.is_empty()) {
                return Some(made);
            }
            words.extend(words::of(self, encoder));
            let more = self.encoders.get(at + 1);
            let ends = more.is_none_or(|next| next.nth != encoder.nth);
            if ends && !words.is_empty() {
                return Some((encoder.call, words));
            }
        }
        made(self.encoders.len())
    }

    /// The texture `texture` is a view of, or itself, with the first level and slice of it there.
    fn whole(&self, mut texture: u32) -> (u32, u32, u32) {
        let (mut level, mut slice) = (0, 0);
        while let Some(view) = self.views.iter().find(|view| view.view == texture) {
            texture = view.of;
            level += view.level;
            slice += view.slice;
        }
        (texture, level, slice)
    }

    pub fn kernel(&mut self, handle: Handle, bindings: &[Binding]) {
        self.pipelines.push(Pipeline {
            render: false,
            handle: handle.0,
            used: slots(Stage::Kernel, bindings).collect(),
            writes: Vec::new(),
        });
    }

    /// `fetched` are the buffers a vertex descriptor lays out and those its attributes lie in, which
    /// the layer counts as used by whatever function draws.
    pub fn drawing(
        &mut self,
        handle: Handle,
        held: &RenderPipelineReflection,
        fetched: &[u32],
        writes: Vec<bool>,
    ) {
        let fetched = fetched.iter().map(|at| {
            let slot = Slot(Stage::Vertex, Table::Buffer, *at);
            (slot, FETCHED.to_owned())
        });
        let used = slots(Stage::Vertex, held.vertex_bindings())
            .chain(slots(Stage::Fragment, held.fragment_bindings()))
            .chain(slots(Stage::Tile, held.tile_bindings()))
            .chain(slots(Stage::Object, held.object_bindings()))
            .chain(slots(Stage::Mesh, held.mesh_bindings()))
            .chain(fetched)
            .collect();
        self.pipelines.push(Pipeline {
            render: true,
            handle: handle.0,
            used,
            writes,
        });
    }

    /// Hears `call` make the pipeline of a post-tessellation function whose descriptor steps each
    /// buffer an attribute lies in, by its index, as `steps` says.
    pub fn patch(
        &mut self,
        call: &'static str,
        steps: impl IntoIterator<Item = (u32, VertexStepFunction)>,
    ) {
        for (index, step) in steps {
            if step == VertexStepFunction::PerVertex {
                let at = Slot(Stage::Vertex, Table::Buffer, index).to_string();
                self.makes(call, Kind::PatchByVertex, at);
            }
        }
    }

    /// Hears `call` make a pipeline that draws into `colors`.
    pub fn blends(&mut self, call: &'static str, colors: &[Option<ColorAttachmentDescriptor>]) {
        use BlendFactor::{OneMinusSource1Alpha, OneMinusSource1Color, Source1Alpha, Source1Color};
        let second = |of: &ColorAttachmentDescriptor| {
            let factors = [
                of.source_rgb_blend_factor,
                of.destination_rgb_blend_factor,
                of.source_alpha_blend_factor,
                of.destination_alpha_blend_factor,
            ];
            of.blending_enabled
                && factors.iter().any(|factor| {
                    matches!(
                        factor,
                        Source1Color | OneMinusSource1Color | Source1Alpha | OneMinusSource1Alpha
                    )
                })
        };
        let held = || {
            colors
                .iter()
                .enumerate()
                .filter_map(|(at, of)| Some((at, of.as_ref()?)))
        };
        if held().count() > 1 {
            for (at, _) in held().filter(|(_, of)| second(of)) {
                self.makes(
                    call,
                    Kind::SecondOutputBeside,
                    format!("colour attachment {at}"),
                );
            }
        }
    }

    /// Keeps a word of what `call` makes.
    fn makes(&mut self, call: &'static str, kind: Kind, at: String) {
        (self.made).push((self.encoders.len(), call, Word { kind, at }));
    }

    pub fn depth_state(&mut self, descriptor: &DepthStencilDescriptor) {
        let writes = descriptor.depth_write_enabled;
        (self.depth_states).push((format!("{descriptor:?}"), writes));
    }

    pub fn views(&mut self, view: Handle, of: Handle, level: u32, slice: u32) {
        self.views.push(View {
            view: view.0,
            of: of.0,
            level,
            slice,
        });
    }

    fn encoder(&mut self, call: &'static str, events: Vec<Event>) {
        self.encoders.push(Encoder {
            call,
            nth: self.calls,
            render: false,
            targets: Vec::new(),
            depth: None,
            clears: false,
            events,
            textures: BTreeMap::new(),
        });
    }

    /// Says of each texture the encoders since `from` name what `of` answers.
    pub fn textures(&mut self, from: usize, of: impl Fn(u32) -> Option<Texels>) {
        for encoder in &mut self.encoders[from..] {
            let bound = encoder.events.iter().filter_map(|event| match event {
                Event::Bind {
                    slot: Slot(_, Table::Texture, _),
                    object,
                    ..
                } => *object,
                _ => None,
            });
            let targets = encoder.targets.iter().chain([&encoder.depth]);
            let named = bound.chain(targets.filter_map(|at| Some((*at)?.texture)));
            encoder.textures = named.filter_map(|at| Some((at, of(at)?))).collect();
        }
    }

    pub fn dispatch(&mut self, call: &'static str, pipeline: Handle, bindings: &Bindings<'_>) {
        self.calls += 1;
        let mut events = pipeline_of(&pipeline);
        for (table, objects) in [
            (Table::Buffer, bindings.buffers),
            (Table::Texture, bindings.textures),
            (Table::Sampler, bindings.samplers),
        ] {
            events.extend(range(Stage::Kernel, table, 0, plain(objects)));
        }
        events.push(Event::Runs("dispatchThreads"));
        self.encoder(call, events);
    }

    pub fn compute(&mut self, call: &'static str, steps: &[ComputeStep]) {
        self.calls += 1;
        self.encoder(call, steps.iter().flat_map(of_compute).collect());
    }

    pub fn mesh(&mut self, call: &'static str, steps: &[MeshStep]) {
        self.calls += 1;
        self.encoder(call, steps.iter().flat_map(of_mesh).collect());
        let encoder = self.encoders.last_mut().expect("just pushed");
        // The side clears each target of such a pass.
        (encoder.render, encoder.clears) = (true, true);
    }

    pub fn work(&mut self, call: &'static str, work: &[RenderWork]) {
        self.calls += 1;
        for piece in work {
            self.piece(call, piece);
        }
    }

    fn piece(&mut self, call: &'static str, piece: &RenderWork) {
        match piece {
            RenderWork::Pass(pass) => self.pass(call, pass),
            RenderWork::Compute { steps, .. } => {
                self.encoder(call, steps.iter().flat_map(of_compute).collect());
            }
            RenderWork::Fenced(fenced) => self.piece(call, &fenced.command),
            // What the new pipeline of a handle uses is not known.
            RenderWork::MakePipelines(new) => {
                for made in &new.pipelines {
                    let render = matches!(made.functions, NewFunctions::Render { .. });
                    let taken = |of: &Pipeline| (of.render, of.handle) == (render, made.into.0);
                    self.pipelines.retain(|of| !taken(of));
                }
            }
            RenderWork::Dispatch(dispatch) => {
                let mut events = pipeline_of(&dispatch.pipeline);
                let buffers = dispatch.buffers.iter();
                events.extend(range(
                    Stage::Kernel,
                    Table::Buffer,
                    0,
                    buffers.map(|(at, offset)| (*at, offset.to_string())),
                ));
                let textures = plain(&dispatch.textures);
                events.extend(range(Stage::Kernel, Table::Texture, 0, textures));
                events.push(Event::Runs("dispatchThreads"));
                self.encoder(call, events);
            }
            RenderWork::InheritedComputeCommands {
                pipeline, buffers, ..
            } => {
                let mut events = pipeline_of(pipeline);
                events.extend(range(
                    Stage::Kernel,
                    Table::Buffer,
                    0,
                    (buffers.iter()).map(|(at, offset)| (*at, offset.to_string())),
                ));
                events.push(Event::Runs("executeCommandsInBuffer"));
                self.encoder(call, events);
            }
            RenderWork::ComputeCommands { .. } | RenderWork::ComputeCommandsOfRange { .. } => {
                self.encoder(call, vec![Event::Runs("executeCommandsInBuffer")]);
            }
            _ => {}
        }
    }

    fn pass(&mut self, call: &'static str, pass: &RenderPass) {
        // Metal's side makes a child for each part of a parallel pass's steps, the last first.
        let mut parts = Vec::new();
        let mut steps = &pass.steps[..];
        for &many in &pass.children {
            let (part, rest) = steps.split_at(many.min(steps.len()));
            parts.push(part);
            steps = rest;
        }
        parts.reverse();
        if parts.is_empty() || !steps.is_empty() {
            parts.push(steps);
        }
        let stores = |store| {
            matches!(
                store,
                StoreAction::Store | StoreAction::StoreAndMultisampleResolve
            )
        };
        let target = |texture: Handle, store, place: AttachmentPlace| Target {
            texture: texture.0,
            stored: stores(store),
            level: place.level,
            slice: place.slice.max(place.depth_plane),
            slices: pass.array_length.max(1),
        };
        let targets: Vec<_> = (pass.colors.iter())
            .map(|color| Some(target(color.texture?, color.store, color.place)))
            .collect();
        let depth = (pass.depth).map(|at| target(at.texture, at.store, at.place));
        let colors = pass.colors.iter().filter(|color| color.texture.is_some());
        let clears = (colors.map(|color| (color.load, color.store)))
            .chain(pass.depth.map(|at| (at.load, at.store)))
            .chain(pass.stencil.map(|at| (at.load, at.store)))
            .any(|(load, store)| {
                let kept = stores(store) || store == StoreAction::MultisampleResolve;
                load == LoadAction::Clear && kept
            });
        for part in parts {
            self.encoder(call, part.iter().flat_map(of_render).collect());
            let encoder = self.encoders.last_mut().expect("just pushed");
            encoder.render = true;
            encoder.targets = targets.clone();
            encoder.depth = depth;
            encoder.clears = clears;
        }
    }
}
