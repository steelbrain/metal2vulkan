//! The rt side's visible-function-table call: a state's handles, its tables, their entries and a
//! dispatch or a draw through one, as the runtime's public API makes them.

use super::{waited_for, RtSide, WAIT};
use crate::case::{Answer, Failure, Field, Handle, Side};
use crate::transcript::{Negative, Value};
use crate::visible_tables::{
    Asked, Binding, Entry, HandleFacts, LinkedList, Made, Maker, StageAsked, TableFacts,
    TableOutcome, TableSpec, Writes, FRAGMENT_VERTEX, RANGE_BINDS,
};
use metal2vulkan::metal::PrimitiveType;
use metal2vulkan::pipeline::{LinkedFunctions, Stage};
use metal2vulkan::Budget;
use metal2vulkan_runtime as rt;

/// The buffer index each caller fixture's function takes its table at.
const TABLE_INDEX: u32 = 1;

/// The colour format of a drawing state that draws, [`Side::render_target`]'s target's.
const TARGET_FORMAT: rt::PixelFormat = rt::PixelFormat::RGBA32Uint;

/// The state a case makes, with the stage its handles are asked of.
enum State {
    Compute(rt::ComputePipelineState),
    Render(rt::RenderPipelineState, StageAsked),
}

/// The consumer's own: what a `stage` the runtime's calls cannot name answers
/// ([`ConsumerObject::RenderStages`](crate::known_gaps::ConsumerObject::RenderStages)).
fn stages_are_the_consumers() -> Failure {
    Failure::named(
        "TheConsumers",
        "metal2vulkan-runtime names one stage of a drawing or a mesh state: its consumer answers a call \
         of the tile stage and of more than one stage",
    )
}

/// `name` and `device` of a handle: the runtime's handle is the word a table's entry holds
/// ([`ConsumerObject::FunctionHandle`](crate::known_gaps::ConsumerObject::FunctionHandle)).
fn handle_getter<T>() -> Field<T> {
    Err(Failure::named(
        "TheConsumers",
        "metal2vulkan-runtime's function handle is the word a table's entry holds: its consumer keeps \
         the function it asked with and the device",
    ))
}

impl State {
    fn handle(&self, function: &rt::LinkedFunction) -> Answer<Option<rt::FunctionHandle>> {
        Ok(match self {
            State::Compute(state) => state.function_handle(function),
            State::Render(state, asked) => state.function_handle(function, stage_of(*asked)?),
        })
    }

    /// The table. The runtime's call takes no stage, and Metal's changes nothing of the table where
    /// it is one stage, so this side refuses more than one alone.
    fn table(
        &self,
        on: &super::RtDevice,
        descriptor: &rt::VisibleFunctionTableDescriptor,
    ) -> Answer<rt::VisibleFunctionTable> {
        match self {
            State::Compute(state) => state.new_visible_function_table(descriptor),
            State::Render(_, StageAsked::VertexAndFragment) => {
                return Err(stages_are_the_consumers())
            }
            State::Render(state, _) => state.new_visible_function_table(descriptor),
        }
        .map_err(|error| on.failure(&error))
    }
}

/// The runtime's stage of the `stage` a case passes.
fn stage_of(stage: StageAsked) -> Answer<Stage> {
    match stage {
        StageAsked::Vertex => Ok(Stage::Vertex),
        StageAsked::Fragment => Ok(Stage::Fragment),
        StageAsked::Object => Ok(Stage::Object),
        StageAsked::Mesh => Ok(Stage::Mesh),
        StageAsked::Tile | StageAsked::VertexAndFragment => Err(stages_are_the_consumers()),
    }
}

impl RtSide<'_> {
    /// [`crate::case::Side::visible_function_table`]: the runtime's state of `spec.entry` of
    /// `caller`, linking `spec.linked`'s functions of `functions` in the order the spec states,
    /// made as the case's maker makes it: a compute state; a drawing state whose vertex function
    /// is the entry, with no fragment function and rasterization off; or one whose fragment
    /// function is, behind the caller's own vertex function. The runtime's refusal of the state is
    /// the answer. A tile stage answers the tile state unavailable, as the runtime makes none.
    pub(super) fn table(
        &mut self,
        caller: Handle,
        functions: Handle,
        spec: &TableSpec<'_>,
    ) -> Answer<TableOutcome> {
        let on = self.on;
        let translated = |error: metal2vulkan::error::Error| on.translation_failure(&error);
        let defining = self.held_library(functions)?.clone();
        let mut linked = LinkedFunctions::new();
        for (name, list) in spec.linked.functions {
            let function = defining.function(name).map_err(translated)?;
            linked = match list {
                LinkedList::Functions => linked.with_function(function),
                LinkedList::PrivateFunctions => linked.with_private_function(function),
            };
        }
        let caller = self.held_library(caller)?.clone();
        let entry = caller.function(spec.entry).map_err(translated)?;
        let stage =
            rt::StageSource::Function(rt::FunctionDescriptor::new(entry).with_linked(linked));
        let render = |descriptor: &rt::RenderPipelineDescriptor| {
            (on.device)
                .new_render_pipeline_state(descriptor, |samplers| Ok(on.sampler_ids(samplers)))
                .map_err(|error| on.failure(&error))
        };
        let state = match spec.maker {
            Maker::Compute => State::Compute(
                (on.device)
                    .new_compute_pipeline_state(
                        &rt::ComputePipelineDescriptor::new(stage),
                        |samplers| Ok(on.sampler_ids(samplers)),
                    )
                    .map_err(|error| on.failure(&error))?,
            ),
            Maker::DrawingStage(asked) => {
                let mut descriptor = rt::RenderPipelineDescriptor::new(stage);
                descriptor.rasterization_enabled = false;
                if spec.runs() {
                    descriptor.color_attachments[0] =
                        Some(rt::ColorAttachmentDescriptor::new(TARGET_FORMAT));
                }
                State::Render(render(&descriptor)?, asked)
            }
            Maker::DrawingFragment => {
                let vertex = caller.function(FRAGMENT_VERTEX).map_err(translated)?;
                let vertex = rt::StageSource::Function(rt::FunctionDescriptor::new(vertex));
                let mut descriptor = rt::RenderPipelineDescriptor::new(vertex);
                descriptor.fragment = Some(stage);
                descriptor.color_attachments[0] =
                    Some(rt::ColorAttachmentDescriptor::new(TARGET_FORMAT));
                State::Render(render(&descriptor)?, StageAsked::Fragment)
            }
            Maker::TileStage(_) => return Err(Failure::unavailable("tile_pipeline")),
        };
        self.table_of(&state, &defining, spec)
    }

    /// The handles `state` answers for `spec.handles` of `defining`, the table it makes and the
    /// entries the case writes, and the words `spec.threads` threads write through it.
    fn table_of(
        &mut self,
        state: &State,
        defining: &rt::Library,
        spec: &TableSpec<'_>,
    ) -> Answer<TableOutcome> {
        let on = self.on;
        let translated = |error: metal2vulkan::error::Error| on.translation_failure(&error);
        let budget = Budget::standard();
        let mut handles = Vec::new();
        let mut function_types = Vec::new();
        let mut held = Vec::new();
        for name in spec.handles {
            let function = defining.function(name).map_err(translated)?;
            let properties = function.properties(&budget).map_err(translated)?;
            function_types.push(properties.function_type());
            let function = rt::LinkedFunction::new(function);
            let handle = state.handle(&function);
            handles.push(match &handle {
                Ok(Some(_)) => Asked::Handle(HandleFacts {
                    name: handle_getter(),
                    device_is_the_cases: handle_getter(),
                }),
                Ok(None) => Asked::Nil,
                Err(failure) => Asked::Refused(failure.clone()),
            });
            held.push((*name, handle.ok().flatten()));
        }
        let handle_of = |name: &str| {
            (held.iter())
                .find(|(of, _)| *of == name)
                .and_then(|(_, handle)| *handle)
        };
        let wanted = rt::VisibleFunctionTableDescriptor::new(u64::from(spec.function_count));
        let descriptor_function_count = wanted.function_count;
        let table = state.table(on, &wanted);
        let second = (spec.second_table).then(|| state.table(on, &wanted));
        let made = match &table {
            Ok(table) => Made::Table(TableFacts {
                resource_id_is_non_zero: table.gpu_resource_id() != 0,
                a_second_tables_id_differs: second.as_ref().map(|second| {
                    (second.as_ref()).is_ok_and(|s| s.gpu_resource_id() != table.gpu_resource_id())
                }),
                device_is_the_cases: Err(Failure::unavailable("device")),
            }),
            Err(failure) => Made::Refused(failure.clone()),
        };
        let taken: Vec<Option<rt::FunctionHandle>> = (spec.entries.iter())
            .map(|entry| match entry {
                Entry::Function(name) => handle_of(name),
                Entry::Nil => None,
            })
            .collect();
        let entries_written = match (&table, spec.writes) {
            (Err(_), _) => Ok(()),
            (Ok(table), Writes::OneAtATime) => (0..)
                .zip(&taken)
                .try_for_each(|(at, handle)| table.set_function(*handle, at)),
            (Ok(table), Writes::WholeRange) => table.set_functions(&taken, 0),
        }
        .map_err(|error| on.failure(&error));
        let Some(threads) = spec.threads else {
            return Ok(TableOutcome::read_only(
                handles,
                descriptor_function_count,
                function_types,
                made,
            ));
        };
        let out = self.zeroed_buffer(threads as usize * 4)?;
        let buffer = self.held(out)?.clone();
        let of_rt = |error: rt::Error| Failure::of_rt(&error);
        // Each table index with what is bound at it, in order: a range bind is a loop of the
        // runtime's one setter.
        let made_table = table.as_ref().ok();
        let binds: Vec<(Option<&rt::VisibleFunctionTable>, u32)> = match spec.binding {
            Binding::Unbound => Vec::new(),
            Binding::Bound => (made_table.iter())
                .map(|table| (Some(*table), TABLE_INDEX))
                .collect(),
            Binding::InRange => (RANGE_BINDS.iter())
                .flat_map(|slots| slots.iter().zip(TABLE_INDEX..))
                .map(|(held, index)| (made_table.filter(|_| *held), index))
                .collect(),
        };
        let command_buffer = match state {
            State::Compute(state) => {
                let command_buffer = self.queue()?.command_buffer().map_err(of_rt)?;
                let mut encoder = (command_buffer
                    .compute_command_encoder(rt::DispatchType::Serial))
                .map_err(of_rt)?;
                encoder.set_compute_pipeline_state(state).map_err(of_rt)?;
                encoder.set_buffer(Some(&buffer), 0, 0).map_err(of_rt)?;
                for (table, index) in binds {
                    (encoder.set_visible_function_table(table, index)).map_err(of_rt)?;
                }
                (encoder.dispatch_threadgroups([threads, 1, 1], [1, 1, 1])).map_err(of_rt)?;
                encoder.end_encoding();
                command_buffer
            }
            State::Render(state, asked) => {
                let target = self.render_target(threads, 1)?;
                let mut pass = rt::RenderPassDescriptor::default();
                pass.color_attachments[0].texture = Some(self.held_texture(target)?.clone());
                pass.color_attachments[0].load_action = rt::LoadAction::Clear;
                pass.color_attachments[0].store_action = rt::StoreAction::Store;
                let queue = self.queue()?.clone();
                let mut command_buffer = queue.command_buffer().map_err(of_rt)?;
                let mut encoder = (command_buffer.render_command_encoder(&pass)).map_err(of_rt)?;
                encoder.set_render_pipeline_state(state).map_err(of_rt)?;
                if *asked == StageAsked::Fragment {
                    (encoder.set_fragment_buffer(Some(&buffer), 0, 0)).map_err(of_rt)?;
                    for (table, index) in binds {
                        (encoder.set_fragment_visible_function_table(table, index))
                            .map_err(of_rt)?;
                    }
                    self.ahead_of_a_draw(&queue, &mut command_buffer, &mut encoder)?;
                    encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                } else {
                    (encoder.set_vertex_buffer(Some(&buffer), 0, 0)).map_err(of_rt)?;
                    for (table, index) in binds {
                        (encoder.set_vertex_visible_function_table(table, index)).map_err(of_rt)?;
                    }
                    self.ahead_of_a_draw(&queue, &mut command_buffer, &mut encoder)?;
                    encoder.draw_primitives(PrimitiveType::Point, 0, threads, 1, 0)
                }
                .map_err(of_rt)?;
                encoder.end_encoding();
                command_buffer
            }
        };
        command_buffer.commit().map_err(of_rt)?;
        let status = match waited_for(&command_buffer, WAIT) {
            Some(word) => Value::unit_variant(word),
            None => Value::Nothing(Negative::NeverReturned),
        };
        let bytes = self.read_buffer(out, 0, threads as usize * 4)?;
        let words = (bytes.as_chunks::<4>().0.iter())
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        Ok(TableOutcome {
            handles,
            descriptor_function_count,
            function_types,
            table: made,
            entries_written,
            words,
            status,
        })
    }
}
