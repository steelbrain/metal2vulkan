//! The rt side's visible-function-table call: a state's handles, its tables, their entries and a
//! dispatch or a draw through one, as the runtime's public API makes them.

use super::{waited_for, RtSide, WAIT};
use crate::case::{Answer, Failure, Handle, Side};
use crate::transcript::{Negative, Value};
use crate::visible_tables::{
    Asked, Binding, Entry, HandleFacts, LinkedList, Made, Maker, StageAsked, TableFacts,
    TableOutcome, TableSpec, Writes, FRAGMENT_VERTEX,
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
    /// The runtime's calls name one stage or none, so its consumer answers the nils of more than
    /// one, and of a handle at the tile stage, which the runtime does not name.
    Render(rt::RenderPipelineState, StageAsked),
}

impl State {
    fn handle(&self, function: &rt::LinkedFunction) -> Option<rt::FunctionHandle> {
        match self {
            State::Compute(state) => state.function_handle(function),
            State::Render(state, asked) => state.function_handle(function, stage_of(*asked)?),
        }
    }

    /// The table, `None` for Metal's nil.
    fn table(
        &self,
        descriptor: &rt::VisibleFunctionTableDescriptor,
    ) -> Result<Option<rt::VisibleFunctionTable>, rt::Error> {
        match self {
            State::Compute(state) => state.new_visible_function_table(descriptor).map(Some),
            State::Render(_, StageAsked::VertexAndFragment) => Ok(None),
            State::Render(state, _) => state.new_visible_function_table(descriptor).map(Some),
        }
    }
}

/// The runtime's stage of the `stage` a case passes; `None` for the tile stage and for more than
/// one.
fn stage_of(stage: StageAsked) -> Option<Stage> {
    match stage {
        StageAsked::Vertex => Some(Stage::Vertex),
        StageAsked::Fragment => Some(Stage::Fragment),
        StageAsked::Object => Some(Stage::Object),
        StageAsked::Mesh => Some(Stage::Mesh),
        StageAsked::Tile | StageAsked::VertexAndFragment => None,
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
    /// entries the case writes, and the words `spec.threads` threads write through it. A handle's
    /// `name` and `device` are its consumer's answers: the runtime's handle is the word a table
    /// entry holds, and the consumer names the function it asked of and answers its own device. So
    /// is a table's `device`.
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
            handles.push(Asked::answered(handle.map(|_| HandleFacts {
                name: function.name().to_owned(),
                device_is_the_cases: true,
            })));
            held.push((*name, handle));
        }
        let handle_of = |name: &str| {
            (held.iter())
                .find(|(of, _)| *of == name)
                .and_then(|(_, handle)| *handle)
        };
        let wanted = rt::VisibleFunctionTableDescriptor::new(u64::from(spec.function_count));
        let descriptor_function_count = wanted.function_count;
        let table = state.table(&wanted).map_err(|error| on.failure(&error));
        let second = (spec.second_table).then(|| state.table(&wanted));
        let made = match &table {
            Ok(None) => Made::Nil,
            Ok(Some(table)) => Made::Table(TableFacts {
                resource_id_is_non_zero: table.gpu_resource_id() != 0,
                a_second_tables_id_differs: second.as_ref().map(|second| {
                    (second.as_ref().ok().and_then(Option::as_ref))
                        .is_some_and(|s| s.gpu_resource_id() != table.gpu_resource_id())
                }),
                device_is_the_cases: true,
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
            (Err(_) | Ok(None), _) => Ok(()),
            (Ok(Some(table)), Writes::OneAtATime) => (0..)
                .zip(&taken)
                .try_for_each(|(at, handle)| table.set_function(*handle, at)),
            (Ok(Some(table)), Writes::WholeRange) => table.set_functions(&taken, 0),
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
        let bound = (table.as_ref().ok())
            .and_then(Option::as_ref)
            .filter(|_| spec.binding == Binding::Bound);
        let command_buffer = match state {
            State::Compute(state) => {
                let command_buffer = self.queue()?.command_buffer().map_err(of_rt)?;
                let mut encoder = (command_buffer
                    .compute_command_encoder(rt::DispatchType::Serial))
                .map_err(of_rt)?;
                encoder.set_compute_pipeline_state(state).map_err(of_rt)?;
                encoder.set_buffer(Some(&buffer), 0, 0).map_err(of_rt)?;
                if bound.is_some() {
                    (encoder.set_visible_function_table(bound, TABLE_INDEX)).map_err(of_rt)?;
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
                let command_buffer = self.queue()?.command_buffer().map_err(of_rt)?;
                let mut encoder = (command_buffer.render_command_encoder(&pass)).map_err(of_rt)?;
                encoder.set_render_pipeline_state(state).map_err(of_rt)?;
                if *asked == StageAsked::Fragment {
                    (encoder.set_fragment_buffer(Some(&buffer), 0, 0)).map_err(of_rt)?;
                    if bound.is_some() {
                        (encoder.set_fragment_visible_function_table(bound, TABLE_INDEX))
                            .map_err(of_rt)?;
                    }
                    encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                } else {
                    (encoder.set_vertex_buffer(Some(&buffer), 0, 0)).map_err(of_rt)?;
                    if bound.is_some() {
                        (encoder.set_vertex_visible_function_table(bound, TABLE_INDEX))
                            .map_err(of_rt)?;
                    }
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
