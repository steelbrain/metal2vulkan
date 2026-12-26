//! The rt side's [`crate::case::Side::table_draws`] ([`crate::table_draws`]).

use super::{waited_for, RtSide, WAIT};
use crate::case::{Answer, Failure, Handle, Side};
use crate::table_draws::{
    numbered, TableDraws, TablePass, TableStage, TableStep, COLUMNS, FRAGMENT, TABLE_INDEX, VERTEX,
};
use crate::transcript::{Negative, Value};
use metal2vulkan::metal::PrimitiveType;
use metal2vulkan::pipeline::{LinkedFunctions, Stage};
use metal2vulkan_runtime as rt;

/// The colour format of [`Side::render_target`]'s target.
const TARGET_FORMAT: rt::PixelFormat = rt::PixelFormat::RGBA32Uint;

/// The states and tables a case's passes name.
struct Made<'a> {
    on: &'a super::RtDevice,
    defining: rt::Library,
    states: Vec<rt::RenderPipelineState>,
    tables: Vec<(usize, TableStage, rt::VisibleFunctionTable)>,
}

fn of_rt(error: rt::Error) -> Failure {
    Failure::of_rt(&error)
}

impl RtSide<'_> {
    pub(super) fn answer_table_draws(
        &mut self,
        caller: Handle,
        functions: Handle,
        spec: &TableDraws,
    ) -> Answer<Vec<TablePass>> {
        let on = self.on;
        let translated = |error: metal2vulkan::error::Error| on.translation_failure(&error);
        let caller = self.held_library(caller)?.clone();
        let defining = self.held_library(functions)?.clone();
        let stage = |state: usize, stage: TableStage, entry: &str| {
            let mut linked = LinkedFunctions::new();
            for name in spec.linked(state, stage) {
                linked = linked.with_function(defining.function(name).map_err(translated)?);
            }
            let entry = caller.function(entry).map_err(translated)?;
            Ok(rt::StageSource::Function(
                rt::FunctionDescriptor::new(entry).with_linked(linked),
            ))
        };
        let mut states = Vec::with_capacity(spec.states.len());
        for state in 0..spec.states.len() {
            let vertex = stage(state, TableStage::Vertex, VERTEX)?;
            let mut descriptor = rt::RenderPipelineDescriptor::new(vertex);
            descriptor.fragment = Some(stage(state, TableStage::Fragment, FRAGMENT)?);
            descriptor.support_adding_vertex_binary_functions = !spec.added.is_empty();
            descriptor.support_adding_fragment_binary_functions = !spec.added.is_empty();
            descriptor.color_attachments[0] =
                Some(rt::ColorAttachmentDescriptor::new(TARGET_FORMAT));
            states.push(
                (on.device)
                    .new_render_pipeline_state(&descriptor, |samplers| Ok(on.sampler_ids(samplers)))
                    .map_err(|error| on.failure(&error))?,
            );
        }
        for added in spec.added {
            let given = |stage: TableStage| {
                (TableDraws::given(added, stage).iter())
                    .map(|name| {
                        let function = defining.function(name).map_err(translated)?;
                        Ok(rt::LinkedFunction::new(function).with_precompiled(true))
                    })
                    .collect::<Answer<Vec<_>>>()
            };
            let mut functions = rt::RenderPipelineFunctionsDescriptor::new();
            functions.vertex_additional_binary_functions = given(TableStage::Vertex)?;
            functions.fragment_additional_binary_functions = given(TableStage::Fragment)?;
            let state = numbered(&states, added.state, "pipeline state")?
                .new_render_pipeline_state_with_additional_binary_functions(
                    &functions,
                    |samplers| Ok(on.sampler_ids(samplers)),
                )
                .map_err(|error| on.failure(&error))?;
            states.push(state);
        }
        let mut tables = Vec::with_capacity(spec.tables.len());
        for table in spec.tables {
            let wanted = rt::VisibleFunctionTableDescriptor::new(table.entries.len() as u64);
            let made = numbered(&states, table.state, "pipeline state")?
                .new_visible_function_table(&wanted)
                .map_err(|error| on.failure(&error))?;
            tables.push((table.state, table.stage, made));
        }
        let made = Made {
            on,
            defining,
            states,
            tables,
        };
        for (at, table) in spec.tables.iter().enumerate() {
            for (entry, function) in (0..).zip(table.entries) {
                made.write(at, entry, *function)?;
            }
        }
        let mut answers = Vec::with_capacity(spec.passes.len());
        for steps in spec.passes {
            let target = self.render_target(COLUMNS, 1)?;
            let mut pass = rt::RenderPassDescriptor::default();
            pass.color_attachments[0].texture = Some(self.held_texture(target)?.clone());
            pass.color_attachments[0].load_action = rt::LoadAction::Clear;
            pass.color_attachments[0].clear_color = rt::ClearColor::new(0.0, 0.0, 0.0, 0.0);
            pass.color_attachments[0].store_action = rt::StoreAction::Store;
            let queue = self.queue()?.clone();
            let mut command_buffer = queue.command_buffer().map_err(of_rt)?;
            let encoder = (command_buffer.render_command_encoder(&pass)).map_err(of_rt)?;
            // A step writes a table from the host.
            self.pieces_wait(true);
            made.encode(encoder, steps, |encoder| {
                self.ahead_of_a_draw(&queue, &mut command_buffer, encoder)
            })?;
            self.pieces_go()?;
            command_buffer.commit().map_err(of_rt)?;
            let status = match waited_for(&command_buffer, WAIT) {
                Some(word) => Value::unit_variant(word),
                None => Value::Nothing(Negative::NeverReturned),
            };
            answers.push((status, target));
        }
        (answers.into_iter())
            .map(|(status, target)| {
                let texels = self.read_texture(target, [COLUMNS, 1], COLUMNS * 16)?;
                Ok(TablePass::of(status, &texels))
            })
            .collect()
    }
}

impl Made<'_> {
    /// `setFunction:atIndex:` of the handle the table's own state answers for `function`.
    fn write(&self, table: usize, at: u32, function: Option<&str>) -> Answer<()> {
        let (state, stage, table) = numbered(&self.tables, table, "table")?;
        let state = numbered(&self.states, *state, "pipeline state")?;
        let handle = match function {
            None => None,
            Some(name) => {
                let function = (self.defining.function(name))
                    .map_err(|error| self.on.translation_failure(&error))?;
                let stage = match stage {
                    TableStage::Vertex => Stage::Vertex,
                    TableStage::Fragment => Stage::Fragment,
                };
                let handle = state.function_handle(&rt::LinkedFunction::new(function), stage);
                Some(handle.ok_or_else(|| Failure::named("FunctionHandle", name.to_owned()))?)
            }
        };
        (table.set_function(handle, at)).map_err(|error| self.on.failure(&error))
    }

    /// A pass's `steps`, and the end of its encoder.
    fn encode(
        &self,
        mut encoder: rt::RenderCommandEncoder,
        steps: &[TableStep],
        mut ahead: impl FnMut(&mut rt::RenderCommandEncoder) -> Answer<()>,
    ) -> Answer<()> {
        let bind = |encoder: &mut rt::RenderCommandEncoder,
                    stage: TableStage,
                    table: Option<&rt::VisibleFunctionTable>| {
            match stage {
                TableStage::Vertex => encoder.set_vertex_visible_function_table(table, TABLE_INDEX),
                TableStage::Fragment => {
                    encoder.set_fragment_visible_function_table(table, TABLE_INDEX)
                }
            }
            .map_err(of_rt)
        };
        for step in steps {
            match *step {
                TableStep::State(state) => {
                    let state = numbered(&self.states, state, "pipeline state")?;
                    encoder.set_render_pipeline_state(state).map_err(of_rt)?;
                }
                TableStep::Bind(table) => {
                    let (_, stage, table) = numbered(&self.tables, table, "table")?;
                    bind(&mut encoder, *stage, Some(table))?;
                }
                TableStep::Unbind(stage) => bind(&mut encoder, stage, None)?,
                TableStep::Write {
                    table,
                    at,
                    function,
                } => self.write(table, at, function)?,
                TableStep::Draw(column) => {
                    ahead(&mut encoder)?;
                    (encoder.draw_primitives(PrimitiveType::TriangleStrip, 0, 4, 1, column))
                        .map_err(of_rt)?;
                }
            }
        }
        encoder.end_encoding();
        Ok(())
    }
}
