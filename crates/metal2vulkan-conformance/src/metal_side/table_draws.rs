//! Metal's side of [`crate::case::Side::table_draws`] ([`crate::table_draws`]).

use super::{draws_into_target, status_word, waited, MetalSide};
use crate::case::{Answer, Failure, Handle, Side};
use crate::table_draws::{
    numbered, TableDraws, TablePass, TableStage, TableStep, COLUMNS, FRAGMENT, TABLE_INDEX, VERTEX,
};
use crate::transcript::Value;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSUInteger};
use objc2_metal::{
    MTLCommandBuffer, MTLCommandEncoder, MTLDevice, MTLFunctionHandle, MTLLinkedFunctions,
    MTLPrimitiveType, MTLRenderCommandEncoder, MTLRenderPipelineDescriptor, MTLRenderPipelineState,
    MTLRenderStages, MTLVisibleFunctionTable, MTLVisibleFunctionTableDescriptor,
};

/// One table: its state by number, its stage and the table.
type Table = (
    usize,
    TableStage,
    Retained<ProtocolObject<dyn MTLVisibleFunctionTable>>,
);

/// The states and tables a case's passes name.
struct Made<'a> {
    side: &'a MetalSide,
    functions: Handle,
    states: Vec<Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
    tables: Vec<Table>,
}

/// Metal's name of `stage`.
fn stages(stage: TableStage) -> MTLRenderStages {
    match stage {
        TableStage::Vertex => MTLRenderStages::Vertex,
        TableStage::Fragment => MTLRenderStages::Fragment,
    }
}

impl MetalSide {
    /// `newRenderPipelineStateWithDescriptor:error:` of the case's two functions, each stage with
    /// the functions `spec` links to it.
    fn linking_state(
        &self,
        caller: Handle,
        functions: Handle,
        spec: &TableDraws,
        state: usize,
    ) -> Answer<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
        let linked = |stage: TableStage| -> Answer<Retained<MTLLinkedFunctions>> {
            let held = (spec.linked(state, stage).iter())
                .map(|name| self.function_of(functions, name))
                .collect::<Answer<Vec<_>>>()?;
            let linked = MTLLinkedFunctions::linkedFunctions();
            linked.setFunctions(Some(&NSArray::from_retained_slice(&held)));
            Ok(linked)
        };
        let descriptor = MTLRenderPipelineDescriptor::new();
        descriptor.setVertexFunction(Some(&*self.function_of(caller, VERTEX)?));
        descriptor.setFragmentFunction(Some(&*self.function_of(caller, FRAGMENT)?));
        descriptor.setVertexLinkedFunctions(Some(&*linked(TableStage::Vertex)?));
        descriptor.setFragmentLinkedFunctions(Some(&*linked(TableStage::Fragment)?));
        draws_into_target(&descriptor);
        (self.device)
            .newRenderPipelineStateWithDescriptor_error(&descriptor)
            .map_err(|error| {
                Failure::named(
                    "NewRenderPipelineState",
                    error.localizedDescription().to_string(),
                )
            })
    }

    pub(super) fn answer_table_draws(
        &mut self,
        caller: Handle,
        functions: Handle,
        spec: &TableDraws,
    ) -> Answer<Vec<TablePass>> {
        let states = (0..spec.states.len())
            .map(|state| self.linking_state(caller, functions, spec, state))
            .collect::<Answer<Vec<_>>>()?;
        let mut tables = Vec::with_capacity(spec.tables.len());
        for table in spec.tables {
            let wanted = MTLVisibleFunctionTableDescriptor::visibleFunctionTableDescriptor();
            // SAFETY: the count is the entries the case states, three at most.
            unsafe { wanted.setFunctionCount(table.entries.len() as NSUInteger) };
            let state = numbered(&states, table.state, "pipeline state")?;
            let made: Option<Retained<ProtocolObject<dyn MTLVisibleFunctionTable>>> =
                state.newVisibleFunctionTableWithDescriptor_stage(&wanted, stages(table.stage));
            let made =
                made.ok_or_else(|| Failure::named("NewVisibleFunctionTable", "returned nil"))?;
            tables.push((table.state, table.stage, made));
        }
        let mut targets = Vec::with_capacity(spec.passes.len());
        for _ in spec.passes {
            targets.push(self.render_target(COLUMNS, 1)?);
        }
        let made = Made {
            side: self,
            functions,
            states,
            tables,
        };
        for (at, table) in spec.tables.iter().enumerate() {
            for (entry, function) in (0..).zip(table.entries) {
                made.write(at, entry, *function)?;
            }
        }
        let mut answers = Vec::with_capacity(spec.passes.len());
        for (steps, target) in spec.passes.iter().zip(&targets) {
            answers.push(made.pass(*target, steps)?);
        }
        (answers.into_iter().zip(targets))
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
        let handle: Option<Retained<ProtocolObject<dyn MTLFunctionHandle>>> = match function {
            None => None,
            Some(name) => {
                let function = self.side.function_of(self.functions, name)?;
                // SAFETY: the function is one the state links to the one stage named.
                let handle =
                    unsafe { state.functionHandleWithFunction_stage(&function, stages(*stage)) };
                Some(handle.ok_or_else(|| Failure::named("FunctionHandle", name.to_owned()))?)
            }
        };
        // SAFETY: the handle is of the table's own state and stage, and every entry a case writes
        // is below the count its table was made with, which the case module's test holds.
        unsafe { table.setFunction_atIndex(handle.as_deref(), at as NSUInteger) };
        Ok(())
    }

    /// One pass over `target`, waited for: its command buffer's status.
    fn pass(&self, target: Handle, steps: &[TableStep]) -> Answer<Value> {
        let (command_buffer, encoder) = self.side.pass(&[target], None)?;
        let encoder: &ProtocolObject<dyn MTLRenderCommandEncoder> = &encoder;
        let bind =
            |stage: TableStage, table: Option<&ProtocolObject<dyn MTLVisibleFunctionTable>>| {
                let index = TABLE_INDEX as NSUInteger;
                // SAFETY: the index is the one both functions declare their table at, and the table is
                // of the state the next draw uses, which the case module's test holds.
                unsafe {
                    match stage {
                        TableStage::Vertex => {
                            encoder.setVertexVisibleFunctionTable_atBufferIndex(table, index);
                        }
                        TableStage::Fragment => {
                            encoder.setFragmentVisibleFunctionTable_atBufferIndex(table, index);
                        }
                    }
                }
            };
        for step in steps {
            match *step {
                TableStep::State(state) => {
                    encoder.setRenderPipelineState(numbered(
                        &self.states,
                        state,
                        "pipeline state",
                    )?);
                }
                TableStep::Bind(table) => {
                    let (_, stage, table) = numbered(&self.tables, table, "table")?;
                    bind(*stage, Some(table));
                }
                TableStep::Unbind(stage) => bind(stage, None),
                TableStep::Write {
                    table,
                    at,
                    function,
                } => self.write(table, at, function)?,
                // SAFETY: the vertex function reads no buffer but its table.
                TableStep::Draw(column) => unsafe {
                    encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                        MTLPrimitiveType::TriangleStrip,
                        0,
                        4,
                        1,
                        column as NSUInteger,
                    );
                },
            }
        }
        encoder.endEncoding();
        command_buffer.commit();
        waited(&command_buffer);
        Ok(Value::unit_variant(status_word(command_buffer.status())))
    }
}
