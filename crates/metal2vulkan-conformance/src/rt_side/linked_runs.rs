//! The rt side's linked-function call: a kernel's state with the functions it links, the tables
//! made of it, and a dispatch.

use super::states::refuses_as_metal;
use super::{waited_for, RtDevice, RtSide, WAIT};
use crate::case::{Answer, Failure, Handle, Side};
use crate::function_facts::constant_values;
use crate::linked_runs::{texels, word_bytes, LinkedOutcome, LinkedRun, MadeBy, Ran, Second};
use crate::transcript::{Negative, Value};
use metal2vulkan::error::{Error, RuntimeInput};
use metal2vulkan::pipeline::LinkedFunctions;
use metal2vulkan_devtools::stitched::{self, Graph};
use metal2vulkan_devtools::try_llvm_assemble_text;
use metal2vulkan_runtime as rt;

fn of_rt(error: rt::Error) -> Failure {
    Failure::of_rt(&error)
}

/// Whether Metal refuses the creation too: [`refuses_as_metal`]'s errors, a visible function no
/// linked function is, and a function added that is not compiled to a binary.
fn refused(error: &rt::Error) -> bool {
    refuses_as_metal(error)
        || matches!(
            error,
            rt::Error::Translation {
                error: Error::NeedsInput(RuntimeInput::LinkedFunction { .. }),
                ..
            } | rt::Error::Refused(rt::Refusal::AddedFunctions {
                cause: rt::AddedFunctionsCause::NotPrecompiled { .. }
            })
        )
}

/// A function of `library` as `made` makes it, to link.
fn linked_function(
    on: &RtDevice,
    library: &rt::Library,
    name: &str,
    made: &MadeBy,
) -> Answer<rt::LinkedFunction> {
    let function = (library.function(name)).map_err(|error| on.translation_failure(&error))?;
    let function = rt::LinkedFunction::new(function);
    Ok(match made {
        MadeBy::Name => function,
        MadeBy::Constants(values) => function.with_constants(constant_values(values)),
        MadeBy::Specialized(name, values) => {
            (function.with_constants(constant_values(values))).with_specialized_name(*name)
        }
    })
}

impl RtSide<'_> {
    /// [`crate::case::Side::stitched_library`]: a library of the modules Metal's stitcher writes
    /// for `graphs`, as its own bytes hold them (`metal2vulkan_devtools::stitched`), since a
    /// consumer hands the runtime the library its Metal made.
    pub(super) fn stitched(&mut self, graphs: &[Graph<'_>]) -> Answer<Handle> {
        let mut modules = Vec::new();
        for graph in graphs {
            let bitcode = try_llvm_assemble_text(&stitched::module(graph))
                .map_err(|why| Failure::named("StitchedModule", format!("{why:?}")))?;
            modules.push((graph.name, bitcode));
        }
        let named: Vec<(&str, &[u8])> = (modules.iter())
            .map(|(name, bitcode)| (*name, bitcode.as_slice()))
            .collect();
        let library = rt::Library::parse(&stitched::library(&named))
            .map_err(|error| self.on.translation_failure(&error))?;
        Ok(super::keep(&mut self.libraries, library))
    }

    /// [`crate::case::Side::linked_run`].
    pub(super) fn run_linked(
        &mut self,
        caller: Handle,
        functions: &[Handle],
        run: &LinkedRun,
    ) -> Answer<LinkedOutcome> {
        let on = self.on;
        let caller = self.held_library(caller)?.clone();
        let functions = (functions.iter())
            .map(|library| self.held_library(*library).cloned())
            .collect::<Answer<Vec<_>>>()?;
        let mut held = Vec::new();
        for linked in run.functions() {
            let library = linked.defining.of(&caller, &functions)?;
            let function = linked_function(on, library, linked.name, &linked.made)?;
            held.push(function.with_precompiled(linked.binary));
        }
        let mut linked = LinkedFunctions::new();
        for function in held.iter().take(run.linked.len()).cloned() {
            match function.precompiled {
                true => linked.binary_functions.push(function),
                false => linked = linked.with_function(function),
            }
        }
        for (name, of) in &run.groups {
            let functions = of.iter().map(|at| held[*at].clone()).collect();
            linked.groups.insert((*name).to_owned(), functions);
        }
        let entry = (caller.function(run.entry)).map_err(|error| on.translation_failure(&error))?;
        let mut entry = rt::FunctionDescriptor::new(entry).with_linked(linked);
        match &run.made {
            MadeBy::Name => {}
            MadeBy::Constants(values) => {
                entry.constants = constant_values(values);
                entry.specialized = true;
            }
            MadeBy::Specialized(..) => return Err(Failure::unavailable("a specialized kernel")),
        }
        let mut descriptor = rt::ComputePipelineDescriptor::new(rt::StageSource::Function(entry));
        if let Some(recursion) = &run.recursion {
            descriptor.max_call_stack_depth = recursion.call_stack;
        }
        descriptor.support_adding_binary_functions = !run.added.is_empty();
        let mut made = (on.device)
            .new_compute_pipeline_state(&descriptor, |samplers| Ok(on.sampler_ids(samplers)));
        let mut rest = held.get(run.linked.len()..).unwrap_or_default();
        for added in &run.added {
            let (functions, after) = rest.split_at(added.len());
            rest = after;
            made = made.and_then(|state| {
                state.new_compute_pipeline_state_with_additional_binary_functions(
                    functions,
                    |samplers| Ok(on.sampler_ids(samplers)),
                )
            });
        }
        let state = match made {
            Ok(state) => state,
            Err(error) if refused(&error) => return Ok(LinkedOutcome::REFUSED),
            Err(error) => return Err(on.failure(&error)),
        };
        if run.threads == 0 {
            return Ok(LinkedOutcome {
                refused: false,
                ran: None,
            });
        }
        let mut tables = Vec::new();
        for entries in &run.tables {
            let wanted = rt::VisibleFunctionTableDescriptor::new(entries.len() as u64);
            let table =
                (state.new_visible_function_table(&wanted)).map_err(|error| on.failure(&error))?;
            let handles: Vec<Option<rt::FunctionHandle>> = (entries.iter())
                .map(|entry| entry.and_then(|at| state.function_handle(&held[at])))
                .collect();
            (table.set_functions(&handles, 0)).map_err(|error| on.failure(&error))?;
            tables.push(table);
        }
        let length = run.words as usize * 4;
        let out = self.zeroed_buffer(length)?;
        let second = match &run.second {
            Second::Unbound | Second::Table(_) | Second::Texels(_) => None,
            Second::Output => Some(self.zeroed_buffer(length)?),
            Second::Words(words) => Some(self.buffer(&word_bytes(words))?),
            Second::TableIds { at, tables: ids } => {
                let mut bytes = vec![0; *at];
                for id in ids {
                    let id = id.map_or(0, |id| tables[id].gpu_resource_id());
                    bytes.extend(id.to_le_bytes());
                }
                Some(self.buffer(&bytes)?)
            }
        };
        let sampled = match &run.second {
            Second::Texels(words) => Some(texels(self, words)?),
            _ => None,
        };
        let depths = match &run.recursion {
            Some(recursion) => Some(self.buffer(&word_bytes(&recursion.depths))?),
            None => None,
        };
        let command_buffer = self.queue()?.command_buffer().map_err(of_rt)?;
        let mut encoder =
            (command_buffer.compute_command_encoder(rt::DispatchType::Serial)).map_err(of_rt)?;
        encoder.set_compute_pipeline_state(&state).map_err(of_rt)?;
        (encoder.set_buffer(Some(self.held(out)?), 0, 0)).map_err(of_rt)?;
        if let Some(second) = second {
            (encoder.set_buffer(Some(self.held(second)?), 0, 1)).map_err(of_rt)?;
        }
        if let Second::Table(at) = run.second {
            (encoder.set_visible_function_table(Some(&tables[at]), 1)).map_err(of_rt)?;
        }
        if let Some(sampled) = sampled {
            (encoder.set_texture(Some(self.held_texture(sampled)?), 0)).map_err(of_rt)?;
        }
        if let Some(depths) = depths {
            (encoder.set_buffer(Some(self.held(depths)?), 0, 2)).map_err(of_rt)?;
        }
        (encoder.dispatch_threads([run.threads, 1, 1], [run.threads, 1, 1])).map_err(of_rt)?;
        encoder.end_encoding();
        command_buffer.commit().map_err(of_rt)?;
        let status = match waited_for(&command_buffer, WAIT) {
            Some(word) => Value::unit_variant(word),
            None => Value::Nothing(Negative::NeverReturned),
        };
        let words = self.read_buffer(out, 0, length)?;
        let second = match (&run.second, second) {
            (Second::Output, Some(second)) => Some(self.read_buffer(second, 0, length)?),
            _ => None,
        };
        Ok(LinkedOutcome {
            refused: false,
            ran: Some(Ran {
                status,
                words,
                second,
            }),
        })
    }
}
