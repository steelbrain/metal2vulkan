//! The rt side's pipeline creation through a completion handler, beside the same descriptor's made
//! at once ([`crate::pipeline_handlers`]). The runtime's calls return what Metal's handler
//! receives, so this side makes each state twice.

use super::RtSide;
use crate::case::{Answer, Failure, Handle, Side};
use crate::pipeline_handlers::{BothPaths, Delivered, Form, Handled, StateFacts, IMAGEBLOCK};
use crate::values::PipelineOption;
use metal2vulkan::Budget;

impl RtSide<'_> {
    /// [`crate::case::Side::pipeline_both_paths`].
    pub(super) fn both_paths(&mut self, library: Handle, form: &Form<'_>) -> Answer<BothPaths> {
        let through_the_handler = self.delivery(library, form)?;
        let synchronous = self.delivery(library, form)?;
        Ok(BothPaths::new(
            Handled::answered(through_the_handler),
            synchronous,
        ))
    }

    /// What one creation of `form` delivers: the state's own facts, or the refusal. A reflection
    /// is the descriptor's own answer, which a consumer asks for under every option word but
    /// `MTLPipelineOptionNone`.
    fn delivery(&mut self, library: Handle, form: &Form<'_>) -> Answer<Delivered> {
        let (options, made) = match form {
            Form::Render { spec, options } => (*options, self.make_render_pipeline(library, spec)),
            Form::ComputeFunction { entry, options } => {
                (*options, self.compute_pipeline(library, entry))
            }
            Form::ComputeDescriptor { spec, options } => {
                (Some(*options), self.described_compute(library, spec))
            }
            Form::Mesh { functions, options } => {
                (Some(*options), self.mesh_state(library, functions, false))
            }
            Form::Tile { .. } => return Err(Failure::unavailable("tile_pipeline")),
        };
        let state = match made {
            Ok(state) => state,
            Err(failure) if failure.is_a_gap() => return Err(failure),
            Err(_) => return Ok(Delivered::refused(options.is_some())),
        };
        let facts = match form {
            Form::ComputeFunction { .. } | Form::ComputeDescriptor { .. } => {
                StateFacts::Compute(self.compute_state_facts(state, IMAGEBLOCK)?)
            }
            _ => StateFacts::Render(self.render_state_facts(state, IMAGEBLOCK)?),
        };
        Ok(match options {
            None => Delivered::made(facts),
            Some(options) if options == PipelineOption::NONE.raw() => {
                Delivered::reflected(facts, false)
            }
            Some(_) => Delivered::reflected(facts, self.reflects(library, form)?),
        })
    }

    /// Whether the descriptor of `form` answers a reflection.
    fn reflects(&mut self, library: Handle, form: &Form<'_>) -> Answer<bool> {
        let budget = Budget::standard();
        Ok(match form {
            Form::Render { spec, .. } => {
                (self.descriptor_of(library, spec)?.reflection(&budget)).is_ok()
            }
            Form::ComputeFunction { entry, .. } => self.kernel_bindings(library, entry).is_ok(),
            Form::ComputeDescriptor { spec, .. } => {
                self.kernel_bindings(library, spec.entry).is_ok()
            }
            Form::Mesh { functions, .. } => {
                let mut descriptor = self.mesh_stages(library, functions.object, functions.mesh)?;
                descriptor.fragment = Some(self.kernel(library, functions.fragment)?);
                descriptor.reflection(&budget).is_ok()
            }
            Form::Tile { .. } => return Err(Failure::unavailable("tile_pipeline")),
        })
    }
}
