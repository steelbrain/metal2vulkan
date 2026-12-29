//! An open render pass cut in two between two command buffers
//! ([`RenderCommandEncoder::continue_in`]): the pass so far ends in the first with every
//! attachment stored, and the encoder goes on in the second, which loads them, with everything it
//! held. The second piece's encoder is one made as any encoder is, of the pass's checked
//! attachments, given what the first one's holds; each object it holds is then the second command
//! buffer's to keep.

use super::{Declarations, RenderCommandEncoder, Source};
use crate::command::{Building, CommandBuffer};
use crate::declared::DeclaredResources;
use crate::error::{Error, Refusal};
use crate::texture::TextureObject;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Arc;

/// What [`RenderCommandEncoder::continue_in`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PassCut {
    /// The pass so far ended in the command buffer that held it, which has no open encoder now;
    /// the encoder records on into the other.
    Cut,
    /// Nothing changed: the pass goes on whole, for the reason given.
    Whole(KeptWhole),
}

/// Why a render pass is not cut ([`RenderCommandEncoder::pass_kept_whole`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum KeptWhole {
    /// An attachment or a resolve texture is of `Memoryless` storage, whose contents last for one
    /// pass.
    Memoryless,
    /// A `Boolean` or `Counting` visibility result mode is set: its result counts draws of both
    /// sides. With `Disabled` set, the pass is cut.
    Visibility,
    /// A draw of the pass read one of its colour attachments through a texture, in the feedback
    /// layout or from a copy: behind a cut, such a read would see every earlier draw, with no
    /// memory barrier between. It holds until the encoder ends.
    AttachmentRead,
    /// An attachment is rendered through another image, which its two planes or its linear
    /// surface plane take at the pass's end and may not hold as it is.
    Planes,
    /// The command buffer has failed already
    /// ([`CommandBufferError::InvalidResource`](crate::CommandBufferError::InvalidResource)), and a
    /// second one would complete.
    Failing,
    /// The other command buffer is another queue's.
    OtherQueue,
}

impl RenderCommandEncoder {
    /// No Metal counterpart: ends the pass so far in the command buffer it was made in, with every
    /// attachment stored, and goes on with it in `next`, which loads them, so the GPU can start on
    /// the first piece while the second is encoded. The encoder is the same one after it: every
    /// binding, inline bytes, the pipeline state, the dynamic state, the tessellation factors, the
    /// `use_resource` and `use_heap` declarations and the visibility result offsets taken stay as
    /// they were, and the caller sets nothing again. The runtime submits nothing itself, and cuts
    /// no pass of its own accord.
    ///
    /// After [`PassCut::Cut`] the first command buffer has no open encoder: the caller commits it,
    /// and it may commit it at once. `next` has this one open until
    /// [`end_encoding`](Self::end_encoding), and is committed after the first. A pass is cut as
    /// often as the caller likes. `next` keeps all the encoder holds until it retires, whenever the
    /// first command buffer completes, the inline bytes among them.
    ///
    /// The attachments' load actions are the first piece's alone. Each piece resolves as it ends,
    /// as Vulkan fixes a resolve where its rendering begins, and the last one's resolve holds the
    /// whole pass. A store action of `DontCare` stores at a cut, for the next piece to load.
    ///
    /// Command buffers committed between the two run between them, and see the attachments and
    /// what the draws wrote as the first piece left them: those whose commands use neither may go
    /// there, and none that waits on a fence the pass updates. The fences the first command buffer
    /// waits on and updates are waited on and updated by `next` too, so a command buffer committed
    /// after both that waits on one waits for the whole pass. The pieces are two command buffers
    /// in all else: each has its own status, error, times and handlers.
    ///
    /// A cut stores and loads every attachment, which costs most on a tile-based GPU, and the next
    /// draw records its state again. The call itself takes about 6,600 user-space instructions on
    /// lavapipe, with a pipeline state, three buffers, a texture, a sampler state and 64 inline
    /// bytes bound.
    ///
    /// Err: [`Refusal::Committed`] and [`Refusal::EncoderOpen`] for `next`'s; [`Refusal::OtherDevice`]
    /// where it is another device's; [`Error::Vulkan`] where `next` cannot record. The encoder and
    /// its command buffer are then as they were, and `next` has no open encoder, as after
    /// [`PassCut::Whole`].
    pub fn continue_in(&mut self, next: &CommandBuffer) -> Result<PassCut, Error> {
        if let Some(reason) = self.pass_kept_whole() {
            return Ok(PassCut::Whole(reason));
        }
        if !next.is_of(self.command_buffer.queue()) {
            return match Arc::ptr_eq(next.device()?.core(), &self.core) {
                true => Ok(PassCut::Whole(KeptWhole::OtherQueue)),
                false => Err(Error::Refused(Refusal::OtherDevice)),
            };
        }
        let mut piece = next.encoder(Source::Continued(self))?;
        if let Err(error) = piece.carry(self) {
            // It recorded nothing: with nothing to resolve it ends with no rendering.
            piece.pass.resolving = false;
            return Err(error);
        }
        // The first piece ends as it drops.
        *self = piece;
        Ok(PassCut::Cut)
    }

    /// No Metal counterpart: why [`continue_in`](Self::continue_in) would keep the pass whole now,
    /// `None` where it would cut it, given a command buffer it takes. It reads the encoder alone
    /// and records nothing.
    pub fn pass_kept_whole(&self) -> Option<KeptWhole> {
        let pass = &self.pass;
        let memoryless = (pass.targets()).any(|t| t.texture.memoryless())
            || (pass.resolving && pass.resolves().any(|r| r.texture.memoryless()));
        if memoryless {
            return Some(KeptWhole::Memoryless);
        }
        if self.building.as_ref().is_some_and(|b| b.invalid()) {
            return Some(KeptWhole::Failing);
        }
        if self.results.open() {
            return Some(KeptWhole::Visibility);
        }
        self.whole_in_place()
    }

    /// Why the pass does not go on in another rendering of its own command buffer, with commands no
    /// one has recorded yet between the two: `None` where it does. A `Memoryless` attachment keeps
    /// its contents there, as it does where a rendering is interrupted.
    pub(super) fn whole_in_place(&self) -> Option<KeptWhole> {
        let pass = &self.pass;
        if !self.moved.is_empty() || !self.shadowed.is_empty() {
            return Some(KeptWhole::AttachmentRead);
        }
        let planes = pass.colors.iter().flatten().any(|t| t.ycbcr.is_some())
            || pass.stand_ins().next().is_some();
        planes.then_some(KeptWhole::Planes)
    }

    /// Takes over what `from`, the pass's piece before, holds, for this one's command buffer to
    /// keep: the encoder is new, of the same pass.
    ///
    /// Err: [`Error::Vulkan`] where a heap's textures need a segment the command buffer cannot
    /// begin; as `Written::again`.
    pub(super) fn carry(&mut self, from: &mut RenderCommandEncoder) -> Result<(), Error> {
        let RenderCommandEncoder {
            building: before,
            tables,
            memoryless,
            samples_away,
            mixes,
            base,
            renders_into,
            set_failed,
            factors,
            factor_stride,
            factor_scale,
            patch_control_points,
            tests,
            viewports,
            past,
            past_open_gl,
            mapped,
            scissors,
            cull_mode,
            winding,
            stencil_reference,
            blend_color,
            alpha_test,
            line_width,
            raster,
            restart,
            depth_bias,
            declared,
            object_lengths,
            undefined,
            // Every other field is named, with no `..`: the runtime does not compile with a new one
            // until it is said here whether the next piece takes it. The encoder's making gives
            // these: its command buffer and pass, whose attachments it loads, the visibility
            // result buffer and the offsets taken in it.
            command_buffer: _,
            core: _,
            pass: _,
            command: _,
            discard: _,
            secondary: _,
            visibility: _,
            results: _,
            fresh_pass: _,
            begun: _,
            away_deferred: _,
            leaves: _,
            keeps_unordered: _,
            notes_writes: _,
            listed: _,
            // What the state set and what is bound ask of a draw: found by `set_base` below, and by
            // the next draw, whose facts are not held.
            pipeline: _,
            words: _,
            aliases: _,
            chroma: _,
            folded: _,
            unsized_memory: _,
            refused: _,
            fold: _,
            facts: _,
            // What the last draw recorded and pushed: the next one, in a command buffer that holds
            // none of it, records and pushes all.
            hidden: _,
            primitives: _,
            dirty: _,
            dirty_offsets: _,
            patch_indices: _,
            push: _,
            blocks: _,
            push_filled: _,
            #[cfg(all(test, debug_assertions, any(m2v_gpu, m2v_cpu_icd)))]
                patched: _,
            settled: _,
            shadow_slots: _,
            in_place: _,
            inputs: _,
            inputs_bound: _,
            // What the draws so far leave owed in their rendering: this piece's end orders them
            // before every command of the next, and moves home what they moved. A pass that holds
            // an image moved or read through a shadow, or a plane it stores, is not cut.
            wrote: _,
            drew: _,
            pass_drew: _,
            follows: _,
            read_before: _,
            early: _,
            began: _,
            took_back: _,
            owed: _,
            moved: _,
            away: _,
            shadowed: _,
            planes_read: _,
            planes_late: _,
            contents_ordered: _,
            pixel_owed: _,
            first: _,
            earlier: _,
            drawn_since: _,
            cleared: _,
            unordered: _,
            read_alone: _,
            sampled_alone: _,
            read_beyond: _,
            beyond_owed: _,
            drawn: _,
        } = from;
        let Some(before) = before.as_deref_mut() else {
            return Ok(());
        };
        for &heap in &declared.heaps {
            self.read_heap(heap)?;
        }
        if self.results.open() {
            // Its result is written at this piece's end too.
            self.results_owed()?;
        }
        let building = super::recording(&mut self.building);
        declared.all.commands_again(building)?;
        self.declared = carried(declared, building);
        self.declared.held = (self.pass.held()).any(|attachment| self.declared.reads(attachment));
        let mut bytes = false;
        for (table, held) in self.tables.iter_mut().zip(tables.iter()) {
            // SAFETY: the encoder of `building`'s command buffer holds the borrows.
            bytes |= unsafe { table.carry(held, building) };
        }
        building.carry(before, bytes);
        // What the tables hold, the piece may read, as if it were bound in it. Every pass before
        // the piece is ordered before it, so it reads nothing one of them wrote unordered.
        building.unordered().read_any();
        self.memoryless = *memoryless;
        self.undefined = *undefined;
        self.samples_away = *samples_away;
        self.mixes = *mixes;
        self.factors = (factors.as_ref()).map(|(buffer, offset)| {
            // SAFETY: as above.
            (unsafe { building.lend_buffer_object(buffer) }, *offset)
        });
        self.factor_stride = *factor_stride;
        self.factor_scale = *factor_scale;
        self.patch_control_points = *patch_control_points;
        self.past = *past;
        self.past_open_gl = *past_open_gl;
        self.mapped = *mapped;
        self.tests = *tests;
        self.viewports = viewports.clone();
        self.scissors = scissors.clone();
        self.cull_mode = *cull_mode;
        self.winding = *winding;
        self.stencil_reference = *stencil_reference;
        self.blend_color = *blend_color;
        self.alpha_test = *alpha_test;
        self.line_width = *line_width;
        self.raster = *raster;
        self.restart = *restart;
        self.depth_bias = *depth_bias;
        self.object_lengths = object_lengths.clone();
        if let Some(state) = base {
            self.renders_into = *renders_into;
            self.set_failed = *set_failed;
            // SAFETY: as above.
            let lent = unsafe { building.lend_render_pipeline(state) };
            (self.command_buffer).bound(state.inner.tag.load(Relaxed), true);
            self.set_base(lent);
        }
        Ok(())
    }
}

/// The declarations `from` of an encoder of another command buffer, made again for one of
/// `building`. Whether one covers an attachment out of its home layout is this one's to say.
fn carried(from: &Declarations, building: &mut Building) -> Declarations {
    let mut each = Vec::with_capacity(from.all.each.len());
    for (id, access, texture, buffer, place) in &from.all.each {
        let texture = texture.as_ref().map(|texture| {
            if access.writes() {
                building.wrote_texture(&**texture);
            }
            // SAFETY: the declarations of `building`'s encoder hold the borrow.
            unsafe { building.lend_texture_object(texture) }
        });
        let buffer = buffer.as_ref().map(|buffer| {
            if access.writes() {
                building.wrote_buffer(&**buffer);
            }
            // SAFETY: as above.
            unsafe { building.lend_buffer_object(buffer) }
        });
        each.push((*id, *access, texture, buffer, place.clone()));
    }
    Declarations {
        all: DeclaredResources::again(each, &from.all),
        heaps: from.heaps.clone(),
        held: false,
    }
}
