//! What Metal's linking keeps of a pipeline's fragment function, and whether a vertex function
//! returns a value.
//!
//! Metal drops what reaches nothing the pipeline keeps (`live.rs`, the measured rule): the
//! fragment function's side effects, its depth, stencil and sample mask outputs, and the colors its
//! attachments write are kept ([`fragment_output`]), whether or not the pipeline rasterizes. A
//! color output to an attachment the pipeline lacks or under a write mask of no channel is
//! dropped, as Metal drops it (on an M4 under macOS 27.0.1). A stage input only dropped work reads
//! is dropped with it ([`dropped_fragment_inputs`]), so a vertex function need not write it. Where
//! Metal's answer is unmeasured, the analysis keeps.

use std::collections::BTreeSet;

use super::live::{forward_reach, kept_parameters, Reach, Returned};
use crate::air;
use crate::air::abi::{AbiInt, OutputRole, ParamRole, UserKey};
use crate::air::ir::Type;
use crate::budget::Meter;
use crate::error::{Error, Feature, Unsupported};
use crate::metal::PixelFormat;
use crate::pipeline::compile;
use crate::pipeline::{
    ColorAttachmentDescriptor, RenderPipelineDescriptor, StageEntries, StageSource,
};

/// Whether a fragment function's output of role `role` is kept in a pipeline of color
/// attachments `attachments`, as measured on Metal (an M4 under macOS 27.0.1, the `R8Unorm` row on
/// an M3 Max under macOS 26.6.2). A color output to an attachment the pipeline lacks (none, or of
/// no format) is dropped, as is one under a write mask of no channel the attachment's format
/// holds, or a dual-source second color without blending; one whose attachment writes every
/// channel of four is kept, a second color too where blending reads a second source. A depth,
/// stencil or sample mask output is kept, the stencil one without a stencil attachment too, and
/// any other output.
///
/// Kept too where Metal's answer is unmeasured: a color its attachment writes only in part, under
/// a write mask of some of the format's channels but not all, or `ColorWriteMask::UNSPECIALIZED`,
/// or into a format of fewer than four channels, and a second color under blending that reads no
/// second source. Metal keeps a color channel by channel (a texel that reaches only a channel the
/// mask leaves out is dropped); this does not.
fn fragment_output(
    role: &OutputRole,
    attachments: &[Option<ColorAttachmentDescriptor>; 8],
) -> bool {
    use crate::metal::{BlendFactor as F, ColorWriteMask as M};
    let OutputRole::RenderTarget {
        attachment, index, ..
    } = role
    else {
        return true;
    };
    let AbiInt::Const(n) = attachment else {
        return true;
    };
    let Some(a) = attachments
        .get(*n as usize)
        .and_then(Option::as_ref)
        .filter(|a| a.pixel_format != PixelFormat::Invalid)
    else {
        return false;
    };
    if *index != 0 {
        let factors = [
            a.source_rgb_blend_factor,
            a.destination_rgb_blend_factor,
            a.source_alpha_blend_factor,
            a.destination_alpha_blend_factor,
        ];
        let second = factors.iter().any(|f| {
            matches!(
                f,
                F::Source1Color
                    | F::OneMinusSource1Color
                    | F::Source1Alpha
                    | F::OneMinusSource1Alpha
            )
        });
        if !a.blending_enabled {
            return false;
        }
        if !second {
            return true;
        }
    }
    let mask = a.write_mask;
    if mask.contains(M::UNSPECIALIZED) {
        return true;
    }
    // The mask writes only the channels the format holds: one holding none of them writes
    // nothing, as a mask of none (an `R8Unorm` attachment under a mask of alpha alone, made on
    // an M3 Max under macOS 26.6.2).
    let held = crate::metal::format::channels(a.pixel_format);
    let written = match held {
        Some(held) => [M::RED, M::GREEN, M::BLUE, M::ALPHA]
            .into_iter()
            .zip(held)
            .filter(|&(_, h)| h)
            .fold(M::NONE, |m, (c, _)| m.union(c))
            .intersection(mask),
        None => mask.intersection(M::ALL),
    };
    !written.is_empty()
}

/// What fragment function `entry`'s `ret` demands in a pipeline of color attachments
/// `attachments`: its outputs [`fragment_output`] keeps.
pub(super) fn fragment_returned(
    entry: &air::Entry,
    attachments: &[Option<ColorAttachmentDescriptor>; 8],
) -> Returned {
    let kept: BTreeSet<u32> = entry
        .ep
        .outputs
        .iter()
        .filter(|o| fragment_output(&o.role, attachments))
        .map(|o| o.field)
        .collect();
    let returns_struct = entry
        .module
        .func(entry.func)
        .and_then(|f| match entry.module.types().get(f.ty) {
            Some(Type::Function { ret, .. }) => entry.module.types().get(*ret),
            _ => None,
        })
        .is_some_and(|ret| matches!(ret, Type::Struct { .. }));
    match (kept.is_empty(), returns_struct) {
        (true, _) => Returned::Nothing,
        (false, true) => Returned::Fields(kept),
        (false, false) => Returned::All,
    }
}

/// The user keys of fragment function `entry`'s stage inputs its pipeline's linking drops, in a
/// pipeline of color attachments `attachments`, which a compile may read as zero: those no kept
/// instruction reads. Each is checked forward ([`forward_reach`], the same roots): a value of
/// theirs that reaches a kept output, effect, branch, loop or stack write is an internal error,
/// the two analyses disagreeing, rather than a zero fed into kept work.
pub(crate) fn dropped_fragment_inputs(
    entry: &air::Entry,
    attachments: &[Option<ColorAttachmentDescriptor>; 8],
    m: &mut Meter,
) -> Result<BTreeSet<UserKey>, Error> {
    let returned = fragment_returned(entry, attachments);
    let kept = kept_parameters(entry, &returned, m)?;
    let mut params = BTreeSet::new();
    let mut dropped = BTreeSet::new();
    for p in &entry.ep.params {
        let ParamRole::FragmentInput(varying) = &p.role else {
            continue;
        };
        if !kept.get(p.param as usize).copied().unwrap_or(true) {
            params.insert(p.param);
            dropped.insert(varying.key.clone());
        }
    }
    // One pass checks them all: any reaching what is kept is the disagreement.
    if !params.is_empty() && forward_reach(entry, &params, &returned, m)? == Reach::Kept {
        return Err(crate::error::invariant(
            "linked use: a stage input the linking drops reaches what it keeps".to_string(),
        ));
    }
    Ok(dropped)
}

impl RenderPipelineDescriptor {
    /// Whether the vertex function returns a value (its return type is not `void`), which
    /// `newRenderPipelineStateWithDescriptor:` refuses with rasterization disabled, with or
    /// without `supportIndirectCommandBuffers` (on an M4 under macOS 27.0.1). It decodes the vertex
    /// function's AIR under `budget`, unless `entries` holds the answer an earlier ask read: the
    /// vertex stage's descriptor alone decides it, so a consumer that gives one object to every
    /// creation decodes for this once however many states it makes of the function
    /// ([`StageEntries`]).
    ///
    /// Refused where the vertex function is one the compile layer already compiled
    /// (`StageSource::Compiled`, which kept no AIR: `Unsupported` with `Feature::Reflection`), and
    /// as its decode refuses.
    pub fn vertex_returns_value(
        &self,
        budget: &crate::Budget,
        entries: &StageEntries,
    ) -> Result<bool, Error> {
        let StageSource::Function(vertex) = &self.vertex else {
            return Err(Unsupported::not_implemented(Feature::Reflection).into());
        };
        compile::stage_returns_value(vertex, entries, &mut Meter::new(budget))
    }
}
