//! The stage bound: every module weighed, and a kernel kept under the compiled bound where a lighter
//! plan of it is.
//!
//! A driver's compiler takes memory that grows faster than the stage, in the process that creates
//! the pipeline, so one heavy creation may take the host's memory. No Vulkan query states how large
//! a stage a device's compiler takes, so the bound is one for every device.
//!
//! Every module's entry is weighed after the repeated regions are rolled
//! (`spirv::roll::bound_weight`: the entry's instructions with each call counted as its callee's
//! body, as the driver inlines every call, and each subgroup instruction counted as
//! `spirv::roll::SUBGROUP_WEIGHT` instructions), and the weight is the module's
//! ([`ModuleStats::entry_weight`]). A kernel past the bound that took the `Emulated` simdgroup tier
//! only in place of the `Direct` tier's pin to the device's widest mode (`lower::simd::widest_pin`)
//! is planned again keeping the pin (`lower::simd::WidestPin::Kept`), and both modules are held:
//! the re-plan takes the pinned module where it weighs less than the emulated one by the stage
//! weight; otherwise the emulated one goes on. The other plan and module are dropped and what they
//! hold of the ledger released. Only the selection is made again: the entry is decoded,
//! specialized, ordered and analyzed once, so the kernel is charged what any compile of it is
//! charged, whichever path reached it (`super::Analyzed`). Every other module past the bound, and
//! the one a re-plan takes where it still is among them, is made as it weighs: whoever creates its
//! pipeline reads the weight against [`COMPILED_STAGE_WEIGHT`] (`metal2vulkan-runtime` compiles
//! such a kernel only in a helper process the consumer caps).
//!
//! A module past the bound whose samples filter a `BGR10_XR_sRGB` texture's decoded texels
//! (`lower::sampler::xr_srgb`) is emitted again with the device's filter at each, so that filter
//! takes no function past the bound.
//!
//! A fragment function whose `[[stencil]]` output its first plan draws by bits, on a device without
//! stencil export, is planned again with the output at a color location where its module writes
//! memory, which each repeated draw would write again (`lower::stage_io::StencilForm`).
//!
//! **The compiled bound.** [`COMPILED_STAGE_WEIGHT`] is 39,014: the heaviest kernel measured to
//! compile in the process that creates its pipeline within 512 MiB of that process's resident
//! growth on every driver measured. Made cold (no pipeline cache, the driver's shader cache off)
//! and alone in a process of its own, a real program's kernel of that weight grew the process by
//! 350 MiB in 6.8 s on ANV (Mesa 26.2.6, the Iris Xe of RPL-P), 148 MiB in 1.8 s on NVIDIA's driver
//! (620.70.06, an RTX 3090) and 80 MiB in 0.55 s on RADV (Mesa 26.2.6, a Radeon 780M). Above it, on
//! the same Iris Xe, an older build's compute modules of entry weights 73,814, 75,886 and 99,109,
//! created cold through `vkCreateComputePipelines`, took 45 s, 47 s and 132 s and peak resident
//! sets of 1.76, 2.24 and 3.65 GiB, and the consumer's helper compiled kernels of entry weights
//! 121,523 and 128,372 within peak resident sets of 2,620 and 2,763 MiB and those of 186,065 to
//! 424,132 passed its 3 GiB cap. No margin is taken below it: it rises when a heavier kernel is
//! measured to compile within 512 MiB. It is the kernels' bound: `metal2vulkan-runtime` refuses a
//! render stage only past a bound of its own, as no helper compiles a render stage (its README,
//! "Kernels past the stage bound"). The helper's kernels of 121,523 to 424,132 hold no subgroup
//! instruction as the RTX 3090's and the Iris Xe's profiles lower them, so each weighs the same
//! with or without `spirv::roll::SUBGROUP_WEIGHT`.
//!
//! [`ModuleStats::entry_weight`]: crate::pipeline::ModuleStats::entry_weight

use super::{Analyzed, Planned};
use crate::budget::Meter;
use crate::device::DeviceProfile;
use crate::error::Error;
use crate::library::KernelFacts;
use crate::lower::emit::Emitted;
use crate::lower::select::{Forms, Plan};
use crate::lower::simd::WidestPin;
use crate::lower::stage_io::StencilForm;
use crate::pipeline::sym::Stage;
use std::collections::BTreeMap;

/// The heaviest entry weight ([`ModuleStats::entry_weight`]) of a kernel measured to compile within
/// 512 MiB of its creating process's resident growth on every driver measured (the module docs'
/// compiled bound). A kernel that weighs more is one whose creation may take the host's memory.
///
/// [`ModuleStats::entry_weight`]: crate::pipeline::ModuleStats::entry_weight
pub const COMPILED_STAGE_WEIGHT: u64 = 39_014;

/// The weight past which a kernel is planned again keeping its pin: the compiled one in
/// production ([`StageBounds::MEASURED`]), another in a test, so it reaches the bound with a small
/// module.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StageBounds {
    /// Every stage's bound.
    pub(crate) compiled: u64,
}

impl StageBounds {
    /// The compiled bound (the module docs).
    pub(crate) const MEASURED: StageBounds = StageBounds {
        compiled: COMPILED_STAGE_WEIGHT,
    };
}

/// The function `analyzed` reads, planned and emitted with its repeated regions rolled, with its bound weight and,
/// for a fragment function, the texture slots it reads only at the fragment's own pixel
/// (`spirv::requirements::own_pixel_textures`; `None` for any other stage): where only the widest
/// mode's pin's emulation passed `bounds`, planned again keeping the pin and the lighter of the two
/// modules taken (the module docs); and where the fragment function's render pass takes input
/// attachments (`LoweringInputs::input_attachments`) and its module reads such slots of a class an
/// input has, emitted again reading them in place ([`in_place`]); and where its stencil output,
/// drawn by bits, comes with writes of memory, planned again with the output at a color location.
pub(super) fn emit(
    analyzed: Analyzed,
    p: &DeviceProfile,
    bounds: StageBounds,
    m: &mut Meter,
) -> Result<(Planned, Emitted, u64, Option<Vec<u32>>), Error> {
    let before = m.ledger();
    let first = Forms::from(WidestPin::Weighed);
    let mut weighed = made(&analyzed, p, (first, bounds), m)?;
    let (stage_io, by_bits) = (&weighed.plan.families.stage_io, &weighed.emitted);
    if stage_io.stencil_bits.is_some()
        && crate::spirv::requirements::writes_memory(&by_bits.module, &by_bits.fence_words)?
    {
        // The plan and its module go, and with them what they hold of the ledger.
        let held = weighed.held;
        drop(weighed);
        m.release(usize::try_from(held).unwrap_or(usize::MAX));
        let once = Forms {
            stencil: StencilForm::AtColor,
            ..first
        };
        weighed = made(&analyzed, p, (once, bounds), m)?;
    }
    if weighed.plan.stage == Stage::Fragment {
        let own = crate::spirv::requirements::own_pixel_textures(
            &weighed.emitted.module,
            &weighed.plan.push.fields,
            m,
        )?;
        let reads = in_place(&analyzed.inputs, &weighed.plan, &own);
        if reads.is_empty() {
            let (planned, emitted, weight) = weighed.planned(analyzed);
            return Ok((planned, emitted, weight, Some(own)));
        }
        // The module emitted without the in-place reads goes, and what it holds of the ledger; its
        // plan is emitted again with them.
        let Made {
            mut plan, kernel, ..
        } = weighed;
        drop(weighed.emitted);
        m.release(usize::try_from(weighed.module).unwrap_or(usize::MAX));
        // The own-pixel slots read in place, and the inputs of their colors.
        for (index, colors) in reads {
            for &color in &colors {
                if let Some(&class) = analyzed.inputs.input_attachments.get(&color) {
                    plan.families.fragment.inputs.insert(color, class);
                }
            }
            plan.families.texture.in_place.insert(index, colors);
        }
        let read = module_of(&analyzed, p, (plan, kernel), (bounds, before), m)?;
        let (planned, emitted, weight) = read.planned(analyzed);
        return Ok((planned, emitted, weight, Some(own)));
    }
    if weighed.weight <= bounds.compiled || !weighed.plan.families.simd.widest_pin {
        let (planned, emitted, weight) = weighed.planned(analyzed);
        return Ok((planned, emitted, weight, None));
    }
    // Past the bound only as the pin's emulation: the plan keeping the pin, both held.
    let emulated = weighed;
    let pinned = made(&analyzed, p, (WidestPin::Kept.into(), bounds), m)?;
    let (on, off) = if pinned.weight < emulated.weight {
        (pinned, emulated)
    } else {
        (emulated, pinned)
    };
    // The other plan and module go, and with them what they hold of the ledger.
    let held = off.held;
    drop(off);
    m.release(usize::try_from(held).unwrap_or(usize::MAX));
    let (planned, emitted, weight) = on.planned(analyzed);
    Ok((planned, emitted, weight, None))
}

/// The texture slots of `own` (those the fragment function `plan` planned reads only at the
/// fragment's own pixel) it reads in place under `inputs`' input attachments
/// (`TexturePlan::in_place`), each with the colors of its numeric class among them: none in a
/// multisampled pipeline, whose attachments no single-sampled slot's texture is, and none under
/// tile images (`LoweringInputs::tile_image_attachments`), which only `[[color(n)]]` reads take.
fn in_place(
    inputs: &crate::pipeline::LoweringInputs,
    plan: &Plan,
    own: &[u32],
) -> BTreeMap<u32, Vec<u32>> {
    use crate::lower::texture::TexelClass;
    use crate::pipeline::sym::SampledType;
    if inputs.input_attachments.is_empty() || inputs.multisampled || inputs.tile_image_attachments {
        return BTreeMap::new();
    }
    (own.iter())
        .filter_map(|&index| {
            let decl = plan.families.texture.slots.get(&index)?.decl?;
            let class = match decl.texel {
                TexelClass::Float => SampledType::Float,
                TexelClass::Sint => SampledType::Sint,
                TexelClass::Uint => SampledType::Uint,
                _ => return None,
            };
            let colors: Vec<u32> = (inputs.input_attachments.iter())
                // A slot cannot read either plane as an ordinary colour. Only a
                // framebuffer fetch decodes the colour and joins it with its alpha. Nor does one
                // read the raw words of a padded format's.
                .filter(|&(&color, &c)| {
                    c == class
                        && inputs.held(color).raw().is_none()
                        && !inputs.held_colors.iter().any(|(&i, held)| {
                            let plane = held.unorm().and_then(|e| e.plane);
                            plane.is_some_and(|plane| color == i || color == plane)
                        })
                })
                .map(|(&color, _)| color)
                .collect();
            (!colors.is_empty()).then_some((index, colors))
        })
        .collect()
}

/// One plan of an analyzed kernel, its module, the module's bound weight, and what they hold of
/// the ledger.
struct Made {
    plan: Plan,
    kernel: KernelFacts,
    emitted: Emitted,
    weight: u64,
    /// What the plan and the module hold.
    held: u64,
    /// What the module holds of it.
    module: u64,
    /// The module is emitted without the plan's filter of decoded texels, which the bound took.
    unfiltered: bool,
}

impl Made {
    fn planned(mut self, analyzed: Analyzed) -> (Planned, Emitted, u64) {
        if self.unfiltered {
            crate::lower::sampler::xr_srgb::without(&mut self.plan);
        }
        (
            analyzed.planned(self.plan, self.kernel),
            self.emitted,
            self.weight,
        )
    }
}

/// `analyzed` planned in `forms`, and its module
/// ([`module_of`]).
fn made(
    analyzed: &Analyzed,
    p: &DeviceProfile,
    (forms, bounds): (Forms, StageBounds),
    m: &mut Meter,
) -> Result<Made, Error> {
    let before = m.ledger();
    let planned = analyzed.select(p, forms, m)?;
    module_of(analyzed, p, planned, (bounds, before), m)
}

/// `plan` of `analyzed`, made since the ledger held `before`, emitted with its repeated regions
/// rolled, and weighed; past `bounds` with a filter of decoded texels (`lower::sampler::xr_srgb`),
/// emitted without it.
fn module_of(
    analyzed: &Analyzed,
    p: &DeviceProfile,
    (mut plan, kernel): (Plan, KernelFacts),
    (bounds, before): (StageBounds, u64),
    m: &mut Meter,
) -> Result<Made, Error> {
    let planned = m.ledger();
    let (mut emitted, mut weight) = weighed_module(analyzed, p, &plan, m)?;
    let unfiltered = weight > bounds.compiled && plan.families.sampler.decoded_filter.is_some();
    if unfiltered {
        // The module goes, and with it what it holds of the ledger.
        drop(emitted);
        let held = m.ledger().saturating_sub(planned);
        m.release(usize::try_from(held).unwrap_or(usize::MAX));
        let filter = plan.families.sampler.decoded_filter.take();
        (emitted, weight) = weighed_module(analyzed, p, &plan, m)?;
        plan.families.sampler.decoded_filter = filter;
    }
    Ok(Made {
        plan,
        kernel,
        emitted,
        weight,
        held: m.ledger().saturating_sub(before),
        module: m.ledger().saturating_sub(planned),
        unfiltered,
    })
}

/// `plan`'s module of the analyzed entry for `p`, with its repeated regions rolled, and its weight.
fn weighed_module(
    analyzed: &Analyzed,
    p: &DeviceProfile,
    plan: &Plan,
    m: &mut Meter,
) -> Result<(Emitted, u64), Error> {
    let mut emitted = m.weighted(crate::pipeline::compile::weights::EMIT, |m| {
        crate::lower::emit::emit_module(analyzed.spec(), plan, m)
    })?;
    // Every driver compiles each repeated region of the entry again; above the measured size,
    // repeated regions are written once, as a loop.
    m.weighted(crate::pipeline::compile::weights::ROLL, |m| {
        crate::spirv::roll::roll_entry(&mut emitted.module, m)
    })?;
    // A load of a uniform view that every trip of its loop reads alike leaves the loop.
    m.weighted(crate::pipeline::compile::weights::HOIST, |m| {
        crate::spirv::hoist::hoist_uniform_loads(&mut emitted.module, m)
    })?;
    // Every access of one storage image reads one load of its handle.
    m.weighted(crate::pipeline::compile::weights::HOIST, |m| {
        crate::spirv::share::share_image_loads(&mut emitted.module, m)
    })?;
    // Each load of the parameter block goes down to its first use, so the driver holds no
    // address or limit from the function's top on.
    m.weighted(crate::pipeline::compile::weights::HOIST, |m| {
        crate::spirv::sink::sink_block_loads(&mut emitted.module, &emitted.block_lines, m)
    })?;
    // A structurizer variable whose value no later trip of a loop reads is ended at each
    // trip's top, so the driver carries none of it around the loop.
    crate::spirv::carry::end_dead_carries(&mut emitted.module, m)?;
    // A variable some path reads before it stored it starts at 0.
    crate::spirv::unset::start_at_zero(&mut emitted.module, m)?;
    // A shared word loaded again behind the invocation's own atomic has a barrier before it.
    crate::spirv::reread::fence_rereads(&mut emitted.module, m)?;
    // A product whose upper bound the driver's compiler takes too low is computed without one.
    if p.integer_bounds_misread() {
        crate::spirv::bounds::hide_misread(&mut emitted.module, m)?;
    }
    // A `bool` a loop carries is a number where the driver's compiler reads the `bool` wrong.
    if p.loop_bools_misread() {
        crate::spirv::carried_bools::keep_as_numbers(&mut emitted.module, m)?;
    }
    let weight = crate::spirv::roll::bound_weight(&emitted.module, m)?;
    Ok((emitted, weight))
}
