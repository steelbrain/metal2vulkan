//! A bicubic sample of a texture whose format the runtime has no bicubic treatment for.
//!
//! The translator emulates Metal's bicubic filter by fetches and reads the bound format's treatment
//! from the texture slot's pushed word, which the runtime writes from the bound texture
//! (`metal2vulkan::metal::format::bicubic_texels_word`). A format with no such word (one of no
//! measured family, as the integer formats are) is refused at the dispatch or draw that binds it:
//! `metal2vulkan_runtime::Gap::BicubicTexels`, naming the slot and the format. So a case that binds
//! such a texture at a slot its function samples through a bicubic sampler is the runtime's limit
//! ([`ToolingRequirement::BicubicTexels`]), and the Metal oracle runs it.
//!
//! The rule reads the structure and the case's literals. A sample counts when the product decodes
//! its `air.*` name as a sample (with gradients or not, never a comparison) of a 1D or 2D colour
//! texture, its sampler operand is a constexpr sampler (`!air.sampler_states`) whose minification
//! or magnification filter is bicubic, as the translator decides it, and its texture operand is
//! the entry's texture argument: in the entry's body, or in a function the entry reaches by direct
//! calls that pass both operands down as arguments. The slot is the argument's `[[texture(n)]]`,
//! and the format the case binds there is the one the engine's candidate makes
//! (`TextureFormat::metal`), with no swizzle, which does not decide whether a
//! format has a word. A runtime sampler is never bicubic (a `Cubic` descriptor filters as
//! nearest), and a texture an argument buffer holds is never sampled so (the translator refuses
//! it): neither is claimed. A texture reached any other way (an element of a texture array, a
//! pointer loaded from memory) is no claim either: the case meets the runtime's refusal, as a
//! failure, until a case of it shows the rule its slot follows.

use super::min_lod_clamp::{direct_call, function_bodies, operand_list};
use crate::air::reflect::{constexpr_sampler_states, ResourceKind, SamplerFilter, ShaderInterface};
use crate::air::text::value_name;
use crate::case::{AuthoredCase, TextureFormat};
use crate::requirement::ToolingRequirement;
use metal2vulkan::metal::format::bicubic_texels_word;
use metal2vulkan::metal::TextureSwizzleChannels;
use metal2vulkan_air::intrinsics::{AirIntrinsic, ImageDim, TexOp, TexRole};
use std::collections::{BTreeMap, BTreeSet};

/// [`ToolingRequirement::BicubicTexels`] when `case` binds, at a texture slot the entry of
/// `reflection` samples through a bicubic constexpr sampler ([`bicubic_slots`]), a texture of a
/// format with no bicubic word.
pub fn bicubic_texels_requirement(
    case: &AuthoredCase,
    source_ll: &str,
    reflection: &ShaderInterface,
) -> Option<ToolingRequirement> {
    let refused = |slot| {
        bound_format(case, slot).is_some_and(|format| {
            let pf = format.metal();
            bicubic_texels_word(pf, TextureSwizzleChannels::DEFAULT).is_none()
        })
    };
    bicubic_slots(source_ll, reflection)
        .into_iter()
        .any(refused)
        .then_some(ToolingRequirement::BicubicTexels)
}

/// The format of the texture `case` binds at texture slot `slot`, as the engine's candidate binds
/// them (`candidate::engine::resources::bound_textures`): a texture array's element there, which
/// only an array that overrides its base slot shares with a texture, else the texture.
fn bound_format(case: &AuthoredCase, slot: u32) -> Option<TextureFormat> {
    let element = case.texture_arrays.iter().find(|array| {
        slot.checked_sub(array.binding)
            .is_some_and(|element| (element as usize) < array.elements.len())
    });
    element.map(|array| array.format).or_else(|| {
        (case.textures.iter())
            .find(|texture| texture.binding == slot)
            .map(|texture| texture.format)
    })
}

/// The texture slots the entry of `reflection` samples through a bicubic constexpr sampler: the
/// `[[texture(n)]]` of each texture argument [`bicubic_arguments`] finds.
pub fn bicubic_slots(source_ll: &str, reflection: &ShaderInterface) -> BTreeSet<u32> {
    let Some(entry) = reflection.entry_point.as_deref() else {
        return BTreeSet::new();
    };
    let arguments = bicubic_arguments(source_ll, entry);
    (reflection.bindings.iter())
        .filter(|binding| binding.kind == ResourceKind::Texture)
        .filter(|binding| {
            binding
                .param_index
                .is_some_and(|param| arguments.contains(&param))
        })
        .map(|binding| binding.metal_index)
        .collect()
}

/// Where a value comes from: the entry's argument at a position, or a global.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Origin<'a> {
    Argument(u32),
    Global(&'a str),
}

/// The positions of the arguments of the function `entry` of `source_ll` that a sample in its
/// body, or in a function it reaches by direct calls, takes as its texture operand through a
/// constexpr sampler whose minification or magnification filter is bicubic (module docs). An
/// operand is followed from the entry's arguments and the module's globals through the arguments
/// of direct calls, and no further.
pub fn bicubic_arguments(source_ll: &str, entry: &str) -> BTreeSet<u32> {
    if !source_ll.contains("@air.sample_") {
        return BTreeSet::new();
    }
    let Ok(samplers) = constexpr_sampler_states(source_ll) else {
        return BTreeSet::new();
    };
    let bicubic = (samplers.iter())
        .filter(|(_, state)| {
            state.min_filter == SamplerFilter::Bicubic || state.mag_filter == SamplerFilter::Bicubic
        })
        .map(|(name, _)| name.as_str())
        .collect::<BTreeSet<_>>();
    if bicubic.is_empty() {
        return BTreeSet::new();
    }
    let bodies = function_bodies(source_ll);
    let params = function_params(source_ll);
    let Some((&entry, entry_params)) = params.get_key_value(entry) else {
        return BTreeSet::new();
    };
    let mut origins = Origins::new();
    for (position, &name) in (0u32..).zip(entry_params) {
        origins.insert((entry, name), BTreeSet::from([Origin::Argument(position)]));
    }
    // A function is revisited when one of its parameters gains an origin; origins only grow, so
    // the list drains.
    let mut pending = vec![entry];
    let mut reached = BTreeSet::from([entry]);
    while let Some(function) = pending.pop() {
        let calls = bodies.get(function).into_iter().flatten();
        for (callee, operands) in calls.filter_map(|text| direct_call(text)) {
            let (Some(callee_params), true) = (params.get(callee), bodies.contains_key(callee))
            else {
                continue;
            };
            let mut grew = reached.insert(callee);
            for (&operand, &param) in operands.iter().zip(callee_params) {
                let add = origin_of(&origins, function, operand);
                let known = origins.entry((callee, param)).or_default();
                let before = known.len();
                known.extend(add);
                grew |= known.len() != before;
            }
            if grew {
                pending.push(callee);
            }
        }
    }
    let mut arguments = BTreeSet::new();
    for &function in &reached {
        let calls = bodies.get(function).into_iter().flatten();
        for (callee, operands) in calls.filter_map(|text| direct_call(text)) {
            let Some((texture, sampler)) = bicubic_operands(callee, &operands) else {
                continue;
            };
            let sampled = origin_of(&origins, function, sampler)
                .iter()
                .any(|origin| matches!(origin, Origin::Global(name) if bicubic.contains(name)));
            if sampled {
                arguments.extend(origin_of(&origins, function, texture).iter().filter_map(
                    |origin| match origin {
                        Origin::Argument(position) => Some(*position),
                        Origin::Global(_) => None,
                    },
                ));
            }
        }
    }
    arguments
}

/// The origins each named value of each function has, by function and value name.
type Origins<'a> = BTreeMap<(&'a str, &'a str), BTreeSet<Origin<'a>>>;

/// The origins of the typed operand `operand` of a call in `function`: a global's own name, or
/// what `origins` holds for a local value (nothing for a constant or an untracked value).
fn origin_of<'a>(
    origins: &Origins<'a>,
    function: &'a str,
    operand: &'a str,
) -> BTreeSet<Origin<'a>> {
    let value = operand.split_whitespace().last().unwrap_or_default();
    if value.starts_with('@') {
        return BTreeSet::from([Origin::Global(value)]);
    }
    origins.get(&(function, value)).cloned().unwrap_or_default()
}

/// The texture and sampler operands of a call of `callee` with `operands` when the product decodes
/// it as a sample, with gradients or not and never a comparison, of a 1D or 2D colour texture, and
/// its operands fill the layout's positions; `None` for any other call.
fn bicubic_operands<'a>(callee: &str, operands: &[&'a str]) -> Option<(&'a str, &'a str)> {
    let Some(AirIntrinsic::Texture(texture)) = AirIntrinsic::parse(callee) else {
        return None;
    };
    let sample = matches!(
        texture.op,
        TexOp::Sample { compare: false, .. } | TexOp::SampleGrad { compare: false, .. }
    );
    let image = texture.image;
    let shape = matches!(image.dim, ImageDim::D1 | ImageDim::D2) && !image.depth && !image.ms;
    let layout = texture.layout();
    if !sample || !shape || operands.len() != layout.positions().count() {
        return None;
    }
    let texture_operand = *operands.get(layout.index(TexRole::Texture)?)?;
    let sampler_operand = *operands.get(layout.index(TexRole::Sampler)?)?;
    Some((texture_operand, sampler_operand))
}

/// The parameter names of each function `source_ll` defines, in order, by name.
fn function_params(source_ll: &str) -> BTreeMap<&str, Vec<&str>> {
    (source_ll.lines())
        .filter_map(|line| line.strip_prefix("define "))
        .filter_map(|define| {
            let (name, after) = value_name(&define[define.find('@')? + 1..])?;
            let params = operand_list(after.strip_prefix('(')?)?;
            let names = (params.iter())
                .filter_map(|param| param.split_whitespace().last())
                .collect();
            Some((name, names))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::case::{Stage, TextureArrayElement, TextureArrayResource, TextureType};

    /// The owned public fixture whose two committed cases this rule classifies: sixteen sampled
    /// textures (2D at slots 0 to 11, 1D at 12 to 15), each sampled through one bicubic constexpr
    /// sampler at pixel coordinates.
    const BCX_RULES: &str = include_str!("../../fixtures/public/engine/bcx_rules.ll");

    fn reflection(ll: &str) -> ShaderInterface {
        crate::air::reflect::inspect(ll, Stage::Kernel, "bcx_rules", &[]).unwrap()
    }

    /// A kernel case of `bcx_rules` that binds `format` at every slot, 2D or 1D as the slot's
    /// argument is.
    fn case(format: TextureFormat) -> AuthoredCase {
        let mut case = super::super::tests::case();
        case.entry = "bcx_rules".into();
        case.textures = (0..16)
            .map(|binding| crate::case::TextureResource {
                binding,
                role: crate::case::ResourceRole::Input,
                texture_type: if binding < 12 {
                    TextureType::D2
                } else {
                    TextureType::D1
                },
                format,
                dimensions: [4, if binding < 12 { 4 } else { 1 }, 1],
                sample_count: 1,
                bytes_b64: None,
                initial_bytes_b64: None,
                sparse: None,
                mip_levels: 1,
            })
            .collect();
        case
    }

    /// Every slot of `bcx_rules` is sampled through its bicubic sampler, 2D and 1D alike.
    #[test]
    fn every_slot_of_the_fixture_is_sampled_through_its_bicubic_sampler() {
        assert_eq!(
            bicubic_slots(BCX_RULES, &reflection(BCX_RULES)),
            (0..16).collect::<BTreeSet<_>>()
        );
    }

    /// A bicubic sample of an integer texture raises the requirement, at a 2D slot and at a 1D
    /// one; of an `RGBA8Unorm` or `RGBA8Unorm_sRGB` texture, whose word the runtime writes, it does
    /// not.
    #[test]
    fn an_integer_texture_raises_it_and_a_normalized_one_does_not() {
        let reflection = reflection(BCX_RULES);
        let unorm = case(TextureFormat::Rgba8Unorm);
        for normalized in [&unorm, &case(TextureFormat::Rgba8UnormSrgb)] {
            assert_eq!(
                bicubic_texels_requirement(normalized, BCX_RULES, &reflection),
                None
            );
        }
        for slot in [4, 13] {
            let mut integer = unorm.clone();
            integer.textures[slot].format = TextureFormat::Rgba8Uint;
            assert_eq!(
                bicubic_texels_requirement(&integer, BCX_RULES, &reflection),
                Some(ToolingRequirement::BicubicTexels),
                "slot {slot}"
            );
        }
        // A texture array's element at a slot is the texture bound there.
        let mut element = unorm.clone();
        element.texture_arrays.push(TextureArrayResource {
            binding: 4,
            role: crate::case::ResourceRole::Input,
            texture_type: TextureType::D2,
            format: TextureFormat::Rgba8Uint,
            sample_count: 1,
            overrides_texture_at_base: true,
            elements: vec![TextureArrayElement {
                dimensions: [4, 4, 1],
                bytes_b64: None,
                initial_bytes_b64: None,
            }],
        });
        assert_eq!(
            bicubic_texels_requirement(&element, BCX_RULES, &reflection),
            Some(ToolingRequirement::BicubicTexels)
        );
        // A slot bound to nothing has the runtime's unbound word.
        let mut unbound = unorm.clone();
        unbound.textures.clear();
        assert_eq!(
            bicubic_texels_requirement(&unbound, BCX_RULES, &reflection),
            None
        );
    }

    /// The checker raises it among a case's requirements, and the case stays checkable on Metal
    /// alone: the Metal oracle runs it, and the engine's candidate refuses it, typed.
    #[test]
    fn the_checker_keeps_the_case_for_metal_and_stops_the_candidate() {
        use super::super::{checked_requirements, evidence_gap, require_executor};
        use crate::requirement::Executor;
        let reflection = reflection(BCX_RULES);
        let integer = case(TextureFormat::Rgba8Uint);
        let requirements = checked_requirements(&integer, BCX_RULES, &reflection);
        assert!(requirements.contains(&ToolingRequirement::BicubicTexels));
        assert_eq!(evidence_gap(&requirements), None);
        assert_eq!(
            require_executor(&requirements, Executor::MetalOracle),
            Ok(())
        );
        assert_eq!(
            require_executor(&requirements, Executor::EngineCandidate),
            Err(BTreeSet::from([ToolingRequirement::BicubicTexels]))
        );
        let unorm = case(TextureFormat::Rgba8Unorm);
        let requirements = checked_requirements(&unorm, BCX_RULES, &reflection);
        assert!(!requirements.contains(&ToolingRequirement::BicubicTexels));
    }

    /// The sampler decides it: the same module under a linear sampler, or with its samples
    /// spelled as gathers, raises nothing for an integer texture.
    #[test]
    fn only_a_bicubic_sample_raises_it() {
        let integer = case(TextureFormat::Rgba8Uint);
        let reflection = reflection(BCX_RULES);
        assert_eq!(
            bicubic_texels_requirement(&integer, BCX_RULES, &reflection),
            Some(ToolingRequirement::BicubicTexels)
        );
        // Both filters linear (code 1 at bits 9-10 and 11-12), every other field kept.
        let bicubic = 34_901_797_601_055_817u64;
        let linear = (bicubic & !(0xf << 9)) | (0b0101 << 9);
        let linear = BCX_RULES.replace(&format!("i64 {bicubic}"), &format!("i64 {linear}"));
        assert_ne!(linear, BCX_RULES);
        assert_eq!(
            bicubic_texels_requirement(&integer, &linear, &reflection),
            None
        );
    }

    /// A kernel `@k` whose texture argument `%t` and the constexpr sampler of `words` reach the
    /// sample `call` through `helper`'s body, or the entry's own where `helper` is empty.
    fn module(words: u64, entry_body: &str, helper: &str) -> String {
        format!(
            "@__air_sampler_state = internal addrspace(2) constant [2 x i64] [i64 {words}, i64 \
             0], align 8\n\ndefine void @k(ptr addrspace(1) %t, ptr addrspace(1) %u) {{\n  \
             {entry_body}\n  ret void\n}}\n\ndefine internal fastcc void @\"h.1\"(ptr \
             addrspace(1) %a, ptr addrspace(2) %s) {{\n  {helper}\n  ret void\n}}\n\n\
             !air.sampler_states = !{{!0}}\n!0 = !{{!\"air.sampler_state\", ptr addrspace(2) \
             @__air_sampler_state}}\n"
        )
    }

    fn sample(texture: &str, sampler: &str) -> String {
        format!(
            "%r = tail call {{ <4 x float>, i8 }} @air.sample_texture_2d.v4f32(ptr addrspace(1) \
             readonly captures(none) {texture}, ptr addrspace(2) readonly captures(none) \
             {sampler}, <2 x float> zeroinitializer, i1 true, <2 x i32> zeroinitializer, i1 \
             false, float 0.000000e+00, float 0.000000e+00, i32 0) #3"
        )
    }

    /// The scan follows the texture and the sampler from the entry's arguments and the module's
    /// globals through the arguments of direct calls: a sample in a helper the entry passes its
    /// second argument and the sampler counts that argument. A helper never called, or called
    /// through a pointer, is no claim, nor is a comparison or a gather.
    #[test]
    fn operands_are_followed_through_direct_calls() {
        let bicubic = 34_901_797_601_055_817u64;
        let own = module(bicubic, &sample("%t", "@__air_sampler_state"), "");
        assert_eq!(bicubic_arguments(&own, "k"), BTreeSet::from([0]));
        let helper = sample("%a", "%s");
        let called = module(
            bicubic,
            "tail call fastcc void @\"h.1\"(ptr addrspace(1) %u, ptr addrspace(2) \
             @__air_sampler_state)",
            &helper,
        );
        assert_eq!(bicubic_arguments(&called, "k"), BTreeSet::from([1]));
        for unreached in [
            module(bicubic, "%x = fadd float 1.0, 1.0", &helper),
            module(
                bicubic,
                "tail call fastcc void %p(ptr addrspace(1) %u, ptr addrspace(2) \
                 @__air_sampler_state)",
                &helper,
            ),
        ] {
            assert!(bicubic_arguments(&unreached, "k").is_empty(), "{unreached}");
        }
        let gather = "%g = call { <4 x float>, i8 } @air.gather_texture_2d.v4f32(ptr \
                      addrspace(1) %t, ptr addrspace(2) @__air_sampler_state, <2 x float> \
                      zeroinitializer, i1 false, <2 x i32> zeroinitializer, i32 0, i32 0)";
        assert!(bicubic_arguments(&module(bicubic, gather, ""), "k").is_empty());
        assert!(bicubic_arguments(&own, "absent").is_empty());
        // A plain nearest sampler (every field zero): no bicubic filter.
        assert!(
            bicubic_arguments(&module(0, &sample("%t", "@__air_sampler_state"), ""), "k")
                .is_empty()
        );
    }
}
