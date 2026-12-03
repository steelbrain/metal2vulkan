//! A vertex function's depth range fold (`LoweringInputs::depth_range_fold`,
//! `StageIoPlan::depth_fold`), over the owned fixtures `engine/rfb_viewports` (`rfb_full` and
//! `rfb_span` store a position and no clip distance) and `engine/fan_clip_distances`
//! (`fan_clip_triangle` stores six clip distances of its own):
//!
//! - On every profile, under the input, each states `RuntimeFact::DepthRangeFold`, places
//!   `PushField::DepthRangeFold` (8 bytes), records `PrecisionNote::DeviceArithmetic`, declares
//!   two clip distances after its own (`ClipDistance` of 2, and of 8 for six of its own), and
//!   passes L3 (`spirv-val` and requirements within the profile). Without it the same functions
//!   state none of it and declare only their own.
//! - A device whose `maxClipDistances` or `maxCombinedClipAndCullDistances` is below the
//!   function's own clip distances plus two refuses the variant (`Unsupported` naming
//!   `Feature::ClipDistance` and the limit), and compiles the function without it.
//! - A fragment function compiles as without the input.
//! - Under the identity domains (`Device::from_queries`, the runtime's), a render pipeline whose
//!   vertex function is folded (`VariantKey::depth_range_fold`) is made: its push field is one
//!   the identity domains push.
//!
//! What the fold stores is the Apple M3 Max's (the conformance crate's
//! `probes/viewport_depth_past_unit.m`); the runtime's device test draws it. `llvm-as` assembles
//! the fixtures; a missing tool skips visibly. No GPU is used.

use std::path::Path;

use crate::budget::Budget;
use crate::cache::VariantKey;
use crate::device::requirements::VkLimit;
use crate::device::{Device, DeviceDescription, DeviceProfile};
use crate::error::{Capability, Error, Feature, Unsupported};
use crate::library::FunctionArtifact;
use crate::library::Library;
use crate::metal;
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::descriptor::{FunctionDescriptor, RenderPipelineDescriptor, StageSource};
use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::link::{link, LinkInputs};
use crate::pipeline::lower_inputs::LoweringInputs;
use crate::pipeline::relocate::relocate;
use crate::pipeline::stage_io::StageBuiltin;
use crate::pipeline::sym::PushField;
use crate::pipeline::testing::{compile_with, engine_dir, llvm_assemble, AssembleError};
use crate::spirv::testing::check_words_valid;

/// The bitcode of the owned fixture `stem` (`engine/<stem>.ll`), or `None` (printed) where
/// `llvm-as` is missing.
fn fixture(stem: &str) -> Option<Vec<u8>> {
    match llvm_assemble(&engine_dir().join(format!("{stem}.ll"))) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {stem}.ll: {why}"),
    }
}

/// The committed profile `stem`'s description.
fn description(stem: &str) -> DeviceDescription {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../metal2vulkan-validation/profiles")
        .join(format!("{stem}.json"));
    let text = std::fs::read_to_string(path).expect("profile");
    DeviceDescription::from_khronos_json(&text, None).expect("description")
}

fn profile_of(desc: DeviceDescription) -> DeviceProfile {
    Device::from_queries(desc)
        .expect("device")
        .profile()
        .clone()
}

/// The lowering inputs with `depth_range_fold` as given.
fn inputs(fold: bool) -> LoweringInputs {
    let mut inputs = LoweringInputs::new();
    inputs.depth_range_fold = fold;
    inputs
}

/// Link `a` alone, relocate it, and run L3.
fn validate(a: &FunctionArtifact, p: &DeviceProfile) {
    let linked = link(&[a], &LinkInputs::standalone(), p).unwrap_or_else(|e| panic!("link: {e}"));
    let words = relocate(a, &linked.table).expect("relocate");
    check_words_valid(&words, &a.requirements, p).unwrap_or_else(|e| panic!("L3: {e}"));
}

/// The size of the push field `field` `a` places, `None` where it places none.
fn placed(a: &FunctionArtifact, field: PushField) -> Option<u32> {
    (a.interface.push.fields.iter())
        .find(|f| f.field == field)
        .map(|f| f.size)
}

/// The clip distances `a`'s stage interface declares, 0 where it declares none.
fn clip_distances(a: &FunctionArtifact) -> u32 {
    (a.interface.io.builtins.iter())
        .find_map(|b| match b {
            StageBuiltin::ClipDistance { count } => Some(*count),
            _ => None,
        })
        .unwrap_or(0)
}

/// `e` without the location an `Unsupported` carries.
fn unlocated(e: Error) -> Error {
    match e {
        Error::Unsupported(u) => Error::Unsupported(Unsupported {
            location: None,
            ..u
        }),
        other => other,
    }
}

/// Every profile: the fold's fact, push field, note and two clip distances under the input, after
/// the function's own, and none of it without; L3 both ways.
#[test]
fn a_folded_vertex_function_stores_two_clip_distances_after_its_own_on_every_profile() {
    let (Some(viewports), Some(fan)) = (fixture("rfb_viewports"), fixture("fan_clip_distances"))
    else {
        return;
    };
    for stem in [
        "amd-780m-radv",
        "lavapipe",
        "nvidia-rtx50-linux",
        "moltenvk-m3",
        "intel-irisxe-rplp-anv",
    ] {
        let p = crate::pipeline::testing::profile(stem).expect(stem);
        for (bc, entry, own) in [
            (&viewports, "rfb_full", 0),
            (&viewports, "rfb_span", 0),
            (&fan, "fan_clip_triangle", 6),
        ] {
            let what = format!("{stem} {entry}");
            let plain = compile_with(bc, entry, &p, &inputs(false))
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            let folded = compile_with(bc, entry, &p, &inputs(true))
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            validate(&plain, &p);
            validate(&folded, &p);
            assert!(
                !plain.facts.contains(&RuntimeFact::DepthRangeFold),
                "{what}"
            );
            assert_eq!(placed(&plain, PushField::DepthRangeFold), None, "{what}");
            assert_eq!(clip_distances(&plain), own, "{what}");
            assert!(
                folded.facts.contains(&RuntimeFact::DepthRangeFold),
                "{what}"
            );
            assert_eq!(
                placed(&folded, PushField::DepthRangeFold),
                Some(8),
                "{what}"
            );
            assert!(
                (folded.precision).contains(&PrecisionNote::DeviceArithmetic),
                "{what}"
            );
            assert_eq!(clip_distances(&folded), own + 2, "{what}");
        }
        // A fragment function compiles as without the input.
        let plain = compile_with(&viewports, "rfb_position", &p, &inputs(false))
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        let folded = compile_with(&viewports, "rfb_position", &p, &inputs(true))
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert_eq!(plain.module, folded.module, "{stem}");
    }
}

/// The fold's two clip distances count against both limits: a device of seven refuses six of the
/// function's own plus two, naming the limit, and compiles it without the fold.
#[test]
fn a_fold_past_the_clip_distance_limits_is_refused() {
    let Some(fan) = fixture("fan_clip_distances") else {
        return;
    };
    for past in [
        VkLimit::MaxClipDistances,
        VkLimit::MaxCombinedClipAndCullDistances,
    ] {
        let mut desc = description("lavapipe");
        match past {
            VkLimit::MaxClipDistances => desc.limits.max_clip_distances = 7,
            _ => desc.limits.max_combined_clip_and_cull_distances = 7,
        }
        let p = profile_of(desc);
        let refusal = compile_with(&fan, "fan_clip_triangle", &p, &inputs(true))
            .map(|_| ())
            .map_err(unlocated);
        assert_eq!(
            refusal,
            Err(Error::Unsupported(Unsupported::needs(
                Feature::ClipDistance,
                Capability::Limit {
                    limit: past,
                    required: 8,
                    available: 7,
                },
            ))),
            "{past:?}"
        );
        compile_with(&fan, "fan_clip_triangle", &p, &inputs(false))
            .unwrap_or_else(|e| panic!("{past:?}: {e}"));
    }
}

/// Under the identity domains, on the runtime's devices' profiles, a render pipeline of a folded
/// vertex function into a depth attachment is made, and states the fold.
#[test]
fn a_folded_render_pipeline_is_made_under_the_identity_domains() {
    let Some(viewports) = fixture("rfb_viewports") else {
        return;
    };
    let vertex = (Library::from_air(&viewports).expect("library"))
        .function("rfb_full")
        .expect("vertex");
    let mut key = VariantKey::new();
    key.depth_range_fold = true;
    for stem in ["moltenvk-m3", "lavapipe"] {
        let dev = Device::from_queries(description(stem)).expect("device");
        let mut d = RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
            vertex.clone(),
        )));
        d.depth_format = Some(metal::PixelFormat::Depth32Float);
        let p = (dev.compile_render_variant(&d, &key, &Budget::standard()))
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert!(
            (p.dependencies.iter()).any(|d| d.fact == RuntimeFact::DepthRangeFold),
            "{stem}"
        );
    }
}
