//! A vertex function's viewport fold (`LoweringInputs::viewport_fold`,
//! `StageIoPlan::viewport_fold`), over the owned fixture `engine/rfb_viewports`:
//!
//! - On every profile, under the input, alone and beside the depth range fold, `rfb_span` states
//!   `RuntimeFact::ViewportFold`, places `PushField::ViewportFold` (16 bytes), records
//!   `PrecisionNote::DeviceArithmetic` and passes L3 (`spirv-val` and requirements within the
//!   profile); it declares clip distances only for the depth range fold. Without it the function
//!   states and places none of it, and a fragment function compiles as without it.
//! - Under the identity domains (`Device::from_queries`, the runtime's), a render pipeline whose
//!   vertex function is folded (`VariantKey::viewport_fold`) is made.
//!
//! What the fold draws is the conformance suite's `mirrored-viewports` and
//! `viewports-past-the-largest-target` and the runtime's device test. `llvm-as` assembles the
//! fixture; a missing tool skips visibly. No GPU is used.

use std::path::Path;

use crate::budget::Budget;
use crate::cache::VariantKey;
use crate::device::{Device, DeviceDescription, DeviceProfile};
use crate::library::{FunctionArtifact, Library};
use crate::metal;
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::descriptor::{
    ColorAttachmentDescriptor, FunctionDescriptor, RenderPipelineDescriptor, StageSource,
};
use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::link::{link, LinkInputs};
use crate::pipeline::lower_inputs::LoweringInputs;
use crate::pipeline::relocate::relocate;
use crate::pipeline::stage_io::StageBuiltin;
use crate::pipeline::sym::PushField;
use crate::pipeline::testing::{compile_with, engine_dir, llvm_assemble, AssembleError};
use crate::spirv::testing::check_words_valid;

/// The bitcode of `engine/rfb_viewports.ll`, or `None` (printed) where `llvm-as` is missing.
fn fixture() -> Option<Vec<u8>> {
    match llvm_assemble(&engine_dir().join("rfb_viewports.ll")) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected rfb_viewports.ll: {why}"),
    }
}

/// The lowering inputs with the viewport fold, and the depth range fold as given.
fn inputs(viewport: bool, depth: bool) -> LoweringInputs {
    let mut inputs = LoweringInputs::new();
    inputs.viewport_fold = viewport;
    inputs.depth_range_fold = depth;
    inputs
}

/// Link `a` alone, relocate it, and run L3.
fn validate(a: &FunctionArtifact, p: &DeviceProfile) {
    let linked = link(&[a], &LinkInputs::standalone(), p).unwrap_or_else(|e| panic!("link: {e}"));
    let words = relocate(a, &linked.table).expect("relocate");
    check_words_valid(&words, &a.requirements, p).unwrap_or_else(|e| panic!("L3: {e}"));
}

/// The size of the viewport fold's push field, `None` where `a` places none.
fn placed(a: &FunctionArtifact) -> Option<u32> {
    (a.interface.push.fields.iter())
        .find(|f| f.field == PushField::ViewportFold)
        .map(|f| f.size)
}

#[test]
fn a_viewport_folded_vertex_function_reads_its_map_on_every_profile() {
    let Some(bc) = fixture() else {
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
        let compile = |entry, inputs| {
            compile_with(&bc, entry, &p, &inputs).unwrap_or_else(|e| panic!("{stem} {entry}: {e}"))
        };
        for depth in [false, true] {
            let what = format!("{stem}, the depth range folded too: {depth}");
            let plain = compile("rfb_span", inputs(false, depth));
            assert!(!plain.facts.contains(&RuntimeFact::ViewportFold), "{what}");
            assert_eq!(placed(&plain), None, "{what}");
            let folded = compile("rfb_span", inputs(true, depth));
            validate(&folded, &p);
            assert!(folded.facts.contains(&RuntimeFact::ViewportFold), "{what}");
            assert_eq!(placed(&folded), Some(16), "{what}");
            assert!(
                (folded.precision).contains(&PrecisionNote::DeviceArithmetic),
                "{what}"
            );
            let clips = (folded.interface.io.builtins.iter())
                .any(|b| matches!(b, StageBuiltin::ClipDistance { .. }));
            assert_eq!(clips, depth, "{what}");
        }
        assert_eq!(
            compile("rfb_position", inputs(false, false)).module,
            compile("rfb_position", inputs(true, false)).module,
            "{stem}: a fragment function"
        );
    }
}

#[test]
fn a_viewport_folded_render_pipeline_is_made_under_the_identity_domains() {
    let Some(bc) = fixture() else {
        return;
    };
    let library = Library::from_air(&bc).expect("library");
    let function = |name| {
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("the function"),
        ))
    };
    let mut d = RenderPipelineDescriptor::new(function("rfb_span"));
    d.fragment = Some(function("rfb_position"));
    d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(
        metal::PixelFormat::RGBA32Float,
    ));
    let mut key = VariantKey::new();
    key.viewport_fold = true;
    for stem in ["moltenvk-m3", "lavapipe"] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../metal2vulkan-validation/profiles")
            .join(format!("{stem}.json"));
        let text = std::fs::read_to_string(path).expect("profile");
        let description = DeviceDescription::from_khronos_json(&text, None).expect("description");
        let device = Device::from_queries(description).expect("device");
        let pipeline = (device.compile_render_variant(&d, &key, &Budget::standard()))
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert!(
            (pipeline.dependencies.iter()).any(|d| d.fact == RuntimeFact::ViewportFold),
            "{stem}"
        );
    }
}
