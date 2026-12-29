//! A vertex function's viewport fold (`LoweringInputs::viewport_fold`,
//! `StageIoPlan::viewport_fold`), over the owned fixture `engine/rfb_viewports`:
//!
//! - On every profile, under the input, alone and beside the depth range fold, `rfb_span` places
//!   `PushField::ViewportFold` (16 bytes), records `PrecisionNote::DeviceArithmetic` and passes L3
//!   (`spirv-val` and requirements within the profile); it declares clip distances only for the
//!   depth range fold. Without it the function places none of it, and a fragment function compiles
//!   as without it.
//! - Under the identity domains (`Device::from_queries`, the runtime's), a render pipeline whose
//!   vertex function is folded (`VariantKey::viewport_fold`) is made.
//! - A function that writes `[[viewport_array_index]]` (`engine/rt6_viewports`'s `rt6_select`)
//!   reads both folds, under either input or both, from `PushField::ViewportFolds`, in its parameter
//!   block, and places neither of the draw's own.
//!
//! What the fold draws is the conformance suite's `mirrored-viewports`,
//! `viewports-past-the-largest-target` and `unlike-viewports-by-index` and the runtime's device test. No GPU is used.

use crate::budget::Budget;
use crate::cache::VariantKey;
use crate::device::{Device, DeviceProfile};
use crate::library::{FunctionArtifact, Library};
use crate::metal;
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::descriptor::{
    ColorAttachmentDescriptor, FunctionDescriptor, RenderPipelineDescriptor, StageSource,
};
use crate::pipeline::interface::PushLoc;
use crate::pipeline::link::{link, LinkInputs};
use crate::pipeline::lower_inputs::LoweringInputs;
use crate::pipeline::relocate::relocate;
use crate::pipeline::stage_io::StageBuiltin;
use crate::pipeline::sym::PushField;
use crate::pipeline::testing::{compile_with, description, engine_dir, llvm_assemble};
use crate::spirv::testing::check_words_valid;

/// The bitcode of `engine/rfb_viewports.ll`.
fn fixture() -> Vec<u8> {
    llvm_assemble(&engine_dir().join("rfb_viewports.ll"))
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
    let bc = fixture();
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
            assert_eq!(placed(&plain), None, "{what}");
            let folded = compile("rfb_span", inputs(true, depth));
            validate(&folded, &p);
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
fn a_function_that_selects_its_viewport_reads_that_ones_folds_on_every_profile() {
    let bc = llvm_assemble(&engine_dir().join("rt6_viewports.ll"));
    for stem in [
        "amd-780m-radv",
        "lavapipe",
        "nvidia-rtx50-linux",
        "moltenvk-m3",
        "intel-irisxe-rplp-anv",
    ] {
        let p = crate::pipeline::testing::profile(stem).expect(stem);
        for (viewport, depth) in [(false, false), (true, false), (false, true), (true, true)] {
            let what = format!("{stem}, the map folded: {viewport}, the depth range: {depth}");
            let a = compile_with(&bc, "rt6_select", &p, &inputs(viewport, depth))
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            validate(&a, &p);
            let folds: Vec<_> = (a.interface.push.fields.iter())
                .filter(|f| {
                    matches!(
                        f.field,
                        PushField::ViewportFolds
                            | PushField::ViewportFold
                            | PushField::DepthRangeFold
                    )
                })
                .map(|f| {
                    (
                        f.field,
                        f.size,
                        matches!(f.loc, PushLoc::ArgumentTable { .. }),
                    )
                })
                .collect();
            let want = match viewport || depth {
                true => vec![(PushField::ViewportFolds, 512, true)],
                false => Vec::new(),
            };
            assert_eq!(folds, want, "{what}");
        }
    }
}

#[test]
fn a_viewport_folded_render_pipeline_is_made_under_the_identity_domains() {
    let bc = fixture();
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
        let description = description(stem).expect("description");
        let device = Device::from_queries(description).expect("device");
        let pipeline = (device.compile_render_variant(&d, &key, &Budget::standard()))
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert!(
            (pipeline.interface.push.iter())
                .flat_map(|stage| &stage.fields)
                .any(|f| f.field == PushField::ViewportFold),
            "{stem}"
        );
    }
}
