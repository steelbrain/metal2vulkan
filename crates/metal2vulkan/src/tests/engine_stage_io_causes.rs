//! A stage-interface refusal names the structure it met (`Cause::StageIo`), over the owned
//! fixtures `engine/stage_io` and `engine/color_groups_fetch` compiled under lowering inputs a
//! pipeline would not give them, and over functions written here as text:
//!
//! - a zeroed colour of a format with no colour class is `ZeroedColorFormat`, and one the function
//!   reads as a colour input is `ZeroedColorInput`, each at its attachment;
//! - a rotated attachment's second output whose factor takes a lane the first output lacks is
//!   `RotatedFactorLane`;
//! - a `bool` vertex attribute is `InterfaceType`;
//! - a kernel's built-in a vertex function reads through a program-scope variable is
//!   `ForeignBuiltin`;
//! - a fragment function's `[[position]]` read at the centroid is `BuiltinInterpolation`.
//!
//! `llvm-as` assembles each; a missing tool skips visibly. No GPU is used.

use std::collections::{BTreeMap, BTreeSet};

use crate::error::{Attachment, Cause, Error, StageIoCause};
use crate::metal::PixelFormat;
use crate::pipeline::lower_inputs::{FactorLane, LoweringInputs};
use crate::pipeline::testing::{
    compile, compile_with, engine_dir, llvm_assemble, llvm_assemble_text, profile, AssembleError,
};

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

/// The bitcode of `text`, or `None` (printed) where `llvm-as` is missing.
fn assemble(text: &str) -> Option<Vec<u8>> {
    match llvm_assemble_text(text) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected:\n{text}\n{why}"),
    }
}

/// `r` is the stage interface's refusal of `cause`, tied to colour attachment `color` where one is
/// named.
fn assert_cause<T>(what: &str, r: Result<T, Error>, cause: StageIoCause, color: Option<u32>) {
    match r {
        Err(Error::Unsupported(u)) => {
            assert_eq!(u.cause, Some(Cause::StageIo(cause)), "{what}: {u}");
            if let Some(color) = color {
                let at = u.location.as_ref().and_then(|l| l.attachment());
                assert_eq!(at, Some(Attachment::Color(color)), "{what}: {u}");
            }
        }
        Err(e) => panic!("{what}: {e}"),
        Ok(_) => panic!("{what}: compiled"),
    }
}

/// A zeroed colour (`LoweringInputs::zeroed_colors`) of a format with no colour class
/// (`PixelFormat::Invalid`) is `ZeroedColorFormat`, and a zeroed colour the function reads as a
/// colour input (`cg_fetch` reads colour 4) is `ZeroedColorInput`; each at its attachment.
#[test]
fn a_zeroed_color_names_why_it_is_not_lowered() {
    let (Some(stage_io), Some(fetch)) = (fixture("stage_io"), fixture("color_groups_fetch")) else {
        return;
    };
    let p = profile("lavapipe").expect("profile");
    for (bc, entry, color, format, cause) in [
        (
            &stage_io,
            "stage_io_fragment",
            2,
            PixelFormat::Invalid,
            StageIoCause::ZeroedColorFormat,
        ),
        (
            &fetch,
            "cg_fetch",
            4,
            PixelFormat::RGBA8Unorm,
            StageIoCause::ZeroedColorInput,
        ),
    ] {
        let mut inputs = LoweringInputs::new();
        inputs.zeroed_colors = BTreeMap::from([(color, format)]);
        let r = compile_with(bc, entry, &p, &inputs);
        assert_cause(entry, r, cause, Some(color));
    }
}

/// A rotated attachment's second output (`LoweringInputs::rotated_factors`) whose factor takes a
/// lane past the first output's four is `RotatedFactorLane`, at the attachment; its factors from
/// the output's own lanes compile.
#[test]
fn a_rotated_factor_past_the_output_is_rotated_factor_lane() {
    let Some(bc) = fixture("stage_io") else {
        return;
    };
    let p = profile("lavapipe").expect("profile");
    let inputs = |first: u8| {
        let mut inputs = LoweringInputs::new();
        inputs.rotated_colors = BTreeSet::from([0]);
        inputs.rotated_factors = BTreeMap::from([(
            0,
            [
                FactorLane::Output(first),
                FactorLane::Output(0),
                FactorLane::Output(1),
                FactorLane::Zero,
            ],
        )]);
        inputs
    };
    compile_with(&bc, "stage_io_fragment", &p, &inputs(3)).expect("factors of the output's lanes");
    let r = compile_with(&bc, "stage_io_fragment", &p, &inputs(4));
    assert_cause("lane 4", r, StageIoCause::RotatedFactorLane, Some(0));
}

/// A vertex function reading a `bool` attribute: no format fills one, and the interface holds no
/// form for it, `InterfaceType`.
#[test]
fn a_bool_attribute_is_interface_type() {
    let text = "target triple = \"air64-apple-macosx14.0.0\"\n\
         define <4 x float> @vs(i1 %a) {\n\
         \x20 %x = select i1 %a, float 1.0, float 0.0\n\
         \x20 %p = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %x, i32 0\n\
         \x20 ret <4 x float> %p\n\
         }\n\
         !air.vertex = !{!0}\n\
         !0 = !{ptr @vs, !1, !3}\n\
         !1 = !{!2}\n\
         !2 = !{!\"air.position\", !\"air.arg_type_name\", !\"float4\", !\"air.arg_name\", !\"position\"}\n\
         !3 = !{!4}\n\
         !4 = !{i32 0, !\"air.vertex_input\", !\"air.location_index\", i32 0, i32 1, !\"air.arg_type_name\", !\"bool\", !\"air.arg_name\", !\"a\"}\n";
    let Some(bc) = assemble(text) else {
        return;
    };
    let p = profile("lavapipe").expect("profile");
    assert_cause(
        "vs",
        compile(&bc, "vs", &p),
        StageIoCause::InterfaceType,
        None,
    );
}

/// A vertex function that reads a kernel's built-in through a program-scope variable
/// (`air.get_global_id`, `[[thread_position_in_grid]]`) takes it as a parameter of that builtin,
/// which a vertex stage has none of: `ForeignBuiltin`.
#[test]
fn a_kernel_builtin_read_in_a_vertex_function_is_foreign_builtin() {
    let text = "target triple = \"air64-apple-macosx14.0.0\"\n\
         declare i32 @air.get_global_id.i32(i32)\n\
         define <4 x float> @vs() {\n\
         \x20 %g = call i32 @air.get_global_id.i32(i32 0)\n\
         \x20 %x = uitofp i32 %g to float\n\
         \x20 %p = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %x, i32 0\n\
         \x20 ret <4 x float> %p\n\
         }\n\
         !air.vertex = !{!0}\n\
         !0 = !{ptr @vs, !1, !3}\n\
         !1 = !{!2}\n\
         !2 = !{!\"air.position\", !\"air.arg_type_name\", !\"float4\", !\"air.arg_name\", !\"position\"}\n\
         !3 = !{}\n";
    let Some(bc) = assemble(text) else {
        return;
    };
    let p = profile("lavapipe").expect("profile");
    assert_cause(
        "vs",
        compile(&bc, "vs", &p),
        StageIoCause::ForeignBuiltin,
        None,
    );
}

/// A fragment function's `[[position]]` is Metal's pixel-center position; read under `centroid`
/// it is `BuiltinInterpolation`, and under `center` it compiles.
#[test]
fn a_centroid_position_is_builtin_interpolation() {
    let text = |sampling: &str| {
        format!(
            "target triple = \"air64-apple-macosx14.0.0\"\n\
             define <4 x float> @fs(<4 x float> %pos) {{\n\
             \x20 ret <4 x float> %pos\n\
             }}\n\
             !air.fragment = !{{!0}}\n\
             !0 = !{{ptr @fs, !1, !3}}\n\
             !1 = !{{!2}}\n\
             !2 = !{{!\"air.render_target\", i32 0, i32 0, !\"air.arg_type_name\", !\"float4\", !\"air.arg_name\", !\"color\"}}\n\
             !3 = !{{!4}}\n\
             !4 = !{{i32 0, !\"air.position\", !\"air.{sampling}\", !\"air.no_perspective\", !\"air.arg_type_name\", !\"float4\", !\"air.arg_name\", !\"position\"}}\n"
        )
    };
    let (Some(center), Some(centroid)) = (assemble(&text("center")), assemble(&text("centroid")))
    else {
        return;
    };
    let p = profile("lavapipe").expect("profile");
    compile(&center, "fs", &p).expect("the center's position");
    assert_cause(
        "centroid",
        compile(&centroid, "fs", &p),
        StageIoCause::BuiltinInterpolation,
        None,
    );
}
