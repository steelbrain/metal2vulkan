//! A stage-interface refusal names the structure it met (`Cause::StageIo`), over the owned
//! fixture `engine/stage_io` compiled under lowering inputs a pipeline would not give it, and over functions written here as text:
//!
//! - a rotated attachment's second output whose factor takes a lane the first output lacks is
//!   `RotatedFactorLane`, and one of fewer than four lanes to such an attachment, to one that holds
//!   Metal's alpha in red or to one that holds green in X, is Metal's descriptor error;
//! - a kernel's built-in a vertex function reads through a program-scope variable is
//!   `ForeignBuiltin`;
//! - a fragment function's `[[position]]` read at the centroid is `BuiltinInterpolation`.
//!
//! No GPU is used.

use crate::error::{Attachment, Cause, Error, StageIoCause};
use crate::pipeline::lower_inputs::{ColorForm, FactorLane, LoweringInputs};
use crate::pipeline::testing::{
    compile, compile_with, engine_fixture, llvm_assemble_text, profile,
};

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

/// A rotated attachment's second output (`HeldColor::factors`) whose factor takes a
/// lane past the first output's four is `RotatedFactorLane`, at the attachment; its factors from
/// the output's own lanes compile.
#[test]
fn a_rotated_factor_past_the_output_is_rotated_factor_lane() {
    let bc = engine_fixture("stage_io");
    let p = profile("lavapipe").expect("profile");
    let inputs = |first: u8| {
        let mut inputs = LoweringInputs::new();
        let held = inputs.held_colors.entry(0).or_default();
        held.form = ColorForm::Rotated {
            alpha_in_red: false,
            inexact: false,
        };
        held.factors = Some([
            FactorLane::Output(first),
            FactorLane::Output(0),
            FactorLane::Output(1),
            FactorLane::Zero,
        ]);
        inputs
    };
    compile_with(&bc, "stage_io_fragment", &p, &inputs(3)).expect("factors of the output's lanes");
    let r = compile_with(&bc, "stage_io_fragment", &p, &inputs(4));
    assert_cause("lane 4", r, StageIoCause::RotatedFactorLane, Some(0));
}

/// An output of one to three lanes to an attachment whose image holds Metal's channels rotated,
/// Metal's alpha in red (`A8Unorm`) or the bits of green in X (`RGBX8Unorm`), is the descriptor's
/// error at that attachment: Metal makes no pipeline of it. The same output to an attachment held
/// as Metal holds it compiles, and so does one of four lanes to each.
#[test]
fn a_short_output_to_an_attachment_of_four_lanes_is_the_descriptors_error() {
    use crate::error::{DescriptorError, MetalAnswer};
    let p = profile("lavapipe").expect("profile");
    for (lanes, ty) in (1..).zip(["float", "<2 x float>", "<3 x float>", "<4 x float>"]) {
        let text = format!(
            "target triple = \"air64-apple-macosx14.0.0\"\n\
             define {ty} @fs({ty} %v) {{\n\
             \x20 ret {ty} %v\n\
             }}\n\
             !air.fragment = !{{!0}}\n\
             !0 = !{{ptr @fs, !1, !3}}\n\
             !1 = !{{!2}}\n\
             !2 = !{{!\"air.render_target\", i32 0, i32 0}}\n\
             !3 = !{{!4}}\n\
             !4 = !{{i32 0, !\"air.fragment_input\", !\"user(v)\", !\"air.flat\"}}\n"
        );
        let bc = llvm_assemble_text(&text);
        compile(&bc, "fs", &p).unwrap_or_else(|e| panic!("{ty}: {e}"));
        let rotated = |alpha_in_red| ColorForm::Rotated {
            alpha_in_red,
            inexact: false,
        };
        for form in [rotated(false), rotated(true), ColorForm::XChannel] {
            let mut inputs = LoweringInputs::new();
            inputs.held_colors.entry(0).or_default().form = form;
            let refused = compile_with(&bc, "fs", &p, &inputs).err();
            let error = Error::InvalidDescriptor(DescriptorError::ColorAttachment {
                index: 0,
                metal: MetalAnswer::NilWithError,
            });
            assert_eq!(refused, (lanes < 4).then_some(error), "{ty}, {form:?}");
        }
    }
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
    let bc = llvm_assemble_text(text);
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
    let (center, centroid) = (
        llvm_assemble_text(&text("center")),
        llvm_assemble_text(&text("centroid")),
    );
    let p = profile("lavapipe").expect("profile");
    compile(&center, "fs", &p).expect("the center's position");
    assert_cause(
        "centroid",
        compile(&centroid, "fs", &p),
        StageIoCause::BuiltinInterpolation,
        None,
    );
}
