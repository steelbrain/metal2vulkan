//! A fragment function that turns its `[[position]]`'s x and y themselves into integers, the pixel
//! it shades, does so by the device's truncation alone: they are the center of a pixel of the render
//! targets, or of a helper invocation's one beside them (`-0.5`, which truncates to 0), so nothing
//! saturates and nothing is a NaN. Any other value, one computed from them among them, keeps
//! the saturation Metal's conversion has.

use crate::pipeline::testing::{
    compile, link_and_validate, llvm_assemble_text, profile, spirv_insts,
};
use crate::spv::Op;

/// The fragment function `pixel`, which writes a colour computed from `%i`, which `body` makes of the
/// position `%p` and the varying `%v`; `declared` declares the conversion.
fn pixel(body: &str, declared: &str) -> Vec<u8> {
    llvm_assemble_text(&format!(
        r#"target triple = "air64-apple-macosx14.0.0"
define <4 x float> @pixel(<4 x float> %p, <2 x float> %v) {{
{body}
  %f = uitofp i32 %i to float
  %color = insertelement <4 x float> zeroinitializer, float %f, i32 0
  ret <4 x float> %color
}}
declare {declared}
!air.fragment = !{{!0}}
!0 = !{{ptr @pixel, !1, !3}}
!1 = !{{!2}}
!2 = !{{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}}
!3 = !{{!4, !5}}
!4 = !{{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"p"}}
!5 = !{{i32 1, !"air.fragment_input", !"user(v)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float2", !"air.arg_name", !"v"}}
"#
    ))
}

/// `body` of a conversion `call` from `float2` `%xy`, made by `made`, to `ty` lanes.
fn of_two(made: &str, call: &str, ty: &str) -> (String, String) {
    let widened = match ty {
        "i32" => "  %i = extractelement <2 x i32> %n, i32 1".to_owned(),
        _ => format!("  %e = extractelement <2 x {ty}> %n, i32 1\n  %i = zext {ty} %e to i32"),
    };
    (
        format!("{made}\n  %n = tail call <2 x {ty}> @{call}(<2 x float> %xy)\n{widened}"),
        format!("<2 x {ty}> @{call}(<2 x float>)"),
    )
}

/// The instructions of `words` that keep a conversion in range: `GLSL.std.450 NClamp`, and the
/// selects.
fn saturating(words: &[u32]) -> usize {
    const NCLAMP: u32 = 81;
    (spirv_insts(words).iter())
        .filter(|inst| {
            let op = inst[0] & 0xffff;
            op == Op::Select as u32 || (op == Op::ExtInst as u32 && inst.get(4) == Some(&NCLAMP))
        })
        .count()
}

#[test]
fn the_position_s_own_x_and_y_convert_without_a_saturation() {
    const XY: &str =
        "  %xy = shufflevector <4 x float> %p, <4 x float> poison, <2 x i32> <i32 0, i32 1>";
    const U32: &str = "air.convert.u.v2i32.f.v2f32";
    let lane = |lane: u32| {
        let call = "air.convert.s.i32.f.f32";
        (
            format!(
                "  %x = extractelement <4 x float> %p, i32 {lane}\n  %i = tail call i32 @{call}(float %x)"
            ),
            format!("i32 @{call}(float)"),
        )
    };
    let moved =
        "  %q = shufflevector <4 x float> %p, <4 x float> poison, <2 x i32> <i32 0, i32 1>\n  \
                 %xy = fadd fast <2 x float> %q, <float 5.0e-1, float 5.0e-1>";
    let cases = [
        ("x and y, unsigned", of_two(XY, U32, "i32"), true),
        (
            "y and x, signed",
            of_two(
                "  %xy = shufflevector <4 x float> %p, <4 x float> poison, <2 x i32> <i32 1, i32 0>",
                "air.convert.s.v2i32.f.v2f32",
                "i32",
            ),
            true,
        ),
        (
            "x and y, 16 bits",
            of_two(XY, "air.convert.u.v2i16.f.v2f32", "i16"),
            true,
        ),
        ("y alone", lane(1), true),
        ("x and y moved by a half", of_two(moved, U32, "i32"), false),
        ("the depth", lane(2), false),
        (
            "x and the depth",
            of_two(
                "  %xy = shufflevector <4 x float> %p, <4 x float> poison, <2 x i32> <i32 0, i32 2>",
                U32,
                "i32",
            ),
            false,
        ),
        (
            "x and y, 8 bits",
            of_two(XY, "air.convert.u.v2i8.f.v2f32", "i8"),
            false,
        ),
        (
            "a varying",
            of_two(
                "  %xy = shufflevector <2 x float> %v, <2 x float> poison, <2 x i32> <i32 0, i32 1>",
                U32,
                "i32",
            ),
            false,
        ),
    ];
    let p = profile("nvidia-rtx50-linux").expect("profile");
    for (what, (body, declared), itself) in cases {
        let bc = pixel(&body, &declared);
        let a = compile(&bc, "pixel", &p).unwrap_or_else(|e| panic!("{what}: {e}"));
        let (_, words) = link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
        let converts = (spirv_insts(&words).iter())
            .filter(|inst| {
                [Op::ConvertFToU as u32, Op::ConvertFToS as u32].contains(&(inst[0] & 0xffff))
            })
            .count();
        assert_eq!(converts, 1, "{what}: one conversion");
        assert_eq!(saturating(&words) == 0, itself, "{what}");
        assert_eq!(
            (a.strategies.entries).contains_key("arith.convert.pixel"),
            itself,
            "{what}"
        );
    }
}
