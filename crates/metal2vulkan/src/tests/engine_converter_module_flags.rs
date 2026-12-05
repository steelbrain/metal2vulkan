//! A module with the `agx.*` and `irc.*` module flags decodes and compiles on one profile, and
//! `agx.allow_mismatched_component_counts` reaches the link of a render pipeline.
//!
//! The owned fixture `kernel_converter_module_flags` carries `agx.allow_mismatched_component_counts`
//! and `irc.version_major`, `_minor` and `_patch` in `llvm.module.flags`, the flags seen in modules
//! Apple's Metal shader converter wrote. This test compiles, links and validates it on
//! `nvidia-rtx50-linux` alone; its row in `tests/public_fixture_expectations_engine.tsv` holds it to
//! `ok` on every committed profile (`public_fixtures_engine`). The render pipelines are written
//! here as text: a vertex function writing `user(locn0)` at some component count, with or without
//! the agx flag, and a fragment function reading it at some count. `llvm-as` assembles each; a
//! missing tool skips visibly.

use crate::error::{Error, Feature, Unsupported};
use crate::metal::PixelFormat;
use crate::pipeline::descriptor::ColorAttachmentDescriptor;
use crate::pipeline::link::{link, LinkInputs, RenderLinkInputs};
use crate::pipeline::testing::{
    compile, compile_with, fixtures_dir, fragment_inputs, link_and_validate, llvm_assemble,
    llvm_assemble_text, profile, AssembleError,
};

/// The function compiles, links and validates under the converter's module flags.
#[test]
fn a_module_with_the_converter_s_flags_compiles() {
    let path = fixtures_dir().join("kernel_converter_module_flags.ll");
    let bc = match llvm_assemble(&path) {
        Ok(b) => b,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return;
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected the fixture: {why}"),
    };
    let p = profile("nvidia-rtx50-linux").expect("profile");
    let a = compile(&bc, "converter_flags_store", &p).unwrap_or_else(|e| panic!("{e}"));
    link_and_validate(&a, &p).unwrap_or_else(|e| panic!("L3: {e}"));
}

/// `<n x float>`'s LLVM type, or `float` for one lane.
fn float_ty(n: u32) -> String {
    match n {
        1 => "float".into(),
        _ => format!("<{n} x float>"),
    }
}

/// MSL's name of `n` floats.
fn float_name(n: u32) -> String {
    match n {
        1 => "float".into(),
        _ => format!("float{n}"),
    }
}

/// A vertex function `vs` writing `float<n>` `(1, 2, ...)` to `user(locn0)` beside its position,
/// its module stating `agx.allow_mismatched_component_counts` as `flag` (nothing for `None`).
fn vertex_text(n: u32, flag: Option<u32>) -> String {
    let ty = float_ty(n);
    let value = match n {
        1 => "1.0".to_owned(),
        _ => {
            let lanes: Vec<String> = (1..=n).map(|i| format!("float {i}.0")).collect();
            format!("<{}>", lanes.join(", "))
        }
    };
    let flags = match flag {
        Some(v) => format!(
            "!llvm.module.flags = !{{!9}}\n\
             !9 = !{{i32 7, !\"agx.allow_mismatched_component_counts\", i32 {v}}}\n"
        ),
        None => String::new(),
    };
    format!(
        "target triple = \"air64-apple-macosx14.0.0\"\n\
         define <{{ <4 x float>, {ty} }}> @vs() {{\n\
         \x20 %p = insertvalue <{{ <4 x float>, {ty} }}> undef, <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, 0\n\
         \x20 %o = insertvalue <{{ <4 x float>, {ty} }}> %p, {ty} {value}, 1\n\
         \x20 ret <{{ <4 x float>, {ty} }}> %o\n\
         }}\n\
         {flags}\
         !air.vertex = !{{!0}}\n\
         !0 = !{{ptr @vs, !1, !4}}\n\
         !1 = !{{!2, !3}}\n\
         !2 = !{{!\"air.position\", !\"air.arg_type_name\", !\"float4\", !\"air.arg_name\", !\"position\"}}\n\
         !3 = !{{!\"air.vertex_output\", !\"user(locn0)\", !\"air.arg_type_name\", !\"{name}\", !\"air.arg_name\", !\"v\"}}\n\
         !4 = !{{}}\n",
        name = float_name(n),
    )
}

/// A fragment function `fs` reading `float<n>` from `user(locn0)` (perspective, center) and
/// writing its first lane to color 0's red.
fn fragment_text(n: u32) -> String {
    let ty = float_ty(n);
    let first = match n {
        1 => "  %x = fadd float %v, 0.0\n".to_owned(),
        _ => format!("  %x = extractelement {ty} %v, i32 0\n"),
    };
    format!(
        "target triple = \"air64-apple-macosx14.0.0\"\n\
         define <4 x float> @fs({ty} %v) {{\n\
         {first}\
         \x20 %c = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %x, i32 0\n\
         \x20 ret <4 x float> %c\n\
         }}\n\
         !air.fragment = !{{!0}}\n\
         !0 = !{{ptr @fs, !1, !3}}\n\
         !1 = !{{!2}}\n\
         !2 = !{{!\"air.render_target\", i32 0, i32 0, !\"air.arg_type_name\", !\"float4\", !\"air.arg_name\", !\"color\"}}\n\
         !3 = !{{!4}}\n\
         !4 = !{{i32 0, !\"air.fragment_input\", !\"user(locn0)\", !\"air.center\", !\"air.perspective\", !\"air.arg_type_name\", !\"{name}\", !\"air.arg_name\", !\"v\"}}\n",
        name = float_name(n),
    )
}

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

/// A vertex function whose module states the agx flag as 1 carries it to its stage interface
/// (`StageIo::mismatched_component_counts`); one stating 0 or nothing, and a fragment function,
/// do not. Behind the flagged one, a render pipeline whose fragment function reads the varying at
/// another component count, wider or narrower, is this translator's gap
/// (`Unsupported{UnmatchedVarying, NotImplemented}`): Metal makes it. Behind the others it is
/// Metal's link error (`NotRepresentable`), and at the same count it links.
#[test]
fn the_agx_flag_makes_a_component_count_mismatch_our_gap() {
    let p = profile("lavapipe").expect("profile");
    let mut r = RenderLinkInputs::new();
    r.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
    let fs_inputs = fragment_inputs(&r, &p);
    let render = LinkInputs::Render(Box::new(r));
    let gap: Error = Unsupported::not_implemented(Feature::UnmatchedVarying).into();
    let link_error: Error = Unsupported::not_representable(Feature::UnmatchedVarying).into();
    for (written, read) in [(4, 2), (2, 4)] {
        let Some(fs) = assemble(&fragment_text(read)) else {
            return;
        };
        let fs = compile_with(&fs, "fs", &p, &fs_inputs).unwrap_or_else(|e| panic!("fs: {e}"));
        assert!(!fs.interface.io.mismatched_component_counts);
        for flag in [Some(1), Some(0), None] {
            let Some(vs) = assemble(&vertex_text(written, flag)) else {
                return;
            };
            let vs = compile(&vs, "vs", &p).unwrap_or_else(|e| panic!("vs {flag:?}: {e}"));
            let flagged = flag == Some(1);
            assert_eq!(
                vs.interface.io.mismatched_component_counts, flagged,
                "{flag:?}"
            );
            let expected = if flagged { &gap } else { &link_error };
            assert_eq!(
                link(&[&vs, &fs], &render, &p).err().as_ref(),
                Some(expected),
                "float{written} written, float{read} read, flag {flag:?}"
            );
            // The same count links, flag or not.
            let Some(same) = assemble(&vertex_text(read, flag)) else {
                return;
            };
            let same = compile(&same, "vs", &p).unwrap_or_else(|e| panic!("vs: {e}"));
            link(&[&same, &fs], &render, &p)
                .unwrap_or_else(|e| panic!("float{read} both sides, flag {flag:?}: {e}"));
        }
    }
}
