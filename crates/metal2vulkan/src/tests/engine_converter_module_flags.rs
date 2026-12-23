//! A module with the `agx.*` and `irc.*` module flags decodes and compiles on one profile, and
//! `agx.allow_mismatched_component_counts` reaches the link of a render pipeline.
//!
//! The owned fixture `kernel_converter_module_flags` carries `agx.allow_mismatched_component_counts`
//! and `irc.version_major`, `_minor` and `_patch` in `llvm.module.flags`, the flags seen in modules
//! Apple's Metal shader converter wrote. This test compiles, links and validates it on
//! `nvidia-rtx50-linux` alone; `public_fixtures_engine` validates it, and its row in
//! `tests/golden_hashes.tsv` holds its module, on every committed profile. The render pipelines are written
//! here as text: a vertex function writing `user(locn1)` and then `user(locn0)` at some component
//! count of a class, with or without the agx flag, and a fragment function reading `user(locn0)`
//! at some count under an interpolation. `llvm-as` assembles each; a missing tool skips visibly.

use crate::budget::Budget;
use crate::device::Device;
use crate::error::{Cause, Error, Feature, Needs, Unsupported, VaryingCause};
use crate::library::{FunctionArtifact, Library};
use crate::metal::PixelFormat;
use crate::pipeline::descriptor::{
    ColorAttachmentDescriptor, FunctionDescriptor, RenderPipelineDescriptor, StageSource,
};
use crate::pipeline::link::{link, LinkInputs, RenderLinkInputs};
use crate::pipeline::relocate::relocate;
use crate::pipeline::sym::{Symbol, VaryingKey};
use crate::pipeline::testing::{
    compile, compile_with, description, fixtures_dir, fragment_inputs, link_and_validate,
    llvm_assemble, llvm_assemble_text, profile, AssembleError,
};
use crate::spirv::testing::check_words_valid;
use crate::spirv_binary::{parse_bytes, Operand};
use crate::spv::{Decoration, Op, StorageClass};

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

/// A varying's class: its AIR scalar, MSL scalar, and how the fragment function makes its first
/// lane a `float`.
#[derive(Clone, Copy, Debug)]
enum Class {
    Float,
    Uint,
    Int,
}

impl Class {
    fn llvm(self) -> &'static str {
        match self {
            Class::Float => "float",
            Class::Uint | Class::Int => "i32",
        }
    }

    fn msl(self) -> &'static str {
        match self {
            Class::Float => "float",
            Class::Uint => "uint",
            Class::Int => "int",
        }
    }

    /// Lane `i`'s value, an LLVM literal.
    fn value(self, i: u32) -> String {
        match self {
            Class::Float => format!("{}.0", 10 * (i + 1)),
            Class::Uint => format!("{}", 11 * (i + 1)),
            Class::Int => format!("-{}", 11 * (i + 1)),
        }
    }

    /// `n` lanes from lane `from` on, an LLVM constant of `n` lanes of the class.
    fn constant(self, from: u32, n: u32) -> String {
        match n {
            1 => self.value(from),
            _ => {
                let lanes: Vec<String> = (from..from + n)
                    .map(|i| format!("{} {}", self.llvm(), self.value(i)))
                    .collect();
                format!("<{}>", lanes.join(", "))
            }
        }
    }

    /// The instruction making `%x`, the first lane `%l` as a `float`.
    fn to_float(self) -> &'static str {
        match self {
            Class::Float => "  %x = fadd float %l, 0.0\n",
            Class::Uint => "  %x = uitofp i32 %l to float\n",
            Class::Int => "  %x = sitofp i32 %l to float\n",
        }
    }
}

/// `n` lanes of `c`'s LLVM type.
fn llvm_ty(c: Class, n: u32) -> String {
    match n {
        1 => c.llvm().to_owned(),
        _ => format!("<{n} x {}>", c.llvm()),
    }
}

/// MSL's name of `n` lanes of `c`.
fn msl_ty(c: Class, n: u32) -> String {
    match n {
        1 => c.msl().to_owned(),
        _ => format!("{}{n}", c.msl()),
    }
}

/// A vertex function `vs` writing its position, `user(locn1)` (four lanes of `c`) and then
/// `user(locn0)` (`n` lanes of `c`), its module stating `agx.allow_mismatched_component_counts`
/// as `flag` (nothing for `None`).
fn vertex_text(c: Class, n: u32, flag: Option<u32>) -> String {
    let (ty, wide) = (llvm_ty(c, n), llvm_ty(c, 4));
    let (value, other) = (c.constant(0, n), c.constant(4, 4));
    let out = format!("<{{ <4 x float>, {wide}, {ty} }}>");
    let flags = match flag {
        Some(v) => format!(
            "!llvm.module.flags = !{{!9}}\n\
             !9 = !{{i32 7, !\"agx.allow_mismatched_component_counts\", i32 {v}}}\n"
        ),
        None => String::new(),
    };
    format!(
        "target triple = \"air64-apple-macosx14.0.0\"\n\
         define {out} @vs() {{\n\
         \x20 %p = insertvalue {out} undef, <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, 0\n\
         \x20 %w = insertvalue {out} %p, {wide} {other}, 1\n\
         \x20 %o = insertvalue {out} %w, {ty} {value}, 2\n\
         \x20 ret {out} %o\n\
         }}\n\
         {flags}\
         !air.vertex = !{{!0}}\n\
         !0 = !{{ptr @vs, !1, !5}}\n\
         !1 = !{{!2, !3, !4}}\n\
         !2 = !{{!\"air.position\", !\"air.arg_type_name\", !\"float4\", !\"air.arg_name\", !\"position\"}}\n\
         !3 = !{{!\"air.vertex_output\", !\"user(locn1)\", !\"air.arg_type_name\", !\"{wide_name}\", !\"air.arg_name\", !\"w\"}}\n\
         !4 = !{{!\"air.vertex_output\", !\"user(locn0)\", !\"air.arg_type_name\", !\"{name}\", !\"air.arg_name\", !\"v\"}}\n\
         !5 = !{{}}\n",
        wide_name = msl_ty(c, 4),
        name = msl_ty(c, n),
    )
}

/// An interpolation's AIR qualifiers.
const PERSPECTIVE: &str = "!\"air.center\", !\"air.perspective\"";
const NO_PERSPECTIVE: &str = "!\"air.center\", !\"air.no_perspective\"";
const FLAT: &str = "!\"air.flat\"";

/// A fragment function `fs` reading `n` lanes of `c` from `user(locn0)` under `interpolation`
/// and writing its first lane, as a `float`, to color 0's red.
fn fragment_text(c: Class, n: u32, interpolation: &str) -> String {
    let ty = llvm_ty(c, n);
    let first = match (n, c) {
        (1, Class::Float) => "  %l = fadd float %v, 0.0\n".to_owned(),
        (1, _) => "  %l = add i32 %v, 0\n".to_owned(),
        _ => format!("  %l = extractelement {ty} %v, i32 0\n"),
    };
    format!(
        "target triple = \"air64-apple-macosx14.0.0\"\n\
         define <4 x float> @fs({ty} %v) {{\n\
         {first}\
         {to_float}\
         \x20 %c = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %x, i32 0\n\
         \x20 ret <4 x float> %c\n\
         }}\n\
         !air.fragment = !{{!0}}\n\
         !0 = !{{ptr @fs, !1, !3}}\n\
         !1 = !{{!2}}\n\
         !2 = !{{!\"air.render_target\", i32 0, i32 0, !\"air.arg_type_name\", !\"float4\", !\"air.arg_name\", !\"color\"}}\n\
         !3 = !{{!4}}\n\
         !4 = !{{i32 0, !\"air.fragment_input\", !\"user(locn0)\", {interpolation}, !\"air.arg_type_name\", !\"{name}\", !\"air.arg_name\", !\"v\"}}\n",
        to_float = c.to_float(),
        name = msl_ty(c, n),
    )
}

/// `Unsupported{UnmatchedVarying}` needing `needs`, naming the difference these pipelines have
/// alone: the component count.
fn unmatched(needs: Needs) -> Error {
    Unsupported {
        needs,
        cause: Some(Cause::UnmatchedVarying(VaryingCause::ComponentCount)),
        ..Unsupported::not_representable(Feature::UnmatchedVarying)
    }
    .into()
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

/// The render pipeline the tests link: one `RGBA8Unorm` attachment, and the lowering inputs its
/// fragment function compiles under.
fn pipeline(
    p: &crate::device::DeviceProfile,
) -> (LinkInputs, crate::pipeline::lower_inputs::LoweringInputs) {
    let mut r = RenderLinkInputs::new();
    r.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
    let inputs = fragment_inputs(&r, p);
    (LinkInputs::Render(Box::new(r)), inputs)
}

/// The relocated `Location` literal of `key` in `a`'s words.
fn location(a: &FunctionArtifact, words: &[u32], key: &VaryingKey) -> u32 {
    let at = (a.module.relocs.iter())
        .find(|(s, _)| *s == Symbol::Location(key.clone()))
        .map(|(_, at)| *at)
        .unwrap_or_else(|| panic!("no Location reloc for {key:?}"));
    words[at as usize]
}

/// A vertex function whose module states the agx flag as 1 carries it to its stage interface
/// (`StageIo::mismatched_component_counts`); one stating 0 or nothing, and a fragment function,
/// do not. Without it, a fragment function reading the varying at another component count, wider
/// or narrower, is Metal's link error (`NotRepresentable`); behind it a wider one, linked from
/// stages compiled alone, is this translator's gap (`Unsupported{UnmatchedVarying,
/// NotImplemented}`): only a render pipeline's compile declares the output at the input's count.
/// At the same count it links, flag or not.
#[test]
fn the_agx_flag_reaches_link_and_a_wider_input_is_our_gap() {
    let p = profile("lavapipe").expect("profile");
    let (render, fs_inputs) = pipeline(&p);
    let gap = unmatched(Needs::NotImplemented);
    let link_error = unmatched(Needs::NotRepresentable);
    for (written, read) in [(4, 2), (2, 4)] {
        let Some(fs) = assemble(&fragment_text(Class::Float, read, PERSPECTIVE)) else {
            return;
        };
        let fs = compile_with(&fs, "fs", &p, &fs_inputs).unwrap_or_else(|e| panic!("fs: {e}"));
        assert!(!fs.interface.io.mismatched_component_counts);
        for flag in [Some(1), Some(0), None] {
            let Some(vs) = assemble(&vertex_text(Class::Float, written, flag)) else {
                return;
            };
            let vs = compile(&vs, "vs", &p).unwrap_or_else(|e| panic!("vs {flag:?}: {e}"));
            let flagged = flag == Some(1);
            assert_eq!(
                vs.interface.io.mismatched_component_counts, flagged,
                "{flag:?}"
            );
            let r = link(&[&vs, &fs], &render, &p);
            let case = format!("float{written} written, float{read} read, flag {flag:?}");
            match (flagged, read < written) {
                (true, true) => {
                    r.unwrap_or_else(|e| panic!("{case}: {e}"));
                }
                (true, false) => assert_eq!(r.err().as_ref(), Some(&gap), "{case}"),
                (false, _) => assert_eq!(r.err().as_ref(), Some(&link_error), "{case}"),
            }
            let Some(same) = assemble(&vertex_text(Class::Float, read, flag)) else {
                return;
            };
            let same = compile(&same, "vs", &p).unwrap_or_else(|e| panic!("vs: {e}"));
            link(&[&same, &fs], &render, &p)
                .unwrap_or_else(|e| panic!("float{read} both sides, flag {flag:?}: {e}"));
        }
    }
}

/// Behind a vertex function whose module states the agx flag as 1, a fragment input narrower
/// than its vertex output (Metal reads the output's first lanes) takes the output's location at
/// component 0, which Vulkan matches under `maintenance4`: for `float` under perspective,
/// no-perspective and flat interpolation and for `uint` and `int` flat, a vector or a scalar read
/// from a wider vector. Both relocated modules pass L3 (`spirv-val` under the profile's settings,
/// `maintenance4` among them), and the input's `Location` is the output's, before `user(locn1)`,
/// which no input reads.
#[test]
fn behind_the_agx_flag_a_narrower_input_links_at_its_output() {
    let p = profile("lavapipe").expect("profile");
    let (render, fs_inputs) = pipeline(&p);
    let key = VaryingKey::user(b"user(locn0)");
    let cases = [
        (Class::Float, PERSPECTIVE),
        (Class::Float, NO_PERSPECTIVE),
        (Class::Float, FLAT),
        (Class::Uint, FLAT),
        (Class::Int, FLAT),
    ];
    for (c, interpolation) in cases {
        for (written, read) in [(4, 2), (4, 1), (3, 2)] {
            let case = format!("{c:?} {interpolation}: {written} written, {read} read");
            let (Some(vs), Some(fs)) = (
                assemble(&vertex_text(c, written, Some(1))),
                assemble(&fragment_text(c, read, interpolation)),
            ) else {
                return;
            };
            let vs = compile(&vs, "vs", &p).unwrap_or_else(|e| panic!("{case}: vs: {e}"));
            let fs = compile_with(&fs, "fs", &p, &fs_inputs)
                .unwrap_or_else(|e| panic!("{case}: fs: {e}"));
            let l = link(&[&vs, &fs], &render, &p).unwrap_or_else(|e| panic!("{case}: {e}"));
            let words: Vec<Vec<u32>> = [&vs, &fs]
                .iter()
                .map(|a| {
                    let words = relocate(a, &l.table).expect("relocate");
                    check_words_valid(&words, &a.requirements, &p)
                        .unwrap_or_else(|e| panic!("{case}: L3: {e}"));
                    words
                })
                .collect();
            let at = location(&vs, &words[0], &key);
            assert_eq!(at, 0, "{case}: before user(locn1)");
            assert_eq!(location(&fs, &words[1], &key), at, "{case}");
        }
    }
}

/// The component count of the `storage` variable decorated `Location` `at` in `words`: its
/// pointee's vector length, 1 for a scalar.
fn located(words: &[u32], storage: StorageClass, at: u32) -> u32 {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let module = parse_bytes(&bytes).expect("parse");
    let def = |id: u32| {
        (module.instructions.iter())
            .find(|i| i.result_id == Some(id))
            .unwrap_or_else(|| panic!("no definition of %{id}"))
    };
    let at_location: Vec<u32> = (module.instructions.iter())
        .filter(|i| i.opcode == Op::Decorate)
        .filter_map(|i| match i.operands.as_slice() {
            [Operand::IdRef(id), Operand::Word(d), Operand::Word(l)]
                if *d == Decoration::Location as u32 && *l == at =>
            {
                Some(*id)
            }
            _ => None,
        })
        .collect();
    let counts: Vec<u32> = (at_location.iter().map(|&id| def(id)))
        .filter(|v| {
            v.opcode == Op::Variable && v.operands.first() == Some(&Operand::Word(storage as u32))
        })
        .map(|v| {
            let pointer = def(v.result_type.expect("a variable's type"));
            let [Operand::Word(_), Operand::IdRef(pointee)] = pointer.operands.as_slice() else {
                panic!("{pointer:?}: no pointer");
            };
            let pointee = def(*pointee);
            match (pointee.opcode, pointee.operands.as_slice()) {
                (Op::TypeVector, [Operand::IdRef(_), Operand::Word(n)]) => *n,
                (Op::TypeFloat | Op::TypeInt, _) => 1,
                _ => panic!("{pointee:?}: no scalar or vector"),
            }
        })
        .collect();
    assert_eq!(counts.len(), 1, "{storage:?} variables at Location {at}");
    counts[0]
}

/// Behind a vertex function whose module states the agx flag as 1, a render pipeline whose
/// fragment function reads a varying wider than the vertex function writes it (Metal makes it,
/// reading values past the output's lanes that it leaves undefined) compiles: the vertex function
/// declares the output at the count the fragment function reads, its own lanes first and a
/// constant 0 in each lane past them (`LoweringInputs::widened_varyings`), for `float` under
/// perspective, no-perspective and flat interpolation and for `uint` and `int` flat. Every stage
/// passes L3, the output and the input at the varying's `Location` (before `user(locn1)`) have the
/// input's count, and the pipeline's key is the one `Device::render_pipeline_key` gives. Behind
/// a module stating 0 it stays Metal's link error.
#[test]
fn behind_the_agx_flag_a_render_pipeline_widens_its_vertex_output() {
    let device = Device::from_queries(description("lavapipe").expect("profile")).expect("device");
    let budget = Budget::standard();
    let link_error = unmatched(Needs::NotRepresentable);
    let cases = [
        (Class::Float, PERSPECTIVE),
        (Class::Float, NO_PERSPECTIVE),
        (Class::Float, FLAT),
        (Class::Uint, FLAT),
        (Class::Int, FLAT),
    ];
    let function = |bc: &[u8], name: &str| {
        let library = Library::from_air(bc).expect("library");
        StageSource::Function(FunctionDescriptor::new(
            library.function(name).expect("function"),
        ))
    };
    for (c, interpolation) in cases {
        for (written, read) in [(1, 2), (1, 4), (2, 3), (2, 4), (3, 4)] {
            let case = format!("{c:?} {interpolation}: {written} written, {read} read");
            let (Some(vs), Some(unflagged), Some(fs)) = (
                assemble(&vertex_text(c, written, Some(1))),
                assemble(&vertex_text(c, written, Some(0))),
                assemble(&fragment_text(c, read, interpolation)),
            ) else {
                return;
            };
            let mut d = RenderPipelineDescriptor::new(function(&vs, "vs"));
            d.fragment = Some(function(&fs, "fs"));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
            let p = (device.compile_render_pipeline(&d, &budget))
                .unwrap_or_else(|e| panic!("{case}: {e}"));
            for m in &p.stages {
                check_words_valid(&m.spirv, &p.requirements, device.profile())
                    .unwrap_or_else(|e| panic!("{case} {:?}: L3: {e}", m.stage));
            }
            let stage = |s: crate::vk::ShaderStage| {
                &(p.stages.iter().find(|m| m.stage == s))
                    .unwrap_or_else(|| panic!("{case}: no {s:?} stage"))
                    .spirv
            };
            let vertex = stage(crate::vk::ShaderStage::VERTEX);
            let fragment = stage(crate::vk::ShaderStage::FRAGMENT);
            assert_eq!(located(vertex, StorageClass::Output, 0), read, "{case}");
            assert_eq!(located(fragment, StorageClass::Input, 0), read, "{case}");
            assert_eq!(zeros_stored(vertex, read), read - written, "{case}");
            let keys = (device.render_pipeline_key(&d, &budget))
                .unwrap_or_else(|e| panic!("{case}: keys: {e}"));
            assert_eq!(keys.pipeline, p.key, "{case}");
            d.vertex = function(&unflagged, "vs");
            let r = device.compile_render_pipeline(&d, &budget);
            assert_eq!(r.err().as_ref(), Some(&link_error), "{case}, flag 0");
        }
    }
}

/// The constant zeros after the first constituent of `words`' composite of `n` lanes the vertex
/// function stores: the lanes it declares past those it writes.
fn zeros_stored(words: &[u32], n: u32) -> u32 {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let module = parse_bytes(&bytes).expect("parse");
    let def = |id: u32| (module.instructions.iter()).find(|i| i.result_id == Some(id));
    let zero = |id: &Operand| match id {
        Operand::IdRef(id) => def(*id).is_some_and(|c| {
            matches!(
                (c.opcode, c.operands.as_slice()),
                (Op::Constant, [Operand::Word(0)]) | (Op::ConstantNull, [])
            )
        }),
        _ => false,
    };
    let lanes = |ty: Option<u32>| {
        ty.and_then(def)
            .map(|t| match (t.opcode, t.operands.as_slice()) {
                (Op::TypeVector, [Operand::IdRef(_), Operand::Word(n)]) => *n,
                _ => 1,
            })
    };
    (module.instructions.iter())
        .filter(|i| i.opcode == Op::CompositeConstruct && lanes(i.result_type) == Some(n))
        .map(|i| i.operands.iter().skip(1).filter(|o| zero(o)).count() as u32)
        .max()
        .unwrap_or(0)
}
