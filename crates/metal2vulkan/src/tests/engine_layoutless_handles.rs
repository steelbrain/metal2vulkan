//! A buffer argument whose metadata states no layout (`ParamRole::Buffer`: a `void *` buffer the
//! function reads as a struct of textures and samplers, `memory::handles::plain_keys`) against its
//! typed twin, an argument buffer of the same struct making the same accesses: the owned fixtures
//! `engine/ubh_untyped_buffer_handles` (`ubh_sampled`, `ubh_storage`) and `engine/ubh_typed_handles`
//! (`ubh_typed_sampled`, `ubh_typed_storage`).
//!
//! On every committed identity profile, with its buffer arguments reached at their device
//! addresses (each access checked in the shader) and through the bound-buffer form where the
//! profile answers its query, and with the constant-buffer form where the profile binds a kernel's
//! constant-space arguments so:
//! - where the twin compiles, the untyped entry compiles, passes L3, and lowers every access to the
//!   same image instruction on the same set-1 arrays as the twin, in the same order (a sample, a
//!   fetch, a read, a write). How each handle's 8 bytes are read differs, through the buffer
//!   argument's own form, not the argument buffer's address, and so does a size or level query: no
//!   metadata says which access the texture there has, so the untyped entry asks the array of each;
//! - where the twin refuses (a device whose heap array lacks a storage read without a format), the
//!   untyped entry refuses with the same feature and cause;
//! - the resource facts of the two stage interfaces agree: texture writes, the resources reached
//!   through no bound slot, the numbered samplers and the float images.
//!
//! No GPU is used.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use super::engine_word_phases::{bound_identity_profiles, identity_profiles};
use crate::device::profile::DeviceProfile;
use crate::error::Error;
use crate::library::FunctionArtifact;
use crate::lower::select::LowerInputs;
use crate::pipeline::testing::{
    compile_with, engine_dir, engine_fixture, link_and_validate, llvm_assemble_text,
};
use crate::spirv_binary::{parse_bytes, Operand};
use crate::spv::{Decoration, Op};

/// The untyped entries and their typed twins.
const PAIRS: [(&str, &str); 2] = [
    ("ubh_sampled", "ubh_typed_sampled"),
    ("ubh_storage", "ubh_typed_storage"),
];

/// The image instructions of `words` in module order, each with the set-1 bindings its operands
/// reach through loads, access chains, sampled images and image extractions: what an access
/// lowers to, and which heap array it reads.
pub(super) fn image_accesses(words: &[u32]) -> Vec<(Op, BTreeSet<(u32, u32)>)> {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let module = parse_bytes(&bytes).expect("parse");
    let mut set = BTreeMap::new();
    let mut binding = BTreeMap::new();
    for i in &module.instructions {
        if let (Op::Decorate, [Operand::IdRef(id), Operand::Word(d), Operand::Word(n), ..]) =
            (i.opcode, i.operands.as_slice())
        {
            if *d == Decoration::DescriptorSet as u32 {
                set.insert(*id, *n);
            } else if *d == Decoration::Binding as u32 {
                binding.insert(*id, *n);
            }
        }
    }
    let mut reached: BTreeMap<u32, BTreeSet<(u32, u32)>> = BTreeMap::new();
    for (id, s) in &set {
        if let Some(b) = binding.get(id) {
            reached.insert(*id, BTreeSet::from([(*s, *b)]));
        }
    }
    let operands = |i: &crate::spirv_binary::Instruction,
                    reached: &BTreeMap<u32, BTreeSet<(u32, u32)>>| {
        (i.operands.iter())
            .filter_map(|o| match o {
                Operand::IdRef(id) => reached.get(id),
                _ => None,
            })
            .flatten()
            .copied()
            .filter(|(s, _)| *s == 1)
            .collect::<BTreeSet<_>>()
    };
    let mut accesses = Vec::new();
    for i in &module.instructions {
        match i.opcode {
            Op::Load | Op::AccessChain | Op::InBoundsAccessChain | Op::CopyObject | Op::Image => {
                if let Some(id) = i.result_id {
                    let from = operands(i, &reached);
                    if !from.is_empty() {
                        reached.insert(id, from);
                    }
                }
                if i.opcode == Op::Image {
                    accesses.push((i.opcode, operands(i, &reached)));
                }
            }
            Op::SampledImage
            | Op::ImageSampleExplicitLod
            | Op::ImageSampleImplicitLod
            | Op::ImageFetch
            | Op::ImageRead
            | Op::ImageWrite
            | Op::ImageGather
            | Op::ImageQuerySizeLod
            | Op::ImageQuerySize
            | Op::ImageQueryLevels => {
                let from = operands(i, &reached);
                if let Some(id) = i.result_id {
                    reached.insert(id, from.clone());
                }
                accesses.push((i.opcode, from));
            }
            _ => {}
        }
    }
    accesses
}

/// Whether `op` asks an image its size or its levels.
fn asks(op: Op) -> bool {
    matches!(
        op,
        Op::ImageQuerySize | Op::ImageQuerySizeLod | Op::ImageQueryLevels
    )
}

/// The resource facts of `a`'s stage interface that the two forms share.
fn facts(a: &FunctionArtifact) -> String {
    let i = &a.interface;
    format!(
        "reads_unbound {} writes_unbound {} unbound_storage {} unbound_texture_writes {} \
         unbound_handles {} samplers {:?} float_images {}",
        i.reads_unbound_resources,
        i.writes_unbound_resources,
        i.unbound_storage_textures,
        i.writes_unbound_textures,
        i.reaches_unbound_handles,
        i.numbered_samplers,
        i.handle_float_images
    )
}

/// A refusal without where it met its structure.
fn refusal(e: &Error) -> String {
    let text = e.to_string();
    text.split(" at function ")
        .next()
        .unwrap_or(&text)
        .to_string()
}

/// The runs: identity profiles without the bound-buffer form, then with it, then with the
/// constant-buffer form on those that bind a kernel's constant-space arguments so.
fn runs() -> Vec<(String, DeviceProfile, LowerInputs)> {
    let mut runs: Vec<_> = (identity_profiles().into_iter())
        .map(|(stem, p)| (format!("{stem} (addresses)"), p, LowerInputs::new()))
        .collect();
    for (stem, p) in bound_identity_profiles() {
        if p.binds_constant_buffers() {
            let mut inputs = LowerInputs::new();
            inputs.uniform_constant_buffers = true;
            runs.push((format!("{stem} (constant buffers)"), p.clone(), inputs));
        }
        runs.push((format!("{stem} (bound)"), p, LowerInputs::new()));
    }
    runs
}

#[test]
fn an_untyped_buffer_s_handles_lower_as_its_typed_twin_s() {
    let (untyped, typed) = (
        engine_fixture("ubh_untyped_buffer_handles"),
        engine_fixture("ubh_typed_handles"),
    );
    let mut compared = 0;
    let mut refused = 0;
    for (run, p, inputs) in runs() {
        for (entry, twin) in PAIRS {
            let what = format!("{entry} on {run}");
            let a = compile_with(&untyped, entry, &p, &inputs);
            let b = compile_with(&typed, twin, &p, &inputs);
            match (a, b) {
                (Ok(a), Ok(b)) => {
                    let (_, aw) =
                        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
                    let (_, bw) =
                        link_and_validate(&b, &p).unwrap_or_else(|e| panic!("{twin}: {e}"));
                    let (ai, bi) = (image_accesses(&aw), image_accesses(&bw));
                    assert!(!bi.is_empty(), "{twin} on {run}: no image instruction");
                    let told = |x: &[(Op, BTreeSet<(u32, u32)>)]| -> Vec<_> {
                        x.iter().filter(|(op, _)| !asks(*op)).cloned().collect()
                    };
                    assert_eq!(
                        told(&ai),
                        told(&bi),
                        "{what}: the image instructions differ from {twin}'s"
                    );
                    let asked = |x: &[(Op, BTreeSet<(u32, u32)>)]| -> BTreeSet<_> {
                        (x.iter().filter(|(op, of)| asks(*op) && of.len() == 1))
                            .flat_map(|(_, of)| of.clone())
                            .collect()
                    };
                    let (ai, bi) = (asked(&ai), asked(&bi));
                    assert!(
                        ai.is_superset(&bi) && ai.len() > bi.len(),
                        "{what}: asks {ai:?}, {twin} {bi:?}"
                    );
                    assert_eq!(facts(&a), facts(&b), "{what}: the interface facts differ");
                    compared += 1;
                }
                (Err(a), Err(b)) => {
                    assert_eq!(
                        refusal(&a),
                        refusal(&b),
                        "{what}: refused otherwise than {twin}"
                    );
                    refused += 1;
                }
                (Ok(_), Err(b)) => panic!("{what} compiled, {twin} refused: {b}"),
                (Err(a), Ok(_)) => panic!("{what} refused, {twin} compiled: {a}"),
            }
        }
    }
    eprintln!("compared {compared}, refused alike {refused}");
    // Every profile compiles the sampled pair; runtime-floor refuses the storage pair alike.
    assert!(
        compared > 0 && refused > 0,
        "compared {compared}, refused {refused}"
    );
}

/// A plain buffer's texture handle that a defined helper hands back in an aggregate, against the
/// direct load it comes from (`ubh_sampled`'s texture, at offset 0 of its plain buffer). The
/// translator inlines the helper, and the handle reaches its operations through the `phi` the
/// inlined return leaves: `memory::provenance`'s resolver follows it along the member's path, for
/// provenance itself and for `memory::handles`' heap groups and plain-buffer offsets alike. On
/// every committed identity profile and form ([`runs`]):
/// - the handle in a three-member pack beside the buffer's own pointer and a float, or in a pack
///   of one member: compiles, passes L3, and lowers every access as the direct load does;
/// - the handle in one of two packs a helper returns from two branches or a `select` chooses (the
///   buffer's handles at offsets 0 and 16): compiles, passes L3, and lowers every access as the
///   direct load does;
/// - `engine/ubh_returned_pack` (Metal's own form: the pack returned by value, its sampler loaded
///   through the packed pointer at offset 8): compiles and passes L3;
/// - its typed twin, `engine/ubh_typed_returned_pack` (the same pack over an argument buffer whose
///   metadata states its layout, its texture member at offset 0 and its sampler at 8): compiles
///   and passes L3.
///
/// The kept refusals:
/// - the handle read out of an aggregate loaded from the buffer: `Lowering(Arith)`, refused at the
///   load (`PointerAggregateLoad`), which the arith family follows no member of
///   (`lower::arith::aggregate`);
/// - the handle in one of two packs whose other texture is made from an integer, merged by a
///   `select` or by a helper's two returns: `Lowering(Access)`, `HandleUse`.
#[test]
fn a_handle_a_helper_returns_in_an_aggregate_lowers_as_its_load() {
    let direct = engine_fixture("ubh_untyped_buffer_handles");
    let metal = engine_fixture("ubh_returned_pack");
    let typed = engine_fixture("ubh_typed_returned_pack");
    let module = std::fs::read_to_string(engine_dir().join("ubh_untyped_buffer_handles.ll"))
        .expect("fixture");
    const PACK: &str = "{ ptr addrspace(1), { ptr addrspace(2) }, float }";
    const ONE: &str = "{ ptr addrspace(1) }";
    let triple = "target triple = \"air64_v28-apple-macosx26.0.0\"\n";
    let pack_fn = format!("define internal {PACK} @pack(ptr addrspace(1) %t, ptr addrspace(2) %b, float %f) {{\n  %scaled = fmul float %f, 2.000000e+00\n  %a0 = insertvalue {PACK} undef, ptr addrspace(1) %t, 0\n  %a1 = insertvalue {PACK} %a0, ptr addrspace(2) %b, 1, 0\n  %a2 = insertvalue {PACK} %a1, float %scaled, 2\n  ret {PACK} %a2\n}}\n");
    let one_fn = format!("define internal {ONE} @one(ptr addrspace(1) %t) {{\n  %a0 = insertvalue {ONE} undef, ptr addrspace(1) %t, 0\n  ret {ONE} %a0\n}}\n");
    let pick_fn = format!("define internal {PACK} @pick(i1 %c, ptr addrspace(1) %t, ptr addrspace(1) %u, ptr addrspace(2) %b) {{\n  br i1 %c, label %first, label %second\n\nfirst:\n  %f0 = insertvalue {PACK} undef, ptr addrspace(1) %t, 0\n  %f1 = insertvalue {PACK} %f0, ptr addrspace(2) %b, 1, 0\n  %f2 = insertvalue {PACK} %f1, float 2.000000e+00, 2\n  ret {PACK} %f2\n\nsecond:\n  %s0 = insertvalue {PACK} undef, ptr addrspace(1) %u, 0\n  %s1 = insertvalue {PACK} %s0, ptr addrspace(2) %b, 1, 0\n  %s2 = insertvalue {PACK} %s1, float 6.000000e+00, 2\n  ret {PACK} %s2\n}}\n");
    let texture_line = "  %7 = load ptr addrspace(1), ptr addrspace(2) %6, align 8, !tbaa !40, !alias.scope !35, !noalias !38\n";
    // `ubh_sampled` with `helper` defined and its texture's load replaced by `lines`.
    let texture = |helper: &str, lines: &str| {
        assert_eq!(module.matches(texture_line).count(), 1);
        module
            .replacen(triple, &format!("{triple}\n{helper}"), 1)
            .replacen(texture_line, lines, 1)
    };
    let word = "  %word = load ptr addrspace(1), ptr addrspace(2) %0, align 8\n";
    // A second handle of the buffer at offset 16, and a flag it holds at offset 24.
    let second = "  %at16 = getelementptr inbounds i8, ptr addrspace(2) %0, i64 16\n  %word2 = load ptr addrspace(1), ptr addrspace(2) %at16, align 8\n  %at24 = getelementptr inbounds i8, ptr addrspace(2) %0, i64 24\n  %flag = load i32, ptr addrspace(2) %at24, align 4\n  %which = icmp eq i32 %flag, 0\n";
    // A texture made from an integer the buffer holds at offset 32.
    let made = "  %at32 = getelementptr inbounds i8, ptr addrspace(2) %0, i64 32\n  %bits = load i64, ptr addrspace(2) %at32, align 8\n  %more = add i64 %bits, 1\n  %made = inttoptr i64 %more to ptr addrspace(1)\n";
    let packs = format!("  %p1 = call {PACK} @pack(ptr addrspace(1) %word, ptr addrspace(2) %0, float 1.000000e+00)\n  %p2 = call {PACK} @pack(ptr addrspace(1) %word2, ptr addrspace(2) %0, float 3.000000e+00)\n");
    let as_load = "lowers as the load";
    let compiled = "compiled";
    let arith_load = "refused Lowering(Arith) Some(Arith(PointerAggregateLoad))";
    let handle_use = "refused Lowering(Access) Some(Access(HandleUse))";
    let forms = [
        (
            "the handle in a three-member pack",
            texture(
                &pack_fn,
                &format!("{word}  %pack = call {PACK} @pack(ptr addrspace(1) %word, ptr addrspace(2) %0, float 1.000000e+00)\n  %7 = extractvalue {PACK} %pack, 0\n"),
            ),
            as_load,
        ),
        (
            "the handle in a pack of one member",
            texture(
                &one_fn,
                &format!("{word}  %single = call {ONE} @one(ptr addrspace(1) %word)\n  %7 = extractvalue {ONE} %single, 0\n"),
            ),
            as_load,
        ),
        (
            "the handle in one of two packs returned",
            texture(
                &pick_fn,
                &format!("{word}{second}  %picked = call {PACK} @pick(i1 %which, ptr addrspace(1) %word, ptr addrspace(1) %word2, ptr addrspace(2) %0)\n  %7 = extractvalue {PACK} %picked, 0\n"),
            ),
            as_load,
        ),
        (
            "the handle in a loaded aggregate",
            texture(
                "",
                "  %agg = load { ptr addrspace(1), float }, ptr addrspace(2) %0, align 8\n  %7 = extractvalue { ptr addrspace(1), float } %agg, 0\n",
            ),
            arith_load,
        ),
        (
            "the handle in a select of two packs",
            texture(
                &pack_fn,
                &format!("{word}{second}{packs}  %pp = select i1 %which, {PACK} %p1, {PACK} %p2\n  %7 = extractvalue {PACK} %pp, 0\n"),
            ),
            as_load,
        ),
        (
            "a select of a pack and a pack holding an integer's texture",
            texture(
                &pack_fn,
                &format!("{word}{second}{made}  %p1 = call {PACK} @pack(ptr addrspace(1) %word, ptr addrspace(2) %0, float 1.000000e+00)\n  %p2 = insertvalue {PACK} %p1, ptr addrspace(1) %made, 0\n  %pp = select i1 %which, {PACK} %p1, {PACK} %p2\n  %7 = extractvalue {PACK} %pp, 0\n"),
            ),
            handle_use,
        ),
        (
            "two packs returned, one holding an integer's texture",
            texture(
                &pick_fn,
                &format!("{word}{second}{made}  %picked = call {PACK} @pick(i1 %which, ptr addrspace(1) %word, ptr addrspace(1) %made, ptr addrspace(2) %0)\n  %7 = extractvalue {PACK} %picked, 0\n"),
            ),
            handle_use,
        ),
    ];
    let mut bitcode = Vec::new();
    for (_, text, _) in &forms {
        bitcode.push(llvm_assemble_text(text));
    }
    let mut seen = Vec::new();
    let mut want = Vec::new();
    for (run, p, inputs) in runs() {
        let load = compile_with(&direct, "ubh_sampled", &p, &inputs)
            .unwrap_or_else(|e| panic!("ubh_sampled on {run}: {e}"));
        let (_, load_words) =
            link_and_validate(&load, &p).unwrap_or_else(|e| panic!("ubh_sampled on {run}: {e}"));
        let load_accesses = image_accesses(&load_words);
        let outcome = |a: Result<Arc<FunctionArtifact>, Error>, what: &str| match a {
            Ok(a) => {
                let (_, words) =
                    link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
                if image_accesses(&words) == load_accesses {
                    as_load.to_string()
                } else {
                    compiled.to_string()
                }
            }
            Err(Error::Unsupported(u)) => format!("refused {:?} {:?}", u.feature, u.cause),
            Err(other) => format!("failed {other}"),
        };
        for ((name, _, expected), b) in forms.iter().zip(&bitcode) {
            let what = format!("{name} on {run}");
            seen.push((
                what.clone(),
                outcome(compile_with(b, "ubh_sampled", &p, &inputs), &what),
            ));
            want.push((what, expected.to_string()));
        }
        // Metal's forms sample, read and query one texture as `ubh_sampled` does, through other
        // operations: each compiles, whatever its instructions.
        for (b, entry) in [
            (&metal, "ubh_returned_sampled"),
            (&typed, "ubh_typed_returned_sampled"),
        ] {
            let what = format!("{entry} on {run}");
            let got = outcome(compile_with(b, entry, &p, &inputs), &what);
            let got = if got == as_load {
                compiled.to_string()
            } else {
                got
            };
            seen.push((what.clone(), got));
            want.push((what, compiled.to_string()));
        }
    }
    assert_eq!(seen, want);
}
