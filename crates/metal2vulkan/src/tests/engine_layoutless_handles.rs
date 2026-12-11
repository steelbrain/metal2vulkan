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
//!   fetch, a read, a write, a size or level query, the barrier of a texture fence). Only how each
//!   handle's 8 bytes are read differs: through the buffer argument's own form, not the argument
//!   buffer's address;
//! - where the twin refuses (a device whose heap array lacks a storage read without a format), the
//!   untyped entry refuses with the same feature and cause;
//! - the resource facts of the two stage interfaces agree: texture writes, the resources reached
//!   through no bound slot, the numbered samplers and the float images.
//!
//! `llvm-as` assembles the fixtures; without it the test skips visibly. No GPU is used.

use std::collections::{BTreeMap, BTreeSet};

use super::engine_word_phases::{bound_identity_profiles, identity_profiles};
use crate::device::profile::DeviceProfile;
use crate::error::Error;
use crate::library::FunctionArtifact;
use crate::lower::select::LowerInputs;
use crate::pipeline::testing::{
    compile_with, engine_dir, link_and_validate, llvm_assemble, AssembleError,
};
use crate::spirv_binary::{parse_bytes, Operand};
use crate::spv::{Decoration, Op};

/// The untyped entries and their typed twins.
const PAIRS: [(&str, &str); 2] = [
    ("ubh_sampled", "ubh_typed_sampled"),
    ("ubh_storage", "ubh_typed_storage"),
];

fn assembled(stem: &str) -> Option<Vec<u8>> {
    match llvm_assemble(&engine_dir().join(format!("{stem}.ll"))) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(e) => panic!("{stem}: {e:?}"),
    }
}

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
            | Op::ImageQueryLevels
            | Op::MemoryBarrier => {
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

/// The resource facts of `a`'s stage interface that the two forms share.
fn facts(a: &FunctionArtifact) -> String {
    let i = &a.interface;
    format!(
        "writes_textures {} reads_unbound {} writes_unbound {} unbound_storage {} \
         unbound_handles {} samplers {:?} float_images {}",
        i.writes_textures,
        i.reads_unbound_resources,
        i.writes_unbound_resources,
        i.unbound_storage_textures,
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
    let (Some(untyped), Some(typed)) = (
        assembled("ubh_untyped_buffer_handles"),
        assembled("ubh_typed_handles"),
    ) else {
        return;
    };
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
                    assert_eq!(
                        ai, bi,
                        "{what}: the image instructions differ from {twin}'s"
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
