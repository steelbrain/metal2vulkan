//! The vector word-phase fixture (`engine/vector_word_phases`) under the identity domains, which
//! reach every buffer through its device address (`lower::access::psb`), as `Device::from_queries`
//! derives each committed profile that has device addresses and 64-bit integers.
//!
//! Metal places a `uint4` or `float4` access at its own address, a multiple of 4 that need not be
//! one of 16, whatever the `align 16` its AIR states (`memory::leaf`'s placement). So no
//! device-address load or store claims more alignment than the translator proves for its address
//! (`MemoryPlan::proven_align`): 4 through `vwp_words`'s `uint` buffers, which Metal binds at any
//! multiple of 4, and 16 through `vwp_vec16`'s `float4` ones. A form that took the AIR's `align`
//! fails here without a GPU. On the CPU interpreter, which traps a physical access whose address
//! its `Aligned` operand does not divide, both kernels answer Metal's words with `vwp_words`'s
//! buffers bound at offsets 0, 4, 8 and 12 (`metal2vulkan_devtools::vector_word_phases`).
//!
//! Plain Metal also runs `vwp_vec16`'s `float4` buffers bound at a multiple of 4 that is not one
//! of 16, each element at its own address. The variant a dispatch so bound runs
//! (`LoweringInputs::word_bound_buffers`) claims and states 4 for those buffers, and answers
//! Metal's words on the interpreter there, where the plain module traps.

use std::collections::{BTreeMap, BTreeSet};

use crate::air::ir::InstKind;
use crate::device::profile::DeviceProfile;
use crate::device::{Device, VkFeature};
use crate::library::FunctionConstantValues;
use crate::lower::dispatch::region_bytes;
use crate::lower::select::LowerInputs;
use crate::pipeline::facts::RuntimeFact;
use crate::pipeline::sym::{PushField, SlotClass, SlotRef, Stage};
use crate::pipeline::testing::{
    compile, compile_kept_with, compile_with, description, engine_dir, link_and_validate,
    llvm_assemble, meter, specialized_entry,
};
use crate::spirv::interp::{run, Buffer, Config, Resources};
use crate::spirv::testing::committed_profiles;
use crate::spirv_binary::{parse_bytes, Operand};
use crate::spv::{Op, StorageClass};
use metal2vulkan_devtools::vector_word_phases::{
    answer, answer_at, inputs, vec16_offsets, FIXTURE, OFFSETS, PACKED, STATED, STATED_FIXTURE,
    THREADS, VEC16, VEC16_AT_WORDS, WORDS,
};

/// `MemoryAccess`'s `Aligned` bit.
const ALIGNED: u32 = 0x2;

fn bitcode() -> Vec<u8> {
    llvm_assemble(&engine_dir().join(format!("{FIXTURE}.ll")))
}

/// The word the runtime pushes for a buffer slot's `SlotGuestBase` at `address` under the identity
/// domains: the address less 2^31 (`lower::access::SLOT_ADDRESS_BIAS`).
pub(super) fn slot_word(address: u64) -> u64 {
    address.wrapping_sub(crate::lower::access::SLOT_ADDRESS_BIAS)
}

/// The zero range's address the tests push for `PushField::ZeroAddress`. No test buffer lies at
/// it, so a checked load of a case whose accesses all stay inside their slots traps in the
/// interpreter if one goes outside.
pub(super) const ZERO_UNMAPPED: u64 = 0x7f_0000_0000;

/// The bounds the tests push for a slot's `PushField::SlotBounds`: the bind offset `bind`, the
/// bytes of the buffer before the slot, then the buffer's length `bytes`.
pub(super) fn bounds_word(bytes: usize, bind: u64) -> [u8; 8] {
    assert!(bind <= bytes as u64, "bound inside its buffer");
    let word = |v: u64| u32::try_from(v).expect("a u32").to_le_bytes();
    let mut out = [0; 8];
    out[..4].copy_from_slice(&word(bind));
    out[4..].copy_from_slice(&word(bytes as u64));
    out
}

/// Every committed profile `Device::from_queries` derives under the identity domains (those with
/// `bufferDeviceAddress` and `shaderInt64`), by stem, with `pipelineRobustness` not enabled: a
/// kernel there reaches each buffer argument at its device address, as on a device that answers
/// the bound form's query otherwise (`DeviceProfile::binds_kernel_buffers`).
pub(super) fn identity_profiles() -> Vec<(String, DeviceProfile)> {
    identity_profiles_with(false)
}

/// Every committed profile `Device::from_queries` derives under the identity domains, by stem, each
/// description as committed: a kernel on one that answers the bound form's query reaches its
/// buffer arguments through set 0's storage buffers (`tests::engine_bound_buffers`).
pub(super) fn bound_identity_profiles() -> Vec<(String, DeviceProfile)> {
    identity_profiles_with(true)
}

/// [`identity_profiles`], or with `bound` [`bound_identity_profiles`].
fn identity_profiles_with(bound: bool) -> Vec<(String, DeviceProfile)> {
    committed_profiles()
        .expect("profiles")
        .into_iter()
        .filter_map(|(stem, _)| {
            let mut desc = description(&stem).expect("description");
            if !bound {
                desc.features.remove(&VkFeature::PipelineRobustness);
            }
            let device = Device::from_queries(desc).ok()?;
            Some((stem, device.profile().clone()))
        })
        .collect()
}

/// The alignments `MemoryPlan::proven_align` gives the addresses of kernel `name`'s loads and
/// stores.
fn proven(bc: &[u8], name: &str, p: &DeviceProfile) -> BTreeSet<u64> {
    let m = &mut meter();
    let consts = FunctionConstantValues::defaults();
    let e = specialized_entry(bc, name, &consts, &[], m).expect("entry");
    let memory = crate::memory::plan::analyze_memory(&e, p, m).expect("memory plan");
    let body = e
        .module
        .func(e.func)
        .and_then(|f| f.body.as_ref())
        .expect("a body");
    body.insts
        .iter()
        .filter_map(|(_, inst)| match &inst.kind {
            InstKind::Load { ptr, .. } | InstKind::Store { ptr, .. } => {
                Some(memory.proven_align(&e, *ptr, false))
            }
            _ => None,
        })
        .collect()
}

/// The `Aligned` operand of every load and store of serialized module `words` through a
/// `PhysicalStorageBuffer` pointer (0 for one without it).
pub(super) fn device_alignments(words: &[u32]) -> Vec<u32> {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let module = parse_bytes(&bytes).expect("parse");
    let physical = StorageClass::PhysicalStorageBuffer as u32;
    let pointers: BTreeSet<u32> = module
        .instructions
        .iter()
        .filter(|i| i.opcode == Op::TypePointer)
        .filter(|i| i.operands.first() == Some(&Operand::Word(physical)))
        .filter_map(|i| i.result_id)
        .collect();
    let types: BTreeMap<u32, u32> = module
        .instructions
        .iter()
        .filter_map(|i| Some((i.result_id?, i.result_type?)))
        .collect();
    let through = |ptr: &Operand| match ptr {
        Operand::IdRef(id) => types.get(id).is_some_and(|t| pointers.contains(t)),
        _ => false,
    };
    let aligned = |access: &[Operand]| match access {
        [Operand::Word(mask), Operand::Word(align), ..] if mask & ALIGNED != 0 => *align,
        _ => 0,
    };
    module
        .instructions
        .iter()
        .filter_map(|i| match (i.opcode, i.operands.as_slice()) {
            (Op::Load, [ptr, access @ ..]) if through(ptr) => Some(aligned(access)),
            (Op::Store, [ptr, _, access @ ..]) if through(ptr) => Some(aligned(access)),
            _ => None,
        })
        .collect()
}

/// Every device-address load and store of the two kernels claims at most the alignment the
/// translator proves for its address: 4 where the buffer is a `uint` one Metal binds at any
/// multiple of 4, whatever the `align 16` of the AIR's `uint4` and `float4` accesses through it,
/// and 16 where it is a `float4` one, where the access is one `uvec4`: a slot held to at least 4
/// is reached from its address as it is, whatever its window. The one exception is the 16-byte
/// store of each of `vwp_words`'s two runs of four word stores (`lower::access::quad`), which
/// claims 16 in the arm where its address tests a multiple of 16. Each argument states its
/// alignment (`RuntimeFact::AddressAlignment`). Each module passes L3.
#[test]
fn device_accesses_claim_at_most_the_proven_alignment() {
    let bc = bitcode();
    let profiles = identity_profiles();
    for stem in [
        "lavapipe",
        "moltenvk-m3",
        "amd-780m-radv",
        "nvidia-rtx50-linux",
    ] {
        assert!(
            profiles.iter().any(|(s, _)| s == stem),
            "{stem} is not among the identity profiles"
        );
    }
    for (stem, p) in &profiles {
        for (name, align) in [(WORDS, 4), (VEC16, 16)] {
            let what = format!("{name} on {stem}");
            assert_eq!(
                proven(&bc, name, p),
                BTreeSet::from([align]),
                "{what}: proven"
            );
            let a = compile(&bc, name, p).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            let (tested, claimed): (Vec<u32>, Vec<u32>) = device_alignments(&a.module.words)
                .into_iter()
                .partition(|&c| u64::from(c) > align);
            let quads = if name == WORDS { 2 } else { 0 };
            assert_eq!(tested, vec![16; quads], "{what}: tested 16-byte stores");
            assert!(!claimed.is_empty(), "{what}: no device-address access");
            assert!(
                claimed.iter().all(|&c| (4..=align).contains(&u64::from(c))),
                "{what}: claimed {claimed:?}, proven {align}"
            );
            // A `float4` access at an offset proven a multiple of 16 is one `uvec4` access.
            assert_eq!(
                claimed.iter().max().copied().map(u64::from),
                Some(align),
                "{what}: claimed {claimed:?}, proven {align}"
            );
            // Both arguments state their alignment, which the consumer holds their addresses to.
            let stated: Vec<u32> = (a.facts.iter())
                .filter_map(|f| match f {
                    RuntimeFact::AddressAlignment { align, .. } => Some(*align),
                    _ => None,
                })
                .collect();
            assert_eq!(stated, [align as u32; 2], "{what}: stated alignments");
        }
    }
}

/// An offset proven a multiple of 4 is taken as it is: on every committed profile under the
/// identity domains, neither fixture kernel rounds one down, though `vwp_words`'s `float4`s lie at
/// multiples of 4 that are none of 16.
#[test]
fn an_offset_proven_a_multiple_of_4_is_not_rounded() {
    let bc = bitcode();
    for (stem, p) in &identity_profiles() {
        for name in [WORDS, VEC16] {
            let a = compile(&bc, name, p).unwrap_or_else(|e| panic!("{name} on {stem}: {e}"));
            let mut masks = Vec::new();
            let mut rounded = 0;
            for (op, i) in super::engine_identity_contain::insts(&a.module.words) {
                match op {
                    _ if op == crate::spv::Op::Constant as u32 && i.last() == Some(&!3) => {
                        masks.push(i[2]);
                    }
                    _ if op == crate::spv::Op::BitwiseAnd as u32 => {
                        rounded += usize::from(masks.contains(&i[3]) || masks.contains(&i[4]));
                    }
                    _ => {}
                }
            }
            assert_eq!(rounded, 0, "{name} on {stem}: offsets rounded to a word");
        }
    }
}

/// On the CPU interpreter, with `vwp_words`'s buffers bound at each word phase and `vwp_vec16`'s
/// at multiples of 16, every buffer above 4 GiB, both kernels leave Metal's words in all four
/// buffers, and no access traps on its `Aligned` operand.
#[test]
fn vector_accesses_answer_metal_at_every_word_phase() {
    let bc = bitcode();
    let before = inputs();
    for (stem, p) in identity_profiles()
        .iter()
        .filter(|(s, _)| s == "lavapipe" || s == "moltenvk-m3")
    {
        for offset in OFFSETS {
            let what = format!("{stem} at offset {offset}");
            let (a_at, b_at) = vec16_offsets(offset);
            let [src, dst] = dispatch(
                &bc,
                (WORDS, &LowerInputs::new()),
                p,
                [
                    (0x1_0000_0000, offset, before.src.clone()),
                    (0x2_0000_1000, offset, before.dst.clone()),
                ],
            )
            .unwrap_or_else(|e| panic!("{what}: {WORDS}: {e}"));
            let [a, b] = dispatch(
                &bc,
                (VEC16, &LowerInputs::new()),
                p,
                [
                    (0x3_0000_2000, a_at, before.a.clone()),
                    (0x4_0000_3000, b_at, before.b.clone()),
                ],
            )
            .unwrap_or_else(|e| panic!("{what}: {VEC16}: {e}"));
            let want = answer(offset);
            for (buffer, got, want) in [
                ("src", &src, &want.src),
                ("dst", &dst, &want.dst),
                ("a", &a, &want.a),
                ("b", &b, &want.b),
            ] {
                let words = |b: &[u8]| b.as_chunks::<4>().0.to_vec();
                let first = words(got)
                    .iter()
                    .zip(&words(want))
                    .position(|(x, y)| x != y);
                assert!(
                    got.len() == want.len() && first.is_none(),
                    "{what}: {buffer} differs from Metal's words first at word {first:?}"
                );
            }
        }
    }
}

/// The inputs of a dispatch that binds both buffers of a kernel at a multiple of 4 below their
/// argument's alignment.
fn word_bound() -> LowerInputs {
    let mut inputs = LowerInputs::new();
    inputs.word_bound_buffers = (0..2)
        .map(|index| SlotRef {
            stage: Stage::Kernel,
            class: SlotClass::Buffer,
            index,
        })
        .collect();
    inputs
}

/// Under [`word_bound`] inputs `vwp_vec16`'s every device-address load and store claims 4 and
/// both arguments state 4 (`RuntimeFact::AddressAlignment`), where its plain module claims and
/// states 16 ([`device_accesses_claim_at_most_the_proven_alignment`]); `vwp_words`, whose `uint`
/// arguments' alignment is 4 already, compiles to its plain module's words. Each module passes L3.
#[test]
fn a_word_bound_variant_claims_and_states_4() {
    let bc = bitcode();
    for (stem, p) in &identity_profiles() {
        let what = format!("{VEC16} word-bound on {stem}");
        let a =
            compile_with(&bc, VEC16, p, &word_bound()).unwrap_or_else(|e| panic!("{what}: {e}"));
        link_and_validate(&a, p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
        let claimed = device_alignments(&a.module.words);
        assert!(
            !claimed.is_empty() && claimed.iter().all(|&c| c == 4),
            "{what}: claimed {claimed:?}"
        );
        let stated: Vec<u32> = (a.facts.iter())
            .filter_map(|f| match f {
                RuntimeFact::AddressAlignment { align, .. } => Some(*align),
                _ => None,
            })
            .collect();
        assert_eq!(stated, [4; 2], "{what}: stated alignments");
        let plain = compile(&bc, WORDS, p).unwrap_or_else(|e| panic!("{WORDS} on {stem}: {e}"));
        let bound = (compile_with(&bc, WORDS, p, &word_bound()))
            .unwrap_or_else(|e| panic!("{WORDS} word-bound on {stem}: {e}"));
        assert_eq!(
            plain.module.words, bound.module.words,
            "{WORDS} on {stem}: the word-bound module"
        );
    }
}

/// On the CPU interpreter, with `vwp_vec16`'s `float4` buffers bound 4 and 8 bytes past a
/// multiple of 16 ([`VEC16_AT_WORDS`]), every buffer above 4 GiB, the [`word_bound`] variant
/// leaves Metal's words in both buffers, every access at its own address as plain Metal places
/// it, and no access traps on its `Aligned` operand. The plain module, which claims the 16 its
/// offsets are proven to be from the buffer's address, traps there.
#[test]
fn vec16_answers_metal_bound_at_a_multiple_of_4() {
    let bc = bitcode();
    let before = inputs();
    let (a_at, b_at) = VEC16_AT_WORDS;
    let want = answer_at(0, VEC16_AT_WORDS);
    let buffers = || {
        [
            (0x3_0000_2000, a_at, before.a.clone()),
            (0x4_0000_3000, b_at, before.b.clone()),
        ]
    };
    for (stem, p) in identity_profiles()
        .iter()
        .filter(|(s, _)| s == "lavapipe" || s == "moltenvk-m3")
    {
        let what = format!("{stem}: {VEC16} at {a_at} and {b_at}");
        let plain = dispatch(&bc, (VEC16, &LowerInputs::new()), p, buffers());
        assert!(plain.is_err(), "{what}: the plain module ran");
        let [a, b] = dispatch(&bc, (VEC16, &word_bound()), p, buffers())
            .unwrap_or_else(|e| panic!("{what}: {e}"));
        for (buffer, got, want) in [("a", &a, &want.a), ("b", &b, &want.b)] {
            let words = |b: &[u8]| b.as_chunks::<4>().0.to_vec();
            let first = words(got)
                .iter()
                .zip(&words(want))
                .position(|(x, y)| x != y);
            assert!(
                got.len() == want.len() && first.is_none(),
                "{what}: {buffer} differs from Metal's words first at word {first:?}"
            );
        }
    }
}

/// [`LowerInputs`] of a consumer that lowers a function again for a bind off what its accesses state.
fn stated() -> LowerInputs {
    let mut inputs = LowerInputs::new();
    inputs.stated_alignments = true;
    inputs
}

/// The loads and stores of serialized module `words` through a storage buffer's pointer or a device
/// address.
fn memory_accesses(words: &[u32]) -> usize {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let module = parse_bytes(&bytes).expect("parse");
    let classes = [
        StorageClass::PhysicalStorageBuffer as u32,
        StorageClass::StorageBuffer as u32,
    ];
    let pointers: BTreeSet<u32> = (module.instructions.iter())
        .filter(|i| i.opcode == Op::TypePointer)
        .filter(|i| matches!(i.operands.first(), Some(Operand::Word(c)) if classes.contains(c)))
        .filter_map(|i| i.result_id)
        .collect();
    let held: BTreeSet<u32> = (module.instructions.iter())
        .filter(|i| i.result_type.is_some_and(|t| pointers.contains(&t)))
        .filter_map(|i| i.result_id)
        .collect();
    (module.instructions.iter())
        .filter(|i| matches!(i.opcode, Op::Load | Op::Store))
        .filter(|i| matches!(i.operands.first(), Some(Operand::IdRef(p)) if held.contains(p)))
        .count()
}

/// The alignments `facts` hold the buffers' addresses to.
fn address_alignments(facts: &[RuntimeFact]) -> Vec<u32> {
    (facts.iter())
        .filter_map(|f| match f {
            RuntimeFact::AddressAlignment { align, .. } => Some(*align),
            _ => None,
        })
        .collect()
}

/// `sal_vec16` takes `float` buffers and reads and writes them through `float4 *`. Where the
/// consumer takes it (`LoweringInputs::stated_alignments`), a kernel on a device that binds its
/// buffers holds each to the 16 those accesses state, and each of its seven is one access of 16
/// bytes, where it is four of a word without that. The variant for a bind off a multiple of 16
/// ([`word_bound`]) is the same module with it and without, held to 4. Nothing else changes: not
/// the kernel on a device that binds none, whose accesses are one each at the device address, not a
/// vertex or a fragment function, not `sal_packed`, whose accesses state 4, and not `vwp_words`,
/// whose accesses state 16 at offsets that are no multiple of it. Each module passes L3.
#[test]
fn a_buffer_is_held_to_what_its_accesses_state() {
    let (bc, phases) = (
        llvm_assemble(&engine_dir().join(format!("{STATED_FIXTURE}.ll"))),
        bitcode(),
    );
    let variant = LowerInputs {
        stated_alignments: true,
        ..word_bound()
    };
    for (stem, p) in &bound_identity_profiles() {
        let bound = p.binds_kernel_buffers();
        let what = |name: &str| format!("{name} on {stem}, bound {bound}");
        let module = |bc: &[u8], name: &str, inputs: &LowerInputs| {
            let a =
                compile_with(bc, name, p, inputs).unwrap_or_else(|e| panic!("{}: {e}", what(name)));
            link_and_validate(&a, p).unwrap_or_else(|e| panic!("{}: L3: {e}", what(name)));
            a
        };
        let plain = module(&bc, STATED, &LowerInputs::new());
        let held = module(&bc, STATED, &stated());
        let (align, accesses) = if bound { (16, 28) } else { (4, 7) };
        assert_eq!(address_alignments(&plain.facts), [4; 2], "{}", what(STATED));
        assert_eq!(
            address_alignments(&held.facts),
            [align; 2],
            "{}",
            what(STATED)
        );
        assert_eq!(
            memory_accesses(&plain.module.words),
            accesses,
            "{}",
            what(STATED)
        );
        assert_eq!(memory_accesses(&held.module.words), 7, "{}", what(STATED));
        let off = module(&bc, STATED, &variant);
        assert_eq!(address_alignments(&off.facts), [4; 2], "{}", what(STATED));
        assert_eq!(
            off.module.words,
            module(&bc, STATED, &word_bound()).module.words,
            "{}: the variant for a bind off a multiple of 16",
            what(STATED)
        );
        let kept = [
            (&bc, STATED),
            (&bc, "sal_vertex"),
            (&bc, "sal_fragment"),
            (&bc, PACKED),
            (&phases, WORDS),
        ];
        for (bc, name) in &kept[usize::from(bound)..] {
            assert_eq!(
                module(bc, name, &LowerInputs::new()).module.words,
                module(bc, name, &stated()).module.words,
                "{}: another module",
                what(name)
            );
        }
    }
}

/// Kernel `name` under `inputs` run once over [`THREADS`] threads in one threadgroup on the
/// interpreter, its buffer `n` at device address `buffers[n].0` holding `buffers[n].2`, bound at
/// offset `buffers[n].1`: the buffers' bytes afterwards.
fn dispatch(
    bc: &[u8],
    (name, inputs): (&str, &LowerInputs),
    p: &DeviceProfile,
    buffers: [(u64, u64, Vec<u8>); 2],
) -> Result<[Vec<u8>; 2], String> {
    let (a, plan, module) = compile_kept_with(bc, name, p, inputs).map_err(|e| e.to_string())?;
    assert!(a.interface.descriptors.is_empty(), "{name}: a descriptor");
    let region = region_bytes([0; 3], [THREADS, 1, 1], [THREADS, 1, 1]).expect("packs");
    let push = super::identity_harness::push_block(&plan, |field| match field {
        PushField::SlotGuestBase(s) => {
            let (address, bind, _) = &buffers[s.index as usize];
            Some(slot_word(address + bind).to_le_bytes().to_vec())
        }
        PushField::SlotBounds(s) => {
            let (_, bind, bytes) = &buffers[s.index as usize];
            Some(bounds_word(bytes.len(), *bind).to_vec())
        }
        PushField::DispatchRegion => Some(region.to_vec()),
        _ => None,
    });
    let spec = BTreeMap::from(crate::pipeline::threadgroup_constants([THREADS, 1, 1]));
    let [first, second] = buffers;
    let res = Resources {
        buffers: [first, second]
            .into_iter()
            .map(|(address, _, bytes)| Buffer {
                slot: None,
                address: Some(address),
                bytes,
            })
            .collect(),
        push,
        spec,
    };
    let got = run(&module, &Config::default(), res).map_err(|e| e.to_string())?;
    let [x, y]: [Vec<u8>; 2] = got
        .buffers
        .try_into()
        .map_err(|_| "two buffers".to_owned())?;
    Ok([x, y])
}
