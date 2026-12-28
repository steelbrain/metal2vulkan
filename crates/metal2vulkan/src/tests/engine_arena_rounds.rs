//! An indirect dispatch of a kernel whose private arena is in the runtime's memory
//! (`lower::dispatch::wrap_entry`), run on the interpreter: `D` by 1 by 1 workgroups run the
//! threadgroups the counts at `PushField::GroupCountsAddress` name, each as Metal starts one.
//!
//! Owned synthetic kernel `rounds`, in threadgroups of 4 threads: a thread reads its word of a
//! threadgroup array and a thread-local global before it writes either, keeps its index in the grid
//! in a private array of 4112 words (16,448 bytes, past the floor's 16 KiB) and reads it back, adds
//! one to a threadgroup counter in the first thread alone, and past a barrier reads its
//! neighbour's word and the counter. It writes what it read, its threadgroup's position and the
//! grid's threadgroups at its index in the grid.

use std::collections::BTreeMap;

use super::engine_word_phases::identity_profiles;
use super::identity_harness;
use crate::lower::select::LowerInputs;
use crate::pipeline::region_bytes;
use crate::pipeline::sym::{PushField, ResourceKind, ResourceSlot, SpecKey, Stage};
use crate::pipeline::testing::{
    compile, link_and_validate, llvm_assemble_text, spirv_insts, typed_module_with, HEADER,
};
use crate::spirv::interp::{run, Buffer, Config, Order, Resources};
use crate::spirv::specialize::specialize;
use crate::spv::Op;

/// The private array's words, and the arena's slot of an invocation in bytes.
const WORDS: u32 = 4112;
const SLOT: usize = 4 * WORDS as usize;
/// The threads of a threadgroup, and the words each writes.
const THREADS: u32 = 4;
const OUT: u32 = 7;
/// The addresses of the arena and of the buffer the counts lie 4 bytes into.
const ARENA: u64 = 0x5_0000_0000;
const COUNTS: u64 = 0x6_0000_0000;
/// An address no memory is at, which a pipeline of dispatches the consumer counts never reads.
const NOWHERE: u64 = 0x7_0000_0000;

fn kernel() -> String {
    let store = |k: u32, value: &str| {
        format!(
            "  %i{k} = add i32 %at, {k}\n  %p{k} = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %i{k}\n  store i32 {value}, ptr addrspace(1) %p{k}, align 4\n"
        )
    };
    let stores: String = [
        "%first", "%own", "%kept", "%near", "%count", "%place", "%grid",
    ]
    .iter()
    .zip(0..)
    .map(|(value, k)| store(k, value))
    .collect();
    format!(
        r#"{HEADER}@row = internal unnamed_addr addrspace(3) global [{THREADS} x i32] undef, align 4
@counter = internal unnamed_addr addrspace(3) global i32 undef, align 4
@g = internal thread_local unnamed_addr global i32 7, align 4

define void @rounds(ptr addrspace(1) %out, <3 x i32> %tg, <3 x i32> %groups, i32 %t) {{
entry:
  %a = alloca [{WORDS} x i32], align 4
  %x = extractelement <3 x i32> %tg, i64 0
  %y = extractelement <3 x i32> %tg, i64 1
  %z = extractelement <3 x i32> %tg, i64 2
  %w = extractelement <3 x i32> %groups, i64 0
  %h = extractelement <3 x i32> %groups, i64 1
  %d = extractelement <3 x i32> %groups, i64 2
  %n0 = mul i32 %z, %h
  %n1 = add i32 %n0, %y
  %n2 = mul i32 %n1, %w
  %n3 = add i32 %n2, %x
  %n4 = mul i32 %n3, {THREADS}
  %n = add i32 %n4, %t
  %pr = getelementptr inbounds [{THREADS} x i32], ptr addrspace(3) @row, i32 0, i32 %t
  %first = load i32, ptr addrspace(3) %pr, align 4
  %n5 = add i32 %n, 1
  store i32 %n5, ptr addrspace(3) %pr, align 4
  %own = load volatile i32, ptr @g, align 4
  store volatile i32 %n, ptr @g, align 4
  %k0 = mul i32 %n, 13
  %k = urem i32 %k0, {WORDS}
  %pa = getelementptr inbounds [{WORDS} x i32], ptr %a, i32 0, i32 %k
  store i32 %n, ptr %pa, align 4
  %lead = icmp eq i32 %t, 0
  br i1 %lead, label %one, label %met
one:
  %c0 = load i32, ptr addrspace(3) @counter, align 4
  %c1 = add i32 %c0, 1
  store i32 %c1, ptr addrspace(3) @counter, align 4
  br label %met
met:
  tail call void @air.wg.barrier(i32 2, i32 1) #0
  %t1 = add i32 %t, 1
  %u = urem i32 %t1, {THREADS}
  %pn = getelementptr inbounds [{THREADS} x i32], ptr addrspace(3) @row, i32 0, i32 %u
  %near = load i32, ptr addrspace(3) %pn, align 4
  %count = load i32, ptr addrspace(3) @counter, align 4
  %k1 = mul i32 %n, 13
  %k2 = urem i32 %k1, {WORDS}
  %pb = getelementptr inbounds [{WORDS} x i32], ptr %a, i32 0, i32 %k2
  %kept = load i32, ptr %pb, align 4
  %y8 = shl i32 %y, 8
  %z8 = shl i32 %z, 16
  %xy = or i32 %x, %y8
  %place = or i32 %xy, %z8
  %h8 = shl i32 %h, 8
  %d8 = shl i32 %d, 16
  %wh = or i32 %w, %h8
  %grid = or i32 %wh, %d8
  %at = mul i32 %n, {OUT}
{stores}  ret void
}}

declare void @air.wg.barrier(i32, i32) #0

attributes #0 = {{ convergent mustprogress nounwind willreturn }}

!air.kernel = !{{!0}}
!air.version = !{{!7}}
!air.language_version = !{{!8}}
!0 = !{{ptr @rounds, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !4, !5, !6}}
!3 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}}
!4 = !{{i32 1, !"air.threadgroup_position_in_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"tg"}}
!5 = !{{i32 2, !"air.threadgroups_per_grid", !"air.arg_type_name", !"uint3", !"air.arg_name", !"groups"}}
!6 = !{{i32 3, !"air.thread_index_in_threadgroup", !"air.arg_type_name", !"uint", !"air.arg_name", !"t"}}
!7 = !{{i32 2, i32 8, i32 0}}
!8 = !{{!"Metal", i32 4, i32 0, i32 0}}
"#
    )
}

/// What the threads of `counts` threadgroups write.
fn want(counts: [u32; 3]) -> Vec<u32> {
    let [w, h, d] = counts;
    let groups = (0..d).flat_map(|z| (0..h).flat_map(move |y| (0..w).map(move |x| [x, y, z])));
    (groups.zip(0..))
        .flat_map(|([x, y, z], group)| {
            (0..THREADS).flat_map(move |t| {
                let n = group * THREADS + t;
                let near = group * THREADS + (t + 1) % THREADS + 1;
                [0, 7, n, near, 1, x | y << 8 | z << 16, w | h << 8 | d << 16]
            })
        })
        .collect()
}

/// The counts in a buffer, run by one workgroup, by a few that do and do not divide them, and by
/// more than there are, and the same counts dispatched, answer the same; a count of 0 runs no
/// thread. On every identity profile, whose module passes L3.
#[test]
fn an_indirect_dispatch_runs_its_counts_threadgroups_in_rounds_of_the_arena_s_workgroups() {
    let bc = llvm_assemble_text(&kernel());
    let mut checked = 0;
    for (stem, p) in identity_profiles() {
        let artifact = compile(&bc, "rounds", &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        link_and_validate(&artifact, &p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
        let (plan, m) = typed_module_with(&bc, "rounds", &p, &LowerInputs::new())
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert!(plan.families.access.local.private_device, "{stem}");
        checked += 1;
        for (counts, launched) in [
            ([3, 2, 2], None),
            ([3, 2, 2], Some(1)),
            ([3, 2, 2], Some(4)),
            ([3, 2, 2], Some(5)),
            ([3, 2, 2], Some(13)),
            ([1, 1, 1], Some(3)),
            ([5, 0, 2], Some(2)),
        ] {
            let what = format!("{stem}: {counts:?} by {launched:?}");
            let threads = match launched {
                None => [counts[0] * THREADS, counts[1], counts[2]],
                Some(_) => [0; 3],
            };
            let region =
                region_bytes([0; 3], threads, [THREADS, 1, 1]).expect("a threadgroup size");
            let workgroups = launched.map_or(counts, |n| [n, 1, 1]);
            let invocations = (workgroups.iter().product::<u32>() * THREADS) as usize;
            let want = want(counts);
            let mapped = |address, bytes| Buffer {
                slot: None,
                address: Some(address),
                bytes,
            };
            let words = [u32::MAX, counts[0], counts[1], counts[2]];
            let res = Resources {
                buffers: vec![
                    Buffer {
                        slot: Some(ResourceSlot {
                            stage: Stage::Kernel,
                            kind: ResourceKind::Buffer,
                            index: 0,
                        }),
                        address: None,
                        bytes: vec![0xEE; 4 * want.len().max(1)],
                    },
                    mapped(ARENA, vec![0xAB; invocations * SLOT]),
                    mapped(COUNTS, words.iter().flat_map(|w| w.to_le_bytes()).collect()),
                ],
                push: identity_harness::push_block(&plan, |field| match field {
                    PushField::DispatchRegion => Some(region.to_vec()),
                    PushField::PrivateArenaAddress => Some(ARENA.to_le_bytes().to_vec()),
                    PushField::GroupCountsAddress => {
                        let at = launched.map_or(NOWHERE, |_| COUNTS + 4);
                        Some(at.to_le_bytes().to_vec())
                    }
                    _ => None,
                }),
                spec: (crate::pipeline::threadgroup_constants([THREADS, 1, 1]).into_iter())
                    .chain([(SpecKey::CountedGroups, u64::from(launched.is_some()))])
                    .collect(),
            };
            let res = identity_harness::bind_plan(&plan, res, &BTreeMap::new());
            for order in [Order::Forward, Order::Reverse] {
                let config = Config {
                    workgroups,
                    order,
                    ..Config::default()
                };
                let ran = run(&m, &config, res.clone())
                    .unwrap_or_else(|error| panic!("{what} {order:?}: {error}"));
                let got: Vec<u32> = (ran.buffers[0].as_chunks::<4>().0.iter())
                    .map(|word| u32::from_le_bytes(*word))
                    .collect();
                match want.is_empty() {
                    true => assert_eq!(got, [0xEEEE_EEEE], "{what} {order:?}"),
                    false => assert_eq!(got, want, "{what} {order:?}"),
                }
            }
        }
    }
    assert!(checked > 0, "no identity profile");
}

/// The words a driver is handed for a direct dispatch hold no loop of rounds it has to run: with
/// `SpecKey::CountedGroups` false, the default, the entry's rounds start, step and end at
/// constants, 0 by 1 to 1, so a driver that folds them compiles the kernel with no loop around it.
/// With it true they end at the counts. On every identity profile.
#[test]
fn a_direct_dispatch_s_words_end_their_rounds_at_the_constant_one() {
    let bc = llvm_assemble_text(&kernel());
    let mut checked = 0;
    for (stem, p) in identity_profiles() {
        let artifact = compile(&bc, "rounds", &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        let (table, words) =
            link_and_validate(&artifact, &p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
        let counted = *(table.spec.get(&SpecKey::CountedGroups))
            .unwrap_or_else(|| panic!("{stem}: the kernel declares no CountedGroups"));
        for (values, direct) in [
            (vec![], true),
            (vec![(counted, 0)], true),
            (vec![(counted, 1)], false),
        ] {
            let words = specialize(&words, &values).unwrap_or_else(|e| panic!("{stem}: {e}"));
            let insts = spirv_insts(&words);
            let is = |inst: &[u32], op: Op| inst[0] & 0xFFFF == op as u32;
            let by_id = |op: Op, id: u32| {
                (insts.iter()).find(|inst| is(inst, op) && inst.get(2) == Some(&id))
            };
            let entry = (insts.iter())
                .find(|inst| is(inst, Op::EntryPoint))
                .expect("an entry point")[2];
            let body: Vec<&[u32]> = (insts.iter())
                .skip_while(|inst| !(is(inst, Op::Function) && inst[2] == entry))
                .take_while(|inst| !is(inst, Op::FunctionEnd))
                .copied()
                .collect();
            // The selects between a round of the counts and the one round of the dispatch.
            let selects: Vec<&[u32]> = (body.iter())
                .filter(|inst| is(inst, Op::Select))
                .filter(|inst| {
                    by_id(Op::ConstantFalse, inst[3]).is_some()
                        || by_id(Op::ConstantTrue, inst[3]).is_some()
                })
                .copied()
                .collect();
            let limits: Vec<u32> = (body.iter())
                .filter(|inst| is(inst, Op::UGreaterThanEqual))
                .filter_map(|inst| selects.iter().find(|select| select[2] == inst[4]))
                .map(|select| {
                    let taken = by_id(Op::ConstantTrue, select[3]).is_some();
                    select[if taken { 4 } else { 5 }]
                })
                .collect();
            let [limit] = limits[..] else {
                panic!(
                    "{stem}: {values:?}: {} rounds end at a select on a constant",
                    limits.len()
                );
            };
            let end = by_id(Op::Constant, limit).map(|inst| inst[3]);
            assert_eq!(
                end,
                direct.then_some(1),
                "{stem}: {values:?}: the rounds' end"
            );
        }
        checked += 1;
    }
    assert!(checked > 0, "no identity profile");
}
