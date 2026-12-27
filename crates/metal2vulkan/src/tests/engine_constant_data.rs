//! Program-scope constant tables read at indices only the run knows.
//!
//! Generated functions read a `uint` table of `n` words: the kernel `look` at an index of a buffer,
//! the vertex function `vlook` at its vertex ID and the fragment function `flook` at its position.
//!
//! - A table of 4 KiB or more (`memory::blob::PIPELINE_BYTES`), 4 KiB itself, 17 KiB, 212 KiB
//!   and tables that reach it together, is the
//!   pipeline's data in every stage (`memory::plan::ConstantBlob::device`): the artifact carries
//!   its bytes, the function is pushed their address (`PushField::ConstantDataAddress`), keeps no
//!   private memory and records no note, and on the CPU interpreter each element reads its value,
//!   an index past the table's end zero. The function's other tables go with it, so no module
//!   holds a constant of that size.
//! - Below it nothing is pushed: the table is the module's `Private` variable, or where it is
//!   read through another type the module's words.
//!   A variable ends on a 16-byte boundary, its table's last element again up to it, so the next
//!   one starts on one.
//! - A pointer that walks a table (`*w++`, a run-time count) and a pointer a `switch` takes to one
//!   of three tables read what Metal's do, on small tables and on large ones.
//!
//! - A table of structs that hold a pointer to another table beside a number reads both at a
//!   run-time index, through one address or an address of the element first.
//! - A table's address kept in a thread's array beside a pointer loaded from a buffer reads the
//!   table, and the loaded one its memory.
//! - Constants that hold the addresses of others (fixture `shader_programs/pointing_constants`: a
//!   table of tables, a structure of a table and its length inside another, a list whose nodes name
//!   the next) are the pipeline's data, whose addresses are made from the one the bytes lie at.
//! - So is a constant whose address a thread takes as an integer or leaves for another (fixture
//!   `shader_programs/places_of_constants`), or compares with null or a buffer's (fixtures
//!   `shader_programs/constant_addresses` and `constants_measured`).

use std::collections::BTreeMap;

use crate::lower::select::Plan;
use crate::memory::blob::PIPELINE_BYTES;
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::sym::{PushField, ResourceKind, ResourceSlot, Stage};
use crate::pipeline::testing::{
    compile_kept, engine_dir, link_and_validate, llvm_assemble, profile,
};
use crate::spirv::ids::TypeId;
use crate::spirv::interp::{run, Buffer, Config, Resources};
use crate::spirv::ir::{GlobalVar, StorageClass, Type, TypedModule};
use crate::spirv::testing::committed_profiles;

use super::engine_pointer_memory::{assemble, kernel};
use super::identity_harness::{bind, with_constants};

const PROFILES: [&str; 3] = ["runtime-floor", "lavapipe", "amd-780m-radv"];

/// Word `i` of the tables.
fn element(i: u32) -> u32 {
    i.wrapping_mul(2_654_435_761) >> 3
}

/// The table `@name` of words `from .. from + n`.
fn table(name: &str, from: u32, n: u32) -> String {
    let words: Vec<String> = (from..from + n)
        .map(|i| format!("i32 {}", element(i)))
        .collect();
    format!(
        "@{name} = internal addrspace(2) constant [{n} x i32] [{}], align 4\n",
        words.join(", ")
    )
}

/// The kernel `look` over the table of `n` words: `b0[t] = table[b1[t]]`.
fn look(n: u32) -> Vec<u8> {
    let body = format!(
        "  %g = zext i32 %t to i64
  %ip = getelementptr inbounds i32, ptr addrspace(1) %b1, i64 %g
  %i = load i32, ptr addrspace(1) %ip, align 4
  %q = getelementptr inbounds [{n} x i32], ptr addrspace(2) @table, i32 0, i32 %i
  %x = load i32, ptr addrspace(2) %q, align 4
  %o = getelementptr inbounds i32, ptr addrspace(1) %b0, i64 %g
  store i32 %x, ptr addrspace(1) %o, align 4
"
    );
    assemble(&kernel("look", 2, &body, &table("table", 0, n)))
}

/// The vertex function `vlook` and the fragment function `flook` over the table of `n` words.
fn render(n: u32) -> Vec<u8> {
    let read = format!(
        "  %q = getelementptr inbounds [{n} x i32], ptr addrspace(2) @table, i32 0, i32 %i
  %x = load i32, ptr addrspace(2) %q, align 4
  %f = uitofp i32 %x to float
  %c = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %f, i64 0
  ret <4 x float> %c"
    );
    let text = format!(
        r#"{table}
define <4 x float> @vlook(i32 %i) {{
{read}
}}

define <4 x float> @flook(<4 x float> %pos) {{
  %p = extractelement <4 x float> %pos, i64 0
  %i = fptoui float %p to i32
{read}
}}

!air.vertex = !{{!0}}
!air.fragment = !{{!5}}
!0 = !{{ptr @vlook, !1, !3}}
!1 = !{{!2}}
!2 = !{{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}}
!3 = !{{!4}}
!4 = !{{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"i"}}
!5 = !{{ptr @flook, !6, !8}}
!6 = !{{!7}}
!7 = !{{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}}
!8 = !{{!9}}
!9 = !{{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"pos"}}
"#,
        table = table("table", 0, n)
    );
    assemble(&text)
}

/// What a kernel of `threads` threads leaves in its output `b0`, one word a thread, with `input`
/// bound at `b1`.
pub(super) fn output(plan: &Plan, m: &TypedModule, threads: u32, input: &[u32]) -> Vec<u32> {
    output_beside(plan, m, (threads, input), None)
}

/// [`output`] with a buffer no slot binds, at its address.
fn output_beside(
    plan: &Plan,
    m: &TypedModule,
    (threads, input): (u32, &[u32]),
    other: Option<Buffer>,
) -> Vec<u32> {
    output_of(plan, m, (threads, 1), input, other)
}

/// [`output_beside`] of a kernel whose threads each write `a_thread` words.
fn output_of(
    plan: &Plan,
    m: &TypedModule,
    (threads, a_thread): (u32, u32),
    input: &[u32],
    other: Option<Buffer>,
) -> Vec<u32> {
    let buffer = |index: u32, bytes: Vec<u8>| Buffer {
        slot: Some(ResourceSlot {
            stage: Stage::Kernel,
            kind: ResourceKind::Buffer,
            index,
        }),
        address: None,
        bytes,
    };
    let mut buffers = vec![
        buffer(0, vec![0xEE; (4 * threads * a_thread) as usize]),
        buffer(1, input.iter().flat_map(|w| w.to_le_bytes()).collect()),
    ];
    buffers.extend(other);
    let res = Resources {
        buffers,
        spec: crate::pipeline::threadgroup_constants([threads, 1, 1])
            .into_iter()
            .collect(),
        ..Resources::default()
    };
    let res = with_constants(plan, bind(m, res, &BTreeMap::new()));
    let left = run(m, &Config::default(), res).expect("run");
    (left.buffers[0].as_chunks::<4>().0.iter())
        .map(|w| u32::from_le_bytes(*w))
        .collect()
}

/// Whether `plan` pushes the constant data's address.
fn pushed(plan: &Plan) -> bool {
    (plan.push.fields.iter()).any(|f| f.field == PushField::ConstantDataAddress)
}

/// The bytes of the constants `m` holds itself.
fn held(m: &TypedModule) -> u64 {
    tables(m).iter().sum()
}

/// The bytes of each constant `m` holds itself: its `Private` variables with an initializer.
fn tables(m: &TypedModule) -> Vec<u64> {
    fn bytes(m: &TypedModule, ty: TypeId) -> u64 {
        match m.types().get(ty).expect("a type") {
            Type::Bool => 1,
            Type::Int { width, .. } | Type::Float { width } => u64::from(*width) / 8,
            Type::Vector { elem, len } => bytes(m, *elem) * u64::from(*len),
            Type::Array { elem, len, .. } => {
                let len = m.consts().array_len(*len, m.types()).expect("a length");
                bytes(m, *elem) * u64::from(len.expect("a constant length"))
            }
            Type::Struct { members, .. } => members.iter().map(|t| bytes(m, *t)).sum(),
            other => panic!("a constant of {other:?}"),
        }
    }
    let constants = |g: &&GlobalVar| g.class == StorageClass::Private && g.init.is_some();
    (m.globals().iter().filter(constants))
        .map(|g| bytes(m, g.pointee))
        .collect()
}

/// A table of 4 KiB or more compiles in every stage, 4, 17, 32 and 212 KiB of it, with no note, and
/// no module holds it: a driver would store each of its elements in every pipeline it makes.
#[test]
fn a_table_of_4_kib_or_more_compiles_in_every_stage() {
    for n in [1024, 4352, 8192, 54272] {
        let (kernels, stages) = (look(n), render(n));
        assert!(u64::from(n) * 4 >= PIPELINE_BYTES);
        for stem in PROFILES {
            let p = profile(stem).expect("profile");
            for (bc, entry) in [(&kernels, "look"), (&stages, "vlook"), (&stages, "flook")] {
                let what = format!("{stem} {entry}: {n} words");
                let (a, _, m) =
                    compile_kept(bc, entry, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
                assert_eq!(a.interface.private_bytes, 0, "{what}");
                assert_eq!(held(&m), 0, "{what}: the module holds a table");
                let note = PrecisionNote::FunctionStorageAssumed;
                assert!(!a.precision.contains(&note), "{what}: {:?}", a.precision);
            }
        }
    }
}

/// The table's bytes are the artifact's, the function is pushed their address, and each element
/// reads its value: the first, the last, and zero past the end.
#[test]
fn a_table_of_4_kib_reads_its_elements_at_the_pushed_address() {
    let n = 1024;
    let bc = look(n);
    let at = [0, 1, 255, 511, 512, n - 1, n, n + 1, 1 << 20, 7];
    let want: Vec<u32> = (at.iter())
        .map(|&i| if i < n { element(i) } else { 0 })
        .collect();
    let bytes: Vec<u8> = (0..n).flat_map(|i| element(i).to_le_bytes()).collect();
    for stem in PROFILES {
        let p = profile(stem).expect("profile");
        let (a, plan, m) = compile_kept(&bc, "look", &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert!(pushed(&plan), "{stem}");
        let data = a.constant_data.as_ref().map(|data| data.at(1 << 20));
        assert_eq!(data.as_deref(), Some(&bytes[..]), "{stem}");
        assert_eq!(output(&plan, &m, at.len() as u32, &at), want, "{stem}");
    }
}

/// Below 4 KiB a table is the module's variable, 4,092 bytes in one of 4,096, and read as bytes the
/// module's words, 4,080 bytes, a multiple of 16; both count as the thread's.
#[test]
fn a_table_below_4_kib_is_the_modules() {
    let bytes = "  %q = getelementptr inbounds i8, ptr addrspace(2) @table, i32 %t
  %b = load i8, ptr addrspace(2) %q, align 1
  %x = zext i8 %b to i32
  %o = getelementptr inbounds i32, ptr addrspace(1) %b0, i32 %t
  store i32 %x, ptr addrspace(1) %o, align 4
";
    let decls = table("table", 0, 1020);
    let (words, bytes) = (look(1023), assemble(&kernel("bytes", 1, bytes, &decls)));
    for stem in PROFILES {
        let p = profile(stem).expect("profile");
        for (bc, entry, table_bytes, held_bytes, blob) in [
            (&words, "look", 4092, 4096, false),
            (&bytes, "bytes", 4080, 4080, true),
        ] {
            let (a, plan, m) =
                compile_kept(bc, entry, &p).unwrap_or_else(|e| panic!("{stem} {entry}: {e}"));
            assert!(!pushed(&plan), "{stem} {entry}");
            assert_eq!(held(&m), held_bytes, "{stem} {entry}");
            assert_eq!(a.constant_data, None, "{stem} {entry}");
            assert_eq!(plan.private_bytes, table_bytes, "{stem} {entry}");
            let module = plan.families.access.blob.as_ref().map(|b| b.device);
            assert_eq!(module, blob.then_some(false), "{stem} {entry}");
        }
    }
}

/// The fixture's tables of 165 words, of 7 bytes, of 36 words and of 18 `float2`s each end on a
/// 16-byte boundary: NVIDIA's compiler lays them end to end and fetches a row of four words from
/// such a boundary alone (`memory::alloca::declare_table`). On the CPU interpreter each row reads its
/// words.
#[test]
fn each_table_of_a_module_ends_on_a_16_byte_boundary() {
    let bc = llvm_assemble(&engine_dir().join("table_rows.ll"));
    let entries = ["table_rows_165", "table_rows_bytes", "table_pairs_165"];
    for stem in PROFILES {
        let p = profile(stem).expect("profile");
        for entry in entries {
            let what = format!("{stem} {entry}");
            let (a, plan, m) =
                compile_kept(&bc, entry, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            let tables = tables(&m);
            assert_eq!(tables.len(), 2, "{what}: {tables:?}");
            assert!(tables.iter().all(|t| t % 16 == 0), "{what}: {tables:?}");
            let rows = output_of(&plan, &m, (9, 5), &[8, 7, 6, 5, 4, 3, 2, 1, 0], None);
            let last = |n: u32, j: u32| match entry {
                "table_rows_165" => 0xb000_0000 + 4 * n + j,
                "table_rows_bytes" => 0xe000_0000 + 4 * n + j,
                _ => ((4 * n + j) as f32 / 2.0).to_bits(),
            };
            for (i, row) in rows.as_chunks::<5>().0.iter().enumerate() {
                let n = 8 - i as u32;
                assert_eq!(
                    row[..4],
                    [0, 1, 2, 3].map(|j| last(n, j)),
                    "{what}: row {n}"
                );
            }
        }
    }
}

/// Two tables that reach 4 KiB only together are both the pipeline's data, each at its place,
/// with a third the function reads at one constant index.
#[test]
fn tables_that_reach_4_kib_together_are_one_block() {
    let n = 600;
    let body = format!(
        "  %u = getelementptr inbounds [{n} x i32], ptr addrspace(2) @one, i32 0, i32 %t
  %x = load i32, ptr addrspace(2) %u, align 4
  %l = sub i32 {last}, %t
  %v = getelementptr inbounds [{n} x i32], ptr addrspace(2) @two, i32 0, i32 %l
  %y = load i32, ptr addrspace(2) %v, align 4
  %w = getelementptr inbounds [4 x i32], ptr addrspace(2) @few, i32 0, i32 2
  %z = load volatile i32, ptr addrspace(2) %w, align 4
  %s = add i32 %x, %y
  %r = add i32 %s, %z
  %o = getelementptr inbounds i32, ptr addrspace(1) %b0, i32 %t
  store i32 %r, ptr addrspace(1) %o, align 4
",
        last = n - 1
    );
    let decls = [
        table("one", 0, n),
        table("two", n, n),
        table("few", 9000, 4),
    ]
    .concat();
    let bc = assemble(&kernel("pair", 1, &body, &decls));
    let threads = 8;
    let want: Vec<u32> = (0..threads)
        .map(|t| {
            element(t)
                .wrapping_add(element(2 * n - 1 - t))
                .wrapping_add(element(9002))
        })
        .collect();
    for stem in PROFILES {
        let p = profile(stem).expect("profile");
        let (a, plan, m) = compile_kept(&bc, "pair", &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
        let data = a.constant_data.as_ref().map(|d| d.len());
        assert_eq!(data, Some(2 * n as usize * 4 + 16), "{stem}");
        assert_eq!(held(&m), 0, "{stem}: the module holds a table");
        assert_eq!(output(&plan, &m, threads, &[0]), want, "{stem}");
    }
}

/// `for (uint i = 0; i < n; ++i) sum += *w++;` over a constant table, `n` read of `b1`, and a
/// `switch` that takes a pointer to one of three tables: each phi's incoming constant address is
/// its place, in the module's words and in the pipeline's.
#[test]
fn a_pointer_phi_of_constant_tables_reads_them() {
    let walk = "  %g = zext i32 %t to i64
  %ip = getelementptr inbounds i32, ptr addrspace(1) %b1, i64 %g
  %n = load i32, ptr addrspace(1) %ip, align 4
  %none = icmp eq i32 %n, 0
  br i1 %none, label %exit, label %loop
loop:
  %w = phi ptr addrspace(2) [ @table, %entry ], [ %next, %loop ]
  %i = phi i32 [ 0, %entry ], [ %i1, %loop ]
  %s = phi i32 [ 0, %entry ], [ %s1, %loop ]
  %x = load i32, ptr addrspace(2) %w, align 4
  %s1 = add i32 %s, %x
  %next = getelementptr inbounds i32, ptr addrspace(2) %w, i64 1
  %i1 = add i32 %i, 1
  %done = icmp eq i32 %i1, %n
  br i1 %done, label %exit, label %loop
exit:
  %r = phi i32 [ 0, %entry ], [ %s1, %loop ]
  %o = getelementptr inbounds i32, ptr addrspace(1) %b0, i64 %g
  store i32 %r, ptr addrspace(1) %o, align 4
";
    let pick = "  %c = urem i32 %t, 3
  switch i32 %c, label %third [ i32 0, label %first
                                i32 1, label %second ]
first:
  br label %join
second:
  br label %join
third:
  br label %join
join:
  %p = phi ptr addrspace(2) [ @one, %first ], [ @two, %second ], [ @table, %third ]
  %g = zext i32 %t to i64
  %ip = getelementptr inbounds i32, ptr addrspace(1) %b1, i64 %g
  %n = load i32, ptr addrspace(1) %ip, align 4
  %q = getelementptr inbounds i32, ptr addrspace(2) %p, i32 %n
  %x = load i32, ptr addrspace(2) %q, align 4
  %o = getelementptr inbounds i32, ptr addrspace(1) %b0, i64 %g
  store i32 %x, ptr addrspace(1) %o, align 4
";
    for n in [16, 5000] {
        let decls = [
            table("table", 0, n),
            table("one", 6000, 16),
            table("two", 7000, 16),
        ]
        .concat();
        let (walks, picks) = (
            assemble(&kernel("walk", 2, walk, &decls)),
            assemble(&kernel("pick", 2, pick, &decls)),
        );
        let at: Vec<u32> = (0..12).collect();
        let sums: Vec<u32> = (at.iter())
            .map(|&k| (0..k).fold(0u32, |s, i| s.wrapping_add(element(i))))
            .collect();
        let picked: Vec<u32> = (at.iter())
            .map(|&t| element([6000, 7000, 0][t as usize % 3] + t))
            .collect();
        for stem in PROFILES {
            let p = profile(stem).expect("profile");
            for (bc, entry, want) in [(&walks, "walk", &sums), (&picks, "pick", &picked)] {
                let what = format!("{stem} {entry}: {n} words");
                let (a, plan, m) =
                    compile_kept(bc, entry, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
                assert_eq!(pushed(&plan), n == 5000, "{what}");
                assert_eq!(&output(&plan, &m, at.len() as u32, &at), want, "{what}");
            }
        }
    }
}

/// `struct { constant uint *words; uint count; }` in a table of three, at the index `b1[t]`:
/// thread `t` stores the last of the element's words plus their count. `one` reads the two members
/// at their own addresses, `two` through the element's.
#[test]
fn a_table_of_pointers_and_counts_reads_both_at_a_run_time_index() {
    let decls = [
        table("a", 0, 3),
        table("b", 100, 5),
        table("c", 200, 9),
        "@sets = internal addrspace(2) constant [3 x { ptr addrspace(2), i32 }] [{ ptr addrspace(2), i32 } { ptr addrspace(2) @a, i32 3 }, { ptr addrspace(2), i32 } { ptr addrspace(2) @b, i32 5 }, { ptr addrspace(2), i32 } { ptr addrspace(2) @c, i32 9 }], align 8
".to_owned(),
    ]
    .concat();
    let body = |members: &str| {
        format!(
            "  %g = zext i32 %t to i64
  %ip = getelementptr inbounds i32, ptr addrspace(1) %b1, i64 %g
  %i = load i32, ptr addrspace(1) %ip, align 4
  %q = zext i32 %i to i64
{members}  %n = load i32, ptr addrspace(2) %np, align 8
  %w = load ptr addrspace(2), ptr addrspace(2) %wp, align 8
  %e = add i32 %n, -1
  %xp = getelementptr inbounds i32, ptr addrspace(2) %w, i32 %e
  %x = load i32, ptr addrspace(2) %xp, align 4
  %r = add i32 %x, %n
  %o = getelementptr inbounds i32, ptr addrspace(1) %b0, i64 %g
  store i32 %r, ptr addrspace(1) %o, align 4
"
        )
    };
    let one = body(
        "  %np = getelementptr inbounds [3 x { ptr addrspace(2), i32 }], ptr addrspace(2) @sets, i64 0, i64 %q, i32 1
  %wp = getelementptr inbounds [3 x { ptr addrspace(2), i32 }], ptr addrspace(2) @sets, i64 0, i64 %q, i32 0
",
    );
    let two = body(
        "  %f = getelementptr inbounds [3 x { ptr addrspace(2), i32 }], ptr addrspace(2) @sets, i64 0, i64 %q
  %np = getelementptr inbounds { ptr addrspace(2), i32 }, ptr addrspace(2) %f, i64 0, i32 1
  %wp = getelementptr inbounds { ptr addrspace(2), i32 }, ptr addrspace(2) %f, i64 0, i32 0
",
    );
    let input = [2, 0, 1, 1, 2, 0];
    let want: Vec<u32> = (input.iter())
        .map(|&i| [element(2) + 3, element(104) + 5, element(208) + 9][i as usize])
        .collect();
    for (name, body) in [("one", &one), ("two", &two)] {
        let bc = assemble(&kernel(name, 2, body, &decls));
        for stem in PROFILES {
            let p = profile(stem).expect("profile");
            let what = format!("{stem} {name}");
            let (a, plan, m) =
                compile_kept(&bc, name, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            assert_eq!(output(&plan, &m, 6, &input), want, "{what}");
        }
    }
}

/// `constant uint *t[2] = { table, args.p }; b0[t] = t[i & 1][i >> 1];` for `i = b1[2 + t]`, `args.p`
/// the pointer `b1` starts with: a small table and a large one, which are the pipeline's
/// data both, as the array's pointers are addresses.
#[test]
fn a_table_kept_beside_a_loaded_pointer_is_its_address() {
    const FAR: u64 = 0x5_0000_0000;
    let body = "  %q = load ptr addrspace(2), ptr addrspace(1) %b1, align 8
  %both = alloca [2 x ptr addrspace(2)], align 8
  store ptr addrspace(2) @table, ptr %both, align 8
  %s1 = getelementptr inbounds [2 x ptr addrspace(2)], ptr %both, i64 0, i64 1
  store ptr addrspace(2) %q, ptr %s1, align 8
  %g = zext i32 %t to i64
  %ip = getelementptr inbounds [2 x i32], ptr addrspace(1) %b1, i64 1, i64 %g
  %i = load i32, ptr addrspace(1) %ip, align 4
  %w = and i32 %i, 1
  %wx = zext i32 %w to i64
  %sp = getelementptr inbounds [2 x ptr addrspace(2)], ptr %both, i64 0, i64 %wx
  %p = load ptr addrspace(2), ptr %sp, align 8
  %e = lshr i32 %i, 1
  %ex = zext i32 %e to i64
  %xp = getelementptr inbounds i32, ptr addrspace(2) %p, i64 %ex
  %x = load i32, ptr addrspace(2) %xp, align 4
  %o = getelementptr inbounds i32, ptr addrspace(1) %b0, i64 %g
  store i32 %x, ptr addrspace(1) %o, align 4
";
    let far: Vec<u32> = (0..8).map(|i| element(9000 + i)).collect();
    let at = [6u32, 7, 0, 1, 15, 14, 3];
    let mut input = vec![FAR as u32, (FAR >> 32) as u32];
    input.extend(at);
    let want: Vec<u32> = (at.iter())
        .map(|&i| element((i & 1) * 9000 + (i >> 1)))
        .collect();
    for n in [16, 5000] {
        let bc = assemble(&kernel("kept", 2, body, &table("table", 0, n)));
        for stem in PROFILES {
            let p = profile(stem).expect("profile");
            let what = format!("{stem}: {n} words");
            let (a, plan, m) =
                compile_kept(&bc, "kept", &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            assert!(pushed(&plan), "{what}");
            let other = Buffer {
                slot: None,
                address: Some(FAR),
                bytes: far.iter().flat_map(|w| w.to_le_bytes()).collect(),
            };
            let left = output_beside(&plan, &m, (at.len() as u32, &input), Some(other));
            assert_eq!(left, want, "{what}");
        }
    }
}

/// Each kernel of `shader_programs/pointing_constants` reads what the pointers its constants hold
/// name. Where the function loads such a pointer the constants are the pipeline's data, one word of
/// it an address for each pointer they hold, each inside the data and moved with it.
#[test]
fn constants_that_hold_addresses_read_what_they_point_at() {
    let tables: [&[f32]; 3] = [&[1., 2., 3.], &[4., 5., 6., 7., 8.], &[9., 10.]];
    let sum = |of: usize| tables[of].iter().fold(0., |sum: f32, x| sum * 2. + x);
    let pairs = [[0, 1], [2, 0]];
    let which = [0, 1, 2, 1, 0, 1, 2, 0, 1, 0, 0, 2];
    type Of<'a> = &'a dyn Fn(usize, usize) -> f32;
    let kernels: [(&str, Of<'_>, usize); 6] = [
        ("pc_tables", &|i, w| tables[w][i & 1], 0),
        (
            "pc_halves",
            &|i, w| tables[(w & 1) + (i & 1)][(i >> 1) & 1],
            3,
        ),
        ("pc_entries", &|_, w| sum(w), 0),
        (
            "pc_pairs",
            &|i, w| sum(pairs[w & 1][i & 1]) + ((w & 1) + 1) as f32 * 1000.,
            4,
        ),
        ("pc_list", &|_, w| [1234., 34.][w & 1], 3),
        ("pc_places", &|_, w| [5., 1208., 406.][w], 3),
    ];
    let bc = llvm_assemble(&engine_dir().join("../shader_programs/pointing_constants.ll"));
    for stem in PROFILES {
        let p = profile(stem).expect("profile");
        for (name, value, addresses) in kernels {
            let what = format!("{stem} {name}");
            let (a, plan, m) =
                compile_kept(&bc, name, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            let want: Vec<f32> = (which.iter().enumerate())
                .map(|(i, &w)| value(i, w as usize))
                .collect();
            let left = output(&plan, &m, which.len() as u32, &which);
            let left: Vec<f32> = left.into_iter().map(f32::from_bits).collect();
            assert_eq!(left, want, "{what}");
            assert_eq!(a.constant_data.is_some(), addresses > 0, "{what}");
            let Some(data) = &a.constant_data else {
                continue;
            };
            let words = |at: u64| -> Vec<u64> {
                (data.at(at).as_chunks::<8>().0.iter())
                    .map(|word| u64::from_le_bytes(*word))
                    .collect()
            };
            let (low, high) = (words(0), words(1 << 40));
            let moved: Vec<(u64, u64)> = (low.into_iter().zip(high))
                .filter(|(low, high)| low != high)
                .collect();
            assert_eq!(moved.len(), addresses, "{what}: {moved:x?}");
            for (low, high) in moved {
                assert_eq!(high, low + (1 << 40), "{what}");
                assert!(low < data.len() as u64, "{what}: {low}");
            }
        }
    }
}

/// A constant whose address a thread takes as an integer, or leaves in a buffer or in threadgroup memory
/// for another, is the pipeline's data, whose address it has: each kernel of
/// `shader_programs/places_of_constants` is made on each profile, and the first answers how many bytes
/// apart two places are. What the threads read through an address another left is Metal's by the
/// conformance case `addresses-of-constants-that-threads-keep`.
#[test]
fn a_constant_whose_address_is_kept_has_one() {
    let bc = llvm_assemble(&engine_dir().join("../shader_programs/places_of_constants.ll"));
    for (stem, p) in committed_profiles().expect("profiles") {
        for name in ["po_apart", "po_left", "po_shared"] {
            let what = format!("{stem} {name}");
            let (a, plan, m) =
                compile_kept(&bc, name, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            assert!(pushed(&plan), "{what}");
            if name == "po_apart" {
                let left = output(&plan, &m, 6, &[2, 0, 1, 1, 0, 2]);
                assert_eq!(left, [8, 0, 4, 4, 0, 8], "{what}");
            }
        }
    }
}

/// A buffer that a kernel compares and never reads, where the other side may be it, a table of the
/// program, null, another such buffer or a pointer memory holds: each kernel is made on each
/// profile, optimized or not, and the buffer has its slot. What they answer is Metal's by the
/// conformance case `buffers-compared-and-never-read`.
#[test]
fn a_buffer_only_compared_is_one_side_of_a_choice() {
    let bc = llvm_assemble(&engine_dir().join("../shader_programs/buffers_compared.ll"));
    for (stem, p) in committed_profiles().expect("profiles") {
        for name in ["bc_table", "bc_null", "bc_two", "bc_held", "bc_walk"] {
            let what = format!("{stem} {name}");
            let (a, _, _) = compile_kept(&bc, name, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
        }
    }
}

/// A constant's address compared with null or with a buffer's, and one a constant expression makes
/// an integer (`sub i64 %p, ptrtoint (@weights to i64)`, of optimized code and of code without):
/// each kernel is made on each profile. What they answer is Metal's by the conformance case
/// `addresses-of-constants`.
#[test]
fn a_constants_address_is_compared_and_measured() {
    for (fixture, kernels) in [
        (
            "constant_addresses",
            &[
                "ca_kept",
                "ca_passed",
                "ca_either",
                "ca_found",
                "ca_span",
                "ca_apart",
                "ca_held",
            ][..],
        ),
        ("constants_measured", &["cm_bytes", "cm_start"][..]),
    ] {
        let bc = llvm_assemble(&engine_dir().join(format!("../shader_programs/{fixture}.ll")));
        for (stem, p) in committed_profiles().expect("profiles") {
            for name in kernels {
                let what = format!("{stem} {name}");
                let (a, _, _) =
                    compile_kept(&bc, name, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            }
        }
    }
}

/// `b0[t] = ring[b1[t]].next->next->value * 8 + ring[b1[t]].next->value`, over three nodes of one
/// constant that name one another by their addresses in it, the last the first. Written as AIR, as
/// Apple's compiler of Metal does not finish on such a constant (32023.928).
#[test]
fn a_constant_whose_addresses_name_itself_is_followed() {
    let node = "{ ptr addrspace(2), i32 }";
    let nodes: Vec<String> = [(1, 3), (2, 5), (0, 7)]
        .iter()
        .map(|(next, value)| {
            format!(
                "{node} {{ ptr addrspace(2) getelementptr inbounds ([3 x {node}], ptr addrspace(2) @ring, i64 0, i64 {next}), i32 {value} }}"
            )
        })
        .collect();
    let ring = format!(
        "@ring = internal addrspace(2) constant [3 x {node}] [{}], align 8\n",
        nodes.join(", ")
    );
    let body = "  %g = zext i32 %t to i64
  %ip = getelementptr inbounds i32, ptr addrspace(1) %b1, i64 %g
  %i = load i32, ptr addrspace(1) %ip, align 4
  %q = zext i32 %i to i64
  %n0 = getelementptr inbounds [3 x { ptr addrspace(2), i32 }], ptr addrspace(2) @ring, i64 0, i64 %q
  %n1 = load ptr addrspace(2), ptr addrspace(2) %n0, align 8
  %v1p = getelementptr inbounds { ptr addrspace(2), i32 }, ptr addrspace(2) %n1, i64 0, i32 1
  %v1 = load i32, ptr addrspace(2) %v1p, align 8
  %n2 = load ptr addrspace(2), ptr addrspace(2) %n1, align 8
  %v2p = getelementptr inbounds { ptr addrspace(2), i32 }, ptr addrspace(2) %n2, i64 0, i32 1
  %v2 = load i32, ptr addrspace(2) %v2p, align 8
  %m = mul i32 %v2, 8
  %r = add i32 %m, %v1
  %o = getelementptr inbounds i32, ptr addrspace(1) %b0, i64 %g
  store i32 %r, ptr addrspace(1) %o, align 4
";
    let bc = assemble(&kernel("round", 2, body, &ring));
    for stem in PROFILES {
        let p = profile(stem).expect("profile");
        let (a, plan, m) = compile_kept(&bc, "round", &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
        let want = vec![7 * 8 + 5, 3 * 8 + 7, 5 * 8 + 3];
        assert_eq!(output(&plan, &m, 3, &[0, 1, 2]), want, "{stem}");
    }
}

/// A function's pointer that a kernel keeps in a variable, an array or a struct of its own is
/// compared and called on each profile, in a library compiled without optimization too, whose every
/// variable is memory. Each kernel's words are worked out from its source. The conformance cases
/// `functions-chosen-without-optimization` and `functions-in-constants-without-optimization` compare
/// such kernels with Metal's; these do not run on Metal, where one of them faults the M3 Max.
#[test]
fn a_function_kept_in_a_variable_is_compared_and_called() {
    let kernels: [(&str, [u32; 8]); 12] = [
        ("one", [28, 29, 30, 31, 32, 33, 34, 35]),
        ("two", [128, 45, 130, 47, 132, 41, 134, 43]),
        ("branch", [9, 3, 9, 9, 9, 15, 9, 21]),
        ("loop", [128, 3, 9, 47, 132, 15, 9, 43]),
        ("passed", [45, 29, 3, 1001, 45, 29, 3, 1001]),
        ("array", [44, 29, 7, 47, 32, 7, 42, 35]),
        ("task", [45, 31, 15, 4000, 41, 35, 27, 4000]),
        ("swapped", [1920, 222, 1926, 606, 1932, 990, 1938, 1374]),
        ("held", [5, 6, 5, 5, 6, 5, 5, 6]),
        ("picked", [13, 105, 15, 13, 13, 105, 15, 13]),
        ("plan", [134, 121, 134, 21, 134, 121, 134, 21]),
        // Threads 2, 3, 6 and 7 copy the struct into `held`, at 0 or 1; the others elsewhere.
        (
            "beside",
            [
                7500012, 7500012, 3342010, 5143010, 7500012, 7500012, 3346010, 5147010,
            ],
        ),
    ];
    for library in ["function_variables", "function_variables_unoptimized"] {
        let bc = llvm_assemble(&engine_dir().join(format!("../shader_programs/{library}.ll")));
        for (stem, p) in committed_profiles().expect("profiles") {
            for (name, want) in kernels {
                let what = format!("{stem} {library} fv_{name}");
                let (a, plan, m) = compile_kept(&bc, &format!("fv_{name}"), &p)
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
                assert_eq!(output(&plan, &m, 8, &[1]), want, "{what}");
            }
        }
    }
}

/// A pointer that marks a place in one table of the program, or in one threadgroup object, and is only
/// compared, is made on each profile, optimized or not: the table keeps its typed form, and a `phi`
/// takes its places. The kernels' answers are Metal's by the conformance case
/// `places-of-one-table-compared`.
#[test]
fn a_place_in_one_table_is_compared_where_a_branch_moves_it() {
    for library in ["places_marked", "places_marked_unoptimized"] {
        let bc = llvm_assemble(&engine_dir().join(format!("../shader_programs/{library}.ll")));
        for (stem, p) in committed_profiles().expect("profiles") {
            for name in ["pm_moved", "pm_branched", "pm_found", "pm_shared"] {
                let what = format!("{stem} {library} {name}");
                let (a, _, _) =
                    compile_kept(&bc, name, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            }
        }
    }
}
