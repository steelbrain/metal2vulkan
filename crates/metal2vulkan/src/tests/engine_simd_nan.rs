//! A float simdgroup minimum or maximum whose active lanes all hold NaN answers a NaN, as Metal
//! does, never SPIR-V's poison.
//!
//! `OpGroupNonUniformFMin` and `OpGroupNonUniformFMax` are poison where every value the invocation
//! uses is NaN (SPIR-V 3.3.24), which the CPU interpreter models (`spirv::interp`, `Val::Poison`):
//! its next use traps. Each kernel below (inline AIR text, assembled by `llvm-as`) reads a gate and
//! a value per thread, and where the gate is set stores the simdgroup minimum or maximum of the
//! value. The cases: every lane NaN; every lane but one; NaN active lanes beside inactive lanes
//! holding numbers (which are no value of the tangle); NaN lanes beside one infinity; and one
//! simdgroup NaN beside one of numbers, which on `Cluster32` is one 32-lane cluster of a 64-lane
//! subgroup beside the other.
//! Each runs for `float` and `half`, minimum and maximum (AIR spells no simdgroup function of
//! `double`), on the `Direct` profiles, the `Cluster32` one, and the emulated one, at every width
//! the tier allows, in both scheduling orders. A call that carries `nnan` takes no vote: LLVM makes its NaN operand poison already.
//!
//! Where NaN lanes stand beside numbers, the subgroup instruction is handed the reduction's
//! identity in each NaN lane's place, so it never sees a NaN; that is checked on the module's
//! structure, on every tier that emits the instruction, since the interpreter answers the number
//! by the spec either way.
//!
//! `llvm-as` assembles the kernels; a missing tool skips visibly.

use std::collections::BTreeMap;

use metal2vulkan_devtools::loop_kernels;

use crate::device::subgroup::Tier;
use crate::device::DeviceProfile;
use crate::lower::select::Plan;
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::interface::PushLoc;
use crate::pipeline::sym::{PushField, ResourceKind, ResourceSlot, Stage};
use crate::pipeline::testing::{
    compile, compile_kept, link_and_validate, llvm_assemble, profile, typed_module, AssembleError,
    Scratch,
};
use crate::spirv::ids::{ConstId, Value};
use crate::spirv::interp::{
    run, BarrierRule, Buffer, Config, InterpError, Order, Resources, SubgroupSize, TrapKind,
};
use crate::spirv::ir::{
    ConstKind, Constant, ConvOp, GroupArith, GroupInst, GroupOperation, Inst, Type, TypedModule,
    UnOp, ValueOrigin,
};
use crate::spirv::testing::committed_profiles;

/// The word every output starts as, which a thread whose gate is clear keeps.
const UNSET: u32 = 0xABAB_ABAB;

/// The threads of every case: two simdgroups.
const N: usize = 64;

/// The float format a kernel reduces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ty {
    F32,
    F16,
}

impl Ty {
    fn suffix(self) -> &'static str {
        match self {
            Ty::F32 => "f32",
            Ty::F16 => "f16",
        }
    }

    /// The word of `x` (one of [`NUMBERS`], or NaN).
    fn word(self, x: f32) -> u32 {
        match self {
            Ty::F32 => x.to_bits(),
            Ty::F16 if x.is_nan() => 0x7E00,
            Ty::F16 => NUMBERS
                .iter()
                .find(|(v, _)| *v == x)
                .map(|(_, h)| u32::from(*h))
                .expect("a number with half bits"),
        }
    }

    fn is_nan(self, w: u32) -> bool {
        match self {
            Ty::F32 => f32::from_bits(w).is_nan(),
            Ty::F16 => w < 0x1_0000 && w & 0x7C00 == 0x7C00 && w & 0x3FF != 0,
        }
    }

    /// The kernel's lines from `%xw`, the value's word, to `%rw`, the result's word.
    fn ops(self, call: &str, flags: &str) -> String {
        let s = self.suffix();
        match self {
            Ty::F32 => format!(
                "  %x = bitcast i32 %xw to float\n  %s = tail call {flags}float @air.{call}.{s}(float %x) #1\n  %rw = bitcast float %s to i32"
            ),
            Ty::F16 => format!(
                "  %xh = trunc i32 %xw to i16\n  %x = bitcast i16 %xh to half\n  %s = tail call {flags}half @air.{call}.{s}(half %x) #1\n  %sh = bitcast half %s to i16\n  %rw = zext i16 %sh to i32"
            ),
        }
    }

    fn decl(self, call: &str) -> String {
        let (s, t) = match self {
            Ty::F32 => ("f32", "float"),
            Ty::F16 => ("f16", "half"),
        };
        format!("declare {t} @air.{call}.{s}({t}) #1")
    }
}

/// The numbers the cases use, each with its `half` bits.
const NUMBERS: [(f32, u16); 7] = [
    (1.0, 0x3C00),
    (2.0, 0x4000),
    (3.0, 0x4200),
    (5.0, 0x4500),
    (6.0, 0x4600),
    (f32::INFINITY, 0x7C00),
    (f32::NEG_INFINITY, 0xFC00),
];

/// One case: each thread's gate and value.
struct Case {
    what: &'static str,
    on: [bool; N],
    x: [f32; N],
}

fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    out.push(Case {
        what: "every lane NaN",
        on: [true; N],
        x: [f32::NAN; N],
    });
    let mut x = [f32::NAN; N];
    x[7] = 3.0;
    x[40] = 6.0;
    out.push(Case {
        what: "every lane but one NaN",
        on: [true; N],
        x,
    });
    out.push(Case {
        what: "NaN active lanes beside inactive numbers",
        on: std::array::from_fn(|t| t % 2 == 1),
        x: std::array::from_fn(|t| if t % 2 == 1 { f32::NAN } else { 1.0 }),
    });
    // Metal answers the infinity: an M3 Max under macOS 27.0.1, `float` and `half`, safe and fast
    // math.
    out.push(Case {
        what: "NaN lanes beside one infinity",
        on: [true; N],
        x: std::array::from_fn(|t| match t {
            7 => f32::INFINITY,
            40 => f32::NEG_INFINITY,
            _ => f32::NAN,
        }),
    });
    out.push(Case {
        what: "one simdgroup NaN beside one of numbers",
        on: [true; N],
        x: std::array::from_fn(|t| match (t < 32, t % 3) {
            (true, _) => f32::NAN,
            (false, 0) => 2.0,
            (false, _) => 5.0,
        }),
    });
    out
}

/// What thread `t` of case `c` stores: `None` for a NaN, else the result's word.
fn expected(c: &Case, max: bool, t: usize) -> Option<f32> {
    let base = t & !31;
    let numbers = (base..base + 32)
        .filter(|&u| c.on[u])
        .map(|u| c.x[u])
        .filter(|x| !x.is_nan());
    if max {
        numbers.reduce(f32::max)
    } else {
        numbers.reduce(f32::min)
    }
}

/// The module of kernel `name`: `if (limits[t] != 0) out[t] = <op>(limits[64 + t])`.
fn kernel(name: &str, ty: Ty, call: &str, flags: &str) -> Option<Vec<u8>> {
    let body = format!(
        r#"entry:
  %tz = zext i32 %t to i64
  %pg = getelementptr inbounds i32, ptr addrspace(1) %limits, i64 %tz
  %g = load i32, ptr addrspace(1) %pg, align 4
  %on = icmp ne i32 %g, 0
  br i1 %on, label %go, label %done
go:
  %ix = add i32 %t, 64
  %ixz = zext i32 %ix to i64
  %px = getelementptr inbounds i32, ptr addrspace(1) %limits, i64 %ixz
  %xw = load i32, ptr addrspace(1) %px, align 4
{ops}
  %po = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %tz
  store i32 %rw, ptr addrspace(1) %po, align 4
  br label %done
done:
  ret void"#,
        ops = ty.ops(call, flags)
    );
    let text = loop_kernels::module(name, &body)
        .replace("declare i32 @air.simd_sum.u.i32(i32) #1", &ty.decl(call));
    assemble(name, &text)
}

/// The module of vertex function `name`: vertex `vid` stores `<call>` of `b0[vid]`, a `float`,
/// to `b1[vid]`, and returns a zero position.
fn vertex(name: &str, call: &str) -> Option<Vec<u8>> {
    let buffer = |i: u32| {
        format!(
            "!{} = !{{i32 {i}, !\"air.buffer\", !\"air.location_index\", i32 {i}, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"float\", !\"air.arg_name\", !\"b{i}\"}}\n",
            20 + i
        )
    };
    let text = format!(
        "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n\
         target triple = \"air64_v28-apple-macosx26.0.0\"\n\n\
         define <{{ <4 x float> }}> @{name}(ptr addrspace(1) noundef \"air-buffer-no-alias\" %b0, ptr addrspace(1) noundef \"air-buffer-no-alias\" %b1, i32 noundef %vid) {{\n\
         entry:\n  %o = zext i32 %vid to i64\n  \
         %p = getelementptr inbounds float, ptr addrspace(1) %b0, i64 %o\n  \
         %x = load float, ptr addrspace(1) %p, align 4\n  \
         %s = tail call float @air.{call}.f32(float %x) #1\n  \
         %q = getelementptr inbounds float, ptr addrspace(1) %b1, i64 %o\n  \
         store float %s, ptr addrspace(1) %q, align 4\n  \
         %out = insertvalue <{{ <4 x float> }}> undef, <4 x float> zeroinitializer, 0\n  \
         ret <{{ <4 x float> }}> %out\n}}\n\n\
         declare float @air.{call}.f32(float) #1\n\n\
         attributes #1 = {{ convergent mustprogress nounwind willreturn }}\n\n\
         !air.vertex = !{{!9}}\n!air.version = !{{!17}}\n!air.language_version = !{{!18}}\n\
         !9 = !{{ptr @{name}, !10, !11}}\n!10 = !{{!30}}\n\
         !30 = !{{!\"air.position\", !\"air.arg_type_name\", !\"float4\", !\"air.arg_name\", !\"position\"}}\n\
         !11 = !{{!20, !21, !24}}\n{b0}{b1}\
         !24 = !{{i32 2, !\"air.vertex_id\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"vid\"}}\n\
         !17 = !{{i32 2, i32 8, i32 0}}\n!18 = !{{!\"Metal\", i32 4, i32 0, i32 0}}\n",
        b0 = buffer(0),
        b1 = buffer(1),
    );
    assemble(name, &text)
}

/// `text` assembled by `llvm-as`, or `None` (printing `SKIPPED`) where the tool is missing.
fn assemble(name: &str, text: &str) -> Option<Vec<u8>> {
    let scratch = Scratch::new(&format!("m2v-simd-nan-{name}"));
    let path = scratch.path().join("kernel.ll");
    std::fs::write(&path, text).expect("write");
    match llvm_assemble(&path) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {name}: {why}"),
    }
}

fn bytes(w: &[u32]) -> Vec<u8> {
    w.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn words(b: &[u8]) -> Vec<u32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// The output words after one workgroup of [`N`] threads ran `m` (planned as `plan`) over `table`
/// with `lanes`-wide subgroups, identical in both scheduling orders; or the run's error.
fn run_case(
    plan: &Plan,
    m: &TypedModule,
    table: &[u32],
    lanes: SubgroupSize,
) -> Result<Vec<u32>, InterpError> {
    let mut spec = BTreeMap::new();
    spec.extend(crate::pipeline::threadgroup_constants([N as u32, 1, 1]));
    let push = vec![0u8; plan.push.push_range.map_or(0, |(_, end)| end as usize)];
    for f in &plan.push.fields {
        assert!(matches!(f.loc, PushLoc::Push { .. }), "{f:?}");
        assert!(
            super::identity_harness::fills(f.field)
                || matches!(
                    f.field,
                    PushField::SlotBindOffset(_) | PushField::DispatchRegion
                ),
            "unexpected push field {f:?}"
        );
    }
    let slot = |index| {
        Some(ResourceSlot {
            stage: Stage::Kernel,
            kind: ResourceKind::Buffer,
            index,
        })
    };
    let res = Resources {
        buffers: vec![
            Buffer {
                slot: slot(0),
                address: None,
                bytes: bytes(table),
            },
            Buffer {
                slot: slot(1),
                address: None,
                bytes: bytes(&[UNSET; N]),
            },
        ],
        push,
        spec,
    };
    let res = super::identity_harness::bind_plan(plan, res, &BTreeMap::new());
    let mut outs = Vec::new();
    for order in [Order::Forward, Order::Reverse] {
        let cfg = Config {
            workgroups: [1, 1, 1],
            subgroup: lanes,
            order,
            barriers: BarrierRule::Vulkan,
            ..Config::default()
        };
        outs.push(run(m, &cfg, res.clone())?.buffers);
    }
    assert_eq!(outs[0], outs[1], "order independent");
    Ok(words(&outs[0][1]))
}

/// The words of case `c` for format `ty`: the gates, then the values.
fn table(c: &Case, ty: Ty) -> Vec<u32> {
    let gates = c.on.iter().map(|&on| u32::from(on));
    let values = c.x.iter().map(|&x| ty.word(x));
    gates.chain(values).collect()
}

const W32: &[SubgroupSize] = &[SubgroupSize::W32];
const W64: &[SubgroupSize] = &[SubgroupSize::W64];
const EMULATED_WIDTHS: &[SubgroupSize] = &[SubgroupSize::W8, SubgroupSize::W32];

/// A profile the cases run on: its tier and the widths it runs at.
struct Venue {
    stem: &'static str,
    p: DeviceProfile,
    tier: Tier,
    widths: &'static [SubgroupSize],
}

fn venue(stem: &'static str, tier: Tier, widths: &'static [SubgroupSize]) -> Venue {
    Venue {
        stem,
        p: profile(stem).expect("profile"),
        tier,
        widths,
    }
}

/// The `Direct` profiles, the `Cluster32` one, and the emulating one.
fn venues() -> Vec<Venue> {
    vec![
        venue("moltenvk-m3", Tier::Direct, W32),
        venue("amd-780m-radv", Tier::Direct, W32),
        venue("nvidia-rtx50-linux", Tier::Direct, W32),
        Venue {
            stem: "wave64",
            p: super::engine_simd::wave64(),
            tier: Tier::Cluster32,
            widths: W64,
        },
        venue("lavapipe", Tier::Emulated, EMULATED_WIDTHS),
    ]
}

/// Compile kernel `name` on `p`, validate it, and return its plan and module.
fn build(stem: &str, p: &DeviceProfile, bc: &[u8], name: &str) -> (Plan, TypedModule) {
    let a = compile(bc, name, p).unwrap_or_else(|e| panic!("{stem} {name}: {e}"));
    link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem} {name}: {e}"));
    typed_module(bc, name, p).unwrap_or_else(|e| panic!("{stem} {name}: {e}"))
}

/// The module's subgroup `LogicalAnd` reductions, with their group operation.
fn votes(m: &TypedModule) -> Vec<GroupOperation> {
    m.blocks()
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter_map(|n| match &n.inst {
            Inst::Group {
                op:
                    GroupInst::Arith {
                        op: GroupArith::LogicalAnd,
                        group,
                        ..
                    },
                ..
            } => Some(*group),
            _ => None,
        })
        .collect()
}

/// Whether `v` is the infinity of sign `negative` of its float type, in every component of a
/// vector.
fn is_infinity(m: &TypedModule, v: Value, negative: bool) -> bool {
    match m.value(v).map(|d| &d.origin) {
        Ok(ValueOrigin::Const(c)) => const_infinity(m, *c, negative),
        _ => false,
    }
}

fn const_infinity(m: &TypedModule, c: ConstId, negative: bool) -> bool {
    let Ok(def) = m.consts().get(c) else {
        return false;
    };
    let sign = u64::from(negative);
    match &def.kind {
        ConstKind::Plain(Constant::Scalar { ty, bits }) => match m.types().get(*ty) {
            Ok(Type::Float { width: 16 }) => bits.0 == 0x7C00 | (sign << 15),
            Ok(Type::Float { width: 32 }) => bits.0 == 0x7F80_0000 | (sign << 31),
            Ok(Type::Float { width: 64 }) => bits.0 == 0x7FF0_0000_0000_0000 | (sign << 63),
            _ => false,
        },
        ConstKind::Plain(Constant::Composite { parts, .. }) => {
            parts.iter().all(|p| const_infinity(m, *p, negative))
        }
        _ => false,
    }
}

/// Each float subgroup minimum or maximum of `m`, with its group operation and whether its
/// operand is `OpSelect(OpIsNan(x), identity, x)`: the lane's NaN replaced by the reduction's
/// identity, `+inf` for a minimum and `-inf` for a maximum (through one `OpFConvert` where the
/// module holds the select at 16 bits).
fn float_min_max_operands(m: &TypedModule) -> Vec<(GroupArith, GroupOperation, bool)> {
    let defs: BTreeMap<Value, &Inst> = m
        .blocks()
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter_map(|n| Some((n.result?, &n.inst)))
        .collect();
    let mut out = Vec::new();
    for n in m.blocks().iter().flat_map(|b| b.insts.iter()) {
        let Inst::Group {
            op:
                GroupInst::Arith {
                    op: op @ (GroupArith::FMin | GroupArith::FMax),
                    group,
                    value,
                },
            ..
        } = &n.inst
        else {
            continue;
        };
        let operand = match defs.get(value) {
            Some(Inst::Convert {
                op: ConvOp::FConvert,
                a,
                ..
            }) => *a,
            _ => *value,
        };
        let numbers = match defs.get(&operand) {
            Some(Inst::Select { cond, t, f }) => {
                matches!(defs.get(cond), Some(Inst::Unary { op: UnOp::IsNan, a }) if a == f)
                    && is_infinity(m, *t, *op == GroupArith::FMax)
            }
            _ => false,
        };
        out.push((*op, *group, numbers));
    }
    out
}

/// A float simdgroup minimum or maximum without `nnan` hands its subgroup instruction no NaN on
/// every tier that emits one: each lane's NaN operand is the reduction's identity there, `+inf`
/// for a minimum and `-inf` for a maximum, selected by `OpIsNan` of the operand. SPIR-V's
/// `OpGroupNonUniformFMin` and `FMax` choose the number of a NaN and a number, and the Vulkan
/// spec keeps their NaN operands under `SignedZeroInfNanPreserve`, which these entries declare
/// where the device offers it; yet the RTX 2080, the RTX 3090 and the RTX 5080 Laptop GPU
/// answered a NaN or another lane's number for NaN lanes beside numbers under that mode (the
/// runtime's `simd_nan` device test), where Metal answers the minimum or maximum of the
/// numbers. The interpreter follows the spec, so it cannot show that answer; the structure is the
/// check. Where the active lanes hold NaNs beside an infinity, Metal answers the infinity as it
/// answers any number (an M3 Max under macOS 27.0.1: `+inf` for a minimum and a maximum of NaN
/// lanes beside one `+inf` lane, `-inf` beside one `-inf` lane), which the identity gives too
/// (`a_float_simd_min_or_max_of_nan_lanes_alone_answers_nan` runs that case). A call carrying
/// `nnan` reduces its operand as it is. Every committed profile whose kernels take `Direct` or
/// `Cluster32`, the wave64 device (`Cluster32`), and a 4-lane graphics device's vertex function
/// (`PartialFragment`) are checked.
#[test]
fn a_float_simd_min_or_max_hands_its_group_instruction_no_nan() {
    let mut seen = BTreeMap::new();
    let mut check = |stem: &str, p: &DeviceProfile, bc: &[u8], name: &str, nnan: bool| {
        let (a, plan, m) =
            compile_kept(bc, name, p).unwrap_or_else(|e| panic!("{stem} {name}: {e}"));
        link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem} {name}: {e}"));
        let tier = plan.simd.1;
        if !matches!(tier, Tier::Direct | Tier::Cluster32 | Tier::PartialFragment) {
            return;
        }
        let found = float_min_max_operands(&m);
        assert_eq!(found.len(), 1, "{stem} {name} ({tier:?}): {found:?}");
        for (op, group, numbers) in found {
            assert_eq!(
                numbers, !nnan,
                "{stem} {name} ({tier:?}): {op:?} {group:?} reduces the identity for a NaN"
            );
        }
        *seen.entry(format!("{tier:?}")).or_insert(0) += 1;
    };
    let mut profiles = committed_profiles().expect("profiles");
    profiles.push(("wave64".to_owned(), super::engine_simd::wave64()));
    for ty in [Ty::F32, Ty::F16] {
        for call in ["simd_min", "simd_max"] {
            for (flags, nnan) in [("", false), ("nnan ", true)] {
                let name = format!(
                    "ident_{call}_{}{}_k",
                    ty.suffix(),
                    if nnan { "_nnan" } else { "" }
                );
                let Some(bc) = kernel(&name, ty, call, flags) else {
                    return;
                };
                for (stem, p) in &profiles {
                    check(stem, p, &bc, &name, nnan);
                }
            }
        }
    }
    let narrow = super::engine_simd_partly_live::narrow_graphics();
    for call in ["simd_min", "simd_max"] {
        let name = format!("ident_{call}_vertex");
        let Some(bc) = vertex(&name, call) else {
            return;
        };
        check("narrow-graphics", &narrow, &bc, &name, false);
    }
    for tier in ["Direct", "Cluster32", "PartialFragment"] {
        assert!(
            seen.get(tier).is_some_and(|n| *n > 0),
            "no {tier} module: {seen:?}"
        );
    }
}

/// Every case answers a NaN where the active lanes of the thread's simdgroup are all NaN, and the
/// minimum or maximum of the numbers among them elsewhere; a thread whose gate is clear stores
/// nothing.
#[test]
fn a_float_simd_min_or_max_of_nan_lanes_alone_answers_nan() {
    let mut ran = 0;
    for Venue {
        stem,
        p,
        tier,
        widths,
    } in venues()
    {
        for ty in [Ty::F32, Ty::F16] {
            for (call, max) in [("simd_min", false), ("simd_max", true)] {
                let name = format!("nan_{call}_{}_k", ty.suffix());
                let Some(bc) = kernel(&name, ty, call, "") else {
                    return;
                };
                let (plan, m) = build(stem, &p, &bc, &name);
                assert_eq!(plan.simd.1, tier, "{stem} {name}: tier");
                for c in cases() {
                    for &lanes in widths {
                        let got = run_case(&plan, &m, &table(&c, ty), lanes)
                            .unwrap_or_else(|e| panic!("{stem} {name} {} {lanes:?}: {e}", c.what));
                        for (t, g) in got.iter().enumerate() {
                            let at = format!("{stem} {name} {} {lanes:?} thread {t}", c.what);
                            if !c.on[t] {
                                assert_eq!(*g, UNSET, "{at}");
                                continue;
                            }
                            match expected(&c, max, t) {
                                None => assert!(ty.is_nan(*g), "{at}: {g:#x} is no NaN"),
                                Some(x) => assert_eq!(*g, ty.word(x), "{at}"),
                            }
                        }
                        ran += 1;
                    }
                }
            }
        }
    }
    assert!(ran > 0);
}

/// A call without `nnan` votes on its NaN operands in the reduction's own mode (the subgroup on
/// `Direct`, the 32-lane cluster on `Cluster32`), so only the lanes that run it count; one that
/// carries `nnan` takes no vote, and its NaN operands stay the poison LLVM makes them.
#[test]
fn only_a_float_simd_min_without_nnan_votes() {
    for Venue { stem, p, tier, .. } in venues() {
        if tier == Tier::Emulated {
            continue;
        }
        let own_mode = |g: GroupOperation| match tier {
            Tier::Cluster32 => matches!(g, GroupOperation::ClusteredReduce { size: 32, .. }),
            _ => g == GroupOperation::Reduce,
        };
        for (flags, name, want) in [
            ("", "nan_simd_min_f32_k", 1),
            ("nnan ", "nan_simd_min_f32_nnan_k", 0),
        ] {
            let Some(bc) = kernel(name, Ty::F32, "simd_min", flags) else {
                return;
            };
            let (plan, m) = build(stem, &p, &bc, name);
            let found = votes(&m);
            assert_eq!(found.len(), want, "{stem} {name}: votes {found:?}");
            for g in found {
                assert!(own_mode(g), "{stem} {name}: the vote's mode {g:?}");
            }
            if want == 0 {
                let c = &cases()[0];
                let lanes = if tier == Tier::Cluster32 {
                    SubgroupSize::W64
                } else {
                    SubgroupSize::W32
                };
                let e = run_case(&plan, &m, &table(c, Ty::F32), lanes)
                    .expect_err("an nnan minimum of NaN lanes alone is poison");
                assert_eq!(e.trap_kind(), Some(&TrapKind::Poison), "{stem} {name}");
            }
        }
    }
}

/// Every float simdgroup and quad minimum and maximum records `NativeMinMax` on every tier, and an
/// integer one does not.
#[test]
fn float_simd_and_quad_min_and_max_record_native_min_max() {
    let mut all = venues();
    all.push(venue("runtime-floor", Tier::Emulated, &[]));
    for Venue { stem, p, .. } in all {
        for call in ["simd_min", "simd_max", "quad_min", "quad_max"] {
            for ty in [Ty::F32, Ty::F16] {
                let name = format!("note_{call}_{}_k", ty.suffix());
                let Some(bc) = kernel(&name, ty, call, "") else {
                    return;
                };
                let a = compile(&bc, &name, &p).unwrap_or_else(|e| panic!("{stem} {name}: {e}"));
                assert!(
                    a.precision.contains(&PrecisionNote::NativeMinMax),
                    "{stem} {name}: {:?}",
                    a.precision
                );
            }
        }
        let name = "note_simd_min_u32_k";
        let body = "entry:\n  %tz = zext i32 %t to i64\n  %pg = getelementptr inbounds i32, ptr addrspace(1) %limits, i64 %tz\n  %g = load i32, ptr addrspace(1) %pg, align 4\n  %s = tail call i32 @air.simd_min.u.i32(i32 %g) #1\n  %po = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %tz\n  store i32 %s, ptr addrspace(1) %po, align 4\n  ret void";
        let text = loop_kernels::module(name, body).replace(
            "declare i32 @air.simd_sum.u.i32(i32) #1",
            "declare i32 @air.simd_min.u.i32(i32) #1",
        );
        let scratch = Scratch::new("m2v-simd-nan-int");
        let path = scratch.path().join("kernel.ll");
        std::fs::write(&path, text).expect("write");
        let bc = match llvm_assemble(&path) {
            Ok(b) => b,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return;
            }
            Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {name}: {why}"),
        };
        let a = compile(&bc, name, &p).unwrap_or_else(|e| panic!("{stem} {name}: {e}"));
        assert!(
            !a.precision.contains(&PrecisionNote::NativeMinMax),
            "{stem} {name}: {:?}",
            a.precision
        );
    }
}
