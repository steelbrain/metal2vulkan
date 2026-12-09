//! A float simdgroup minimum or maximum whose active lanes all hold NaN answers a NaN, as Metal
//! does, never SPIR-V's poison.
//!
//! `OpGroupNonUniformFMin` and `OpGroupNonUniformFMax` are poison where every value the invocation
//! uses is NaN (SPIR-V 3.3.24), which the CPU interpreter models (`spirv::interp`, `Val::Poison`):
//! its next use traps. Each kernel below (inline AIR text, assembled by `llvm-as`) reads a gate and
//! a value per thread, and where the gate is set stores the simdgroup minimum or maximum of the
//! value. The cases: every lane NaN; every lane but one; NaN active lanes beside inactive lanes
//! holding numbers (which are no value of the tangle); and one simdgroup NaN beside one of
//! numbers, which on `Cluster32` is one 32-lane cluster of a 64-lane subgroup beside the other.
//! Each runs for `float`, `half` and `double`, minimum and maximum, on the `Direct` profiles, the
//! `Cluster32` one, and the emulated one, at every width the tier allows, in both scheduling
//! orders. A call that carries `nnan` takes no vote: LLVM makes its NaN operand poison already.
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
    compile, link_and_validate, llvm_assemble, profile, typed_module, AssembleError, Scratch,
};
use crate::spirv::interp::{
    run, BarrierRule, Buffer, Config, InterpError, Order, Resources, SubgroupSize, TrapKind,
};
use crate::spirv::ir::{GroupArith, GroupInst, GroupOperation, Inst, TypedModule};

/// The word every output starts as, which a thread whose gate is clear keeps.
const UNSET: u32 = 0xABAB_ABAB;

/// The threads of every case: two simdgroups.
const N: usize = 64;

/// The float format a kernel reduces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ty {
    F32,
    F16,
    /// `double`, from the word's `float` widened and narrowed back.
    F64,
}

impl Ty {
    fn suffix(self) -> &'static str {
        match self {
            Ty::F32 => "f32",
            Ty::F16 => "f16",
            Ty::F64 => "f64",
        }
    }

    /// The word of `x` (one of [`NUMBERS`], or NaN).
    fn word(self, x: f32) -> u32 {
        match self {
            Ty::F32 | Ty::F64 => x.to_bits(),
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
            Ty::F32 | Ty::F64 => f32::from_bits(w).is_nan(),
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
            Ty::F64 => format!(
                "  %xf = bitcast i32 %xw to float\n  %x = fpext float %xf to double\n  %s = tail call {flags}double @air.{call}.{s}(double %x) #1\n  %sf = fptrunc double %s to float\n  %rw = bitcast float %sf to i32"
            ),
        }
    }

    fn decl(self, call: &str) -> String {
        let (s, t) = match self {
            Ty::F32 => ("f32", "float"),
            Ty::F16 => ("f16", "half"),
            Ty::F64 => ("f64", "double"),
        };
        format!("declare {t} @air.{call}.{s}({t}) #1")
    }
}

/// The numbers the cases use, each with its `half` bits.
const NUMBERS: [(f32, u16); 5] = [
    (1.0, 0x3C00),
    (2.0, 0x4000),
    (3.0, 0x4200),
    (5.0, 0x4500),
    (6.0, 0x4600),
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

/// A profile the cases run on: its tier, the widths it runs at, and whether it lowers `double`.
struct Venue {
    stem: &'static str,
    p: DeviceProfile,
    tier: Tier,
    widths: &'static [SubgroupSize],
    double: bool,
}

fn venue(stem: &'static str, tier: Tier, widths: &'static [SubgroupSize], double: bool) -> Venue {
    Venue {
        stem,
        p: profile(stem).expect("profile"),
        tier,
        widths,
        double,
    }
}

/// The `Direct` profiles, the `Cluster32` one, and the emulating one.
fn venues() -> Vec<Venue> {
    vec![
        venue("moltenvk-m3", Tier::Direct, W32, false),
        venue("amd-780m-radv", Tier::Direct, W32, true),
        venue("nvidia-rtx50-linux", Tier::Direct, W32, true),
        Venue {
            stem: "wave64",
            p: super::engine_simd::wave64(),
            tier: Tier::Cluster32,
            widths: W64,
            double: true,
        },
        venue("lavapipe", Tier::Emulated, EMULATED_WIDTHS, true),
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
        double,
    } in venues()
    {
        for ty in [Ty::F32, Ty::F16, Ty::F64] {
            if ty == Ty::F64 && !double {
                continue;
            }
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
    all.push(venue("runtime-floor", Tier::Emulated, &[], false));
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
