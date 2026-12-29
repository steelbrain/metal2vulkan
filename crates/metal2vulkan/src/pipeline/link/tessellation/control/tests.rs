//! The control stage's factor rules run in the interpreter against a model of Metal's stated rules:
//! the half decode over every `half`, the triangle and quad layouts, the cull, the scale, each
//! partition's clamp, `pow2`'s rounding, and the step functions' addresses from the pushed
//! address; and its patch index and control-point elements against Metal's (Metal probes on an M4
//! and an M3 Max).

use super::*;
use crate::float16::{f16_bits_to_f32, f32_to_f16_bits};
use crate::pipeline::sym::{ResourceKind, ResourceSlot, Stage};
use crate::pipeline::testing::{le_bytes, le_words};
use crate::spirv::interp::{run, Buffer, Config, Resources};
use crate::spirv::ir::{natural_layout, LayoutRule, StorageClass};

fn out_slot() -> ResourceSlot {
    ResourceSlot {
        stage: Stage::Kernel,
        kind: ResourceKind::Buffer,
        index: 0,
    }
}

/// The test's input buffer (a `Block { uint[] }` storage buffer).
fn in_slot() -> ResourceSlot {
    ResourceSlot {
        stage: Stage::Kernel,
        kind: ResourceKind::Buffer,
        index: 1,
    }
}

/// Word `index` of `buffer`, a `Block { uint[] }` storage buffer.
fn word(fb: &mut FunctionBuilder<'_>, buffer: GlobalId, index: Value) -> BResult<Value> {
    let base = fb.module().global_value(buffer)?;
    let zero = fb.u32_value(0)?;
    let ptr = fb.access_chain(base, &[zero, index])?;
    fb.load(ptr, MemAccess::default())
}

/// A `Block { uint[] }` storage buffer at the output slot.
fn out_buffer(mb: &mut ModuleBuilder) -> BResult<GlobalId> {
    let u32_ = mb.ty(Type::Int {
        width: 32,
        signed: false,
    })?;
    let words = mb.ty(Type::RuntimeArray {
        elem: u32_,
        stride: Some(4),
    })?;
    let layout = natural_layout(mb.types(), LayoutRule::Std430, true, &[words])?;
    let block = mb.ty(Type::Struct {
        members: [words].into(),
        layout: Some(layout),
    })?;
    mb.resource(out_slot(), StorageClass::StorageBuffer, block)
}

/// Store the bits of the `float` `v` as word `index` of `out`.
fn store(fb: &mut FunctionBuilder<'_>, out: GlobalId, index: Value, v: Value) -> BResult<()> {
    let u32_ = uint(fb)?;
    let bits = fb.convert(ConvOp::Bitcast, v, u32_)?;
    let base = fb.module().global_value(out)?;
    let zero = fb.u32_value(0)?;
    let ptr = fb.access_chain(base, &[zero, index])?;
    fb.store(ptr, bits, MemAccess::default())
}

/// `GlobalInvocationId` component `lane`.
fn global_id(fb: &mut FunctionBuilder<'_>, lane: u32) -> BResult<Value> {
    let u32_ = uint(fb)?;
    let v3 = fb.module().ty(Type::Vector { elem: u32_, len: 3 })?;
    let g = fb
        .module()
        .builtin(crate::spv::BuiltIn::GlobalInvocationId, IoDir::Input, v3)?;
    let ptr = fb.module().global_value(g)?;
    let v = fb.load(ptr, MemAccess::default())?;
    fb.composite_extract(v, &[lane])
}

/// A compute module of one invocation per workgroup running `body`, which declares its globals
/// and returns the entry's body.
fn kernel(
    body: impl FnOnce(
        &mut ModuleBuilder,
    ) -> BResult<Box<dyn FnOnce(&mut FunctionBuilder<'_>) -> BResult<()>>>,
) -> TypedModule {
    let mut mb = ModuleBuilder::new();
    let run_body = body(&mut mb).expect("declarations");
    let void = mb.ty(Type::Void).expect("void");
    let mut fb = mb.function(void).expect("function");
    run_body(&mut fb).expect("body");
    fb.ret(None).expect("ret");
    let f = fb.finish().expect("finish");
    mb.entry(
        ExecModel::GLCompute,
        f,
        vec![ExecMode::LocalSize { x: 1, y: 1, z: 1 }],
    )
    .expect("entry");
    mb.finalize().expect("finalize")
}

/// Every finite non-negative `half` decodes to its exact `float` (subnormals included), and the
/// bits of an infinity or a NaN, which the control stage never decodes, still decode to a finite
/// `float`.
#[test]
fn every_finite_positive_half_decodes_exactly() {
    let m = kernel(|mb| {
        let input = {
            let u32_ = mb.ty(Type::Int {
                width: 32,
                signed: false,
            })?;
            let words = mb.ty(Type::RuntimeArray {
                elem: u32_,
                stride: Some(4),
            })?;
            let layout = natural_layout(mb.types(), LayoutRule::Std430, true, &[words])?;
            let block = mb.ty(Type::Struct {
                members: [words].into(),
                layout: Some(layout),
            })?;
            mb.resource(in_slot(), StorageClass::StorageBuffer, block)?
        };
        let out = out_buffer(mb)?;
        Ok(Box::new(move |fb: &mut FunctionBuilder<'_>| {
            let i = global_id(fb, 0)?;
            let w = word(fb, input, i)?;
            let mask = fb.u32_value(0xffff)?;
            let lo = fb.binary(BinOp::BitwiseAnd, w, mask)?;
            let sixteen = fb.u32_value(16)?;
            let hi = fb.binary(BinOp::ShiftRightLogical, w, sixteen)?;
            let two = fb.u32_value(2)?;
            let at = fb.binary(BinOp::IMul, i, two)?;
            let lo = half_value(fb, lo)?;
            store(fb, out, at, lo)?;
            let one = fb.u32_value(1)?;
            let at = fb.binary(BinOp::IAdd, at, one)?;
            let hi = half_value(fb, hi)?;
            store(fb, out, at, hi)
        }))
    });
    let input: Vec<u32> = (0..0x4000u32)
        .map(|i| (2 * i) | ((2 * i + 1) << 16))
        .collect();
    let res = Resources {
        buffers: vec![
            Buffer {
                slot: Some(in_slot()),
                address: None,
                bytes: le_bytes(&input),
            },
            Buffer {
                slot: Some(out_slot()),
                address: None,
                bytes: vec![0; 0x8000 * 4],
            },
        ],
        ..Resources::default()
    };
    let cfg = Config {
        workgroups: [0x4000, 1, 1],
        step_limit: u64::MAX,
        ..Config::default()
    };
    let o = run(&m, &cfg, res).expect("run");
    for (h, got) in le_words(&o.buffers[1]).into_iter().enumerate() {
        let want = f16_bits_to_f32(h as u16);
        if want.is_finite() {
            assert_eq!(got, want.to_bits(), "half {h:#06x}");
        } else {
            assert!(f32::from_bits(got).is_finite(), "half {h:#06x}: {got:#x}");
        }
    }
}

/// Metal's stated rules for one patch's `halves` (edges then insides) under `c` and `scale`:
/// the outer and inner levels Vulkan receives.
fn model(c: &Control, halves: &[u16], scale: f32) -> (Vec<f32>, Vec<f32>) {
    let (edges, _) = c.counts();
    let values: Vec<f32> = halves.iter().map(|&h| f16_bits_to_f32(h)).collect();
    let culled = values[..edges].iter().any(|v| v.is_nan() || *v <= 0.0);
    let (lo, hi) = c.range();
    let levels: Vec<f32> = values
        .iter()
        .map(|&v| {
            let v = if c.scale_enabled || c.commands {
                v * scale
            } else {
                v
            };
            let v = if v >= lo { v } else { lo };
            let v = if v <= hi { v } else { hi };
            match c.partition {
                Partition::Pow2 => (v.ceil() as u32).next_power_of_two() as f32,
                Partition::Integer if c.scale_enabled || c.commands => v.ceil(),
                _ => v,
            }
        })
        .collect();
    let outer = if culled {
        vec![0.0; edges]
    } else {
        levels[..edges].to_vec()
    };
    (outer, levels[edges..].to_vec())
}

fn control(domain: PatchDomain, partition: Partition, max_factor: u32) -> Control {
    Control {
        domain,
        partition,
        winding: Winding::Clockwise,
        max_factor,
        step: Step::PerPatch,
        scale_enabled: false,
        commands: false,
        push_offset: 0,
        control_points: 3,
        index_type: IndexType::None,
        base_instance: false,
        records: false,
    }
}

/// The device address of the factors in the runs: past 2^32, so a read that dropped the high word
/// would miss them.
const FACTORS: u64 = 0x0000_0012_3450_0000;

/// The factor buffer's words for `patches` patches of `halves` each, packed from `offset`
/// bytes, each patch `Control::factor_bytes` apart.
fn pack(domain: PatchDomain, offset: u32, patches: &[Vec<u16>]) -> Vec<u32> {
    let size = Control::factor_bytes(domain) as usize;
    let mut bytes = vec![0u8; offset as usize + size * patches.len()];
    for (p, halves) in patches.iter().enumerate() {
        for (k, h) in halves.iter().enumerate() {
            let at = offset as usize + p * size + 2 * k;
            bytes[at..at + 2].copy_from_slice(&h.to_le_bytes());
        }
    }
    bytes.resize(bytes.len().next_multiple_of(4), 0);
    le_words(&bytes)
}

/// The levels [`levels`] computes for patches `0..patches` of instances `0..instances` with
/// `factors` bound and `push` (residual offset, instance stride, scale) pushed: per invocation,
/// the outer levels then the inner ones, as `float`s. The factors are at [`FACTORS`], and the
/// pushed address is it plus the offset.
fn run_levels(
    c: &Control,
    factors: &[u32],
    push: (u32, u32, f32),
    patches: u32,
    instances: u32,
) -> Vec<Vec<f32>> {
    let (edges, insides) = c.counts();
    let per = (edges + insides) as u32;
    let cc = *c;
    let m = kernel(move |mb| {
        let src = declare_sources(mb, &cc)?;
        let out = out_buffer(mb)?;
        Ok(Box::new(move |fb: &mut FunctionBuilder<'_>| {
            let patch = global_id(fb, 0)?;
            let instance = global_id(fb, 1)?;
            let (outer, inner) = levels(fb, &cc, &src, patch, instance)?;
            let count = fb.u32_value(patches)?;
            let row = fb.binary(BinOp::IMul, instance, count)?;
            let row = fb.binary(BinOp::IAdd, row, patch)?;
            let width = fb.u32_value(per)?;
            let first = fb.binary(BinOp::IMul, row, width)?;
            for (k, v) in outer.into_iter().chain(inner).enumerate() {
                let offset = fb.u32_value(k as u32)?;
                let at = fb.binary(BinOp::IAdd, first, offset)?;
                store(fb, out, at, v)?;
            }
            Ok(())
        }))
    });
    let mut push_bytes = vec![0u8; c.push_offset as usize];
    push_bytes.extend((FACTORS + u64::from(push.0)).to_le_bytes());
    push_bytes.extend(push.1.to_le_bytes());
    push_bytes.extend(push.2.to_bits().to_le_bytes());
    // No patch index buffer.
    push_bytes.extend(0u64.to_le_bytes());
    let res = Resources {
        buffers: vec![
            Buffer {
                slot: None,
                address: Some(FACTORS),
                bytes: le_bytes(factors),
            },
            Buffer {
                slot: Some(out_slot()),
                address: None,
                bytes: vec![0; (patches * instances * per * 4) as usize],
            },
        ],
        push: push_bytes,
        ..Resources::default()
    };
    let cfg = Config {
        workgroups: [patches, instances, 1],
        step_limit: u64::MAX,
        ..Config::default()
    };
    let o = run(&m, &cfg, res).expect("run");
    le_words(&o.buffers[1])
        .chunks(per as usize)
        .map(|w| w.iter().map(|b| f32::from_bits(*b)).collect())
        .collect()
}

fn expect(c: &Control, halves: &[u16], scale: f32) -> Vec<f32> {
    let (outer, inner) = model(c, halves, scale);
    outer.into_iter().chain(inner).collect()
}

fn h(v: f32) -> u16 {
    f32_to_f16_bits(v)
}

/// Each domain's layout: edge `k` is outer level `k`, inside `k` inner level `k`, halves low
/// first; values inside the range pass unchanged (integer partition, max 64).
#[test]
fn factor_layouts_map_lane_for_lane() {
    for (domain, halves) in [
        (
            PatchDomain::Triangle,
            vec![h(2.0), h(3.5), h(5.25), h(7.75)],
        ),
        (
            PatchDomain::Quad,
            vec![h(2.0), h(3.5), h(5.25), h(7.75), h(9.5), h(11.0)],
        ),
    ] {
        let c = control(domain, Partition::Integer, 64);
        let got = run_levels(
            &c,
            &pack(domain, 0, std::slice::from_ref(&halves)),
            (0, 0, 1.0),
            1,
            1,
        );
        let values: Vec<f32> = halves.iter().map(|&x| f16_bits_to_f32(x)).collect();
        assert_eq!(got, vec![values], "{domain:?}");
    }
}

/// A zero, negative, negative-zero, or NaN edge factor culls (every outer level 0), an inside
/// factor never does, and a subnormal positive edge factor does not.
#[test]
fn a_non_positive_or_nan_edge_factor_culls() {
    let nan = 0x7e00;
    let cases: Vec<Vec<u16>> = vec![
        vec![h(0.0), h(4.0), h(4.0), h(4.0)],
        vec![h(4.0), h(-1.0), h(4.0), h(4.0)],
        vec![h(4.0), h(4.0), 0x8000, h(4.0)],
        vec![h(4.0), nan, h(4.0), h(4.0)],
        vec![h(4.0), h(4.0), h(4.0), nan],
        vec![h(4.0), h(4.0), h(4.0), h(-3.0)],
        vec![0x0001, h(4.0), h(4.0), h(4.0)],
        vec![h(4.0), h(4.0), h(4.0), 0xfc00],
    ];
    let c = control(PatchDomain::Triangle, Partition::Integer, 16);
    let got = run_levels(
        &c,
        &pack(PatchDomain::Triangle, 0, &cases),
        (0, 0, 1.0),
        cases.len() as u32,
        1,
    );
    let culled: Vec<bool> = got.iter().map(|l| l[..3] == [0.0; 3]).collect();
    assert_eq!(culled, [true, true, true, true, false, false, false, false]);
    for (halves, got) in cases.iter().zip(&got) {
        assert_eq!(got, &expect(&c, halves, 1.0), "{halves:x?}");
    }
    // A NaN or negative inside factor takes the range's lower end; a subnormal edge factor
    // clamps up to it.
    assert_eq!(got[4][3], 1.0);
    assert_eq!(got[5][3], 1.0);
    assert_eq!(got[6][0], 1.0);
}

/// Each partition's range and `pow2`'s rounding, for a quad, at several maxima.
#[test]
fn each_partition_clamps_and_rounds_as_metal_states() {
    let values = [
        0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 5.5, 7.0, 9.0, 15.0, 16.0, 17.0, 31.5, 33.0, 64.0,
        100.0, 65504.0,
    ];
    let infinity = 0x7c00;
    let mut halves: Vec<u16> = values.iter().map(|&v| h(v)).collect();
    halves.push(infinity);
    // Six lanes a patch: pad to whole patches with 1.0.
    while !halves.len().is_multiple_of(6) {
        halves.push(h(1.0));
    }
    let patches: Vec<Vec<u16>> = halves.chunks(6).map(<[u16]>::to_vec).collect();
    for partition in [
        Partition::Pow2,
        Partition::Integer,
        Partition::FractionalOdd,
        Partition::FractionalEven,
    ] {
        for max in [2, 16, 64] {
            let c = control(PatchDomain::Quad, partition, max);
            let got = run_levels(
                &c,
                &pack(PatchDomain::Quad, 0, &patches),
                (0, 0, 1.0),
                patches.len() as u32,
                1,
            );
            for (p, row) in patches.iter().zip(&got) {
                assert_eq!(row, &expect(&c, p, 1.0), "{partition:?} max {max}: {p:x?}");
            }
        }
    }
    // Spot values: `pow2` rounds 5.5 up to 8 and 17 to 32; fractional odd's top is max - 1.
    let c = control(PatchDomain::Quad, Partition::Pow2, 64);
    let row = run_levels(
        &c,
        &pack(
            PatchDomain::Quad,
            0,
            &[vec![h(5.5), h(17.0), h(1.0), h(3.0), h(0.5), h(64.0)]],
        ),
        (0, 0, 1.0),
        1,
        1,
    );
    assert_eq!(row[0], [8.0, 32.0, 1.0, 4.0, 1.0, 64.0]);
    let c = control(PatchDomain::Quad, Partition::FractionalOdd, 16);
    let row = run_levels(
        &c,
        &pack(
            PatchDomain::Quad,
            0,
            &[vec![h(20.0), h(0.5), h(15.5), h(3.0), h(1.0), h(16.0)]],
        ),
        (0, 0, 1.0),
        1,
        1,
    );
    assert_eq!(row[0], [15.0, 1.0, 15.0, 3.0, 1.0, 15.0]);
    let c = control(PatchDomain::Quad, Partition::FractionalEven, 16);
    let row = run_levels(
        &c,
        &pack(
            PatchDomain::Quad,
            0,
            &[vec![h(1.0), h(0.5), h(15.5), h(3.0), h(1.5), h(99.0)]],
        ),
        (0, 0, 1.0),
        1,
        1,
    );
    assert_eq!(row[0], [2.0, 2.0, 15.5, 3.0, 2.0, 16.0]);
}

/// With the scale enabled every factor is multiplied before the clamp, and a culled patch stays
/// culled whatever the scale; without it the pushed scale is not read. A command's scale, pushed at
/// the same place without an index type, does what the encoder's does.
#[test]
fn the_scale_multiplies_before_the_clamp() {
    let patches = vec![
        vec![h(2.0), h(3.0), h(4.0), h(1.5)],
        vec![h(0.0), h(3.0), h(4.0), h(1.5)],
        vec![h(40.0), h(0.25), h(4.0), h(0.5)],
    ];
    for (enabled, commands, scale) in [
        (true, false, 0.5),
        (true, false, 3.0),
        (false, false, 3.0),
        (false, true, 0.5),
        (false, true, 3.0),
    ] {
        let mut c = control(PatchDomain::Triangle, Partition::FractionalEven, 64);
        (c.scale_enabled, c.commands) = (enabled, commands);
        let got = run_levels(
            &c,
            &pack(PatchDomain::Triangle, 0, &patches),
            (0, 0, scale),
            3,
            1,
        );
        for (p, row) in patches.iter().zip(&got) {
            assert_eq!(
                row,
                &expect(&c, p, scale),
                "scale {enabled} {commands} {scale}: {p:x?}"
            );
        }
    }
}

/// A stage that reads its command's record multiplies by the scale the record holds past its slot
/// words, and pushes none: here a command of two vertex slots and one fragment slot, its factors'
/// address and its scale at their places and every other byte set.
#[test]
fn a_stage_that_reads_its_record_scales_by_the_records() {
    const RECORD: u64 = 0x0000_0045_6780_0000;
    let patch = vec![h(2.0), h(3.0), h(4.0), h(1.5)];
    let layout = IndirectDrawLayout::new(2, 1).expect("a layout");
    let c = Control {
        commands: true,
        records: true,
        ..control(PatchDomain::Triangle, Partition::Integer, 16)
    };
    assert!(!(c.fields().iter()).any(|(f, _)| *f == PushField::TessellationFactorScale));
    for scale in [0.5f32, 1.0, 3.0] {
        let m = kernel(move |mb| {
            let src = declare_sources(mb, &c)?;
            let out = out_buffer(mb)?;
            Ok(Box::new(move |fb: &mut FunctionBuilder<'_>| {
                let word = fb.u32_value(layout.push_word(false, false))?;
                let src = Sources {
                    record: Some((fb.u64_value(RECORD)?, word)),
                    ..src
                };
                let zero = fb.u32_value(0)?;
                let (outer, inner) = levels(fb, &c, &src, zero, zero)?;
                for (k, v) in outer.into_iter().chain(inner).enumerate() {
                    let at = fb.u32_value(k as u32)?;
                    store(fb, out, at, v)?;
                }
                Ok(())
            }))
        });
        let mut record = vec![0xff; layout.stride() as usize];
        let at = layout.factors() as usize;
        record[at..at + 8].copy_from_slice(&FACTORS.to_le_bytes());
        let at = layout.factor_scale() as usize;
        record[at..at + 4]
            .copy_from_slice(&IndirectDrawLayout::patch_word(scale, 32).to_le_bytes());
        let held = |address, bytes| Buffer {
            slot: None,
            address: Some(address),
            bytes,
        };
        let factors = pack(PatchDomain::Triangle, 0, std::slice::from_ref(&patch));
        let res = Resources {
            buffers: vec![
                held(FACTORS, le_bytes(&factors)),
                held(RECORD, record),
                Buffer {
                    slot: Some(out_slot()),
                    address: None,
                    bytes: vec![0; 16],
                },
            ],
            push: vec![0xff; PUSH_BYTES as usize],
            ..Resources::default()
        };
        let o = run(&m, &Config::default(), res).expect("run");
        let got: Vec<f32> = (le_words(&o.buffers[2]).into_iter())
            .map(f32::from_bits)
            .collect();
        assert_eq!(got, expect(&c, &patch, scale), "{scale}");
    }
}

/// A scaled `integer` level is rounded up to an integer by the stage, so a driver that holds the
/// levels at `half` precision (MoltenVK) takes it exactly: factor `0x47F3` by the `half` scale
/// `0x3007` is 1.000445 in `float`, which `half` rounds to 1.0 (one segment), where Metal draws
/// two; the stage writes 2. Unscaled, a level is the factor, a `half` already; a scaled fractional
/// level stays the product.
#[test]
fn a_scaled_integer_level_is_rounded_up_to_a_half() {
    let scale = f16_bits_to_f32(0x3007);
    let factor = f16_bits_to_f32(0x47f3);
    assert_eq!(f16_bits_to_f32(f32_to_f16_bits(factor * scale)), 1.0);
    let patch = vec![vec![0x47f3, 0x47f3, 0x47f3, 0x47f3]];
    for (partition, enabled, level) in [
        (Partition::Integer, true, 2.0),
        (Partition::Integer, false, factor),
        (Partition::FractionalOdd, true, factor * scale),
    ] {
        let mut c = control(PatchDomain::Triangle, partition, 64);
        c.scale_enabled = enabled;
        let got = run_levels(
            &c,
            &pack(PatchDomain::Triangle, 0, &patch),
            (0, 0, scale),
            1,
            1,
        );
        assert_eq!(got[0], [level; 4], "{partition:?} scaled {enabled}");
    }
}

/// Each step function's address: the pushed address, `+ patch · size` per patch, `+ instance ·
/// stride` per instance.
#[test]
fn each_step_function_addresses_its_factors() {
    let domain = PatchDomain::Quad;
    let (patches, instances) = (3u32, 2u32);
    let (offset, stride) = (8u32, 40u32);
    // Patch `p` of instance `i` at `offset + p · 12 + i · stride` holds factors `1 + 2p + 7i`.
    let value = |p: u32, i: u32| h(1.0 + 2.0 * p as f32 + 7.0 * i as f32);
    let mut bytes = vec![0u8; (offset + stride * instances + 12 * patches) as usize];
    for i in 0..instances {
        for p in 0..patches {
            for k in 0..6 {
                let at = (offset + stride * i + 12 * p + 2 * k) as usize;
                bytes[at..at + 2].copy_from_slice(&value(p, i).to_le_bytes());
            }
        }
    }
    bytes.resize(bytes.len().next_multiple_of(4), 0);
    let factors = le_words(&bytes);
    for step in [
        Step::Constant,
        Step::PerPatch,
        Step::PerInstance,
        Step::PerPatchAndPerInstance,
    ] {
        let mut c = control(domain, Partition::FractionalEven, 64);
        c.step = step;
        // A multiple of 8, as link places the stage's fields (`Control::push_bytes`): the
        // factors' address is a `u64`.
        c.push_offset = 24;
        let got = run_levels(&c, &factors, (offset, stride, 1.0), patches, instances);
        for i in 0..instances {
            for p in 0..patches {
                let (pp, ii) = match step {
                    Step::Constant => (0, 0),
                    Step::PerPatch => (p, 0),
                    Step::PerInstance => (0, i),
                    _ => (p, i),
                };
                let want = expect(&c, &[value(pp, ii); 6], 1.0);
                assert_eq!(got[(i * patches + p) as usize], want, "{step:?} {p} {i}");
            }
        }
    }
}

/// Factors at any even byte are read from that byte, each `half` its own: an offset or an instance
/// stride 2 past a multiple of 4, which plain Metal reads at that byte (Metal probe case
/// `factor_offset_2` on an M4), as one at a multiple of 4, for each step function and both domains.
/// Each `half` of the buffer is a distinct factor, so a read one `half` off answers other levels.
#[test]
fn factors_at_an_even_byte_are_read_from_it() {
    let (patches, instances) = (2u32, 2u32);
    // `half` `j` of the buffer is the factor `1 + j`, up to 48 of them.
    let bytes: Vec<u8> = (0..48u16)
        .flat_map(|j| h(1.0 + f32::from(j)).to_le_bytes())
        .collect();
    let factors = le_words(&bytes);
    for domain in [PatchDomain::Triangle, PatchDomain::Quad] {
        let size = Control::factor_bytes(domain);
        let (edges, insides) = control(domain, Partition::Integer, 64).counts();
        for (offset, stride) in [(2u32, 2u32), (6, 30), (0, 26), (4, 2), (10, 0)] {
            for step in [
                Step::Constant,
                Step::PerPatch,
                Step::PerInstance,
                Step::PerPatchAndPerInstance,
            ] {
                let mut c = control(domain, Partition::Integer, 64);
                c.step = step;
                let got = run_levels(&c, &factors, (offset, stride, 1.0), patches, instances);
                for i in 0..instances {
                    for p in 0..patches {
                        let mut at = offset;
                        if matches!(step, Step::PerPatch | Step::PerPatchAndPerInstance) {
                            at += p * size;
                        }
                        if matches!(step, Step::PerInstance | Step::PerPatchAndPerInstance) {
                            at += i * stride;
                        }
                        let first = (at / 2) as usize;
                        let halves: Vec<u16> = (first..first + edges + insides)
                            .map(|j| h(1.0 + j as f32))
                            .collect();
                        let want = expect(&c, &halves, 1.0);
                        assert_eq!(
                            got[(i * patches + p) as usize],
                            want,
                            "{domain:?} {step:?} offset {offset} stride {stride} patch {p} \
                             instance {i}"
                        );
                    }
                }
            }
        }
    }
}

/// The address form's push fields: the factors' address at the stage's offset, a `u64`; the
/// stride and the scale where the stage reads them, or the control-point indices' address under
/// a control-point index type; and the patch indices' address. Its push range is
/// [`PUSH_BYTES`]. Under an index type the scale, a command's too, then the stride and the draw's
/// count of control points lie past the three addresses, those the stage reads.
#[test]
fn the_address_form_pushes_the_addresses_and_what_it_reads() {
    use crate::pipeline::sym::PushField as F;
    let (factors, patches) = (
        (F::TessellationFactorAddress, 0),
        (F::PatchIndexAddress, 16),
    );
    let of = |step, scale_enabled, index_type, records| Control {
        step,
        scale_enabled,
        index_type,
        records,
        ..control(PatchDomain::Triangle, Partition::Integer, 16)
    };
    for (step, scale, index_type, fields) in [
        (
            Step::PerPatch,
            false,
            IndexType::None,
            vec![factors, patches],
        ),
        (
            Step::Constant,
            true,
            IndexType::None,
            vec![factors, (F::TessellationFactorScale, 12), patches],
        ),
        (
            Step::PerInstance,
            false,
            IndexType::None,
            vec![factors, (F::TessellationFactorInstanceStride, 8), patches],
        ),
        (
            Step::PerPatch,
            false,
            IndexType::UInt16,
            vec![factors, (F::ControlPointIndexAddress, 8), patches],
        ),
        (
            Step::Constant,
            false,
            IndexType::UInt32,
            vec![factors, (F::ControlPointIndexAddress, 8), patches],
        ),
    ] {
        let what = format!("{step:?} {scale} {index_type:?}");
        let c = of(step, scale, index_type, false);
        assert_eq!(c.fields(), fields, "{what}");
        assert_eq!(c.push_bytes(), (PUSH_BYTES, 8), "{what}");
    }
    let scale = |at| (F::TessellationFactorScale, at);
    let points = (F::ControlPointIndexAddress, 8);
    for (index_type, fields, bytes) in [
        (
            IndexType::None,
            vec![factors, scale(12), patches],
            PUSH_BYTES,
        ),
        (
            IndexType::UInt16,
            vec![factors, points, patches, scale(24)],
            COMMAND_PUSH_BYTES,
        ),
    ] {
        let c = Control {
            commands: true,
            ..of(Step::PerPatch, false, index_type, false)
        };
        assert_eq!(c.fields(), fields, "a command's: {index_type:?}");
        assert_eq!(c.push_bytes(), (bytes, 8), "a command's: {index_type:?}");
    }
    // The draw's count of control points lies past the rest where the function states none.
    let c = Control {
        control_points: 0,
        ..of(Step::PerPatch, false, IndexType::UInt16, false)
    };
    let count = (F::PatchControlPoints, 24);
    assert_eq!(c.fields(), [factors, points, patches, count]);
    assert_eq!(c.push_bytes(), (COMMAND_PUSH_BYTES, 8));
    // A command's lies in the word of its scale.
    let c = Control {
        commands: true,
        ..c
    };
    assert_eq!(c.fields(), [factors, points, patches, scale(24)]);
    // Beside the control points' indices the scale and the stride lie past the three addresses,
    // and that count past them.
    let stride = |at| (F::TessellationFactorInstanceStride, at);
    for (step, scaled, rest) in [
        (Step::PerInstance, false, vec![stride(24)]),
        (Step::PerPatchAndPerInstance, false, vec![stride(24)]),
        (Step::PerPatch, true, vec![scale(24)]),
        (Step::PerInstance, true, vec![scale(24), stride(28)]),
    ] {
        let what = format!("{step:?} {scaled}");
        let c = of(step, scaled, IndexType::UInt16, false);
        let mut fields = vec![factors, points, patches];
        fields.extend(rest);
        assert_eq!(c.fields(), fields, "{what}");
        let bytes = 8 * 3 + 4 * (fields.len() as u32 - 3);
        assert_eq!(c.push_bytes(), (bytes, 8), "{what}");
        fields.push((F::PatchControlPoints, bytes));
        let drawn = Control {
            control_points: 0,
            ..c
        };
        assert_eq!(drawn.fields(), fields, "{what}, a count of the draw's");
        assert_eq!(drawn.push_bytes(), (bytes + 4, 8), "{what}, the draw's");
    }
    // Reading its command's record, the stage pushes where the records lie and the multi-draw's
    // first command in the addresses' place, whatever its index type.
    let records = [(F::IndirectRecords, 0), (F::IndirectLayout, 8)];
    for index_type in [IndexType::None, IndexType::UInt16, IndexType::UInt32] {
        let c = Control {
            commands: true,
            ..of(Step::PerPatch, false, index_type, true)
        };
        let fields = [records[0], records[1], (F::IndirectBase, 20)];
        assert_eq!(c.fields(), fields, "{index_type:?}");
        assert_eq!(c.push_bytes(), (PUSH_BYTES, 8), "{index_type:?}");
    }
}

/// Where the address form's patch index buffer lies: past 2^32.
const PATCH_INDICES: u64 = 0x0000_0023_4560_0000;

/// The address form's patch index of each position `0..positions`, `indices` at
/// [`PATCH_INDICES`] and `address` pushed as the patch indices' address (0: no buffer).
fn run_addressed_patch_index(indices: &[u32], address: u64, positions: u32) -> Vec<u32> {
    let c = control(PatchDomain::Triangle, Partition::Integer, 64);
    let m = kernel(move |mb| {
        let src = declare_sources(mb, &c)?;
        let out = out_buffer(mb)?;
        Ok(Box::new(move |fb: &mut FunctionBuilder<'_>| {
            let position = global_id(fb, 0)?;
            let patch = patch_index(fb, &src, position)?;
            let f32_ = float(fb)?;
            let as_float = fb.convert(ConvOp::Bitcast, patch, f32_)?;
            store(fb, out, position, as_float)
        }))
    });
    let mut push = vec![0u8; 16];
    push.extend(address.to_le_bytes());
    let res = Resources {
        buffers: vec![
            Buffer {
                slot: Some(out_slot()),
                address: None,
                bytes: vec![0; (positions * 4) as usize],
            },
            Buffer {
                slot: None,
                address: Some(PATCH_INDICES),
                bytes: le_bytes(indices),
            },
        ],
        push,
        ..Resources::default()
    };
    let cfg = Config {
        workgroups: [positions, 1, 1],
        step_limit: u64::MAX,
        ..Config::default()
    };
    let o = run(&m, &cfg, res).expect("run");
    le_words(&o.buffers[0])
}

/// The patch index is the patch's position where the pushed address is 0 (no patch index buffer),
/// and the word at the address plus `4 · position` where it is not, as Metal reads it (an Apple M3
/// Max).
#[test]
fn the_address_form_s_patch_index_is_the_word_at_the_position() {
    let indices = [7, 7, 1, 3, 0, 2];
    assert_eq!(run_addressed_patch_index(&indices, 0, 4), [0, 1, 2, 3]);
    assert_eq!(
        run_addressed_patch_index(&indices, PATCH_INDICES + 8, 4),
        [1, 3, 0, 2]
    );
    assert_eq!(
        run_addressed_patch_index(&indices, PATCH_INDICES, 6),
        indices
    );
}

/// Where the address form's control-point index buffer lies: past 2^32.
const CONTROL_POINT_INDICES: u64 = 0x0000_0034_5670_0000;

/// Whose count of control points a patch has.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Count {
    /// The function's own.
    Stated,
    /// The draw's, pushed.
    Drawn,
    /// The command's, in the word of its scale.
    Commanded,
}

/// The elements the address form's [`elements`] computes for patch indices `0..patches` of `n`
/// control points, whose count `count` says, under `index_type`, `indices` (bytes) at [`CONTROL_POINT_INDICES`] and that
/// address plus `offset` pushed as the control-point indices' address: per patch, the
/// elements the stage hands.
fn run_addressed_elements(
    index_type: IndexType,
    (n, count): (u32, Count),
    indices: &[u8],
    offset: u64,
    patches: u32,
) -> Vec<Vec<u32>> {
    let mut c = control(PatchDomain::Triangle, Partition::Integer, 64);
    c.control_points = if count == Count::Stated { n } else { 0 };
    c.commands = count == Count::Commanded;
    c.index_type = index_type;
    let handed = handed_control_points(c.control_points);
    let m = kernel(move |mb| {
        let src = declare_sources(mb, &c)?;
        let out = out_buffer(mb)?;
        Ok(Box::new(move |fb: &mut FunctionBuilder<'_>| {
            let patch = global_id(fb, 0)?;
            let width = fb.u32_value(handed)?;
            let first = fb.binary(BinOp::IMul, patch, width)?;
            let drawn = match count {
                Count::Stated => None,
                Count::Drawn | Count::Commanded => Some(drawn_points(fb, &c, &src)?),
            };
            let base = fb.module().global_value(out)?;
            let zero = fb.u32_value(0)?;
            for (k, v) in elements(fb, &c, &src, patch, drawn)?
                .into_iter()
                .enumerate()
            {
                let k = fb.u32_value(k as u32)?;
                let at = fb.binary(BinOp::IAdd, first, k)?;
                let ptr = fb.access_chain(base, &[zero, at])?;
                fb.store(ptr, v, MemAccess::default())?;
            }
            Ok(())
        }))
    });
    let mut push = vec![0u8; 8];
    push.extend((CONTROL_POINT_INDICES + offset).to_le_bytes());
    push.extend([0; 8]);
    let word = match count {
        Count::Stated | Count::Drawn => n,
        Count::Commanded => IndirectDrawLayout::patch_word(1.0, n),
    };
    push.extend(word.to_le_bytes());
    let res = Resources {
        buffers: vec![
            Buffer {
                slot: Some(out_slot()),
                address: None,
                bytes: vec![0; (patches * handed * 4) as usize],
            },
            Buffer {
                slot: None,
                address: Some(CONTROL_POINT_INDICES),
                bytes: indices.to_vec(),
            },
        ],
        push,
        ..Resources::default()
    };
    let cfg = Config {
        workgroups: [patches, 1, 1],
        step_limit: u64::MAX,
        ..Config::default()
    };
    let o = run(&m, &cfg, res).expect("run");
    le_words(&o.buffers[0])
        .chunks(handed as usize)
        .map(<[u32]>::to_vec)
        .collect()
}

/// Control point `k` of patch `p` is element `p · N + k` without a control-point index type, and
/// with one the index through the pushed address plus the element times the index size: a `uint`,
/// or a `ushort` in either half of the word that holds it (Metal's, an Apple M3 Max).
#[test]
fn the_address_form_s_control_points_are_the_indices_at_the_address() {
    assert_eq!(
        run_addressed_elements(IndexType::None, (3, Count::Stated), &[], 0, 3),
        [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
    );
    let words: Vec<u32> = (0..8).rev().collect();
    let bytes = le_bytes(&words);
    assert_eq!(
        run_addressed_elements(IndexType::UInt32, (3, Count::Stated), &bytes, 4, 2),
        [[6, 5, 4], [3, 2, 1]]
    );
    let halves: Vec<u8> = (0..8u16)
        .rev()
        .map(|i| 0x100 * i + 0x10)
        .flat_map(u16::to_le_bytes)
        .collect();
    assert_eq!(
        run_addressed_elements(IndexType::UInt16, (3, Count::Stated), &halves, 0, 2),
        [[0x710, 0x610, 0x510], [0x410, 0x310, 0x210]]
    );
    assert_eq!(
        run_addressed_elements(IndexType::UInt16, (3, Count::Stated), &halves, 2, 2),
        [[0x610, 0x510, 0x410], [0x310, 0x210, 0x110]]
    );
}

/// Of a function that states no count, the control points are those of the draw's `N`: control
/// point `k` of patch `p` is element `p · N + k`, and the elements past the `N`th, which no patch of
/// the draw has, are the last one's, so that no index past the patch's is read. A command's `N`
/// lies in the word of its scale.
#[test]
fn a_patch_without_a_count_has_the_draw_s_control_points() {
    let held = |first: u32, n: u32| -> Vec<u32> { (0..32).map(|k| first + k.min(n - 1)).collect() };
    for n in [1, 4, 5, 32] {
        assert_eq!(
            run_addressed_elements(IndexType::None, (n, Count::Drawn), &[], 0, 2),
            [held(0, n), held(n, n)],
            "{n}"
        );
        let words: Vec<u32> = (100..100 + 2 * n).collect();
        for count in [Count::Drawn, Count::Commanded] {
            let of = (n, count);
            assert_eq!(
                run_addressed_elements(IndexType::UInt32, of, &le_bytes(&words), 0, 2),
                [held(100, n), held(100 + n, n)],
                "{n} through indices"
            );
        }
    }
}

/// Every class of `half` as an edge factor and as an inside factor follows Metal's stated rules:
/// the cull, the scale, the clamp, and `pow2`'s rounding for NaNs, infinities, zeros, negatives,
/// subnormals, and normals. A quad patch per value `x`: edge 0 and inside 0 are `x`, inside 1 is
/// `x` negated; `x` is every exponent with the mantissas at and around each class boundary, and
/// every 31st value besides. ([`every_finite_positive_half_decodes_exactly`] covers every value's
/// decoding.)
#[test]
fn every_factor_class_follows_metals_rules() {
    let mut values: Vec<u16> = (0..32u16)
        .flat_map(|e| [0, 1, 2, 0x155, 0x200, 0x2aa, 0x3fe, 0x3ff].map(move |m| (e << 10) | m))
        .chain((0..0x8000).step_by(31))
        .collect();
    values.sort_unstable();
    values.dedup();
    let patches: Vec<Vec<u16>> = values
        .iter()
        .map(|&x| vec![x, h(4.0), h(4.0), h(4.0), x, x | 0x8000])
        .collect();
    let factors = pack(PatchDomain::Quad, 0, &patches);
    for (partition, max, scale) in [
        (Partition::Pow2, 16, Some(0.5)),
        (Partition::Integer, 64, None),
        (Partition::FractionalOdd, 64, Some(3.0)),
        (Partition::FractionalEven, 8, Some(1024.0)),
    ] {
        let mut c = control(PatchDomain::Quad, partition, max);
        c.scale_enabled = scale.is_some();
        let scale = scale.unwrap_or(1.0);
        let got = run_levels(&c, &factors, (0, 0, scale), patches.len() as u32, 1);
        for (p, row) in patches.iter().zip(&got) {
            assert_eq!(row, &expect(&c, p, scale), "{partition:?}: {:#06x}", p[0]);
        }
    }
}

/// No float instruction of the control stage can see a NaN or an infinity (the module docs), so
/// Vulkan's default float controls, under which a device may assume neither, cannot change a
/// level: every `float` it computes is a constant, an integer converted (`ConvertUToF`), an
/// `Ldexp` or a `Ceil` of one, a product, a select, or the pushed scale (a positive normal
/// `half`, which the consumer checks). None is a bitcast of a factor's bits or loaded from the
/// factor buffer, and no float comparison is unordered.
#[test]
fn no_float_instruction_of_the_control_stage_can_see_a_nan_or_an_infinity() {
    use crate::spirv::ir::{Inst, TypedModule};
    use std::collections::HashMap;
    let float = |m: &TypedModule, v: Value| {
        let ty = m.value(v).expect("value").ty;
        matches!(m.types().get(ty).expect("type"), Type::Float { .. })
    };
    for partition in [
        Partition::Pow2,
        Partition::Integer,
        Partition::FractionalOdd,
        Partition::FractionalEven,
    ] {
        for scale_enabled in [false, true] {
            let mut c = control(PatchDomain::Quad, partition, 16);
            c.scale_enabled = scale_enabled;
            c.step = Step::PerPatchAndPerInstance;
            let m = control_module(&c).expect("control");
            let push = m
                .globals()
                .iter()
                .find(|g| g.class == StorageClass::PushConstant)
                .map(|g| g.value);
            let defs: HashMap<Value, &Inst> = m
                .blocks()
                .iter()
                .flat_map(|b| &b.insts)
                .filter_map(|n| n.result.map(|r| (r, &n.inst)))
                .collect();
            let mut floats = 0;
            for node in m.blocks().iter().flat_map(|b| &b.insts) {
                let produces = node.result.is_some_and(|r| float(&m, r));
                floats += usize::from(produces);
                let fine = match &node.inst {
                    Inst::Binary { op, a, .. } if float(&m, *a) => matches!(
                        op,
                        BinOp::FMul | BinOp::FOrdGreaterThanEqual | BinOp::FOrdLessThanEqual
                    ),
                    Inst::Binary { .. } => !produces,
                    Inst::Convert { op, a, .. } if float(&m, *a) => *op == ConvOp::ConvertFToU,
                    Inst::Convert { op, .. } => !produces || *op == ConvOp::ConvertUToF,
                    Inst::Glsl { op, args, .. }
                        if produces || args.iter().any(|&a| float(&m, a)) =>
                    {
                        matches!(op, GlslOp::Ldexp | GlslOp::Ceil)
                    }
                    Inst::Load { ptr, .. } if produces => matches!(
                        defs.get(ptr),
                        Some(Inst::AccessChain { base, .. }) if Some(*base) == push
                    ),
                    Inst::Unary { a, .. } => !float(&m, *a) && !produces,
                    Inst::Select { .. } | Inst::Store { .. } => true,
                    _ => !produces,
                };
                assert!(fine, "{partition:?} scale {scale_enabled}: {:?}", node.inst);
            }
            assert!(floats > 0);
        }
    }
}

/// The control stage declares Metal's partition, domain, and output winding (the winding
/// reversed under the upper-left domain origin; an A-track reading) with one output vertex.
#[test]
fn the_control_stage_declares_the_descriptor_modes() {
    let mut c = control(PatchDomain::Triangle, Partition::FractionalOdd, 16);
    assert_eq!(
        modes(&c),
        [
            ExecMode::Triangles,
            ExecMode::SpacingFractionalOdd,
            ExecMode::VertexOrderCcw,
            ExecMode::OutputVertices { n: 1 }
        ]
    );
    c.domain = PatchDomain::Quad;
    c.partition = Partition::Pow2;
    c.winding = Winding::CounterClockwise;
    assert_eq!(
        modes(&c),
        [
            ExecMode::Quads,
            ExecMode::SpacingEqual,
            ExecMode::VertexOrderCw,
            ExecMode::OutputVertices { n: 1 }
        ]
    );
}

/// The synthesized modules pass L3 for every domain, partition, winding, and step function, with
/// and without control points and under each control-point index type, on the committed profiles
/// with `tessellationShader`: the tessellation levels are `Patch` outputs
/// (`VUID-StandaloneSpirv-TessLevelInner-10880`).
#[test]
fn the_synthesized_stages_pass_l3() {
    let profiles = crate::spirv::testing::committed_profiles().expect("profiles");
    for (stem, p) in profiles
        .iter()
        .filter(|(_, p)| p.fields().fragment.tessellation_shader)
    {
        for base_instance in [false, p.fields().draw_parameters] {
            let c = Control {
                base_instance,
                ..control(PatchDomain::Triangle, Partition::Integer, 16)
            };
            crate::spirv::testing::check_valid(vertex_module(&c).expect("vertex"), p)
                .unwrap_or_else(|e| panic!("{stem} vertex {base_instance}: {e}"));
        }
        for domain in [PatchDomain::Triangle, PatchDomain::Quad] {
            for (partition, step, winding) in [
                (Partition::Pow2, Step::Constant, Winding::Clockwise),
                (
                    Partition::Integer,
                    Step::PerPatch,
                    Winding::CounterClockwise,
                ),
                (
                    Partition::FractionalOdd,
                    Step::PerInstance,
                    Winding::Clockwise,
                ),
                (
                    Partition::FractionalEven,
                    Step::PerPatchAndPerInstance,
                    Winding::CounterClockwise,
                ),
            ] {
                for (control_points, index_type) in [
                    (0, IndexType::None),
                    (0, IndexType::UInt16),
                    (3, IndexType::UInt16),
                    (16, IndexType::None),
                    (32, IndexType::UInt32),
                ] {
                    let scale_enabled = step == Step::PerInstance;
                    let c = Control {
                        domain,
                        partition,
                        winding,
                        max_factor: 16,
                        step,
                        scale_enabled,
                        commands: false,
                        push_offset: 64,
                        control_points,
                        index_type,
                        base_instance: p.fields().draw_parameters,
                        records: false,
                    };
                    // No state for indirect command buffers has a function without a count.
                    for commands in [false, control_points != 0] {
                        let c = Control { commands, ..c };
                        crate::spirv::testing::check_valid(control_module(&c).expect("control"), p)
                            .unwrap_or_else(|e| panic!("{stem} {c:?}: {e}"));
                    }
                    if !p.fields().draw_parameters || control_points == 0 {
                        continue;
                    }
                    // Reading its command's record, which the vertex stage names by the draw.
                    let c = Control {
                        commands: true,
                        records: true,
                        ..c
                    };
                    for module in [vertex_module(&c), control_module(&c)] {
                        crate::spirv::testing::check_valid(module.expect("a stage"), p)
                            .unwrap_or_else(|e| panic!("{stem} {c:?}: {e}"));
                    }
                }
            }
        }
    }
}
