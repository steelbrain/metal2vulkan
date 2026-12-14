//! A runtime sampler slot's pixel coordinate as [`super::pair_scaled`] hands it to the device:
//! [`super::pair_factor`] and [`super::factored`] on the interpreter. Each invocation reads a
//! coordinate's bits, a texture's size `N` and whether the slot's word states a pixel sampler,
//! and writes the factor and the coordinate the sample takes, placed at its texel's centre under
//! a pixel sampler (as for a nearest one, or an integer texture).
//!
//! The device reads its texel at the normalized coordinate `s` as `floor(s N)`, in its own
//! arithmetic: the reference takes the product exactly in `f64` and rounded to `f32`.

use crate::pipeline::sym::{ResourceKind, ResourceSlot, Stage};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{GlobalId, TypeId, Value};
use crate::spirv::interp::{self, Buffer, Config, Resources};
use crate::spirv::ir::{
    natural_layout, BinOp, ConvOp, ExecMode, ExecModel, IoDir, LayoutRule, MemAccess, StorageClass,
    Type, TypedModule,
};

/// Words a lane reads: the coordinate's bits, `N`, and the pixel flag.
const IN: u32 = 3;
/// Words a lane writes: the factor's bits and the coordinate's.
const OUT: u32 = 2;

/// Metal's largest 2D texture or cube face, 16,384 texels on a side.
const LARGEST: u32 = 16_384;

fn slot(index: u32) -> ResourceSlot {
    ResourceSlot {
        stage: Stage::Kernel,
        kind: ResourceKind::Buffer,
        index,
    }
}

fn storage_buffer(b: &mut ModuleBuilder, index: u32, elem: TypeId) -> BResult<GlobalId> {
    let rta = b.ty(Type::RuntimeArray {
        elem,
        stride: Some(4),
    })?;
    let layout = natural_layout(b.types(), LayoutRule::Std430, true, &[rta])?;
    let block = b.ty(Type::Struct {
        members: [rta].into(),
        layout: Some(layout),
    })?;
    b.resource(slot(index), StorageClass::StorageBuffer, block)
}

/// Word `k` of invocation `i`'s record of `per` words in `buf`.
fn word(f: &mut FunctionBuilder<'_>, buf: GlobalId, i: Value, per: u32, k: u32) -> BResult<Value> {
    let per = f.u32_const(per)?;
    let per = f.module().const_value(per)?;
    let at = f.binary(BinOp::IMul, i, per)?;
    let k = f.u32_const(k)?;
    let k = f.module().const_value(k)?;
    let at = f.binary(BinOp::IAdd, at, k)?;
    let zero = f.u32_const(0)?;
    let zero = f.module().const_value(zero)?;
    let base = f.module().global_value(buf)?;
    f.access_chain(base, &[zero, at])
}

/// A kernel whose invocation `i` reads lane `i` from buffer 0 and writes its factor and
/// coordinate to buffer 1.
fn kernel() -> BResult<TypedModule> {
    let mut b = ModuleBuilder::new();
    let f32_ = b.ty(Type::Float { width: 32 })?;
    let u32_ = b.ty(Type::Int {
        width: 32,
        signed: false,
    })?;
    let uvec3 = b.ty(Type::Vector { elem: u32_, len: 3 })?;
    let input = storage_buffer(&mut b, 0, u32_)?;
    let output = storage_buffer(&mut b, 1, u32_)?;
    let id = b.builtin(crate::spv::BuiltIn::GlobalInvocationId, IoDir::Input, uvec3)?;
    let void = b.ty(Type::Void)?;
    let mut f = b.function(void)?;
    let gid = f.module().global_value(id)?;
    let gid = f.load(gid, MemAccess::default())?;
    let i = f.composite_extract(gid, &[0])?;
    let read = |f: &mut FunctionBuilder<'_>, k: u32| -> BResult<Value> {
        let at = word(f, input, i, IN, k)?;
        f.load(at, MemAccess::default())
    };
    let bits = read(&mut f, 0)?;
    let x = f.convert(ConvOp::Bitcast, bits, f32_)?;
    let size = read(&mut f, 1)?;
    let flag = read(&mut f, 2)?;
    let zero = f.u32_const(0)?;
    let zero = f.module().const_value(zero)?;
    let pixel = f.binary(BinOp::INotEqual, flag, zero)?;
    let factor = super::pair_factor(&mut f, pixel, size, (1, 1))?;
    let at = super::factored(&mut f, x, 1, Some(pixel), factor)?;
    for (k, v) in [factor, at].into_iter().enumerate() {
        let bits = f.convert(ConvOp::Bitcast, v, u32_)?;
        let to = word(&mut f, output, i, OUT, k as u32)?;
        f.store(to, bits, MemAccess::default())?;
    }
    f.ret(None)?;
    let main = f.finish()?;
    b.entry(
        ExecModel::GLCompute,
        main,
        vec![ExecMode::LocalSize { x: 1, y: 1, z: 1 }],
    )?;
    b.finalize()
}

/// Each lane's `(factor, coordinate)` for lanes `(x, N, pixel)`.
fn run(lanes: &[(f32, u32, bool)]) -> Vec<(f32, f32)> {
    let m = kernel().expect("kernel");
    let mut out = Vec::with_capacity(lanes.len());
    for chunk in lanes.chunks(8192) {
        let bytes: Vec<u8> = chunk
            .iter()
            .flat_map(|&(x, n, pixel)| [x.to_bits(), n, u32::from(pixel)])
            .flat_map(u32::to_le_bytes)
            .collect();
        let res = Resources {
            buffers: vec![
                Buffer {
                    slot: Some(slot(0)),
                    address: None,
                    bytes,
                },
                Buffer {
                    slot: Some(slot(1)),
                    address: None,
                    bytes: vec![0xAB; chunk.len() * 4 * OUT as usize],
                },
            ],
            ..Resources::default()
        };
        let cfg = Config {
            workgroups: [u32::try_from(chunk.len()).expect("lanes"), 1, 1],
            ..Config::default()
        };
        let (done, _) = interp::run_with_images(&m, &cfg, res, Vec::new()).expect("run");
        let words: Vec<u32> = done.buffers[1]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect();
        out.extend(
            words
                .as_chunks::<2>()
                .0
                .iter()
                .map(|[k, at]| (f32::from_bits(*k), f32::from_bits(*at))),
        );
    }
    out
}

/// The texel a device reads at normalized coordinate `s` of a level `n` texels wide: `floor(s n)`
/// exactly, and with the product rounded to `f32`, which must agree.
fn texel(s: f32, n: u32) -> f64 {
    let exact = (f64::from(s) * f64::from(n)).floor();
    let rounded = f64::from(s * n as f32).floor();
    assert_eq!(
        exact, rounded,
        "s {s:e} on {n}: the product's rounding moved the texel"
    );
    exact
}

/// On every size from 1 to 16,384, a pixel sampler's coordinate at its texel's centre reads that
/// texel: the coordinates nearest each edge of the first texel, the last, the one outside each
/// edge (which the address mode then reads), and every texel's of the sizes up to 64. The factor is
/// the correctly rounded `1 / N`, and the device's position lies within `2^-8` of a texel of the
/// centre. A normalized sampler's coordinate passes bit for bit, its factor 1, on the interpreter,
/// which reads a subnormal by its value (a device may flush one: `super::pair_scaled`).
#[test]
fn a_pixel_samplers_centre_reads_its_texel_on_every_size() {
    let mut lanes: Vec<(f32, u32, bool)> = Vec::new();
    for n in 1..=LARGEST {
        let top = n as f32;
        let mut xs = vec![
            0.0,
            f32::from_bits(1.0f32.to_bits() - 1),
            top - 1.0,
            f32::from_bits(top.to_bits() - 1),
            top,
            top + 0.5,
            -0.25,
            -1.0,
        ];
        if n <= 64 {
            xs.extend((0..n).map(|i| i as f32 + 0.75));
        }
        lanes.extend(xs.into_iter().map(|x| (x, n, true)));
    }
    let specials = [
        0.0f32,
        -0.0,
        f32::from_bits(1),
        -f32::MIN_POSITIVE,
        0.3,
        1.0,
        -7.5,
        1.0e30,
        f32::MAX,
    ];
    for n in [1, 3, 255, LARGEST] {
        lanes.extend(specials.iter().map(|&x| (x, n, false)));
    }
    let got = run(&lanes);
    assert_eq!(got.len(), lanes.len());
    for (&(x, n, pixel), &(k, at)) in lanes.iter().zip(&got) {
        if !pixel {
            assert_eq!(k.to_bits(), 1.0f32.to_bits(), "{x:e} on {n}: the factor");
            assert_eq!(at.to_bits(), x.to_bits(), "{x:e} on {n}: normalized");
            continue;
        }
        assert_eq!(k.to_bits(), (1.0 / n as f32).to_bits(), "{n}: the factor");
        let centre = f64::from(x.floor()) + 0.5;
        let read = f64::from(at) * f64::from(n);
        assert!(
            (read - centre).abs() < 1.0 / 256.0,
            "{x} on {n}: position {read}, centre {centre}"
        );
        assert_eq!(texel(at, n), centre.floor(), "{x} on {n}: the texel");
    }
}

/// Vulkan bounds a division by 2.5 ulp, not to the correctly rounded quotient: with the factor up
/// to 3 ulp either side of `1 / N`, on every size from 1 to 16,384 the centre of the first, the
/// last and each outside texel still reads that texel, within `2^-6` of a texel of its centre.
#[test]
fn the_centre_holds_within_vulkans_division_bound() {
    for n in 1..=LARGEST {
        let k0 = 1.0 / n as f32;
        for d in -3i32..=3 {
            let k = f32::from_bits(k0.to_bits().wrapping_add_signed(d));
            for i in [-1.0f32, 0.0, n as f32 - 1.0, n as f32] {
                let centre = i + 0.5;
                let at = centre * k;
                let read = f64::from(at) * f64::from(n);
                assert!(
                    (read - f64::from(centre)).abs() < 1.0 / 64.0,
                    "texel {i} on {n}, factor {d} ulp off: position {read}"
                );
                assert_eq!(
                    texel(at, n),
                    f64::from(i),
                    "texel {i} on {n}, factor {d} ulp off"
                );
            }
        }
    }
}
